"""Unit and integration tests for NVIDIA Isaac Sim Microduck Onboarding, SIL & W8A8 ONNX Exporter."""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from lab_feet.export_onnx import evaluate_quantized_graph
from lab_feet.microduck_isaac_sil import (
    DEFAULT_URDF_RESOURCE_PATH,
    MICRODUCK_JOINT_ORDER,
    NUM_TOF_RAYS,
    POLICY_OBSERVATION_DIM,
    REQUIRED_SENSOR_FRAMES,
    REQUIRED_SIMREADY_SEMANTIC_CLASSES,
    TOF_MAX_RANGE_M,
    LIPMGaitConfig,
    VialSloshConfig,
    VialSloshShield,
    audit_usd_stage,
    build_microduck_urdf_xml,
    build_simready_corridor_config,
    compute_forward_kinematics,
    emit_microduck_usd_stage,
    evaluate_closed_loop_sim2real,
    generate_synthetic_locomotion_dataset,
    load_microduck_urdf_xml,
    nominal_crouch_joint_positions,
    parse_microduck_urdf,
    populate_simready_lab_scene,
    raycast_head_tof,
    recover_tof_dropouts,
    run_microduck_isaac_sil_pipeline,
    run_virtual_stand_calibration,
    snap_joints_to_limits,
    solve_leg_ik,
    train_and_export_sim2real_policy,
)
from lab_feet.serialize import load_quantized_binary


def test_step1_microduck_urdf_resource_parity_and_validation() -> None:
    """Verify disk URDF matches canonical builder, 14-DoF topology, inertias, and error guards."""
    assert DEFAULT_URDF_RESOURCE_PATH.is_file()
    disk_xml = load_microduck_urdf_xml()
    gen_xml = build_microduck_urdf_xml()
    assert disk_xml == gen_xml

    robot = parse_microduck_urdf(disk_xml)
    assert robot.robot_name == "microduck_biped"
    assert robot.root_link == "base_torso"
    assert robot.actuated_joint_names == MICRODUCK_JOINT_ORDER
    assert len(robot.actuated_joint_names) == 14
    assert robot.sensor_frames == REQUIRED_SENSOR_FRAMES
    assert 2.5 < robot.total_mass_kg < 3.0

    # Reject corrupted URDF documents cleanly
    bad_mass_xml = gen_xml.replace('<mass value="0.920000"/>', '<mass value="-0.100000"/>', 1)
    with pytest.raises(ValueError, match="strictly positive mass"):
        parse_microduck_urdf(bad_mass_xml)

    missing_sensor_xml = gen_xml.replace("head_tof_depth", "legacy_camera_link")
    with pytest.raises(ValueError, match="missing required sensor frame"):
        parse_microduck_urdf(missing_sensor_xml)


def test_step1_fk_ik_roundtrip_and_virtual_stand_calibration() -> None:
    """Verify 3D SE(3) FK vs 6-DoF analytical leg IK roundtrip and Virtual Stand preflight."""
    robot = parse_microduck_urdf()
    q_crouch = nominal_crouch_joint_positions(knee_bend_rad=0.70)
    fk0 = compute_forward_kinematics(robot, q_crouch, base_pos_xyz=(0.0, 0.0, 0.0))
    base_z = -float(np.mean(fk0["foot_corners_world"]["left"][:, 2]))

    rng = np.random.default_rng(123)
    for _ in range(12):
        base_xy = rng.uniform(-0.2, 0.2, size=2)
        base_yaw = float(rng.uniform(-0.35, 0.35))
        base_pos = np.array([base_xy[0], base_xy[1], base_z], dtype=np.float64)

        c_y, s_y = math.cos(base_yaw), math.sin(base_yaw)
        dx_l, dy_l, dz_l = (
            float(rng.uniform(-0.035, 0.035)),
            0.055 + float(rng.uniform(-0.015, 0.015)),
            float(rng.uniform(0.0, 0.025)),
        )
        dx_r, dy_r, dz_r = (
            float(rng.uniform(-0.035, 0.035)),
            -0.055 + float(rng.uniform(-0.015, 0.015)),
            float(rng.uniform(0.0, 0.025)),
        )
        target_l = np.array(
            [base_xy[0] + c_y * dx_l - s_y * dy_l, base_xy[1] + s_y * dx_l + c_y * dy_l, dz_l]
        )
        target_r = np.array(
            [base_xy[0] + c_y * dx_r - s_y * dy_r, base_xy[1] + s_y * dx_r + c_y * dy_r, dz_r]
        )

        q_test = q_crouch.copy()
        q_test[0:6] = solve_leg_ik("left", base_pos, base_yaw, target_l, base_yaw)
        q_test[6:12] = solve_leg_ik("right", base_pos, base_yaw, target_r, base_yaw)
        q_snapped, mask = snap_joints_to_limits(robot, q_test)
        assert not np.any(mask), "Feasible footstep target unexpectedly saturated URDF joint limits"

        fk = compute_forward_kinematics(
            robot,
            q_snapped,
            base_pos_xyz=base_pos,
            base_rpy=(0.0, 0.0, base_yaw),
        )
        p_contact_l = fk["transforms"]["foot_contact_L"][:3, 3]
        p_contact_r = fk["transforms"]["foot_contact_R"][:3, 3]
        assert np.allclose(p_contact_l, target_l, atol=1e-6)
        assert np.allclose(p_contact_r, target_r, atol=1e-6)

        # Both webbed foot soles must remain horizontal (all 4 corners at identical Z)
        assert np.ptp(fk["foot_corners_world"]["left"][:, 2]) < 1e-6
        assert np.ptp(fk["foot_corners_world"]["right"][:, 2]) < 1e-6

    cal = run_virtual_stand_calibration(robot, stand_height_m=0.34, vial_payload_kg=0.32)
    assert cal.calibration_passed is True
    assert cal.num_actuated_joints == 14
    assert cal.out_of_range_probes_tested == 28
    assert cal.post_snap_limit_violations == 0
    assert cal.pd_settling_max_error_rad < 1e-4
    assert cal.foot_coplanarity_error_m < 1e-6
    assert cal.static_com_margin_dry_m >= 0.045
    assert cal.static_com_margin_loaded_m >= 0.045


def test_step1_and_step2_openusd_articulation_and_simready_semantics(tmp_path: Path) -> None:
    """Verify OpenUSD (#usda 1.0) articulation, degree limits, PD DriveAPI, and SimReady tags."""
    robot = parse_microduck_urdf()
    robot_only_usda = emit_microduck_usd_stage(robot)
    audit_robot = audit_usd_stage(robot_only_usda, require_simready_scene=False)
    assert audit_robot.valid is True
    assert audit_robot.revolute_joint_count == 14
    assert audit_robot.drive_api_count == 14
    assert set(REQUIRED_SENSOR_FRAMES).issubset(set(audit_robot.detected_sensors))

    # Verify revolute joint limits in OpenUSD are emitted in degrees per UsdPhysics spec
    knee_spec = robot.joint_map()["left_knee_pitch"]
    expected_upper_deg = f"float physics:upperLimit = {math.degrees(knee_spec.upper_rad):.4f}"
    assert expected_upper_deg in robot_only_usda

    for preset in ("nominal", "narrow_slalom", "ood_wet_stress"):
        corridor = build_simready_corridor_config(preset)  # type: ignore[arg-type]
        usda_file = tmp_path / f"scene_{preset}.usda"
        scene_usda = populate_simready_lab_scene(corridor, robot=robot, output_path=usda_file)
        assert usda_file.is_file()
        audit_scene = audit_usd_stage(scene_usda, require_simready_scene=True)
        assert audit_scene.valid is True
        assert set(REQUIRED_SIMREADY_SEMANTIC_CLASSES).issubset(set(audit_scene.semantic_classes))
        assert '"PhysicsMaterialAPI"' in scene_usda
        assert '"UsdPreviewSurface"' in scene_usda


def test_step3_tof_dropout_filter_and_vial_slosh_shield_invariants() -> None:
    """Verify 13-ray ToF raycasting, dropout recovery, and VialSloshShield bounds."""
    corridor = build_simready_corridor_config("ood_wet_stress")
    clean_rays = raycast_head_tof((0.0, 0.0, 0.0), corridor)
    assert clean_rays.shape == (NUM_TOF_RAYS,)
    assert float(np.min(clean_rays)) >= 0.04
    assert float(np.max(clean_rays)) <= TOF_MAX_RANGE_M
    # HazardCone_01 sits ~0.78 m ahead near centerline, so center ToF ray must detect it (< 1.0 m)
    assert float(clean_rays[NUM_TOF_RAYS // 2]) < 1.0

    # When close enough for HazardCone_01 (0.78, 0.04) to span adjacent 15-deg rays, single-ray dropout recovers
    near_rays = raycast_head_tof((0.40, 0.04, 0.0), corridor)
    assert float(near_rays[5]) < 0.60 and float(near_rays[7]) < 0.60
    corrupted = near_rays.copy()
    corrupted[6] = TOF_MAX_RANGE_M
    recovered = recover_tof_dropouts(corrupted)
    assert recovered[6] < 0.60

    slosh_cfg = VialSloshConfig(headspace_limit_mm=5.0, max_torso_jerk_mps3=9.5)
    gait_cfg = LIPMGaitConfig()
    shield = VialSloshShield(slosh_cfg, gait_cfg)

    # Command an unsafe full-throttle lurch + sharp turn from rest right near a front obstacle
    close_tof = np.full(NUM_TOF_RAYS, 1.4, dtype=np.float64)
    close_tof[6] = 0.25  # obstacle 0.25 m dead ahead
    safe_cmd = shield.filter_action(
        np.array([0.36, 0.14, 0.90]),
        prev_vel=np.zeros(3),
        prev_acc_xy=np.zeros(2),
        tof_rays=close_tof,
        headspace_mm=5.0,
    )
    a_max = shield.max_safe_horizontal_accel(headspace_mm=5.0)
    eff_ax = safe_cmd[0] / gait_cfg.dt_sec
    eff_ay = (safe_cmd[1] / gait_cfg.dt_sec) + 0.5 * safe_cmd[0] * safe_cmd[2]
    assert math.hypot(eff_ax, eff_ay) <= a_max * 1.05


def test_step3_end_to_end_synthetic_data_w8a8_onnx_and_ood_closed_loop(tmp_path: Path) -> None:
    """Verify synthetic dataset splits, W8A8 ONNX/LFT1 export, ORT parity, and 100% safe OOD SIL."""
    dataset = generate_synthetic_locomotion_dataset(
        n_train_episodes=24,
        n_val_episodes=6,
        n_ood_episodes=8,
        seed=42,
    )
    assert dataset.train.stacked_observations().shape[1] == POLICY_OBSERVATION_DIM
    assert dataset.train.tof_rays.shape[1] == NUM_TOF_RAYS
    assert dataset.train.imu_6d.shape[1] == 6
    assert dataset.train.joint_q_dq.shape[1] == 28
    assert dataset.train.goal_heading.shape[1] == 3
    assert dataset.train.safe_action.shape[1] == 3

    # Verify strict corridor name disjointness across train, val, and OOD stress splits
    tr_names = {c.corridor_name for c in dataset.train_corridors}
    va_names = {c.corridor_name for c in dataset.val_corridors}
    ood_names = {c.corridor_name for c in dataset.ood_corridors}
    assert tr_names.isdisjoint(va_names)
    assert tr_names.isdisjoint(ood_names)
    assert va_names.isdisjoint(ood_names)

    export_dir = tmp_path / "microduck_export"
    bundle = train_and_export_sim2real_policy(dataset, seed=42, export_dir=export_dir)
    assert bundle.int32_mac_safe is True
    assert bundle.metrics["compression_ratio"] >= 3.4
    assert bundle.metrics["dumb_ood_r2"] <= 0.05
    assert bundle.metrics["fp32_ood_r2"] >= 0.93
    assert bundle.metrics["onnx_qlinear_ood_r2"] >= 0.93
    assert bundle.metrics["fp32_vs_onnx_qlinear_rmse"] <= 0.015

    # Verify exported files on disk (.onnx, .json, .lft1)
    qlin_onnx_path = export_dir / "microduck_policy_w8a8_qlinear.onnx"
    qdq_onnx_path = export_dir / "microduck_policy_w8a8_qdq.onnx"
    lft1_path = export_dir / "microduck_policy_w8a8.lft1"
    manifest_path = export_dir / "microduck_sim2real_manifest.json"
    assert qlin_onnx_path.is_file() and qdq_onnx_path.is_file()
    assert lft1_path.is_file() and manifest_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["observation_dim"] == POLICY_OBSERVATION_DIM
    assert manifest["onnx_opset"] == 21
    assert manifest["int32_mac_safe"] is True

    X_ood_norm = bundle.normalize_obs(dataset.ood_test.stacked_observations())
    reloaded_lft1 = load_quantized_binary(lft1_path)
    assert np.allclose(
        reloaded_lft1.forward_dequant(X_ood_norm),
        bundle.w8a8_model.forward_dequant(X_ood_norm),
        atol=1e-6,
    )
    assert np.allclose(
        evaluate_quantized_graph(bundle.onnx_qdq_graph, X_ood_norm),
        bundle.w8a8_model.forward_dequant(X_ood_norm),
        atol=1e-5,
    )

    op_types = [node["op_type"] for node in bundle.onnx_qlinear_graph["nodes"]]
    assert "QuantizeLinear" in op_types
    assert "MatMulInteger" in op_types
    # Statically calibrated clips -> the qlinear graph is the forward_int8 function (#48), with no
    # extra QLinearMatMul requantization of hidden pre-bias outputs.
    assert "QLinearMatMul" not in op_types

    # Validate binary ONNX ModelProto with onnx + onnxruntime when installed (required on Ubuntu CI)
    has_ort = importlib.util.find_spec("onnxruntime") is not None
    has_onnx = importlib.util.find_spec("onnx") is not None
    if os.environ.get("LAB_FEET_REQUIRE_ORT") == "1":
        assert has_ort and has_onnx

    py_qlin_out = evaluate_quantized_graph(bundle.onnx_qlinear_graph, X_ood_norm)
    assert np.array_equal(py_qlin_out, bundle.w8a8_model.forward_int8(X_ood_norm))
    if has_onnx:
        import onnx

        onnx.checker.check_model(onnx.load_from_string(bundle.onnx_qlinear_bytes))
        onnx.checker.check_model(onnx.load_from_string(bundle.onnx_qdq_bytes))
    if has_ort:
        import onnxruntime as ort

        sess = ort.InferenceSession(bundle.onnx_qlinear_bytes, providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"input": X_ood_norm})[0]
        assert np.allclose(ort_out, py_qlin_out, atol=1e-5)

    # Closed-loop OOD Wet-Lab Stress evaluation
    evals = evaluate_closed_loop_sim2real(bundle, dataset.ood_corridors, seed=742)
    assert evals["dumb_mean_unshielded"].dock_arrival_rate == 0.0
    assert evals["dumb_mean_unshielded"].collision_rate >= 0.85
    assert evals["mlp_fp32_unshielded"].slosh_violation_rate > 0.0

    for key in ("mlp_fp32_shielded", "onnx_w8a8_qlinear_shielded"):
        res = evals[key]
        assert res.dock_arrival_rate >= 0.875, f"{key} dock_arrival_rate={res.dock_arrival_rate}"
        assert res.safe_success_rate >= 0.875, f"{key} safe_success_rate={res.safe_success_rate}"
        assert res.collision_rate == 0.0, f"{key} collision_rate={res.collision_rate}"
        assert res.slosh_violation_rate == 0.0, f"{key} slosh_violation_rate={res.slosh_violation_rate}"
        assert res.tip_or_slip_rate == 0.0, f"{key} tip_or_slip_rate={res.tip_or_slip_rate}"
        assert res.max_friction_ratio < 0.85


def test_pipeline_wrapper_smoke(tmp_path: Path) -> None:
    """Smoke-test top-level pipeline wrapper with compact episode counts."""
    report = run_microduck_isaac_sil_pipeline(
        export_dir=tmp_path / "smoke_out",
        seed=42,
        n_train_episodes=8,
        n_val_episodes=2,
        n_ood_episodes=3,
    )
    assert report["step1_virtual_stand_calibration"]["calibration_passed"] is True
    assert report["step2_simready_usd_audit"]["valid"] is True
    assert (tmp_path / "smoke_out" / "microduck_simready_corridor.usda").is_file()
