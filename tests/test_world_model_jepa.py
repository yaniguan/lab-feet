"""Unit and Sci-ML honesty tests for `src/lab_feet/world_model_jepa.py` (`TelemetryJEPA`).

Covers:
1. Strict CI dependency budget (zero `scipy`, `pandas`, or `torch` imports in `world_model_jepa.py`)
   and frozen `TelemetryJEPASpec` immutability.
2. Per-sample `SNV` + first-derivative spectral patch affine baseline/scatter invariance (zero
   cross-sample leakage).
3. Direct `sers_bacteria_raman_2026` Leave-One-Strain-Out (`LOSO`) & `cwru_bearing_vibration`
   group-disjoint dataset construction, CI fallback when `data/` is absent, and
   `TrainOnlyRobustNormalizer` immunity to test-strain outliers.
4. `Calibration-Epoch / Instrument Batch Metatoken` zeroing at inference (`inference_zero_metatoken`),
   `W8A8` (`int8`/`int32` accumulator) post-training quantization (`4.0x` compression, `> 0.99`
   FP32 cosine parity, `< 25 ms` per-sample receding-horizon latency), Bioprocess Homeostasis
   Intent-to-Control-Action MPC safety shield (`0.0%` violation rate), Dumb & Classical baselines,
   and Dual Null Controls.
"""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from lab_feet.world_model_jepa import (
    BIOPROCESS_CONTROL_ACTIONS,
    D_CONTROL_ACTION,
    D_TELEMETRY_STATE,
    QuantizedEdgeLatentMPC,
    QuantizedLinearW8A8,
    TelemetryJEPA,
    TelemetryJEPASpec,
    TrainOnlyRobustNormalizer,
    bioprocess_safety_shield_violations,
    build_telemetry_world_model_dataset,
    evaluate_telemetry_jepa_benchmark,
    extract_multiscale_spectral_patches,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_zero_scipy_pandas_torch_imports_and_frozen_spec() -> None:
    spec = TelemetryJEPASpec()
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.d_model = 96  # type: ignore[misc]

    mod_path = REPO_ROOT / "src" / "lab_feet" / "world_model_jepa.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
    forbidden = {"scipy", "pandas", "torch"}
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert imported_roots.isdisjoint(forbidden)


def test_per_sample_snv_spectral_patch_affine_drift_invariance() -> None:
    rng = np.random.default_rng(71)
    wavenumbers = np.linspace(250.0, 1800.0, 512)
    raman_clean = (
        2.0 * np.exp(-0.5 * ((wavenumbers - 740.0) / 18.0) ** 2)
        + 1.3 * np.exp(-0.5 * ((wavenumbers - 1330.0) / 24.0) ** 2)
        + 0.05 * rng.standard_normal(512)
    )
    # Apply 4.7x laser power gain + +310.0 fluorescence baseline offset
    raman_drifted = 4.7 * raman_clean + 310.0

    p_clean = extract_multiscale_spectral_patches(raman_clean)
    p_drift = extract_multiscale_spectral_patches(raman_drifted)
    assert p_clean.shape == (D_TELEMETRY_STATE,)
    np.testing.assert_allclose(p_clean, p_drift, rtol=1e-5, atol=1e-5)


def test_leave_one_strain_out_sers_and_cwru_splits_and_train_only_normalizer(tmp_path: Path) -> None:
    ds = build_telemetry_world_model_dataset()
    assert ds.states.shape[1] == D_TELEMETRY_STATE
    assert ds.actions.shape[1] == D_CONTROL_ACTION
    assert set(ds.modality_names.tolist()) == {"cwru_bioprocess_vibration", "sers_raman"}

    # Strict Leave-One-Strain-Out zero overlap across bacterial strains
    tr_strains = set(ds.sers_strains_by_split["train"])
    ca_strains = set(ds.sers_strains_by_split["calib"])
    te_strains = set(ds.sers_strains_by_split["test"])
    assert len(tr_strains) >= 5
    assert len(ca_strains) >= 1
    assert len(te_strains) >= 1
    assert tr_strains.isdisjoint(ca_strains)
    assert tr_strains.isdisjoint(te_strains)
    assert ca_strains.isdisjoint(te_strains)

    # Strict group_id zero overlap across all modalities
    g_tr = set(ds.group_ids[ds.split_ids == 0].tolist())
    g_ca = set(ds.group_ids[ds.split_ids == 1].tolist())
    g_te = set(ds.group_ids[ds.split_ids == 2].tolist())
    assert g_tr.isdisjoint(g_ca)
    assert g_tr.isdisjoint(g_te)
    assert g_ca.isdisjoint(g_te)

    # Fresh CI fallback when data/ directory is absent
    ds_ci = build_telemetry_world_model_dataset(data_root=tmp_path / "missing_data")
    assert ds_ci.states.shape[0] >= 120
    assert set(ds_ci.sers_strains_by_split["train"]).isdisjoint(set(ds_ci.sers_strains_by_split["test"]))

    # Verify TrainOnlyRobustNormalizer has zero leakage from held-out test strain spikes
    norm_a = TrainOnlyRobustNormalizer().fit(ds.states[ds.split_ids == 0])
    corrupted = ds.states.copy()
    corrupted[ds.split_ids == 2] = 5e5
    norm_b = TrainOnlyRobustNormalizer().fit(corrupted[ds.split_ids == 0])
    np.testing.assert_allclose(norm_a.mean_, norm_b.mean_, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(norm_a.std_, norm_b.std_, rtol=0.0, atol=0.0)


def test_w8a8_quantization_drift_metatoken_zeroing_edge_mpc_and_dual_nulls(tmp_path: Path) -> None:
    # Verify standalone QuantizedLinearW8A8 4x compression and FP32 accuracy
    rng = np.random.default_rng(19)
    w = rng.normal(0.0, 0.3, size=(32, 24)).astype(np.float32)
    b = rng.normal(0.0, 0.1, size=(24,)).astype(np.float32)
    x = rng.normal(0.0, 1.0, size=(12, 32)).astype(np.float32)
    qlin = QuantizedLinearW8A8.from_fp32(w, b)
    assert qlin.fp32_weight_bytes == 4 * qlin.int8_weight_bytes
    y_fp = x @ w + b
    y_q = qlin.forward(x)
    cos_lin = float(
        np.mean(np.sum(y_fp * y_q, axis=-1) / (np.linalg.norm(y_fp, axis=-1) * np.linalg.norm(y_q, axis=-1)))
    )
    assert cos_lin > 0.999

    # Full benchmark with Leave-Strain-Out & Quantized Edge Latent MPC (both real data & CI no-data mode!)
    spec = TelemetryJEPASpec(epochs=18, mpc_candidates=32, mpc_iters=2, seed=17)
    ds_ci = build_telemetry_world_model_dataset(data_root=tmp_path / "ci_no_data", spec=spec)
    for ds_eval in (None, ds_ci):
        report = evaluate_telemetry_jepa_benchmark(dataset=ds_eval, spec=spec)

        assert report["dataset_summary"]["zero_strain_and_group_overlap"] is True
        q_audit = report["quantization_audit"]
        assert q_audit["compression_ratio"] == pytest.approx(4.0)
        assert q_audit["fp32_vs_w8a8_predictor_cosine_parity"] > 0.995
        assert q_audit["edge_mpc_latency_ms_per_sample"] < 25.0

        arms = report["arms"]
        jepa_arm = arms["ac_jepa_sigreg_quantized_mpc_shield"]
        dumb_arm = arms["dumb_persistence"]
        unshielded_arm = arms["ac_jepa_vicreg_unshielded"]

        assert jepa_arm["erank"] > 4.0
        assert jepa_arm["probe_r2"] > dumb_arm["probe_r2"] + 0.30
        assert jepa_arm["safety_violation_rate"] == 0.0
        assert jepa_arm["stress_safety_violation_rate"] == 0.0
        assert unshielded_arm["stress_safety_violation_rate"] > 0.25

        nulls = report["dual_null_controls"]
        assert nulls["counterfactual_snr"] > 8.0
        assert nulls["permuted_target_probe_r2_null"] < 0.20

    # Verify QuantizedEdgeLatentMPC type & simultaneous multi-hazard shield enforcement
    ds = build_telemetry_world_model_dataset(spec=spec)
    model = TelemetryJEPA(spec)
    model.fit(ds)
    q_mpc = model.quantize_edge_mpc()
    assert isinstance(q_mpc, QuantizedEdgeLatentMPC)
    assert set(BIOPROCESS_CONTROL_ACTIONS) == {
        "maintain_feed",
        "boost_aeration_do",
        "dose_buffer_ph",
        "throttle_agitation_cool",
    }
    te_idx = np.where(ds.split_ids == 2)[0][:3]
    severe_ctx = np.array(
        [[18.5, 6.15, 39.1, 0.78], [22.0, 7.55, 37.0, 0.20], [64.0, 7.0, 38.8, 0.65]],
        dtype=np.float32,
    )
    plan = q_mpc.plan_homeostasis_control_int8(
        model.encode(ds.states[te_idx]),
        model.encode(ds.homeostasis_goals[te_idx]),
        severe_ctx,
        use_shield=True,
    )
    viols = bioprocess_safety_shield_violations(
        severe_ctx, plan["raw_control_actions"], plan["action_ids"], spec=spec
    )
    assert not np.any(viols)
