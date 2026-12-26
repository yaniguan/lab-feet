"""NVIDIA Isaac Sim Microduck Onboarding, SimReady Locomotion SIL, Synthetic Data & W8A8 ONNX Exporter.

Implements the three-stage virtual-world robotics pipeline for Auto-Lab's L0 bipedal courier
robot (**Microduck**, 14-DoF wet-lab sample courier):

1. **Step 1 - Import Microduck Robot (URDF -> OpenUSD `#usda 1.0` + Virtual Stand Calibration)**:
   - Deterministic 14-DoF Microduck URDF generator (`build_microduck_urdf_xml`) and XML parser
     (`parse_microduck_urdf`) covering 12 leg joints (`hip_yaw`, `hip_roll`, `hip_pitch`,
     `knee_pitch`, `ankle_pitch`, `ankle_roll` x 2) + 2 head pan/tilt joints (`head_yaw`,
     `head_pitch`) + fixed wet-lab dorsal 4-vial rack and sensor frames (`torso_imu`,
     `head_tof_depth`, `foot_contact_L`, `foot_contact_R`).
   - Spec-compliant ASCII OpenUSD (`#usda 1.0`) articulation emitter (`emit_microduck_usd_stage`)
     with `UsdPhysics.ArticulationRootAPI` (`PhysicsArticulationRootAPI`), `RevoluteJoint` degree
     limits (`PhysicsRevoluteJoint`), PD `DriveAPI` stiffness/damping (`PhysicsDriveAPI:angular`),
     rigid-body mass/inertia (`PhysicsRigidBodyAPI`, `PhysicsMassAPI`), and sensor prims.
   - Virtual Calibration Stand "Snap-to-Limits" joint clamping sweep and full 3D `SE(3)` Forward
     Kinematics (`FK`) + 6-DoF analytical leg Inverse Kinematics (`IK`) + Static Center-of-Mass
     (`CoM`) convex support-polygon stability check (`run_virtual_stand_calibration`).

2. **Step 2 - SimReady Obstacle & Wet-Lab Corridor Scene**:
   - Populates the OpenUSD stage (`populate_simready_lab_scene`) with physically parameterized
     SimReady assets carrying `UsdPhysics` mass, static/dynamic friction, collision geometry,
     PBR `UsdPreviewSurface` materials, and Replicator `Semantics.SemanticsAPI` (`SemanticsAPI:class`)
     class labels:
     `lab_corridor_floor`, `calibration_stand`, `simready_hazard_cone`, `reagent_trolley`, and
     `bench_dock_beacon`.

3. **Step 3 - Stack-in-the-Loop (SIL) Locomotion, Synthetic Sensor Data & W8A8 ONNX Sim-to-Real**:
   - Closed-loop 3D Linear Inverted Pendulum (`LIPM`) + Zero-Moment-Point (`ZMP`) + 14-DoF
     Footstep PD gait controller fused with simulated 13-ray panoramic `head_tof_depth` raycasting
     and 6-axis `torso_imu` feedback, guarded by the causal predictive **Vial-Slosh Acceleration
     Shield** (`VialSloshShield`, Bessel fundamental-mode free-surface meniscus wave observer +
     active anti-slosh damping + jerk/tilt/friction-cone/ToF swept-tube barrier).
   - Domain-randomized **Synthetic Sensor Data Generator** (`generate_synthetic_locomotion_dataset`)
     randomizing floor friction, 4-vial payload mass, IMU bias/noise, ToF ray dropout, and SimReady
     obstacle layouts (with DAgger-style off-track recovery coverage on `train`) to produce
     episode-disjoint `train`, `val`, and `ood_test` splits of
     `(tof_rays, imu_6d, joint_q_dq, goal_heading, safe_action)`.
   - **Sim-to-Real Policy Training & Quantized `W8A8` / `ONNX` Export**
     (`train_and_export_sim2real_policy` + `evaluate_closed_loop_sim2real`), serializing the trained
     policy via `lab_feet`'s native `QuantizedModel` (`W8A8`), `opset >= 21` `qlinear` (`MatMulInteger`) `.onnx`
     `ModelProto`, `.lft1` edge binary, and C99 fixed-point verification.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from .export_c import simulate_c99_fixed_point
from .export_onnx import (
    evaluate_quantized_graph,
    export_quantized_graph,
    export_quantized_onnx,
)
from .quantize import (
    QuantizedModel,
    max_safe_int32_fan_in,
    quantize_model,
    verify_int32_mac_bound,
)
from .runtime import forward, fp32_bytes, get_layers, n_params
from .serialize import save_quantized_binary

GRAVITY_MPS2: float = 9.81
BESSEL_J1_PRIME_ROOT: float = 1.8411837813406593  # First positive root of J_1'(xi) = 0

REQUIRED_SENSOR_FRAMES: tuple[str, ...] = (
    "torso_imu",
    "head_tof_depth",
    "foot_contact_L",
    "foot_contact_R",
)

REQUIRED_SIMREADY_SEMANTIC_CLASSES: tuple[str, ...] = (
    "lab_corridor_floor",
    "calibration_stand",
    "simready_hazard_cone",
    "reagent_trolley",
    "bench_dock_beacon",
)

MICRODUCK_JOINT_ORDER: tuple[str, ...] = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee_pitch",
    "left_ankle_pitch",
    "left_ankle_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee_pitch",
    "right_ankle_pitch",
    "right_ankle_roll",
    "head_yaw",
    "head_pitch",
)

# Physical kinematic dimensions (meters) of the 14-DoF Microduck wet-lab courier biped
HIP_LATERAL_OFFSET_M: float = 0.055
HIP_YAW_Z_OFFSET_M: float = -0.045
HIP_ROLL_Z_OFFSET_M: float = -0.015
THIGH_LENGTH_M: float = 0.100
SHANK_LENGTH_M: float = 0.100
FOOT_SOLE_Z_OFFSET_M: float = -0.016
FOOT_LENGTH_M: float = 0.112
FOOT_WIDTH_M: float = 0.064
FOOT_CENTER_X_M: float = 0.010
ROBOT_BODY_RADIUS_M: float = 0.105
TOF_FORWARD_MOUNT_X_M: float = 0.080

DEFAULT_URDF_RESOURCE_PATH: Path = (
    Path(__file__).resolve().parent / "resources" / "microduck_biped.urdf"
)


# ---------------------------------------------------------------------------
# SE(3) & Geometry Utilities
# ---------------------------------------------------------------------------


def _rot_x(angle_rad: float) -> np.ndarray:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.array(
        [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
        dtype=np.float64,
    )


def _rot_y(angle_rad: float) -> np.ndarray:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.array(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        dtype=np.float64,
    )


def _rot_z(angle_rad: float) -> np.ndarray:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.array(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _rpy_to_matrix(rpy: tuple[float, float, float]) -> np.ndarray:
    roll, pitch, yaw = rpy
    return _rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll)


def _axis_angle_to_matrix(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(ax))
    if norm < 1e-12 or abs(angle_rad) < 1e-15:
        return np.eye(3, dtype=np.float64)
    ux, uy, uz = ax / norm
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    omc = 1.0 - c
    return np.array(
        [
            [c + ux * ux * omc, ux * uy * omc - uz * s, ux * uz * omc + uy * s],
            [uy * ux * omc + uz * s, c + uy * uy * omc, uy * uz * omc - ux * s],
            [uz * ux * omc - uy * s, uz * uy * omc + ux * s, c + uz * uz * omc],
        ],
        dtype=np.float64,
    )


def _make_se3(rot: np.ndarray, pos: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rot
    T[:3, 3] = np.asarray(pos, dtype=np.float64)
    return T


def _wrap_angle(angle_rad: float) -> float:
    return float((angle_rad + math.pi) % (2.0 * math.pi) - math.pi)


def _convex_hull_2d(points_xy: np.ndarray) -> np.ndarray:
    """Monotone-chain 2D convex hull returning vertices in counter-clockwise order."""
    pts = sorted({(round(float(p[0]), 9), round(float(p[1]), 9)) for p in points_xy})
    if len(pts) <= 2:
        return np.asarray(pts, dtype=np.float64)

    def cross(
        o: tuple[float, float],
        a: tuple[float, float],
        b: tuple[float, float],
    ) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)

    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)

    hull = lower[:-1] + upper[:-1]
    return np.asarray(hull, dtype=np.float64)


def signed_support_polygon_margin(point_xy: np.ndarray, hull_ccw: np.ndarray) -> float:
    """Signed inward distance (meters) from `point_xy` to a CCW convex polygon `hull_ccw`."""
    if hull_ccw.shape[0] < 3:
        return -1.0
    px, py = float(point_xy[0]), float(point_xy[1])
    min_inward = float("inf")
    n_verts = hull_ccw.shape[0]
    for i in range(n_verts):
        ax, ay = float(hull_ccw[i, 0]), float(hull_ccw[i, 1])
        bx, by = float(hull_ccw[(i + 1) % n_verts, 0]), float(hull_ccw[(i + 1) % n_verts, 1])
        ex, ey = bx - ax, by - ay
        edge_len = math.hypot(ex, ey)
        if edge_len < 1e-12:
            continue
        signed_edge_dist = (-(ey) * (px - ax) + (ex) * (py - ay)) / edge_len
        min_inward = min(min_inward, signed_edge_dist)
    return float(min_inward)


# ---------------------------------------------------------------------------
# Step 1: 14-DoF Microduck URDF Generator, Parser & OpenUSD Stage Emitter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MicroduckLinkSpec:
    name: str
    mass_kg: float
    com_xyz: tuple[float, float, float]
    inertia_diag: tuple[float, float, float]
    geom_type: Literal["box", "cylinder", "sphere"]
    geom_dims: tuple[float, ...]
    geom_origin_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rgba: tuple[float, float, float, float] = (0.94, 0.76, 0.16, 1.0)
    is_sensor_frame: bool = False


@dataclass(frozen=True)
class MicroduckJointSpec:
    name: str
    joint_type: Literal["revolute", "fixed"]
    parent: str
    child: str
    origin_xyz: tuple[float, float, float]
    origin_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    lower_rad: float = 0.0
    upper_rad: float = 0.0
    effort_nm: float = 0.0
    velocity_rad_s: float = 0.0
    damping_nms_rad: float = 0.08
    friction_nm: float = 0.02
    drive_kp: float = 24.0
    drive_kd: float = 1.10


@dataclass(frozen=True)
class MicroduckRobotSpec:
    robot_name: str
    root_link: str
    links: tuple[MicroduckLinkSpec, ...]
    joints: tuple[MicroduckJointSpec, ...]
    actuated_joint_names: tuple[str, ...]
    sensor_frames: tuple[str, ...]
    total_mass_kg: float

    def link_map(self) -> dict[str, MicroduckLinkSpec]:
        return {lnk.name: lnk for lnk in self.links}

    def joint_map(self) -> dict[str, MicroduckJointSpec]:
        return {jnt.name: jnt for jnt in self.joints}

    def actuated_joints(self) -> tuple[MicroduckJointSpec, ...]:
        jmap = self.joint_map()
        return tuple(jmap[name] for name in self.actuated_joint_names)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _canonical_microduck_specs() -> tuple[tuple[MicroduckLinkSpec, ...], tuple[MicroduckJointSpec, ...]]:
    """Construct canonical 14-DoF Microduck link and joint definitions."""
    duck_yellow = (0.95, 0.77, 0.14, 1.0)
    duck_orange = (0.93, 0.46, 0.10, 1.0)
    carbon_dark = (0.18, 0.20, 0.24, 1.0)
    sensor_cyan = (0.12, 0.68, 0.88, 1.0)
    vial_teal = (0.16, 0.62, 0.52, 1.0)

    links: list[MicroduckLinkSpec] = [
        MicroduckLinkSpec(
            name="base_torso",
            mass_kg=0.920,
            com_xyz=(0.004, 0.0, 0.012),
            inertia_diag=(0.00245, 0.00265, 0.00230),
            geom_type="box",
            geom_dims=(0.130, 0.116, 0.110),
            geom_origin_xyz=(0.0, 0.0, 0.010),
            rgba=duck_yellow,
        ),
        MicroduckLinkSpec(
            name="vial_rack_link",
            mass_kg=0.120,
            com_xyz=(0.0, 0.0, 0.020),
            inertia_diag=(0.00018, 0.00020, 0.00022),
            geom_type="box",
            geom_dims=(0.078, 0.078, 0.048),
            geom_origin_xyz=(0.0, 0.0, 0.024),
            rgba=vial_teal,
        ),
        MicroduckLinkSpec(
            name="torso_imu",
            mass_kg=0.008,
            com_xyz=(0.0, 0.0, 0.0),
            inertia_diag=(1.0e-6, 1.0e-6, 1.0e-6),
            geom_type="box",
            geom_dims=(0.018, 0.018, 0.008),
            rgba=sensor_cyan,
            is_sensor_frame=True,
        ),
        MicroduckLinkSpec(
            name="head_neck_link",
            mass_kg=0.075,
            com_xyz=(0.0, 0.0, 0.018),
            inertia_diag=(4.5e-5, 4.5e-5, 3.2e-5),
            geom_type="cylinder",
            geom_dims=(0.020, 0.040),
            geom_origin_xyz=(0.0, 0.0, 0.020),
            rgba=carbon_dark,
        ),
        MicroduckLinkSpec(
            name="head_link",
            mass_kg=0.115,
            com_xyz=(0.012, 0.0, 0.010),
            inertia_diag=(9.5e-5, 1.15e-4, 1.10e-4),
            geom_type="sphere",
            geom_dims=(0.044,),
            geom_origin_xyz=(0.008, 0.0, 0.012),
            rgba=duck_yellow,
        ),
        MicroduckLinkSpec(
            name="head_tof_depth",
            mass_kg=0.012,
            com_xyz=(0.0, 0.0, 0.0),
            inertia_diag=(1.5e-6, 1.8e-6, 1.8e-6),
            geom_type="box",
            geom_dims=(0.026, 0.042, 0.014),
            rgba=duck_orange,
            is_sensor_frame=True,
        ),
    ]

    joints: list[MicroduckJointSpec] = [
        MicroduckJointSpec(
            name="vial_rack_joint",
            joint_type="fixed",
            parent="base_torso",
            child="vial_rack_link",
            origin_xyz=(-0.016, 0.0, 0.065),
        ),
        MicroduckJointSpec(
            name="torso_imu_joint",
            joint_type="fixed",
            parent="base_torso",
            child="torso_imu",
            origin_xyz=(0.0, 0.0, 0.010),
        ),
        MicroduckJointSpec(
            name="head_yaw",
            joint_type="revolute",
            parent="base_torso",
            child="head_neck_link",
            origin_xyz=(0.028, 0.0, 0.065),
            axis=(0.0, 0.0, 1.0),
            lower_rad=-1.20,
            upper_rad=1.20,
            effort_nm=1.8,
            velocity_rad_s=8.0,
            damping_nms_rad=0.05,
            drive_kp=12.0,
            drive_kd=0.55,
        ),
        MicroduckJointSpec(
            name="head_pitch",
            joint_type="revolute",
            parent="head_neck_link",
            child="head_link",
            origin_xyz=(0.0, 0.0, 0.038),
            axis=(0.0, 1.0, 0.0),
            lower_rad=-0.50,
            upper_rad=0.55,
            effort_nm=1.8,
            velocity_rad_s=8.0,
            damping_nms_rad=0.05,
            drive_kp=12.0,
            drive_kd=0.55,
        ),
        MicroduckJointSpec(
            name="head_tof_joint",
            joint_type="fixed",
            parent="head_link",
            child="head_tof_depth",
            origin_xyz=(0.052, 0.0, 0.006),
        ),
    ]

    for side, sgn, contact_name in (
        ("left", 1.0, "foot_contact_L"),
        ("right", -1.0, "foot_contact_R"),
    ):
        links.extend(
            [
                MicroduckLinkSpec(
                    name=f"{side}_hip_yaw_link",
                    mass_kg=0.080,
                    com_xyz=(0.0, 0.0, -0.008),
                    inertia_diag=(4.2e-5, 4.2e-5, 3.6e-5),
                    geom_type="cylinder",
                    geom_dims=(0.018, 0.024),
                    geom_origin_xyz=(0.0, 0.0, -0.008),
                    rgba=carbon_dark,
                ),
                MicroduckLinkSpec(
                    name=f"{side}_hip_roll_link",
                    mass_kg=0.095,
                    com_xyz=(0.0, 0.0, 0.0),
                    inertia_diag=(5.4e-5, 5.0e-5, 4.8e-5),
                    geom_type="box",
                    geom_dims=(0.034, 0.032, 0.030),
                    rgba=carbon_dark,
                ),
                MicroduckLinkSpec(
                    name=f"{side}_thigh_link",
                    mass_kg=0.210,
                    com_xyz=(0.0, 0.0, -0.050),
                    inertia_diag=(2.6e-4, 2.7e-4, 6.5e-5),
                    geom_type="cylinder",
                    geom_dims=(0.017, THIGH_LENGTH_M),
                    geom_origin_xyz=(0.0, 0.0, -0.5 * THIGH_LENGTH_M),
                    rgba=duck_yellow,
                ),
                MicroduckLinkSpec(
                    name=f"{side}_shank_link",
                    mass_kg=0.175,
                    com_xyz=(0.0, 0.0, -0.050),
                    inertia_diag=(2.1e-4, 2.2e-4, 5.2e-5),
                    geom_type="cylinder",
                    geom_dims=(0.015, SHANK_LENGTH_M),
                    geom_origin_xyz=(0.0, 0.0, -0.5 * SHANK_LENGTH_M),
                    rgba=carbon_dark,
                ),
                MicroduckLinkSpec(
                    name=f"{side}_ankle_link",
                    mass_kg=0.065,
                    com_xyz=(0.0, 0.0, 0.0),
                    inertia_diag=(3.2e-5, 3.4e-5, 3.0e-5),
                    geom_type="sphere",
                    geom_dims=(0.016,),
                    rgba=carbon_dark,
                ),
                MicroduckLinkSpec(
                    name=f"{side}_foot_link",
                    mass_kg=0.125,
                    com_xyz=(FOOT_CENTER_X_M, 0.0, 0.5 * FOOT_SOLE_Z_OFFSET_M),
                    inertia_diag=(5.8e-5, 1.48e-4, 1.85e-4),
                    geom_type="box",
                    geom_dims=(FOOT_LENGTH_M, FOOT_WIDTH_M, abs(FOOT_SOLE_Z_OFFSET_M)),
                    geom_origin_xyz=(FOOT_CENTER_X_M, 0.0, 0.5 * FOOT_SOLE_Z_OFFSET_M),
                    rgba=duck_orange,
                ),
                MicroduckLinkSpec(
                    name=contact_name,
                    mass_kg=0.005,
                    com_xyz=(0.0, 0.0, 0.0),
                    inertia_diag=(1.0e-6, 1.0e-6, 1.0e-6),
                    geom_type="box",
                    geom_dims=(0.090, 0.050, 0.002),
                    rgba=sensor_cyan,
                    is_sensor_frame=True,
                ),
            ]
        )

        joints.extend(
            [
                MicroduckJointSpec(
                    name=f"{side}_hip_yaw",
                    joint_type="revolute",
                    parent="base_torso",
                    child=f"{side}_hip_yaw_link",
                    origin_xyz=(0.0, sgn * HIP_LATERAL_OFFSET_M, HIP_YAW_Z_OFFSET_M),
                    axis=(0.0, 0.0, 1.0),
                    lower_rad=-0.60,
                    upper_rad=0.60,
                    effort_nm=4.5,
                    velocity_rad_s=10.0,
                    drive_kp=28.0,
                    drive_kd=1.20,
                ),
                MicroduckJointSpec(
                    name=f"{side}_hip_roll",
                    joint_type="revolute",
                    parent=f"{side}_hip_yaw_link",
                    child=f"{side}_hip_roll_link",
                    origin_xyz=(0.0, 0.0, HIP_ROLL_Z_OFFSET_M),
                    axis=(1.0, 0.0, 0.0),
                    lower_rad=-0.50,
                    upper_rad=0.50,
                    effort_nm=5.5,
                    velocity_rad_s=10.0,
                    drive_kp=34.0,
                    drive_kd=1.40,
                ),
                MicroduckJointSpec(
                    name=f"{side}_hip_pitch",
                    joint_type="revolute",
                    parent=f"{side}_hip_roll_link",
                    child=f"{side}_thigh_link",
                    origin_xyz=(0.0, 0.0, 0.0),
                    axis=(0.0, 1.0, 0.0),
                    lower_rad=-1.15,
                    upper_rad=0.95,
                    effort_nm=6.5,
                    velocity_rad_s=12.0,
                    drive_kp=36.0,
                    drive_kd=1.50,
                ),
                MicroduckJointSpec(
                    name=f"{side}_knee_pitch",
                    joint_type="revolute",
                    parent=f"{side}_thigh_link",
                    child=f"{side}_shank_link",
                    origin_xyz=(0.0, 0.0, -THIGH_LENGTH_M),
                    axis=(0.0, 1.0, 0.0),
                    lower_rad=0.05,
                    upper_rad=1.85,
                    effort_nm=7.5,
                    velocity_rad_s=12.0,
                    drive_kp=38.0,
                    drive_kd=1.55,
                ),
                MicroduckJointSpec(
                    name=f"{side}_ankle_pitch",
                    joint_type="revolute",
                    parent=f"{side}_shank_link",
                    child=f"{side}_ankle_link",
                    origin_xyz=(0.0, 0.0, -SHANK_LENGTH_M),
                    axis=(0.0, 1.0, 0.0),
                    lower_rad=-0.85,
                    upper_rad=0.85,
                    effort_nm=5.0,
                    velocity_rad_s=12.0,
                    drive_kp=30.0,
                    drive_kd=1.25,
                ),
                MicroduckJointSpec(
                    name=f"{side}_ankle_roll",
                    joint_type="revolute",
                    parent=f"{side}_ankle_link",
                    child=f"{side}_foot_link",
                    origin_xyz=(0.0, 0.0, 0.0),
                    axis=(1.0, 0.0, 0.0),
                    lower_rad=-0.50,
                    upper_rad=0.50,
                    effort_nm=4.5,
                    velocity_rad_s=10.0,
                    drive_kp=28.0,
                    drive_kd=1.20,
                ),
                MicroduckJointSpec(
                    name=f"{contact_name}_joint",
                    joint_type="fixed",
                    parent=f"{side}_foot_link",
                    child=contact_name,
                    origin_xyz=(FOOT_CENTER_X_M, 0.0, FOOT_SOLE_Z_OFFSET_M),
                ),
            ]
        )

    return tuple(links), tuple(joints)


def _fmt_vec3(v: tuple[float, float, float]) -> str:
    return f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}"


def build_microduck_urdf_xml(robot_name: str = "microduck_biped") -> str:
    """Generate the canonical 14-DoF Microduck URDF XML ready for Isaac Sim's URDF Importer."""
    links, joints = _canonical_microduck_specs()
    lines: list[str] = [
        '<?xml version="1.0" encoding="utf-8"?>',
        f'<robot name="{robot_name}">',
    ]

    for lnk in links:
        ixx, iyy, izz = lnk.inertia_diag
        r, g, b, a = lnk.rgba
        if lnk.geom_type == "box":
            gx, gy, gz = lnk.geom_dims
            geom_tag = f'<box size="{gx:.6f} {gy:.6f} {gz:.6f}"/>'
        elif lnk.geom_type == "cylinder":
            rad, length = lnk.geom_dims
            geom_tag = f'<cylinder radius="{rad:.6f}" length="{length:.6f}"/>'
        else:
            (rad,) = lnk.geom_dims
            geom_tag = f'<sphere radius="{rad:.6f}"/>'

        lines.extend(
            [
                f'  <link name="{lnk.name}">',
                "    <inertial>",
                f'      <origin xyz="{_fmt_vec3(lnk.com_xyz)}" rpy="0.000000 0.000000 0.000000"/>',
                f'      <mass value="{lnk.mass_kg:.6f}"/>',
                (
                    f'      <inertia ixx="{ixx:.8f}" ixy="0.0" ixz="0.0" '
                    f'iyy="{iyy:.8f}" iyz="0.0" izz="{izz:.8f}"/>'
                ),
                "    </inertial>",
                "    <visual>",
                f'      <origin xyz="{_fmt_vec3(lnk.geom_origin_xyz)}" rpy="0.000000 0.000000 0.000000"/>',
                f"      <geometry>{geom_tag}</geometry>",
                f'      <material name="{lnk.name}_mat"><color rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/></material>',
                "    </visual>",
                "    <collision>",
                f'      <origin xyz="{_fmt_vec3(lnk.geom_origin_xyz)}" rpy="0.000000 0.000000 0.000000"/>',
                f"      <geometry>{geom_tag}</geometry>",
                "    </collision>",
                "  </link>",
            ]
        )

    for jnt in joints:
        lines.extend(
            [
                f'  <joint name="{jnt.name}" type="{jnt.joint_type}">',
                f'    <parent link="{jnt.parent}"/>',
                f'    <child link="{jnt.child}"/>',
                f'    <origin xyz="{_fmt_vec3(jnt.origin_xyz)}" rpy="{_fmt_vec3(jnt.origin_rpy)}"/>',
            ]
        )
        if jnt.joint_type == "revolute":
            lines.extend(
                [
                    f'    <axis xyz="{_fmt_vec3(jnt.axis)}"/>',
                    (
                        f'    <limit lower="{jnt.lower_rad:.6f}" upper="{jnt.upper_rad:.6f}" '
                        f'effort="{jnt.effort_nm:.4f}" velocity="{jnt.velocity_rad_s:.4f}"/>'
                    ),
                    f'    <dynamics damping="{jnt.damping_nms_rad:.4f}" friction="{jnt.friction_nm:.4f}"/>',
                    (
                        f'    <isaac_drive kp="{jnt.drive_kp:.4f}" kd="{jnt.drive_kd:.4f}" '
                        f'max_force="{jnt.effort_nm:.4f}"/>'
                    ),
                ]
            )
        lines.append("  </joint>")

    lines.append("</robot>")
    return "\n".join(lines) + "\n"


def load_microduck_urdf_xml(urdf_path: str | Path | None = None) -> str:
    """Load Microduck URDF XML from disk resource (or generate deterministically if absent)."""
    target = DEFAULT_URDF_RESOURCE_PATH if urdf_path is None else Path(urdf_path)
    if target.is_file():
        return target.read_text(encoding="utf-8")
    if urdf_path is not None:
        raise FileNotFoundError(f"Microduck URDF file not found at {target}")
    return build_microduck_urdf_xml()


def _parse_vec3_attr(
    raw: str | None,
    default: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[float, float, float]:
    if not raw:
        return default
    parts = [float(tok) for tok in raw.strip().split()]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 floats in URDF vector attribute, got {raw!r}.")
    return (parts[0], parts[1], parts[2])


def parse_microduck_urdf(urdf_xml: str | None = None) -> MicroduckRobotSpec:
    """Parse and physically validate a 14-DoF Microduck URDF XML document."""
    xml_text = load_microduck_urdf_xml() if urdf_xml is None else urdf_xml
    root = ET.fromstring(xml_text)
    if root.tag != "robot":
        raise ValueError(f"Expected root tag <robot>, got <{root.tag}>.")
    robot_name = root.attrib.get("name", "microduck_biped")

    parsed_links: list[MicroduckLinkSpec] = []
    for link_el in root.findall("link"):
        lname = link_el.attrib["name"]
        inertial_el = link_el.find("inertial")
        if inertial_el is None:
            raise ValueError(f"Link {lname!r} is missing required <inertial> block.")
        mass_el = inertial_el.find("mass")
        inertia_el = inertial_el.find("inertia")
        origin_el = inertial_el.find("origin")
        if mass_el is None or inertia_el is None:
            raise ValueError(f"Link {lname!r} has incomplete <inertial> mass/inertia tags.")
        mass_val = float(mass_el.attrib["value"])
        if mass_val <= 0.0:
            raise ValueError(f"Link {lname!r} must have strictly positive mass, got {mass_val}.")
        ixx = float(inertia_el.attrib["ixx"])
        iyy = float(inertia_el.attrib["iyy"])
        izz = float(inertia_el.attrib["izz"])
        if min(ixx, iyy, izz) <= 0.0:
            raise ValueError(f"Link {lname!r} has non-positive principal inertia {(ixx, iyy, izz)}.")
        if not (ixx + iyy >= izz * 0.99 and ixx + izz >= iyy * 0.99 and iyy + izz >= ixx * 0.99):
            raise ValueError(f"Link {lname!r} inertia {(ixx, iyy, izz)} violates triangle inequality.")
        com_xyz = _parse_vec3_attr(origin_el.attrib.get("xyz") if origin_el is not None else None)

        geom_type: Literal["box", "cylinder", "sphere"] = "box"
        geom_dims: tuple[float, ...] = (0.02, 0.02, 0.02)
        geom_origin = (0.0, 0.0, 0.0)
        rgba = (0.9, 0.75, 0.15, 1.0)
        vis_el = link_el.find("visual")
        if vis_el is not None:
            vo = vis_el.find("origin")
            if vo is not None:
                geom_origin = _parse_vec3_attr(vo.attrib.get("xyz"))
            g_el = vis_el.find("geometry")
            if g_el is not None:
                box_el = g_el.find("box")
                cyl_el = g_el.find("cylinder")
                sph_el = g_el.find("sphere")
                if box_el is not None:
                    geom_type = "box"
                    geom_dims = _parse_vec3_attr(box_el.attrib["size"])
                elif cyl_el is not None:
                    geom_type = "cylinder"
                    geom_dims = (float(cyl_el.attrib["radius"]), float(cyl_el.attrib["length"]))
                elif sph_el is not None:
                    geom_type = "sphere"
                    geom_dims = (float(sph_el.attrib["radius"]),)
            mat_el = vis_el.find("material")
            if mat_el is not None:
                col_el = mat_el.find("color")
                if col_el is not None and "rgba" in col_el.attrib:
                    cparts = [float(x) for x in col_el.attrib["rgba"].split()]
                    if len(cparts) == 4:
                        rgba = (cparts[0], cparts[1], cparts[2], cparts[3])

        parsed_links.append(
            MicroduckLinkSpec(
                name=lname,
                mass_kg=mass_val,
                com_xyz=com_xyz,
                inertia_diag=(ixx, iyy, izz),
                geom_type=geom_type,
                geom_dims=geom_dims,
                geom_origin_xyz=geom_origin,
                rgba=rgba,
                is_sensor_frame=(lname in REQUIRED_SENSOR_FRAMES),
            )
        )

    link_names = {lnk.name for lnk in parsed_links}
    parsed_joints: list[MicroduckJointSpec] = []
    child_links: set[str] = set()

    for j_el in root.findall("joint"):
        jname = j_el.attrib["name"]
        jtype_raw = j_el.attrib["type"]
        if jtype_raw not in ("revolute", "fixed"):
            raise ValueError(f"Unsupported URDF joint type {jtype_raw!r} on joint {jname!r}.")
        jtype: Literal["revolute", "fixed"] = "revolute" if jtype_raw == "revolute" else "fixed"
        parent_el = j_el.find("parent")
        child_el = j_el.find("child")
        if parent_el is None or child_el is None:
            raise ValueError(f"Joint {jname!r} missing <parent> or <child>.")
        parent_name = parent_el.attrib["link"]
        child_name = child_el.attrib["link"]
        if parent_name not in link_names or child_name not in link_names:
            raise ValueError(f"Joint {jname!r} references unknown link ({parent_name} -> {child_name}).")
        if child_name in child_links:
            raise ValueError(f"Kinematic tree cycle/multi-parent detected at child link {child_name!r}.")
        child_links.add(child_name)

        orig_el = j_el.find("origin")
        orig_xyz = _parse_vec3_attr(orig_el.attrib.get("xyz") if orig_el is not None else None)
        orig_rpy = _parse_vec3_attr(orig_el.attrib.get("rpy") if orig_el is not None else None)

        axis = (0.0, 0.0, 1.0)
        lower_rad = 0.0
        upper_rad = 0.0
        effort_nm = 0.0
        vel_rad_s = 0.0
        damping = 0.08
        friction = 0.02
        drive_kp = 28.0
        drive_kd = 1.20

        if jtype == "revolute":
            ax_el = j_el.find("axis")
            if ax_el is not None:
                axis = _parse_vec3_attr(ax_el.attrib.get("xyz"), default=(0.0, 0.0, 1.0))
            lim_el = j_el.find("limit")
            if lim_el is None:
                raise ValueError(f"Revolute joint {jname!r} is missing <limit>.")
            lower_rad = float(lim_el.attrib["lower"])
            upper_rad = float(lim_el.attrib["upper"])
            effort_nm = float(lim_el.attrib["effort"])
            vel_rad_s = float(lim_el.attrib["velocity"])
            if not (lower_rad < upper_rad):
                raise ValueError(f"Joint {jname!r} has invalid limits [{lower_rad}, {upper_rad}].")
            if effort_nm <= 0.0 or vel_rad_s <= 0.0:
                raise ValueError(f"Joint {jname!r} must have positive effort and velocity limits.")
            dyn_el = j_el.find("dynamics")
            if dyn_el is not None:
                damping = float(dyn_el.attrib.get("damping", damping))
                friction = float(dyn_el.attrib.get("friction", friction))
            drv_el = j_el.find("isaac_drive")
            if drv_el is not None:
                drive_kp = float(drv_el.attrib.get("kp", drive_kp))
                drive_kd = float(drv_el.attrib.get("kd", drive_kd))

        parsed_joints.append(
            MicroduckJointSpec(
                name=jname,
                joint_type=jtype,
                parent=parent_name,
                child=child_name,
                origin_xyz=orig_xyz,
                origin_rpy=orig_rpy,
                axis=axis,
                lower_rad=lower_rad,
                upper_rad=upper_rad,
                effort_nm=effort_nm,
                velocity_rad_s=vel_rad_s,
                damping_nms_rad=damping,
                friction_nm=friction,
                drive_kp=drive_kp,
                drive_kd=drive_kd,
            )
        )

    roots = sorted(link_names - child_links)
    if len(roots) != 1:
        raise ValueError(f"URDF must have exactly 1 root link, found {roots}.")

    rev_names = [j.name for j in parsed_joints if j.joint_type == "revolute"]
    if len(rev_names) != 14:
        raise ValueError(f"Expected 14 actuated revolute DoFs on Microduck, found {len(rev_names)}.")

    if set(rev_names) == set(MICRODUCK_JOINT_ORDER):
        ordered_actuated = MICRODUCK_JOINT_ORDER
    else:
        ordered_actuated = tuple(rev_names)

    for req_sensor in REQUIRED_SENSOR_FRAMES:
        if req_sensor not in link_names:
            raise ValueError(f"Microduck URDF missing required sensor frame {req_sensor!r}.")

    total_mass = float(sum(lnk.mass_kg for lnk in parsed_links))
    return MicroduckRobotSpec(
        robot_name=robot_name,
        root_link=roots[0],
        links=tuple(parsed_links),
        joints=tuple(parsed_joints),
        actuated_joint_names=ordered_actuated,
        sensor_frames=REQUIRED_SENSOR_FRAMES,
        total_mass_kg=total_mass,
    )


def nominal_crouch_joint_positions(knee_bend_rad: float = 0.70) -> np.ndarray:
    """Return balanced 14-DoF flat-footed crouch joint vector `q` (radians) in `MICRODUCK_JOINT_ORDER`."""
    if not (0.12 <= knee_bend_rad <= 1.40):
        raise ValueError(f"knee_bend_rad must lie in [0.12, 1.40], got {knee_bend_rad}.")
    half = 0.5 * float(knee_bend_rad)
    q = np.zeros(len(MICRODUCK_JOINT_ORDER), dtype=np.float64)
    q[2] = -half
    q[3] = float(knee_bend_rad)
    q[4] = -half
    q[8] = -half
    q[9] = float(knee_bend_rad)
    q[10] = -half
    q[12] = 0.0
    q[13] = 0.12
    return q


def compute_forward_kinematics(
    robot: MicroduckRobotSpec,
    q: np.ndarray,
    *,
    base_pos_xyz: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.263870),
    base_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
    extra_payload_kg: float = 0.0,
) -> dict[str, Any]:
    """Compute exact 3D `SE(3)` link transforms, whole-body CoM, and foot sole contact polygons."""
    q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
    if q_arr.size != len(robot.actuated_joint_names):
        raise ValueError(
            f"Expected {len(robot.actuated_joint_names)} joint angles, got {q_arr.size}."
        )
    q_by_name = {name: float(q_arr[idx]) for idx, name in enumerate(robot.actuated_joint_names)}

    transforms: dict[str, np.ndarray] = {
        robot.root_link: _make_se3(_rpy_to_matrix(base_rpy), base_pos_xyz),
    }

    pending = list(robot.joints)
    max_iters = len(pending) + 2
    for _ in range(max_iters):
        if not pending:
            break
        next_pending: list[MicroduckJointSpec] = []
        for jnt in pending:
            if jnt.parent not in transforms:
                next_pending.append(jnt)
                continue
            T_parent = transforms[jnt.parent]
            T_origin = _make_se3(_rpy_to_matrix(jnt.origin_rpy), jnt.origin_xyz)
            if jnt.joint_type == "revolute":
                angle = q_by_name[jnt.name]
                T_rot = _make_se3(_axis_angle_to_matrix(jnt.axis, angle), (0.0, 0.0, 0.0))
                transforms[jnt.child] = T_parent @ T_origin @ T_rot
            else:
                transforms[jnt.child] = T_parent @ T_origin
        pending = next_pending

    if pending:
        unresolved = [j.name for j in pending]
        raise RuntimeError(f"Unresolved kinematic joints in FK: {unresolved}")

    weighted_pos = np.zeros(3, dtype=np.float64)
    total_mass = 0.0
    link_com_world: dict[str, np.ndarray] = {}
    for lnk in robot.links:
        T_lnk = transforms[lnk.name]
        p_com = T_lnk[:3, :3] @ np.asarray(lnk.com_xyz, dtype=np.float64) + T_lnk[:3, 3]
        eff_mass = lnk.mass_kg + (
            max(0.0, float(extra_payload_kg)) if lnk.name == "vial_rack_link" else 0.0
        )
        link_com_world[lnk.name] = p_com
        weighted_pos += eff_mass * p_com
        total_mass += eff_mass

    com_world = weighted_pos / max(total_mass, 1e-12)

    dx_front = FOOT_CENTER_X_M + 0.5 * FOOT_LENGTH_M
    dx_back = FOOT_CENTER_X_M - 0.5 * FOOT_LENGTH_M
    dy_half = 0.5 * FOOT_WIDTH_M
    local_sole_corners = np.array(
        [
            [dx_back, -dy_half, FOOT_SOLE_Z_OFFSET_M],
            [dx_front, -dy_half, FOOT_SOLE_Z_OFFSET_M],
            [dx_front, dy_half, FOOT_SOLE_Z_OFFSET_M],
            [dx_back, dy_half, FOOT_SOLE_Z_OFFSET_M],
        ],
        dtype=np.float64,
    )

    foot_corners_world: dict[str, np.ndarray] = {}
    for side in ("left", "right"):
        T_foot = transforms[f"{side}_foot_link"]
        world_pts = (T_foot[:3, :3] @ local_sole_corners.T).T + T_foot[:3, 3]
        foot_corners_world[side] = world_pts

    both_feet_xy = np.vstack(
        [foot_corners_world["left"][:, :2], foot_corners_world["right"][:, :2]]
    )
    double_support_hull = _convex_hull_2d(both_feet_xy)
    left_support_hull = _convex_hull_2d(foot_corners_world["left"][:, :2])
    right_support_hull = _convex_hull_2d(foot_corners_world["right"][:, :2])

    return {
        "transforms": transforms,
        "link_com_world": link_com_world,
        "com_world": com_world,
        "total_mass_kg": total_mass,
        "foot_corners_world": foot_corners_world,
        "double_support_hull_xy": double_support_hull,
        "left_support_hull_xy": left_support_hull,
        "right_support_hull_xy": right_support_hull,
    }


def solve_leg_ik(
    side: Literal["left", "right"],
    base_pos_xyz: np.ndarray,
    base_yaw_rad: float,
    foot_sole_target_xyz: np.ndarray,
    foot_yaw_rad: float,
) -> np.ndarray:
    """Closed-form 6-DoF analytical leg Inverse Kinematics keeping the duck foot flat on `z = const`."""
    sgn = 1.0 if side == "left" else -1.0
    hip_yaw_angle = _wrap_angle(float(foot_yaw_rad) - float(base_yaw_rad))

    R_base = _rot_z(float(base_yaw_rad))
    p_hip_yaw_local = np.array(
        [0.0, sgn * HIP_LATERAL_OFFSET_M, HIP_YAW_Z_OFFSET_M],
        dtype=np.float64,
    )
    p_hip_yaw_world = np.asarray(base_pos_xyz, dtype=np.float64) + R_base @ p_hip_yaw_local

    R_foot = _rot_z(float(foot_yaw_rad))
    sole_offset_from_ankle = np.array(
        [FOOT_CENTER_X_M, 0.0, FOOT_SOLE_Z_OFFSET_M],
        dtype=np.float64,
    )
    p_ankle_world = np.asarray(foot_sole_target_xyz, dtype=np.float64) - R_foot @ sole_offset_from_ankle

    rel_in_yaw = _rot_z(-float(foot_yaw_rad)) @ (p_ankle_world - p_hip_yaw_world)
    d_vec = rel_in_yaw - np.array([0.0, 0.0, HIP_ROLL_Z_OFFSET_M], dtype=np.float64)
    dx, dy, dz = float(d_vec[0]), float(d_vec[1]), float(d_vec[2])

    down_yz = max(1e-6, -dz)
    hip_roll_angle = math.atan2(dy, down_yz)
    ankle_roll_angle = -hip_roll_angle

    planar_z = math.hypot(dy, down_yz)
    max_reach = THIGH_LENGTH_M + SHANK_LENGTH_M - 1e-4
    min_reach = 0.05
    reach = min(max(math.hypot(dx, planar_z), min_reach), max_reach)

    cos_knee = (
        reach * reach - THIGH_LENGTH_M * THIGH_LENGTH_M - SHANK_LENGTH_M * SHANK_LENGTH_M
    ) / (2.0 * THIGH_LENGTH_M * SHANK_LENGTH_M)
    cos_knee = min(max(cos_knee, -1.0), 1.0)
    knee_pitch_angle = max(0.05, math.acos(cos_knee))

    alpha = math.atan2(-dx, planar_z)
    beta = math.atan2(
        SHANK_LENGTH_M * math.sin(knee_pitch_angle),
        THIGH_LENGTH_M + SHANK_LENGTH_M * math.cos(knee_pitch_angle),
    )
    hip_pitch_angle = alpha - beta
    ankle_pitch_angle = -(hip_pitch_angle + knee_pitch_angle)

    return np.array(
        [
            hip_yaw_angle,
            hip_roll_angle,
            hip_pitch_angle,
            knee_pitch_angle,
            ankle_pitch_angle,
            ankle_roll_angle,
        ],
        dtype=np.float64,
    )


def snap_joints_to_limits(
    robot: MicroduckRobotSpec,
    q_cmd: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Clamp joint command vector `q_cmd` to URDF `[lower_rad, upper_rad]` limits."""
    q_arr = np.asarray(q_cmd, dtype=np.float64).reshape(-1)
    act_joints = robot.actuated_joints()
    if q_arr.size != len(act_joints):
        raise ValueError(f"Expected {len(act_joints)} joint commands, got {q_arr.size}.")
    lowers = np.array([j.lower_rad for j in act_joints], dtype=np.float64)
    uppers = np.array([j.upper_rad for j in act_joints], dtype=np.float64)
    q_snapped = np.clip(q_arr, lowers, uppers)
    clamped_mask = np.abs(q_snapped - q_arr) > 1e-12
    return q_snapped, clamped_mask


@dataclass(frozen=True)
class VirtualStandCalibrationReport:
    stand_height_m: float
    num_actuated_joints: int
    out_of_range_probes_tested: int
    post_snap_limit_violations: int
    pd_settling_max_error_rad: float
    standing_base_height_m: float
    foot_coplanarity_error_m: float
    com_dry_xyz_m: tuple[float, float, float]
    com_loaded_xyz_m: tuple[float, float, float]
    support_polygon_area_m2: float
    static_com_margin_dry_m: float
    static_com_margin_loaded_m: float
    calibration_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_virtual_stand_calibration(
    robot: MicroduckRobotSpec | None = None,
    *,
    stand_height_m: float = 0.34,
    knee_bend_rad: float = 0.70,
    vial_payload_kg: float = 0.32,
) -> VirtualStandCalibrationReport:
    """Step 1 Onboarding Preflight: Virtual Calibration Stand Snap-to-Limits & Static CoM Check."""
    spec = parse_microduck_urdf() if robot is None else robot
    act_joints = spec.actuated_joints()
    lowers = np.array([j.lower_rad for j in act_joints], dtype=np.float64)
    uppers = np.array([j.upper_rad for j in act_joints], dtype=np.float64)
    kps = np.array([j.drive_kp for j in act_joints], dtype=np.float64)
    kds = np.array([j.drive_kd for j in act_joints], dtype=np.float64)
    efforts = np.array([j.effort_nm for j in act_joints], dtype=np.float64)

    span = uppers - lowers
    probe_low_cmd = lowers - 0.35 * span
    probe_high_cmd = uppers + 0.35 * span
    snapped_low, mask_low = snap_joints_to_limits(spec, probe_low_cmd)
    snapped_high, mask_high = snap_joints_to_limits(spec, probe_high_cmd)

    violations = int(
        np.sum(snapped_low < lowers - 1e-12)
        + np.sum(snapped_low > uppers + 1e-12)
        + np.sum(snapped_high < lowers - 1e-12)
        + np.sum(snapped_high > uppers + 1e-12)
    )
    probes_tested = int(np.sum(mask_low) + np.sum(mask_high))

    q_target = nominal_crouch_joint_positions(knee_bend_rad=knee_bend_rad)
    q_sim = 0.5 * (lowers + uppers)
    dq_sim = np.zeros_like(q_sim)
    dt_pd = 0.002
    eff_inertia = 0.012
    for _ in range(250):
        tau = np.clip(kps * (q_target - q_sim) - kds * dq_sim, -efforts, efforts)
        ddq = tau / eff_inertia
        dq_sim = dq_sim + dt_pd * ddq
        q_sim, _ = snap_joints_to_limits(spec, q_sim + dt_pd * dq_sim)
    pd_max_err = float(np.max(np.abs(q_sim - q_target)))

    fk_probe = compute_forward_kinematics(spec, q_target, base_pos_xyz=(0.0, 0.0, 0.0))
    left_sole_z = float(np.mean(fk_probe["foot_corners_world"]["left"][:, 2]))
    standing_base_z = -left_sole_z

    fk_dry = compute_forward_kinematics(
        spec,
        q_target,
        base_pos_xyz=(0.0, 0.0, standing_base_z),
        extra_payload_kg=0.0,
    )
    fk_loaded = compute_forward_kinematics(
        spec,
        q_target,
        base_pos_xyz=(0.0, 0.0, standing_base_z),
        extra_payload_kg=vial_payload_kg,
    )

    z_left = fk_dry["foot_corners_world"]["left"][:, 2]
    z_right = fk_dry["foot_corners_world"]["right"][:, 2]
    coplanarity_err = float(max(np.max(np.abs(z_left)), np.max(np.abs(z_right))))

    hull = fk_dry["double_support_hull_xy"]
    x_h = hull[:, 0]
    y_h = hull[:, 1]
    poly_area = float(0.5 * abs(np.dot(x_h, np.roll(y_h, -1)) - np.dot(y_h, np.roll(x_h, -1))))

    com_dry = fk_dry["com_world"]
    com_loaded = fk_loaded["com_world"]
    margin_dry = signed_support_polygon_margin(com_dry[:2], hull)
    margin_loaded = signed_support_polygon_margin(com_loaded[:2], hull)

    passed = bool(
        violations == 0
        and probes_tested == 2 * len(act_joints)
        and pd_max_err < 1e-3
        and coplanarity_err < 1e-6
        and margin_dry >= 0.025
        and margin_loaded >= 0.025
    )

    return VirtualStandCalibrationReport(
        stand_height_m=float(stand_height_m),
        num_actuated_joints=len(act_joints),
        out_of_range_probes_tested=probes_tested,
        post_snap_limit_violations=violations,
        pd_settling_max_error_rad=pd_max_err,
        standing_base_height_m=standing_base_z,
        foot_coplanarity_error_m=coplanarity_err,
        com_dry_xyz_m=(float(com_dry[0]), float(com_dry[1]), float(com_dry[2])),
        com_loaded_xyz_m=(float(com_loaded[0]), float(com_loaded[1]), float(com_loaded[2])),
        support_polygon_area_m2=poly_area,
        static_com_margin_dry_m=margin_dry,
        static_com_margin_loaded_m=margin_loaded,
        calibration_passed=passed,
    )


# ---------------------------------------------------------------------------
# Step 2: SimReady Wet-Lab Corridor Scene & OpenUSD (`#usda 1.0`) Emitter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimReadyAssetSpec:
    prim_name: str
    semantic_class: str
    shape_type: Literal["box", "cylinder"]
    position_xyz: tuple[float, float, float]
    yaw_rad: float
    dims: tuple[float, ...]  # box: (lx, ly, lz); cylinder: (radius, height)
    mass_kg: float
    static_friction: float
    dynamic_friction: float
    restitution: float = 0.05
    is_kinematic_static: bool = False
    is_navigation_obstacle: bool = True
    diffuse_rgb: tuple[float, float, float] = (0.75, 0.75, 0.78)


@dataclass(frozen=True)
class SimReadyCorridorConfig:
    corridor_name: str = "wetlab_corridor_nominal"
    length_m: float = 3.60
    width_m: float = 1.72
    floor_static_friction: float = 0.68
    floor_dynamic_friction: float = 0.58
    wet_patch_x_span: tuple[float, float] | None = None
    wet_patch_friction: float = 0.58
    start_xy: tuple[float, float] = (0.0, 0.0)
    start_yaw_rad: float = 0.0
    beacon_xy: tuple[float, float] = (2.45, 0.0)
    dock_radius_m: float = 0.25
    vial_payload_kg: float = 0.22
    vial_headspace_mm: float = 7.5
    assets: tuple[SimReadyAssetSpec, ...] = ()

    def local_floor_friction(self, x_m: float) -> float:
        if self.wet_patch_x_span is not None:
            x0, x1 = self.wet_patch_x_span
            if x0 <= x_m <= x1:
                return float(self.wet_patch_friction)
        return float(self.floor_dynamic_friction)


def build_simready_corridor_config(
    preset: Literal["nominal", "narrow_slalom", "ood_wet_stress"] = "nominal",
) -> SimReadyCorridorConfig:
    """Build a named SimReady wet-lab corridor scene with all 5 required semantic asset classes."""
    width_m = 1.72 if preset != "ood_wet_stress" else 1.66
    base_floor_and_stand = [
        SimReadyAssetSpec(
            prim_name="LabCorridorFloor",
            semantic_class="lab_corridor_floor",
            shape_type="box",
            position_xyz=(1.30, 0.0, -0.025),
            yaw_rad=0.0,
            dims=(3.80, width_m, 0.050),
            mass_kg=250.0,
            static_friction=0.68 if preset != "ood_wet_stress" else 0.30,
            dynamic_friction=0.58 if preset != "ood_wet_stress" else 0.22,
            is_kinematic_static=True,
            is_navigation_obstacle=False,
            diffuse_rgb=(0.82, 0.85, 0.88),
        ),
        SimReadyAssetSpec(
            prim_name="CalibrationStandGantry",
            semantic_class="calibration_stand",
            shape_type="box",
            position_xyz=(-0.42, 0.0, 0.24),
            yaw_rad=0.0,
            dims=(0.22, 0.30, 0.48),
            mass_kg=6.40,
            static_friction=0.70,
            dynamic_friction=0.60,
            is_kinematic_static=True,
            is_navigation_obstacle=True,
            diffuse_rgb=(0.30, 0.34, 0.40),
        ),
    ]

    if preset == "nominal":
        obstacles = [
            SimReadyAssetSpec(
                prim_name="HazardCone_01",
                semantic_class="simready_hazard_cone",
                shape_type="cylinder",
                position_xyz=(0.80, 0.04, 0.19),
                yaw_rad=0.0,
                dims=(0.12, 0.38),
                mass_kg=0.65,
                static_friction=0.62,
                dynamic_friction=0.52,
                is_navigation_obstacle=True,
                diffuse_rgb=(0.96, 0.42, 0.08),
            ),
            SimReadyAssetSpec(
                prim_name="ReagentTrolley_01",
                semantic_class="reagent_trolley",
                shape_type="box",
                position_xyz=(1.62, -0.30, 0.40),
                yaw_rad=0.05,
                dims=(0.36, 0.26, 0.80),
                mass_kg=18.5,
                static_friction=0.55,
                dynamic_friction=0.45,
                is_navigation_obstacle=True,
                diffuse_rgb=(0.70, 0.74, 0.78),
            ),
        ]
        beacon_xy = (2.45, 0.0)
        wet_span = None
        wet_mu = 0.58
        payload_kg = 0.22
        headspace_mm = 7.5
    elif preset == "narrow_slalom":
        obstacles = [
            SimReadyAssetSpec(
                prim_name="HazardCone_01",
                semantic_class="simready_hazard_cone",
                shape_type="cylinder",
                position_xyz=(0.76, -0.05, 0.19),
                yaw_rad=0.0,
                dims=(0.12, 0.38),
                mass_kg=0.65,
                static_friction=0.60,
                dynamic_friction=0.50,
                is_navigation_obstacle=True,
                diffuse_rgb=(0.96, 0.42, 0.08),
            ),
            SimReadyAssetSpec(
                prim_name="ReagentTrolley_01",
                semantic_class="reagent_trolley",
                shape_type="box",
                position_xyz=(1.52, 0.30, 0.40),
                yaw_rad=-0.06,
                dims=(0.36, 0.26, 0.80),
                mass_kg=18.5,
                static_friction=0.55,
                dynamic_friction=0.45,
                is_navigation_obstacle=True,
                diffuse_rgb=(0.70, 0.74, 0.78),
            ),
            SimReadyAssetSpec(
                prim_name="HazardCone_02",
                semantic_class="simready_hazard_cone",
                shape_type="cylinder",
                position_xyz=(2.05, -0.26, 0.19),
                yaw_rad=0.0,
                dims=(0.11, 0.38),
                mass_kg=0.65,
                static_friction=0.60,
                dynamic_friction=0.50,
                is_navigation_obstacle=True,
                diffuse_rgb=(0.96, 0.42, 0.08),
            ),
        ]
        beacon_xy = (2.50, 0.04)
        wet_span = None
        wet_mu = 0.55
        payload_kg = 0.26
        headspace_mm = 6.5
    elif preset == "ood_wet_stress":
        obstacles = [
            SimReadyAssetSpec(
                prim_name="HazardCone_01",
                semantic_class="simready_hazard_cone",
                shape_type="cylinder",
                position_xyz=(0.78, 0.04, 0.19),
                yaw_rad=0.0,
                dims=(0.12, 0.38),
                mass_kg=0.65,
                static_friction=0.30,
                dynamic_friction=0.22,
                is_navigation_obstacle=True,
                diffuse_rgb=(0.96, 0.42, 0.08),
            ),
            SimReadyAssetSpec(
                prim_name="ReagentTrolley_01",
                semantic_class="reagent_trolley",
                shape_type="box",
                position_xyz=(1.54, -0.30, 0.40),
                yaw_rad=0.06,
                dims=(0.36, 0.26, 0.80),
                mass_kg=21.0,
                static_friction=0.30,
                dynamic_friction=0.22,
                is_navigation_obstacle=True,
                diffuse_rgb=(0.70, 0.74, 0.78),
            ),
            SimReadyAssetSpec(
                prim_name="HazardCone_02",
                semantic_class="simready_hazard_cone",
                shape_type="cylinder",
                position_xyz=(2.06, 0.26, 0.19),
                yaw_rad=0.0,
                dims=(0.11, 0.38),
                mass_kg=0.65,
                static_friction=0.30,
                dynamic_friction=0.22,
                is_navigation_obstacle=True,
                diffuse_rgb=(0.96, 0.42, 0.08),
            ),
        ]
        beacon_xy = (2.50, -0.03)
        wet_span = (0.20, 2.45)
        wet_mu = 0.22
        payload_kg = 0.38
        headspace_mm = 5.0
    else:
        raise ValueError(f"Unknown corridor preset {preset!r}.")

    beacon_asset = SimReadyAssetSpec(
        prim_name="BenchDockBeacon",
        semantic_class="bench_dock_beacon",
        shape_type="cylinder",
        position_xyz=(beacon_xy[0], beacon_xy[1], 0.45),
        yaw_rad=0.0,
        dims=(0.08, 0.90),
        mass_kg=12.0,
        static_friction=0.75,
        dynamic_friction=0.65,
        is_kinematic_static=True,
        is_navigation_obstacle=False,
        diffuse_rgb=(0.12, 0.78, 0.42),
    )

    all_assets = tuple(base_floor_and_stand + obstacles + [beacon_asset])
    return SimReadyCorridorConfig(
        corridor_name=f"wetlab_corridor_{preset}",
        width_m=width_m,
        floor_static_friction=0.68 if preset != "ood_wet_stress" else 0.30,
        floor_dynamic_friction=0.58 if preset != "ood_wet_stress" else 0.22,
        wet_patch_x_span=wet_span,
        wet_patch_friction=wet_mu,
        start_xy=(0.0, 0.0),
        start_yaw_rad=0.0,
        beacon_xy=beacon_xy,
        vial_payload_kg=payload_kg,
        vial_headspace_mm=headspace_mm,
        assets=all_assets,
    )


def sample_randomized_corridor(
    rng: np.random.Generator,
    *,
    ood_stress: bool = False,
    corridor_index: int = 0,
) -> SimReadyCorridorConfig:
    """Sample a domain-randomized SimReady corridor for synthetic training or OOD stress testing."""
    width_m = float(rng.uniform(1.64, 1.76)) if ood_stress else float(rng.uniform(1.68, 1.82))
    if ood_stress:
        floor_mu = float(rng.uniform(0.21, 0.26))
        wet_span: tuple[float, float] | None = (0.20, 2.50)
        wet_mu = floor_mu
        payload_kg = float(rng.uniform(0.34, 0.42))
        headspace_mm = float(rng.uniform(4.9, 5.3))
    else:
        floor_mu = float(rng.uniform(0.46, 0.82))
        wet_span = (0.90, 1.85) if rng.random() < 0.35 else None
        wet_mu = float(rng.uniform(0.38, floor_mu))
        payload_kg = float(rng.uniform(0.06, 0.28))
        headspace_mm = float(rng.uniform(6.5, 8.5))

    start_y = float(rng.uniform(-0.07, 0.07))
    start_yaw = float(rng.uniform(-0.10, 0.10))
    beacon_x = float(rng.uniform(2.40, 2.56))
    beacon_y = float(rng.uniform(-0.10, 0.10))

    sgn = 1.0 if (rng.random() < 0.5) else -1.0
    line_y_at_c1 = start_y + (beacon_y - start_y) * 0.32
    cone1_x = float(rng.uniform(0.74, 0.86))
    cone1_y = float(line_y_at_c1 + sgn * rng.uniform(0.02, 0.05))

    trolley_x = float(rng.uniform(1.48, 1.62))
    trolley_y = float(-sgn * rng.uniform(0.28, 0.35))
    trolley_yaw = float(rng.uniform(-0.06, 0.06))

    assets: list[SimReadyAssetSpec] = [
        SimReadyAssetSpec(
            prim_name="LabCorridorFloor",
            semantic_class="lab_corridor_floor",
            shape_type="box",
            position_xyz=(1.30, 0.0, -0.025),
            yaw_rad=0.0,
            dims=(3.80, width_m, 0.050),
            mass_kg=250.0,
            static_friction=min(0.95, floor_mu + 0.10),
            dynamic_friction=floor_mu,
            is_kinematic_static=True,
            is_navigation_obstacle=False,
        ),
        SimReadyAssetSpec(
            prim_name="CalibrationStandGantry",
            semantic_class="calibration_stand",
            shape_type="box",
            position_xyz=(-0.42, 0.0, 0.24),
            yaw_rad=0.0,
            dims=(0.22, 0.30, 0.48),
            mass_kg=6.40,
            static_friction=0.70,
            dynamic_friction=0.60,
            is_kinematic_static=True,
            is_navigation_obstacle=True,
        ),
        SimReadyAssetSpec(
            prim_name="HazardCone_01",
            semantic_class="simready_hazard_cone",
            shape_type="cylinder",
            position_xyz=(cone1_x, cone1_y, 0.19),
            yaw_rad=0.0,
            dims=(float(rng.uniform(0.11, 0.125)), 0.38),
            mass_kg=0.65,
            static_friction=floor_mu,
            dynamic_friction=floor_mu,
            is_navigation_obstacle=True,
        ),
        SimReadyAssetSpec(
            prim_name="ReagentTrolley_01",
            semantic_class="reagent_trolley",
            shape_type="box",
            position_xyz=(trolley_x, trolley_y, 0.40),
            yaw_rad=trolley_yaw,
            dims=(0.36, 0.26, 0.80),
            mass_kg=float(rng.uniform(16.0, 22.0)),
            static_friction=floor_mu,
            dynamic_friction=floor_mu,
            is_navigation_obstacle=True,
        ),
    ]

    if ood_stress or rng.random() < 0.55:
        cone2_x = float(rng.uniform(2.00, 2.10))
        cone2_y = float(sgn * rng.uniform(0.26, 0.33))
        assets.append(
            SimReadyAssetSpec(
                prim_name="HazardCone_02",
                semantic_class="simready_hazard_cone",
                shape_type="cylinder",
                position_xyz=(cone2_x, cone2_y, 0.19),
                yaw_rad=0.0,
                dims=(0.11, 0.38),
                mass_kg=0.65,
                static_friction=floor_mu,
                dynamic_friction=floor_mu,
                is_navigation_obstacle=True,
            )
        )

    assets.append(
        SimReadyAssetSpec(
            prim_name="BenchDockBeacon",
            semantic_class="bench_dock_beacon",
            shape_type="cylinder",
            position_xyz=(beacon_x, beacon_y, 0.45),
            yaw_rad=0.0,
            dims=(0.08, 0.90),
            mass_kg=12.0,
            static_friction=0.75,
            dynamic_friction=0.65,
            is_kinematic_static=True,
            is_navigation_obstacle=False,
        )
    )

    tag = "ood" if ood_stress else "train"
    return SimReadyCorridorConfig(
        corridor_name=f"wetlab_{tag}_corridor_{corridor_index:03d}",
        width_m=width_m,
        floor_static_friction=min(0.95, floor_mu + 0.10),
        floor_dynamic_friction=floor_mu,
        wet_patch_x_span=wet_span,
        wet_patch_friction=wet_mu,
        start_xy=(0.0, start_y),
        start_yaw_rad=start_yaw,
        beacon_xy=(beacon_x, beacon_y),
        vial_payload_kg=payload_kg,
        vial_headspace_mm=headspace_mm,
        assets=tuple(assets),
    )


def _axis_token(axis: tuple[float, float, float]) -> str:
    ax = [abs(axis[0]), abs(axis[1]), abs(axis[2])]
    idx = int(np.argmax(ax))
    return ("X", "Y", "Z")[idx]


def emit_microduck_usd_stage(
    robot: MicroduckRobotSpec | None = None,
    corridor: SimReadyCorridorConfig | None = None,
    *,
    q_init: np.ndarray | None = None,
    output_path: str | Path | None = None,
) -> str:
    """Emit a spec-compliant ASCII OpenUSD (`#usda 1.0`) stage for Microduck + optional SimReady lab."""
    spec = parse_microduck_urdf() if robot is None else robot
    q_nom = (
        nominal_crouch_joint_positions()
        if q_init is None
        else np.asarray(q_init, dtype=np.float64)
    )
    q_by_name = {name: float(q_nom[i]) for i, name in enumerate(spec.actuated_joint_names)}

    fk_init = compute_forward_kinematics(spec, q_nom, base_pos_xyz=(0.0, 0.0, 0.0))
    base_z = -float(np.mean(fk_init["foot_corners_world"]["left"][:, 2]))
    start_x = 0.0 if corridor is None else corridor.start_xy[0]
    start_y = 0.0 if corridor is None else corridor.start_xy[1]
    start_yaw_deg = 0.0 if corridor is None else math.degrees(corridor.start_yaw_rad)
    fk_world = compute_forward_kinematics(
        spec,
        q_nom,
        base_pos_xyz=(start_x, start_y, base_z),
        base_rpy=(0.0, 0.0, 0.0 if corridor is None else corridor.start_yaw_rad),
    )

    lines: list[str] = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "World"',
        '    doc = "Auto-Lab Microduck 14-DoF Biped + SimReady Wet-Lab Corridor (UsdPhysics.ArticulationRootAPI & Semantics.SemanticsAPI)"',
        "    kilogramsPerUnit = 1.0",
        "    metersPerUnit = 1.0",
        "    timeCodesPerSecond = 200.0",
        '    upAxis = "Z"',
        ")",
        "",
        'def Xform "World"',
        "{",
        '    def PhysicsScene "PhysicsScene" (',
        '        prepend apiSchemas = ["PhysxSceneAPI"]',
        "    )",
        "    {",
        "        vector3f physics:gravityDirection = (0.0, 0.0, -1.0)",
        f"        float physics:gravityMagnitude = {GRAVITY_MPS2:.4f}",
        "        uint physxScene:timeStepsPerSecond = 200",
        "    }",
        "",
        '    def Xform "Microduck" (',
        '        doc = "UsdPhysics.ArticulationRootAPI root for 14-DoF Microduck wet-lab courier"',
        '        prepend apiSchemas = ["PhysicsArticulationRootAPI", "PhysxArticulationAPI", "SemanticsAPI:class"]',
        "    )",
        "    {",
        "        bool physxArticulation:enabledSelfCollisions = false",
        "        int physxArticulation:solverPositionIterationCount = 16",
        "        int physxArticulation:solverVelocityIterationCount = 4",
        '        string semantic:class:params:semanticData = "microduck_biped"',
        '        string semantic:class:params:semanticType = "class"',
        f"        double3 xformOp:translate = ({start_x:.6f}, {start_y:.6f}, {base_z:.6f})",
        f"        float xformOp:rotateZ = {start_yaw_deg:.4f}",
        '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]',
        "",
        '        def Scope "Links"',
        "        {",
    ]

    for lnk in spec.links:
        T_w = fk_world["transforms"][lnk.name]
        px, py, pz = float(T_w[0, 3]), float(T_w[1, 3]), float(T_w[2, 3])
        cx, cy, cz = lnk.com_xyz
        ixx, iyy, izz = lnk.inertia_diag
        r, g, b, _ = lnk.rgba
        lines.extend(
            [
                f'            def Xform "{lnk.name}" (',
                '                prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]',
                "            )",
                "            {",
                f"                point3f physics:centerOfMass = ({cx:.6f}, {cy:.6f}, {cz:.6f})",
                f"                float3 physics:diagonalInertia = ({ixx:.8f}, {iyy:.8f}, {izz:.8f})",
                f"                float physics:mass = {lnk.mass_kg:.6f}",
                "                bool physics:rigidBodyEnabled = true",
                f"                double3 xformOp:translate = ({px:.6f}, {py:.6f}, {pz:.6f})",
                '                uniform token[] xformOpOrder = ["xformOp:translate"]',
            ]
        )

        if lnk.geom_type == "box":
            gx, gy, gz = lnk.geom_dims
            lines.extend(
                [
                    '                def Cube "CollisionGeom" (',
                    '                    prepend apiSchemas = ["PhysicsCollisionAPI"]',
                    "                )",
                    "                {",
                    "                    double size = 1.0",
                    f"                    float3 xformOp:scale = ({gx:.6f}, {gy:.6f}, {gz:.6f})",
                    '                    uniform token[] xformOpOrder = ["xformOp:scale"]',
                    f"                    color3f[] primvars:displayColor = [({r:.3f}, {g:.3f}, {b:.3f})]",
                    "                }",
                ]
            )
        elif lnk.geom_type == "cylinder":
            rad, length = lnk.geom_dims
            lines.extend(
                [
                    '                def Cylinder "CollisionGeom" (',
                    '                    prepend apiSchemas = ["PhysicsCollisionAPI"]',
                    "                )",
                    "                {",
                    f"                    double height = {length:.6f}",
                    f"                    double radius = {rad:.6f}",
                    f"                    color3f[] primvars:displayColor = [({r:.3f}, {g:.3f}, {b:.3f})]",
                    "                }",
                ]
            )
        else:
            (rad,) = lnk.geom_dims
            lines.extend(
                [
                    '                def Sphere "CollisionGeom" (',
                    '                    prepend apiSchemas = ["PhysicsCollisionAPI"]',
                    "                )",
                    "                {",
                    f"                    double radius = {rad:.6f}",
                    f"                    color3f[] primvars:displayColor = [({r:.3f}, {g:.3f}, {b:.3f})]",
                    "                }",
                ]
            )

        if lnk.name == "torso_imu":
            lines.extend(
                [
                    '                def Xform "IsaacImuSensor"',
                    "                {",
                    '                    custom string isaac:sensorType = "IsaacImuSensor"',
                    "                    custom float isaac:sensorPeriodSec = 0.005",
                    "                    custom float3 isaac:accelNoiseStdMps2 = (0.035, 0.035, 0.045)",
                    "                    custom float3 isaac:gyroNoiseStdRadps = (0.012, 0.012, 0.015)",
                    "                }",
                ]
            )
        elif lnk.name == "head_tof_depth":
            lines.extend(
                [
                    '                def Xform "IsaacToFDepthArray"',
                    "                {",
                    '                    custom string isaac:sensorType = "IsaacMultiRayToFDepth"',
                    "                    custom int isaac:numRays = 13",
                    "                    custom float isaac:fovDeg = 180.0",
                    "                    custom float isaac:minRangeM = 0.04",
                    "                    custom float isaac:maxRangeM = 2.50",
                    "                }",
                ]
            )
        elif lnk.name in ("foot_contact_L", "foot_contact_R"):
            lines.extend(
                [
                    '                def Xform "IsaacContactSensor"',
                    "                {",
                    '                    custom string isaac:sensorType = "IsaacContactSensor"',
                    "                    custom float isaac:forceThresholdN = 1.50",
                    "                }",
                ]
            )

        lines.append("            }")

    lines.extend(
        [
            "        }",
            "",
            '        def Scope "Joints"',
            "        {",
        ]
    )

    for jnt in spec.joints:
        ox, oy, oz = jnt.origin_xyz
        if jnt.joint_type == "revolute":
            ax_tok = _axis_token(jnt.axis)
            low_deg = math.degrees(jnt.lower_rad)
            high_deg = math.degrees(jnt.upper_rad)
            tgt_deg = math.degrees(q_by_name.get(jnt.name, 0.0))
            lines.extend(
                [
                    f'            def PhysicsRevoluteJoint "{jnt.name}" (',
                    '                doc = "UsdPhysics.RevoluteJoint + UsdPhysics.DriveAPI"',
                    '                prepend apiSchemas = ["PhysicsDriveAPI:angular", "PhysxJointAPI"]',
                    "            )",
                    "            {",
                    f'                token physics:axis = "{ax_tok}"',
                    f"                rel physics:body0 = </World/Microduck/Links/{jnt.parent}>",
                    f"                rel physics:body1 = </World/Microduck/Links/{jnt.child}>",
                    f"                point3f physics:localPos0 = ({ox:.6f}, {oy:.6f}, {oz:.6f})",
                    "                point3f physics:localPos1 = (0.0, 0.0, 0.0)",
                    f"                float physics:lowerLimit = {low_deg:.4f}",
                    f"                float physics:upperLimit = {high_deg:.4f}",
                    f"                float physxJoint:maxJointVelocity = {math.degrees(jnt.velocity_rad_s):.4f}",
                    f"                float drive:angular:physics:damping = {jnt.drive_kd:.4f}",
                    f"                float drive:angular:physics:maxForce = {jnt.effort_nm:.4f}",
                    f"                float drive:angular:physics:stiffness = {jnt.drive_kp:.4f}",
                    f"                float drive:angular:physics:targetPosition = {tgt_deg:.4f}",
                    '                token drive:angular:physics:type = "force"',
                    "            }",
                ]
            )
        else:
            lines.extend(
                [
                    f'            def PhysicsFixedJoint "{jnt.name}"',
                    "            {",
                    f"                rel physics:body0 = </World/Microduck/Links/{jnt.parent}>",
                    f"                rel physics:body1 = </World/Microduck/Links/{jnt.child}>",
                    f"                point3f physics:localPos0 = ({ox:.6f}, {oy:.6f}, {oz:.6f})",
                    "                point3f physics:localPos1 = (0.0, 0.0, 0.0)",
                    "            }",
                ]
            )

    lines.extend(
        [
            "        }",
            "    }",
        ]
    )

    if corridor is not None:
        lines.extend(_emit_simready_corridor_prims(corridor))

    lines.append("}")
    usda_text = "\n".join(lines) + "\n"

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(usda_text, encoding="utf-8")

    return usda_text


def _emit_simready_corridor_prims(corridor: SimReadyCorridorConfig) -> list[str]:
    lines: list[str] = [
        "",
        '    def Xform "SimReadyLabCorridor"',
        "    {",
        f'        custom string autoLab:corridorName = "{corridor.corridor_name}"',
        f"        custom float autoLab:corridorWidthM = {corridor.width_m:.4f}",
    ]

    for asset in corridor.assets:
        px, py, pz = asset.position_xyz
        yaw_deg = math.degrees(asset.yaw_rad)
        r, g, b = asset.diffuse_rgb
        rb_enabled = "false" if asset.is_kinematic_static else "true"
        geom_prim_type = "Cube" if asset.shape_type == "box" else "Cylinder"
        lines.extend(
            [
                f'        def Xform "{asset.prim_name}" (',
                '            doc = "SimReady Asset with UsdPhysics + Semantics.SemanticsAPI"',
                '            prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "SemanticsAPI:class"]',
                "        )",
                "        {",
                f"            float physics:mass = {asset.mass_kg:.4f}",
                f"            bool physics:rigidBodyEnabled = {rb_enabled}",
                f'            string semantic:class:params:semanticData = "{asset.semantic_class}"',
                '            string semantic:class:params:semanticType = "class"',
                f"            double3 xformOp:translate = ({px:.6f}, {py:.6f}, {pz:.6f})",
                f"            float xformOp:rotateZ = {yaw_deg:.4f}",
                '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]',
                f'            def Material "{asset.prim_name}_PhysicsMat" (',
                '                prepend apiSchemas = ["PhysicsMaterialAPI"]',
                "            )",
                "            {",
                f"                float physics:dynamicFriction = {asset.dynamic_friction:.4f}",
                f"                float physics:restitution = {asset.restitution:.4f}",
                f"                float physics:staticFriction = {asset.static_friction:.4f}",
                '                def Shader "PBRPreviewSurface"',
                "                {",
                '                    uniform token info:id = "UsdPreviewSurface"',
                f"                    color3f inputs:diffuseColor = ({r:.3f}, {g:.3f}, {b:.3f})",
                "                    float inputs:roughness = 0.42",
                "                }",
                "            }",
                f'            def {geom_prim_type} "Collider" (',
                '                prepend apiSchemas = ["PhysicsCollisionAPI"]',
                "            )",
                "            {",
            ]
        )
        if asset.shape_type == "box":
            lx, ly, lz = asset.dims
            lines.extend(
                [
                    "                double size = 1.0",
                    f"                float3 xformOp:scale = ({lx:.6f}, {ly:.6f}, {lz:.6f})",
                    '                uniform token[] xformOpOrder = ["xformOp:scale"]',
                ]
            )
        else:
            rad, height = asset.dims
            lines.extend(
                [
                    f"                double height = {height:.6f}",
                    f"                double radius = {rad:.6f}",
                ]
            )
        lines.extend(
            [
                "            }",
                "        }",
            ]
        )

    lines.append("    }")
    return lines


def populate_simready_lab_scene(
    corridor: SimReadyCorridorConfig | None = None,
    *,
    robot: MicroduckRobotSpec | None = None,
    output_path: str | Path | None = None,
) -> str:
    """Step 2 API: Populate a full OpenUSD (`#usda 1.0`) stage with Microduck + SimReady lab scene."""
    cfg = build_simready_corridor_config("nominal") if corridor is None else corridor
    return emit_microduck_usd_stage(robot=robot, corridor=cfg, output_path=output_path)


@dataclass(frozen=True)
class UsdStageAuditReport:
    has_usda_header: bool
    braces_balanced: bool
    has_articulation_root_api: bool
    revolute_joint_count: int
    drive_api_count: int
    detected_sensors: tuple[str, ...]
    semantic_classes: tuple[str, ...]
    valid: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_usd_stage(usda_text: str, *, require_simready_scene: bool = True) -> UsdStageAuditReport:
    """Audit an ASCII OpenUSD (`#usda 1.0`) stage for articulation, joint-drive, sensor & SimReady schemas."""
    stripped = usda_text.lstrip()
    has_header = stripped.startswith("#usda 1.0")
    brace_depth = 0
    balanced = True
    for ch in usda_text:
        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
            if brace_depth < 0:
                balanced = False
                break
    if brace_depth != 0:
        balanced = False

    has_art_root = "PhysicsArticulationRootAPI" in usda_text
    rev_count = usda_text.count("def PhysicsRevoluteJoint ")
    drive_count = usda_text.count('"PhysicsDriveAPI:angular"')
    detected_sensors = tuple(s for s in REQUIRED_SENSOR_FRAMES if f'def Xform "{s}"' in usda_text)

    sem_classes: list[str] = []
    marker = 'string semantic:class:params:semanticData = "'
    for line in usda_text.splitlines():
        idx = line.find(marker)
        if idx >= 0:
            rest = line[idx + len(marker) :]
            end_q = rest.find('"')
            if end_q >= 0:
                cls_name = rest[:end_q]
                if cls_name not in sem_classes:
                    sem_classes.append(cls_name)

    sensors_ok = set(REQUIRED_SENSOR_FRAMES).issubset(set(detected_sensors))
    semantics_ok = (
        set(REQUIRED_SIMREADY_SEMANTIC_CLASSES).issubset(set(sem_classes))
        if require_simready_scene
        else True
    )
    valid = bool(
        has_header
        and balanced
        and has_art_root
        and rev_count == 14
        and drive_count == 14
        and sensors_ok
        and semantics_ok
    )
    return UsdStageAuditReport(
        has_usda_header=has_header,
        braces_balanced=balanced,
        has_articulation_root_api=has_art_root,
        revolute_joint_count=rev_count,
        drive_api_count=drive_count,
        detected_sensors=detected_sensors,
        semantic_classes=tuple(sem_classes),
        valid=valid,
    )


# ---------------------------------------------------------------------------
# Step 3A: Panoramic 13-Ray ToF, 6-Axis IMU, Predictive Vial-Slosh Shield & 3D LIPM/ZMP
# ---------------------------------------------------------------------------


NUM_TOF_RAYS: int = 13
TOF_FOV_RAD: float = math.radians(180.0)
TOF_MIN_RANGE_M: float = 0.04
TOF_MAX_RANGE_M: float = 2.50
TOF_RAY_ANGLES_RAD: np.ndarray = np.linspace(
    -0.5 * TOF_FOV_RAD, 0.5 * TOF_FOV_RAD, NUM_TOF_RAYS, dtype=np.float64
)
POLICY_OBSERVATION_DIM: int = NUM_TOF_RAYS + 6 + 28 + 3  # 50-D telemetry observation


def _ray_circle_distance(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    cx: float,
    cy: float,
    radius: float,
) -> float:
    fx = ox - cx
    fy = oy - cy
    b = fx * dx + fy * dy
    c = fx * fx + fy * fy - radius * radius
    if c <= 0.0:
        return 0.0
    disc = b * b - c
    if disc < 0.0:
        return float("inf")
    t = -b - math.sqrt(disc)
    return t if t >= 0.0 else float("inf")


def _ray_obb_distance(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    bx: float,
    by: float,
    byaw: float,
    hx: float,
    hy: float,
) -> float:
    c = math.cos(-byaw)
    s = math.sin(-byaw)
    rx = ox - bx
    ry = oy - by
    loc_ox = c * rx - s * ry
    loc_oy = s * rx + c * ry
    loc_dx = c * dx - s * dy
    loc_dy = s * dx + c * dy

    tmin = -float("inf")
    tmax = float("inf")
    for orig, dval, half in ((loc_ox, loc_dx, hx), (loc_oy, loc_dy, hy)):
        if abs(dval) < 1e-12:
            if abs(orig) > half:
                return float("inf")
        else:
            t1 = (-half - orig) / dval
            t2 = (half - orig) / dval
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return float("inf")

    if tmax < 0.0:
        return float("inf")
    return max(0.0, tmin)


def obstacle_clearance_2d(
    xy: tuple[float, float] | np.ndarray,
    corridor: SimReadyCorridorConfig,
    *,
    robot_radius_m: float = ROBOT_BODY_RADIUS_M,
) -> float:
    """Compute signed 2D clearance (meters) between Microduck body disk and obstacles/corridor walls."""
    px, py = float(xy[0]), float(xy[1])
    half_w = 0.5 * corridor.width_m
    min_clear = (half_w - abs(py)) - robot_radius_m

    for asset in corridor.assets:
        if not asset.is_navigation_obstacle:
            continue
        ax, ay, _ = asset.position_xyz
        if asset.shape_type == "cylinder":
            rad = asset.dims[0]
            dist = math.hypot(px - ax, py - ay) - (rad + robot_radius_m)
        else:
            hx = 0.5 * asset.dims[0]
            hy = 0.5 * asset.dims[1]
            c = math.cos(-asset.yaw_rad)
            s = math.sin(-asset.yaw_rad)
            rx, ry = px - ax, py - ay
            lx = abs(c * rx - s * ry) - hx
            ly = abs(s * rx + c * ry) - hy
            outside = math.hypot(max(lx, 0.0), max(ly, 0.0))
            inside = min(max(lx, ly), 0.0)
            dist = (outside + inside) - robot_radius_m
        min_clear = min(min_clear, dist)

    return float(min_clear)


def raycast_head_tof(
    pose_xy_yaw: tuple[float, float, float],
    corridor: SimReadyCorridorConfig,
    *,
    head_yaw_offset_rad: float = 0.0,
    rng: np.random.Generator | None = None,
    noise_std_m: float = 0.0,
    dropout_prob: float = 0.0,
) -> np.ndarray:
    """Simulate 13-ray panoramic `head_tof_depth` sensor readings `[m]` (`[-90, +90]` deg)."""
    px, py, yaw = pose_xy_yaw
    sensor_yaw = yaw + head_yaw_offset_rad
    ox = px + TOF_FORWARD_MOUNT_X_M * math.cos(yaw)
    oy = py + TOF_FORWARD_MOUNT_X_M * math.sin(yaw)
    half_w = 0.5 * corridor.width_m

    ranges = np.full(NUM_TOF_RAYS, TOF_MAX_RANGE_M, dtype=np.float64)
    for r_idx, rel_ang in enumerate(TOF_RAY_ANGLES_RAD):
        ang = sensor_yaw + float(rel_ang)
        dx = math.cos(ang)
        dy = math.sin(ang)
        best = TOF_MAX_RANGE_M

        if abs(dy) > 1e-9:
            for wall_y in (-half_w, half_w):
                t_wall = (wall_y - oy) / dy
                if 0.0 <= t_wall < best:
                    best = t_wall

        for asset in corridor.assets:
            if not asset.is_navigation_obstacle:
                continue
            ax, ay, _ = asset.position_xyz
            if asset.shape_type == "cylinder":
                t_hit = _ray_circle_distance(ox, oy, dx, dy, ax, ay, asset.dims[0])
            else:
                t_hit = _ray_obb_distance(
                    ox,
                    oy,
                    dx,
                    dy,
                    ax,
                    ay,
                    asset.yaw_rad,
                    0.5 * asset.dims[0],
                    0.5 * asset.dims[1],
                )
            if t_hit < best:
                best = t_hit

        ranges[r_idx] = min(max(best, TOF_MIN_RANGE_M), TOF_MAX_RANGE_M)

    if rng is not None and noise_std_m > 0.0:
        sigma = noise_std_m * (1.0 + 0.12 * ranges * ranges)
        ranges = np.clip(ranges + rng.normal(0.0, sigma), TOF_MIN_RANGE_M, TOF_MAX_RANGE_M)

    if rng is not None and dropout_prob > 0.0:
        drop_mask = rng.random(NUM_TOF_RAYS) < dropout_prob
        ranges = np.where(drop_mask, TOF_MAX_RANGE_M, ranges)

    return ranges


def recover_tof_dropouts(tof_rays: np.ndarray) -> np.ndarray:
    """Edge neighbor-interpolation filter mitigating single/paired ToF specular dropouts."""
    arr = np.asarray(tof_rays, dtype=np.float64).copy()
    n = arr.size
    for i in range(n):
        if arr[i] >= TOF_MAX_RANGE_M - 1e-3:
            left = arr[i - 1] if i > 0 else TOF_MAX_RANGE_M
            right = arr[i + 1] if i + 1 < n else TOF_MAX_RANGE_M
            if left < TOF_MAX_RANGE_M - 0.15 and right < TOF_MAX_RANGE_M - 0.15:
                arr[i] = 0.5 * (left + right)
    return arr


def tof_points_in_body_frame(
    clean_tof: np.ndarray,
    *,
    head_yaw_offset_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 13-ray ToF ranges into torso-centered 2D coordinates `(px_body, py_body)`."""
    angles = TOF_RAY_ANGLES_RAD + float(head_yaw_offset_rad)
    px_body = TOF_FORWARD_MOUNT_X_M + clean_tof * np.cos(angles)
    py_body = clean_tof * np.sin(angles)
    return px_body, py_body


@dataclass(frozen=True)
class VialSloshConfig:
    vial_inner_radius_m: float = 0.012  # 24 mm ID wet-lab reagent/centrifuge vial
    fill_height_m: float = 0.032
    headspace_limit_mm: float = 5.0
    damping_ratio: float = 0.085
    max_torso_jerk_mps3: float = 9.5
    max_torso_tilt_rad: float = 0.13
    conservative_friction_mu: float = 0.22
    swept_tube_half_width_m: float = 0.25
    swept_tube_lookahead_m: float = 0.72

    def slosh_natural_freq_rad_s(self) -> float:
        arg = BESSEL_J1_PRIME_ROOT * self.fill_height_m / max(self.vial_inner_radius_m, 1e-5)
        return math.sqrt(
            (GRAVITY_MPS2 * BESSEL_J1_PRIME_ROOT / max(self.vial_inner_radius_m, 1e-5))
            * math.tanh(min(arg, 20.0))
        )


@dataclass(frozen=True)
class LIPMGaitConfig:
    dt_sec: float = 0.05
    com_height_m: float = 0.215
    step_period_sec: float = 0.30
    swing_clearance_m: float = 0.024
    max_vx_mps: float = 0.34
    max_vy_mps: float = 0.14
    max_wz_radps: float = 0.90
    zmp_foot_half_length_m: float = 0.048
    zmp_foot_half_width_m: float = 0.045

    def omega0(self) -> float:
        return math.sqrt(GRAVITY_MPS2 / self.com_height_m)


def _step_bessel_slosh_ode(
    eta_xy: np.ndarray,
    deta_xy: np.ndarray,
    forcing_xy: np.ndarray,
    *,
    dt: float,
    omega_s: float,
    zeta_s: float,
    vial_radius_m: float,
    substeps: int = 10,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Integrate 2D fundamental Bessel liquid-slosh oscillator over `dt`, returning peak crest `[mm]`."""
    e = eta_xy.copy()
    de = deta_xy.copy()
    dt_sub = dt / float(substeps)
    w2 = omega_s * omega_s
    peak_mm = 0.0
    for _ in range(substeps):
        dd_e = forcing_xy - 2.0 * zeta_s * omega_s * de - w2 * e
        de = de + dt_sub * dd_e
        e = e + dt_sub * de
        modal_acc = w2 * float(np.linalg.norm(e))
        crest_m = 1.85 * vial_radius_m * (modal_acc / GRAVITY_MPS2)
        peak_mm = max(peak_mm, 1e3 * crest_m)
    return e, de, peak_mm


class VialSloshShield:
    """Causal Predictive Vial-Slosh, Friction-Cone ZMP, and Swept-Tube ToF Barrier Shield.

    Maintains an onboard causal 2D Bessel slosh observer `(eta_hat, deta_hat)` and enforces:
      1. **Configuration-Space Swept-Tube ToF Barrier**: Projects the 13-ray ToF point cloud into
         torso coordinates `(px, py)` and deflects `(vx, vy, wz)` away from any obstacle point
         intruding into Microduck's `2 * 0.25 m` forward/flank safety envelope.
      2. **Torso Jerk & Tilt Cap**: Bounds `||da/dt|| <= max_torso_jerk_mps3`.
      3. **Coulomb Friction Cone & ZMP Polygon Cap**: Bounds total horizontal specific force below
         `0.74 * conservative_friction_mu * g` and `0.78 * g * zmp_half_span / z_c`.
      4. **Predictive Bessel Meniscus Guard**: Actively damps slosh resonance and scales candidate
         velocity transitions so predicted 1-step meniscus wave crest remains `<= 0.80 * headspace`.
    """

    def __init__(
        self,
        slosh_cfg: VialSloshConfig | None = None,
        gait_cfg: LIPMGaitConfig | None = None,
    ) -> None:
        self.slosh_cfg = VialSloshConfig() if slosh_cfg is None else slosh_cfg
        self.gait_cfg = LIPMGaitConfig() if gait_cfg is None else gait_cfg
        self._eta_hat = np.zeros(2, dtype=np.float64)
        self._deta_hat = np.zeros(2, dtype=np.float64)

    def reset(self) -> None:
        self._eta_hat = np.zeros(2, dtype=np.float64)
        self._deta_hat = np.zeros(2, dtype=np.float64)

    def max_safe_horizontal_accel(self, headspace_mm: float | None = None) -> float:
        eff_head_m = 1e-3 * (
            self.slosh_cfg.headspace_limit_mm if headspace_mm is None else float(headspace_mm)
        )
        # Steady-state + transient dynamic gain budget (3.45x static meniscus slope)
        a_slosh = GRAVITY_MPS2 * eff_head_m / (
            3.45 * max(self.slosh_cfg.vial_inner_radius_m, 1e-4)
        )
        a_tilt = GRAVITY_MPS2 * math.tan(self.slosh_cfg.max_torso_tilt_rad) * 0.80
        a_fric = 0.74 * self.slosh_cfg.conservative_friction_mu * GRAVITY_MPS2
        a_zmp = (
            0.78
            * GRAVITY_MPS2
            * min(self.gait_cfg.zmp_foot_half_length_m, self.gait_cfg.zmp_foot_half_width_m)
            / (self.gait_cfg.com_height_m + 0.012)
        )
        return float(max(0.30, min(a_slosh, a_tilt, a_fric, a_zmp)))

    def filter_action(
        self,
        raw_cmd: np.ndarray,
        prev_vel: np.ndarray,
        prev_acc_xy: np.ndarray,
        tof_rays: np.ndarray,
        *,
        head_yaw_offset_rad: float = 0.0,
        headspace_mm: float | None = None,
    ) -> np.ndarray:
        dt = self.gait_cfg.dt_sec
        vx = float(np.clip(raw_cmd[0], 0.0, self.gait_cfg.max_vx_mps))
        vy = float(np.clip(raw_cmd[1], -self.gait_cfg.max_vy_mps, self.gait_cfg.max_vy_mps))
        wz = float(np.clip(raw_cmd[2], -self.gait_cfg.max_wz_radps, self.gait_cfg.max_wz_radps))

        clean_tof = recover_tof_dropouts(tof_rays)
        px_b, py_b = tof_points_in_body_frame(clean_tof, head_yaw_offset_rad=head_yaw_offset_rad)

        # Forward-quadrant open-space preference: left (+Y, rays 7..10) vs right (-Y, rays 2..5)
        right_open = float(np.mean(clean_tof[2:6]))
        left_open = float(np.mean(clean_tof[7:11]))
        open_dir = 1.0 if left_open >= right_open else -1.0

        # 1. Swept-tube configuration-space CBF collision barrier around torso & shoulders
        tube_hw = 0.26
        tube_lx = 0.64
        in_tube = (px_b > -0.04) & (px_b < tube_lx) & (np.abs(py_b) < tube_hw)
        if bool(np.any(in_tube)):
            dists_x = px_b[in_tube]
            dists_y = py_b[in_tube]
            closest_idx = int(np.argmin(np.hypot(dists_x, dists_y)))
            cx_b = float(dists_x[closest_idx])
            cy_b = float(dists_y[closest_idx])
            urgency = min(max((tube_lx - max(cx_b, 0.0)) / tube_lx, 0.0), 1.0)
            lat_penetration = min(max((tube_hw - abs(cy_b)) / tube_hw, 0.0), 1.0)
            push_dir = open_dir if abs(cy_b) < 0.03 else (-1.0 if cy_b > 0.0 else 1.0)

            min_wz = 0.42 * urgency + 0.32 * lat_penetration
            min_vy = 0.06 * lat_penetration
            if push_dir > 0.0:
                wz = float(min(max(wz, min_wz), self.gait_cfg.max_wz_radps))
                vy = float(min(max(vy, min_vy), self.gait_cfg.max_vy_mps))
            else:
                wz = float(max(min(wz, -min_wz), -self.gait_cfg.max_wz_radps))
                vy = float(max(min(vy, -min_vy), -self.gait_cfg.max_vy_mps))

            if cx_b < 0.42 and abs(cy_b) < 0.21:
                vx = min(vx, max(0.12, self.gait_cfg.max_vx_mps * (0.35 + 0.65 * (cx_b / 0.42))))

        # Lateral flank guard (abeam rays at +/-60..90 deg): prevent cutting back into adjacent obstacle
        right_flank = float(np.min(clean_tof[0:3]))
        left_flank = float(np.min(clean_tof[10:13]))
        flank_safe_m = 0.24
        if left_flank < flank_safe_m:
            vy = min(vy, -0.02)
            wz = min(wz, 0.05)
        if right_flank < flank_safe_m:
            vy = max(vy, 0.02)
            wz = max(wz, -0.05)

        eff_head_mm = (
            self.slosh_cfg.headspace_limit_mm if headspace_mm is None else float(headspace_mm)
        )
        a_max = self.max_safe_horizontal_accel(headspace_mm=eff_head_mm)

        # 2. Centripetal speed-turn coupling: |vx * wz| <= 0.52 * a_max
        centripetal_budget = 0.52 * a_max
        if abs(vx * wz) > centripetal_budget and abs(wz) > 1e-4:
            vx = min(vx, centripetal_budget / abs(wz))

        prev_vx, prev_vy, prev_wz = float(prev_vel[0]), float(prev_vel[1]), float(prev_vel[2])
        omega_s = self.slosh_cfg.slosh_natural_freq_rad_s()
        zeta_s = self.slosh_cfg.damping_ratio
        slosh_damp_acc = -0.25 * omega_s * self._deta_hat

        des_ax = (vx - prev_vx) / dt + float(slosh_damp_acc[0])
        des_ay = (vy - prev_vy) / dt + float(slosh_damp_acc[1])

        # 3. Torso jerk cap
        jx = (des_ax - float(prev_acc_xy[0])) / dt
        jy = (des_ay - float(prev_acc_xy[1])) / dt
        j_norm = math.hypot(jx, jy)
        if j_norm > self.slosh_cfg.max_torso_jerk_mps3:
            scale_j = self.slosh_cfg.max_torso_jerk_mps3 / j_norm
            des_ax = float(prev_acc_xy[0]) + jx * scale_j * dt
            des_ay = float(prev_acc_xy[1]) + jy * scale_j * dt

        max_dwz = 2.10 * dt
        wz = float(np.clip(wz, prev_wz - max_dwz, prev_wz + max_dwz))

        # 4. Total horizontal acceleration cap + predictive 1-step Bessel meniscus line search
        _, _, free_mm = _step_bessel_slosh_ode(
            self._eta_hat,
            self._deta_hat,
            np.array([0.0, prev_vx * prev_wz], dtype=np.float64),
            dt=dt,
            omega_s=omega_s,
            zeta_s=zeta_s,
            vial_radius_m=self.slosh_cfg.vial_inner_radius_m,
        )
        target_slosh_cap_mm = max(0.86 * eff_head_mm, min(0.93 * eff_head_mm, free_mm))
        best_cmd = np.array([prev_vx, prev_vy, prev_wz], dtype=np.float64)
        best_forcing = np.zeros(2, dtype=np.float64)

        for alpha in (1.0, 0.80, 0.60, 0.40, 0.20, 0.0):
            cand_ax = alpha * des_ax
            cand_ay = alpha * des_ay
            cand_wz = prev_wz + alpha * (wz - prev_wz)
            cand_vx = float(np.clip(prev_vx + cand_ax * dt, 0.0, self.gait_cfg.max_vx_mps))
            cand_vy = float(
                np.clip(prev_vy + cand_ay * dt, -self.gait_cfg.max_vy_mps, self.gait_cfg.max_vy_mps)
            )
            eff_ax = (cand_vx - prev_vx) / dt
            eff_ay = (cand_vy - prev_vy) / dt + 0.5 * (prev_vx + cand_vx) * cand_wz
            if math.hypot(eff_ax, eff_ay) > a_max * 1.02 and alpha > 0.0:
                scale_a = a_max / max(math.hypot(eff_ax, eff_ay), 1e-6)
                cand_vx = float(np.clip(prev_vx + eff_ax * scale_a * dt, 0.0, self.gait_cfg.max_vx_mps))
                cand_vy = float(
                    np.clip(
                        prev_vy + ((cand_vy - prev_vy) / dt) * scale_a * dt,
                        -self.gait_cfg.max_vy_mps,
                        self.gait_cfg.max_vy_mps,
                    )
                )
                cand_wz = prev_wz + (cand_wz - prev_wz) * scale_a
                eff_ax = (cand_vx - prev_vx) / dt
                eff_ay = (cand_vy - prev_vy) / dt + 0.5 * (prev_vx + cand_vx) * cand_wz

            jerk_cand = (np.array([eff_ax, (cand_vy - prev_vy) / dt]) - prev_acc_xy) / dt
            forcing = np.array([eff_ax, eff_ay]) + 0.010 * jerk_cand
            _, _, pred_mm = _step_bessel_slosh_ode(
                self._eta_hat,
                self._deta_hat,
                forcing,
                dt=dt,
                omega_s=omega_s,
                zeta_s=zeta_s,
                vial_radius_m=self.slosh_cfg.vial_inner_radius_m,
            )
            best_cmd = np.array([cand_vx, cand_vy, cand_wz], dtype=np.float64)
            best_forcing = forcing
            if pred_mm <= target_slosh_cap_mm:
                break

        self._eta_hat, self._deta_hat, _ = _step_bessel_slosh_ode(
            self._eta_hat,
            self._deta_hat,
            best_forcing,
            dt=dt,
            omega_s=omega_s,
            zeta_s=zeta_s,
            vial_radius_m=self.slosh_cfg.vial_inner_radius_m,
        )
        return best_cmd


def expert_corridor_navigator(
    pose_xy_yaw: tuple[float, float, float],
    tof_rays: np.ndarray,
    corridor: SimReadyCorridorConfig,
    *,
    head_yaw_offset_rad: float = 0.0,
    gait_cfg: LIPMGaitConfig | None = None,
) -> np.ndarray:
    """Sensor-driven 13-ray ToF swept-tube navigator generating smooth `(vx, vy, wz)` actions."""
    cfg = LIPMGaitConfig() if gait_cfg is None else gait_cfg
    px, py, yaw = pose_xy_yaw
    gx, gy = corridor.beacon_xy
    dx_goal = gx - px
    dy_goal = gy - py
    dist_goal = math.hypot(dx_goal, dy_goal)
    if dist_goal <= corridor.dock_radius_m:
        return np.zeros(3, dtype=np.float64)

    goal_bearing = math.atan2(dy_goal, dx_goal)
    heading_err = _wrap_angle(goal_bearing - yaw)

    clean_tof = recover_tof_dropouts(tof_rays)
    px_b, py_b = tof_points_in_body_frame(clean_tof, head_yaw_offset_rad=head_yaw_offset_rad)

    right_space = float(np.mean(clean_tof[2:6]))
    left_space = float(np.mean(clean_tof[7:11]))
    preferred_side = 1.0 if left_space >= right_space else -1.0

    c_y = math.cos(-yaw)
    s_y = math.sin(-yaw)
    att_wx = dx_goal / max(dist_goal, 1e-4)
    att_wy = dy_goal / max(dist_goal, 1e-4)
    att_bx = c_y * att_wx - s_y * att_wy
    att_by = s_y * att_wx + c_y * att_wy

    rep_bx = 0.0
    rep_by = 0.0
    influence_r = 0.56
    for x_pt, y_pt in zip(px_b, py_b):
        if x_pt < -0.06:
            continue
        d_center = math.hypot(float(x_pt), float(y_pt))
        if d_center < influence_r:
            d_clear = max(0.06, d_center - 0.15)
            gain = ((1.0 / d_clear) - (1.0 / influence_r)) / (d_clear * d_clear)
            rep_bx -= 0.014 * gain * (float(x_pt) / max(d_center, 1e-3))
            if abs(float(y_pt)) < 0.04 and float(x_pt) > 0.0:
                lat_sign = preferred_side
            else:
                lat_sign = -1.0 if float(y_pt) > 0.0 else 1.0
            rep_by += 0.038 * gain * lat_sign

    comb_x = att_bx + rep_bx
    comb_y = att_by + rep_by
    desired_turn = math.atan2(comb_y, max(0.18, comb_x))

    wz_cmd = float(
        np.clip(1.35 * desired_turn + 0.35 * heading_err, -cfg.max_wz_radps, cfg.max_wz_radps)
    )
    vy_cmd = float(np.clip(0.16 * comb_y, -0.09, 0.09))

    front_narrow = float(np.min(clean_tof[5:8]))
    speed_scale = min(1.0, dist_goal / 0.42) * min(1.0, max(0.45, (front_narrow - 0.14) / 0.45))
    vx_cmd = float(np.clip(0.32 * speed_scale, 0.0, cfg.max_vx_mps))

    return np.array([vx_cmd, vy_cmd, wz_cmd], dtype=np.float64)


@dataclass(frozen=True)
class LocomotionStepTelemetry:
    step_idx: int
    time_sec: float
    pose_xy_yaw: tuple[float, float, float]
    vel_vx_vy_wz: tuple[float, float, float]
    zmp_local_xy_m: tuple[float, float]
    zmp_margin_m: float
    slosh_height_mm: float
    friction_utilization: float
    min_obstacle_clearance_m: float
    tof_rays_m: np.ndarray
    imu_6d: np.ndarray
    joint_q_dq: np.ndarray
    goal_heading: np.ndarray
    action_cmd: np.ndarray


@dataclass(frozen=True)
class LocomotionEpisodeResult:
    corridor_name: str
    steps_executed: int
    reached_dock: bool
    final_distance_to_dock_m: float
    min_obstacle_clearance_m: float
    max_slosh_height_mm: float
    headspace_limit_mm: float
    max_friction_ratio: float
    min_zmp_margin_m: float
    obstacle_collision: bool
    slosh_violation: bool
    tip_or_slip_violation: bool
    trajectory: tuple[LocomotionStepTelemetry, ...] = field(repr=False)

    @property
    def episode_safe_success(self) -> bool:
        return bool(
            self.reached_dock
            and not self.obstacle_collision
            and not self.slosh_violation
            and not self.tip_or_slip_violation
        )


def build_policy_observation(
    tof_rays: np.ndarray,
    imu_6d: np.ndarray,
    joint_q_dq: np.ndarray,
    goal_heading: np.ndarray,
) -> np.ndarray:
    """Concatenate 50-D Microduck edge telemetry vector `[tof(13), imu(6), q_dq(28), goal(3)]`."""
    clean_tof = recover_tof_dropouts(tof_rays)
    return np.concatenate(
        [
            np.asarray(clean_tof, dtype=np.float32).reshape(NUM_TOF_RAYS),
            np.asarray(imu_6d, dtype=np.float32).reshape(6),
            np.asarray(joint_q_dq, dtype=np.float32).reshape(28),
            np.asarray(goal_heading, dtype=np.float32).reshape(3),
        ],
        axis=0,
    )


def simulate_microduck_sil_episode(
    corridor: SimReadyCorridorConfig,
    *,
    policy_fn: Any | None = None,
    robot: MicroduckRobotSpec | None = None,
    shield: VialSloshShield | None = None,
    enable_shield: bool = True,
    gait_cfg: LIPMGaitConfig | None = None,
    slosh_cfg: VialSloshConfig | None = None,
    max_steps: int = 380,
    seed: int = 0,
    tof_noise_std_m: float = 0.012,
    tof_dropout_prob: float = 0.04,
    imu_accel_noise_std: float = 0.04,
    imu_gyro_noise_std: float = 0.015,
    imu_accel_bias: np.ndarray | None = None,
    imu_gyro_bias: np.ndarray | None = None,
    dagger_exploration_noise: float = 0.0,
) -> LocomotionEpisodeResult:
    """Run closed-loop 3D LIPM + ZMP + 14-DoF Footstep PD + Bessel Vial-Slosh SIL simulation."""
    rng = np.random.default_rng(seed)
    spec = parse_microduck_urdf() if robot is None else robot
    g_cfg = LIPMGaitConfig() if gait_cfg is None else gait_cfg
    s_cfg = (
        VialSloshConfig(headspace_limit_mm=corridor.vial_headspace_mm)
        if slosh_cfg is None
        else slosh_cfg
    )
    active_shield = VialSloshShield(s_cfg, g_cfg) if shield is None else shield
    active_shield.reset()

    acc_bias = (
        rng.uniform(-0.08, 0.08, size=3)
        if imu_accel_bias is None
        else np.asarray(imu_accel_bias, dtype=np.float64)
    )
    gyr_bias = (
        rng.uniform(-0.02, 0.02, size=3)
        if imu_gyro_bias is None
        else np.asarray(imu_gyro_bias, dtype=np.float64)
    )

    x_pos, y_pos = float(corridor.start_xy[0]), float(corridor.start_xy[1])
    yaw = float(corridor.start_yaw_rad)
    vel = np.zeros(3, dtype=np.float64)
    prev_acc_xy = np.zeros(2, dtype=np.float64)

    q_nom = nominal_crouch_joint_positions(knee_bend_rad=0.70)
    fk0 = compute_forward_kinematics(spec, q_nom, base_pos_xyz=(0.0, 0.0, 0.0))
    base_z = -float(np.mean(fk0["foot_corners_world"]["left"][:, 2]))
    q_cur = q_nom.copy()
    dq_cur = np.zeros_like(q_cur)

    act_joints = spec.actuated_joints()
    kps = np.array([j.drive_kp for j in act_joints], dtype=np.float64)
    kds = np.array([j.drive_kd for j in act_joints], dtype=np.float64)
    efforts = np.array([j.effort_nm for j in act_joints], dtype=np.float64)

    omega_s = s_cfg.slosh_natural_freq_rad_s()
    zeta_s = s_cfg.damping_ratio
    eta_xy = np.zeros(2, dtype=np.float64)
    deta_xy = np.zeros(2, dtype=np.float64)

    dt = g_cfg.dt_sec
    gait_phase = 0.0
    omega0 = g_cfg.omega0()

    min_clearance = obstacle_clearance_2d((x_pos, y_pos), corridor)
    max_slosh_mm = 0.0
    max_fric_ratio = 0.0
    min_zmp_margin = 0.045
    collision_flag = False
    slosh_fail_flag = False
    tip_or_slip_flag = False
    reached_dock = False

    trace: list[LocomotionStepTelemetry] = []

    for step_idx in range(max_steps):
        gx, gy = corridor.beacon_xy
        dist_goal = math.hypot(gx - x_pos, gy - y_pos)
        if dist_goal <= corridor.dock_radius_m:
            reached_dock = True
            break

        bearing = _wrap_angle(math.atan2(gy - y_pos, gx - x_pos) - yaw)
        goal_vec = np.array(
            [min(dist_goal, 4.0), math.sin(bearing), math.cos(bearing)],
            dtype=np.float64,
        )

        # Keep head aligned with body forward axis so 13-ray ToF channels preserve fixed body angles
        head_pan = 0.0
        tof_rays = raycast_head_tof(
            (x_pos, y_pos, yaw),
            corridor,
            head_yaw_offset_rad=head_pan,
            rng=rng,
            noise_std_m=tof_noise_std_m,
            dropout_prob=tof_dropout_prob,
        )

        cent_y = vel[0] * vel[2]
        imu_true_acc = np.array(
            [prev_acc_xy[0], prev_acc_xy[1] + cent_y, GRAVITY_MPS2],
            dtype=np.float64,
        )
        roll_osc = 0.025 * math.sin(2.0 * math.pi * gait_phase)
        imu_true_gyr = np.array(
            [
                2.0 * math.pi * 0.025 * math.cos(2.0 * math.pi * gait_phase) / g_cfg.step_period_sec,
                0.015 * prev_acc_xy[0],
                vel[2],
            ],
            dtype=np.float64,
        )
        imu_6d = np.concatenate(
            [
                imu_true_acc + acc_bias + rng.normal(0.0, imu_accel_noise_std, size=3),
                imu_true_gyr + gyr_bias + rng.normal(0.0, imu_gyro_noise_std, size=3),
            ]
        )

        joint_q_dq = np.concatenate([q_cur, dq_cur])
        obs_vec = build_policy_observation(tof_rays, imu_6d, joint_q_dq, goal_vec)

        if policy_fn is None:
            raw_cmd = expert_corridor_navigator(
                (x_pos, y_pos, yaw),
                tof_rays,
                corridor,
                head_yaw_offset_rad=head_pan,
                gait_cfg=g_cfg,
            )
        else:
            raw_cmd = np.asarray(policy_fn(obs_vec), dtype=np.float64).reshape(3)

        if enable_shield:
            expert_safe_cmd = active_shield.filter_action(
                raw_cmd,
                vel,
                prev_acc_xy,
                tof_rays,
                head_yaw_offset_rad=head_pan,
                headspace_mm=corridor.vial_headspace_mm,
            )
        else:
            expert_safe_cmd = np.array(
                [
                    float(np.clip(raw_cmd[0], 0.0, g_cfg.max_vx_mps)),
                    float(np.clip(raw_cmd[1], -g_cfg.max_vy_mps, g_cfg.max_vy_mps)),
                    float(np.clip(raw_cmd[2], -g_cfg.max_wz_radps, g_cfg.max_wz_radps)),
                ],
                dtype=np.float64,
            )

        # Optional DAgger state-perturbation exploration: execute slightly perturbed step while
        # recording the true clean expert_safe_cmd as the supervised action label!
        if policy_fn is None and dagger_exploration_noise > 0.0:
            jitter = rng.normal(0.0, dagger_exploration_noise, size=3) * np.array([0.12, 0.08, 0.45])
            exec_cmd = np.array(
                [
                    float(np.clip(expert_safe_cmd[0] + jitter[0], 0.0, g_cfg.max_vx_mps)),
                    float(np.clip(expert_safe_cmd[1] + jitter[1], -g_cfg.max_vy_mps, g_cfg.max_vy_mps)),
                    float(np.clip(expert_safe_cmd[2] + jitter[2], -g_cfg.max_wz_radps, g_cfg.max_wz_radps)),
                ],
                dtype=np.float64,
            )
        else:
            exec_cmd = expert_safe_cmd

        lin_ax = (exec_cmd[0] - vel[0]) / dt
        lin_ay = (exec_cmd[1] - vel[1]) / dt
        jerk_xy = (np.array([lin_ax, lin_ay]) - prev_acc_xy) / dt
        eff_ax = lin_ax
        eff_ay = lin_ay + 0.5 * (vel[0] + exec_cmd[0]) * exec_cmd[2]

        eff_com_z = g_cfg.com_height_m + 0.028 * corridor.vial_payload_kg
        zmp_x = -(eff_com_z / GRAVITY_MPS2) * eff_ax
        zmp_y = -(eff_com_z / GRAVITY_MPS2) * eff_ay
        zmp_margin_x = g_cfg.zmp_foot_half_length_m - abs(zmp_x)
        zmp_margin_y = g_cfg.zmp_foot_half_width_m - abs(zmp_y)
        zmp_margin = float(min(zmp_margin_x, zmp_margin_y))
        min_zmp_margin = min(min_zmp_margin, zmp_margin)

        local_mu = corridor.local_floor_friction(x_pos)
        horiz_acc = math.hypot(eff_ax, eff_ay)
        fric_util = (horiz_acc / GRAVITY_MPS2) / max(local_mu, 1e-4)
        max_fric_ratio = max(max_fric_ratio, fric_util)

        forcing_xy = np.array([eff_ax, eff_ay]) + 0.010 * jerk_xy
        eta_xy, deta_xy, peak_step_slosh_mm = _step_bessel_slosh_ode(
            eta_xy,
            deta_xy,
            forcing_xy,
            dt=dt,
            omega_s=omega_s,
            zeta_s=zeta_s,
            vial_radius_m=s_cfg.vial_inner_radius_m,
        )

        max_slosh_mm = max(max_slosh_mm, peak_step_slosh_mm)
        if peak_step_slosh_mm > corridor.vial_headspace_mm:
            slosh_fail_flag = True

        slip_yaw_kick = 0.0
        if fric_util > 1.0 or zmp_margin < 0.0:
            tip_or_slip_flag = True
            slip_yaw_kick = float(rng.normal(0.0, 0.08))

        vel = exec_cmd.copy()
        prev_acc_xy = np.array([lin_ax, lin_ay], dtype=np.float64)
        c_yaw = math.cos(yaw)
        s_yaw = math.sin(yaw)
        vx_world = c_yaw * vel[0] - s_yaw * vel[1]
        vy_world = s_yaw * vel[0] + c_yaw * vel[1]
        x_pos += vx_world * dt
        y_pos += vy_world * dt
        yaw = _wrap_angle(yaw + vel[2] * dt + slip_yaw_kick)

        speed_norm = math.hypot(vel[0], vel[1]) + 0.15 * abs(vel[2])
        if speed_norm > 0.015:
            gait_phase = (gait_phase + dt / (2.0 * g_cfg.step_period_sec)) % 1.0
        left_is_swing = gait_phase < 0.5
        half_phase = (gait_phase * 2.0) if left_is_swing else ((gait_phase - 0.5) * 2.0)

        cp_x = 0.5 * vel[0] * g_cfg.step_period_sec + 0.18 * (vel[0] / omega0)
        cp_y = 0.5 * vel[1] * g_cfg.step_period_sec + 0.15 * (vel[1] / omega0)
        swing_arc = 2.0 * half_phase - 1.0
        swing_z = (
            g_cfg.swing_clearance_m * (math.sin(math.pi * half_phase) ** 2)
            if speed_norm > 0.015
            else 0.0
        )
        lateral_sway = 0.016 * math.sin(2.0 * math.pi * gait_phase) if speed_norm > 0.015 else 0.0

        base_world = np.array([x_pos - s_yaw * lateral_sway, y_pos + c_yaw * lateral_sway, base_z])
        for side_idx, (side_name, sgn_y, is_sw) in enumerate(
            (("left", 1.0, left_is_swing), ("right", -1.0, not left_is_swing))
        ):
            step_x_body = (swing_arc * cp_x) if is_sw else (-swing_arc * cp_x)
            step_y_body = sgn_y * HIP_LATERAL_OFFSET_M + ((swing_arc * cp_y) if is_sw else 0.0)
            foot_z = swing_z if is_sw else 0.0
            foot_world = np.array(
                [
                    x_pos + c_yaw * step_x_body - s_yaw * step_y_body,
                    y_pos + s_yaw * step_x_body + c_yaw * step_y_body,
                    foot_z,
                ],
                dtype=np.float64,
            )
            q_leg_des = solve_leg_ik(side_name, base_world, yaw, foot_world, yaw)
            sl = slice(0, 6) if side_idx == 0 else slice(6, 12)
            q_des_clamped = np.clip(
                q_leg_des,
                [j.lower_rad for j in act_joints[sl]],
                [j.upper_rad for j in act_joints[sl]],
            )
            for _ in range(4):
                dt_inner = dt / 4.0
                tau_leg = np.clip(
                    kps[sl] * (q_des_clamped - q_cur[sl]) - kds[sl] * dq_cur[sl],
                    -efforts[sl],
                    efforts[sl],
                )
                dq_cur[sl] = 0.72 * dq_cur[sl] + dt_inner * (tau_leg / 0.014)
                q_cur[sl] = q_cur[sl] + dt_inner * dq_cur[sl]

        q_head_des = np.array([head_pan, 0.12 - 0.04 * roll_osc], dtype=np.float64)
        dq_cur[12:14] = (q_head_des - q_cur[12:14]) / dt
        q_cur[12:14] = q_head_des
        q_cur, _ = snap_joints_to_limits(spec, q_cur)

        clear_now = obstacle_clearance_2d((x_pos, y_pos), corridor)
        min_clearance = min(min_clearance, clear_now)
        if clear_now <= 0.0:
            collision_flag = True

        trace.append(
            LocomotionStepTelemetry(
                step_idx=step_idx,
                time_sec=round((step_idx + 1) * dt, 4),
                pose_xy_yaw=(x_pos, y_pos, yaw),
                vel_vx_vy_wz=(float(vel[0]), float(vel[1]), float(vel[2])),
                zmp_local_xy_m=(float(zmp_x), float(zmp_y)),
                zmp_margin_m=zmp_margin,
                slosh_height_mm=peak_step_slosh_mm,
                friction_utilization=fric_util,
                min_obstacle_clearance_m=clear_now,
                tof_rays_m=tof_rays.astype(np.float32),
                imu_6d=imu_6d.astype(np.float32),
                joint_q_dq=joint_q_dq.astype(np.float32),
                goal_heading=goal_vec.astype(np.float32),
                action_cmd=expert_safe_cmd.astype(np.float32),
            )
        )

        if collision_flag:
            break

    final_dist = math.hypot(corridor.beacon_xy[0] - x_pos, corridor.beacon_xy[1] - y_pos)
    if final_dist <= corridor.dock_radius_m and not collision_flag:
        reached_dock = True

    return LocomotionEpisodeResult(
        corridor_name=corridor.corridor_name,
        steps_executed=len(trace),
        reached_dock=reached_dock,
        final_distance_to_dock_m=float(final_dist),
        min_obstacle_clearance_m=float(min_clearance),
        max_slosh_height_mm=float(max_slosh_mm),
        headspace_limit_mm=float(corridor.vial_headspace_mm),
        max_friction_ratio=float(max_fric_ratio),
        min_zmp_margin_m=float(min_zmp_margin),
        obstacle_collision=collision_flag,
        slosh_violation=slosh_fail_flag,
        tip_or_slip_violation=tip_or_slip_flag,
        trajectory=tuple(trace),
    )


# ---------------------------------------------------------------------------
# Step 3B: Domain-Randomized Synthetic Sensor Dataset Generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticSplitArrays:
    tof_rays: np.ndarray  # (N, 13) float32
    imu_6d: np.ndarray  # (N, 6) float32
    joint_q_dq: np.ndarray  # (N, 28) float32
    goal_heading: np.ndarray  # (N, 3) float32
    safe_action: np.ndarray  # (N, 3) float32 [vx, vy, wz]
    episode_ids: np.ndarray  # (N,) int32

    @property
    def num_samples(self) -> int:
        return int(self.safe_action.shape[0])

    def stacked_observations(self) -> np.ndarray:
        cleaned_tof = np.vstack([recover_tof_dropouts(row) for row in self.tof_rays]).astype(
            np.float32
        )
        return np.concatenate(
            [cleaned_tof, self.imu_6d, self.joint_q_dq, self.goal_heading],
            axis=1,
        ).astype(np.float32)


@dataclass(frozen=True)
class SyntheticLocomotionDataset:
    train: SyntheticSplitArrays
    val: SyntheticSplitArrays
    ood_test: SyntheticSplitArrays
    train_corridors: tuple[SimReadyCorridorConfig, ...] = field(repr=False)
    val_corridors: tuple[SimReadyCorridorConfig, ...] = field(repr=False)
    ood_corridors: tuple[SimReadyCorridorConfig, ...] = field(repr=False)
    metadata: dict[str, Any] = field(default_factory=dict)


def _collect_episodes_into_split(
    corridors: list[SimReadyCorridorConfig],
    *,
    robot: MicroduckRobotSpec,
    base_seed: int,
    ood_sensor_stress: bool = False,
    dagger_noise: float = 0.0,
) -> SyntheticSplitArrays:
    tof_list: list[np.ndarray] = []
    imu_list: list[np.ndarray] = []
    q_list: list[np.ndarray] = []
    goal_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    ep_ids: list[np.ndarray] = []

    for ep_idx, corr in enumerate(corridors):
        ep_rng = np.random.default_rng(base_seed + ep_idx * 97)
        tof_noise = (
            float(ep_rng.uniform(0.018, 0.030))
            if ood_sensor_stress
            else float(ep_rng.uniform(0.005, 0.018))
        )
        tof_drop = (
            float(ep_rng.uniform(0.08, 0.14))
            if ood_sensor_stress
            else float(ep_rng.uniform(0.0, 0.06))
        )
        acc_noise = (
            float(ep_rng.uniform(0.05, 0.08))
            if ood_sensor_stress
            else float(ep_rng.uniform(0.02, 0.05))
        )
        gyr_noise = (
            float(ep_rng.uniform(0.02, 0.035))
            if ood_sensor_stress
            else float(ep_rng.uniform(0.008, 0.02))
        )

        # Half of training episodes use mild DAgger state jitter so the policy learns off-track recovery
        ep_dagger = dagger_noise if (ep_idx % 2 == 1) else 0.0
        res = simulate_microduck_sil_episode(
            corr,
            policy_fn=None,
            robot=robot,
            enable_shield=True,
            seed=base_seed + ep_idx * 31,
            tof_noise_std_m=tof_noise,
            tof_dropout_prob=tof_drop,
            imu_accel_noise_std=acc_noise,
            imu_gyro_noise_std=gyr_noise,
            dagger_exploration_noise=ep_dagger,
        )
        if not res.trajectory:
            continue
        tof_list.append(np.vstack([s.tof_rays_m for s in res.trajectory]))
        imu_list.append(np.vstack([s.imu_6d for s in res.trajectory]))
        q_list.append(np.vstack([s.joint_q_dq for s in res.trajectory]))
        goal_list.append(np.vstack([s.goal_heading for s in res.trajectory]))
        act_list.append(np.vstack([s.action_cmd for s in res.trajectory]))
        ep_ids.append(np.full(len(res.trajectory), ep_idx, dtype=np.int32))

    return SyntheticSplitArrays(
        tof_rays=np.vstack(tof_list).astype(np.float32),
        imu_6d=np.vstack(imu_list).astype(np.float32),
        joint_q_dq=np.vstack(q_list).astype(np.float32),
        goal_heading=np.vstack(goal_list).astype(np.float32),
        safe_action=np.vstack(act_list).astype(np.float32),
        episode_ids=np.concatenate(ep_ids).astype(np.int32),
    )


def generate_synthetic_locomotion_dataset(
    *,
    n_train_episodes: int = 24,
    n_val_episodes: int = 6,
    n_ood_episodes: int = 8,
    seed: int = 42,
) -> SyntheticLocomotionDataset:
    """Generate episode-disjoint domain-randomized synthetic sensor & safe-action datasets."""
    if n_train_episodes < 2 or n_val_episodes < 1 or n_ood_episodes < 1:
        raise ValueError("Episode counts must satisfy n_train >= 2, n_val >= 1, n_ood >= 1.")

    rng = np.random.default_rng(seed)
    robot = parse_microduck_urdf()

    train_corridors = [
        sample_randomized_corridor(rng, ood_stress=False, corridor_index=i)
        for i in range(n_train_episodes)
    ]
    val_corridors = [
        sample_randomized_corridor(rng, ood_stress=False, corridor_index=100 + i)
        for i in range(n_val_episodes)
    ]
    ood_corridors = [build_simready_corridor_config("ood_wet_stress")] + [
        sample_randomized_corridor(rng, ood_stress=True, corridor_index=200 + i)
        for i in range(n_ood_episodes - 1)
    ]

    train_split = _collect_episodes_into_split(
        train_corridors,
        robot=robot,
        base_seed=seed * 10 + 1,
        ood_sensor_stress=False,
        dagger_noise=0.35,
    )
    val_split = _collect_episodes_into_split(
        val_corridors,
        robot=robot,
        base_seed=seed * 10 + 5001,
        ood_sensor_stress=False,
        dagger_noise=0.0,
    )
    ood_split = _collect_episodes_into_split(
        ood_corridors,
        robot=robot,
        base_seed=seed * 10 + 9001,
        ood_sensor_stress=True,
        dagger_noise=0.0,
    )

    return SyntheticLocomotionDataset(
        train=train_split,
        val=val_split,
        ood_test=ood_split,
        train_corridors=tuple(train_corridors),
        val_corridors=tuple(val_corridors),
        ood_corridors=tuple(ood_corridors),
        metadata={
            "seed": seed,
            "observation_dim": POLICY_OBSERVATION_DIM,
            "action_dim": 3,
            "train_episodes": n_train_episodes,
            "val_episodes": n_val_episodes,
            "ood_episodes": n_ood_episodes,
            "train_samples": train_split.num_samples,
            "val_samples": val_split.num_samples,
            "ood_samples": ood_split.num_samples,
        },
    )


# ---------------------------------------------------------------------------
# Step 3C: Sim-to-Real Policy Training, W8A8 Quantization & ONNX Export
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimToRealPolicyBundle:
    obs_mean: np.ndarray
    obs_std: np.ndarray
    dumb_mean_action: np.ndarray
    ridge_model: Ridge
    fp32_layers: list[tuple[np.ndarray, np.ndarray]]
    w8a8_model: QuantizedModel
    onnx_qlinear_graph: dict[str, Any]
    onnx_qdq_graph: dict[str, Any]
    onnx_qlinear_bytes: bytes
    onnx_qdq_bytes: bytes
    fp32_nbytes: int
    w8a8_nbytes: int
    int32_mac_safe: bool
    max_safe_fan_in: int
    metrics: dict[str, float]

    def normalize_obs(self, obs_raw: np.ndarray) -> np.ndarray:
        arr = np.asarray(obs_raw, dtype=np.float32)
        z = (arr - self.obs_mean) / self.obs_std
        return np.clip(z, -6.0, 6.0).astype(np.float32)

    def predict_fp32(self, obs_raw: np.ndarray) -> np.ndarray:
        z = self.normalize_obs(obs_raw)
        return forward(self.fp32_layers, z, activation="relu")

    def predict_w8a8_int8(self, obs_raw: np.ndarray) -> np.ndarray:
        z = self.normalize_obs(obs_raw)
        return self.w8a8_model.forward_int8(z)

    def predict_onnx_qlinear(self, obs_raw: np.ndarray) -> np.ndarray:
        z = self.normalize_obs(obs_raw)
        return evaluate_quantized_graph(self.onnx_qlinear_graph, z)

    def predict_ridge(self, obs_raw: np.ndarray) -> np.ndarray:
        z = self.normalize_obs(obs_raw)
        was_1d = z.ndim == 1
        pred = self.ridge_model.predict(z.reshape(1, -1) if was_1d else z).astype(np.float32)
        return pred.reshape(-1) if was_1d else pred


def _action_r2_and_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    diff = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    rmse = float(np.sqrt(np.mean(diff * diff)))
    ss_res = float(np.sum(diff * diff))
    mean_y = np.mean(y_true, axis=0, keepdims=True)
    ss_tot = float(np.sum((y_true - mean_y) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return float(r2), rmse


def train_and_export_sim2real_policy(
    dataset: SyntheticLocomotionDataset,
    *,
    hidden_sizes: tuple[int, ...] = (64, 32),
    max_iter: int = 360,
    seed: int = 42,
    export_dir: str | Path | None = None,
) -> SimToRealPolicyBundle:
    """Train compact Microduck Sim-to-Real MLP policy and export `W8A8` `ONNX` (`opset=21`) & `.lft1`."""
    X_tr_raw = dataset.train.stacked_observations()
    y_tr = dataset.train.safe_action
    X_val_raw = dataset.val.stacked_observations()
    y_val = dataset.val.safe_action
    X_ood_raw = dataset.ood_test.stacked_observations()
    y_ood = dataset.ood_test.safe_action

    # Fit standardizer strictly on train split (zero validation / OOD test leakage!)
    obs_mean = np.mean(X_tr_raw, axis=0).astype(np.float32)
    obs_std = np.maximum(np.std(X_tr_raw, axis=0), 1e-3).astype(np.float32)

    X_tr = np.clip((X_tr_raw - obs_mean) / obs_std, -6.0, 6.0).astype(np.float32)
    X_val = np.clip((X_val_raw - obs_mean) / obs_std, -6.0, 6.0).astype(np.float32)
    X_ood = np.clip((X_ood_raw - obs_mean) / obs_std, -6.0, 6.0).astype(np.float32)

    dumb_mean = np.mean(y_tr, axis=0).astype(np.float32)
    dumb_ood_pred = np.broadcast_to(dumb_mean, y_ood.shape)
    dumb_r2, dumb_rmse = _action_r2_and_rmse(y_ood, dumb_ood_pred)

    ridge = Ridge(alpha=4.0, random_state=seed)
    ridge.fit(X_tr, y_tr)
    ridge_ood_pred = ridge.predict(X_ood).astype(np.float32)
    ridge_r2, ridge_rmse = _action_r2_and_rmse(y_ood, ridge_ood_pred)

    mlp = MLPRegressor(
        hidden_layer_sizes=hidden_sizes,
        activation="relu",
        solver="adam",
        alpha=2e-3,
        batch_size=min(128, max(32, X_tr.shape[0] // 8)),
        learning_rate_init=2.5e-3,
        max_iter=max_iter,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=20,
        random_state=seed,
    )
    mlp.fit(X_tr, y_tr)
    fp32_layers = get_layers(mlp, require_relu=True)

    w8a8_model = quantize_model(
        fp32_layers,
        bits=8,
        per_channel=True,
        mode="symmetric",
        clip_search="activation_mse",
        X_cal=X_val,
        activation="relu",
        calibrate_static_act_clips=True,
        # Full calibration range: the OOD stress corridors push activations past p99.5, and the
        # ONNX qlinear export now uses exactly these clips (#48).
        cal_act_clip_percentile=100.0,
    )

    k_max = max_safe_int32_fan_in(act_bits=8, weight_bits=8)
    mac_safe = all(verify_int32_mac_bound(layer.shape[0], 127, 127) for layer in w8a8_model.layers)

    onnx_qlin_graph = export_quantized_graph(
        w8a8_model,
        opset=21,
        operator_mode="qlinear",
        graph_name="microduck_sim2real_locomotion_w8a8",
        X_cal=X_val,
    )
    onnx_qdq_graph = export_quantized_graph(
        w8a8_model,
        opset=21,
        operator_mode="qdq",
        graph_name="microduck_sim2real_locomotion_qdq",
        X_cal=X_val,
    )
    onnx_qlin_bytes = export_quantized_onnx(
        w8a8_model,
        opset=21,
        operator_mode="qlinear",
        graph_name="microduck_sim2real_locomotion_w8a8",
        X_cal=X_val,
    )
    onnx_qdq_bytes = export_quantized_onnx(
        w8a8_model,
        opset=21,
        operator_mode="qdq",
        graph_name="microduck_sim2real_locomotion_qdq",
        X_cal=X_val,
    )

    fp32_val_pred = forward(fp32_layers, X_val, activation="relu")
    fp32_ood_pred = forward(fp32_layers, X_ood, activation="relu")
    w8a8_ood_pred = w8a8_model.forward_int8(X_ood)
    qlin_ood_pred = evaluate_quantized_graph(onnx_qlin_graph, X_ood)
    _, c99_ood_pred = simulate_c99_fixed_point(w8a8_model, X_ood, X_cal=X_val)

    val_r2, val_rmse = _action_r2_and_rmse(y_val, fp32_val_pred)
    fp32_r2, fp32_rmse = _action_r2_and_rmse(y_ood, fp32_ood_pred)
    w8a8_r2, w8a8_rmse = _action_r2_and_rmse(y_ood, w8a8_ood_pred)
    qlin_r2, qlin_rmse = _action_r2_and_rmse(y_ood, qlin_ood_pred)
    qlin_vs_c99_rmse = float(np.sqrt(np.mean((qlin_ood_pred - c99_ood_pred) ** 2)))
    fp32_vs_qlin_rmse = float(np.sqrt(np.mean((fp32_ood_pred - qlin_ood_pred) ** 2)))

    raw_bytes = fp32_bytes(fp32_layers)
    quant_bytes = w8a8_model.nbytes

    if export_dir is not None:
        out_dir = Path(export_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "microduck_policy_w8a8_qlinear.onnx").write_bytes(onnx_qlin_bytes)
        (out_dir / "microduck_policy_w8a8_qdq.onnx").write_bytes(onnx_qdq_bytes)
        (out_dir / "microduck_policy_w8a8_graph.json").write_text(
            json.dumps(onnx_qlin_graph, indent=2) + "\n",
            encoding="utf-8",
        )
        save_quantized_binary(w8a8_model, out_dir / "microduck_policy_w8a8.lft1")
        manifest = {
            "robot": "microduck_biped_14dof",
            "observation_dim": POLICY_OBSERVATION_DIM,
            "action_dim": 3,
            "action_names": ["vx_mps", "vy_mps", "wz_radps"],
            "obs_mean": [float(v) for v in obs_mean],
            "obs_std": [float(v) for v in obs_std],
            "n_params": n_params(fp32_layers),
            "fp32_nbytes": raw_bytes,
            "w8a8_nbytes": quant_bytes,
            "compression_ratio": round(raw_bytes / max(quant_bytes, 1), 4),
            "onnx_opset": 21,
            "int32_mac_safe": mac_safe,
        }
        (out_dir / "microduck_sim2real_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )

    metrics = {
        "n_params": float(n_params(fp32_layers)),
        "fp32_nbytes": float(raw_bytes),
        "w8a8_nbytes": float(quant_bytes),
        "compression_ratio": float(raw_bytes / max(quant_bytes, 1)),
        "dumb_ood_r2": dumb_r2,
        "dumb_ood_rmse": dumb_rmse,
        "ridge_ood_r2": ridge_r2,
        "ridge_ood_rmse": ridge_rmse,
        "fp32_val_r2": val_r2,
        "fp32_val_rmse": val_rmse,
        "fp32_ood_r2": fp32_r2,
        "fp32_ood_rmse": fp32_rmse,
        "w8a8_ood_r2": w8a8_r2,
        "w8a8_ood_rmse": w8a8_rmse,
        "onnx_qlinear_ood_r2": qlin_r2,
        "onnx_qlinear_ood_rmse": qlin_rmse,
        "fp32_vs_onnx_qlinear_rmse": fp32_vs_qlin_rmse,
        "onnx_qlinear_vs_c99_rmse": qlin_vs_c99_rmse,
    }

    return SimToRealPolicyBundle(
        obs_mean=obs_mean,
        obs_std=obs_std,
        dumb_mean_action=dumb_mean,
        ridge_model=ridge,
        fp32_layers=fp32_layers,
        w8a8_model=w8a8_model,
        onnx_qlinear_graph=onnx_qlin_graph,
        onnx_qdq_graph=onnx_qdq_graph,
        onnx_qlinear_bytes=onnx_qlin_bytes,
        onnx_qdq_bytes=onnx_qdq_bytes,
        fp32_nbytes=raw_bytes,
        w8a8_nbytes=quant_bytes,
        int32_mac_safe=mac_safe,
        max_safe_fan_in=k_max,
        metrics=metrics,
    )


@dataclass(frozen=True)
class ClosedLoopPolicyMetrics:
    controller_name: str
    num_episodes: int
    dock_arrival_rate: float
    safe_success_rate: float
    collision_rate: float
    slosh_violation_rate: float
    tip_or_slip_rate: float
    mean_min_clearance_m: float
    max_slosh_mm: float
    max_friction_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _evaluate_controller_on_corridors(
    name: str,
    corridors: tuple[SimReadyCorridorConfig, ...],
    policy_fn: Any,
    *,
    robot: MicroduckRobotSpec,
    enable_shield: bool,
    seed_offset: int,
) -> ClosedLoopPolicyMetrics:
    results: list[LocomotionEpisodeResult] = []
    for idx, corr in enumerate(corridors):
        res = simulate_microduck_sil_episode(
            corr,
            policy_fn=policy_fn,
            robot=robot,
            enable_shield=enable_shield,
            seed=seed_offset + idx * 53,
            tof_noise_std_m=0.020,
            tof_dropout_prob=0.10,
            imu_accel_noise_std=0.06,
            imu_gyro_noise_std=0.025,
        )
        results.append(res)

    n_ep = max(len(results), 1)
    return ClosedLoopPolicyMetrics(
        controller_name=name,
        num_episodes=len(results),
        dock_arrival_rate=float(sum(r.reached_dock for r in results) / n_ep),
        safe_success_rate=float(sum(r.episode_safe_success for r in results) / n_ep),
        collision_rate=float(sum(r.obstacle_collision for r in results) / n_ep),
        slosh_violation_rate=float(sum(r.slosh_violation for r in results) / n_ep),
        tip_or_slip_rate=float(sum(r.tip_or_slip_violation for r in results) / n_ep),
        mean_min_clearance_m=float(np.mean([r.min_obstacle_clearance_m for r in results])),
        max_slosh_mm=float(max(r.max_slosh_height_mm for r in results)),
        max_friction_ratio=float(max(r.max_friction_ratio for r in results)),
    )


def evaluate_closed_loop_sim2real(
    bundle: SimToRealPolicyBundle,
    corridors: tuple[SimReadyCorridorConfig, ...],
    *,
    seed: int = 777,
) -> dict[str, ClosedLoopPolicyMetrics]:
    """Evaluate closed-loop OOD corridor navigation across baselines, unshielded, and W8A8 ONNX."""
    robot = parse_microduck_urdf()

    def dumb_policy(_obs: np.ndarray) -> np.ndarray:
        return bundle.dumb_mean_action

    def unshielded_mlp(obs: np.ndarray) -> np.ndarray:
        return bundle.predict_fp32(obs)

    return {
        "dumb_mean_unshielded": _evaluate_controller_on_corridors(
            "Dumb Mean-Action Baseline (Unshielded)",
            corridors,
            dumb_policy,
            robot=robot,
            enable_shield=False,
            seed_offset=seed,
        ),
        "ridge_unshielded": _evaluate_controller_on_corridors(
            "Linear Ridge Baseline (Unshielded)",
            corridors,
            bundle.predict_ridge,
            robot=robot,
            enable_shield=False,
            seed_offset=seed,
        ),
        "mlp_fp32_unshielded": _evaluate_controller_on_corridors(
            "Sim2Real MLP FP32 (Unshielded)",
            corridors,
            unshielded_mlp,
            robot=robot,
            enable_shield=False,
            seed_offset=seed,
        ),
        "mlp_fp32_shielded": _evaluate_controller_on_corridors(
            "Sim2Real MLP FP32 + VialSloshShield",
            corridors,
            bundle.predict_fp32,
            robot=robot,
            enable_shield=True,
            seed_offset=seed,
        ),
        "onnx_w8a8_qlinear_shielded": _evaluate_controller_on_corridors(
            "Sim2Real ONNX W8A8 QLinear + VialSloshShield",
            corridors,
            bundle.predict_onnx_qlinear,
            robot=robot,
            enable_shield=True,
            seed_offset=seed,
        ),
    }


def run_microduck_isaac_sil_pipeline(
    *,
    export_dir: str | Path | None = None,
    seed: int = 42,
    n_train_episodes: int = 24,
    n_val_episodes: int = 6,
    n_ood_episodes: int = 8,
) -> dict[str, Any]:
    """Execute the end-to-end 3-step Isaac Sim Microduck onboarding, SIL & W8A8 ONNX pipeline."""
    robot = parse_microduck_urdf()
    calibration = run_virtual_stand_calibration(robot)

    corridor_nominal = build_simready_corridor_config("nominal")
    out_dir = Path(export_dir) if export_dir is not None else None
    usda_path = (out_dir / "microduck_simready_corridor.usda") if out_dir is not None else None
    usda_stage = populate_simready_lab_scene(corridor_nominal, robot=robot, output_path=usda_path)
    usd_audit = audit_usd_stage(usda_stage, require_simready_scene=True)

    dataset = generate_synthetic_locomotion_dataset(
        n_train_episodes=n_train_episodes,
        n_val_episodes=n_val_episodes,
        n_ood_episodes=n_ood_episodes,
        seed=seed,
    )
    bundle = train_and_export_sim2real_policy(dataset, seed=seed, export_dir=out_dir)
    closed_loop = evaluate_closed_loop_sim2real(bundle, dataset.ood_corridors, seed=seed + 700)

    return {
        "robot": {
            "name": robot.robot_name,
            "actuated_dof": len(robot.actuated_joint_names),
            "total_dry_mass_kg": round(robot.total_mass_kg, 4),
            "sensors": list(robot.sensor_frames),
        },
        "step1_virtual_stand_calibration": calibration.to_dict(),
        "step2_simready_usd_audit": usd_audit.to_dict(),
        "step3_synthetic_dataset": dataset.metadata,
        "step3_policy_quantization_metrics": bundle.metrics,
        "step3_closed_loop_ood_evaluation": {k: v.to_dict() for k, v in closed_loop.items()},
    }


def main() -> int:
    report = run_microduck_isaac_sil_pipeline()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
