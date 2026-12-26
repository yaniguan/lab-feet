# NVIDIA Isaac Sim Microduck Onboarding, SimReady Corridor SIL & W8A8 ONNX Sim-to-Real Tutorial

This tutorial walks through onboarding Auto-Lab's L0 bipedal sample-courier robot (**Microduck**, 14-DoF miniature wet-lab courier) into **NVIDIA Isaac Sim / OpenUSD (`#usda 1.0`)**, populating a **SimReady wet-lab obstacle corridor**, validating the locomotion and wet-lab **Vial-Slosh Acceleration Shield** in closed-loop **Software-in-the-Loop (SIL)**, generating domain-randomized synthetic sensor telemetry, and exporting a `W8A8` (`INT8` weights / `INT8` activations) `ONNX` (`opset=21`) policy for MCU / Jetson Orin edge deployment.

## Architecture Overview

```mermaid
flowchart LR
    A["Step 1: 14-DoF Microduck URDF<br/>microduck_biped.urdf"] --> B["OpenUSD #usda 1.0 Articulation<br/>ArticulationRootAPI + 14 DriveAPI<br/>Virtual Stand Snap-to-Limits & CoM Check"]
    B --> C["Step 2: SimReady Lab Corridor<br/>UsdPhysics Mass/Friction/Collider +<br/>SemanticsAPI Class Tags"]
    C --> D["Step 3A: Closed-Loop SIL & Data Gen<br/>3D LIPM + ZMP + 14-DoF Leg IK/PD +<br/>13-Ray ToF + 6D IMU + VialSloshShield"]
    D --> E["Step 3B: Sim-to-Real Edge Export<br/>50-64-32-3 MLP -> W8A8 QuantizedModel -> .onnx (opset 21) & .lft1"]
```

All components live in [`src/lab_feet/microduck_isaac_sil.py`](../src/lab_feet/microduck_isaac_sil.py) and [`src/lab_feet/resources/microduck_biped.urdf`](../src/lab_feet/resources/microduck_biped.urdf), using only `numpy`, `scikit-learn`, and the Python standard library at export/SIL time while emitting standard binary `.onnx` `ModelProto` graphs executable directly in `onnxruntime` and NVIDIA TensorRT.

---

## Step 1: Import the 14-DoF Microduck Robot & Run Virtual Stand Calibration

### 1.1 Kinematic & Sensor Layout (`microduck_biped.urdf`)

Microduck is a `2.76 kg` dry-mass (`~3.08 - 3.18 kg` loaded with a dorsal 4-vial sample rack), `0.264 m` standing-torso-height bipedal courier equipped with **14 actuated revolute degrees of freedom** and **4 dedicated Isaac Sim sensor frames**:

| Subsystem | Actuated Revolute Joints | Fixed Sensor / Payload Frames |
| :--- | :--- | :--- |
| **Torso & Dorsal Payload** | None (`base_torso` floating articulation root) | `torso_imu` (200 Hz 6-axis MEMS IMU), `vial_rack_link` (4-vial dorsal carrier) |
| **Left Leg (6 DoF)** | `left_hip_yaw`, `left_hip_roll`, `left_hip_pitch`, `left_knee_pitch`, `left_ankle_pitch`, `left_ankle_roll` | `foot_contact_L` (`IsaacContactSensor` on webbed sole plane `z = -0.016 m`) |
| **Right Leg (6 DoF)** | `right_hip_yaw`, `right_hip_roll`, `right_hip_pitch`, `right_knee_pitch`, `right_ankle_pitch`, `right_ankle_roll` | `foot_contact_R` (`IsaacContactSensor` on webbed sole plane `z = -0.016 m`) |
| **Neck & Head Turret (2 DoF)** | `head_yaw`, `head_pitch` | `head_tof_depth` (13-ray `180 deg` panoramic multi-zone Time-of-Flight depth array) |

### 1.2 Emitting OpenUSD (`#usda 1.0`) & Running Virtual Stand Preflight

Before placing any bipedal robot onto a contact floor in Isaac Sim, suspend it on a virtual calibration gantry (`calibration_stand`) to verify joint-axis signs, PD `DriveAPI` gains, joint-limit clamping ("Snap-to-Limits"), foot sole coplanarity, and the static Center-of-Mass (`CoM`) convex support polygon:

```python
from lab_feet.microduck_isaac_sil import (
    audit_usd_stage,
    emit_microduck_usd_stage,
    parse_microduck_urdf,
    run_virtual_stand_calibration,
)

robot = parse_microduck_urdf()
cal = run_virtual_stand_calibration(robot, stand_height_m=0.34, vial_payload_kg=0.32)
assert cal.calibration_passed is True
print(f"Post-snap limit violations: {cal.post_snap_limit_violations}")
print(f"Loaded static CoM margin:   {cal.static_com_margin_loaded_m * 1e3:.2f} mm")

usda_robot = emit_microduck_usd_stage(robot, output_path="reports/microduck_only.usda")
assert audit_usd_stage(usda_robot, require_simready_scene=False).valid
```

### 1.3 Loading directly in NVIDIA Isaac Sim (4.5 / 5.0) & Isaac Lab / Newton

You can either open the emitted `microduck_simready_corridor.usda` stage directly in Isaac Sim (`File -> Open`), or run Isaac Sim's native URDF Importer extension against `src/lab_feet/resources/microduck_biped.urdf`:

```python
# Inside NVIDIA Isaac Sim Script Editor or standalone SimulationApp:
import omni.kit.commands
from isaacsim.asset.importer.urdf import _urdf

status, import_config = omni.kit.commands.execute("URDFCreateImportConfig")
import_config.merge_fixed_joints = False  # Preserve torso_imu, head_tof_depth, foot_contact_L/R
import_config.fix_base = False            # Floating-base biped (set True only during stand check)
import_config.default_drive_type = _urdf.UrdfJointTargetType.JOINT_DRIVE_POSITION

omni.kit.commands.execute(
    "URDFParseAndImportFile",
    urdf_path="src/lab_feet/resources/microduck_biped.urdf",
    import_config=import_config,
    dest_path="reports/microduck_isaac.usd",
)
```

In **Isaac Lab / Newton**, wrap the emitted USD stage in an `ArticulationCfg` pointing at `/World/Microduck` with `ImplicitActuatorCfg` matching the URDF `<isaac_drive kp="..." kd="..." max_force="..."/>` gains (`Kp = 28..38 N*m/rad`, `Kd = 1.20..1.55 N*m*s/rad` on legs; `Kp = 12.0`, `Kd = 0.55` on head pan/tilt).

---

## Step 2: Build the SimReady Obstacle & Wet-Lab Corridor Scene

`populate_simready_lab_scene` populates `/World/SimReadyLabCorridor` with physically calibrated **SimReady** rigid bodies carrying `UsdPhysics` mass, static/dynamic friction, analytic colliders, PBR `UsdPreviewSurface` shaders, and Replicator-compatible `Semantics.SemanticsAPI` (`SemanticsAPI:class`) labels:

| Prim Name | `SemanticsAPI` Class Label | Physics & Material Role |
| :--- | :--- | :--- |
| `LabCorridorFloor` | `lab_corridor_floor` | Epoxy corridor slab (`3.80 x 1.72 m`), configurable dry (`mu = 0.58`) and wet-spill (`mu = 0.21..0.26`) friction patches |
| `CalibrationStandGantry` | `calibration_stand` | Overhead aluminum preflight gantry (`x = -0.42 m`) used in Step 1 joint-limit calibration |
| `HazardCone_01 / _02` | `simready_hazard_cone` | Wet-floor hazard cones (`r = 0.11..0.125 m`, `h = 0.38 m`, `m = 0.65 kg`) obstructing straight-line paths |
| `ReagentTrolley_01` | `reagent_trolley` | Mobile stainless-steel reagent cart (`0.36 x 0.26 x 0.80 m`, `m = 18.5..21.0 kg`) creating a staggered chicane |
| `BenchDockBeacon` | `bench_dock_beacon` | Target pipetting bench handoff dock (`x = 2.45..2.50 m`) where Microduck delivers its 4-vial sample rack |

```python
from lab_feet.microduck_isaac_sil import (
    audit_usd_stage,
    build_simready_corridor_config,
    populate_simready_lab_scene,
)

corridor = build_simready_corridor_config("ood_wet_stress")
usda_text = populate_simready_lab_scene(corridor, output_path="reports/microduck_corridor.usda")
audit = audit_usd_stage(usda_text, require_simready_scene=True)
assert audit.valid and audit.revolute_joint_count == 14
```

---

## Step 3: Stack-in-the-Loop (SIL) Testing, Synthetic Data Generation & W8A8 ONNX Sim-to-Real Export

### 3.1 Physical Gait, Sensor Fusion & Causal Bessel `VialSloshShield`

At every `20 Hz` outer policy step (`4 x 200 Hz` inner PD joint substeps), the SIL simulator couples:
1. **3D Linear Inverted Pendulum (`LIPM`) + Zero-Moment-Point (`ZMP`) + 14-DoF Footstep IK/PD**: Computes capture-point swing-foot targets, solves closed-form 6-DoF flat-footed leg IK (`solve_leg_ik`), tracks joint torques with URDF effort saturation, and monitors instantaneous ZMP margin and Coulomb friction utilization `||a_xy|| / (g * mu_floor)`.
2. **Simulated Onboard Edge Sensors**:
   - `head_tof_depth`: 13-ray `180 deg` panoramic raycaster with quadratic distance noise and random specular ray dropouts (`p_drop` up to `14%`), filtered by `recover_tof_dropouts`.
   - `torso_imu`: 6-axis specific force + angular rate telemetry with turn-on bias and Gaussian white noise.
3. **Causal Predictive `VialSloshShield`**: Tracks the 2D fundamental Bessel free-surface slosh mode (`xi_11 = 1.8412`, `R_vial = 12 mm`) inside the dorsal sample vials, combining active slosh-mode damping (`-k_d * deta_hat`), torso jerk bounds (`<= 9.5 m/s^3`), wet-floor friction-cone / ZMP caps, and a configuration-space swept-tube Control Barrier Function (CBF) over the projected 13-ray ToF point cloud.

### 3.2 Reproduce the Full Pipeline & Export Quantized Edge Weights

Run the deterministic end-to-end benchmark from the repository root:

```bash
python -m lab_feet.microduck_isaac_sil
```

Or invoke `run_microduck_isaac_sil_pipeline(export_dir="reports/microduck_sim2real")` in Python to emit:
- `microduck_simready_corridor.usda` (OpenUSD `#usda 1.0` robot + SimReady corridor stage)
- `microduck_policy_w8a8_qlinear.onnx` (`ONNX ir_version=10, opset=21` static `W8A8` `Clip` + `QuantizeLinear` + `MatMulInteger` graph, identical to `forward_int8`)
- `microduck_policy_w8a8_qdq.onnx` (`ONNX opset=21` `DequantizeLinear` QDQ graph for TensorRT / Jetson Orin)
- `microduck_policy_w8a8.lft1` (`lab-feet` compact binary container) & `microduck_sim2real_manifest.json` (train-only observation normalizer + `int32` MAC safety proof)

---

## Verified Benchmark Results (`seed=42`)

### A. Step 1 Onboarding Calibration & Step 3 Quantization Parity

| Metric | Value | Gate / Verification |
| :--- | :--- | :--- |
| **Actuated DoFs / Dry Mass** | `14 DoF` / `2.760 kg` | Single-root tree (`base_torso`) + 4 Isaac sensor prims |
| **Virtual Stand Snap-to-Limits Violations** | **`0 / 28`** probes | +/-35% out-of-range sweep across all 14 joints |
| **PD `DriveAPI` Settling Error / Foot Coplanarity** | **`6.81e-7 rad`** / **`2.08e-17 m`** | Flat webbed soles coplanar on `z = 0` |
| **Static CoM Support Margin (Dry / 0.32 kg Vials)** | **`55.19 mm`** / **`52.57 mm`** | Strictly inside `0.0195 m^2` convex double-support hull (`>= 25 mm`) |
| **Synthetic Dataset (`train` / `val` / `ood_test`)** | `5,579` / `1,216` / `1,671` frames | Episode-disjoint (`24` train / `6` val / `8` OOD corridors), `50-D -> 3-D` |
| **Policy Footprint (`FP32` -> `W8A8`)** | `21,772 B` -> **`6,136 B` (`3.55x`)** | `5,443` params (`50 -> 64 -> 32 -> 3`), `int32` MAC safe (`K_max = 133,144`) |
| **Held-Out OOD Action $R^2$ (Dumb / Ridge / FP32 / ONNX W8A8)** | `-0.0047` / `0.9621` / **`0.9704`** / **`0.9702`** | Normalizer fit strictly on `train`; quantization and static activation clips (full `val` range) calibrated on `val`; ONNX W8A8 equals `forward_int8` exactly (`#48`) |
| **`FP32` vs `ONNX W8A8 QLinear` / `C99` Parity RMSE** | **`0.00544`** / **`0.00659`** | Verified via `evaluate_quantized_graph`, `onnxruntime`, and C99 sim |

### B. Closed-Loop Held-Out OOD Wet-Lab Stress Corridor Evaluation (`8` Unseen Corridors)

Held-out OOD stress corridors combine unseen staggered SimReady obstacle layouts (`simready_hazard_cone` x 2 + `reagent_trolley`), wet-floor low-friction patches (`mu = 0.21..0.26`), heavy 4-vial payloads (`0.34..0.42 kg`), tight liquid headspace (`4.9..5.3 mm`), `10%` random ToF ray dropouts, and elevated 6-axis IMU bias/noise:

| Controller (`8` Held-Out OOD Stress Episodes) | Dock Arrival | Safe Episode Success | Obstacle Collision | Vial-Slosh Spill Rate | Tip-Over / Slip Rate | Peak Meniscus Slosh | Peak Friction Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dumb Mean-Action Baseline (Unshielded)** | `0.0%` | `0.0%` | `100.0%` | `100.0%` | `100.0%` | `18.45 mm` | `2.22x` |
| **Linear Ridge Baseline (Unshielded)** | `12.5%` | `0.0%` | `87.5%` | `100.0%` | `100.0%` | `25.71 mm` | `2.50x` |
| **Sim2Real MLP `FP32` (Unshielded)** | `62.5%` | `0.0%` | `37.5%` | `100.0%` | `50.0%` | `9.81 mm` | `1.27x` |
| **Sim2Real MLP `FP32` + `VialSloshShield`** | **`100.0%`** | **`100.0%`** | **`0.0%`** | **`0.0%`** | **`0.0%`** | **`4.25 mm`** | **`0.49x`** |
| **Sim2Real `ONNX W8A8 QLinear` + `VialSloshShield`** | **`100.0%`** | **`100.0%`** | **`0.0%`** | **`0.0%`** | **`0.0%`** | **`4.32 mm`** | **`0.49x`** |
