# Multi-Scale Streaming Spectral & Sensor-Patch JEPA (`TelemetryJEPA`) & Quantized Edge Latent MPC

## Overview

`src/lab_feet/world_model_jepa.py` implements **`TelemetryJEPA`** and **`QuantizedEdgeLatentMPC`**, a Layer-L0 edge representation learning, drift-invariant world model, and **`W8A8` (`int8`/`int32`) quantized Bioprocess Homeostasis Intent-to-Control-Action** receding-horizon controller for vibrational spectroscopy and benchtop sensor streams.

`TelemetryJEPA` pairs a zero-leakage per-sample Standard Normal Variate (`SNV`) + smoothed first-derivative spectral patch front-end with a **Calibration-Epoch / Instrument Batch Metatoken** (strictly zeroed at inference for drift invariance), **`SIGReg`** Sliced-Wasserstein Gaussian regularization, and 4x-compressed integer-accumulated (`int32`) Edge Latent MPC shooting.

---

## Architecture & Edge Quantization Pipeline

```mermaid
flowchart LR
    RAW["Streaming SERS Raman (1215 ch) & Bearing/Impeller Vibration + DO/pH/Temp"] --> SNV["Per-Sample SNV + 1st-Deriv Multi-Scale Patch Pooling (Zero Cross-Sample Leakage)"]
    SNV --> ENC["Multi-Scale Token Transformer (3 [CLS] + Rank+Value + Calibration-Epoch Metatoken)"]
    META["Inference: Zero Calibration Metatoken (Drift Invariance)"] --> ENC
    ENC --> ZT["z_telemetry_t (SIGReg Isotropic Gaussian Regularized)"]
    ZT --> QMPC["QuantizedEdgeLatentMPC (W8A8 INT8 Weights/Activations -> INT32 Accumulator)"]
    SHIELD["Bioprocess Safety Shield (DO >= 20%, pH in [6.2, 7.6], Temp <= 39 C, Vib RPM Cap) + Conformal q_hat"] --> QMPC
    QMPC --> ACT["Control Action: maintain_feed | boost_aeration_do | dose_buffer_ph | throttle_agitation_cool"]
```

### 1. Per-Sample Zero-Leakage Spectral & Telemetry Patch Front-End

`extract_multiscale_spectral_patches()` maps variable-width Raman spectra and high-rate vibration windows into `D_TELEMETRY_STATE = 24` multi-scale tokens without reading any cross-sample or test-strain statistics:

- **Fine Scale (`[0..11]`)**: 12 narrowband per-sample `SNV` Raman / vibrational fingerprint bands (exact invariance to multiplicative laser power scatter and additive fluorescence baseline offset: `max |patch(4.7x + 310) - patch(x)| < 1e-5`).
- **Meso Scale (`[12..17]`)**: 6 smoothed 5-point Savitzky-Golay first-derivative band energy tokens isolating sharp ring/amide peaks from broad background curvature.
- **Global & Bioprocess Scale (`[18..23]`)**: Spectral centroid, 95th-percentile peak prominence, dissolved oxygen (`DO %`), `pH`, vessel temperature (`°C`), and impeller/bearing vibration RMS.

### 2. Calibration-Epoch Batch Metatoken & `SIGReg`

During self-supervised + multi-step latent dynamics training, `TelemetryJEPA` prepends a learnable **Calibration-Epoch / Instrument Batch Metatoken** (`calibration_batch_ids`) capturing spectrometer file/day drift, while **strictly zeroing it at inference (`inference_zero_metatoken=True`)** and regularizing pre-normalized embeddings via `SIGReg` Sliced-Wasserstein isotropic Gaussian matching.

### 3. `W8A8` (`INT8` / `INT32`-Accumulator) Quantized Edge Latent MPC

`QuantizedEdgeLatentMPC` applies symmetric per-output-channel `INT8` weight quantization (`QuantizedLinearW8A8`) paired with dynamic per-row `INT8` activation quantization and exact `INT32` matrix-multiplication accumulators across the action encoder, latent dynamics predictor, and inverse-dynamics policy warm-starter:

- **Weight Memory Compression**: `128,256 bytes` (`FP32`) $\to$ `32,064 bytes` (`INT8`), **`4.00x` compression**.
- **Numerical Fidelity**: **`0.999935`** mean cosine parity between `FP32` and `W8A8` 1-step latent dynamics predictions.
- **Edge Execution Speed**: **`1.53 ms / sample`** for $H = 2$ receding-horizon, $K = 40$-candidate Latent CEM MPC shooting on CPU.

---

## Honest Sci-ML Evaluation (Leave-One-Strain-Out SERS Raman & CWRU Vibration)

Evaluated directly on:
1. **`data/sers_bacteria_raman_2026/sers_spectra_preprocessed.csv`** (`117` spectra $\times$ `1,215` wavenumbers across 9 bacterial strains) under strict **Leave-Strain-Out** (`train`: *E. coli* `29922`, `BAA-2523`, `K4` + *P. aeruginosa* `10145`, `27853`, `9027`; `calib`: *S. aureus* `25923`; `test`: *S. aureus* `43300`, `6538` — **zero strain or species overlap between train and held-out test SERS strains!**).
2. **`data/cwru_bearing_vibration/CWRU.csv`** grouped strictly by `(fault_label, fault_size, segment_block)` coupled with fed-batch bioprocess homeostasis disturbances (`DO`, `pH`, `Temp`, `Vib RMS`).

| Model Arm | Probe $R^2 \uparrow$ | Effective Rank $\uparrow$ | 1-Step / 2-Step Cosine $\uparrow$ | Control Action Acc $\uparrow$ | Goal Latent Cosine $\uparrow$ | Stress Safety Violations $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dumb_persistence` | `0.0000` | `1.00` | `0.7824` / `0.6885` | `0.6129` | — | `100.00%` |
| `classical_ridge_bc` | `0.7913` | `10.58` | `0.8699` / `0.7742` | `0.9032` | — | `100.00%` |
| `static_masked_jepa` (no action dynamics) | `0.8167` | `16.04` | `0.5611` / `0.4990` | `0.3548` | `0.2516` | `100.00%` |
| `ac_jepa_vicreg_unshielded` | `0.8428` | `11.20` | `0.8680` / `0.8291` | `0.6613` | `0.8310` | `100.00%` |
| `ablation_no_batch_metatoken` | `0.8295` | `6.21` | `0.9180` / `0.9075` | `0.7097` | `0.4525` | **`0.00%`** |
| **`ac_jepa_sigreg_quantized_mpc_shield` (`TelemetryJEPA`)** | **`0.8151`** | **`5.40`** | **`0.8691` / `0.8176`** | **`0.8387`** (`+12.9%` vs no-meta) | **`0.8078`** | **`0.00%`** |

### Dual Null Controls

1. **Counterfactual Control Reversal vs. Inert Micro-Perturbation Null**:
   - Active control reversal Sliced-Wasserstein latent shift: $W_2^{\text{active}} = 0.1473$
   - Inert micro-noise perturbation shift: $W_2^{\text{inert}} = 0.0033$
   - Counterfactual Signal-to-Noise Ratio: **`SNR = 44.15x`**
2. **Permuted-Target & Shuffled-Next-State Leakage Null**:
   - Permuting training homeostasis targets collapses held-out test probe $R^2$ from `0.8151` to **`-0.0063`**, and shuffling test next-states drops 1-step cosine to **`0.2407`** (`+0.6283` active rollout gain).

---

## Reproducing Locally

```bash
ruff check src/lab_feet/world_model_jepa.py tests/test_world_model_jepa.py
pytest -q tests/test_world_model_jepa.py
```
