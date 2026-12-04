"""Bioprocess batch operation & chemical sensor-drift telemetry pipeline for Auto-Lab L0.

Implements a zero-scipy/zero-pandas/zero-torch-dependency L0 edge pipeline covering:
  1. **Fail-Closed Provenance & SPDX License Gate**:
     - Verifies commercial-safe SPDX licenses (`CC-BY-4.0`, `Apache-2.0`, `MIT`, etc.) across
       IndPenSim (`10.17632/pdnjz7zz5x.1`), `indpensim-bench` (`10.5281/zenodo.24544536`),
       `Penicillium` (`10.5281/zenodo.24375106`), and UCI Gas Sensor Array Drift (`10.24432/C5RP6W`),
       blocking `UNASSERTED` and non-commercial (`-NC`) sources when `commercial_only=True`.
  2. **IndPenSim Fermentation Batch & UCI Gas Sensor Drift Log Parsers**:
     - Parses IndPenSim V3 / `indpensim-bench` CSV and JSON/JSONL batch logs using Python `csv`/`json`
       stdlib + `numpy` (detecting batch boundaries from explicit batch columns or `Time (h)` resets,
       classifying control regimes `recipe_driven` 1-30, `operator_controlled` 31-60, `raman_apc` 61-90,
       and `fault_injected` 91-100 / `fault_ref > 0`, and repairing zero-Raman warm-up/dropout rows via
       strictly causal within-batch forward-fill with zero future lookahead).
     - Parses UCI Gas Sensor Array Drift (`batch1.dat`..`batch10.dat` SVMLight `label[:conc] idx:val`
       128-dim MOX sensor features across 36 chronological drift months).
  3. **Stage 1 — Batch/Regime-Aware Chronological Split**:
     - Keeps entire IndPenSim fermentation batches intact (zero within-batch row leakage), supporting
       both `normal_vs_fault` (train/val on normal batches 1-90, test OOD/fault on `fault_injected`
       batches 91-100) and `regime_ablation` (`R1 -> R2` leave-one-regime-out).
     - Enforces strictly monotonic chronological batch splits on UCI Gas Sensor Drift (default: train
       batches 1-6, val batches 7-8, test sensor-drift batches 9-10; zero random shuffling across months).
  4. **Stage 2 — Pure-NumPy `SG-SNV` + Online Process Setpoint Conditioning (`fit_on_train_only`)**:
     - Applies analytical polynomial Vandermonde Savitzky-Golay smoothing/derivatives + per-sample
       Standard Normal Variate (`SG-SNV`) to online Raman spectra (zero `scipy` dependency, zero
       cross-sample leakage), concatenated with online process variables (`Fs`, `Fg`, agitator power,
       `pH`, `T`, `DO2`, `V`, etc.) scaled strictly on training-split robust IQR (`median`/`IQR`) or
       `zscore` statistics (`fit_on_train_only=True`, raising fail-closed before fit).
  5. **Stage 3 — Edge `int8`/`W4A8` Quantized Packet & IEEE 802.3 `CRC-32` Telemetry Export**:
     - Quantizes conditioned bioprocess frames (`int8` activations) and compact soft-sensor/drift MLP
       weights (`W8A8` `int8` or `W4A8` packed 4-bit `LFT1` via `lab_feet.quantize` / `lab_feet.serialize`),
       emitting deterministic `BPT1` binary telemetry frames protected by IEEE 802.3 `CRC-32` that
       detect single-bit flips, truncation, or header tampering fail-closed on decode.
"""

from __future__ import annotations

import argparse
import binascii
import csv
import hashlib
import io
import json
import os
import struct
import sys
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

for _blas_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_blas_var, "1")

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.neural_network import MLPClassifier, MLPRegressor

from .datasets import (
    COMMERCIAL_SAFE_SPDX_LICENSES,
    DatasetIntegrityError,
    DatasetLicenseError,
    DeterministicFeatureNormalizer,
)
from .distill import fit_sklearn_mlp
from .quantize import (
    QuantizedModel,
    _quantize_activations_int8,
    forward_int8,
    quantize_model,
)
from .runtime import forward, fp32_bytes, get_layers, n_params
from .serialize import compute_binary_header_bytes, from_binary_buffer, to_binary_buffer

IndPenSimRegime = Literal[
    "recipe_driven",
    "operator_controlled",
    "raman_apc",
    "fault_injected",
]
IndPenSimSplitProtocol = Literal["normal_vs_fault", "regime_ablation"]
ConditionerScalerKind = Literal["robust_iqr", "zscore", "signed_log1p_zscore"]

INDPENSIM_REGIMES: tuple[IndPenSimRegime, ...] = (
    "recipe_driven",
    "operator_controlled",
    "raman_apc",
    "fault_injected",
)

REGIME_TO_CODE: dict[str, int] = {
    "recipe_driven": 0,
    "operator_controlled": 1,
    "raman_apc": 2,
    "fault_injected": 3,
    "chronological_drift": 4,
}
CODE_TO_REGIME: dict[int, str] = {v: k for k, v in REGIME_TO_CODE.items()}

DATASET_KIND_TO_CODE: dict[str, int] = {
    "indpensim": 0,
    "uci_gas_sensor_drift": 1,
}
CODE_TO_DATASET_KIND: dict[int, str] = {v: k for k, v in DATASET_KIND_TO_CODE.items()}

# Canonical IndPenSim V3 / indpensim-bench column definitions
INDPENSIM_TIME_COL: str = "Time (h)"
INDPENSIM_FAULT_COL: str = "Fault reference(Fault_ref:Fault ref)"
INDPENSIM_NO_RAMAN_FLAG_COL: str = "1- No Raman spec"
INDPENSIM_RAMAN_START_COL_IDX: int = 39
INDPENSIM_RAMAN_N_COLS: int = 2200

INDPENSIM_PROCESS_23_COLS: tuple[str, ...] = (
    "Time (h)",
    "Aeration rate(Fg:L/h)",
    "Sugar feed rate(Fs:L/h)",
    "Acid flow rate(Fa:L/h)",
    "Base flow rate(Fb:L/h)",
    "Heating/cooling water flow rate(Fc:L/h)",
    "Heating water flow rate(Fh:L/h)",
    "Water for injection/dilution(Fw:L/h)",
    "Air head pressure(pressure:bar)",
    "Dumped broth flow(Fremoved:L/h)",
    "Substrate concentration(S:g/L)",
    "Dissolved oxygen concentration(DO2:mg/L)",
    "Vessel Volume(V:L)",
    "Vessel Weight(Wt:Kg)",
    "pH(pH:pH)",
    "Temperature(T:K)",
    "Generated heat(Q:kJ)",
    "carbon dioxide percent in off-gas(CO2outgas:%)",
    "PAA flow(Fpaa:PAA flow (L/h))",
    "Oil flow(Foil:L/hr)",
    "Oxygen Uptake Rate(OUR:(g min^{-1}))",
    "Oxygen in percent in off-gas(O2:O2  (%))",
    "Carbon evolution rate(CER:g/h)",
)

INDPENSIM_CORE_PROCESS_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("sugar_feed_fs", ("Sugar feed rate(Fs:L/h)", "Fs", "sugar_feed_rate", "sugar_feed_fs")),
    ("aeration_fg", ("Aeration rate(Fg:L/h)", "Fg", "aeration_rate", "aeration_fg")),
    (
        "agitator_power_pw",
        (
            "Agitator power(Pw:kW)",
            "Agitation power(Pw:kW)",
            "Agitation power(PW:kW)",
            "Pw",
            "agitator_power",
            "agitator_power_pw",
        ),
    ),
    ("ph", ("pH(pH:pH)", "pH", "ph")),
    ("temperature_k", ("Temperature(T:K)", "T", "temperature", "temperature_k", "temp")),
    (
        "dissolved_o2",
        (
            "Dissolved oxygen concentration(DO2:mg/L)",
            "DO2",
            "dissolved_oxygen",
            "dissolved_o2",
            "do2",
        ),
    ),
    ("vessel_volume_l", ("Vessel Volume(V:L)", "V", "vessel_volume", "vessel_volume_l", "volume")),
    ("paa_flow", ("PAA flow(Fpaa:PAA flow (L/h))", "Fpaa", "paa_flow")),
)

_TIME_ALIASES: tuple[str, ...] = ("Time (h)", "time_h", "Time", "time")
_BATCH_ID_ALIASES: tuple[str, ...] = (
    "batch_id",
    "Batch_ID",
    "Batch ID",
    "batch",
    "_batch_id",
    "Batch ref(Batch_ref:Batch ref)",
)
_FAULT_ALIASES: tuple[str, ...] = (
    "Fault reference(Fault_ref:Fault ref)",
    "Fault_ref",
    "fault_ref",
    "fault",
)
_REGIME_ALIASES: tuple[str, ...] = ("control_regime", "regime", "Regime")
_NO_RAMAN_ALIASES: tuple[str, ...] = ("1- No Raman spec", "no_raman_spec", "raman_missing")
_PENICILLIN_ALIASES: tuple[str, ...] = (
    "Offline Penicillin concentration(P_offline:P(g L^{-1}))",
    "Penicillin concentration(P:g/L)",
    "P_offline",
    "penicillin_offline",
    "penicillin",
)
_PAA_OFFLINE_ALIASES: tuple[str, ...] = (
    "Offline PAA concentration(PAA_offline:PAA (g L^{-1}))",
    "PAA concentration offline(PAA_offline:PAA (g L^{-1}))",
    "PAA_offline",
    "paa_offline",
)
_BIOMASS_OFFLINE_ALIASES: tuple[str, ...] = (
    "Offline Biomass concentratio(X_offline:X(g L^{-1}))",
    "Offline Biomass concentration(X_offline:X(g L^{-1}))",
    "X_offline",
    "biomass_offline",
)

# Documented chronological month spans across the 36-month UCI Gas Sensor Array Drift study
# (Vergara et al., Sensors and Actuators B: Chemical 166-167, 2012, Table 1)
UCI_GAS_BATCH_MONTH_SPANS: dict[int, tuple[int, int]] = {
    1: (1, 2),
    2: (3, 10),
    3: (11, 13),
    4: (14, 15),
    5: (16, 16),
    6: (17, 20),
    7: (21, 21),
    8: (22, 23),
    9: (24, 30),
    10: (36, 36),
}

UCI_GAS_CLASS_NAMES: tuple[str, ...] = (
    "ethanol",
    "ethylene",
    "ammonia",
    "acetaldehyde",
    "acetone",
    "toluene",
)

_NON_COMMERCIAL_OR_INVALID_TOKENS: tuple[str, ...] = (
    "-NC",
    "NONCOMMERCIAL",
    "NON-COMMERCIAL",
    "ACADEMIC-ONLY",
    "EVAL-ONLY",
    "RESEARCH-ONLY",
)
_BLOCKED_SPDX_TAGS: frozenset[str] = frozenset(
    {"", "UNASSERTED", "NOASSERTION", "UNKNOWN", "NONE", "CUSTOM", "PROPRIETARY"}
)

# Binary Bioprocess Telemetry Frame v1 (`BPT1`) layout
TELEMETRY_MAGIC: bytes = b"BPT1"
TELEMETRY_VERSION: int = 1
_FLAG_PER_ROW_ACT_SCALE: int = 1 << 0
_FLAG_HAS_LFT1_MODEL: int = 1 << 1
_FLAG_HAS_PREDICTIONS: int = 1 << 2
_FLAG_COMMERCIAL_VERIFIED: int = 1 << 3

# Header: magic(4s), ver(B), ds_kind(B), regime(B), w_bits(B), act_bits(B), flags(B), reserved(H),
#         batch_id(i), n_frames(I), n_features(I), spdx_len(H), norm_sha(32s),
#         batch_ids_nbytes(I), time_nbytes(I), act_scale_nbytes(I), act_payload_nbytes(I),
#         lft1_nbytes(I), pred_nbytes(I) -> 82 bytes + variable sections + trailing CRC32 (<I, 4 bytes)
_TELEMETRY_HDR = struct.Struct("<4sBBBBBBHiIIH32sIIIIII")
_CRC32_TRAILER = struct.Struct("<I")


class TelemetryIntegrityError(ValueError):
    """Raised fail-closed when a `BPT1` binary telemetry packet fails CRC-32 or framing checks."""


@dataclass(frozen=True)
class BioprocessSourceSpec:
    """Typed provenance & SPDX license descriptor for a bioprocess or sensor-drift benchmark source."""

    source_id: str
    doi: str
    url: str
    spdx_license: str
    commercial_use_ok: bool
    title: str
    modality: str
    archive_filename: str = ""
    expected_sha256: str = ""
    expected_bytes: int | None = None
    citation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


BIOPROCESS_SOURCES: dict[str, BioprocessSourceSpec] = {
    "indpensim_mendeley": BioprocessSourceSpec(
        source_id="indpensim_mendeley",
        doi="10.17632/pdnjz7zz5x.1",
        url="https://data.mendeley.com/datasets/pdnjz7zz5x/1",
        spdx_license="CC-BY-4.0",
        commercial_use_ok=True,
        title="IndPenSim V3 100-Batch Industrial Penicillin Fermentation Logs & Online Raman Spectra",
        modality="bioprocess_fermentation_raman",
        archive_filename="100_Batches_IndPenSim_V3.csv",
        citation=(
            "Goldrick et al. (2019), Modern day monitoring and control challenges outlined on an "
            "industrial-scale benchmark fermentation process, Comput. Chem. Eng. 130, 106471, "
            "DOI:10.17632/pdnjz7zz5x.1."
        ),
    ),
    "indpensim_bench": BioprocessSourceSpec(
        source_id="indpensim_bench",
        doi="10.5281/zenodo.24544536",
        url="https://zenodo.org/records/24544536",
        spdx_license="Apache-2.0",
        commercial_use_ok=True,
        title="indpensim-bench: Reproducible Benchmark for Fault-Tolerant Raman Soft Sensing",
        modality="bioprocess_benchmark_suite",
        archive_filename="24544536_indpensim_bench.zip",
        expected_sha256="9acc1f3f4e03232e8b72214ae9b0e526d4392b3db119afc649ca461468734e03",
        expected_bytes=494384,
        citation=(
            "Guiet-Dupre (2026), indpensim-bench: A Reproducible Benchmark for Fault-Tolerant "
            "Raman Soft Sensing in Penicillin Fermentation, Zenodo DOI:10.5281/zenodo.24544536."
        ),
    ),
    "penicillium_zenodo": BioprocessSourceSpec(
        source_id="penicillium_zenodo",
        doi="10.5281/zenodo.24375106",
        url="https://zenodo.org/records/24375106",
        spdx_license="MIT",
        commercial_use_ok=True,
        title="Penicillium Industrial Fermentation & Raman Process Modeling Reference",
        modality="bioprocess_fermentation_reference",
        citation="Penicillium Bioprocess Modeling Reference, Zenodo DOI:10.5281/zenodo.24375106.",
    ),
    "uci_gas_sensor_drift": BioprocessSourceSpec(
        source_id="uci_gas_sensor_drift",
        doi="10.24432/C5RP6W",
        url="https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip",
        spdx_license="CC-BY-4.0",
        commercial_use_ok=True,
        title="UCI Gas Sensor Array Drift Dataset (16 MOX Sensors, 128 Features, 36 Chronological Months)",
        modality="chemical_gas_sensor_drift",
        archive_filename="gas_sensor_array_drift_dataset.zip",
        expected_sha256="91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4",
        expected_bytes=9989262,
        citation=(
            "Vergara et al. (2012), Chemical gas sensor drift compensation using classifier "
            "ensembles, Sens. Actuators B 166-167, 320-329, DOI:10.24432/C5RP6W."
        ),
    ),
}


def verify_bioprocess_license(
    source_or_license: BioprocessSourceSpec | str,
    *,
    commercial_only: bool = True,
    commercial_use_ok: bool | None = None,
    source_id: str = "custom_source",
) -> str:
    """Fail-closed SPDX provenance and commercial-deployment license gate.

    Blocks empty/`UNASSERTED`/`UNKNOWN`/`PROPRIETARY` licenses unconditionally, blocks
    contradictory `commercial_use_ok=True` claims on `-NC` licenses, and enforces membership in
    `COMMERCIAL_SAFE_SPDX_LICENSES` (`CC-BY-4.0`, `Apache-2.0`, `MIT`, etc.) when
    `commercial_only=True`.
    """
    if isinstance(source_or_license, BioprocessSourceSpec):
        lic = source_or_license.spdx_license.strip()
        eff_comm_ok = source_or_license.commercial_use_ok if commercial_use_ok is None else commercial_use_ok
        eff_id = source_or_license.source_id
    else:
        lic = str(source_or_license).strip()
        eff_id = source_id
        eff_comm_ok = (
            (lic in COMMERCIAL_SAFE_SPDX_LICENSES)
            if commercial_use_ok is None
            else bool(commercial_use_ok)
        )

    upper = lic.upper()
    if upper in _BLOCKED_SPDX_TAGS:
        raise DatasetLicenseError(
            f"Bioprocess source {eff_id!r} carries unverified/blocked SPDX license {lic!r}."
        )
    if eff_comm_ok and any(tok in upper for tok in _NON_COMMERCIAL_OR_INVALID_TOKENS):
        raise DatasetLicenseError(
            f"Bioprocess source {eff_id!r} has contradictory commercial_use_ok=True under "
            f"non-commercial license {lic!r}."
        )
    if commercial_only:
        if any(tok in upper for tok in _NON_COMMERCIAL_OR_INVALID_TOKENS) or not eff_comm_ok:
            raise DatasetLicenseError(
                f"Bioprocess source {eff_id!r} ({lic}) prohibits commercial L0 deployment."
            )
        if lic not in COMMERCIAL_SAFE_SPDX_LICENSES:
            raise DatasetLicenseError(
                f"Bioprocess source {eff_id!r} SPDX license {lic!r} is not in commercial-safe "
                f"allowlist {sorted(COMMERCIAL_SAFE_SPDX_LICENSES)}."
            )
    return lic


def verify_bioprocess_archive_sha256(
    spec: BioprocessSourceSpec,
    path: str | Path,
    *,
    allow_unverified_sha256: bool = False,
) -> tuple[str, int]:
    """Compute `(sha256_hex, size_bytes)` of `path` and enforce pinned `BioprocessSourceSpec` digest."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Archive for {spec.source_id!r} not found at {resolved}.")
    actual_bytes = int(resolved.stat().st_size)
    h = hashlib.sha256()
    with resolved.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 16)
            if not chunk:
                break
            h.update(chunk)
    actual_sha = h.hexdigest()

    if not allow_unverified_sha256:
        if spec.expected_bytes is not None and actual_bytes != spec.expected_bytes:
            raise DatasetIntegrityError(
                f"Byte-size mismatch for {spec.source_id!r} at {resolved}: "
                f"got {actual_bytes} B, expected {spec.expected_bytes} B."
            )
        if spec.expected_sha256 and actual_sha.lower() != spec.expected_sha256.lower():
            raise DatasetIntegrityError(
                f"SHA-256 mismatch for {spec.source_id!r} at {resolved}: "
                f"got {actual_sha}, expected {spec.expected_sha256.lower()}."
            )
    return actual_sha, actual_bytes


# ============================================================================
# IndPenSim / indpensim-bench Fermentation Batch Log Parsing & Causal Warm-Up
# ============================================================================


def classify_indpensim_regime(
    batch_id: int,
    *,
    fault_ref_max: float = 0.0,
    explicit_regime: str | None = None,
) -> IndPenSimRegime:
    """Classify an IndPenSim fermentation batch into its canonical control/fault regime.

    Canonical 100-batch IndPenSim benchmark mapping:
      - Batches `1-30`:   `recipe_driven` (Regime 1 open-loop recipe feed)
      - Batches `31-60`:  `operator_controlled` (Regime 2 manual operator interventions)
      - Batches `61-90`:  `raman_apc` (Regime 3 closed-loop Raman APC)
      - Batches `91-100` (or `fault_ref_max > 0`): `fault_injected` (Regime 4 OOD/fault)
    """
    if batch_id < 1:
        raise ValueError(f"IndPenSim canonical batch_id must be >= 1, got {batch_id}.")
    if fault_ref_max > 0.0 or (91 <= batch_id <= 100):
        return "fault_injected"
    if explicit_regime is not None and explicit_regime.strip():
        norm_reg = explicit_regime.strip().lower()
        if norm_reg in INDPENSIM_REGIMES:
            return norm_reg  # type: ignore[return-value]
    if 1 <= batch_id <= 30:
        return "recipe_driven"
    if 31 <= batch_id <= 60:
        return "operator_controlled"
    if 61 <= batch_id <= 90:
        return "raman_apc"
    return "fault_injected"


def detect_indpensim_batch_ids(
    time_h: Sequence[float] | np.ndarray,
    *,
    explicit_batch_ids: Sequence[int] | np.ndarray | None = None,
    time_reset_tol: float = 1e-9,
) -> np.ndarray:
    """Detect 1-based fermentation batch IDs from explicit column or `Time (h)` resets.

    When `explicit_batch_ids` is 0-indexed (`0..99`, as in `_batch_id` exports), shifts by `+1`
    so canonical IndPenSim regime boundaries (`1-30`, `31-60`, `61-90`, `91-100`) align exactly.
    """
    t_arr = np.asarray(time_h, dtype=np.float64).reshape(-1)
    if t_arr.size == 0:
        raise ValueError("Cannot detect IndPenSim batch boundaries on empty time series.")
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("IndPenSim Time (h) column contains NaN or infinite timestamps.")

    if explicit_batch_ids is not None:
        raw_ids = np.asarray(explicit_batch_ids, dtype=np.int64).reshape(-1)
        if raw_ids.shape != t_arr.shape:
            raise ValueError(
                f"explicit_batch_ids shape {raw_ids.shape} != time_h shape {t_arr.shape}."
            )
        if int(np.min(raw_ids)) == 0:
            return (raw_ids + 1).astype(np.int64)
        if int(np.min(raw_ids)) < 0:
            raise ValueError(f"Negative explicit batch_id encountered: {int(np.min(raw_ids))}.")
        return raw_ids.astype(np.int64)

    batch_ids = np.empty(t_arr.size, dtype=np.int64)
    cur_batch = 1
    batch_ids[0] = cur_batch
    for idx in range(1, t_arr.size):
        if t_arr[idx] < t_arr[idx - 1] - time_reset_tol:
            cur_batch += 1
        batch_ids[idx] = cur_batch
    return batch_ids


def causal_fill_raman_within_batch(
    raman_raw: np.ndarray,
    *,
    no_raman_flag: np.ndarray | None = None,
    zero_tol: float = 1e-12,
    warmup_fill_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Repair zero/missing Raman rows within a SINGLE batch causally (ZERO future lookahead).

    Unlike offline `.ffill().bfill()` pipelines that back-fill initial warm-up rows from future
    measurements (`t_first_valid > t`), this function enforces strict causality:
      - If row `t` has a valid non-zero finite Raman spectrum (`sum(|r_t|) > zero_tol` and
        `no_raman_flag[t] == 0`), emits `r_t` and updates `last_valid = r_t`.
      - If row `t` is all-zero / missing AFTER a valid scan (`last_valid is not None`), forward-fills
        `last_valid` from `t_prev < t` within the same batch (`ffill_mask[t] = True`).
      - If row `t` occurs during initial probe warm-up BEFORE the first valid scan in this batch
        (`last_valid is None`), fills with constant `warmup_fill_value` (`0.0` by default) and sets
        `warmup_mask[t] = True` — never peeking at future scans `t' > t`.

    Returns `(raman_causal_f32, warmup_mask_bool, ffill_mask_bool)`.
    """
    raw = np.asarray(raman_raw, dtype=np.float64)
    if raw.ndim != 2:
        raise ValueError(f"Expected 2D Raman array `(T_batch, L_raman)`, got shape {raw.shape}.")
    t_len, l_spec = raw.shape
    out = np.empty((t_len, l_spec), dtype=np.float32)
    warmup_mask = np.zeros(t_len, dtype=bool)
    ffill_mask = np.zeros(t_len, dtype=bool)

    if l_spec == 0 or t_len == 0:
        return out, warmup_mask, ffill_mask

    if no_raman_flag is not None:
        flag_bool = np.asarray(no_raman_flag, dtype=np.float64).reshape(-1) > 0.5
        if flag_bool.size != t_len:
            raise ValueError(
                f"no_raman_flag length {flag_bool.size} does not match batch length {t_len}."
            )
    else:
        flag_bool = np.zeros(t_len, dtype=bool)

    finite_row = np.all(np.isfinite(raw), axis=1)
    safe_abs = np.where(np.isfinite(raw), np.abs(raw), 0.0)
    zero_energy = np.max(safe_abs, axis=1) <= float(zero_tol)
    missing = (~finite_row) | zero_energy | flag_bool

    last_valid: np.ndarray | None = None
    default_vec = np.full(l_spec, float(warmup_fill_value), dtype=np.float32)

    for t_idx in range(t_len):
        if not missing[t_idx]:
            last_valid = raw[t_idx].astype(np.float32, copy=True)
            out[t_idx] = last_valid
        elif last_valid is not None:
            out[t_idx] = last_valid
            ffill_mask[t_idx] = True
        else:
            out[t_idx] = default_vec
            warmup_mask[t_idx] = True
            ffill_mask[t_idx] = True

    return out, warmup_mask, ffill_mask


def _causal_ffill_1d(values: np.ndarray, *, initial_value: float = 0.0) -> np.ndarray:
    """1D causal forward-fill replacing NaNs using strictly past observations (`t_prev < t`)."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    out = np.empty(arr.size, dtype=np.float32)
    cur = float(initial_value)
    for idx, val in enumerate(arr):
        if np.isfinite(val):
            cur = float(val)
        out[idx] = np.float32(cur)
    return out


@dataclass(frozen=True)
class FermentationBatch:
    """Single intact IndPenSim fermentation batch trajectory with causal Raman & assay metadata."""

    batch_id: int
    regime: IndPenSimRegime
    time_h: np.ndarray
    X_process: np.ndarray
    X_raman: np.ndarray
    fault_ref: np.ndarray
    penicillin_offline_sparse: np.ndarray
    penicillin_causal: np.ndarray
    paa_offline_sparse: np.ndarray
    paa_causal: np.ndarray
    raman_warmup_mask: np.ndarray
    raman_ffill_mask: np.ndarray

    @property
    def n_rows(self) -> int:
        return int(self.time_h.shape[0])

    @property
    def is_fault_batch(self) -> bool:
        return self.regime == "fault_injected" or bool(np.any(self.fault_ref > 0))


@dataclass(frozen=True)
class IndPenSimLogDataset:
    """Parsed multi-batch IndPenSim fermentation dataset preserving whole-batch boundaries."""

    batches: tuple[FermentationBatch, ...]
    process_feature_names: tuple[str, ...]
    raman_channel_names: tuple[str, ...]
    spdx_license: str = "CC-BY-4.0"
    source_id: str = "indpensim_mendeley"
    raw_sha256: str = ""

    @property
    def n_batches(self) -> int:
        return len(self.batches)

    @property
    def total_rows(self) -> int:
        return int(sum(b.n_rows for b in self.batches))

    @property
    def batch_ids(self) -> tuple[int, ...]:
        return tuple(b.batch_id for b in self.batches)

    def stack_batches(
        self,
        selected_batches: Sequence[FermentationBatch] | None = None,
    ) -> dict[str, np.ndarray]:
        """Stack a sequence of intact `FermentationBatch` objects into contiguous arrays."""
        seq = self.batches if selected_batches is None else tuple(selected_batches)
        if not seq:
            d_proc = len(self.process_feature_names)
            d_ram = len(self.raman_channel_names)
            return {
                "batch_ids": np.empty(0, dtype=np.int64),
                "regime_codes": np.empty(0, dtype=np.int64),
                "time_h": np.empty(0, dtype=np.float32),
                "X_process": np.empty((0, d_proc), dtype=np.float32),
                "X_raman": np.empty((0, d_ram), dtype=np.float32),
                "fault_ref": np.empty(0, dtype=np.int64),
                "y_penicillin": np.empty(0, dtype=np.float32),
                "raman_warmup_mask": np.empty(0, dtype=bool),
            }
        return {
            "batch_ids": np.concatenate(
                [np.full(b.n_rows, b.batch_id, dtype=np.int64) for b in seq]
            ),
            "regime_codes": np.concatenate(
                [np.full(b.n_rows, REGIME_TO_CODE[b.regime], dtype=np.int64) for b in seq]
            ),
            "time_h": np.concatenate([b.time_h for b in seq]).astype(np.float32, copy=False),
            "X_process": np.vstack([b.X_process for b in seq]).astype(np.float32, copy=False),
            "X_raman": np.vstack([b.X_raman for b in seq]).astype(np.float32, copy=False),
            "fault_ref": np.concatenate([b.fault_ref for b in seq]).astype(np.int64, copy=False),
            "y_penicillin": np.concatenate([b.penicillin_causal for b in seq]).astype(
                np.float32, copy=False
            ),
            "raman_warmup_mask": np.concatenate([b.raman_warmup_mask for b in seq]),
        }


def _find_first_present_col(header_set: set[str], candidates: Sequence[str]) -> str | None:
    for cand in candidates:
        if cand in header_set:
            return cand
    lower_map = {h.lower(): h for h in header_set}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _is_raman_header(col_name: str, col_idx: int, total_cols: int, claimed: set[str]) -> bool:
    if col_name in claimed:
        return False
    low = col_name.strip().lower()
    if low.startswith(("raman_", "_raman_", "wn_", "wavenumber_")):
        return True
    # IndPenSim V3 raw CSV stores Raman wavenumbers (e.g. "2400", "2399", ..., "200") at col >= 39
    stripped = col_name.strip()
    try:
        val = float(stripped)
        if np.isfinite(val) and (col_idx >= INDPENSIM_RAMAN_START_COL_IDX or total_cols >= 60 or val >= 100.0):
            return True
    except ValueError:
        pass
    return False


def _parse_float_or_nan(raw_val: Any) -> float:
    if raw_val is None:
        return float("nan")
    if isinstance(raw_val, (int, float, np.number)) and not isinstance(raw_val, bool):
        return float(raw_val)
    s = str(raw_val).strip()
    if not s or s.lower() in {"nan", "na", "null", "none"}:
        return float("nan")
    return float(s)


def _build_indpensim_dataset_from_rows(
    headers: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
    *,
    spdx_license: str = "CC-BY-4.0",
    commercial_only: bool = True,
    source_id: str = "indpensim_mendeley",
    raw_sha256: str = "",
    zero_tol: float = 1e-12,
) -> IndPenSimLogDataset:
    verify_bioprocess_license(spdx_license, commercial_only=commercial_only, source_id=source_id)
    if not rows:
        raise ValueError("IndPenSim log input contains zero data rows.")

    header_list = [h.strip() for h in headers]
    header_set = set(header_list)

    time_col = _find_first_present_col(header_set, _TIME_ALIASES)
    if time_col is None:
        raise ValueError(
            f"IndPenSim log missing required time column (expected one of {_TIME_ALIASES}); "
            f"found {header_list[:12]}."
        )

    batch_col = _find_first_present_col(header_set, _BATCH_ID_ALIASES)
    fault_col = _find_first_present_col(header_set, _FAULT_ALIASES)
    regime_col = _find_first_present_col(header_set, _REGIME_ALIASES)
    no_raman_col = _find_first_present_col(header_set, _NO_RAMAN_ALIASES)
    pen_col = _find_first_present_col(header_set, _PENICILLIN_ALIASES)
    paa_off_col = _find_first_present_col(header_set, _PAA_OFFLINE_ALIASES)
    bio_off_col = _find_first_present_col(header_set, _BIOMASS_OFFLINE_ALIASES)

    claimed_meta = {
        c
        for c in (
            time_col,
            batch_col,
            fault_col,
            regime_col,
            no_raman_col,
            pen_col,
            paa_off_col,
            bio_off_col,
            "raman_spectrum",
        )
        if c is not None
    }

    # Resolve canonical online process setpoint/state columns in deterministic order
    proc_cols: list[tuple[str, str]] = []  # (canonical_name, raw_col_name)
    used_raw_proc: set[str] = set()
    for canon_name, aliases in INDPENSIM_CORE_PROCESS_ALIASES:
        matched = _find_first_present_col(header_set - claimed_meta - used_raw_proc, aliases)
        if matched is not None:
            proc_cols.append((canon_name, matched))
            used_raw_proc.add(matched)

    for extra_col in INDPENSIM_PROCESS_23_COLS:
        if extra_col != INDPENSIM_TIME_COL and extra_col in header_set and extra_col not in used_raw_proc and extra_col not in claimed_meta:
            proc_cols.append((extra_col, extra_col))
            used_raw_proc.add(extra_col)

    if not proc_cols:
        raise ValueError(
            "IndPenSim log has zero recognized online process columns (expected Fs, Fg, Pw, pH, T, DO2, V, etc.)."
        )

    claimed_all = claimed_meta | used_raw_proc
    raman_cols = [
        col
        for idx, col in enumerate(header_list)
        if _is_raman_header(col, idx, len(header_list), claimed_all)
    ]
    has_list_raman = ("raman_spectrum" in header_set) and not raman_cols

    n_total = len(rows)
    time_vals = np.empty(n_total, dtype=np.float64)
    explicit_bids = np.empty(n_total, dtype=np.int64) if batch_col is not None else None
    fault_vals = np.zeros(n_total, dtype=np.float64)
    no_raman_vals = np.zeros(n_total, dtype=np.float64)
    pen_sparse = np.full(n_total, np.nan, dtype=np.float64)
    paa_sparse = np.full(n_total, np.nan, dtype=np.float64)
    explicit_regimes: list[str | None] = [None] * n_total
    proc_mat = np.empty((n_total, len(proc_cols)), dtype=np.float64)

    if has_list_raman:
        first_spec = rows[0].get("raman_spectrum") or []
        l_raman = len(first_spec)
        raman_names = tuple(f"raman_{i}" for i in range(l_raman))
    else:
        l_raman = len(raman_cols)
        raman_names = tuple(raman_cols)

    raman_mat = np.zeros((n_total, l_raman), dtype=np.float64)

    for r_idx, row in enumerate(rows):
        time_vals[r_idx] = _parse_float_or_nan(row.get(time_col))
        if explicit_bids is not None and batch_col is not None:
            b_val = _parse_float_or_nan(row.get(batch_col))
            if not np.isfinite(b_val):
                raise ValueError(f"Missing/NaN batch_id at row {r_idx}.")
            explicit_bids[r_idx] = int(round(b_val))
        if fault_col is not None:
            fv = _parse_float_or_nan(row.get(fault_col))
            fault_vals[r_idx] = 0.0 if not np.isfinite(fv) else fv
        if no_raman_col is not None:
            nv = _parse_float_or_nan(row.get(no_raman_col))
            no_raman_vals[r_idx] = 0.0 if not np.isfinite(nv) else nv
        if pen_col is not None:
            pen_sparse[r_idx] = _parse_float_or_nan(row.get(pen_col))
        if paa_off_col is not None:
            paa_sparse[r_idx] = _parse_float_or_nan(row.get(paa_off_col))
        if regime_col is not None and row.get(regime_col) is not None:
            explicit_regimes[r_idx] = str(row.get(regime_col)).strip() or None

        for c_idx, (_, raw_cname) in enumerate(proc_cols):
            pv = _parse_float_or_nan(row.get(raw_cname))
            proc_mat[r_idx, c_idx] = pv

        if has_list_raman:
            spec_list = row.get("raman_spectrum")
            if spec_list is not None:
                if len(spec_list) != l_raman:
                    raise ValueError(
                        f"Inconsistent raman_spectrum length at row {r_idx}: "
                        f"got {len(spec_list)}, expected {l_raman}."
                    )
                for s_idx, sv in enumerate(spec_list):
                    raman_mat[r_idx, s_idx] = _parse_float_or_nan(sv)
        elif l_raman > 0:
            for s_idx, rc in enumerate(raman_cols):
                raman_mat[r_idx, s_idx] = _parse_float_or_nan(row.get(rc))

    batch_ids_all = detect_indpensim_batch_ids(time_vals, explicit_batch_ids=explicit_bids)

    # Partition rows into contiguous or grouped batches in first-seen chronological batch order
    seen_order: list[int] = []
    seen_set: set[int] = set()
    for bid in batch_ids_all.tolist():
        if bid not in seen_set:
            seen_set.add(bid)
            seen_order.append(bid)

    built_batches: list[FermentationBatch] = []
    for bid in seen_order:
        mask = batch_ids_all == bid
        idx_arr = np.flatnonzero(mask)
        t_b = time_vals[idx_arr].astype(np.float32)
        p_b_raw = proc_mat[idx_arr]
        # Causal forward-fill any transient NaNs within process sensors (never lookahead!)
        p_b = np.empty_like(p_b_raw, dtype=np.float32)
        for col_j in range(p_b_raw.shape[1]):
            col_slice = p_b_raw[:, col_j]
            if np.all(np.isfinite(col_slice)):
                p_b[:, col_j] = col_slice.astype(np.float32)
            else:
                p_b[:, col_j] = _causal_ffill_1d(col_slice, initial_value=0.0)

        r_b_raw = raman_mat[idx_arr]
        nr_flag = no_raman_vals[idx_arr] if no_raman_col is not None else None
        r_b, warmup_mask, ffill_mask = causal_fill_raman_within_batch(
            r_b_raw,
            no_raman_flag=nr_flag,
            zero_tol=zero_tol,
        )

        f_b = fault_vals[idx_arr]
        f_b_i64 = np.rint(np.maximum(f_b, 0.0)).astype(np.int64)
        exp_reg = next((explicit_regimes[int(i)] for i in idx_arr if explicit_regimes[int(i)]), None)
        regime = classify_indpensim_regime(
            int(bid),
            fault_ref_max=float(np.max(f_b)) if f_b.size > 0 else 0.0,
            explicit_regime=exp_reg,
        )

        pen_sp_b = pen_sparse[idx_arr].astype(np.float32)
        pen_caus_b = _causal_ffill_1d(pen_sp_b, initial_value=0.0)
        paa_sp_b = paa_sparse[idx_arr].astype(np.float32)
        paa_caus_b = _causal_ffill_1d(paa_sp_b, initial_value=0.0)

        built_batches.append(
            FermentationBatch(
                batch_id=int(bid),
                regime=regime,
                time_h=t_b,
                X_process=p_b,
                X_raman=r_b,
                fault_ref=f_b_i64,
                penicillin_offline_sparse=pen_sp_b,
                penicillin_causal=pen_caus_b,
                paa_offline_sparse=paa_sp_b,
                paa_causal=paa_caus_b,
                raman_warmup_mask=warmup_mask,
                raman_ffill_mask=ffill_mask,
            )
        )

    return IndPenSimLogDataset(
        batches=tuple(built_batches),
        process_feature_names=tuple(c_name for c_name, _ in proc_cols),
        raman_channel_names=raman_names,
        spdx_license=spdx_license,
        source_id=source_id,
        raw_sha256=raw_sha256,
    )


def parse_indpensim_csv(
    csv_source: str | Path | io.TextIOBase,
    *,
    spdx_license: str = "CC-BY-4.0",
    commercial_only: bool = True,
    source_id: str = "indpensim_mendeley",
    zero_tol: float = 1e-12,
) -> IndPenSimLogDataset:
    """Parse an IndPenSim V3 / `indpensim-bench` CSV file or stream using Python stdlib `csv`."""
    verify_bioprocess_license(spdx_license, commercial_only=commercial_only, source_id=source_id)
    raw_sha = ""
    if isinstance(csv_source, io.TextIOBase):
        text = csv_source.read()
    else:
        p = Path(csv_source)
        raw_bytes = p.read_bytes()
        raw_sha = hashlib.sha256(raw_bytes).hexdigest()
        text = raw_bytes.decode("utf-8-sig", errors="replace")

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("IndPenSim CSV has no header row.")
    rows = [r for r in reader if any(v is not None and str(v).strip() != "" for v in r.values())]
    return _build_indpensim_dataset_from_rows(
        reader.fieldnames,
        rows,
        spdx_license=spdx_license,
        commercial_only=commercial_only,
        source_id=source_id,
        raw_sha256=raw_sha,
        zero_tol=zero_tol,
    )


def parse_indpensim_json(
    json_source: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    spdx_license: str | None = None,
    commercial_only: bool = True,
    source_id: str = "indpensim_mendeley",
    zero_tol: float = 1e-12,
) -> IndPenSimLogDataset:
    """Parse IndPenSim batch operation logs from JSON (`.json`) or JSON Lines (`.jsonl`)."""
    raw_sha = ""
    if isinstance(json_source, (str, Path)):
        p = Path(json_source)
        raw_bytes = p.read_bytes()
        raw_sha = hashlib.sha256(raw_bytes).hexdigest()
        text = raw_bytes.decode("utf-8-sig")
        if p.suffix.lower() == ".jsonl":
            payload: Any = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
        else:
            payload = json.loads(text)
    else:
        payload = json_source

    eff_license = spdx_license
    flat_rows: list[dict[str, Any]] = []
    if isinstance(payload, Mapping):
        if eff_license is None:
            eff_license = str(payload.get("spdx_license", "CC-BY-4.0"))
        if "batches" in payload:
            for b_entry in payload["batches"]:
                b_id = b_entry.get("batch_id")
                b_reg = b_entry.get("regime") or b_entry.get("control_regime")
                for r in b_entry.get("rows", []):
                    merged = dict(r)
                    if b_id is not None and "batch_id" not in merged:
                        merged["batch_id"] = b_id
                    if b_reg is not None and "control_regime" not in merged:
                        merged["control_regime"] = b_reg
                    flat_rows.append(merged)
        elif "rows" in payload:
            flat_rows = [dict(r) for r in payload["rows"]]
        else:
            raise ValueError("JSON mapping must contain 'batches' or 'rows'.")
    elif isinstance(payload, Sequence):
        flat_rows = [dict(r) for r in payload]
    else:
        raise ValueError(f"Unsupported JSON payload type {type(payload).__name__}.")

    if eff_license is None:
        eff_license = "CC-BY-4.0"
    if not flat_rows:
        raise ValueError("IndPenSim JSON log contains zero rows.")

    headers: list[str] = []
    seen_h: set[str] = set()
    for r in flat_rows:
        for k in r.keys():
            if k not in seen_h:
                seen_h.add(k)
                headers.append(k)

    return _build_indpensim_dataset_from_rows(
        headers,
        flat_rows,
        spdx_license=eff_license,
        commercial_only=commercial_only,
        source_id=source_id,
        raw_sha256=raw_sha,
        zero_tol=zero_tol,
    )


def inspect_indpensim_bench_archive(
    zip_path: str | Path,
    *,
    commercial_only: bool = True,
    allow_unverified_sha256: bool = False,
) -> dict[str, Any]:
    """Verify and extract schema/metadata from `24544536_indpensim_bench.zip` without `pandas`/`torch`."""
    spec = BIOPROCESS_SOURCES["indpensim_bench"]
    verify_bioprocess_license(spec, commercial_only=commercial_only)
    sha256_hex, size_bytes = verify_bioprocess_archive_sha256(
        spec,
        zip_path,
        allow_unverified_sha256=allow_unverified_sha256,
    )

    zenodo_meta: dict[str, Any] = {}
    yaml_configs: list[str] = []
    dataset_py_found = False
    process_col_matches = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            norm = name.replace("\\", "/")
            if norm.endswith("/.zenodo.json") or norm == ".zenodo.json":
                zenodo_meta = json.loads(zf.read(name).decode("utf-8"))
            elif "/configs/" in norm and norm.endswith(".yaml"):
                yaml_configs.append(Path(norm).name)
            elif norm.endswith("src/data/dataset.py"):
                dataset_py_found = True
                ds_src = zf.read(name).decode("utf-8", errors="replace")
                process_col_matches = sum(1 for c in INDPENSIM_PROCESS_23_COLS if c in ds_src)

    archive_lic = str(zenodo_meta.get("license", spec.spdx_license))
    verify_bioprocess_license(archive_lic, commercial_only=commercial_only, source_id=spec.source_id)

    return {
        "source_id": spec.source_id,
        "doi": spec.doi,
        "spdx_license": archive_lic,
        "archive_path": str(Path(zip_path)),
        "archive_bytes": size_bytes,
        "sha256": sha256_hex,
        "title": zenodo_meta.get("title", spec.title),
        "dataset_py_verified": dataset_py_found,
        "matched_process_23_cols": process_col_matches,
        "n_yaml_configs": len(yaml_configs),
        "regime_ablation_configs": sorted(c for c in yaml_configs if "regime_ablation" in c),
        "batch_regimes": {
            "recipe_driven": [1, 30],
            "operator_controlled": [31, 60],
            "raman_apc": [61, 90],
            "fault_injected": [91, 100],
        },
    }


# ============================================================================
# UCI Gas Sensor Array Drift SVMLight Chronological Batch Parser
# ============================================================================


@dataclass(frozen=True)
class UCIGasDriftDataset:
    """Chronological 36-month UCI Gas Sensor Array Drift dataset (`batch1.dat`..`batch10.dat`)."""

    X: np.ndarray
    y: np.ndarray
    batch_ids: np.ndarray
    concentrations_ppm: np.ndarray
    month_spans: dict[int, tuple[int, int]]
    spdx_license: str = "CC-BY-4.0"
    source_id: str = "uci_gas_sensor_drift"
    raw_sha256: str = ""

    @property
    def distinct_batches(self) -> tuple[int, ...]:
        return tuple(sorted(int(b) for b in np.unique(self.batch_ids)))


def parse_svmlight_gas_batch_lines(
    lines: Sequence[str],
    *,
    n_features: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse SVMLight lines `label[;conc] 1:v1 2:v2 ... 128:v128` into `(X_f32, y_i64, conc_f32)`."""
    xs: list[np.ndarray] = []
    ys: list[int] = []
    concs: list[float] = []

    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        label_tok = parts[0]
        if ";" in label_tok:
            cls_str, conc_str = label_tok.split(";", 1)
            conc_val = float(conc_str)
        else:
            cls_str = label_tok
            conc_val = float("nan")
        cls_1based = int(float(cls_str))
        if not (1 <= cls_1based <= 6):
            raise ValueError(
                f"Invalid UCI Gas Sensor class label {cls_1based} on line {line_no} (expected 1..6)."
            )

        vec = np.zeros(n_features, dtype=np.float32)
        for tok in parts[1:]:
            if ":" not in tok:
                raise ValueError(f"Malformed SVMLight token {tok!r} on line {line_no}.")
            idx_s, val_s = tok.split(":", 1)
            feat_idx = int(idx_s) - 1
            if not (0 <= feat_idx < n_features):
                raise ValueError(
                    f"Feature index {feat_idx + 1} out of range 1..{n_features} on line {line_no}."
                )
            vec[feat_idx] = np.float32(float(val_s))
        xs.append(vec)
        ys.append(cls_1based - 1)
        concs.append(conc_val)

    if not xs:
        raise ValueError("UCI Gas Sensor `.dat` batch file contains zero valid SVMLight rows.")
    return (
        np.vstack(xs).astype(np.float32, copy=False),
        np.asarray(ys, dtype=np.int64),
        np.asarray(concs, dtype=np.float32),
    )


def _batch_num_from_name(name: str) -> int:
    stem = Path(name).stem.lower()
    digits = "".join(ch for ch in stem if ch.isdigit())
    if not digits:
        raise ValueError(f"Cannot extract chronological batch index from {name!r}.")
    return int(digits)


def load_uci_gas_sensor_drift(
    source_path: str | Path,
    *,
    spdx_license: str = "CC-BY-4.0",
    commercial_only: bool = True,
    verify_pinned_sha256: bool = False,
    n_features: int = 128,
) -> UCIGasDriftDataset:
    """Load UCI Gas Sensor Array Drift `batch1.dat`..`batch10.dat` in strict numeric batch order."""
    verify_bioprocess_license(
        spdx_license,
        commercial_only=commercial_only,
        source_id="uci_gas_sensor_drift",
    )
    resolved = Path(source_path)
    if not resolved.exists():
        raise FileNotFoundError(f"UCI Gas Sensor Drift path not found: {resolved}")

    raw_sha = ""
    batch_blobs: list[tuple[int, list[str]]] = []

    if resolved.is_file() and resolved.suffix.lower() == ".zip":
        if verify_pinned_sha256:
            raw_sha, _ = verify_bioprocess_archive_sha256(
                BIOPROCESS_SOURCES["uci_gas_sensor_drift"],
                resolved,
            )
        else:
            h = hashlib.sha256()
            with resolved.open("rb") as fh:
                while chunk := fh.read(1 << 16):
                    h.update(chunk)
            raw_sha = h.hexdigest()

        with zipfile.ZipFile(resolved, "r") as zf:
            dat_members = [
                m
                for m in zf.namelist()
                if m.lower().endswith(".dat")
                and "batch" in Path(m).name.lower()
                and "__macosx" not in m.lower()
                and not Path(m).name.startswith("._")
            ]
            if not dat_members:
                nested = [m for m in zf.namelist() if m.lower().endswith(".zip")]
                if nested:
                    with zipfile.ZipFile(io.BytesIO(zf.read(nested[0])), "r") as inner:
                        inner_dats = sorted(
                            [
                                m
                                for m in inner.namelist()
                                if m.lower().endswith(".dat") and "batch" in Path(m).name.lower()
                            ],
                            key=_batch_num_from_name,
                        )
                        for m in inner_dats:
                            batch_blobs.append(
                                (
                                    _batch_num_from_name(m),
                                    inner.read(m).decode("utf-8", errors="replace").splitlines(),
                                )
                            )
            else:
                for m in sorted(dat_members, key=_batch_num_from_name):
                    batch_blobs.append(
                        (
                            _batch_num_from_name(m),
                            zf.read(m).decode("utf-8", errors="replace").splitlines(),
                        )
                    )
    elif resolved.is_dir():
        dat_files = sorted(resolved.rglob("batch*.dat"), key=lambda p: _batch_num_from_name(p.name))
        h = hashlib.sha256()
        for df_path in dat_files:
            raw_b = df_path.read_bytes()
            h.update(raw_b)
            batch_blobs.append(
                (_batch_num_from_name(df_path.name), raw_b.decode("utf-8", errors="replace").splitlines())
            )
        raw_sha = h.hexdigest()
    elif resolved.is_file() and resolved.suffix.lower() == ".dat":
        raw_b = resolved.read_bytes()
        raw_sha = hashlib.sha256(raw_b).hexdigest()
        b_id = _batch_num_from_name(resolved.name) if "batch" in resolved.stem.lower() else 1
        batch_blobs.append((b_id, raw_b.decode("utf-8", errors="replace").splitlines()))
    else:
        raise ValueError(f"Unsupported UCI Gas Sensor Drift source: {resolved}")

    if not batch_blobs:
        raise ValueError(f"No batch*.dat files discovered in {resolved}.")

    xs_all: list[np.ndarray] = []
    ys_all: list[np.ndarray] = []
    bids_all: list[np.ndarray] = []
    concs_all: list[np.ndarray] = []
    spans: dict[int, tuple[int, int]] = {}

    for b_num, lines in sorted(batch_blobs, key=lambda pair: pair[0]):
        xb, yb, cb = parse_svmlight_gas_batch_lines(lines, n_features=n_features)
        xs_all.append(xb)
        ys_all.append(yb)
        concs_all.append(cb)
        bids_all.append(np.full(len(yb), b_num, dtype=np.int64))
        spans[b_num] = UCI_GAS_BATCH_MONTH_SPANS.get(b_num, (b_num, b_num))

    return UCIGasDriftDataset(
        X=np.vstack(xs_all).astype(np.float32, copy=False),
        y=np.concatenate(ys_all).astype(np.int64, copy=False),
        batch_ids=np.concatenate(bids_all).astype(np.int64, copy=False),
        concentrations_ppm=np.concatenate(concs_all).astype(np.float32, copy=False),
        month_spans=spans,
        spdx_license=spdx_license,
        source_id="uci_gas_sensor_drift",
        raw_sha256=raw_sha,
    )


# ============================================================================
# Stage 1 — Batch / Regime-Aware Chronological Split (Zero Leakage)
# ============================================================================


@dataclass(frozen=True)
class IndPenSimSplitResult:
    """Whole-batch leakage-free split of IndPenSim fermentation batches."""

    protocol: IndPenSimSplitProtocol
    train_batches: tuple[FermentationBatch, ...]
    val_batches: tuple[FermentationBatch, ...]
    test_batches: tuple[FermentationBatch, ...]

    @property
    def train_batch_ids(self) -> tuple[int, ...]:
        return tuple(b.batch_id for b in self.train_batches)

    @property
    def val_batch_ids(self) -> tuple[int, ...]:
        return tuple(b.batch_id for b in self.val_batches)

    @property
    def test_batch_ids(self) -> tuple[int, ...]:
        return tuple(b.batch_id for b in self.test_batches)


def split_indpensim_batches(
    dataset: IndPenSimLogDataset,
    *,
    protocol: IndPenSimSplitProtocol = "normal_vs_fault",
    train_frac: float = 0.80,
    train_batch_ids: Sequence[int] | None = None,
    val_batch_ids: Sequence[int] | None = None,
    test_batch_ids: Sequence[int] | None = None,
) -> IndPenSimSplitResult:
    """Split IndPenSim at the WHOLE-BATCH level (zero within-batch row leakage).

    Protocols:
      - `normal_vs_fault`: Keeps normal batches (`recipe_driven`, `operator_controlled`,
        `raman_apc`) chronologically partitioned into `train` and `val` (preserving per-regime
        representation when multiple regimes exist), and holds out all `fault_injected` batches
        (`91-100` or `fault_ref > 0`) exclusively in `test`.
      - `regime_ablation` (`R1 -> R2`): Trains/validates strictly on `recipe_driven` batches
        (`1-30`), holding out `operator_controlled` (`31-60`), `raman_apc` (`61-90`), and
        `fault_injected` (`91-100`) batches in `test`.
    """
    if not (0.0 < train_frac < 1.0):
        raise ValueError(f"train_frac must lie in (0, 1), got {train_frac}.")
    if protocol not in ("normal_vs_fault", "regime_ablation"):
        raise ValueError(
            f"Unsupported IndPenSim split protocol {protocol!r}; expected 'normal_vs_fault' or 'regime_ablation'."
        )

    by_id: dict[int, FermentationBatch] = {}
    for b in dataset.batches:
        if b.batch_id in by_id:
            raise ValueError(f"Duplicate fermentation batch_id={b.batch_id} in dataset.")
        by_id[b.batch_id] = b

    if train_batch_ids is not None or val_batch_ids is not None or test_batch_ids is not None:
        if train_batch_ids is None or test_batch_ids is None:
            raise ValueError("Provide both train_batch_ids and test_batch_ids when overriding splits.")
        tr_set = {int(i) for i in train_batch_ids}
        va_set = {int(i) for i in (val_batch_ids or ())}
        te_set = {int(i) for i in test_batch_ids}
        if (tr_set & va_set) or (tr_set & te_set) or (va_set & te_set):
            raise ValueError("Overlapping batch IDs across train/val/test splits are forbidden.")
        tr_b = tuple(by_id[i] for i in train_batch_ids)
        va_b = tuple(by_id[i] for i in (val_batch_ids or ()))
        te_b = tuple(by_id[i] for i in test_batch_ids)
        return IndPenSimSplitResult(protocol=protocol, train_batches=tr_b, val_batches=va_b, test_batches=te_b)

    if protocol == "normal_vs_fault":
        normal = [b for b in sorted(dataset.batches, key=lambda x: x.batch_id) if not b.is_fault_batch]
        fault = [b for b in sorted(dataset.batches, key=lambda x: x.batch_id) if b.is_fault_batch]
        if not normal:
            raise ValueError("IndPenSim dataset contains zero normal batches for training.")
        if not fault:
            raise ValueError("IndPenSim dataset contains zero fault_injected batches for OOD testing.")

        # Chronological split within each normal regime when >=2 batches exist in a regime
        by_reg: dict[str, list[FermentationBatch]] = {}
        for b in normal:
            by_reg.setdefault(b.regime, []).append(b)

        tr_list: list[FermentationBatch] = []
        va_list: list[FermentationBatch] = []
        if len(normal) == 1:
            tr_list = normal
        elif all(len(v) >= 2 for v in by_reg.values()):
            for reg_name in ("recipe_driven", "operator_controlled", "raman_apc"):
                grp = by_reg.get(reg_name, [])
                if not grp:
                    continue
                k_tr = max(1, min(len(grp) - 1, int(round(len(grp) * train_frac))))
                tr_list.extend(grp[:k_tr])
                va_list.extend(grp[k_tr:])
        else:
            k_tr = max(1, min(len(normal) - 1, int(round(len(normal) * train_frac))))
            tr_list = normal[:k_tr]
            va_list = normal[k_tr:]

        tr_b = tuple(sorted(tr_list, key=lambda x: x.batch_id))
        va_b = tuple(sorted(va_list, key=lambda x: x.batch_id))
        te_b = tuple(fault)
    else:
        r1 = [b for b in sorted(dataset.batches, key=lambda x: x.batch_id) if b.regime == "recipe_driven"]
        held_out = [b for b in sorted(dataset.batches, key=lambda x: x.batch_id) if b.regime != "recipe_driven"]
        if not r1:
            raise ValueError("regime_ablation requires at least one recipe_driven (batches 1-30) batch.")
        if not held_out:
            raise ValueError("regime_ablation requires held-out batches in regimes 2, 3, or fault.")
        if len(r1) >= 2:
            k_tr = max(1, min(len(r1) - 1, int(round(len(r1) * train_frac))))
            tr_b = tuple(r1[:k_tr])
            va_b = tuple(r1[k_tr:])
        else:
            tr_b = tuple(r1)
            va_b = ()
        te_b = tuple(held_out)

    # Post-condition: zero batch ID overlap across splits
    s_tr = {b.batch_id for b in tr_b}
    s_va = {b.batch_id for b in va_b}
    s_te = {b.batch_id for b in te_b}
    if (s_tr & s_va) or (s_tr & s_te) or (s_va & s_te):  # pragma: no cover
        raise AssertionError("Internal error: batch leakage detected across IndPenSim splits.")
    return IndPenSimSplitResult(protocol=protocol, train_batches=tr_b, val_batches=va_b, test_batches=te_b)


@dataclass(frozen=True)
class ChronologicalDriftSplit:
    """Chronological month/batch split for UCI Gas Sensor Array Drift (zero cross-month shuffling)."""

    X_train: np.ndarray
    y_train: np.ndarray
    batch_ids_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    batch_ids_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    batch_ids_test: np.ndarray
    train_batches: tuple[int, ...]
    val_batches: tuple[int, ...]
    test_batches: tuple[int, ...]


def split_uci_gas_chronological(
    dataset: UCIGasDriftDataset,
    *,
    train_batches: Sequence[int] = (1, 2, 3, 4, 5, 6),
    val_batches: Sequence[int] = (7, 8),
    test_batches: Sequence[int] = (9, 10),
) -> ChronologicalDriftSplit:
    """Split UCI Gas Sensor Drift chronologically across early, middle, and late aging months.

    Enforces strict chronological ordering `max(train_batches) < min(val_batches) <= max(val_batches) < min(test_batches)`
    and preserves exact sample order within each batch (zero random shuffling across months).
    """
    tr_b = tuple(sorted(set(int(b) for b in train_batches)))
    va_b = tuple(sorted(set(int(b) for b in val_batches)))
    te_b = tuple(sorted(set(int(b) for b in test_batches)))

    if not tr_b or not te_b:
        raise ValueError("train_batches and test_batches must both be non-empty.")
    if (set(tr_b) & set(va_b)) or (set(tr_b) & set(te_b)) or (set(va_b) & set(te_b)):
        raise ValueError("Overlapping batch IDs across chronological drift splits are forbidden.")
    if va_b:
        if max(tr_b) >= min(va_b):
            raise ValueError(
                f"Chronological violation: max(train_batches)={max(tr_b)} >= min(val_batches)={min(va_b)}."
            )
        if max(va_b) >= min(te_b):
            raise ValueError(
                f"Chronological violation: max(val_batches)={max(va_b)} >= min(test_batches)={min(te_b)}."
            )
    elif max(tr_b) >= min(te_b):
        raise ValueError(
            f"Chronological violation: max(train_batches)={max(tr_b)} >= min(test_batches)={min(te_b)}."
        )

    tr_mask = np.isin(dataset.batch_ids, tr_b)
    va_mask = np.isin(dataset.batch_ids, va_b) if va_b else np.zeros_like(tr_mask)
    te_mask = np.isin(dataset.batch_ids, te_b)

    if not np.any(tr_mask):
        raise ValueError(f"No samples matched train_batches={tr_b} in {dataset.distinct_batches}.")
    if va_b and not np.any(va_mask):
        raise ValueError(f"No samples matched val_batches={va_b} in {dataset.distinct_batches}.")
    if not np.any(te_mask):
        raise ValueError(f"No samples matched test_batches={te_b} in {dataset.distinct_batches}.")

    return ChronologicalDriftSplit(
        X_train=np.ascontiguousarray(dataset.X[tr_mask], dtype=np.float32),
        y_train=np.ascontiguousarray(dataset.y[tr_mask], dtype=np.int64),
        batch_ids_train=np.ascontiguousarray(dataset.batch_ids[tr_mask], dtype=np.int64),
        X_val=np.ascontiguousarray(dataset.X[va_mask], dtype=np.float32),
        y_val=np.ascontiguousarray(dataset.y[va_mask], dtype=np.int64),
        batch_ids_val=np.ascontiguousarray(dataset.batch_ids[va_mask], dtype=np.int64),
        X_test=np.ascontiguousarray(dataset.X[te_mask], dtype=np.float32),
        y_test=np.ascontiguousarray(dataset.y[te_mask], dtype=np.int64),
        batch_ids_test=np.ascontiguousarray(dataset.batch_ids[te_mask], dtype=np.int64),
        train_batches=tr_b,
        val_batches=va_b,
        test_batches=te_b,
    )


# ============================================================================
# Stage 2 — Pure-NumPy SG-SNV + Online Process Setpoint Conditioning
# ============================================================================


def compute_savgol_kernel_numpy(
    window_length: int,
    polyorder: int = 3,
    deriv: int = 0,
    *,
    dimensionless: bool = True,
) -> np.ndarray:
    """Pure-NumPy Vandermonde Savitzky-Golay smoothing (`deriv=0`) & derivative (`deriv>=1`) kernel.

    Matches `lab_feet` analytical Vandermonde QR/SVD formulation (`np.linalg.pinv(V, rcond=1e-14)`)
    with zero `scipy` or `torch` dependency.
    """
    if window_length < 3 or window_length % 2 == 0:
        raise ValueError(f"window_length must be an odd integer >= 3, got {window_length}.")
    eff_poly = min(int(polyorder), window_length - 1)
    if deriv < 0 or deriv > eff_poly:
        raise ValueError(f"deriv={deriv} must lie in [0, eff_poly={eff_poly}].")

    half = (window_length - 1) // 2
    t_grid = np.arange(-half, half + 1, dtype=np.float64)
    u_grid = t_grid / float(max(1, half))
    powers = np.arange(eff_poly + 1, dtype=np.float64)[None, :]
    vandermonde = np.power(u_grid[:, None], powers)
    pinv_v = np.linalg.pinv(vandermonde, rcond=1e-14)

    fact = 1.0
    for r in range(2, deriv + 1):
        fact *= float(r)
    kernel = fact * pinv_v[deriv, :]
    if not dimensionless and deriv > 0:
        kernel = kernel / (float(max(1, half)) ** deriv)
    if deriv == 0:
        kernel = kernel / np.sum(kernel)
    else:
        kernel = kernel - np.mean(kernel)
    return np.ascontiguousarray(kernel, dtype=np.float64)


def _correlate1d_edge_numpy(x2d: np.ndarray, kernels: Sequence[np.ndarray]) -> np.ndarray:
    """Pure-NumPy multi-kernel 1D cross-correlation `(N, M, L)` with edge-replication padding."""
    n, length = x2d.shape
    m_kernels = len(kernels)
    max_w = max(int(k.size) for k in kernels)
    max_pad = (max_w - 1) // 2

    k_mat = np.zeros((max_w, m_kernels), dtype=np.float64)
    for m_idx, k in enumerate(kernels):
        w_k = int(k.size)
        off = max_pad - ((w_k - 1) // 2)
        k_mat[off : off + w_k, m_idx] = k

    out = np.empty((n, m_kernels, length), dtype=np.float64)
    if n == 0:
        return out
    row_chunk = max(1, min(64, max(1, 262_144 // max(1, length))))
    for s0 in range(0, n, row_chunk):
        xc = x2d[s0 : s0 + row_chunk]
        nc = int(xc.shape[0])
        x_pad = np.pad(xc, ((0, 0), (max_pad, max_pad)), mode="edge")
        win = np.ascontiguousarray(sliding_window_view(x_pad, window_shape=max_w, axis=1))
        conv_c = (win.reshape(nc * length, max_w) @ k_mat).reshape(nc, length, m_kernels)
        out[s0 : s0 + row_chunk] = conv_c.transpose(0, 2, 1)
    return out


def apply_snv_numpy(X: np.ndarray, *, eps: float = 1e-6) -> np.ndarray:
    """Strictly per-sample Standard Normal Variate (`SNV`), mapping constant/zero rows cleanly to 0."""
    arr = np.asarray(X, dtype=np.float64)
    squeeze = arr.ndim == 1
    x2d = arr.reshape(1, -1) if squeeze else arr
    if x2d.ndim != 2 or x2d.shape[1] < 1:
        raise ValueError(f"Expected 1D or 2D spectral array, got shape {arr.shape}.")
    if x2d.shape[0] == 0:
        return np.empty_like(x2d, dtype=np.float32)
    mu = np.mean(x2d, axis=1, keepdims=True)
    sd = np.std(x2d, axis=1, keepdims=True)
    safe_sd = np.where(sd > eps, sd, 1.0)
    snv = ((x2d - mu) / safe_sd).astype(np.float32)
    return snv[0] if squeeze else np.ascontiguousarray(snv, dtype=np.float32)


class SavitzkyGolaySNVPreprocessor:
    """Pure-NumPy Savitzky-Golay smoothing/derivative + Standard Normal Variate (`SG-SNV`) front-end.

    Strictly row-wise (`sample i` depends ONLY on `X_raman[i]`): zero cross-sample, zero cross-batch,
    and zero train/val/test leakage. Zero-Raman warm-up rows map deterministically to exact zeros.
    """

    def __init__(
        self,
        window_length: int = 11,
        polyorder: int = 3,
        *,
        derivs: Sequence[int] = (0, 1),
        dimensionless: bool = True,
        max_spectral_bins: int | None = None,
        eps: float = 1e-6,
    ) -> None:
        if window_length < 3:
            raise ValueError(f"window_length must be >= 3, got {window_length}.")
        if polyorder < 1:
            raise ValueError(f"polyorder must be >= 1, got {polyorder}.")
        if not derivs or any(d < 0 for d in derivs):
            raise ValueError(f"derivs must be a non-empty sequence of non-negative integers, got {derivs}.")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}.")
        self.window_length = int(window_length)
        self.polyorder = int(polyorder)
        self.derivs = tuple(int(d) for d in derivs)
        self.dimensionless = bool(dimensionless)
        self.max_spectral_bins = int(max_spectral_bins) if max_spectral_bins is not None else None
        self.eps = float(eps)

    def _resolve_window(self, length: int) -> int:
        if length < 3:
            raise ValueError(f"Spectral length must be >= 3 for SG-SNV, got {length}.")
        max_odd = length if (length % 2 == 1) else (length - 1)
        w = min(self.window_length, max_odd)
        if w % 2 == 0:
            w = max(3, w - 1)
        return max(3, w)

    def transform_channels(self, X_raman: np.ndarray) -> np.ndarray:
        """Return `(N, len(derivs), L)` pure-NumPy `SG-SNV` channels."""
        arr = np.asarray(X_raman, dtype=np.float64)
        squeeze = arr.ndim == 1
        x2d = arr.reshape(1, -1) if squeeze else arr
        if x2d.ndim != 2 or x2d.shape[1] < 3:
            raise ValueError(f"Expected 1D/2D Raman array with L >= 3, got shape {arr.shape}.")
        if not np.all(np.isfinite(x2d)):
            raise ValueError("Input Raman spectrum contains NaN or infinite values.")

        n, length = x2d.shape
        w = self._resolve_window(length)
        eff_poly = min(self.polyorder, w - 1)

        # Base per-sample SNV for derivative channels
        mu_raw = np.mean(x2d, axis=1, keepdims=True)
        sd_raw = np.std(x2d, axis=1, keepdims=True)
        snv_raw = (x2d - mu_raw) / np.where(sd_raw > self.eps, sd_raw, 1.0)

        channels: list[np.ndarray] = []
        for d in self.derivs:
            if d > eff_poly:
                raise ValueError(f"Requested derivative order {d} exceeds eff_poly={eff_poly} (window={w}).")
            k_d = compute_savgol_kernel_numpy(
                w,
                polyorder=eff_poly,
                deriv=d,
                dimensionless=self.dimensionless,
            )
            if d == 0:
                # SG smoothing followed by per-sample SNV scatter normalization
                smoothed = _correlate1d_edge_numpy(x2d, (k_d,))[:, 0, :]
                mu_s = np.mean(smoothed, axis=1, keepdims=True)
                sd_s = np.std(smoothed, axis=1, keepdims=True)
                ch = (smoothed - mu_s) / np.where(sd_s > self.eps, sd_s, 1.0)
            else:
                # Analytical SG derivative on per-sample SNV spectrum (matches SavitzkyGolaySNVTransform)
                ch = _correlate1d_edge_numpy(snv_raw, (k_d,))[:, 0, :]
            channels.append(ch)

        stacked = np.stack(channels, axis=1).astype(np.float32)
        return stacked[0] if squeeze else np.ascontiguousarray(stacked, dtype=np.float32)

    def transform(self, X_raman: np.ndarray) -> np.ndarray:
        """Transform `(N, L)` spectra into 2D `(N, D_spec)` `SG-SNV` feature matrix."""
        arr = np.asarray(X_raman, dtype=np.float64)
        squeeze = arr.ndim == 1
        ch = self.transform_channels(arr.reshape(1, -1) if squeeze else arr)
        n, n_ch, length = ch.shape

        if self.max_spectral_bins is not None and length > self.max_spectral_bins:
            n_bins = max(4, self.max_spectral_bins)
            pooled = np.empty((n, n_ch, n_bins), dtype=np.float32)
            for b_idx in range(n_bins):
                s0 = (b_idx * length) // n_bins
                s1 = max(s0 + 1, ((b_idx + 1) * length) // n_bins)
                pooled[:, :, b_idx] = np.mean(ch[:, :, s0:s1], axis=2)
            flat = pooled.reshape(n, n_ch * n_bins)
        else:
            flat = ch.reshape(n, n_ch * length)

        return flat[0] if squeeze else np.ascontiguousarray(flat, dtype=np.float32)


class BioprocessSetpointConditioner:
    """Stage 2 `SG-SNV` + training-split-only process setpoint conditioner (`fit_on_train_only`).

    Applies stateless row-wise pure-NumPy `SG-SNV` to online Raman spectra (`X_raman`) and scales
    online process variables (`X_process`: `Fs`, `Fg`, agitator power, `pH`, `T`, `DO2`, `V`, etc.)
    using `DeterministicFeatureNormalizer` (`robust_iqr` median/IQR or `zscore` mean/std) fit
    strictly on the training split.
    """

    def __init__(
        self,
        *,
        scaler_kind: ConditionerScalerKind = "robust_iqr",
        fit_on_train_only: bool = True,
        sg_window_length: int = 11,
        sg_polyorder: int = 3,
        sg_derivs: Sequence[int] = (0, 1),
        max_spectral_bins: int | None = None,
        eps: float = 1e-8,
    ) -> None:
        if scaler_kind not in ("robust_iqr", "zscore", "signed_log1p_zscore"):
            raise ValueError(
                f"Unsupported scaler_kind {scaler_kind!r}; expected 'robust_iqr', 'zscore', or 'signed_log1p_zscore'."
            )
        self.scaler_kind: ConditionerScalerKind = scaler_kind
        self.fit_on_train_only: bool = bool(fit_on_train_only)
        self.eps: float = float(eps)
        self.spectral_processor = SavitzkyGolaySNVPreprocessor(
            window_length=sg_window_length,
            polyorder=sg_polyorder,
            derivs=sg_derivs,
            max_spectral_bins=max_spectral_bins,
            eps=max(eps, 1e-6),
        )
        self.process_normalizer_: DeterministicFeatureNormalizer | None = None
        self.n_process_features_: int = 0
        self.n_raman_channels_: int = 0
        self.n_spectral_features_: int = 0

    @property
    def is_fitted(self) -> bool:
        return self.process_normalizer_ is not None

    @property
    def process_center_(self) -> np.ndarray:
        if self.process_normalizer_ is None or self.process_normalizer_.center_ is None:
            raise RuntimeError("BioprocessSetpointConditioner must be fit on train before reading process_center_.")
        return self.process_normalizer_.center_.copy()

    @property
    def process_scale_(self) -> np.ndarray:
        if self.process_normalizer_ is None or self.process_normalizer_.scale_ is None:
            raise RuntimeError("BioprocessSetpointConditioner must be fit on train before reading process_scale_.")
        return self.process_normalizer_.scale_.copy()

    def state_sha256(self) -> str:
        """Canonical SHA-256 digest of the training-fitted process normalizer parameters."""
        if self.process_normalizer_ is None:
            raise RuntimeError("BioprocessSetpointConditioner must be fit on train before state_sha256().")
        return self.process_normalizer_.state_sha256()

    def fit(
        self,
        X_process_train: np.ndarray,
        X_raman_train: np.ndarray | None = None,
        *,
        split_name: str = "train",
    ) -> "BioprocessSetpointConditioner":
        """Fit process median/IQR or mean/std statistics strictly on `X_process_train`."""
        if self.fit_on_train_only and split_name != "train":
            raise ValueError(
                f"Refusing to fit BioprocessSetpointConditioner on split_name={split_name!r} "
                "when fit_on_train_only=True."
            )
        if self.fit_on_train_only and self.process_normalizer_ is not None:
            raise RuntimeError(
                "BioprocessSetpointConditioner is already fitted on training data "
                "(fit_on_train_only=True prevents overwriting calibration state)."
            )

        x_proc = np.asarray(X_process_train, dtype=np.float64)
        if x_proc.ndim != 2 or x_proc.shape[0] < 1 or x_proc.shape[1] < 1:
            raise ValueError(
                f"X_process_train must be a non-empty 2D array, got shape {x_proc.shape}."
            )
        norm = DeterministicFeatureNormalizer(kind=self.scaler_kind, eps=self.eps).fit(x_proc)
        self.process_normalizer_ = norm
        self.n_process_features_ = int(x_proc.shape[1])

        if X_raman_train is not None and np.asarray(X_raman_train).ndim == 2 and np.asarray(X_raman_train).shape[1] > 0:
            x_ram = np.asarray(X_raman_train, dtype=np.float32)
            if x_ram.shape[0] != x_proc.shape[0]:
                raise ValueError(
                    f"X_raman_train row count {x_ram.shape[0]} != X_process_train row count {x_proc.shape[0]}."
                )
            self.n_raman_channels_ = int(x_ram.shape[1])
            probe_spec = self.spectral_processor.transform(x_ram[:1])
            self.n_spectral_features_ = int(probe_spec.shape[1])
        else:
            self.n_raman_channels_ = 0
            self.n_spectral_features_ = 0
        return self

    def transform(
        self,
        X_process: np.ndarray,
        X_raman: np.ndarray | None = None,
    ) -> np.ndarray:
        """Transform `(X_process, X_raman)` into conditioned `[SG-SNV(Raman) || scaled(Process)]`."""
        if self.process_normalizer_ is None:
            raise RuntimeError(
                "BioprocessSetpointConditioner must be fit on training split before calling transform() "
                "(fit_on_train_only=True)."
            )
        x_proc = np.asarray(X_process, dtype=np.float32)
        squeeze = x_proc.ndim == 1
        x_proc_2d = x_proc.reshape(1, -1) if squeeze else x_proc
        if x_proc_2d.shape[1] != self.n_process_features_:
            raise ValueError(
                f"Expected {self.n_process_features_} process features, got {x_proc_2d.shape[1]}."
            )
        if x_proc_2d.shape[0] == 0:
            return np.empty(
                (0, self.n_spectral_features_ + self.n_process_features_),
                dtype=np.float32,
            )

        proc_scaled = self.process_normalizer_.transform(x_proc_2d)

        if self.n_raman_channels_ > 0:
            if X_raman is None:
                raise ValueError(
                    f"Conditioner expects X_raman with {self.n_raman_channels_} channels, got None."
                )
            x_ram = np.asarray(X_raman, dtype=np.float32)
            x_ram_2d = x_ram.reshape(1, -1) if x_ram.ndim == 1 else x_ram
            if x_ram_2d.shape != (x_proc_2d.shape[0], self.n_raman_channels_):
                raise ValueError(
                    f"Expected X_raman shape {(x_proc_2d.shape[0], self.n_raman_channels_)}, "
                    f"got {x_ram_2d.shape}."
                )
            spec_feats = self.spectral_processor.transform(x_ram_2d)
            combined = np.hstack([spec_feats, proc_scaled]).astype(np.float32, copy=False)
        else:
            combined = np.ascontiguousarray(proc_scaled, dtype=np.float32)

        return combined[0] if squeeze else np.ascontiguousarray(combined, dtype=np.float32)

    def fit_transform(
        self,
        X_process_train: np.ndarray,
        X_raman_train: np.ndarray | None = None,
    ) -> np.ndarray:
        return self.fit(X_process_train, X_raman_train, split_name="train").transform(
            X_process_train, X_raman_train
        )


# ============================================================================
# Stage 3 — Edge int8 / W4A8 Quantized Packet & IEEE 802.3 CRC-32 Export
# ============================================================================


@dataclass(frozen=True)
class BioprocessTelemetryPacket:
    """Decoded & CRC-32-verified `BPT1` edge telemetry frame bundle."""

    dataset_kind: str
    regime: str
    batch_id: int
    spdx_license: str
    normalizer_sha256: str
    weight_bits: int
    act_bits: int
    frame_batch_ids: np.ndarray
    frame_time_h: np.ndarray
    quantized_frames_int8: np.ndarray
    frame_scales: np.ndarray
    dequantized_frames: np.ndarray
    qmodel: QuantizedModel | None
    predictions: np.ndarray | None
    crc32: int
    packet_bytes: int


def compute_ieee8023_crc32(data: bytes | bytearray | memoryview) -> int:
    """Compute unsigned 32-bit IEEE 802.3 CRC-32 (`0xEDB88320` reflected polynomial)."""
    return int(binascii.crc32(data) & 0xFFFFFFFF)


def pack_bioprocess_telemetry_packet(
    conditioned_frames: np.ndarray,
    *,
    dataset_kind: Literal["indpensim", "uci_gas_sensor_drift"] = "indpensim",
    regime: str = "recipe_driven",
    batch_id: int = 1,
    spdx_license: str = "CC-BY-4.0",
    normalizer_sha256: str = "",
    frame_batch_ids: np.ndarray | None = None,
    frame_time_h: np.ndarray | None = None,
    qmodel: QuantizedModel | None = None,
    act_bits: int = 8,
    act_clip_max: float | None = None,
    commercial_only: bool = True,
) -> bytes:
    """Pack conditioned bioprocess frames + optional `W8A8`/`W4A8` `LFT1` model with IEEE 802.3 CRC-32.

    Quantizes `conditioned_frames` into `int8` telemetry activations via `lab_feet.quantize` and
    embeds `LFT1` serialized weights (`pack_4bit` nibbles for `W4A8` or `int8` for `W8A8`) plus
    integer-matmul soft-sensor/classifier outputs when `qmodel` is provided.
    """
    lic_clean = verify_bioprocess_license(
        spdx_license,
        commercial_only=commercial_only,
        source_id=dataset_kind,
    )
    if dataset_kind not in DATASET_KIND_TO_CODE:
        raise ValueError(f"Unsupported dataset_kind {dataset_kind!r}; expected {list(DATASET_KIND_TO_CODE)}.")
    if regime not in REGIME_TO_CODE:
        raise ValueError(f"Unsupported regime {regime!r}; expected {list(REGIME_TO_CODE)}.")
    if act_bits != 8:
        raise ValueError(f"Edge telemetry frame quantization requires act_bits=8 (int8), got {act_bits}.")

    z_arr = np.asarray(conditioned_frames, dtype=np.float32)
    if z_arr.ndim == 1:
        z_arr = z_arr.reshape(1, -1)
    if z_arr.ndim != 2 or z_arr.shape[0] < 1 or z_arr.shape[1] < 1:
        raise ValueError(f"conditioned_frames must be non-empty 2D `(N, D)`, got {z_arr.shape}.")
    if not np.all(np.isfinite(z_arr)):
        raise ValueError("conditioned_frames contains NaN or infinite values.")

    n_frames, n_features = int(z_arr.shape[0]), int(z_arr.shape[1])

    if frame_batch_ids is None:
        bids_arr = np.full(n_frames, int(batch_id), dtype="<i4")
    else:
        bids_arr = np.ascontiguousarray(frame_batch_ids, dtype="<i4").reshape(-1)
        if bids_arr.size != n_frames:
            raise ValueError(f"frame_batch_ids length {bids_arr.size} != n_frames={n_frames}.")

    if frame_time_h is None:
        time_arr = np.arange(n_frames, dtype="<f4")
    else:
        time_arr = np.ascontiguousarray(frame_time_h, dtype="<f4").reshape(-1)
        if time_arr.size != n_frames:
            raise ValueError(f"frame_time_h length {time_arr.size} != n_frames={n_frames}.")

    if normalizer_sha256:
        sha_clean = normalizer_sha256.strip().lower()
        if len(sha_clean) != 64:
            raise ValueError("normalizer_sha256 must be a 64-character hex SHA-256 digest.")
        norm_sha_bytes = bytes.fromhex(sha_clean)
    else:
        norm_sha_bytes = b"\x00" * 32

    q_frames, s_frames = _quantize_activations_int8(
        z_arr,
        act_bits=8,
        act_clip_max=act_clip_max,
        unsigned=False,
    )
    q_frames_i8 = np.ascontiguousarray(q_frames, dtype=np.int8)
    s_frames_le = np.ascontiguousarray(s_frames.reshape(n_frames), dtype="<f4")

    flags = _FLAG_PER_ROW_ACT_SCALE
    if commercial_only:
        flags |= _FLAG_COMMERCIAL_VERIFIED

    w_bits = 0
    lft1_blob = b""
    preds_bytes = b""
    if qmodel is not None:
        w_bits = int(qmodel.layers[0].bits) if qmodel.layers else 0
        lft1_blob = to_binary_buffer(qmodel)
        flags |= _FLAG_HAS_LFT1_MODEL
        preds = forward_int8(qmodel, z_arr, act_bits=8)
        preds_2d = preds.reshape(n_frames, -1)
        preds_bytes = np.ascontiguousarray(preds_2d, dtype="<f4").tobytes()
        flags |= _FLAG_HAS_PREDICTIONS

    spdx_bytes = lic_clean.encode("ascii")
    bids_bytes = bids_arr.tobytes()
    time_bytes = time_arr.tobytes()
    scale_bytes = s_frames_le.tobytes()
    payload_bytes = q_frames_i8.tobytes()

    hdr = _TELEMETRY_HDR.pack(
        TELEMETRY_MAGIC,
        TELEMETRY_VERSION,
        DATASET_KIND_TO_CODE[dataset_kind],
        REGIME_TO_CODE[regime],
        w_bits,
        act_bits,
        flags,
        0,
        int(batch_id),
        n_frames,
        n_features,
        len(spdx_bytes),
        norm_sha_bytes,
        len(bids_bytes),
        len(time_bytes),
        len(scale_bytes),
        len(payload_bytes),
        len(lft1_blob),
        len(preds_bytes),
    )

    body = b"".join(
        (
            hdr,
            spdx_bytes,
            bids_bytes,
            time_bytes,
            scale_bytes,
            payload_bytes,
            lft1_blob,
            preds_bytes,
        )
    )
    crc = compute_ieee8023_crc32(body)
    return body + _CRC32_TRAILER.pack(crc)


def unpack_bioprocess_telemetry_packet(
    blob: bytes | bytearray | memoryview,
    *,
    commercial_only: bool = True,
) -> BioprocessTelemetryPacket:
    """Verify IEEE 802.3 `CRC-32` fail-closed and decode a `BPT1` binary edge telemetry packet."""
    mv = memoryview(blob)
    total = len(mv)
    min_size = _TELEMETRY_HDR.size + _CRC32_TRAILER.size
    if total < min_size:
        raise TelemetryIntegrityError(
            f"Truncated BPT1 telemetry packet: {total} bytes < minimum {min_size} bytes."
        )

    # 1. Verify IEEE 802.3 CRC-32 BEFORE trusting any internal header offsets or payload lengths!
    body_mv = mv[: total - _CRC32_TRAILER.size]
    (expected_crc,) = _CRC32_TRAILER.unpack_from(mv, total - _CRC32_TRAILER.size)
    actual_crc = compute_ieee8023_crc32(body_mv)
    if actual_crc != expected_crc:
        raise TelemetryIntegrityError(
            f"BPT1 telemetry CRC-32 integrity check failed: computed 0x{actual_crc:08X} != "
            f"trailer 0x{expected_crc:08X} (corrupted edge packet or bit-flip detected)."
        )

    (
        magic,
        version,
        ds_code,
        reg_code,
        w_bits,
        act_bits,
        flags,
        _reserved,
        batch_id,
        n_frames,
        n_features,
        spdx_len,
        norm_sha_bytes,
        bids_nbytes,
        time_nbytes,
        scale_nbytes,
        payload_nbytes,
        lft1_nbytes,
        pred_nbytes,
    ) = _TELEMETRY_HDR.unpack_from(body_mv, 0)

    if magic != TELEMETRY_MAGIC:
        raise TelemetryIntegrityError(
            f"Invalid telemetry magic {magic!r}; expected {TELEMETRY_MAGIC!r}."
        )
    if version != TELEMETRY_VERSION:
        raise TelemetryIntegrityError(f"Unsupported BPT1 telemetry version {version}.")
    if ds_code not in CODE_TO_DATASET_KIND:
        raise TelemetryIntegrityError(f"Unknown dataset_kind code {ds_code} in BPT1 header.")
    if reg_code not in CODE_TO_REGIME:
        raise TelemetryIntegrityError(f"Unknown regime code {reg_code} in BPT1 header.")
    if act_bits != 8:
        raise TelemetryIntegrityError(f"Unsupported telemetry act_bits={act_bits}; expected 8.")
    if n_frames < 1 or n_features < 1:
        raise TelemetryIntegrityError(
            f"Invalid BPT1 frame dimensions n_frames={n_frames}, n_features={n_features}."
        )

    expected_bids_nbytes = int(n_frames) * 4
    expected_time_nbytes = int(n_frames) * 4
    expected_scale_nbytes = (int(n_frames) * 4) if (flags & _FLAG_PER_ROW_ACT_SCALE) else 4
    expected_payload_nbytes = int(n_frames) * int(n_features)

    if bids_nbytes != expected_bids_nbytes or time_nbytes != expected_time_nbytes:
        raise TelemetryIntegrityError("Malformed BPT1 batch/time section byte counts.")
    if scale_nbytes != expected_scale_nbytes or payload_nbytes != expected_payload_nbytes:
        raise TelemetryIntegrityError("Malformed BPT1 scale/payload section byte counts.")

    offset = _TELEMETRY_HDR.size
    expected_body_len = (
        offset
        + spdx_len
        + bids_nbytes
        + time_nbytes
        + scale_nbytes
        + payload_nbytes
        + lft1_nbytes
        + pred_nbytes
    )
    if expected_body_len != len(body_mv):
        raise TelemetryIntegrityError(
            f"BPT1 framing length mismatch: header sections sum to {expected_body_len} B, "
            f"got {len(body_mv)} B."
        )

    spdx_str = bytes(body_mv[offset : offset + spdx_len]).decode("ascii")
    offset += spdx_len
    verify_bioprocess_license(
        spdx_str,
        commercial_only=commercial_only,
        source_id=CODE_TO_DATASET_KIND[ds_code],
    )

    frame_bids = np.frombuffer(body_mv[offset : offset + bids_nbytes], dtype="<i4").astype(
        np.int64, copy=True
    )
    offset += bids_nbytes

    frame_time = np.frombuffer(body_mv[offset : offset + time_nbytes], dtype="<f4").astype(
        np.float32, copy=True
    )
    offset += time_nbytes

    scales = np.frombuffer(body_mv[offset : offset + scale_nbytes], dtype="<f4").astype(
        np.float32, copy=True
    )
    offset += scale_nbytes

    q_frames = (
        np.frombuffer(body_mv[offset : offset + payload_nbytes], dtype=np.int8)
        .copy()
        .reshape(int(n_frames), int(n_features))
    )
    offset += payload_nbytes

    qmodel: QuantizedModel | None = None
    if flags & _FLAG_HAS_LFT1_MODEL:
        if lft1_nbytes == 0:
            raise TelemetryIntegrityError("BPT1 header sets HAS_LFT1_MODEL with lft1_nbytes=0.")
        qmodel = from_binary_buffer(body_mv[offset : offset + lft1_nbytes])
        offset += lft1_nbytes
    elif lft1_nbytes != 0:
        raise TelemetryIntegrityError("Unexpected non-zero lft1_nbytes without HAS_LFT1_MODEL flag.")

    preds: np.ndarray | None = None
    if flags & _FLAG_HAS_PREDICTIONS:
        if pred_nbytes == 0 or (pred_nbytes % (int(n_frames) * 4)) != 0:
            raise TelemetryIntegrityError(f"Invalid pred_nbytes={pred_nbytes} for n_frames={n_frames}.")
        k_out = pred_nbytes // (int(n_frames) * 4)
        preds = (
            np.frombuffer(body_mv[offset : offset + pred_nbytes], dtype="<f4")
            .astype(np.float32, copy=True)
            .reshape(int(n_frames), k_out)
        )
        offset += pred_nbytes
    elif pred_nbytes != 0:
        raise TelemetryIntegrityError("Unexpected non-zero pred_nbytes without HAS_PREDICTIONS flag.")

    deq_frames = (q_frames.astype(np.float32) * scales.reshape(-1, 1)).astype(np.float32)
    norm_hex = "" if norm_sha_bytes == (b"\x00" * 32) else norm_sha_bytes.hex()

    return BioprocessTelemetryPacket(
        dataset_kind=CODE_TO_DATASET_KIND[ds_code],
        regime=CODE_TO_REGIME[reg_code],
        batch_id=int(batch_id),
        spdx_license=spdx_str,
        normalizer_sha256=norm_hex,
        weight_bits=int(w_bits),
        act_bits=int(act_bits),
        frame_batch_ids=frame_bids,
        frame_time_h=frame_time,
        quantized_frames_int8=q_frames,
        frame_scales=scales,
        dequantized_frames=deq_frames,
        qmodel=qmodel,
        predictions=preds,
        crc32=int(expected_crc),
        packet_bytes=total,
    )


# ============================================================================
# End-to-End Bioprocess Soft-Sensor / Drift Pipeline Runners & CLI
# ============================================================================


def _fit_diagonal_ood_detector(Z_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit training-only robust median + MAD/std scale for zero-leakage OOD fault scoring."""
    z64 = np.asarray(Z_train, dtype=np.float64)
    med = np.median(z64, axis=0)
    mad = 1.4826 * np.median(np.abs(z64 - med[None, :]), axis=0)
    fallback = np.std(z64, axis=0)
    scale = np.where(mad > 1e-6, mad, np.where(fallback > 1e-6, fallback, 1.0))
    return med, scale


def _score_diagonal_ood(Z: np.ndarray, med: np.ndarray, scale: np.ndarray) -> np.ndarray:
    z64 = np.asarray(Z, dtype=np.float64)
    return np.mean(np.abs(z64 - med[None, :]) / scale[None, :], axis=1).astype(np.float32)


def run_indpensim_pipeline(
    dataset: IndPenSimLogDataset,
    *,
    protocol: IndPenSimSplitProtocol = "normal_vs_fault",
    scaler_kind: ConditionerScalerKind = "robust_iqr",
    sg_window_length: int = 11,
    sg_polyorder: int = 3,
    sg_derivs: Sequence[int] = (0, 1),
    max_spectral_bins: int | None = 64,
    hidden_sizes: tuple[int, ...] = (32, 16),
    weight_bits: int = 4,
    commercial_only: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Execute Stage 1 -> Stage 2 -> Stage 3 end-to-end on an `IndPenSimLogDataset`."""
    verify_bioprocess_license(
        dataset.spdx_license,
        commercial_only=commercial_only,
        source_id=dataset.source_id,
    )
    split = split_indpensim_batches(dataset, protocol=protocol)
    tr_bundle = dataset.stack_batches(split.train_batches)
    va_bundle = dataset.stack_batches(split.val_batches) if split.val_batches else tr_bundle
    te_bundle = dataset.stack_batches(split.test_batches)

    conditioner = BioprocessSetpointConditioner(
        scaler_kind=scaler_kind,
        fit_on_train_only=True,
        sg_window_length=sg_window_length,
        sg_polyorder=sg_polyorder,
        sg_derivs=sg_derivs,
        max_spectral_bins=max_spectral_bins,
    )
    Z_tr = conditioner.fit_transform(
        tr_bundle["X_process"],
        tr_bundle["X_raman"] if tr_bundle["X_raman"].shape[1] > 0 else None,
    )
    norm_sha_before_test = conditioner.state_sha256()

    Z_va = conditioner.transform(
        va_bundle["X_process"],
        va_bundle["X_raman"] if va_bundle["X_raman"].shape[1] > 0 else None,
    )
    Z_te = conditioner.transform(
        te_bundle["X_process"],
        te_bundle["X_raman"] if te_bundle["X_raman"].shape[1] > 0 else None,
    )
    if conditioner.state_sha256() != norm_sha_before_test:  # pragma: no cover
        raise AssertionError("Train normalizer digest mutated during val/test transform!")

    reg = MLPRegressor(
        hidden_layer_sizes=hidden_sizes,
        max_iter=160,
        random_state=seed,
    )
    reg_diag = fit_sklearn_mlp(reg, Z_tr, tr_bundle["y_penicillin"])
    fp32_layers = get_layers(reg)

    q_w8a8 = quantize_model(
        fp32_layers,
        bits=8,
        per_channel=True,
        mode="symmetric",
        X_cal=Z_va,
        calibrate_static_act_clips=True,
    )
    q_w4a8 = quantize_model(
        fp32_layers,
        bits=4,
        per_channel=True,
        mode="symmetric",
        clip_search="activation_mse",
        X_cal=Z_va,
        calibrate_static_act_clips=True,
    )
    active_qmodel = q_w4a8 if weight_bits == 4 else q_w8a8

    ood_med, ood_scale = _fit_diagonal_ood_detector(Z_tr)
    va_ood = _score_diagonal_ood(Z_va, ood_med, ood_scale)
    te_ood = _score_diagonal_ood(Z_te, ood_med, ood_scale)
    ood_thresh = float(np.percentile(va_ood, 95.0))

    te_regime = split.test_batches[0].regime if len(split.test_batches) == 1 else "fault_injected"
    packet_bytes = pack_bioprocess_telemetry_packet(
        Z_te,
        dataset_kind="indpensim",
        regime=te_regime,
        batch_id=int(split.test_batches[0].batch_id) if len(split.test_batches) == 1 else -1,
        spdx_license=dataset.spdx_license,
        normalizer_sha256=norm_sha_before_test,
        frame_batch_ids=te_bundle["batch_ids"],
        frame_time_h=te_bundle["time_h"],
        qmodel=active_qmodel,
        commercial_only=commercial_only,
    )
    decoded = unpack_bioprocess_telemetry_packet(packet_bytes, commercial_only=commercial_only)

    fp32_va_pred = forward(fp32_layers, Z_va).reshape(-1)
    w4a8_va_pred = forward_int8(q_w4a8, Z_va).reshape(-1)
    w8a8_va_pred = forward_int8(q_w8a8, Z_va).reshape(-1)
    va_rmse_fp32 = float(np.sqrt(np.mean(np.square(fp32_va_pred - va_bundle["y_penicillin"]))))
    va_rmse_w4a8 = float(np.sqrt(np.mean(np.square(w4a8_va_pred - va_bundle["y_penicillin"]))))
    va_rmse_w8a8 = float(np.sqrt(np.mean(np.square(w8a8_va_pred - va_bundle["y_penicillin"]))))

    return {
        "dataset_kind": "indpensim",
        "source_id": dataset.source_id,
        "spdx_license": dataset.spdx_license,
        "protocol": protocol,
        "scaler_kind": scaler_kind,
        "normalizer_sha256": norm_sha_before_test,
        "splits": {
            "train_batches": list(split.train_batch_ids),
            "val_batches": list(split.val_batch_ids),
            "test_batches": list(split.test_batch_ids),
            "train_rows": int(Z_tr.shape[0]),
            "val_rows": int(Z_va.shape[0]),
            "test_rows": int(Z_te.shape[0]),
            "conditioned_features": int(Z_tr.shape[1]),
        },
        "soft_sensor": {
            "params": n_params(fp32_layers),
            "fp32_bytes": fp32_bytes(fp32_layers),
            "w8a8_bytes": q_w8a8.nbytes,
            "w4a8_bytes": q_w4a8.nbytes,
            "lft1_w4a8_bytes": compute_binary_header_bytes(len(q_w4a8.layers)) + q_w4a8.nbytes,
            "val_rmse_fp32": round(va_rmse_fp32, 5),
            "val_rmse_w8a8": round(va_rmse_w8a8, 5),
            "val_rmse_w4a8": round(va_rmse_w4a8, 5),
            "training": reg_diag.to_dict(),
        },
        "ood_fault_detection": {
            "val_95pct_threshold": round(ood_thresh, 5),
            "val_mean_score": round(float(np.mean(va_ood)), 5),
            "test_mean_score": round(float(np.mean(te_ood)), 5),
            "test_flagged_fraction": round(float(np.mean(te_ood > ood_thresh)), 4),
        },
        "telemetry_packet": {
            "packet_bytes": decoded.packet_bytes,
            "crc32_hex": f"0x{decoded.crc32:08X}",
            "weight_bits": decoded.weight_bits,
            "act_bits": decoded.act_bits,
            "frame_recon_rmse": round(
                float(np.sqrt(np.mean(np.square(decoded.dequantized_frames - Z_te)))), 6
            ),
        },
        "_packet_bytes": packet_bytes,
    }


def run_uci_gas_drift_pipeline(
    dataset: UCIGasDriftDataset,
    *,
    train_batches: Sequence[int] = (1, 2, 3, 4, 5, 6),
    val_batches: Sequence[int] = (7, 8),
    test_batches: Sequence[int] = (9, 10),
    scaler_kind: ConditionerScalerKind = "robust_iqr",
    include_sg_snv: bool = True,
    hidden_sizes: tuple[int, ...] = (64, 32),
    weight_bits: int = 4,
    commercial_only: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Execute Stage 1 -> Stage 2 -> Stage 3 end-to-end on `UCIGasDriftDataset`."""
    verify_bioprocess_license(
        dataset.spdx_license,
        commercial_only=commercial_only,
        source_id=dataset.source_id,
    )
    split = split_uci_gas_chronological(
        dataset,
        train_batches=train_batches,
        val_batches=val_batches,
        test_batches=test_batches,
    )

    # Signed log1p dynamic-range compression on wide MOX resistance ratios prior to SG-SNV / IQR
    tr_spec = np.sign(split.X_train) * np.log1p(np.abs(split.X_train)) if include_sg_snv else None
    va_spec = (
        np.sign(split.X_val) * np.log1p(np.abs(split.X_val))
        if (include_sg_snv and split.X_val.shape[0] > 0)
        else None
    )
    te_spec = np.sign(split.X_test) * np.log1p(np.abs(split.X_test)) if include_sg_snv else None

    conditioner = BioprocessSetpointConditioner(
        scaler_kind=scaler_kind,
        fit_on_train_only=True,
        sg_window_length=9,
        sg_polyorder=2,
        sg_derivs=(0, 1),
        max_spectral_bins=32,
    )
    Z_tr = conditioner.fit_transform(split.X_train, tr_spec)
    norm_sha = conditioner.state_sha256()
    Z_va = (
        conditioner.transform(split.X_val, va_spec)
        if split.X_val.shape[0] > 0
        else Z_tr
    )
    y_va = split.y_val if split.X_val.shape[0] > 0 else split.y_train
    Z_te = conditioner.transform(split.X_test, te_spec)

    clf = MLPClassifier(hidden_layer_sizes=hidden_sizes, max_iter=180, random_state=seed)
    clf_diag = fit_sklearn_mlp(clf, Z_tr, split.y_train)
    fp32_layers = get_layers(clf)

    q_w8a8 = quantize_model(
        fp32_layers,
        bits=8,
        per_channel=True,
        mode="symmetric",
        X_cal=Z_va,
        calibrate_static_act_clips=True,
    )
    q_w4a8 = quantize_model(
        fp32_layers,
        bits=4,
        per_channel=True,
        mode="symmetric",
        clip_search="activation_mse",
        X_cal=Z_va,
        calibrate_static_act_clips=True,
    )
    active_qmodel = q_w4a8 if weight_bits == 4 else q_w8a8

    packet_bytes = pack_bioprocess_telemetry_packet(
        Z_te,
        dataset_kind="uci_gas_sensor_drift",
        regime="chronological_drift",
        batch_id=int(split.test_batches[0]),
        spdx_license=dataset.spdx_license,
        normalizer_sha256=norm_sha,
        frame_batch_ids=split.batch_ids_test,
        qmodel=active_qmodel,
        commercial_only=commercial_only,
    )
    decoded = unpack_bioprocess_telemetry_packet(packet_bytes, commercial_only=commercial_only)

    va_fp32_acc = float((forward(fp32_layers, Z_va).argmax(axis=1) == y_va).mean())
    te_fp32_preds = forward(fp32_layers, Z_te).argmax(axis=1)
    te_w8a8_preds = forward_int8(q_w8a8, Z_te).argmax(axis=1)
    te_w4a8_preds = forward_int8(q_w4a8, Z_te).argmax(axis=1)

    return {
        "dataset_kind": "uci_gas_sensor_drift",
        "source_id": dataset.source_id,
        "spdx_license": dataset.spdx_license,
        "scaler_kind": scaler_kind,
        "normalizer_sha256": norm_sha,
        "splits": {
            "train_batches": list(split.train_batches),
            "val_batches": list(split.val_batches),
            "test_batches": list(split.test_batches),
            "train_rows": int(Z_tr.shape[0]),
            "val_rows": int(split.X_val.shape[0]),
            "test_rows": int(Z_te.shape[0]),
            "conditioned_features": int(Z_tr.shape[1]),
        },
        "classifier": {
            "params": n_params(fp32_layers),
            "fp32_bytes": fp32_bytes(fp32_layers),
            "w8a8_bytes": q_w8a8.nbytes,
            "w4a8_bytes": q_w4a8.nbytes,
            "val_acc_fp32": round(va_fp32_acc, 4),
            "test_drift_acc_fp32": round(float((te_fp32_preds == split.y_test).mean()), 4),
            "test_drift_acc_w8a8": round(float((te_w8a8_preds == split.y_test).mean()), 4),
            "test_drift_acc_w4a8": round(float((te_w4a8_preds == split.y_test).mean()), 4),
            "w4a8_agreement_with_fp32": round(float((te_w4a8_preds == te_fp32_preds).mean()), 4),
            "training": clf_diag.to_dict(),
        },
        "telemetry_packet": {
            "packet_bytes": decoded.packet_bytes,
            "crc32_hex": f"0x{decoded.crc32:08X}",
            "weight_bits": decoded.weight_bits,
            "act_bits": decoded.act_bits,
            "frame_recon_rmse": round(
                float(np.sqrt(np.mean(np.square(decoded.dequantized_frames - Z_te)))), 6
            ),
        },
        "_packet_bytes": packet_bytes,
    }


def generate_synthetic_indpensim_csv_text(
    *,
    batch_ids: Sequence[int] = (1, 12, 35, 48, 65, 78, 92, 97),
    rows_per_batch: int = 24,
    n_raman_channels: int = 32,
    warmup_zero_rows: int = 3,
    seed: int = 0,
) -> str:
    """Generate a realistic multi-regime IndPenSim V3 CSV string for deterministic smoke/unit tests."""
    rng = np.random.default_rng(seed)
    wavenumbers = [str(1800 - 15 * i) for i in range(n_raman_channels)]
    headers = [
        "Time (h)",
        "Sugar feed rate(Fs:L/h)",
        "Aeration rate(Fg:L/h)",
        "Agitator power(Pw:kW)",
        "pH(pH:pH)",
        "Temperature(T:K)",
        "Dissolved oxygen concentration(DO2:mg/L)",
        "Vessel Volume(V:L)",
        "PAA flow(Fpaa:PAA flow (L/h))",
        "Offline PAA concentration(PAA_offline:PAA (g L^{-1}))",
        "Offline Penicillin concentration(P_offline:P(g L^{-1}))",
        "Fault reference(Fault_ref:Fault ref)",
        "1- No Raman spec",
        *wavenumbers,
    ]
    grid = np.linspace(0.0, 1.0, n_raman_channels, dtype=np.float64)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)

    for b_id in batch_ids:
        is_fault = b_id >= 91
        reg_shift = 0.0 if b_id <= 30 else (0.15 if b_id <= 60 else 0.28)
        for step in range(rows_per_batch):
            t_h = round(0.2 * (step + 1), 2)
            progress = step / max(1, rows_per_batch - 1)
            fs = 45.0 + 35.0 * progress + 6.0 * reg_shift + rng.normal(0.0, 1.2)
            fg = 60.0 + 15.0 * progress + rng.normal(0.0, 0.8)
            pw = 29.5 + 3.0 * progress + rng.normal(0.0, 0.4)
            ph = 6.50 + rng.normal(0.0, 0.02)
            temp_k = 298.15 + rng.normal(0.0, 0.08)
            do2 = 12.5 - 3.5 * progress + rng.normal(0.0, 0.25)
            vol = 58000.0 + 24000.0 * progress + rng.normal(0.0, 60.0)
            fpaa = 4.0 + 2.5 * progress + rng.normal(0.0, 0.15)

            fault_flag = 0
            if is_fault and step >= rows_per_batch // 3:
                fault_flag = 1
                # Inject realistic pH/substrate runaway fault spike in fault batches 91-100
                fs += 280.0
                ph += 1.85
                do2 = max(0.2, do2 - 9.5)

            pen_true = 28.0 * (progress**1.3) * (0.45 if fault_flag else 1.0)
            paa_true = 1.2 + 0.6 * np.sin(3.0 * progress)
            # Sparse offline lab draws every 4 steps (plus initial draw at step 0)
            pen_cell = f"{pen_true:.4f}" if (step % 4 == 0) else ""
            paa_cell = f"{paa_true:.4f}" if (step % 4 == 0) else ""

            is_warmup_or_drop = (step < warmup_zero_rows) or (step == warmup_zero_rows + 4)
            if is_warmup_or_drop:
                no_raman = 1
                raman_vals = np.zeros(n_raman_channels, dtype=np.float64)
            else:
                no_raman = 0
                scatter = rng.uniform(0.8, 1.6)
                baseline = 120.0 + 25.0 * grid
                pen_band = pen_true * 3.2 * np.exp(-0.5 * ((grid - 0.38) / 0.07) ** 2)
                sub_band = (fs * 0.4) * np.exp(-0.5 * ((grid - 0.72) / 0.09) ** 2)
                raman_vals = scatter * (baseline + pen_band + sub_band) + rng.normal(
                    0.0, 0.5, size=n_raman_channels
                )

            # Prepend explicit batch reset via Time (h) when batch_ids follow 1..N, or encode batch via header?
            # Note: Time (h) resets on every batch iteration; to preserve exact arbitrary batch_ids (e.g. 92),
            # we include Time (h) here and add Batch_ID column when non-consecutive IDs are requested!
            writer.writerow(
                [
                    f"{t_h:.2f}",
                    f"{fs:.4f}",
                    f"{fg:.4f}",
                    f"{pw:.4f}",
                    f"{ph:.4f}",
                    f"{temp_k:.4f}",
                    f"{do2:.4f}",
                    f"{vol:.2f}",
                    f"{fpaa:.4f}",
                    paa_cell,
                    pen_cell,
                    str(fault_flag),
                    str(no_raman),
                    *[f"{v:.4f}" for v in raman_vals],
                ]
            )
    # If batch_ids are non-consecutive (e.g. 1, 12, 35, ..., 92), attach explicit Batch_ID column cleanly
    if list(batch_ids) != list(range(1, len(batch_ids) + 1)):
        lines = buf.getvalue().splitlines()
        out_buf = io.StringIO()
        w2 = csv.writer(out_buf, lineterminator="\n")
        r_in = csv.reader(io.StringIO("\n".join(lines)))
        hdr0 = next(r_in)
        w2.writerow(["Batch_ID", *hdr0])
        for b_idx, b_id in enumerate(batch_ids):
            for _ in range(rows_per_batch):
                w2.writerow([str(b_id), *next(r_in)])
        return out_buf.getvalue()
    return buf.getvalue()


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lab_feet.bioprocess_log_pipeline",
        description="Bioprocess fermentation & chemical sensor-drift Stage 1-3 L0 edge pipeline.",
    )
    parser.add_argument(
        "--list-sources",
        action="store_true",
        help="List registered bioprocess & sensor-drift sources with SPDX licenses and DOIs.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run deterministic offline smoke pipeline on IndPenSim + UCI Gas Drift fixtures.",
    )
    parser.add_argument("--indpensim-csv", default=None, help="Path to IndPenSim CSV log.")
    parser.add_argument("--indpensim-json", default=None, help="Path to IndPenSim JSON/JSONL log.")
    parser.add_argument(
        "--uci-gas-path",
        default=None,
        help="Path to UCI Gas Sensor Drift .zip or directory of batch1.dat..batch10.dat.",
    )
    parser.add_argument(
        "--protocol",
        choices=["normal_vs_fault", "regime_ablation"],
        default="normal_vs_fault",
        help="Stage 1 IndPenSim batch split protocol.",
    )
    parser.add_argument(
        "--scaler",
        choices=["robust_iqr", "zscore", "signed_log1p_zscore"],
        default="robust_iqr",
        help="Stage 2 training-split-only process conditioner scaler.",
    )
    parser.add_argument(
        "--bits",
        type=int,
        choices=[4, 8],
        default=4,
        help="Stage 3 weight quantization bit-width (4 -> W4A8, 8 -> W8A8).",
    )
    parser.add_argument(
        "--inspect-packet",
        default=None,
        help="Verify IEEE 802.3 CRC-32 and inspect an existing .bpt1 binary telemetry packet.",
    )
    parser.add_argument(
        "--export-packet",
        default=None,
        help="Optional output path to write the Stage 3 .bpt1 binary telemetry packet.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional output path for JSON pipeline report.",
    )
    parser.add_argument(
        "--allow-non-commercial",
        action="store_true",
        help="Relax commercial-only SPDX license gate.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print report as JSON to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_cli_parser().parse_args(argv)
    commercial_only = not args.allow_non_commercial

    if args.list_sources:
        payload = [s.to_dict() for s in BIOPROCESS_SOURCES.values()]
        if args.json:
            print(json.dumps({"sources": payload}, indent=2))
        else:
            for s in payload:
                print(
                    f"{s['source_id']:<24} {s['spdx_license']:<12} doi={s['doi']}  {s['title']}"
                )
        return 0

    if args.inspect_packet:
        pkt_path = Path(args.inspect_packet)
        decoded = unpack_bioprocess_telemetry_packet(
            pkt_path.read_bytes(),
            commercial_only=commercial_only,
        )
        summary = {
            "path": str(pkt_path),
            "packet_bytes": decoded.packet_bytes,
            "crc32_hex": f"0x{decoded.crc32:08X}",
            "dataset_kind": decoded.dataset_kind,
            "regime": decoded.regime,
            "batch_id": decoded.batch_id,
            "spdx_license": decoded.spdx_license,
            "normalizer_sha256": decoded.normalizer_sha256,
            "weight_bits": decoded.weight_bits,
            "act_bits": decoded.act_bits,
            "n_frames": int(decoded.quantized_frames_int8.shape[0]),
            "n_features": int(decoded.quantized_frames_int8.shape[1]),
            "has_embedded_lft1_model": decoded.qmodel is not None,
        }
        print(json.dumps(summary, indent=2))
        return 0

    reports: dict[str, Any] = {}
    exported_blob: bytes | None = None

    if args.indpensim_csv:
        ds_ind = parse_indpensim_csv(args.indpensim_csv, commercial_only=commercial_only)
        rep = run_indpensim_pipeline(
            ds_ind,
            protocol=args.protocol,  # type: ignore[arg-type]
            scaler_kind=args.scaler,  # type: ignore[arg-type]
            weight_bits=args.bits,
            commercial_only=commercial_only,
        )
        exported_blob = rep.pop("_packet_bytes")
        reports["indpensim"] = rep

    if args.indpensim_json:
        ds_json = parse_indpensim_json(args.indpensim_json, commercial_only=commercial_only)
        rep = run_indpensim_pipeline(
            ds_json,
            protocol=args.protocol,  # type: ignore[arg-type]
            scaler_kind=args.scaler,  # type: ignore[arg-type]
            weight_bits=args.bits,
            commercial_only=commercial_only,
        )
        exported_blob = rep.pop("_packet_bytes")
        reports["indpensim_json"] = rep

    if args.uci_gas_path:
        ds_gas = load_uci_gas_sensor_drift(args.uci_gas_path, commercial_only=commercial_only)
        rep_gas = run_uci_gas_drift_pipeline(
            ds_gas,
            scaler_kind=args.scaler,  # type: ignore[arg-type]
            weight_bits=args.bits,
            commercial_only=commercial_only,
        )
        exported_blob = rep_gas.pop("_packet_bytes")
        reports["uci_gas_sensor_drift"] = rep_gas

    if args.smoke or not reports:
        csv_text = generate_synthetic_indpensim_csv_text(seed=0)
        ds_smoke = parse_indpensim_csv(io.StringIO(csv_text), commercial_only=commercial_only)
        rep_smoke = run_indpensim_pipeline(
            ds_smoke,
            protocol=args.protocol,  # type: ignore[arg-type]
            scaler_kind=args.scaler,  # type: ignore[arg-type]
            weight_bits=args.bits,
            commercial_only=commercial_only,
        )
        exported_blob = rep_smoke.pop("_packet_bytes")
        reports["indpensim_smoke"] = rep_smoke

    if args.export_packet and exported_blob is not None:
        out_pkt = Path(args.export_packet)
        out_pkt.parent.mkdir(parents=True, exist_ok=True)
        out_pkt.write_bytes(exported_blob)
        reports["exported_packet_path"] = str(out_pkt)

    if args.json_out:
        out_json = Path(args.json_out)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        for key, val in reports.items():
            if not isinstance(val, dict):
                continue
            pkt = val["telemetry_packet"]
            sp = val["splits"]
            print(
                f"[{key}] license={val['spdx_license']} scaler={val['scaler_kind']} "
                f"tr={sp['train_rows']}/val={sp['val_rows']}/te={sp['test_rows']} "
                f"packet={pkt['packet_bytes']} B crc32={pkt['crc32_hex']} "
                f"bits=W{pkt['weight_bits']}A{pkt['act_bits']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
