"""Comprehensive unit tests for `lab_feet.bioprocess_log_pipeline` and `scripts/fetch_bioprocess_logs.py`.

Covers:
  1. Strict CI dependency budget: zero top-level `scipy`, `pandas`, or `torch` imports in
     `src/lab_feet/bioprocess_log_pipeline.py`.
  2. Fail-closed SPDX provenance & commercial license gate (`CC-BY-4.0`, `Apache-2.0`, `MIT` vs
     `UNASSERTED` / `-NC`).
  3. IndPenSim CSV, JSON, and JSONL batch boundary detection (`Time (h)` reset + explicit/0-based
     batch IDs), 4-regime classification (`recipe_driven` 1-30, `operator_controlled` 31-60,
     `raman_apc` 61-90, `fault_injected` 91-100 / `fault_ref > 0`), and causal warm-up/dropout
     Raman handling with mathematically proven zero future lookahead.
  4. UCI Gas Sensor Array Drift (`batch1.dat`..`batch10.dat` SVMLight + `label;conc`) numeric
     chronological batch parsing and monotonic chronological drift splitting (`1-6` / `7-8` / `9-10`).
  5. Zero within-batch row leakage + strict `fit_on_train_only=True` `robust_iqr` and `zscore`
     setpoint conditioning (verifying extreme OOD fault spikes in test batches 91-100 never alter
     training median/IQR or mean/std).
  6. Pure-NumPy polynomial Vandermonde `SG-SNV` preprocessing parity + Stage 3 `W4A8`/`W8A8` `BPT1`
     telemetry packet round-trip + fail-closed IEEE 802.3 `CRC-32` bit-flip/truncation detection.
  7. CLI smoke tests (`python -m lab_feet.bioprocess_log_pipeline` and `scripts/fetch_bioprocess_logs.py`)
     plus verification against `24544536_indpensim_bench.zip` when cached locally (skipping gracefully
     in CI when absent).
"""

from __future__ import annotations

import ast
import csv
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.fetch_bioprocess_logs as fetch_bio_cli  # noqa: E402
from lab_feet import (  # noqa: E402
    DatasetIntegrityError,
    DatasetLicenseError,
    compute_savgol_kernel,
    forward_int8,
    quantize_model,
)
from lab_feet import bioprocess_log_pipeline as blp  # noqa: E402
from lab_feet.bioprocess_log_pipeline import (  # noqa: E402
    BIOPROCESS_SOURCES,
    UCI_GAS_BATCH_MONTH_SPANS,
    BioprocessSetpointConditioner,
    BioprocessSourceSpec,
    SavitzkyGolaySNVPreprocessor,
    TelemetryIntegrityError,
    causal_fill_raman_within_batch,
    classify_indpensim_regime,
    compute_ieee8023_crc32,
    compute_savgol_kernel_numpy,
    detect_indpensim_batch_ids,
    generate_synthetic_indpensim_csv_text,
    inspect_indpensim_bench_archive,
    load_uci_gas_sensor_drift,
    pack_bioprocess_telemetry_packet,
    parse_indpensim_csv,
    parse_indpensim_json,
    run_indpensim_pipeline,
    run_uci_gas_drift_pipeline,
    split_indpensim_batches,
    split_uci_gas_chronological,
    unpack_bioprocess_telemetry_packet,
    verify_bioprocess_archive_sha256,
    verify_bioprocess_license,
)

# Optional real archive for the slow integration test. Point LAB_FEET_ZENODO_CACHE_DIR at a
# directory containing the Zenodo download; the test is skipped when the file is absent.
CACHED_INDPENSIM_BENCH_ZIP = (
    Path(os.environ.get("LAB_FEET_ZENODO_CACHE_DIR", "data/zenodo_cache")) / "24544536_indpensim_bench.zip"
)


def _write_synthetic_uci_gas_zip(
    path: Path,
    *,
    n_batches: int = 10,
    samples_per_class: int = 5,
    seed: int = 41,
) -> Path:
    rng = np.random.default_rng(seed)
    n_classes = 6
    n_features = 128
    protos = rng.normal(0.0, 2.0, size=(n_classes, n_features))
    protos[:, 0::8] += np.linspace(1500.0, 4200.0, 16)[None, :]

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # Reverse order ensures batch10.dat appears before batch2.dat in zip central directory
        for b in range(n_batches, 0, -1):
            drift_gain = 1.0 + 0.06 * (b - 1)
            drift_offset = 0.25 * (b - 1)
            lines: list[str] = []
            for c in range(n_classes):
                samples = drift_gain * protos[c][None, :] + drift_offset + rng.normal(
                    0.0, 0.35, size=(samples_per_class, n_features)
                )
                for s_idx, vec in enumerate(samples):
                    # Include UCI's documented `label;concentration` format on batches >= 7
                    lbl = f"{c + 1};{50.0 + 10.0 * s_idx:.1f}" if b >= 7 else str(c + 1)
                    feats = " ".join(f"{j + 1}:{float(v):.5f}" for j, v in enumerate(vec))
                    lines.append(f"{lbl} {feats}")
            zf.writestr(f"Dataset/batch{b}.dat", "\n".join(lines) + "\n")
    return path


def test_zero_scipy_pandas_torch_imports_in_bioprocess_pipeline() -> None:
    """Enforce CI dependency budget: bioprocess_log_pipeline must never import scipy/pandas/torch."""
    mod_path = REPO_ROOT / "src" / "lab_feet" / "bioprocess_log_pipeline.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
    forbidden = {"scipy", "pandas", "torch", "spectral_gpu"}
    imported_roots: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    assert imported_roots.isdisjoint(forbidden), f"Forbidden imports detected: {imported_roots & forbidden}"


def test_provenance_and_spdx_license_gate_fail_closed() -> None:
    """Verify commercial-safe SPDX allowlist and fail-closed rejection of UNASSERTED / -NC."""
    for src_id in ("indpensim_mendeley", "indpensim_bench", "penicillium_zenodo", "uci_gas_sensor_drift"):
        spec = BIOPROCESS_SOURCES[src_id]
        assert verify_bioprocess_license(spec, commercial_only=True) in {
            "CC-BY-4.0",
            "Apache-2.0",
            "MIT",
        }

    for bad_lic in ("UNASSERTED", "NOASSERTION", "UNKNOWN", "", "PROPRIETARY"):
        with pytest.raises(DatasetLicenseError):
            verify_bioprocess_license(bad_lic, commercial_only=True)
        with pytest.raises(DatasetLicenseError):
            verify_bioprocess_license(bad_lic, commercial_only=False)

    nc_spec = BioprocessSourceSpec(
        source_id="nc_fermentation_log",
        doi="10.0000/nc",
        url="https://example.org/nc",
        spdx_license="CC-BY-NC-4.0",
        commercial_use_ok=False,
        title="Non-commercial log",
        modality="bioprocess",
    )
    with pytest.raises(DatasetLicenseError):
        verify_bioprocess_license(nc_spec, commercial_only=True)
    assert verify_bioprocess_license(nc_spec, commercial_only=False) == "CC-BY-NC-4.0"

    contradictory = BioprocessSourceSpec(
        source_id="contradictory_nc",
        doi="10.0000/bad",
        url="https://example.org/bad",
        spdx_license="CC-BY-NC-SA-4.0",
        commercial_use_ok=True,
        title="Contradictory metadata",
        modality="bioprocess",
    )
    with pytest.raises(DatasetLicenseError):
        verify_bioprocess_license(contradictory, commercial_only=False)


def test_indpensim_time_reset_regimes_json_and_causal_raman_no_lookahead(tmp_path: Path) -> None:
    """Test Time (h) batch detection, 4 control regimes, JSON/JSONL parity, and strict Raman causality."""
    # 1. Pure Time (h) reset detection without explicit Batch_ID column
    t_series = [0.2, 0.4, 0.6, 0.2, 0.4, 0.2, 0.4, 0.6]
    detected = detect_indpensim_batch_ids(t_series)
    assert detected.tolist() == [1, 1, 1, 2, 2, 3, 3, 3]

    # 0-based explicit `_batch_id` (0..99) normalizes cleanly to 1-based canonical IDs (1..100)
    norm_0based = detect_indpensim_batch_ids([0.2, 0.4, 0.2, 0.4], explicit_batch_ids=[0, 0, 90, 90])
    assert norm_0based.tolist() == [1, 1, 91, 91]

    # 2. Canonical regime boundaries across batches 1-100 + fault_ref override
    assert classify_indpensim_regime(1) == "recipe_driven"
    assert classify_indpensim_regime(30) == "recipe_driven"
    assert classify_indpensim_regime(31) == "operator_controlled"
    assert classify_indpensim_regime(60) == "operator_controlled"
    assert classify_indpensim_regime(61) == "raman_apc"
    assert classify_indpensim_regime(90) == "raman_apc"
    assert classify_indpensim_regime(91) == "fault_injected"
    assert classify_indpensim_regime(100) == "fault_injected"
    assert classify_indpensim_regime(25, fault_ref_max=1.0) == "fault_injected"

    # 3. Parse multi-regime CSV with warm-up zero-Raman rows
    batch_ids = (5, 22, 35, 52, 68, 84, 91, 98)
    csv_text = generate_synthetic_indpensim_csv_text(
        batch_ids=batch_ids,
        rows_per_batch=16,
        n_raman_channels=20,
        warmup_zero_rows=3,
        seed=7,
    )
    csv_file = tmp_path / "indpensim_sample.csv"
    csv_file.write_text(csv_text, encoding="utf-8")
    ds_csv = parse_indpensim_csv(csv_file)

    assert ds_csv.batch_ids == batch_ids
    regimes_by_id = {b.batch_id: b.regime for b in ds_csv.batches}
    assert regimes_by_id == {
        5: "recipe_driven",
        22: "recipe_driven",
        35: "operator_controlled",
        52: "operator_controlled",
        68: "raman_apc",
        84: "raman_apc",
        91: "fault_injected",
        98: "fault_injected",
    }

    # Verify JSON and JSONL parsers produce matching batch trajectories
    json_payload = {
        "spdx_license": "CC-BY-4.0",
        "batches": [
            {
                "batch_id": b.batch_id,
                "rows": [
                    {
                        "Time (h)": float(b.time_h[i]),
                        "Fs": float(b.X_process[i, 0]),
                        "Fg": float(b.X_process[i, 1]),
                        "Pw": float(b.X_process[i, 2]),
                        "pH": float(b.X_process[i, 3]),
                        "T": float(b.X_process[i, 4]),
                        "DO2": float(b.X_process[i, 5]),
                        "V": float(b.X_process[i, 6]),
                        "Fpaa": float(b.X_process[i, 7]),
                        "P_offline": (
                            None
                            if np.isnan(b.penicillin_offline_sparse[i])
                            else float(b.penicillin_offline_sparse[i])
                        ),
                        "Fault_ref": int(b.fault_ref[i]),
                        "raman_spectrum": b.X_raman[i].tolist(),
                    }
                    for i in range(b.n_rows)
                ],
            }
            for b in ds_csv.batches[:4]
        ],
    }
    json_file = tmp_path / "indpensim_sample.json"
    json_file.write_text(json.dumps(json_payload), encoding="utf-8")
    ds_json = parse_indpensim_json(json_file)
    assert ds_json.batch_ids == (5, 22, 35, 52)
    assert np.allclose(ds_json.batches[0].X_process, ds_csv.batches[0].X_process, atol=1e-5)

    # 4. Strict causal warm-up & dropout Raman proof (ZERO future lookahead & ZERO cross-batch leak)
    rng = np.random.default_rng(19)
    raw_raman = rng.uniform(50.0, 150.0, size=(12, 16))
    raw_raman[:3] = 0.0  # Initial 3 warm-up rows with zero Raman signal
    raw_raman[7] = 0.0  # Mid-batch probe dropout at t=7

    filled_full, warmup_mask, ffill_mask = causal_fill_raman_within_batch(raw_raman)
    assert warmup_mask.tolist() == [True, True, True] + [False] * 9
    assert ffill_mask.tolist() == [True, True, True, False, False, False, False, True, False, False, False, False]
    assert np.all(filled_full[:3] == 0.0)
    assert np.allclose(filled_full[7], raw_raman[6].astype(np.float32))

    # Adversarial future corruption: overwrite all rows >= k with +9.5e6 and verify prefix [:k] is bit-exact!
    for prefix_k in range(1, 12):
        corrupted = raw_raman.copy()
        corrupted[prefix_k:] = 9.5e6
        filled_corrupted, _, _ = causal_fill_raman_within_batch(corrupted)
        assert np.array_equal(filled_corrupted[:prefix_k], filled_full[:prefix_k]), (
            f"Future Raman lookahead detected at prefix_k={prefix_k}!"
        )

    # Verify batch 2 warm-up rows at t=0..2 NEVER inherit the final Raman spectrum of batch 1!
    assert np.all(ds_csv.batches[1].X_raman[:3] == 0.0)


def test_uci_gas_svmlight_chronological_parsing_and_split_guards(tmp_path: Path) -> None:
    """Test SVMLight batch1..batch10 parsing (zip & dir) and strict chronological split ordering."""
    zip_path = _write_synthetic_uci_gas_zip(tmp_path / "gas_drift.zip", n_batches=10, samples_per_class=4)
    ds = load_uci_gas_sensor_drift(zip_path)

    assert ds.distinct_batches == (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
    assert ds.X.shape == (10 * 6 * 4, 128)
    assert set(ds.y.tolist()) == {0, 1, 2, 3, 4, 5}
    assert ds.month_spans[1] == (1, 2)
    assert ds.month_spans[10] == (36, 36)
    assert UCI_GAS_BATCH_MONTH_SPANS[6] == (17, 20)
    # Batches 7..10 carried `;concentration` labels
    assert np.all(np.isfinite(ds.concentrations_ppm[ds.batch_ids >= 7]))

    # Directory loading parity
    extract_dir = tmp_path / "extracted_gas"
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    ds_dir = load_uci_gas_sensor_drift(extract_dir)
    assert np.array_equal(ds_dir.X, ds.X)
    assert np.array_equal(ds_dir.batch_ids, ds.batch_ids)

    # Chronological split: early (1-6), middle (7-8), late drift (9-10)
    split = split_uci_gas_chronological(ds)
    assert split.train_batches == (1, 2, 3, 4, 5, 6)
    assert split.val_batches == (7, 8)
    assert split.test_batches == (9, 10)
    assert int(np.max(split.batch_ids_train)) < int(np.min(split.batch_ids_val))
    assert int(np.max(split.batch_ids_val)) < int(np.min(split.batch_ids_test))
    # Verify exact chronological monotonicity within each split (zero random row shuffling!)
    assert np.all(np.diff(split.batch_ids_train) >= 0)
    assert np.all(np.diff(split.batch_ids_val) >= 0)
    assert np.all(np.diff(split.batch_ids_test) >= 0)

    # Reject reverse/overlapping non-chronological batch leakage
    with pytest.raises(ValueError, match="Chronological violation"):
        split_uci_gas_chronological(ds, train_batches=(1, 2, 8), val_batches=(6, 7), test_batches=(9, 10))
    with pytest.raises(ValueError, match="Overlapping batch IDs"):
        split_uci_gas_chronological(ds, train_batches=(1, 2, 6), val_batches=(6, 7), test_batches=(9, 10))


def test_zero_within_batch_leakage_and_fit_on_train_only_conditioning() -> None:
    """Verify whole-batch split integrity and strict fit_on_train_only IQR & zscore invariance."""
    csv_text = generate_synthetic_indpensim_csv_text(
        batch_ids=(1, 10, 20, 35, 50, 65, 80, 92, 99),
        rows_per_batch=20,
        n_raman_channels=24,
        seed=3,
    )
    ds = parse_indpensim_csv(io.StringIO(csv_text))

    for proto in ("normal_vs_fault", "regime_ablation"):
        sp = split_indpensim_batches(ds, protocol=proto)  # type: ignore[arg-type]
        s_tr = set(sp.train_batch_ids)
        s_va = set(sp.val_batch_ids)
        s_te = set(sp.test_batch_ids)
        assert s_tr.isdisjoint(s_va)
        assert s_tr.isdisjoint(s_te)
        assert s_va.isdisjoint(s_te)
        assert (s_tr | s_va | s_te) == set(ds.batch_ids)
        if proto == "normal_vs_fault":
            assert s_te == {92, 99}
        else:
            assert s_tr | s_va == {1, 10, 20}
            assert s_te == {35, 50, 65, 80, 92, 99}

    sp_norm = split_indpensim_batches(ds, protocol="normal_vs_fault")
    tr_data = ds.stack_batches(sp_norm.train_batches)
    te_data = ds.stack_batches(sp_norm.test_batches)

    for scaler_kind in ("robust_iqr", "zscore"):
        cond = BioprocessSetpointConditioner(
            scaler_kind=scaler_kind,  # type: ignore[arg-type]
            fit_on_train_only=True,
            sg_window_length=9,
            sg_polyorder=2,
        )
        # Calling transform() before fit() MUST fail closed
        with pytest.raises(RuntimeError, match="fit on training split before calling transform"):
            cond.transform(tr_data["X_process"], tr_data["X_raman"])

        # Fitting on val/test split_name MUST fail closed
        with pytest.raises(ValueError, match="fit_on_train_only=True"):
            cond.fit(te_data["X_process"], te_data["X_raman"], split_name="test")

        z_tr = cond.fit_transform(tr_data["X_process"], tr_data["X_raman"])
        assert z_tr.shape[0] == tr_data["X_process"].shape[0]
        assert np.all(np.isfinite(z_tr))

        # Re-fitting an already-fitted conditioner MUST fail closed
        with pytest.raises(RuntimeError, match="already fitted"):
            cond.fit(te_data["X_process"], te_data["X_raman"], split_name="train")

        center_before = cond.process_center_
        scale_before = cond.process_scale_
        sha_before = cond.state_sha256()

        # Verify exact training median/IQR or mean/std match numpy reference on X_process_train ONLY
        if scaler_kind == "robust_iqr":
            expected_med = np.median(tr_data["X_process"].astype(np.float64), axis=0)
            expected_iqr = np.percentile(tr_data["X_process"].astype(np.float64), 75.0, axis=0) - np.percentile(
                tr_data["X_process"].astype(np.float64), 25.0, axis=0
            )
            assert np.allclose(center_before, expected_med, atol=1e-12)
            assert np.allclose(scale_before, expected_iqr, atol=1e-12)
        else:
            expected_mu = np.mean(tr_data["X_process"].astype(np.float64), axis=0)
            expected_sd = np.std(tr_data["X_process"].astype(np.float64), axis=0)
            assert np.allclose(center_before, expected_mu, atol=1e-12)
            assert np.allclose(scale_before, expected_sd, atol=1e-12)

        # Inject catastrophic +1e7 OOD spikes in fault batches 92 & 99 and verify zero train-scaler mutation!
        spiked_proc = te_data["X_process"].copy()
        spiked_proc[:] = 1.0e7
        spiked_ram = te_data["X_raman"].copy()
        spiked_ram[:, ::2] = 5.0e6
        z_te_spiked = cond.transform(spiked_proc, spiked_ram)
        assert np.all(np.isfinite(z_te_spiked))
        assert np.array_equal(cond.process_center_, center_before)
        assert np.array_equal(cond.process_scale_, scale_before)
        assert cond.state_sha256() == sha_before


def test_pure_numpy_savgol_snv_and_w4a8_crc32_telemetry_packet() -> None:
    """Test pure-NumPy SG-SNV parity, W4A8/W8A8 BPT1 packet round-trip, and fail-closed CRC-32."""
    # 1. Pure-NumPy Vandermonde Savitzky-Golay exact polynomial reproduction & spectral_gpu parity
    t = np.arange(50, dtype=np.float64)
    cubic = 4.0 - 1.5 * t + 0.35 * (t**2) - 0.02 * (t**3)
    k0 = compute_savgol_kernel_numpy(11, polyorder=3, deriv=0, dimensionless=False)
    k1 = compute_savgol_kernel_numpy(11, polyorder=3, deriv=1, dimensionless=True)
    k2 = compute_savgol_kernel_numpy(11, polyorder=3, deriv=2, dimensionless=True)

    assert np.isclose(np.sum(k0), 1.0, atol=1e-14)
    interior = slice(5, 45)
    smoothed = np.convolve(cubic, k0[::-1], mode="same")[interior]
    assert np.allclose(smoothed, cubic[interior], atol=1e-10)
    assert np.allclose(k1, compute_savgol_kernel(11, polyorder=3, deriv=1, dimensionless=True), atol=1e-13)
    assert np.allclose(k2, compute_savgol_kernel(11, polyorder=3, deriv=2, dimensionless=True), atol=1e-13)

    # Positive affine invariance & zero cross-sample leakage on SavitzkyGolaySNVPreprocessor
    rng = np.random.default_rng(29)
    spectra = rng.normal(100.0, 12.0, size=(10, 40)).astype(np.float32)
    sg_snv = SavitzkyGolaySNVPreprocessor(window_length=9, polyorder=3, derivs=(0, 1, 2))
    feats_a = sg_snv.transform(spectra)
    feats_aff = sg_snv.transform((2.75 * spectra.astype(np.float64) + 310.0).astype(np.float32))
    assert np.allclose(feats_a, feats_aff, atol=1e-5)
    assert np.array_equal(sg_snv.transform(spectra[0]), feats_a[0])

    # 2. Stage 3 W4A8 & W8A8 BPT1 packet round-trip + CRC-32 bit-flip rejection
    frames = rng.normal(0.0, 1.4, size=(18, 25)).astype(np.float32)
    w1 = rng.normal(0.0, 0.4, size=(25, 16)).astype(np.float32)
    b1 = rng.normal(0.0, 0.1, size=(16,)).astype(np.float32)
    w2 = rng.normal(0.0, 0.4, size=(16, 3)).astype(np.float32)
    b2 = np.zeros(3, dtype=np.float32)
    norm_sha = "ab" * 32

    for bits in (4, 8):
        qm = quantize_model([(w1, b1), (w2, b2)], bits=bits, per_channel=True, X_cal=frames)
        blob = pack_bioprocess_telemetry_packet(
            frames,
            dataset_kind="indpensim",
            regime="raman_apc",
            batch_id=72,
            spdx_license="CC-BY-4.0",
            normalizer_sha256=norm_sha,
            frame_batch_ids=np.full(18, 72, dtype=np.int64),
            frame_time_h=np.linspace(0.2, 3.6, 18, dtype=np.float32),
            qmodel=qm,
        )
        pkt = unpack_bioprocess_telemetry_packet(blob)
        assert pkt.dataset_kind == "indpensim"
        assert pkt.regime == "raman_apc"
        assert pkt.batch_id == 72
        assert pkt.weight_bits == bits
        assert pkt.act_bits == 8
        assert pkt.normalizer_sha256 == norm_sha
        assert pkt.crc32 == compute_ieee8023_crc32(blob[:-4])
        assert pkt.qmodel is not None and pkt.qmodel.layers[0].bits == bits
        assert pkt.predictions is not None
        expected_preds = forward_int8(qm, frames, act_bits=8)
        assert np.allclose(pkt.predictions, expected_preds, atol=1e-6)
        recon_rmse = float(np.sqrt(np.mean(np.square(pkt.dequantized_frames - frames))))
        assert recon_rmse < 0.05

        # Flip single bits across header, metadata, int8 frames, LFT1 payload, and CRC trailer -> fail-closed!
        for byte_pos in (0, 5, 24, len(blob) // 2, len(blob) - 12, len(blob) - 1):
            tampered = bytearray(blob)
            tampered[byte_pos] ^= 0x01
            with pytest.raises(TelemetryIntegrityError, match="CRC-32"):
                unpack_bioprocess_telemetry_packet(bytes(tampered))

        # Truncation & appended byte rejection
        with pytest.raises(TelemetryIntegrityError):
            unpack_bioprocess_telemetry_packet(blob[:-3])
        with pytest.raises(TelemetryIntegrityError):
            unpack_bioprocess_telemetry_packet(blob + b"\x00")


def test_end_to_end_cli_and_fetch_bioprocess_logs_script(tmp_path: Path) -> None:
    """Smoke test `python -m lab_feet.bioprocess_log_pipeline` and `scripts/fetch_bioprocess_logs.py`."""
    pkt_out = tmp_path / "telemetry_w4a8.bpt1"
    json_out = tmp_path / "pipeline_report.json"

    rc = blp.main(
        [
            "--smoke",
            "--protocol",
            "normal_vs_fault",
            "--scaler",
            "robust_iqr",
            "--bits",
            "4",
            "--export-packet",
            str(pkt_out),
            "--json-out",
            str(json_out),
        ]
    )
    assert rc == 0
    assert pkt_out.is_file() and pkt_out.stat().st_size > 86
    rep = json.loads(json_out.read_text(encoding="utf-8"))
    assert rep["indpensim_smoke"]["telemetry_packet"]["weight_bits"] == 4

    # Subprocess CLI execution test (`python -m lab_feet.bioprocess_log_pipeline --inspect-packet`)
    env = dict(**{k: v for k, v in subprocess.os.environ.items()}, PYTHONPATH=str(REPO_ROOT / "src"))
    proc = subprocess.run(
        [sys.executable, "-m", "lab_feet.bioprocess_log_pipeline", "--inspect-packet", str(pkt_out)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    inspected = json.loads(proc.stdout)
    assert inspected["weight_bits"] == 4
    assert inspected["has_embedded_lft1_model"] is True

    # Test UCI Gas pipeline + fetch_bioprocess_logs manifest generation into tmp_path
    uci_zip = _write_synthetic_uci_gas_zip(tmp_path / "uci_fixture.zip", n_batches=10, samples_per_class=4)
    out_manifest_dir = tmp_path / "bioprocess_logs"
    rc_fetch = fetch_bio_cli.main(
        [
            "--output-dir",
            str(out_manifest_dir),
            "--uci-gas-zip",
            str(uci_zip),
            "--allow-unverified-sha256",
            "--smoke-pipeline",
            "--json",
        ]
    )
    assert rc_fetch == 0
    manifest_file = out_manifest_dir / "manifest.json"
    assert manifest_file.is_file()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["uci_gas_sensor_drift"]["present"] is True
    assert manifest["uci_gas_sensor_drift"]["n_samples"] == 240
    assert "uci_gas_sensor_drift_smoke" in manifest["smoke_pipeline"]

    # Tampered SHA-256 must fail closed when allow_unverified_sha256=False
    with pytest.raises(DatasetIntegrityError):
        verify_bioprocess_archive_sha256(
            BIOPROCESS_SOURCES["indpensim_bench"],
            uci_zip,
            allow_unverified_sha256=False,
        )


def test_cached_indpensim_bench_archive_metadata_if_present() -> None:
    """Verify pinned SHA-256 and schema conventions on `24544536_indpensim_bench.zip` when cached."""
    if not CACHED_INDPENSIM_BENCH_ZIP.is_file():
        pytest.skip(f"External Zenodo cache not present in this environment: {CACHED_INDPENSIM_BENCH_ZIP}")

    meta = inspect_indpensim_bench_archive(CACHED_INDPENSIM_BENCH_ZIP, commercial_only=True)
    assert meta["sha256"] == "9acc1f3f4e03232e8b72214ae9b0e526d4392b3db119afc649ca461468734e03"
    assert meta["spdx_license"] == "Apache-2.0"
    assert meta["dataset_py_verified"] is True
    assert meta["matched_process_23_cols"] == 23
    assert meta["n_yaml_configs"] >= 20
    assert len(meta["regime_ablation_configs"]) >= 4


def test_runtime_execution_with_pandas_torch_and_scipy_signal_blocked() -> None:
    """Prove bioprocess_log_pipeline imports and executes with pandas, torch, and scipy.signal absent."""
    code = (
        "import sys, io\n"
        "class _BlockFinder:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[0] in ('pandas', 'torch') or fullname.startswith('scipy.signal'):\n"
        "            raise ModuleNotFoundError(f'Blocked {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockFinder())\n"
        "from lab_feet.bioprocess_log_pipeline import (\n"
        "    generate_synthetic_indpensim_csv_text,\n"
        "    parse_indpensim_csv,\n"
        "    run_indpensim_pipeline,\n"
        ")\n"
        "ds = parse_indpensim_csv(io.StringIO(generate_synthetic_indpensim_csv_text(rows_per_batch=12)))\n"
        "rep = run_indpensim_pipeline(ds, hidden_sizes=(16,))\n"
        "assert rep['telemetry_packet']['weight_bits'] == 4\n"
        "assert 'pandas' not in sys.modules\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'scipy.signal' not in sys.modules\n"
    )
    env = dict(**{k: v for k, v in subprocess.os.environ.items()}, PYTHONPATH=str(REPO_ROOT / "src"))
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0


def test_jsonl_parsing_sparse_offline_causal_ffill_and_packet_license_gate(tmp_path: Path) -> None:
    """Test .jsonl IndPenSim parsing, causal offline PAA/penicillin carry-forward, and packet license gate."""
    rows = [
        {
            "batch_id": 12,
            "Time (h)": 0.2 * (t + 1),
            "Fs": 50.0 + t,
            "Fg": 62.0,
            "Pw": 30.0,
            "pH": 6.5,
            "T": 298.15,
            "DO2": 11.2,
            "V": 60000.0,
            "P_offline": (2.5 if t == 0 else (9.0 if t == 3 else None)),
            "PAA_offline": (1.1 if t == 0 else (3.4 if t == 3 else None)),
            "Fault_ref": 0,
            "raman_spectrum": [0.0] * 8 if t < 2 else [10.0 + i + t for i in range(8)],
        }
        for t in range(5)
    ]
    jsonl_path = tmp_path / "batch12.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    ds = parse_indpensim_json(jsonl_path)
    assert ds.n_batches == 1
    b = ds.batches[0]
    assert b.batch_id == 12
    assert b.regime == "recipe_driven"
    # Steps 1 and 2 must hold t=0 value (2.5) causally rather than interpolating toward t=3 (9.0)!
    assert np.allclose(b.penicillin_causal, [2.5, 2.5, 2.5, 9.0, 9.0])
    assert np.allclose(b.paa_causal, [1.1, 1.1, 1.1, 3.4, 3.4])
    assert np.isnan(b.penicillin_offline_sparse[1]) and np.isnan(b.penicillin_offline_sparse[2])

    # Non-commercial license blocked on packet pack when commercial_only=True, allowed when False,
    # and blocked on unpack when commercial_only=True!
    frames = np.ones((4, 8), dtype=np.float32)
    with pytest.raises(DatasetLicenseError):
        pack_bioprocess_telemetry_packet(frames, spdx_license="CC-BY-NC-4.0", commercial_only=True)

    nc_blob = pack_bioprocess_telemetry_packet(frames, spdx_license="CC-BY-NC-4.0", commercial_only=False)
    with pytest.raises(DatasetLicenseError):
        unpack_bioprocess_telemetry_packet(nc_blob, commercial_only=True)
    nc_pkt = unpack_bioprocess_telemetry_packet(nc_blob, commercial_only=False)
    assert nc_pkt.spdx_license == "CC-BY-NC-4.0"


def test_cached_uci_gas_sensor_drift_archive_if_present() -> None:
    """Verify full 13,910-sample 10-batch UCI Gas Sensor Drift archive if cached locally."""
    uci_zip = REPO_ROOT / "data" / "uci_gas_sensor_drift" / "gas_sensor_array_drift_dataset.zip"
    if not uci_zip.is_file():
        pytest.skip(f"Local gitignored UCI Gas cache not present: {uci_zip}")

    ds = load_uci_gas_sensor_drift(uci_zip, commercial_only=True, verify_pinned_sha256=True)
    assert ds.raw_sha256 == "91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4"
    assert ds.X.shape == (13910, 128)
    assert ds.distinct_batches == (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
    split = split_uci_gas_chronological(ds)
    assert split.train_batches == (1, 2, 3, 4, 5, 6)
    assert split.val_batches == (7, 8)
    assert split.test_batches == (9, 10)

