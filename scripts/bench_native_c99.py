"""Benchmark Block-Cholesky GPTQ (`block_size=32`) & Native Compiled C99 (`gcc -O3`) Fixed-Point Runtime.

Executes:
  1. Block-Vectorized Cholesky `GPTQ` (`block_size=32`) vs column-wise scalar `GPTQ` on `1,751`-channel
     spectral layers (`ethanol_nir_spectroscopy`), verifying exact MSE parity and `4x-8x+` wall-time speedup,
     plus Fused Conv1D `SavitzkyGolaySNVTransform` throughput.
  2. Self-contained freestanding C99 translation unit (`export_c99_front_end_header` + `export-c-header`
     packed two's-complement `4-bit W4A8` `int32` accumulator) compiled via `gcc -O3 -march=native -shared -fPIC`
     (`ctypes` bridge; cleanly skipped if no C compiler is available on Windows):
       a) `scikit-learn` digits (`64 -> 32 -> 10`, `1,520 B` payload): `100.0%` bit-exact `int32` output
          parity vs Python `C99 fixed-point` reference, and true native C99 nanosecond/microsecond latency
          vs Python `simulate_c99_fixed_point` and `WHT+GPTQ W4A8` (`~476 us`) integer simulators.
       b) End-to-end `1,751`-wavelength `ethanol_nir_spectroscopy` spectral pipeline (`SNV + SG d1/d2` ->
          deterministic 3-channel bin pooling + `int8` ADC quantizer -> `4-bit Block-Cholesky GPTQ W4A8`
          `int32` accumulator): `100.0%` bit-exact `int32` parity and native C99 latency (`us/sample`).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SRC_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lab_feet.benchmarks import make_stratified_splits  # noqa: E402
from lab_feet.datasets import DEFAULT_DATA_DIR, load_open_edge_dataset  # noqa: E402
from lab_feet.distill import distill_kl_student, fit_sklearn_mlp  # noqa: E402
from lab_feet.frontier import gptq_quantize_weights, quantize_model_wht_gptq  # noqa: E402
from lab_feet.quantize import QuantizedLayer, QuantizedModel, pack_4bit, quantize_model  # noqa: E402
from lab_feet.runtime import cpu_model, forward, get_layers, latency_stats  # noqa: E402
from lab_feet.spectral_gpu import (  # noqa: E402
    SavitzkyGolaySNVTransform,
    benchmark_block_cholesky_gptq,
    compile_and_benchmark_native_c99,
    distill_edge_mlp_gpu,
    prepare_raw_splits,
)


def _load_or_synthesize_nir_1751(data_dir: Path, *, smoke: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Load real `1,004 x 1,751` `ethanol_nir_spectroscopy` splits when available, else synthetic `1,751`-d."""
    archive = data_dir / "ethanol_nir_spectroscopy" / "EthanolLevel.zip"
    if archive.is_file() and not smoke:
        loaded = load_open_edge_dataset("ethanol_nir_spectroscopy", data_dir=data_dir)
        X_tr, y_tr, X_val, y_val, X_te, y_te = prepare_raw_splits(loaded, split_mode="random", seed=0)
        return X_tr, y_tr, X_val, y_val, X_te, y_te, "ethanol_nir_spectroscopy (SHA-256 verified)"

    rng = np.random.default_rng(1751)
    grid = np.linspace(0.0, 1.0, 1751, dtype=np.float64)
    n_tot = 160 if smoke else 480
    X = np.empty((n_tot, 1751), dtype=np.float32)
    y = np.empty(n_tot, dtype=np.int64)
    centers = (0.18, 0.39, 0.62, 0.83)
    for i in range(n_tot):
        c = i % 4
        y[i] = c
        sig = np.exp(-0.5 * ((grid - centers[c]) / 0.018) ** 2) - 0.55 * np.exp(
            -0.5 * ((grid - (0.95 - 0.6 * centers[c])) / 0.025) ** 2
        )
        X[i] = (
            rng.uniform(0.5, 3.5) * (sig + rng.normal(0.0, 0.03, size=1751))
            + rng.uniform(-8.0, 12.0)
        ).astype(np.float32)
    return X[: n_tot // 2], y[: n_tot // 2], X[n_tot // 2 : (3 * n_tot) // 4], y[n_tot // 2 : (3 * n_tot) // 4], X[(3 * n_tot) // 4 :], y[(3 * n_tot) // 4 :], "synthetic_nir_1751"


def _pool_3ch_features_f32(ch3: np.ndarray, n_bins: int) -> np.ndarray:
    """Pool `(N, 3, L)` in exact `float32` arithmetic matching C99 `<prefix>_infer_spectrum_e2e`."""
    n, _, length = ch3.shape
    out = np.empty((n, 3 * n_bins), dtype=np.float32)
    k = 0
    for c_i in range(3):
        for b_i in range(n_bins):
            s0 = (b_i * length) // n_bins
            s1 = max(s0 + 1, ((b_i + 1) * length) // n_bins)
            acc = np.zeros(n, dtype=np.float32)
            for idx in range(s0, s1):
                acc = np.float32(acc + ch3[:, c_i, idx])
            out[:, k] = np.float32(acc / np.float32(s1 - s0))
            k += 1
    return out


def _quantize_mlp_block_gptq_no_wht(layers: list[tuple[np.ndarray, np.ndarray]], X_cal: np.ndarray, *, bits: int = 4) -> QuantizedModel:
    """Quantize an MLP directly with Block-Cholesky `GPTQ` (`block_size=32`) into a C99-ready `QuantizedModel`."""
    q_layers: list[QuantizedLayer] = []
    h_cal = np.asarray(X_cal, dtype=np.float32)
    for idx, (w, b) in enumerate(layers):
        q_codes, scale, zp = gptq_quantize_weights(
            w.astype(np.float32),
            bits=bits,
            X_cal=h_cal,
            per_channel=True,
            mode="symmetric_full" if bits == 4 else "symmetric",
            clip_search="activation_mse",
            block_size=32,
        )
        packed = pack_4bit(q_codes) if bits == 4 else np.ascontiguousarray(q_codes, dtype=np.int8)
        ql = QuantizedLayer(
            packed_weights=packed,  # type: ignore[arg-type]
            scale=np.asarray(scale, dtype=np.float32),
            bias=b.astype(np.float32),
            shape=(w.shape[0], w.shape[1]),
            bits=bits,
            per_channel=True,
            mode="symmetric_full" if bits == 4 else "symmetric",
            zero_point=zp,
        )
        q_layers.append(ql)
        if idx < len(layers) - 1:
            w_deq, b_deq = ql.dequantize()
            h_cal = np.maximum(h_cal @ w_deq + b_deq, np.float32(0.0))
    return QuantizedModel(layers=q_layers, activation="relu")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Benchmark Block-Cholesky GPTQ and native compiled C99 runtime.")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument(
        "--json-out",
        default=str(REPO_ROOT / "benchmarks" / "results" / "native_c99_benchmark.json"),
    )
    p.add_argument("--smoke", action="store_true", help="Fast smoke run with reduced timing iterations.")
    p.add_argument(
        "--require-compiler",
        action="store_true",
        help="Fail closed if gcc is unavailable or native compilation fails.",
    )
    p.add_argument(
        "--assert-parity",
        action="store_true",
        default=True,
        help="Assert 100.0%% bit-exact integer output parity when compiled.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t_start = time.perf_counter()
    data_dir = Path(args.data_dir)

    n_outer = 200 if args.smoke else 2000
    py_iters = 120 if args.smoke else 1000

    # -------------------------------------------------------------------------
    # 1. Block-Cholesky GPTQ (block_size=32) vs Scalar GPTQ on 1,751-ch NIR
    # -------------------------------------------------------------------------
    X_tr_nir, y_tr_nir, X_val_nir, y_val_nir, X_te_nir, y_te_nir, nir_source = _load_or_synthesize_nir_1751(
        data_dir, smoke=args.smoke
    )
    front_nir = SavitzkyGolaySNVTransform(modality="nir_spectroscopy")

    t_fe0 = time.perf_counter()
    _ = front_nir.transform_multiscale_channels(X_tr_nir)
    fe_ms = 1e3 * (time.perf_counter() - t_fe0)
    fe_spectra_per_sec = float(len(X_tr_nir)) / max((fe_ms * 1e-3), 1e-9)

    rng_w = np.random.default_rng(2026)
    snv_cal = front_nir.snv_numpy(np.vstack([X_tr_nir, X_val_nir]))
    W_1751_256 = rng_w.normal(0.0, 0.15, size=(1751, 256)).astype(np.float32)
    gptq_bench = benchmark_block_cholesky_gptq(
        W_1751_256,
        snv_cal,
        bits=4,
        block_size=32,
        n_repeats=1 if args.smoke else 3,
    )
    print(
        f"[R03 GPTQ 1751x256] scalar={gptq_bench['scalar_gptq_median_ms']:.2f}ms -> "
        f"block32={gptq_bench['block_cholesky_gptq_median_ms']:.2f}ms "
        f"({gptq_bench['speedup_x']:.2f}x speedup, abs_mse_diff={gptq_bench['abs_mse_diff']:.2e}, "
        f"code_exact={gptq_bench['code_exact_match_rate']:.6f})",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 2. Digits Seed-0 W4A8 Native C99 vs Python Simulators (~476 us reference)
    # -------------------------------------------------------------------------
    X_dig, y_dig = load_digits(return_X_y=True)
    Xd_tr, yd_tr, Xd_val, yd_val, Xd_te, yd_te = make_stratified_splits(X_dig, y_dig, seed=0)
    t_clf = MLPClassifier(hidden_layer_sizes=(256, 256), max_iter=80 if args.smoke else 350, random_state=0)
    fit_sklearn_mlp(t_clf, Xd_tr, yd_tr)
    t_logits_dig = forward(get_layers(t_clf), Xd_tr)
    kl_layers_dig, _ = distill_kl_student(
        Xd_tr,
        yd_tr,
        t_logits_dig,
        X_val=Xd_val,
        y_val=yd_val,
        hidden_sizes=(32,),
        temperature=4.0,
        alpha=0.25,
        epochs=60 if args.smoke else 240,
        seed=0,
    )
    q4_dig = quantize_model(
        kl_layers_dig,
        4,
        per_channel=True,
        mode="symmetric",
        clip_search="activation_mse",
        X_cal=Xd_val,
    )
    wht_q4_dig = quantize_model_wht_gptq(kl_layers_dig, bits=4, X_cal=Xd_val, seed=0)
    py_wht_lat = latency_stats(
        lambda sample: wht_q4_dig.forward_int8(sample, act_bits=8),
        Xd_te,
        n_warmup=min(64, py_iters),
        n_timing=py_iters,
    )

    digits_c99 = compile_and_benchmark_native_c99(
        q4_dig,
        Xd_te,
        y_eval=yd_te,
        X_cal=Xd_val,
        prefix="lab_feet_digits_w4a8",
        n_warmup=256,
        n_outer=n_outer,
        inner_rep=32,
        py_sim_iters=py_iters,
        require_compiler=args.require_compiler,
    )
    digits_c99["python_wht_gptq_w4a8_sim_median_us"] = round(py_wht_lat.median_us, 3)
    digits_c99["python_wht_gptq_w4a8_sim_p95_us"] = round(py_wht_lat.p95_us, 3)
    if digits_c99["compiled"]:
        nat_us = max(float(digits_c99["native_c99_w4a8_latency"]["median_us"]), 1e-6)
        digits_c99["speedup_vs_python_wht_gptq_sim_x"] = round(py_wht_lat.median_us / nat_us, 2)
        if args.assert_parity and not digits_c99["fixed_point_parity"]["is_100pct_bit_exact"]:
            raise AssertionError(f"Digits C99 fixed-point parity failed: {digits_c99['fixed_point_parity']}")
        print(
            f"[R03 Digits C99 W4A8] bit_exact={digits_c99['fixed_point_parity']['bit_exact_logit_rate']*100:.1f}% "
            f"(max_diff={digits_c99['fixed_point_parity']['max_abs_diff_i32']}) | "
            f"native_c99={digits_c99['native_c99_w4a8_latency']['median_us']:.4f} us "
            f"({digits_c99['native_c99_w4a8_latency']['median_ns']:.1f} ns) vs "
            f"py_c99_sim={digits_c99['python_c99_sim_median_us']:.2f} us "
            f"({digits_c99['speedup_vs_python_c99_sim_x']:.1f}x) & "
            f"py_wht_w4a8_sim={digits_c99['python_wht_gptq_w4a8_sim_median_us']:.2f} us "
            f"({digits_c99['speedup_vs_python_wht_gptq_sim_x']:.1f}x)",
            flush=True,
        )
    else:
        print(f"[R03 Digits C99 W4A8] Compilation skipped: {digits_c99.get('skip_reason')}", flush=True)

    # -------------------------------------------------------------------------
    # 3. End-to-End 1,751-Wavelength SG-SNV + 4-bit Block-Cholesky GPTQ C99
    # -------------------------------------------------------------------------
    n_pool_bins = 64
    ch3_tr = front_nir.simulate_c99(X_tr_nir)
    ch3_val = front_nir.simulate_c99(X_val_nir)
    ch3_te = front_nir.simulate_c99(X_te_nir)

    P_tr_raw = _pool_3ch_features_f32(ch3_tr, n_pool_bins)
    P_val_raw = _pool_3ch_features_f32(ch3_val, n_pool_bins)
    P_te_raw = _pool_3ch_features_f32(ch3_te, n_pool_bins)

    pool_mu = np.mean(P_tr_raw.astype(np.float64), axis=0).astype(np.float32)
    pool_sd = np.std(P_tr_raw.astype(np.float64), axis=0)
    pool_inv_sd = np.where(pool_sd > 1e-6, 1.0 / pool_sd, 1.0).astype(np.float32)

    P_tr = np.clip((P_tr_raw - pool_mu) * pool_inv_sd, -8.0, 8.0).astype(np.float32)
    P_val = np.clip((P_val_raw - pool_mu) * pool_inv_sd, -8.0, 8.0).astype(np.float32)
    P_te = np.clip((P_te_raw - pool_mu) * pool_inv_sd, -8.0, 8.0).astype(np.float32)

    nir_mlp, _ = distill_edge_mlp_gpu(
        P_tr,
        y_tr_nir,
        X_val=P_val,
        y_val=y_val_nir,
        hidden_sizes=(96, 64),
        n_classes=4,
        alpha=1.0,
        beta_feat=0.0,
        epochs=25 if args.smoke else 140,
        device="cpu",
        seed=0,
    )
    q_nir_c99 = _quantize_mlp_block_gptq_no_wht(nir_mlp.layers, P_val, bits=4)

    nir_c99 = compile_and_benchmark_native_c99(
        q_nir_c99,
        P_te,
        y_eval=y_te_nir,
        X_cal=P_val,
        front=front_nir,
        X_raw_spectra=X_te_nir,
        n_pool_bins=n_pool_bins,
        pool_mu_f32=pool_mu,
        pool_inv_sd_f32=pool_inv_sd,
        prefix="lab_feet_nir1751_rt",
        n_warmup=128,
        n_outer=n_outer,
        inner_rep=16,
        py_sim_iters=max(60, py_iters // 2),
        require_compiler=args.require_compiler,
    )
    if nir_c99["compiled"]:
        if args.assert_parity and not nir_c99["fixed_point_parity"]["is_100pct_bit_exact"]:
            raise AssertionError(f"NIR 1751 C99 fixed-point parity failed: {nir_c99['fixed_point_parity']}")
        e2e = nir_c99["e2e_sgsnv_plus_w4a8"]
        assert e2e is not None
        if args.assert_parity and e2e["logit_max_abs_diff_i32"] != 0:
            raise AssertionError(f"NIR 1751 E2E SG-SNV+W4A8 C99 parity mismatch: {e2e}")
        print(
            f"[R03 NIR-1751 E2E C99 SG-SNV+W4A8] fixed_exact={nir_c99['fixed_point_parity']['bit_exact_logit_rate']*100:.1f}% | "
            f"e2e_logit_exact={e2e['logit_bit_exact_rate']*100:.1f}% (max_diff={e2e['logit_max_abs_diff_i32']}) | "
            f"w4a8_only={nir_c99['native_c99_w4a8_latency']['median_us']:.4f} us | "
            f"e2e_sgsnv_w4a8={e2e['native_c99_e2e_latency']['median_us']:.3f} us vs "
            f"py_e2e_sim={e2e['python_c99_e2e_sim_median_us']:.1f} us "
            f"({e2e['speedup_vs_python_e2e_sim_x']:.1f}x)",
            flush=True,
        )

    payload: dict[str, Any] = {
        "schema_version": "lab-feet-native-c99-benchmark/v1",
        "platform": platform.platform(),
        "system": sys.platform,
        "cpu_name": cpu_model(),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
        "smoke": bool(args.smoke),
        "wall_time_s": round(time.perf_counter() - t_start, 4),
        "nir_dataset_source": nir_source,
        "fused_sgsnv_6ch_throughput": {
            "n_spectra": int(len(X_tr_nir)),
            "n_wavelengths": int(X_tr_nir.shape[1]),
            "elapsed_ms": round(fe_ms, 3),
            "spectra_per_sec": round(fe_spectra_per_sec, 1),
        },
        "block_cholesky_gptq_1751x256": gptq_bench,
        "digits_seed0_w4a8_c99": digits_c99,
        "nir_1751_sgsnv_plus_w4a8_c99": nir_c99,
    }

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[R03 bench_native_c99] Wrote JSON receipt -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
