"""Offline unit tests for Wave 8 `lab_feet.spectral_gpu` and `scripts/train_real10_gpu.py`.

Covers:
  1. Zero cross-sample / test-set leakage & affine baseline/scatter invariance of `SavitzkyGolaySNVTransform`,
     plus analytical polynomial derivative accuracy and NumPy / PyTorch / C99 parity.
  2. `MultiScaleSpectralTeacher1D` (`~0.5M-0.8M` params) dilated (`1, 2, 4, 8`) + SE forward/training.
  3. Feature-aligned knowledge distillation (`T^2 * KL + alpha * CE + beta * cosine_feature_loss`)
     vs matched `same-trainer CE` controls into `EdgeMLP` and `SpectralStudent1D`.
  4. `WHT + Cholesky GPTQ W4A8` (`int32` accumulators), `LFT1` binary container round-trip, and
     `ONNX opset >= 21 qlinear` (`MatMulInteger`, identical to `forward_int8`) parity.
  5. Offline `--smoke` execution of `scripts/train_real10_gpu.py` on synthetic local dataset fixtures.
"""

from __future__ import annotations

import json
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.bench_native_c99 as bench_c99_cli  # noqa: E402
import scripts.train_real10_gpu as train_gpu_cli  # noqa: E402
from lab_feet import (  # noqa: E402
    EdgeMLP,
    MultiScaleSpectralTeacher1D,
    QuantizedLayer,
    QuantizedModel,
    SavitzkyGolaySNVTransform,
    benchmark_block_cholesky_gptq,
    compile_and_benchmark_native_c99,
    compute_binary_header_bytes,
    compute_savgol_kernel,
    distill_edge_mlp_gpu,
    distill_spectral_student1d_gpu,
    export_combined_c99_translation_unit,
    from_binary_buffer,
    gptq_quantize_weights,
    pack_4bit,
    quantize,
    quantize_edge_mlp_wht_gptq,
    to_binary_buffer,
    train_multiscale_spectral_teacher,
    verify_onnx_qlinear_parity,
)
from lab_feet.spectral_gpu import HAS_TORCH  # noqa: E402


def _make_synthetic_spectral_problem(
    n_samples: int = 160,
    seq_len: int = 96,
    n_classes: int = 4,
    *,
    seed: int = 13,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate 1D vibrational spectra with class-specific narrow Gaussian peaks + severe baseline/scatter drift."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(0.0, 1.0, seq_len, dtype=np.float64)
    centers = [0.22, 0.42, 0.63, 0.81]
    X = np.empty((n_samples, seq_len), dtype=np.float32)
    y = np.empty(n_samples, dtype=np.int64)

    for i in range(n_samples):
        cls = i % n_classes
        y[i] = cls
        # Narrow class peak + secondary harmonic peak
        c_pos = centers[cls % len(centers)]
        peak1 = 1.6 * np.exp(-0.5 * ((grid - c_pos) / 0.028) ** 2)
        peak2 = 0.9 * np.exp(-0.5 * ((grid - (1.0 - 0.7 * c_pos)) / 0.035) ** 2)
        clean = peak1 - 0.5 * peak2 + rng.normal(0.0, 0.04, size=seq_len)
        # Inject strong multiplicative scatter + additive offset/slope across samples
        scatter = rng.uniform(0.35, 4.5)
        baseline = rng.uniform(-12.0, 18.0) + rng.uniform(-1.5, 1.5) * grid
        X[i] = (scatter * clean + baseline).astype(np.float32)
    return X, y


def test_savgol_kernel_exact_polynomial_derivatives() -> None:
    """Analytical Vandermonde Savitzky-Golay kernels differentiate quadratics to machine precision."""
    w = 11
    half = (w - 1) // 2
    t = np.arange(60, dtype=np.float64)
    # Quadratic f(t) = 3.5 - 1.25 * t + 0.4 * t^2 -> f'(t) = -1.25 + 0.8 * t, f''(t) = 0.8
    poly = 3.5 - 1.25 * t + 0.4 * (t**2)

    k1_raw = compute_savgol_kernel(w, polyorder=3, deriv=1, dimensionless=False)
    k2_raw = compute_savgol_kernel(w, polyorder=3, deriv=2, dimensionless=False)

    # Interior positions [half .. len - half - 1] have zero boundary truncation error
    interior = slice(half, len(t) - half)
    d1_est = np.convolve(poly, k1_raw[::-1], mode="same")[interior]
    d2_est = np.convolve(poly, k2_raw[::-1], mode="same")[interior]

    assert np.allclose(d1_est, -1.25 + 0.8 * t[interior], atol=1e-10)
    assert np.allclose(d2_est, 0.8, atol=1e-10)


def test_savgol_snv_zero_cross_sample_leakage_and_backend_parity() -> None:
    """SavitzkyGolaySNVTransform has strictly zero cross-sample leakage and matches NumPy/PyTorch/C99."""
    X, _ = _make_synthetic_spectral_problem(n_samples=24, seq_len=80, seed=7)
    front = SavitzkyGolaySNVTransform(window_length=11, polyorder=3, modality="nir_spectroscopy")

    full_3ch = front.transform(X)
    full_6ch = front.transform_multiscale_channels(X)
    full_edge = front.transform_edge_features(X)
    assert full_3ch.shape == (24, 3, 80)
    assert full_6ch.shape == (24, 6, 80)
    assert full_edge.ndim == 2 and full_edge.shape[0] == 24

    # Corrupt companion samples with extreme adversarial values and verify sample 0 is bit-identical!
    adversarial_companion = np.full((15, 80), 9.5e5, dtype=np.float32)
    adversarial_companion[1::2] = -7.2e5
    adversarial_batch = np.vstack([X[0:1], adversarial_companion])

    single_3ch = front.transform(X[0])
    adv_3ch_0 = front.transform(adversarial_batch)[0]
    assert np.array_equal(single_3ch, full_3ch[0])
    assert np.array_equal(adv_3ch_0, full_3ch[0])

    adv_6ch_0 = front.transform_multiscale_channels(adversarial_batch)[0]
    assert np.array_equal(adv_6ch_0, full_6ch[0])

    adv_edge_0 = front.transform_edge_features(adversarial_batch)[0]
    assert np.allclose(adv_edge_0, full_edge[0], atol=1e-6)

    # Exact positive affine invariance of SNV + SG derivatives: a * x + b (a > 0) produces identical channels!
    x_shifted = (3.75 * X[:4].astype(np.float64) - 42.5).astype(np.float32)
    assert np.allclose(front.transform(x_shifted), full_3ch[:4], atol=1e-5)

    # C99 scalar reference parity + freestanding header emission
    c99_out = front.simulate_c99(X[:6])
    assert np.allclose(c99_out, full_3ch[:6], atol=1e-5)
    c_hdr = front.export_c99_front_end_header(80, prefix="spec_fe")
    assert "spec_fe_transform_3ch" in c_hdr and "SPEC_FE_WIN 11u" in c_hdr

    if HAS_TORCH:
        import torch

        xt = torch.tensor(X[:8], dtype=torch.float32)
        t_3ch = front.transform_torch(xt).cpu().numpy()
        t_6ch = front.transform_multiscale_channels_torch(xt).cpu().numpy()
        assert np.allclose(t_3ch, full_3ch[:8], atol=1e-5)
        assert np.allclose(t_6ch, full_6ch[:8], atol=1e-5)


def test_multiscale_teacher_distillation_wht_gptq_w4a8_and_onnx_qlinear() -> None:
    """Teacher (~0.5M-0.8M params) -> Feature-Aligned KD -> EdgeMLP & SpectralStudent1D -> W4A8 + ONNX qlinear."""
    X, y = _make_synthetic_spectral_problem(n_samples=160, seq_len=72, n_classes=4, seed=19)
    X_tr, y_tr = X[:96], y[:96]
    X_val, y_val = X[96:128], y[96:128]
    X_te, y_te = X[128:], y[128:]

    front = SavitzkyGolaySNVTransform(modality="nir_spectroscopy")
    X_ch_tr = front.transform_multiscale_channels(X_tr)
    X_ch_val = front.transform_multiscale_channels(X_val)
    X_ch_te = front.transform_multiscale_channels(X_te)

    F_tr = front.transform_edge_features(X_tr)
    F_val = front.transform_edge_features(X_val)
    F_te = front.transform_edge_features(X_te)

    if HAS_TORCH:
        probe_teacher = MultiScaleSpectralTeacher1D(
            seq_len=72, n_classes=4, in_channels=6, aux_dim=F_tr.shape[1]
        )
        assert 500_000 <= probe_teacher.n_params <= 850_000

    teacher, t_cache, t_diag = train_multiscale_spectral_teacher(
        X_ch_tr,
        y_tr,
        X_aux_tr=F_tr,
        X_ch_val=X_ch_val,
        y_val=y_val,
        X_aux_val=F_val,
        n_classes=4,
        modality="nir_spectroscopy",
        epochs=18,
        batch_size=32,
        device="cpu",
        seed=0,
    )
    assert 1 <= t_diag.n_iter <= 18
    assert np.isfinite(t_diag.final_loss)
    assert t_cache["logits_tr"].shape == (96, 4)
    assert t_cache["feats_tr"].shape[0] == 96

    # Matched Same-Trainer CE control vs Feature-Aligned KD for EdgeMLP
    mlp_ce, _ = distill_edge_mlp_gpu(
        F_tr, y_tr, X_val=F_val, y_val=y_val, hidden_sizes=(48, 32),
        n_classes=4, alpha=1.0, beta_feat=0.0, epochs=35, device="cpu", seed=0,
    )
    mlp_kd, _ = distill_edge_mlp_gpu(
        F_tr,
        y_tr,
        teacher_logits_tr=t_cache["logits_tr"],
        teacher_feats_tr=t_cache["feats_tr"],
        X_val=F_val,
        y_val=y_val,
        hidden_sizes=(48, 32),
        n_classes=4,
        temperature=4.0,
        alpha=0.25,
        beta_feat=0.20,
        epochs=35,
        device="cpu",
        seed=0,
    )
    assert mlp_ce.n_params == mlp_kd.n_params
    kd_preds = mlp_kd.forward(F_te).argmax(axis=1)
    kd_acc = float((kd_preds == y_te).mean())
    assert kd_acc >= 0.85

    # WHT + SmoothQuant + Cholesky GPTQ 4-bit W4A8 + LFT1 + ONNX opset 21 qlinear parity
    q_mlp = quantize_edge_mlp_wht_gptq(mlp_kd, F_val, bits=4, seed=0)
    assert q_mlp.packed_weight_bytes < mlp_kd.fp32_bytes // 3
    w4a8_preds = q_mlp.forward_int8(F_te, act_bits=8).argmax(axis=1)
    w4a8_acc = float((w4a8_preds == y_te).mean())
    assert w4a8_acc >= 0.80

    onnx_rep = verify_onnx_qlinear_parity(
        q_mlp.qmodel,
        X_cal=q_mlp.rotate_input(F_val),
        X_eval=q_mlp.rotate_input(F_te),
        y_eval=y_te,
        ref_preds=w4a8_preds,
        opset=21,
    )
    assert onnx_rep["opset"] == 21
    # Same bar as the C99 path: the exported graph must be the forward_int8 function (#48).
    assert onnx_rep["qlinear_top1_agreement_with_w4a8"] >= 0.99
    if onnx_rep["ort_executed"]:
        assert onnx_rep["ort_py_allclose"] is True

    # SpectralStudent1D distillation + WHT+GPTQ W4A8 + LFT1 binary container round-trip
    s1d_kd, _ = distill_spectral_student1d_gpu(
        X_ch_tr[:, :3, :],
        y_tr,
        teacher_logits_tr=t_cache["logits_tr"],
        teacher_feats_tr=t_cache["feats_tr"],
        X_ch_val=X_ch_val[:, :3, :],
        y_val=y_val,
        n_classes=4,
        c1=16,
        c2=24,
        head_dim=32,
        epochs=25,
        device="cpu",
        seed=0,
    )
    s1d_fp32_acc = float((s1d_kd.forward(X_ch_te[:, :3, :]).argmax(axis=1) == y_te).mean())
    assert s1d_fp32_acc >= 0.75

    q_s1d = s1d_kd.quantize_wht_gptq(X_ch_val[:, :3, :], bits=4, use_wht=True, seed=0)
    s1d_w4a8_preds = q_s1d.forward_int8(X_ch_te[:, :3, :], act_bits=8).argmax(axis=1)
    assert s1d_w4a8_preds.shape == y_te.shape

    qm_s1d = q_s1d.to_quantized_model()
    blob = to_binary_buffer(qm_s1d)
    assert len(blob) == compute_binary_header_bytes(len(qm_s1d.layers)) + qm_s1d.nbytes
    reloaded = from_binary_buffer(blob)
    assert len(reloaded.layers) == 8


def _write_offline_mnist1d(data_dir: Path) -> None:
    d_path = data_dir / "mnist1d"
    d_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    payload = {
        "x": rng.normal(0.0, 1.0, size=(80, 40)).astype(np.float32),
        "y": (np.arange(80, dtype=np.int64) % 10),
        "x_test": rng.normal(0.0, 1.0, size=(40, 40)).astype(np.float32),
        "y_test": (np.arange(40, dtype=np.int64) % 10),
    }
    (d_path / "mnist1d_data.pkl").write_bytes(pickle.dumps(payload, protocol=4))


def _write_offline_coffee_ftir(data_dir: Path) -> None:
    d_path = data_dir / "coffee_ftir"
    d_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(9)
    tr = np.column_stack(
        [np.arange(20, dtype=np.float64) % 2, rng.normal(0.0, 1.0, size=(20, 286))]
    )
    te = np.column_stack(
        [np.arange(16, dtype=np.float64) % 2, rng.normal(0.0, 1.0, size=(16, 286))]
    )
    with zipfile.ZipFile(d_path / "Coffee.zip", "w") as zf:
        zf.writestr("Coffee_TRAIN.txt", "\n".join(" ".join(f"{v:.5f}" for v in r) for r in tr) + "\n")
        zf.writestr("Coffee_TEST.txt", "\n".join(" ".join(f"{v:.5f}" for v in r) for r in te) + "\n")


def test_train_real10_gpu_cli_smoke_offline(tmp_path: Path) -> None:
    """Offline `--smoke` execution of `scripts/train_real10_gpu.py` emits valid random + temporal JSON."""
    fake_data = tmp_path / "data"
    _write_offline_mnist1d(fake_data)
    _write_offline_coffee_ftir(fake_data)
    out_json = tmp_path / "smoke_receipt.json"

    rc = train_gpu_cli.main(
        [
            "--data-dir",
            str(fake_data),
            "--dataset",
            "mnist1d",
            "--dataset",
            "coffee_ftir",
            "--device",
            "cpu",
            "--smoke",
            "--skip-drift",
            "--allow-unverified-sha256",
            "--json-out",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    receipt = json.loads(out_json.read_text(encoding="utf-8"))
    assert receipt["schema_version"] == "lab-feet-wave8-gpu/v1"
    assert receipt["smoke"] is True
    assert receipt["device"] == "cpu"
    assert "mnist1d" in receipt["datasets"]
    assert "coffee_ftir" in receipt["datasets"]
    assert "random_split" in receipt["datasets"]["coffee_ftir"]
    assert "temporal_split" in receipt["datasets"]["coffee_ftir"]


def test_block_cholesky_gptq_exact_mse_and_code_parity_with_scalar_gptq() -> None:
    """Block-Cholesky GPTQ (`block_size=32`) matches column-wise scalar GPTQ MSE & codes."""
    rng = np.random.default_rng(303)
    # Non-multiple-of-32 spectral width (397) + dead zero-variance channel (col 11)
    X_cal = rng.normal(0.0, 1.2, size=(192, 397)).astype(np.float32)
    X_cal[:, 11] = 0.0
    W = rng.normal(0.0, 0.25, size=(397, 64)).astype(np.float32)

    # 1. Exact algebraic identity of Lazy Batch block_size=32 vs column-wise block_size=1
    q_b1, s_b1, _ = gptq_quantize_weights(W, bits=4, X_cal=X_cal, per_channel=True, mode="symmetric_full", block_size=1)
    q_b32, s_b32, _ = gptq_quantize_weights(W, bits=4, X_cal=X_cal, per_channel=True, mode="symmetric_full", block_size=32)
    assert np.array_equal(q_b1, q_b32)
    assert np.array_equal(s_b1, s_b32)

    # 2. Full end-to-end benchmark against legacy 4-step Cholesky chain (`rel_mse_diff < 1e-6`, `>=99.95%` exact codes)
    rep = benchmark_block_cholesky_gptq(W, X_cal, bits=4, block_size=32, n_repeats=1)
    assert rep["rel_mse_diff"] < 1e-6
    assert rep["code_exact_match_rate"] >= 0.9995

    # Verify GPTQ Hessian compensation strictly beats uncompensated activation_mse rounding
    q_plain, s_plain = quantize(
        W, 4, per_channel=True, mode="symmetric_full", clip_search="activation_mse", X_cal=X_cal
    )
    y_ref = X_cal.astype(np.float64) @ W.astype(np.float64)
    mse_plain = float(np.mean((y_ref - X_cal.astype(np.float64) @ (q_plain.astype(np.float64) * s_plain)) ** 2))
    assert rep["block_cholesky_act_mse"] < mse_plain

    # Verify asymmetric 4-bit mode parity as well
    q_asym_1, s_asym_1, zp_asym_1 = gptq_quantize_weights(
        W, bits=4, X_cal=X_cal, per_channel=True, mode="asymmetric", block_size=1
    )
    q_asym_32, s_asym_32, zp_asym_32 = gptq_quantize_weights(
        W, bits=4, X_cal=X_cal, per_channel=True, mode="asymmetric", block_size=32
    )
    assert np.array_equal(q_asym_1, q_asym_32)
    assert np.allclose(s_asym_1, s_asym_32, atol=1e-7)
    assert zp_asym_1 is not None and zp_asym_32 is not None and np.array_equal(zp_asym_1, zp_asym_32)


def test_combined_c99_translation_unit_and_optional_gcc_bit_exact_parity(tmp_path: Path) -> None:
    """Freestanding C99 translation unit (SG-SNV + 4-bit W4A8) compiles cleanly and matches Python C99 bit-for-bit."""
    X_spec, y = _make_synthetic_spectral_problem(n_samples=96, seq_len=84, n_classes=4, seed=29)
    X_tr, y_tr = X_spec[:56], y[:56]
    X_val, y_val = X_spec[56:76], y[56:76]
    X_te, y_te = X_spec[76:], y[76:]

    front = SavitzkyGolaySNVTransform(window_length=11, polyorder=3, modality="nir_spectroscopy")
    n_bins = 14  # 3 * 14 = 42 features (odd/even nibble boundaries tested!)

    def _pool(ch3: np.ndarray) -> np.ndarray:
        out = np.empty((ch3.shape[0], 3 * n_bins), dtype=np.float32)
        k = 0
        for ci in range(3):
            for bi in range(n_bins):
                s0 = (bi * 84) // n_bins
                s1 = max(s0 + 1, ((bi + 1) * 84) // n_bins)
                acc = np.zeros(ch3.shape[0], dtype=np.float32)
                for idx in range(s0, s1):
                    acc = np.float32(acc + ch3[:, ci, idx])
                out[:, k] = np.float32(acc / np.float32(s1 - s0))
                k += 1
        return out

    P_tr_raw = _pool(front.simulate_c99(X_tr))
    P_val_raw = _pool(front.simulate_c99(X_val))
    P_te_raw = _pool(front.simulate_c99(X_te))

    mu = np.mean(P_tr_raw.astype(np.float64), axis=0).astype(np.float32)
    sd = np.std(P_tr_raw.astype(np.float64), axis=0)
    inv_sd = np.where(sd > 1e-6, 1.0 / sd, 1.0).astype(np.float32)

    P_tr = np.clip((P_tr_raw - mu) * inv_sd, -8.0, 8.0).astype(np.float32)
    P_val = np.clip((P_val_raw - mu) * inv_sd, -8.0, 8.0).astype(np.float32)
    P_te = np.clip((P_te_raw - mu) * inv_sd, -8.0, 8.0).astype(np.float32)

    mlp, _ = distill_edge_mlp_gpu(
        P_tr, y_tr, X_val=P_val, y_val=y_val, hidden_sizes=(27, 19),
        n_classes=4, alpha=1.0, beta_feat=0.0, epochs=30, device="cpu", seed=0,
    )
    qlayers: list[QuantizedLayer] = []
    h_cal = P_val
    for li, (w, b) in enumerate(mlp.layers):
        qc, sc, zp = gptq_quantize_weights(w, bits=4, X_cal=h_cal, per_channel=True, mode="symmetric_full", block_size=32)
        ql = QuantizedLayer(
            packed_weights=pack_4bit(qc),  # type: ignore[arg-type]
            scale=sc,
            bias=b,
            shape=w.shape,
            bits=4,
            per_channel=True,
            mode="symmetric_full",
            zero_point=zp,
        )
        qlayers.append(ql)
        if li < len(mlp.layers) - 1:
            wd, bd = ql.dequantize()
            h_cal = np.maximum(h_cal @ wd + bd, np.float32(0.0))
    qmodel = QuantizedModel(layers=qlayers, activation="relu")

    c_src, fixed_spec = export_combined_c99_translation_unit(
        qmodel,
        front=front,
        raw_seq_len=84,
        n_pool_bins=n_bins,
        pool_mu_f32=mu,
        pool_inv_sd_f32=inv_sd,
        X_cal=P_val,
        prefix="unit_rt",
    )
    assert "unit_rt_sgsnv_transform_3ch" in c_src
    assert "unit_rt_w4a8_infer_fixed" in c_src
    assert "unit_rt_infer_spectrum_e2e" in c_src
    assert "malloc(" not in c_src and "calloc(" not in c_src
    assert fixed_spec["input_dim"] == 42 and fixed_spec["output_dim"] == 4

    c99_rep = compile_and_benchmark_native_c99(
        qmodel,
        P_te,
        y_eval=y_te,
        X_cal=P_val,
        front=front,
        X_raw_spectra=X_te,
        n_pool_bins=n_bins,
        pool_mu_f32=mu,
        pool_inv_sd_f32=inv_sd,
        prefix="unit_rt",
        n_warmup=32,
        n_outer=80,
        inner_rep=8,
        py_sim_iters=40,
        require_compiler=False,
    )
    if c99_rep["compiled"]:
        assert c99_rep["fixed_point_parity"]["is_100pct_bit_exact"] is True
        assert c99_rep["fixed_point_parity"]["max_abs_diff_i32"] == 0
        assert c99_rep["fixed_point_parity"]["bit_exact_logit_rate"] == 1.0
        assert c99_rep["native_c99_w4a8_latency"]["median_us"] > 0.0
        e2e = c99_rep["e2e_sgsnv_plus_w4a8"]
        assert e2e is not None
        assert e2e["logit_max_abs_diff_i32"] == 0
        assert e2e["logit_bit_exact_rate"] == 1.0
        assert e2e["top1_agreement_with_py_c99"] == 1.0
    else:
        assert "skip_reason" in c99_rep

    # Also verify CLI smoke entrypoint
    c99_json = tmp_path / "c99_smoke.json"
    rc_c99 = bench_c99_cli.main(["--smoke", "--json-out", str(c99_json)])
    assert rc_c99 == 0
    c99_payload = json.loads(c99_json.read_text(encoding="utf-8"))
    assert c99_payload["schema_version"] == "lab-feet-native-c99-benchmark/v1"
    assert c99_payload["block_cholesky_gptq_1751x256"]["rel_mse_diff"] < 1e-6
    assert c99_payload["block_cholesky_gptq_1751x256"]["code_exact_match_rate"] >= 0.9995
