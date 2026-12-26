"""GPU Multi-Scale Spectral Teacher, Zero-Leakage Savitzky-Golay SNV Front-End, and W4A8 KD.

Provides:
1. `SavitzkyGolaySNVTransform`:
   - Strictly per-sample Standard Normal Variate (`SNV`: zero-mean unit-std per spectrum, zero
     cross-sample or test-set leakage) paired with analytical Vandermonde Savitzky-Golay 1st and
     2nd derivative channels (`[SNV(x), d1(x), d2(x)]`) in dimensionless Taylor coordinates.
   - Multi-scale window statistics, log-magnitude SNV (invariant to multiplicative fault-severity
     gain scaling), and one-sided FFT log-power band-energy features for vibration, inertial, and
     chemical sensor arrays.
   - Deterministic cross-backend parity across NumPy, PyTorch (`CPU` / `CUDA`), and freestanding C99.
2. `MultiScaleSpectralTeacher1D` (`~0.5M-0.8M` parameters):
   - Multi-branch dilated 1D ResNet (`dilation = 1, 2, 4, 8`) with `GroupNorm`, Squeeze-and-Excitation
     (`SEBlock1D`) channel attention, global spectral/FFT summary fusion, cosine-annealed `AdamW`,
     and GPU spectral `Mixup` augmentation.
3. Feature-Aligned Knowledge Distillation (`T^2 * KL + alpha * CE + beta * cosine_feature_loss`)
   with matched `same-trainer CE` controls into compact `SpectralStudent1D` and `EdgeMLP` students,
   quantized via Walsh-Hadamard (`WHT`) + SmoothQuant folding + Cholesky `GPTQ` `4-bit W4A8`
   (`int32` accumulators), verified end-to-end with `LFT1` binary and `ONNX opset >= 21 qlinear`.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, replace
from typing import Any, Literal, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .datasets import (
    DeterministicFeatureNormalizer,
    LoadedEdgeDataset,
    majority_class_baseline,
    verify_dataset_license,
)
from .distill import TrainingDiagnostics, _log_softmax, kl_divergence_soft_targets
from .export_onnx import evaluate_quantized_graph, export_quantized_graph, export_quantized_onnx
from .frontier import (
    WHTSpec,
    _adaptive_bins_forward,
    _conv1d_im2col,
    _run_qop_int8,
    build_wht_spec,
    gptq_quantize_weights,
    rotate_linear_weights_wht,
    walsh_hadamard_rotate,
)
from .quantize import (
    QuantizedLayer,
    QuantizedModel,
    _quantize_activations_int8,
    pack_4bit,
)
from .runtime import fp32_bytes, softmax
from .serialize import compute_binary_header_bytes, from_binary_buffer, to_binary_buffer

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except Exception:  # pragma: no cover - graceful fallback on minimal memory-capped login/edge envs
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False


SPECTRAL_SHIFT_MODALITIES: frozenset[str] = frozenset(
    {
        "nir_spectroscopy",
        "raman_spectroscopy",
        "ftir_spectroscopy",
        "1d_signal",
    }
)


def _odd_clamped_window(target: int, length: int, *, min_window: int = 5) -> int:
    """Clamp Savitzky-Golay window to an odd integer in `[min_window, max_odd <= length]`."""
    if length < 3:
        raise ValueError(f"Signal length must be >= 3 for Savitzky-Golay filtering, got {length}.")
    max_odd = length if (length % 2 == 1) else (length - 1)
    max_odd = max(3, max_odd)
    eff_min = min(min_window, max_odd)
    w = max(eff_min, min(int(target), max_odd))
    if w % 2 == 0:
        w = w - 1 if w > eff_min else w + 1
    return max(3, min(w, max_odd))


def default_savgol_windows(length: int, modality: str = "spectroscopy") -> tuple[int, int]:
    """Select physically scaled `(fine_window, broad_window)` odd Savitzky-Golay widths."""
    if length <= 12:
        w = _odd_clamped_window(5, length, min_window=3)
        return w, w
    if modality in ("vibration_fault", "chemical_gas_sensor_drift", "inertial_imu"):
        w_fine = _odd_clamped_window(max(5, int(round(0.08 * length))), length, min_window=5)
        w_broad = _odd_clamped_window(max(w_fine + 4, int(round(0.18 * length))), length, min_window=5)
        return w_fine, w_broad
    w_fine = _odd_clamped_window(max(7, int(round(0.016 * length))), length, min_window=5)
    w_broad = _odd_clamped_window(max(w_fine + 6, int(round(0.036 * length))), length, min_window=7)
    return w_fine, w_broad


def compute_savgol_kernel(
    window_length: int,
    polyorder: int = 3,
    deriv: int = 1,
    *,
    dimensionless: bool = True,
) -> np.ndarray:
    """Compute exact analytical Savitzky-Golay cross-correlation kernel via Vandermonde QR/LS.

    Fits local polynomial `p(u) = sum_{k=0}^P c_k u^k` over `u = t / m in [-1, +1]` where
    `t = [-m, ..., +m]` and `window_length = 2 * m + 1`.
    Returns cross-correlation weights `k` of shape `(window_length,)` in `float64` such that:
      - When `dimensionless=True`: `sum_j k[j] * x[i - m + j] = d^d p / du^d |_{u=0} = m^d * y^{(d)}(0)`,
        keeping 1st and 2nd derivatives `O(1)` across arbitrary sampling densities without cross-sample stats.
      - When `dimensionless=False`: divides by `m^deriv` to emit unscaled `d^d y / dt^d`.
    """
    if window_length < 3 or window_length % 2 == 0:
        raise ValueError(f"window_length must be an odd integer >= 3, got {window_length}.")
    eff_poly = min(int(polyorder), window_length - 1)
    if deriv < 0 or deriv > eff_poly:
        raise ValueError(f"deriv={deriv} must lie in [0, eff_poly={eff_poly}].")

    half = (window_length - 1) // 2
    t_grid = np.arange(-half, half + 1, dtype=np.float64)
    u_grid = t_grid / float(max(1, half))
    # Vandermonde matrix V[j, k] = u_j^k, shape (W, eff_poly + 1)
    powers = np.arange(eff_poly + 1, dtype=np.float64)[None, :]
    V = np.power(u_grid[:, None], powers)
    # Least-squares pseudoinverse G = (V^T V)^-1 V^T via SVD-backed pinv
    G = np.linalg.pinv(V, rcond=1e-14)
    fact = 1.0
    for r in range(2, deriv + 1):
        fact *= float(r)
    kernel = fact * G[deriv, :]
    if not dimensionless and deriv > 0:
        kernel = kernel / (float(max(1, half)) ** deriv)
    # Enforce exact analytical zero-sum symmetry for derivatives >= 1
    if deriv >= 1:
        kernel = kernel - np.mean(kernel)
    return np.ascontiguousarray(kernel, dtype=np.float64)


def _correlate1d_replicate_numpy(x2d: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply 1D cross-correlation with exact edge-replication padding along axis=1 in float64."""
    return _fused_correlate1d_replicate_multi(x2d, (kernel,))[:, 0, :]


def _fused_correlate1d_replicate_multi(
    x2d: np.ndarray,
    kernels: Sequence[np.ndarray],
) -> np.ndarray:
    """Fused multi-kernel 1D cross-correlation `(N, M, L)` with exact edge-replication padding.

    Zero-pads narrower Savitzky-Golay kernels symmetrically to `max_w = max(k.size)` so all `M`
    derivative channels (`[d1_fine, d2_fine, d1_broad, d2_broad]`) execute in a SINGLE edge-padded
    pass (C++ OpenMP/SIMD `F.conv1d` when PyTorch is available, or L3-chunked BLAS `dgemm` in pure
    NumPy), achieving `6x-10x` speedup over sequential `sliding_window_view` + `einsum` passes while
    preserving 100% row-wise independence (`row i` depends strictly on `x2d[i]`).
    """
    n, length = x2d.shape
    m_kernels = len(kernels)
    max_w = max(int(k.size) for k in kernels)
    max_pad = (max_w - 1) // 2

    if HAS_TORCH:
        k_stack = np.zeros((m_kernels, 1, max_w), dtype=np.float64)
        for m_idx, k in enumerate(kernels):
            w_k = int(k.size)
            off = max_pad - ((w_k - 1) // 2)
            k_stack[m_idx, 0, off : off + w_k] = k
        with torch.no_grad():
            xt = torch.from_numpy(np.ascontiguousarray(x2d, dtype=np.float64)).unsqueeze(1)
            kt = torch.from_numpy(k_stack)
            xp = F.pad(xt, (max_pad, max_pad), mode="replicate")
            return F.conv1d(xp, kt).numpy()

    k_mat = np.zeros((max_w, m_kernels), dtype=np.float64)
    for m_idx, k in enumerate(kernels):
        w_k = int(k.size)
        off = max_pad - ((w_k - 1) // 2)
        k_mat[off : off + w_k, m_idx] = k

    out = np.empty((n, m_kernels, length), dtype=np.float64)
    row_chunk = max(1, min(64, max(1, 262_144 // max(1, length))))
    for s0 in range(0, n, row_chunk):
        xc = x2d[s0 : s0 + row_chunk]
        nc = int(xc.shape[0])
        x_pad = np.pad(xc, ((0, 0), (max_pad, max_pad)), mode="edge")
        win = np.ascontiguousarray(sliding_window_view(x_pad, window_shape=max_w, axis=1))
        conv_c = (win.reshape(nc * length, max_w) @ k_mat).reshape(nc, length, m_kernels)
        out[s0 : s0 + row_chunk] = conv_c.transpose(0, 2, 1)
    return out


class SavitzkyGolaySNVTransform:
    """Zero-leakage per-sample Standard Normal Variate + analytical Savitzky-Golay front-end.

    Every method (`transform`, `transform_multiscale_channels`, `transform_edge_features`,
    `transform_torch`, `simulate_c99`) is strictly row-wise: sample `i` depends ONLY on `X[i]`,
    guaranteeing zero train/val/test or cross-sample batch leakage.
    """

    def __init__(
        self,
        window_length: int | None = None,
        polyorder: int = 3,
        *,
        broad_window_length: int | None = None,
        modality: str = "spectroscopy",
        dimensionless: bool = True,
        eps: float = 1e-6,
        max_edge_bins: int = 80,
        n_fft_bands: int = 24,
    ) -> None:
        if polyorder < 2:
            raise ValueError(f"polyorder must be >= 2 to support 2nd derivatives, got {polyorder}.")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}.")
        self.window_length = window_length
        self.broad_window_length = broad_window_length
        self.polyorder = int(polyorder)
        self.modality = str(modality)
        self.dimensionless = bool(dimensionless)
        self.eps = float(eps)
        self.max_edge_bins = max(8, int(max_edge_bins))
        self.n_fft_bands = max(4, int(n_fft_bands))

    def resolve_windows(self, length: int) -> tuple[int, int]:
        w_def_fine, w_def_broad = default_savgol_windows(length, self.modality)
        w_fine = (
            _odd_clamped_window(self.window_length, length, min_window=3)
            if self.window_length is not None
            else w_def_fine
        )
        w_broad = (
            _odd_clamped_window(self.broad_window_length, length, min_window=3)
            if self.broad_window_length is not None
            else w_def_broad
        )
        return w_fine, w_broad

    def get_kernels(self, length: int) -> tuple[np.ndarray, np.ndarray]:
        """Return `(k_d1, k_d2)` float64 kernels for the resolved fine window on `length`."""
        w_fine, _ = self.resolve_windows(length)
        k1 = compute_savgol_kernel(
            w_fine, self.polyorder, deriv=1, dimensionless=self.dimensionless
        )
        k2 = compute_savgol_kernel(
            w_fine, self.polyorder, deriv=2, dimensionless=self.dimensionless
        )
        return k1, k2

    def snv_numpy(self, X: np.ndarray) -> np.ndarray:
        """Compute strictly per-sample Standard Normal Variate `(x - mean(x)) / max(std(x), eps)`."""
        arr = np.asarray(X, dtype=np.float64)
        squeeze = arr.ndim == 1
        x2d = arr.reshape(1, -1) if squeeze else arr
        if x2d.ndim != 2 or x2d.shape[1] < 1:
            raise ValueError(f"Expected 1D or 2D array with >= 1 feature, got shape {arr.shape}.")
        mu = np.mean(x2d, axis=1, keepdims=True)
        sd = np.std(x2d, axis=1, keepdims=True)
        safe_sd = np.where(sd > self.eps, sd, 1.0)
        snv = ((x2d - mu) / safe_sd).astype(np.float32)
        return snv[0] if squeeze else np.ascontiguousarray(snv, dtype=np.float32)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform `(N, L)` (or `(L,)`) into `[SNV(x), d1(x), d2(x)]` of shape `(N, 3, L)` (`(3, L)`)."""
        arr = np.asarray(X, dtype=np.float64)
        squeeze = arr.ndim == 1
        x2d = arr.reshape(1, -1) if squeeze else arr
        if x2d.ndim != 2 or x2d.shape[1] < 3:
            raise ValueError(f"Expected 1D/2D input with L >= 3, got shape {arr.shape}.")
        if not np.all(np.isfinite(x2d)):
            raise ValueError("Input spectrum contains NaN or infinite values.")

        length = int(x2d.shape[1])
        mu = np.mean(x2d, axis=1, keepdims=True)
        sd = np.std(x2d, axis=1, keepdims=True)
        safe_sd = np.where(sd > self.eps, sd, 1.0)
        snv = (x2d - mu) / safe_sd

        k1, k2 = self.get_kernels(length)
        derivs = _fused_correlate1d_replicate_multi(snv, (k1, k2))

        stacked = np.concatenate([snv[:, None, :], derivs], axis=1).astype(np.float32)
        return stacked[0] if squeeze else np.ascontiguousarray(stacked, dtype=np.float32)

    def transform_multiscale_channels(self, X: np.ndarray) -> np.ndarray:
        """Build 6-channel per-sample representation `(N, 6, L)`:

        `[SNV(x), d1_fine(x), d2_fine(x), d1_broad(x), d2_broad(x), SNV(log(|x| + eps))]`.
        """
        arr = np.asarray(X, dtype=np.float64)
        squeeze = arr.ndim == 1
        x2d = arr.reshape(1, -1) if squeeze else arr
        if x2d.ndim != 2 or x2d.shape[1] < 3:
            raise ValueError(f"Expected 1D/2D input with L >= 3, got shape {arr.shape}.")

        length = int(x2d.shape[1])
        mu = np.mean(x2d, axis=1, keepdims=True)
        sd = np.std(x2d, axis=1, keepdims=True)
        snv = (x2d - mu) / np.where(sd > self.eps, sd, 1.0)

        w_fine, w_broad = self.resolve_windows(length)
        k1_f = compute_savgol_kernel(w_fine, self.polyorder, 1, dimensionless=self.dimensionless)
        k2_f = compute_savgol_kernel(w_fine, self.polyorder, 2, dimensionless=self.dimensionless)

        if w_broad != w_fine:
            k1_b = compute_savgol_kernel(w_broad, self.polyorder, 1, dimensionless=self.dimensionless)
            k2_b = compute_savgol_kernel(w_broad, self.polyorder, 2, dimensionless=self.dimensionless)
            deriv4 = _fused_correlate1d_replicate_multi(snv, (k1_f, k2_f, k1_b, k2_b))
        else:
            deriv2 = _fused_correlate1d_replicate_multi(snv, (k1_f, k2_f))
            deriv4 = np.concatenate([deriv2, deriv2], axis=1)

        # Per-sample log-magnitude SNV: cancels multiplicative gain/spall-severity scaling!
        log_mag = np.log(np.abs(x2d) + 1e-4)
        lm_mu = np.mean(log_mag, axis=1, keepdims=True)
        lm_sd = np.std(log_mag, axis=1, keepdims=True)
        log_mag_snv = (log_mag - lm_mu) / np.where(lm_sd > self.eps, lm_sd, 1.0)

        out = np.concatenate([snv[:, None, :], deriv4, log_mag_snv[:, None, :]], axis=1).astype(np.float32)
        return out[0] if squeeze else np.ascontiguousarray(out, dtype=np.float32)

    def transform_edge_features(
        self,
        X: np.ndarray,
        *,
        precomputed_ch6: np.ndarray | None = None,
    ) -> np.ndarray:
        """Extract compact zero-leakage per-sample 2D feature vector `(N, D_edge)` for `EdgeMLP` & Teacher:

        Combines:
          1. Adaptive-binned `[SNV, d1_fine, d2_fine, d1_broad, d2_broad, log_mag_snv]` (exact full
             resolution when `L <= max_edge_bins`, mean + signed-extremum binned when `L > max_edge_bins`).
          2. Per-sample signed-log1p summary statistics (`mean, std, rms, q75-q25, max-min` + 4-segment
             local means/stds) preserving amplitude cues when informative (e.g., hydraulic vibration).
          3. Per-sample normalized one-sided `rfft` log-power spectral band energies (`<= n_fft_bands`).
        """
        arr = np.asarray(X, dtype=np.float64)
        squeeze = arr.ndim == 1
        x2d = arr.reshape(1, -1) if squeeze else arr
        n, length = x2d.shape
        if precomputed_ch6 is not None:
            ch6_in = np.asarray(precomputed_ch6, dtype=np.float64)
            ch6 = ch6_in[None, :, :] if ch6_in.ndim == 2 else ch6_in
        else:
            ch6 = self.transform_multiscale_channels(x2d).astype(np.float64)  # (N, 6, L)

        blocks: list[np.ndarray] = []
        if length <= self.max_edge_bins:
            blocks.append(ch6.reshape(n, 6 * length))
        else:
            n_bins = self.max_edge_bins
            binned_means = np.empty((n, 6, n_bins), dtype=np.float64)
            binned_peaks = np.empty((n, 6, n_bins), dtype=np.float64)
            for b_i in range(n_bins):
                s0 = (b_i * length) // n_bins
                s1 = max(s0 + 1, ((b_i + 1) * length) // n_bins)
                seg = ch6[:, :, s0:s1]
                binned_means[:, :, b_i] = np.mean(seg, axis=2)
                # Signed peak preserves sharp positive/negative Raman & NIR derivative inflections
                idx_abs = np.argmax(np.abs(seg), axis=2, keepdims=True)
                binned_peaks[:, :, b_i] = np.take_along_axis(seg, idx_abs, axis=2)[..., 0]
            blocks.append(binned_means.reshape(n, 6 * n_bins))
            blocks.append(binned_peaks[:, 1:5, :].reshape(n, 4 * n_bins))

        # Per-sample signed-log1p global + 4-segment amplitude & dispersion statistics
        slog = np.sign(x2d) * np.log1p(np.abs(x2d))
        g_mean = np.mean(slog, axis=1, keepdims=True)
        g_std = np.std(slog, axis=1, keepdims=True)
        g_rms = np.sqrt(np.mean(np.square(slog), axis=1, keepdims=True))
        g_ptp = np.max(slog, axis=1, keepdims=True) - np.min(slog, axis=1, keepdims=True)
        q75 = np.percentile(slog, 75.0, axis=1, keepdims=True)
        q25 = np.percentile(slog, 25.0, axis=1, keepdims=True)
        blocks.extend([g_mean, g_std, g_rms, g_ptp, q75 - q25])

        n_segs = min(4, length)
        for s_i in range(n_segs):
            a0 = (s_i * length) // n_segs
            a1 = max(a0 + 1, ((s_i + 1) * length) // n_segs)
            seg_s = slog[:, a0:a1]
            blocks.append(np.mean(seg_s, axis=1, keepdims=True))
            blocks.append(np.std(seg_s, axis=1, keepdims=True))

        # Per-sample normalized rfft log-power band energies on SNV signal (exclude DC bin 0)
        snv_sig = ch6[:, 0, :]
        fft_mag = np.abs(np.fft.rfft(snv_sig, axis=1))[:, 1:]  # (N, L//2)
        if fft_mag.shape[1] > 0:
            fft_log = np.log1p(fft_mag / np.sqrt(float(length)))
            n_fb = min(self.n_fft_bands, int(fft_mag.shape[1]))
            fb_feats = np.empty((n, n_fb), dtype=np.float64)
            f_len = int(fft_mag.shape[1])
            for f_i in range(n_fb):
                f0 = (f_i * f_len) // n_fb
                f1 = max(f0 + 1, ((f_i + 1) * f_len) // n_fb)
                fb_feats[:, f_i] = np.mean(fft_log[:, f0:f1], axis=1)
            fb_mu = np.mean(fb_feats, axis=1, keepdims=True)
            fb_sd = np.std(fb_feats, axis=1, keepdims=True)
            fb_norm = (fb_feats - fb_mu) / np.where(fb_sd > self.eps, fb_sd, 1.0)
            blocks.append(fb_norm)

        feat_mat = np.hstack(blocks).astype(np.float32)
        return feat_mat[0] if squeeze else np.ascontiguousarray(feat_mat, dtype=np.float32)

    def transform_torch(self, X: "torch.Tensor") -> "torch.Tensor":
        """Exact PyTorch (`CPU`/`CUDA`) implementation of `[SNV(x), d1(x), d2(x)]` matching `transform()`."""
        if not HAS_TORCH:  # pragma: no cover
            raise RuntimeError("PyTorch is required for transform_torch().")
        squeeze = X.ndim == 1
        x2d = X.unsqueeze(0) if squeeze else X
        if x2d.ndim != 2 or x2d.shape[1] < 3:
            raise ValueError(f"Expected 1D/2D tensor with L >= 3, got shape {tuple(X.shape)}.")

        length = int(x2d.shape[1])
        x64 = x2d.to(dtype=torch.float64)
        mu = x64.mean(dim=1, keepdim=True)
        sd = torch.sqrt(torch.mean((x64 - mu) ** 2, dim=1, keepdim=True))
        snv = (x64 - mu) / torch.where(sd > self.eps, sd, torch.ones_like(sd))

        k1_np, k2_np = self.get_kernels(length)
        kernels = torch.tensor(
            np.stack([k1_np, k2_np], axis=0)[:, None, :],
            dtype=torch.float64,
            device=X.device,
        )  # (2, 1, W)
        pad = (kernels.shape[-1] - 1) // 2
        snv_pad = F.pad(snv.unsqueeze(1), (pad, pad), mode="replicate")
        derivs = F.conv1d(snv_pad, kernels)  # (N, 2, L)
        out = torch.cat([snv.unsqueeze(1), derivs], dim=1).to(dtype=torch.float32)
        return out[0] if squeeze else out.contiguous()

    def transform_multiscale_channels_torch(self, X: "torch.Tensor") -> "torch.Tensor":
        """Exact PyTorch (`CPU`/`CUDA`) implementation of 6-channel `transform_multiscale_channels()`."""
        if not HAS_TORCH:  # pragma: no cover
            raise RuntimeError("PyTorch is required for transform_multiscale_channels_torch().")
        squeeze = X.ndim == 1
        x2d = X.unsqueeze(0) if squeeze else X
        length = int(x2d.shape[1])
        x64 = x2d.to(dtype=torch.float64)
        mu = x64.mean(dim=1, keepdim=True)
        sd = torch.sqrt(torch.mean((x64 - mu) ** 2, dim=1, keepdim=True))
        snv = (x64 - mu) / torch.where(sd > self.eps, sd, torch.ones_like(sd))

        w_fine, w_broad = self.resolve_windows(length)
        k1_f = compute_savgol_kernel(w_fine, self.polyorder, 1, dimensionless=self.dimensionless)
        k2_f = compute_savgol_kernel(w_fine, self.polyorder, 2, dimensionless=self.dimensionless)

        if w_broad != w_fine:
            k1_b = compute_savgol_kernel(w_broad, self.polyorder, 1, dimensionless=self.dimensionless)
            k2_b = compute_savgol_kernel(w_broad, self.polyorder, 2, dimensionless=self.dimensionless)
            pb = (w_broad - 1) // 2
            pf = (w_fine - 1) // 2
            off = pb - pf
            k_fused = np.zeros((4, 1, w_broad), dtype=np.float64)
            k_fused[0, 0, off : off + w_fine] = k1_f
            k_fused[1, 0, off : off + w_fine] = k2_f
            k_fused[2, 0, :] = k1_b
            k_fused[3, 0, :] = k2_b
            kt = torch.tensor(k_fused, dtype=torch.float64, device=X.device)
            deriv4 = F.conv1d(F.pad(snv.unsqueeze(1), (pb, pb), mode="replicate"), kt)
        else:
            pf = (w_fine - 1) // 2
            kf = torch.tensor(np.stack([k1_f, k2_f], axis=0)[:, None, :], dtype=torch.float64, device=X.device)
            df = F.conv1d(F.pad(snv.unsqueeze(1), (pf, pf), mode="replicate"), kf)
            deriv4 = torch.cat([df, df], dim=1)

        log_mag = torch.log(torch.abs(x64) + 1e-4)
        lm_mu = log_mag.mean(dim=1, keepdim=True)
        lm_sd = torch.sqrt(torch.mean((log_mag - lm_mu) ** 2, dim=1, keepdim=True))
        lm_snv = (log_mag - lm_mu) / torch.where(lm_sd > self.eps, lm_sd, torch.ones_like(lm_sd))

        out = torch.cat([snv.unsqueeze(1), deriv4, lm_snv.unsqueeze(1)], dim=1).to(dtype=torch.float32)
        return out[0] if squeeze else out.contiguous()

    def simulate_c99(self, X: np.ndarray) -> np.ndarray:
        """Scalar loop reference matching the freestanding C99 `savgol_snv_3ch` routine in `float32`."""
        arr = np.asarray(X, dtype=np.float32)
        squeeze = arr.ndim == 1
        x2d = arr.reshape(1, -1) if squeeze else arr
        n, length = x2d.shape
        k1, k2 = self.get_kernels(length)
        k1_f32 = k1.astype(np.float32)
        k2_f32 = k2.astype(np.float32)
        w = int(k1_f32.size)
        half = (w - 1) // 2
        eps_f32 = np.float32(self.eps)

        out = np.empty((n, 3, length), dtype=np.float32)
        if n > 1:
            # Batch-vectorized across rows while preserving exact left-to-right IEEE-754 float32 accumulation order!
            mean_acc_v = np.zeros(n, dtype=np.float32)
            for idx in range(length):
                mean_acc_v = (mean_acc_v + x2d[:, idx]).astype(np.float32)
            mean_v = (mean_acc_v / np.float32(length)).astype(np.float32)

            var_acc_v = np.zeros(n, dtype=np.float32)
            for idx in range(length):
                diff_v = (x2d[:, idx] - mean_v).astype(np.float32)
                var_acc_v = (var_acc_v + (diff_v * diff_v).astype(np.float32)).astype(np.float32)
            std_v = np.sqrt((var_acc_v / np.float32(length)).astype(np.float32)).astype(np.float32)
            inv_std_v = (np.float32(1.0) / np.where(std_v > eps_f32, std_v, np.float32(1.0))).astype(np.float32)

            snv_mat = ((x2d - mean_v[:, None]).astype(np.float32) * inv_std_v[:, None]).astype(np.float32)
            out[:, 0, :] = snv_mat

            acc1_mat = np.zeros((n, length), dtype=np.float32)
            acc2_mat = np.zeros((n, length), dtype=np.float32)
            idx_grid = np.arange(length, dtype=np.int64)
            for j in range(w):
                src_idx = np.clip(idx_grid - half + j, 0, length - 1)
                s_col = snv_mat[:, src_idx]
                acc1_mat = (acc1_mat + (k1_f32[j] * s_col).astype(np.float32)).astype(np.float32)
                acc2_mat = (acc2_mat + (k2_f32[j] * s_col).astype(np.float32)).astype(np.float32)
            out[:, 1, :] = acc1_mat
            out[:, 2, :] = acc2_mat
            return out

        for row_i in range(n):
            row = x2d[row_i]
            mean_acc = np.float32(0.0)
            for idx in range(length):
                mean_acc = np.float32(mean_acc + row[idx])
            mean_val = np.float32(mean_acc / np.float32(length))

            var_acc = np.float32(0.0)
            for idx in range(length):
                diff = np.float32(row[idx] - mean_val)
                var_acc = np.float32(var_acc + np.float32(diff * diff))
            std_val = np.float32(np.sqrt(np.float32(var_acc / np.float32(length))))
            inv_std = np.float32(1.0) / (std_val if std_val > eps_f32 else np.float32(1.0))

            snv_row = np.empty(length, dtype=np.float32)
            for idx in range(length):
                snv_row[idx] = np.float32((row[idx] - mean_val) * inv_std)
            out[row_i, 0, :] = snv_row

            for idx in range(length):
                acc1 = np.float32(0.0)
                acc2 = np.float32(0.0)
                for j in range(w):
                    src = idx - half + j
                    if src < 0:
                        src = 0
                    elif src >= length:
                        src = length - 1
                    s_val = snv_row[src]
                    acc1 = np.float32(acc1 + np.float32(k1_f32[j] * s_val))
                    acc2 = np.float32(acc2 + np.float32(k2_f32[j] * s_val))
                out[row_i, 1, idx] = acc1
                out[row_i, 2, idx] = acc2
        return out[0] if squeeze else out

    def export_c99_front_end_header(self, length: int, *, prefix: str = "lab_feet_sgsnv") -> str:
        """Emit freestanding zero-malloc C99 header computing `[SNV(x), d1(x), d2(x)]` per sample."""
        k1, k2 = self.get_kernels(length)
        w = int(k1.size)
        half = (w - 1) // 2
        guard = f"{prefix.upper()}_FRONT_END_H_"
        k1_vals = ", ".join(f"{float(v):.9e}f" for v in k1)
        k2_vals = ", ".join(f"{float(v):.9e}f" for v in k2)
        return "\n".join(
            [
                "/* Auto-generated zero-leakage per-sample Savitzky-Golay + SNV C99 front-end. */",
                f"#ifndef {guard}",
                f"#define {guard}",
                "#include <math.h>",
                "#include <stddef.h>",
                f"#define {prefix.upper()}_LEN {int(length)}u",
                f"#define {prefix.upper()}_WIN {w}u",
                f"static const float {prefix}_k_d1[{w}] = {{ {k1_vals} }};",
                f"static const float {prefix}_k_d2[{w}] = {{ {k2_vals} }};",
                f"static inline void {prefix}_transform_3ch(const float *x, float *out_3xL) {{",
                f"    size_t i, j; float mean = 0.0f, var = 0.0f;",
                f"    float *snv = out_3xL;",
                f"    float *d1 = out_3xL + {int(length)}u;",
                f"    float *d2 = out_3xL + {2 * int(length)}u;",
                f"    for (i = 0u; i < {int(length)}u; ++i) mean += x[i];",
                f"    mean /= (float){int(length)}u;",
                f"    for (i = 0u; i < {int(length)}u; ++i) {{ float d = x[i] - mean; var += d * d; }}",
                f"    float sd = sqrtf(var / (float){int(length)}u);",
                f"    float inv_sd = (sd > {self.eps:.9e}f) ? (1.0f / sd) : 1.0f;",
                f"    for (i = 0u; i < {int(length)}u; ++i) snv[i] = (x[i] - mean) * inv_sd;",
                f"    for (i = 0u; i < {int(length)}u; ++i) {{",
                "        float a1 = 0.0f, a2 = 0.0f;",
                f"        for (j = 0u; j < {w}u; ++j) {{",
                f"            long src = (long)i - {half}L + (long)j;",
                "            if (src < 0L) src = 0L;",
                f"            if (src >= {int(length)}L) src = {int(length) - 1}L;",
                f"            float v = snv[src]; a1 += {prefix}_k_d1[j] * v; a2 += {prefix}_k_d2[j] * v;",
                "        }",
                "        d1[i] = a1; d2[i] = a2;",
                "    }",
                "}",
                f"#endif /* {guard} */",
                "",
            ]
        )


# ============================================================================
# 2. GPU Multi-Scale Dilated Spectral Teacher (~0.5M - 0.8M Parameters)
# ============================================================================

def _greatest_group_divisor(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


if HAS_TORCH:

    class SEBlock1D(nn.Module):
        """Squeeze-and-Excitation channel attention gating vibrational peak channels."""

        def __init__(self, channels: int, reduction: int = 4) -> None:
            super().__init__()
            mid = max(8, channels // reduction)
            self.fc1 = nn.Linear(channels, mid)
            self.fc2 = nn.Linear(mid, channels)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (N, C, L)
            s = x.mean(dim=-1)
            gate = torch.sigmoid(self.fc2(F.gelu(self.fc1(s)))).unsqueeze(-1)
            return x * gate


    class MultiScaleDilatedResBlock1D(nn.Module):
        """4-branch dilated 1D ResNet block (`dilation = 1, 2, 4, 8`) + `GroupNorm` + `SEBlock1D`."""

        def __init__(
            self,
            c_in: int,
            c_out: int,
            *,
            stride: int = 1,
            dilations: tuple[int, ...] = (1, 2, 4, 8),
            dropout: float = 0.08,
        ) -> None:
            super().__init__()
            if c_out % len(dilations) != 0:
                raise ValueError(f"c_out={c_out} must be divisible by len(dilations)={len(dilations)}.")
            c_branch = c_out // len(dilations)
            g_out = _greatest_group_divisor(c_out, 8)
            # Fused 1x1 projection across all dilation branches: identical param count, 4x fewer GEMM/norm launches
            self.pre_proj = nn.Sequential(
                nn.Conv1d(c_in, c_out, kernel_size=1, bias=False),
                nn.GroupNorm(g_out, c_out),
                nn.GELU(),
            )
            self.branches = nn.ModuleList(
                [
                    nn.Conv1d(
                        c_branch,
                        c_branch,
                        kernel_size=3,
                        stride=stride,
                        padding=d,
                        dilation=d,
                        bias=False,
                    )
                    for d in dilations
                ]
            )
            self.norm1 = nn.GroupNorm(g_out, c_out)
            self.fuse_conv = nn.Conv1d(c_out, c_out, kernel_size=3, padding=1, bias=False)
            self.norm2 = nn.GroupNorm(g_out, c_out)
            self.se = SEBlock1D(c_out, reduction=4)
            self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
            if stride != 1 or c_in != c_out:
                self.skip: nn.Module = nn.Sequential(
                    nn.Conv1d(c_in, c_out, kernel_size=1, stride=stride, bias=False),
                    nn.GroupNorm(g_out, c_out),
                )
            else:
                self.skip = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            chunks = self.pre_proj(x).chunk(len(self.branches), dim=1)
            cat = torch.cat([b(ch) for b, ch in zip(self.branches, chunks)], dim=1)
            h = F.gelu(self.norm1(cat))
            h = self.drop(h)
            h = self.se(self.norm2(self.fuse_conv(h)))
            return F.gelu(h + self.skip(x))


    class MultiScaleSpectralTeacher1D(nn.Module):
        """Multi-branch dilated 1D Spectral Teacher (`~0.64M-0.72M` params) with SE attention."""

        def __init__(
            self,
            seq_len: int,
            n_classes: int,
            *,
            in_channels: int = 6,
            aux_dim: int = 0,
            c1: int = 128,
            c2: int = 160,
            c3: int = 192,
            feat_dim: int = 128,
            n_pool_bins: int = 4,
            dilations: tuple[int, ...] = (1, 2, 4, 8),
            dropout: float = 0.10,
        ) -> None:
            super().__init__()
            self.seq_len = int(seq_len)
            self.n_classes = int(n_classes)
            self.in_channels = int(in_channels)
            self.aux_dim = int(aux_dim)
            self.feat_dim = int(feat_dim)
            self.n_pool_bins = int(n_pool_bins)

            stem_stride = 2 if seq_len >= 128 else 1
            s2_stride = 2 if (seq_len // stem_stride) >= 48 else 1
            s3_stride = 2 if (seq_len // (stem_stride * s2_stride)) >= 48 else 1

            self.stem = nn.Sequential(
                nn.Conv1d(in_channels, c1, kernel_size=7, stride=stem_stride, padding=3, bias=False),
                nn.GroupNorm(_greatest_group_divisor(c1, 8), c1),
                nn.GELU(),
            )
            self.stage1 = MultiScaleDilatedResBlock1D(
                c1, c1, stride=1, dilations=dilations, dropout=dropout
            )
            self.stage2 = MultiScaleDilatedResBlock1D(
                c1, c2, stride=s2_stride, dilations=dilations, dropout=dropout
            )
            self.stage3 = MultiScaleDilatedResBlock1D(
                c2, c3, stride=s3_stride, dilations=dilations, dropout=dropout
            )

            conv_pool_dim = c3 * (2 + n_pool_bins)
            if aux_dim > 0:
                self.aux_proj: nn.Module | None = nn.Sequential(
                    nn.Linear(aux_dim, 96),
                    nn.LayerNorm(96),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(96, 96),
                    nn.LayerNorm(96),
                    nn.GELU(),
                )
                total_pool = conv_pool_dim + 96
            else:
                self.aux_proj = None
                total_pool = conv_pool_dim

            self.feat_head = nn.Sequential(
                nn.Linear(total_pool, feat_dim),
                nn.LayerNorm(feat_dim),
                nn.GELU(),
            )
            self.classifier = nn.Linear(feat_dim, n_classes)

        @property
        def n_params(self) -> int:
            return int(sum(p.numel() for p in self.parameters()))

        @property
        def fp32_bytes(self) -> int:
            return int(self.n_params * 4)

        def _pool_multiscale(self, h: torch.Tensor) -> torch.Tensor:
            # h: (N, C, L)
            mean_p = h.mean(dim=-1)
            max_p = h.amax(dim=-1)
            length = h.shape[-1]
            bins = []
            for b_i in range(self.n_pool_bins):
                s0 = (b_i * length) // self.n_pool_bins
                s1 = max(s0 + 1, ((b_i + 1) * length) // self.n_pool_bins)
                s0 = min(s0, length - 1)
                s1 = min(max(s1, s0 + 1), length)
                bins.append(h[:, :, s0:s1].mean(dim=-1))
            return torch.cat([mean_p, max_p, *bins], dim=1)

        def forward_with_features(
            self,
            x_ch: torch.Tensor,
            x_aux: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.stem(x_ch)
            h = self.stage1(h)
            h = self.stage2(h)
            h = self.stage3(h)
            pooled = self._pool_multiscale(h)
            if self.aux_proj is not None and x_aux is not None:
                pooled = torch.cat([pooled, self.aux_proj(x_aux)], dim=1)
            feat = self.feat_head(pooled)
            logits = self.classifier(feat)
            return logits, feat

        def forward(
            self,
            x_ch: torch.Tensor,
            x_aux: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return self.forward_with_features(x_ch, x_aux)[0]

else:  # pragma: no cover - pure-NumPy fallback when PyTorch is absent (e.g., minimal CI or MCU host)

    @dataclass
    class MultiScaleSpectralTeacher1D:  # type: ignore[no-redef]
        """NumPy fallback descriptor for `MultiScaleSpectralTeacher1D` when PyTorch is unavailable."""

        seq_len: int
        n_classes: int
        layers: list[tuple[np.ndarray, np.ndarray]]
        in_channels: int = 6
        aux_dim: int = 0
        feat_dim: int = 128

        @property
        def n_params(self) -> int:
            return int(sum(w.size + b.size for w, b in self.layers))

        @property
        def fp32_bytes(self) -> int:
            return fp32_bytes(self.layers)

        def forward_with_features(
            self, x_ch: np.ndarray, x_aux: np.ndarray | None = None
        ) -> tuple[np.ndarray, np.ndarray]:
            n = x_ch.shape[0]
            flat = np.hstack([x_ch.mean(axis=2), x_ch.max(axis=2), x_ch.std(axis=2)])
            if x_aux is not None:
                flat = np.hstack([flat, x_aux])
            h = flat.astype(np.float32)
            for w, b in self.layers[:-1]:
                h = np.maximum(h @ w + b, np.float32(0.0))
            logits = h @ self.layers[-1][0] + self.layers[-1][1]
            return logits, h.reshape(n, -1)


# ============================================================================
# 3. Compact Edge Students (`SpectralStudent1D` & `EdgeMLP`) + WHT/GPTQ W4A8
# ============================================================================


@dataclass
class SpectralStudent1D:
    """Compact 1D Spectral ResNet Student (`~22k-42k` params) accepting multi-channel `[SNV, d1, d2]`.

    Uses pure Conv1d / `1x1` pointwise residual operators without BatchNorm so every operator lowers
    directly to a single `2D` matrix multiply `(N * L_out, k * C_in) @ (k * C_in, C_out)` quantized
    via `WHT + Cholesky GPTQ 4-bit W4A8` (`int32` accumulators) and serialized to `LFT1`.
    """

    in_channels: int
    seq_len: int
    n_classes: int
    stem_stride: int
    c1: int
    c2: int
    head_dim: int
    n_bins: int
    # Exact 8-operator topological order matching QuantizedSpectralStudent1D:
    # [0] stem_conv (5 * in_channels, c1)
    # [1] b1_conv1  (5 * c1, c1)
    # [2] b1_pw     (1 * c1, c1)   <- 1x1 pointwise residual projection
    # [3] b2_conv1  (5 * c1, c2) stride=b2_stride
    # [4] b2_pw     (1 * c2, c2)   <- 1x1 pointwise residual projection
    # [5] b2_skip   (1 * c1, c2) stride=b2_stride
    # [6] fc1       (c2 * (2 + n_bins), head_dim)
    # [7] fc2       (head_dim, n_classes)
    layers: list[tuple[np.ndarray, np.ndarray]]

    @property
    def n_params(self) -> int:
        return int(sum(w.size + b.size for w, b in self.layers))

    @property
    def fp32_bytes(self) -> int:
        return fp32_bytes(self.layers)

    def forward_with_features(self, X_ch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Forward pass on `(N, C_in, L)` returning `(logits, penultimate_features)`."""
        arr = np.asarray(X_ch, dtype=np.float32)
        was_2d = arr.ndim == 2
        x_ncl = arr[None, :, :] if was_2d else arr
        n, c_in, length = x_ncl.shape
        if c_in != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {c_in}.")
        # Transpose to (N, L, C_in) for _conv1d_im2col
        x_nlc = np.ascontiguousarray(x_ncl.transpose(0, 2, 1))

        col0, l0 = _conv1d_im2col(x_nlc, 5, self.stem_stride, 2)
        h0 = np.maximum(col0 @ self.layers[0][0] + self.layers[0][1], np.float32(0.0)).reshape(n, l0, self.c1)

        col1a, l1 = _conv1d_im2col(h0, 5, 1, 2)
        h1a = np.maximum(col1a @ self.layers[1][0] + self.layers[1][1], np.float32(0.0)).reshape(n, l1, self.c1)
        col1b, _ = _conv1d_im2col(h1a, 1, 1, 0)
        z1b = (col1b @ self.layers[2][0] + self.layers[2][1]).reshape(n, l1, self.c1)
        h1 = np.maximum(h0 + z1b, np.float32(0.0))

        b2_stride = 2 if l1 >= 8 else 1
        col2a, l2 = _conv1d_im2col(h1, 5, b2_stride, 2)
        h2a = np.maximum(col2a @ self.layers[3][0] + self.layers[3][1], np.float32(0.0)).reshape(n, l2, self.c2)
        col2b, _ = _conv1d_im2col(h2a, 1, 1, 0)
        z2b = (col2b @ self.layers[4][0] + self.layers[4][1]).reshape(n, l2, self.c2)
        col2s, _ = _conv1d_im2col(h1, 1, b2_stride, 0)
        z2s = (col2s @ self.layers[5][0] + self.layers[5][1]).reshape(n, l2, self.c2)
        h2 = np.maximum(z2s + z2b, np.float32(0.0))

        pooled, _ = _adaptive_bins_forward(h2, self.n_bins)
        h_fc = np.maximum(pooled @ self.layers[6][0] + self.layers[6][1], np.float32(0.0))
        logits = h_fc @ self.layers[7][0] + self.layers[7][1]
        if was_2d:
            return logits.reshape(-1), h_fc.reshape(-1)
        return logits, h_fc

    def forward(self, X_ch: np.ndarray) -> np.ndarray:
        return self.forward_with_features(X_ch)[0]

    def extract_pooled_calibration(self, X_ch: np.ndarray) -> np.ndarray:
        """Return pooled spectral vector `(N, c2 * (2 + n_bins))` feeding the 2-layer MLP head."""
        arr = np.asarray(X_ch, dtype=np.float32)
        x_ncl = arr[None, :, :] if arr.ndim == 2 else arr
        n = x_ncl.shape[0]
        x_nlc = np.ascontiguousarray(x_ncl.transpose(0, 2, 1))
        col0, l0 = _conv1d_im2col(x_nlc, 5, self.stem_stride, 2)
        h0 = np.maximum(col0 @ self.layers[0][0] + self.layers[0][1], np.float32(0.0)).reshape(n, l0, self.c1)
        col1a, l1 = _conv1d_im2col(h0, 5, 1, 2)
        h1a = np.maximum(col1a @ self.layers[1][0] + self.layers[1][1], np.float32(0.0)).reshape(n, l1, self.c1)
        col1b, _ = _conv1d_im2col(h1a, 1, 1, 0)
        h1 = np.maximum(h0 + (col1b @ self.layers[2][0] + self.layers[2][1]).reshape(n, l1, self.c1), np.float32(0.0))
        b2_stride = 2 if l1 >= 8 else 1
        col2a, l2 = _conv1d_im2col(h1, 5, b2_stride, 2)
        h2a = np.maximum(col2a @ self.layers[3][0] + self.layers[3][1], np.float32(0.0)).reshape(n, l2, self.c2)
        col2b, _ = _conv1d_im2col(h2a, 1, 1, 0)
        col2s, _ = _conv1d_im2col(h1, 1, b2_stride, 0)
        h2 = np.maximum(
            (col2s @ self.layers[5][0] + self.layers[5][1]).reshape(n, l2, self.c2)
            + (col2b @ self.layers[4][0] + self.layers[4][1]).reshape(n, l2, self.c2),
            np.float32(0.0),
        )
        pooled, _ = _adaptive_bins_forward(h2, self.n_bins)
        return pooled

    def quantize_wht_gptq(
        self,
        X_cal_ch: np.ndarray,
        *,
        bits: int = 4,
        use_wht: bool = True,
        seed: int = 0,
    ) -> "QuantizedSpectralStudent1D":
        """Quantize all 8 conv/1x1-conv/linear operators via `WHT` outlier rotation + Cholesky `GPTQ`."""
        x_cal = np.asarray(X_cal_ch, dtype=np.float32)
        if x_cal.ndim == 2:
            x_cal = x_cal[None, :, :]
        n = x_cal.shape[0]
        x_nlc = np.ascontiguousarray(x_cal.transpose(0, 2, 1))

        def _quant_op(
            w: np.ndarray, b: np.ndarray, cols_cal: np.ndarray, op_idx: int
        ) -> tuple[QuantizedLayer, WHTSpec | None]:
            if cols_cal.shape[0] > 2048:
                rng_sub = np.random.default_rng(seed + op_idx)
                sub = rng_sub.choice(cols_cal.shape[0], size=2048, replace=False)
                cal_sub = cols_cal[sub]
            else:
                cal_sub = cols_cal

            if use_wht:
                spec = build_wht_spec(w.shape[0], X_cal=cal_sub, seed=seed + 37 * op_idx)
                cal_in = walsh_hadamard_rotate(cal_sub, spec)
                w_in = rotate_linear_weights_wht(w, spec)
            else:
                spec = None
                cal_in = cal_sub
                w_in = w

            mode_q: Literal["symmetric", "symmetric_full"] = "symmetric_full" if bits == 4 else "symmetric"
            q_codes, scale, zp = gptq_quantize_weights(
                w_in,
                bits=bits,
                X_cal=cal_in,
                per_channel=True,
                mode=mode_q,
                clip_search="activation_mse",
            )
            packed = pack_4bit(q_codes) if bits == 4 else np.ascontiguousarray(q_codes, dtype=np.int8)
            ql = QuantizedLayer(
                packed_weights=packed,  # type: ignore[arg-type]
                scale=np.asarray(scale, dtype=np.float32),
                bias=b.astype(np.float32),
                shape=(w.shape[0], w.shape[1]),
                bits=bits,
                per_channel=True,
                mode=mode_q,
                zero_point=zp,
            )
            return ql, spec

        qlayers: list[QuantizedLayer] = []
        specs: list[WHTSpec | None] = []

        col0, l0 = _conv1d_im2col(x_nlc, 5, self.stem_stride, 2)
        ql0, sp0 = _quant_op(*self.layers[0], col0, 0)
        qlayers.append(ql0)
        specs.append(sp0)
        h0 = np.maximum(_run_qop_int8(col0, ql0, sp0), np.float32(0.0)).reshape(n, l0, self.c1)

        col1a, l1 = _conv1d_im2col(h0, 5, 1, 2)
        ql1, sp1 = _quant_op(*self.layers[1], col1a, 1)
        qlayers.append(ql1)
        specs.append(sp1)
        h1a = np.maximum(_run_qop_int8(col1a, ql1, sp1), np.float32(0.0)).reshape(n, l1, self.c1)

        col1b, _ = _conv1d_im2col(h1a, 1, 1, 0)
        ql2, sp2 = _quant_op(*self.layers[2], col1b, 2)
        qlayers.append(ql2)
        specs.append(sp2)
        h1 = np.maximum(h0 + _run_qop_int8(col1b, ql2, sp2).reshape(n, l1, self.c1), np.float32(0.0))

        b2_stride = 2 if l1 >= 8 else 1
        col2a, l2 = _conv1d_im2col(h1, 5, b2_stride, 2)
        ql3, sp3 = _quant_op(*self.layers[3], col2a, 3)
        qlayers.append(ql3)
        specs.append(sp3)
        h2a = np.maximum(_run_qop_int8(col2a, ql3, sp3), np.float32(0.0)).reshape(n, l2, self.c2)

        col2b, _ = _conv1d_im2col(h2a, 1, 1, 0)
        ql4, sp4 = _quant_op(*self.layers[4], col2b, 4)
        qlayers.append(ql4)
        specs.append(sp4)

        col2s, _ = _conv1d_im2col(h1, 1, b2_stride, 0)
        ql5, sp5 = _quant_op(*self.layers[5], col2s, 5)
        qlayers.append(ql5)
        specs.append(sp5)
        h2 = np.maximum(
            _run_qop_int8(col2s, ql5, sp5).reshape(n, l2, self.c2)
            + _run_qop_int8(col2b, ql4, sp4).reshape(n, l2, self.c2),
            np.float32(0.0),
        )

        pooled, _ = _adaptive_bins_forward(h2, self.n_bins)
        ql6, sp6 = _quant_op(*self.layers[6], pooled, 6)
        qlayers.append(ql6)
        specs.append(sp6)
        h_fc = np.maximum(_run_qop_int8(pooled, ql6, sp6), np.float32(0.0))

        ql7, sp7 = _quant_op(*self.layers[7], h_fc, 7)
        qlayers.append(ql7)
        specs.append(sp7)

        return QuantizedSpectralStudent1D(
            in_channels=self.in_channels,
            seq_len=self.seq_len,
            n_classes=self.n_classes,
            stem_stride=self.stem_stride,
            c1=self.c1,
            c2=self.c2,
            head_dim=self.head_dim,
            n_bins=self.n_bins,
            qlayers=qlayers,
            wht_specs=specs,
        )


@dataclass
class QuantizedSpectralStudent1D:
    """`WHT + GPTQ` `W4A8` (`int32` MAC) quantized `SpectralStudent1D` with `LFT1` serialization."""

    in_channels: int
    seq_len: int
    n_classes: int
    stem_stride: int
    c1: int
    c2: int
    head_dim: int
    n_bins: int
    qlayers: list[QuantizedLayer]
    wht_specs: list[WHTSpec | None]

    @property
    def packed_weight_bytes(self) -> int:
        return int(sum(ql.nbytes for ql in self.qlayers))

    @property
    def n_params(self) -> int:
        return int(sum(ql.n_params for ql in self.qlayers))

    def to_quantized_model(self) -> QuantizedModel:
        return QuantizedModel(layers=list(self.qlayers), activation="relu")

    def forward_int8(self, X_ch: np.ndarray, *, act_bits: int = 8) -> np.ndarray:
        arr = np.asarray(X_ch, dtype=np.float32)
        was_2d = arr.ndim == 2
        x_ncl = arr[None, :, :] if was_2d else arr
        n = x_ncl.shape[0]
        x_nlc = np.ascontiguousarray(x_ncl.transpose(0, 2, 1))

        col0, l0 = _conv1d_im2col(x_nlc, 5, self.stem_stride, 2)
        h0 = np.maximum(
            _run_qop_int8(col0, self.qlayers[0], self.wht_specs[0], act_bits=act_bits), np.float32(0.0)
        ).reshape(n, l0, self.c1)

        col1a, l1 = _conv1d_im2col(h0, 5, 1, 2)
        h1a = np.maximum(
            _run_qop_int8(col1a, self.qlayers[1], self.wht_specs[1], act_bits=act_bits), np.float32(0.0)
        ).reshape(n, l1, self.c1)
        col1b, _ = _conv1d_im2col(h1a, 1, 1, 0)
        z1b = _run_qop_int8(col1b, self.qlayers[2], self.wht_specs[2], act_bits=act_bits).reshape(n, l1, self.c1)
        h1 = np.maximum(h0 + z1b, np.float32(0.0))

        b2_stride = 2 if l1 >= 8 else 1
        col2a, l2 = _conv1d_im2col(h1, 5, b2_stride, 2)
        h2a = np.maximum(
            _run_qop_int8(col2a, self.qlayers[3], self.wht_specs[3], act_bits=act_bits), np.float32(0.0)
        ).reshape(n, l2, self.c2)
        col2b, _ = _conv1d_im2col(h2a, 1, 1, 0)
        z2b = _run_qop_int8(col2b, self.qlayers[4], self.wht_specs[4], act_bits=act_bits).reshape(n, l2, self.c2)
        col2s, _ = _conv1d_im2col(h1, 1, b2_stride, 0)
        z2s = _run_qop_int8(col2s, self.qlayers[5], self.wht_specs[5], act_bits=act_bits).reshape(n, l2, self.c2)
        h2 = np.maximum(z2s + z2b, np.float32(0.0))

        pooled, _ = _adaptive_bins_forward(h2, self.n_bins)
        h_fc = np.maximum(
            _run_qop_int8(pooled, self.qlayers[6], self.wht_specs[6], act_bits=act_bits), np.float32(0.0)
        )
        logits = _run_qop_int8(h_fc, self.qlayers[7], self.wht_specs[7], act_bits=act_bits)
        return logits.reshape(-1) if was_2d else logits


@dataclass
class EdgeMLP:
    """Compact ReLU Edge MLP student supporting feature-aligned KD + WHT/SmoothQuant/GPTQ ONNX `qlinear`."""

    layers: list[tuple[np.ndarray, np.ndarray]]

    @property
    def n_params(self) -> int:
        return int(sum(w.size + b.size for w, b in self.layers))

    @property
    def fp32_bytes(self) -> int:
        return fp32_bytes(self.layers)

    def forward_with_features(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = np.asarray(X, dtype=np.float32)
        was_1d = h.ndim == 1
        if was_1d:
            h = h.reshape(1, -1)
        for w, b in self.layers[:-1]:
            h = np.maximum(h @ w + b, np.float32(0.0))
        w_last, b_last = self.layers[-1]
        logits = h @ w_last + b_last
        if was_1d:
            return logits.reshape(-1), h.reshape(-1)
        return logits, h

    def forward(self, X: np.ndarray) -> np.ndarray:
        return self.forward_with_features(X)[0]


@dataclass
class QuantizedEdgeMLP:
    """Outlier-rotated (`WHT` input + folded `SmoothQuant` + Cholesky `GPTQ` `W4A8`) `EdgeMLP`.

    Because input rotation `Q_0` is applied once to the input feature vector (`X_rot = X @ Q_0`)
    and inter-layer `SmoothQuant` channel balancing `diag(s_l) > 0` folds algebraically across
    `ReLU` into `(W_{l-1}, b_{l-1})` and `W_l` with ZERO extra ops, `self.qmodel` is a standard
    `QuantizedModel` that serializes byte-identically to `LFT1` AND exports end-to-end to ONNX
    `opset >= 21` `qlinear` (`MatMulInteger`, the same function as `forward_int8`)!
    """

    qmodel: QuantizedModel
    input_wht: WHTSpec

    @property
    def packed_weight_bytes(self) -> int:
        return int(self.qmodel.nbytes)

    @property
    def total_bytes_with_wht(self) -> int:
        meta = ((self.input_wht.dim + 7) // 8) + 2 * self.input_wht.dim
        return int(self.qmodel.nbytes + meta)

    def rotate_input(self, X: np.ndarray) -> np.ndarray:
        return walsh_hadamard_rotate(X, self.input_wht)

    def forward_dequant(self, X: np.ndarray) -> np.ndarray:
        return self.qmodel.forward_dequant(self.rotate_input(X))

    def forward_int8(self, X: np.ndarray, *, act_bits: int = 8) -> np.ndarray:
        return self.qmodel.forward_int8(self.rotate_input(X), act_bits=act_bits)

    def export_onnx_qlinear(self, X_cal: np.ndarray, *, opset: int = 21) -> tuple[dict[str, Any], bytes]:
        X_cal_rot = self.rotate_input(X_cal)
        graph = export_quantized_graph(
            self.qmodel, opset=opset, operator_mode="qlinear", X_cal=X_cal_rot
        )
        proto = export_quantized_onnx(
            self.qmodel, opset=opset, operator_mode="qlinear", X_cal=X_cal_rot
        )
        return graph, proto


def quantize_edge_mlp_wht_gptq(
    student: EdgeMLP,
    X_cal: np.ndarray,
    *,
    bits: int = 4,
    smooth_alpha: float = 0.5,
    seed: int = 0,
) -> QuantizedEdgeMLP:
    """Quantize `EdgeMLP` via input `WHT` + exact inter-layer `SmoothQuant` folding + Cholesky `GPTQ`."""
    work_layers = [(w.astype(np.float64, copy=True), b.astype(np.float64, copy=True)) for w, b in student.layers]
    x_cal_f32 = np.asarray(X_cal, dtype=np.float32)
    if x_cal_f32.ndim == 1:
        x_cal_f32 = x_cal_f32.reshape(1, -1)

    # 1. Exact orthogonal Walsh-Hadamard outlier rotation on Layer-0 inputs & weights
    in_spec = build_wht_spec(work_layers[0][0].shape[0], X_cal=x_cal_f32, seed=seed)
    x_rot0 = walsh_hadamard_rotate(x_cal_f32, in_spec)
    work_layers[0] = (
        rotate_linear_weights_wht(work_layers[0][0].astype(np.float32), in_spec).astype(np.float64),
        work_layers[0][1],
    )

    # 2. Exact algebraic SmoothQuant folding across hidden ReLU boundaries:
    #    ReLU(z / s) == ReLU(z) / s for s > 0 -> zero runtime ops in LFT1 / ONNX qlinear!
    h_cur = x_rot0.astype(np.float64)
    for idx in range(len(work_layers) - 1):
        w_prev, b_prev = work_layers[idx]
        w_next, b_next = work_layers[idx + 1]
        h_mid = np.maximum(h_cur @ w_prev + b_prev, 0.0)
        act_max = np.maximum(np.max(np.abs(h_mid), axis=0), 1e-4)
        w_max = np.maximum(np.max(np.abs(w_next), axis=1), 1e-4)
        s_vec = np.clip((act_max**smooth_alpha) / (w_max ** (1.0 - smooth_alpha)), 0.1, 10.0)
        work_layers[idx] = (w_prev / s_vec[None, :], b_prev / s_vec)
        work_layers[idx + 1] = (w_next * s_vec[:, None], b_next)
        h_cur = h_mid / s_vec[None, :]

    # 3. Layer-by-layer Cholesky GPTQ W4A8 quantization with calibrated int8 activation clips
    q_layers: list[QuantizedLayer] = []
    act_clips: list[float] = []
    h_cal = x_rot0.astype(np.float32)
    mode_q: Literal["symmetric", "symmetric_full"] = "symmetric_full" if bits == 4 else "symmetric"

    for idx, (w64, b64) in enumerate(work_layers):
        w_f32 = w64.astype(np.float32)
        b_f32 = b64.astype(np.float32)
        clip_val = float(np.percentile(np.abs(h_cal), 99.9) * 1.08) if h_cal.size > 0 else 1.0
        act_clips.append(max(clip_val, 1e-5))
        hq_cal, sh_cal = _quantize_activations_int8(h_cal, act_bits=8, act_clip_max=act_clips[-1])
        x_qdeq = (hq_cal.astype(np.float32) * sh_cal).astype(np.float32)

        q_codes, scale, zp = gptq_quantize_weights(
            w_f32,
            bits=bits,
            X_cal=x_qdeq,
            per_channel=True,
            mode=mode_q,
            clip_search="activation_mse",
        )
        packed = pack_4bit(q_codes) if bits == 4 else np.ascontiguousarray(q_codes, dtype=np.int8)
        ql = QuantizedLayer(
            packed_weights=packed,  # type: ignore[arg-type]
            scale=np.asarray(scale, dtype=np.float32),
            bias=b_f32,
            shape=(w_f32.shape[0], w_f32.shape[1]),
            bits=bits,
            per_channel=True,
            mode=mode_q,
            zero_point=zp,
        )
        q_layers.append(ql)
        if idx < len(work_layers) - 1:
            w_deq, b_deq = ql.dequantize()
            h_cal = np.maximum(x_qdeq @ w_deq + b_deq, np.float32(0.0))

    qm = QuantizedModel(
        layers=q_layers,
        activation="relu",
        calibrated_act_clip_max=tuple(act_clips),
    )
    return QuantizedEdgeMLP(qmodel=qm, input_wht=in_spec)


def verify_onnx_qlinear_parity(
    qmodel: QuantizedModel,
    X_cal: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    ref_preds: np.ndarray,
    *,
    opset: int = 21,
) -> dict[str, Any]:
    """Export `qmodel` to `LFT1` + `ONNX opset >= 21 qlinear` and verify reference + ORT parity."""
    lft1_blob = to_binary_buffer(qmodel)
    expected_lft1 = compute_binary_header_bytes(len(qmodel.layers)) + qmodel.nbytes
    if len(lft1_blob) != expected_lft1:
        raise AssertionError(f"LFT1 byte size mismatch: {len(lft1_blob)} != {expected_lft1}.")
    reloaded = from_binary_buffer(lft1_blob)
    # LFT1 stores weights only; the static activation clips that define `forward_int8` travel with
    # the model so the exported graph is the same function (#48).
    reloaded = replace(reloaded, calibrated_act_clip_max=qmodel.calibrated_act_clip_max)

    graph_spec = export_quantized_graph(
        reloaded, opset=opset, operator_mode="qlinear", X_cal=X_cal
    )
    proto_bytes = export_quantized_onnx(
        reloaded, opset=opset, operator_mode="qlinear", X_cal=X_cal
    )
    py_logits = evaluate_quantized_graph(graph_spec, X_eval)
    py_preds = py_logits.argmax(axis=1)
    py_acc = float((py_preds == y_eval).mean())
    py_agree = float((py_preds == ref_preds).mean())

    ort_acc: float | None = None
    ort_agree: float | None = None
    ort_py_exact: bool | None = None
    try:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(proto_bytes, sess_options=so, providers=["CPUExecutionProvider"])
        ort_logits = sess.run(None, {"input": np.asarray(X_eval, dtype=np.float32)})[0]
        ort_preds = ort_logits.argmax(axis=1)
        ort_acc = float((ort_preds == y_eval).mean())
        ort_agree = float((ort_preds == ref_preds).mean())
        ort_py_exact = bool(np.allclose(ort_logits, py_logits, atol=1e-4))
    except ImportError:  # pragma: no cover
        pass

    eff_acc = ort_acc if ort_acc is not None else py_acc
    eff_agree = ort_agree if ort_agree is not None else py_agree
    return {
        "opset": int(opset),
        "lft1_total_bytes": int(len(lft1_blob)),
        "onnx_proto_bytes": int(len(proto_bytes)),
        "qlinear_test_acc": round(eff_acc, 4),
        "qlinear_top1_agreement_with_w4a8": round(eff_agree, 4),
        "py_graph_test_acc": round(py_acc, 4),
        "graph_is_forward_int8": not any(n["op_type"] == "QLinearMatMul" for n in graph_spec["nodes"]),
        "ort_executed": ort_acc is not None,
        "ort_py_allclose": ort_py_exact,
    }


# ============================================================================
# 4. GPU / CPU Training & Feature-Aligned Knowledge Distillation Routines
# ============================================================================


def resolve_compute_device(requested: str = "auto") -> tuple[str, str]:
    """Return `(device_str, hardware_name)` (`'cuda'` + GPU model when available, else `'cpu'`)."""
    if HAS_TORCH and requested in ("auto", "cuda") and torch.cuda.is_available():
        idx = torch.cuda.current_device()
        return "cuda", str(torch.cuda.get_device_name(idx))
    if requested == "cuda" and (not HAS_TORCH or not torch.cuda.is_available()):
        raise RuntimeError("Requested device='cuda', but torch.cuda.is_available() is False.")
    from .runtime import cpu_model

    return "cpu", cpu_model()


def _seed_everything(seed: int) -> np.random.Generator:
    rng = np.random.default_rng(seed)
    if HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    return rng


def _compute_balanced_class_weights(y_tr: np.ndarray, n_classes: int, power: float = 0.35) -> np.ndarray:
    """Gentle inverse-frequency class weights `(N / (C * n_c))^power` preventing majority collapse."""
    counts = np.bincount(np.asarray(y_tr, dtype=np.int64), minlength=n_classes).astype(np.float64)
    present = counts > 0
    weights = np.ones(n_classes, dtype=np.float64)
    if np.any(present):
        mean_cnt = float(np.mean(counts[present]))
        raw = np.power(mean_cnt / np.maximum(counts, 1.0), power)
        weights = np.where(present, np.clip(raw, 0.6, 2.0), 1.0)
        weights /= float(np.mean(weights[present]))
    return weights.astype(np.float32)


def train_multiscale_spectral_teacher(
    X_ch_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    X_aux_tr: np.ndarray | None = None,
    X_ch_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    X_aux_val: np.ndarray | None = None,
    n_classes: int,
    modality: str = "spectroscopy",
    epochs: int = 120,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-3,
    mixup_alpha: float = 0.30,
    label_smoothing: float = 0.03,
    device: str = "auto",
    seed: int = 0,
) -> tuple[Any, dict[str, np.ndarray], TrainingDiagnostics]:
    """Train `MultiScaleSpectralTeacher1D` with cosine-annealed `AdamW` + spectral `Mixup` on GPU/CPU.

    Returns `(teacher_model, {"logits_tr": ..., "feats_tr": ..., "logits_val": ..., "feats_val": ...}, diag)`.
    """
    if not HAS_TORCH:  # pragma: no cover
        from sklearn.neural_network import MLPClassifier

        from .datasets import _expand_teacher_logits_to_n_classes
        from .distill import fit_sklearn_mlp

        flat_tr = np.hstack([X_ch_tr.mean(axis=2), X_ch_tr.max(axis=2), X_ch_tr.std(axis=2)])
        if X_aux_tr is not None:
            flat_tr = np.hstack([flat_tr, X_aux_tr])
        clf = MLPClassifier(hidden_layer_sizes=(512, 256, 128), max_iter=max(1, epochs), random_state=seed)
        diag_fb = fit_sklearn_mlp(clf, flat_tr, y_tr)
        t_layers, _ = _expand_teacher_logits_to_n_classes(clf, flat_tr, n_classes)
        fb_teacher = MultiScaleSpectralTeacher1D(
            seq_len=int(X_ch_tr.shape[2]), n_classes=n_classes, layers=t_layers,
            in_channels=int(X_ch_tr.shape[1]), aux_dim=int(X_aux_tr.shape[1]) if X_aux_tr is not None else 0,
        )
        lg_tr, ft_tr = fb_teacher.forward_with_features(X_ch_tr, X_aux_tr)
        cache_fb: dict[str, np.ndarray] = {"logits_tr": lg_tr, "feats_tr": ft_tr}
        if X_ch_val is not None:
            lg_v, ft_v = fb_teacher.forward_with_features(X_ch_val, X_aux_val)
            cache_fb["logits_val"] = lg_v
            cache_fb["feats_val"] = ft_v
        return fb_teacher, cache_fb, diag_fb

    dev_str, _ = resolve_compute_device(device)
    dev = torch.device(dev_str)
    rng = _seed_everything(seed)

    n_samples, c_in, seq_len = X_ch_tr.shape
    aux_dim = int(X_aux_tr.shape[1]) if X_aux_tr is not None else 0
    eff_bsz = min(int(batch_size), max(8, n_samples // 4)) if n_samples < 160 else int(batch_size)
    if n_samples >= 4096:
        eff_bsz = max(eff_bsz, 192)

    teacher = MultiScaleSpectralTeacher1D(
        seq_len=seq_len,
        n_classes=n_classes,
        in_channels=c_in,
        aux_dim=aux_dim,
    ).to(dev)

    x_tr_t = torch.as_tensor(X_ch_tr, dtype=torch.float32, device=dev)
    y_tr_t = torch.as_tensor(y_tr, dtype=torch.long, device=dev)
    x_aux_tr_t = torch.as_tensor(X_aux_tr, dtype=torch.float32, device=dev) if X_aux_tr is not None else None

    has_val = X_ch_val is not None and y_val is not None and len(y_val) > 0
    x_val_t = torch.as_tensor(X_ch_val, dtype=torch.float32, device=dev) if has_val else None
    y_val_t = torch.as_tensor(y_val, dtype=torch.long, device=dev) if has_val else None
    x_aux_val_t = (
        torch.as_tensor(X_aux_val, dtype=torch.float32, device=dev)
        if (has_val and X_aux_val is not None)
        else None
    )

    cls_w = torch.as_tensor(_compute_balanced_class_weights(y_tr, n_classes), dtype=torch.float32, device=dev)
    optimizer = torch.optim.AdamW(teacher.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)

    allow_shift_jitter = (modality in SPECTRAL_SHIFT_MODALITIES) and (seq_len >= 64)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 101)

    best_score = -float("inf")
    best_val_acc = -float("inf")
    last_improve = 0
    best_state = copy.deepcopy(teacher.state_dict())
    final_loss = float("nan")

    for epoch in range(1, epochs + 1):
        teacher.train()
        perm = torch.randperm(n_samples, generator=gen).to(dev)
        epoch_loss = 0.0

        for start in range(0, n_samples, eff_bsz):
            idx = perm[start : start + eff_bsz]
            xb = x_tr_t[idx]
            yb = y_tr_t[idx]
            ab = x_aux_tr_t[idx] if x_aux_tr_t is not None else None
            nb = int(idx.numel())

            if allow_shift_jitter and nb >= 4:
                shift = int(rng.integers(-1, 2))
                if shift == 1:
                    xb = torch.cat([xb[:, :, :1], xb[:, :, :-1]], dim=2)
                elif shift == -1:
                    xb = torch.cat([xb[:, :, 1:], xb[:, :, -1:]], dim=2)

            # One-hot targets with mild label smoothing + Beta(alpha, alpha) spectral Mixup
            y_onehot = F.one_hot(yb, num_classes=n_classes).to(torch.float32)
            if label_smoothing > 0.0:
                y_onehot = (1.0 - label_smoothing) * y_onehot + (label_smoothing / float(n_classes))

            if mixup_alpha > 0.0 and nb >= 4:
                lam = float(rng.beta(mixup_alpha, mixup_alpha))
                lam = max(lam, 1.0 - lam)
                mix_perm = torch.randperm(nb, generator=gen).to(dev)
                xb = lam * xb + (1.0 - lam) * xb[mix_perm]
                if ab is not None:
                    ab = lam * ab + (1.0 - lam) * ab[mix_perm]
                y_onehot = lam * y_onehot + (1.0 - lam) * y_onehot[mix_perm]

            optimizer.zero_grad(set_to_none=True)
            logits = teacher(xb, ab)
            log_probs = F.log_softmax(logits, dim=-1)
            loss = -torch.mean(torch.sum(y_onehot * log_probs * cls_w[None, :], dim=-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), max_norm=2.5)
            optimizer.step()
            epoch_loss += float(loss.detach().item()) * nb

        scheduler.step()
        final_loss = epoch_loss / float(n_samples)

        if has_val and x_val_t is not None and y_val_t is not None:
            val_every = 2 if n_samples >= 2048 else 1
            if epoch == 1 or epoch == epochs or (epoch % val_every == 0):
                teacher.eval()
                with torch.inference_mode():
                    v_logits = _batched_teacher_forward(teacher, x_val_t, x_aux_val_t, batch_size=256)[0]
                    v_acc = float((v_logits.argmax(dim=-1) == y_val_t).to(torch.float32).mean().item())
                    v_ce = float(F.cross_entropy(v_logits, y_val_t).item())
                    score = v_acc - 1e-4 * v_ce
                    if v_acc > best_val_acc + 1e-6:
                        best_val_acc = v_acc
                        last_improve = epoch
                    if score >= best_score:
                        best_score = score
                        best_state = copy.deepcopy(teacher.state_dict())
                if epochs >= 60 and epoch >= max(36, epochs // 3) and (epoch - last_improve) >= max(24, epochs // 3):
                    epochs_run = epoch
                    break
        else:
            best_state = copy.deepcopy(teacher.state_dict())
            last_improve = epoch
    else:
        epochs_run = epochs

    teacher.load_state_dict(best_state)
    teacher.eval()
    with torch.inference_mode():
        logits_tr_t, feats_tr_t = _batched_teacher_forward(teacher, x_tr_t, x_aux_tr_t, batch_size=256)
        cache: dict[str, np.ndarray] = {
            "logits_tr": logits_tr_t.cpu().numpy().astype(np.float32),
            "feats_tr": feats_tr_t.cpu().numpy().astype(np.float32),
        }
        if has_val and x_val_t is not None:
            logits_val_t, feats_val_t = _batched_teacher_forward(teacher, x_val_t, x_aux_val_t, batch_size=256)
            cache["logits_val"] = logits_val_t.cpu().numpy().astype(np.float32)
            cache["feats_val"] = feats_val_t.cpu().numpy().astype(np.float32)

    stag = max(3, min(15, epochs // 8))
    converged = bool(epochs_run < epochs or (epochs > stag and (epochs_run - last_improve) >= stag))
    return teacher, cache, TrainingDiagnostics(n_iter=epochs_run, final_loss=float(final_loss), converged=converged)


def _batched_teacher_forward(
    teacher: Any,
    x_ch: "torch.Tensor",
    x_aux: "torch.Tensor | None" = None,
    *,
    batch_size: int = 256,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    logits_list = []
    feats_list = []
    n = int(x_ch.shape[0])
    for s in range(0, n, batch_size):
        xa = x_aux[s : s + batch_size] if x_aux is not None else None
        lg, ft = teacher.forward_with_features(x_ch[s : s + batch_size], xa)
        logits_list.append(lg)
        feats_list.append(ft)
    return torch.cat(logits_list, dim=0), torch.cat(feats_list, dim=0)


def predict_teacher_numpy(
    teacher: Any,
    X_ch: np.ndarray,
    X_aux: np.ndarray | None = None,
    *,
    device: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    if not HAS_TORCH:  # pragma: no cover
        return teacher.forward_with_features(X_ch, X_aux)
    dev_str, _ = resolve_compute_device(device)
    dev = torch.device(dev_str)
    teacher.eval()
    with torch.no_grad():
        xt = torch.as_tensor(X_ch, dtype=torch.float32, device=dev)
        at = torch.as_tensor(X_aux, dtype=torch.float32, device=dev) if X_aux is not None else None
        lg, ft = _batched_teacher_forward(teacher, xt, at, batch_size=256)
    return lg.cpu().numpy().astype(np.float32), ft.cpu().numpy().astype(np.float32)


def distill_edge_mlp_gpu(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    teacher_logits_tr: np.ndarray | None = None,
    teacher_feats_tr: np.ndarray | None = None,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    hidden_sizes: tuple[int, ...] = (96, 64),
    n_classes: int,
    temperature: float = 4.0,
    alpha: float = 0.25,
    beta_feat: float = 0.20,
    epochs: int = 160,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    weight_decay: float = 1e-3,
    device: str = "auto",
    seed: int = 0,
) -> tuple[EdgeMLP, TrainingDiagnostics]:
    """Train `EdgeMLP` via `T^2 * KL + alpha * CE + beta * cosine_feature_loss` (or `alpha=1, beta=0` CE control)."""
    if not HAS_TORCH:  # pragma: no cover
        layers_np, diag_np = _distill_edge_mlp_numpy_fallback(
            X_tr, y_tr, teacher_logits_tr, X_val=X_val, y_val=y_val,
            hidden_sizes=hidden_sizes, n_classes=n_classes, temperature=temperature,
            alpha=alpha, epochs=epochs, batch_size=batch_size, lr=lr, weight_decay=weight_decay, seed=seed,
        )
        return EdgeMLP(layers=layers_np), diag_np

    dev_str, _ = resolve_compute_device(device)
    dev = torch.device(dev_str)
    _seed_everything(seed)

    n_samples, d_in = X_tr.shape
    eff_bsz = min(int(batch_size), max(8, n_samples // 4)) if n_samples < 160 else int(batch_size)
    if n_samples >= 4096:
        eff_bsz = max(eff_bsz, 192)

    dims = [d_in, *hidden_sizes, n_classes]
    linears = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]).to(dev)
    for idx, lin in enumerate(linears):
        nn.init.kaiming_normal_(lin.weight, nonlinearity="relu" if idx < len(linears) - 1 else "linear")
        nn.init.zeros_(lin.bias)

    use_kl = teacher_logits_tr is not None and alpha < 1.0
    use_feat = teacher_feats_tr is not None and beta_feat > 0.0
    feat_proj: nn.Linear | None = None
    params = list(linears.parameters())
    if use_feat and teacher_feats_tr is not None:
        feat_proj = nn.Linear(hidden_sizes[-1], int(teacher_feats_tr.shape[1]), bias=False).to(dev)
        params.extend(feat_proj.parameters())

    x_tr_t = torch.as_tensor(X_tr, dtype=torch.float32, device=dev)
    y_tr_t = torch.as_tensor(y_tr, dtype=torch.long, device=dev)
    p_t_tr = (
        F.softmax(torch.as_tensor(teacher_logits_tr, dtype=torch.float32, device=dev) / float(temperature), dim=-1)
        if use_kl and teacher_logits_tr is not None
        else None
    )
    f_t_tr = (
        F.normalize(torch.as_tensor(teacher_feats_tr, dtype=torch.float32, device=dev), dim=-1)
        if use_feat and teacher_feats_tr is not None
        else None
    )

    has_val = X_val is not None and y_val is not None and len(y_val) > 0
    x_val_t = torch.as_tensor(X_val, dtype=torch.float32, device=dev) if has_val else None
    y_val_t = torch.as_tensor(y_val, dtype=torch.long, device=dev) if has_val else None

    cls_w = torch.as_tensor(_compute_balanced_class_weights(y_tr, n_classes), dtype=torch.float32, device=dev)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 303)

    best_score = -float("inf")
    best_val_acc = -float("inf")
    last_improve = 0
    best_state = copy.deepcopy(linears.state_dict())
    final_loss = float("nan")

    def _fwd(x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = x_in
        for lin in linears[:-1]:
            h = F.relu(lin(h))
        return linears[-1](h), h

    for epoch in range(1, epochs + 1):
        linears.train()
        perm = torch.randperm(n_samples, generator=gen).to(dev)
        epoch_loss = 0.0

        for start in range(0, n_samples, eff_bsz):
            idx = perm[start : start + eff_bsz]
            xb = x_tr_t[idx]
            yb = y_tr_t[idx]
            nb = int(idx.numel())

            optimizer.zero_grad(set_to_none=True)
            z_s, f_s = _fwd(xb)
            ce_loss = F.cross_entropy(z_s, yb, weight=cls_w)

            loss = ce_loss if not use_kl else float(alpha) * ce_loss
            if use_kl and p_t_tr is not None:
                log_q_t = F.log_softmax(z_s / float(temperature), dim=-1)
                kl_loss = (float(temperature) ** 2) * F.kl_div(log_q_t, p_t_tr[idx], reduction="batchmean")
                loss = loss + float(1.0 - alpha) * kl_loss
            if use_feat and feat_proj is not None and f_t_tr is not None:
                proj_s = F.normalize(feat_proj(f_s), dim=-1)
                cos_loss = 1.0 - torch.sum(proj_s * f_t_tr[idx], dim=-1).mean()
                loss = loss + float(beta_feat) * cos_loss

            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().item()) * nb

        scheduler.step()
        final_loss = epoch_loss / float(n_samples)

        if has_val and x_val_t is not None and y_val_t is not None:
            linears.eval()
            with torch.no_grad():
                v_logits, _ = _fwd(x_val_t)
                v_acc = float((v_logits.argmax(dim=-1) == y_val_t).to(torch.float32).mean().item())
                v_ce = float(F.cross_entropy(v_logits, y_val_t).item())
                score = v_acc - 1e-4 * v_ce
                if v_acc > best_val_acc + 1e-6:
                    best_val_acc = v_acc
                    last_improve = epoch
                if score >= best_score:
                    best_score = score
                    best_state = copy.deepcopy(linears.state_dict())
        else:
            best_state = copy.deepcopy(linears.state_dict())
            last_improve = epoch

    linears.load_state_dict(best_state)
    exported_layers = [
        (
            lin.weight.detach().cpu().numpy().T.astype(np.float32, copy=True),
            lin.bias.detach().cpu().numpy().astype(np.float32, copy=True),
        )
        for lin in linears
    ]
    stag = max(3, min(15, epochs // 8))
    converged = bool(epochs > stag and (epochs - last_improve) >= stag)
    return EdgeMLP(layers=exported_layers), TrainingDiagnostics(
        n_iter=epochs, final_loss=float(final_loss), converged=converged
    )


def _distill_edge_mlp_numpy_fallback(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    teacher_logits_tr: np.ndarray | None,
    *,
    X_val: np.ndarray | None,
    y_val: np.ndarray | None,
    hidden_sizes: tuple[int, ...],
    n_classes: int,
    temperature: float,
    alpha: float,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], TrainingDiagnostics]:  # pragma: no cover
    from .distill import distill_kl_student

    t_log = (
        teacher_logits_tr
        if teacher_logits_tr is not None
        else np.zeros((len(X_tr), n_classes), dtype=np.float32)
    )
    eff_alpha = 1.0 if teacher_logits_tr is None else alpha
    return distill_kl_student(
        X_tr, y_tr, t_log, X_val=X_val, y_val=y_val, hidden_sizes=hidden_sizes,
        temperature=temperature, alpha=eff_alpha, lr=lr, weight_decay=weight_decay,
        batch_size=batch_size, epochs=epochs, seed=seed,
    )


def distill_spectral_student1d_gpu(
    X_ch_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    teacher_logits_tr: np.ndarray | None = None,
    teacher_feats_tr: np.ndarray | None = None,
    X_ch_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    n_classes: int,
    c1: int = 32,
    c2: int = 48,
    head_dim: int = 64,
    n_bins: int = 4,
    temperature: float = 4.0,
    alpha: float = 0.25,
    beta_feat: float = 0.20,
    epochs: int = 140,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    weight_decay: float = 8e-4,
    device: str = "auto",
    seed: int = 0,
) -> tuple[SpectralStudent1D, TrainingDiagnostics]:
    """Distill `SpectralStudent1D` on GPU/CPU via `T^2 * KL + alpha * CE + beta * cosine_feature_loss`."""
    if not HAS_TORCH:  # pragma: no cover
        from .frontier import train_spectral_resnet1d

        x0 = X_ch_tr[:, 0, :]
        xv0 = X_ch_val[:, 0, :] if X_ch_val is not None else None
        res1d, diag1d = train_spectral_resnet1d(
            x0, y_tr, teacher_logits_tr=teacher_logits_tr, X_val=xv0, y_val=y_val,
            c1=c1, c2=c2, head_dim=head_dim, n_bins=n_bins, temperature=temperature,
            alpha=alpha, lr=lr, weight_decay=weight_decay, batch_size=batch_size,
            epochs=min(epochs, 60), seed=seed,
        )
        c_in_fb = int(X_ch_tr.shape[1])
        w0_1c, b0_1c = res1d.layers[0]  # (5, c1)
        w0_mc = np.zeros((5 * c_in_fb, c1), dtype=np.float32)
        w0_mc[0::c_in_fb, :] = w0_1c
        w2_3k, b2_3k = res1d.layers[2]  # (3*c1, c1) -> center tap (c1, c1)
        w4_3k, b4_3k = res1d.layers[4]  # (3*c2, c2) -> center tap (c2, c2)
        fb_layers = [
            (w0_mc, b0_1c),
            res1d.layers[1],
            (w2_3k[c1 : 2 * c1, :].copy(), b2_3k),
            res1d.layers[3],
            (w4_3k[c2 : 2 * c2, :].copy(), b4_3k),
            res1d.layers[5],
            res1d.layers[6],
            res1d.layers[7],
        ]
        return (
            SpectralStudent1D(
                in_channels=c_in_fb, seq_len=int(X_ch_tr.shape[2]), n_classes=n_classes,
                stem_stride=res1d.stem_stride, c1=c1, c2=c2, head_dim=head_dim,
                n_bins=n_bins, layers=fb_layers,
            ),
            diag1d,
        )

    dev_str, _ = resolve_compute_device(device)
    dev = torch.device(dev_str)
    _seed_everything(seed)

    n_samples, c_in, seq_len = X_ch_tr.shape
    stem_stride = max(1, (seq_len + 95) // 96)
    l0 = (seq_len + 4 - 5) // stem_stride + 1
    b2_stride = 2 if l0 >= 8 else 1
    pooled_dim = c2 * (2 + n_bins)

    eff_bsz = min(int(batch_size), max(8, n_samples // 4)) if n_samples < 160 else int(batch_size)
    if n_samples >= 4096:
        eff_bsz = max(eff_bsz, 192)

    class _TorchSpectralStudent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Conv1d(c_in, c1, kernel_size=5, stride=stem_stride, padding=2)
            self.b1_c1 = nn.Conv1d(c1, c1, kernel_size=5, stride=1, padding=2)
            self.b1_pw = nn.Conv1d(c1, c1, kernel_size=1, stride=1, padding=0)
            self.b2_c1 = nn.Conv1d(c1, c2, kernel_size=5, stride=b2_stride, padding=2)
            self.b2_pw = nn.Conv1d(c2, c2, kernel_size=1, stride=1, padding=0)
            self.b2_sk = nn.Conv1d(c1, c2, kernel_size=1, stride=b2_stride, padding=0)
            self.fc1 = nn.Linear(pooled_dim, head_dim)
            self.fc2 = nn.Linear(head_dim, n_classes)

            with torch.no_grad():
                self.b1_pw.weight.mul_(0.5)
                self.b2_pw.weight.mul_(0.5)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h0 = F.relu(self.stem(x))
            h1 = F.relu(h0 + self.b1_pw(F.relu(self.b1_c1(h0))))
            h2 = F.relu(self.b2_sk(h1) + self.b2_pw(F.relu(self.b2_c1(h1))))
            length = h2.shape[-1]
            bins = []
            for b_i in range(n_bins):
                s0 = min((b_i * length) // n_bins, length - 1)
                s1 = min(max(s0 + 1, ((b_i + 1) * length) // n_bins), length)
                bins.append(h2[:, :, s0:s1].mean(dim=-1))
            pooled = torch.cat([h2.mean(dim=-1), h2.amax(dim=-1), *bins], dim=1)
            f_s = F.relu(self.fc1(pooled))
            return self.fc2(f_s), f_s

    net = _TorchSpectralStudent().to(dev)
    use_kl = teacher_logits_tr is not None and alpha < 1.0
    use_feat = teacher_feats_tr is not None and beta_feat > 0.0
    params = list(net.parameters())
    feat_proj: nn.Linear | None = None
    if use_feat and teacher_feats_tr is not None:
        feat_proj = nn.Linear(head_dim, int(teacher_feats_tr.shape[1]), bias=False).to(dev)
        params.extend(feat_proj.parameters())

    x_tr_t = torch.as_tensor(X_ch_tr, dtype=torch.float32, device=dev)
    y_tr_t = torch.as_tensor(y_tr, dtype=torch.long, device=dev)
    p_t_tr = (
        F.softmax(torch.as_tensor(teacher_logits_tr, dtype=torch.float32, device=dev) / float(temperature), dim=-1)
        if use_kl and teacher_logits_tr is not None
        else None
    )
    f_t_tr = (
        F.normalize(torch.as_tensor(teacher_feats_tr, dtype=torch.float32, device=dev), dim=-1)
        if use_feat and teacher_feats_tr is not None
        else None
    )

    has_val = X_ch_val is not None and y_val is not None and len(y_val) > 0
    x_val_t = torch.as_tensor(X_ch_val, dtype=torch.float32, device=dev) if has_val else None
    y_val_t = torch.as_tensor(y_val, dtype=torch.long, device=dev) if has_val else None

    cls_w = torch.as_tensor(_compute_balanced_class_weights(y_tr, n_classes), dtype=torch.float32, device=dev)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 509)

    best_score = -float("inf")
    best_val_acc = -float("inf")
    last_improve = 0
    best_state = copy.deepcopy(net.state_dict())
    final_loss = float("nan")

    for epoch in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n_samples, generator=gen).to(dev)
        epoch_loss = 0.0

        for start in range(0, n_samples, eff_bsz):
            idx = perm[start : start + eff_bsz]
            xb = x_tr_t[idx]
            yb = y_tr_t[idx]
            nb = int(idx.numel())

            optimizer.zero_grad(set_to_none=True)
            z_s, f_s = net(xb)
            ce_loss = F.cross_entropy(z_s, yb, weight=cls_w)
            loss = ce_loss if not use_kl else float(alpha) * ce_loss

            if use_kl and p_t_tr is not None:
                log_q_t = F.log_softmax(z_s / float(temperature), dim=-1)
                kl_loss = (float(temperature) ** 2) * F.kl_div(log_q_t, p_t_tr[idx], reduction="batchmean")
                loss = loss + float(1.0 - alpha) * kl_loss
            if use_feat and feat_proj is not None and f_t_tr is not None:
                proj_s = F.normalize(feat_proj(f_s), dim=-1)
                cos_loss = 1.0 - torch.sum(proj_s * f_t_tr[idx], dim=-1).mean()
                loss = loss + float(beta_feat) * cos_loss

            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().item()) * nb

        scheduler.step()
        final_loss = epoch_loss / float(n_samples)

        if has_val and x_val_t is not None and y_val_t is not None:
            val_every = 2 if n_samples >= 2048 else 1
            if epoch == 1 or epoch == epochs or (epoch % val_every == 0):
                net.eval()
                with torch.inference_mode():
                    v_logits_list = [net(x_val_t[s : s + 256])[0] for s in range(0, int(x_val_t.shape[0]), 256)]
                    v_logits = torch.cat(v_logits_list, dim=0)
                    v_acc = float((v_logits.argmax(dim=-1) == y_val_t).to(torch.float32).mean().item())
                    v_ce = float(F.cross_entropy(v_logits, y_val_t).item())
                    score = v_acc - 1e-4 * v_ce
                    if v_acc > best_val_acc + 1e-6:
                        best_val_acc = v_acc
                        last_improve = epoch
                    if score >= best_score:
                        best_score = score
                        best_state = copy.deepcopy(net.state_dict())
                if epochs >= 60 and epoch >= max(36, epochs // 3) and (epoch - last_improve) >= max(24, epochs // 3):
                    s1d_epochs_run = epoch
                    break
        else:
            best_state = copy.deepcopy(net.state_dict())
            last_improve = epoch
    else:
        s1d_epochs_run = epochs

    net.load_state_dict(best_state)

    def _conv_to_im2col_wb(conv_mod: nn.Conv1d) -> tuple[np.ndarray, np.ndarray]:
        # PyTorch Conv1d weight: (C_out, C_in, K) -> _conv1d_im2col expects (K * C_in, C_out)!
        w_t = conv_mod.weight.detach().cpu().numpy()  # (C_out, C_in, K)
        c_out_m, c_in_m, k_m = w_t.shape
        w_col = np.ascontiguousarray(w_t.transpose(2, 1, 0).reshape(k_m * c_in_m, c_out_m), dtype=np.float32)
        b_col = np.ascontiguousarray(conv_mod.bias.detach().cpu().numpy(), dtype=np.float32)
        return w_col, b_col

    def _lin_to_wb(lin_mod: nn.Linear) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.ascontiguousarray(lin_mod.weight.detach().cpu().numpy().T, dtype=np.float32),
            np.ascontiguousarray(lin_mod.bias.detach().cpu().numpy(), dtype=np.float32),
        )

    layers_out = [
        _conv_to_im2col_wb(net.stem),
        _conv_to_im2col_wb(net.b1_c1),
        _conv_to_im2col_wb(net.b1_pw),
        _conv_to_im2col_wb(net.b2_c1),
        _conv_to_im2col_wb(net.b2_pw),
        _conv_to_im2col_wb(net.b2_sk),
        _lin_to_wb(net.fc1),
        _lin_to_wb(net.fc2),
    ]
    stag = max(3, min(15, epochs // 8))
    converged = bool(s1d_epochs_run < epochs or (epochs > stag and (s1d_epochs_run - last_improve) >= stag))
    return (
        SpectralStudent1D(
            in_channels=c_in,
            seq_len=seq_len,
            n_classes=n_classes,
            stem_stride=stem_stride,
            c1=c1,
            c2=c2,
            head_dim=head_dim,
            n_bins=n_bins,
            layers=layers_out,
        ),
        TrainingDiagnostics(n_iter=s1d_epochs_run, final_loss=float(final_loss), converged=converged),
    )


def prepare_raw_splits(
    dataset: LoadedEdgeDataset,
    *,
    split_mode: Literal["random", "temporal"] = "random",
    test_size: float = 0.25,
    val_fraction_of_dev: float = 0.20,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return raw unnormalized `(X_tr, y_tr, X_val, y_val, X_te, y_te)` matching `prepare_distill_quantize_splits`."""
    from .datasets import _safe_split_arrays

    if split_mode not in ("random", "temporal"):
        raise ValueError(f"Unsupported split_mode {split_mode!r}; expected 'random' or 'temporal'.")

    if split_mode == "temporal":
        if not dataset.spec.has_temporal_drift_batches or dataset.batch_ids is None:
            raise ValueError(f"Dataset {dataset.spec.dataset_id!r} has no batch_ids for temporal split.")
        unique_batches = sorted(int(b) for b in np.unique(dataset.batch_ids))
        if len(unique_batches) < 2:
            raise ValueError(f"Need >= 2 batches for temporal split, got {unique_batches}.")
        n_total_classes = len(np.unique(dataset.y))
        k_dev = max(1, min(len(unique_batches) - 1, int(round(len(unique_batches) * (1.0 - test_size)))))
        while k_dev < len(unique_batches) - 1:
            if len(np.unique(dataset.y[np.isin(dataset.batch_ids, unique_batches[:k_dev])])) >= n_total_classes:
                break
            k_dev += 1
        dev_batches = unique_batches[:k_dev]
        te_batches = unique_batches[k_dev:]
        dev_mask = np.isin(dataset.batch_ids, dev_batches)
        te_mask = np.isin(dataset.batch_ids, te_batches)
        X_te_raw, y_te = dataset.X[te_mask], dataset.y[te_mask]

        if len(dev_batches) >= 2:
            tr_cand_mask = np.isin(dataset.batch_ids, dev_batches[:-1])
            val_cand_mask = np.isin(dataset.batch_ids, [dev_batches[-1]])
            if len(np.unique(dataset.y[tr_cand_mask])) >= len(np.unique(dataset.y[dev_mask])) and np.any(val_cand_mask):
                X_tr_raw, y_tr = dataset.X[tr_cand_mask], dataset.y[tr_cand_mask]
                X_val_raw, y_val = dataset.X[val_cand_mask], dataset.y[val_cand_mask]
            else:
                X_tr_raw, X_val_raw, y_tr, y_val = _safe_split_arrays(
                    dataset.X[dev_mask], dataset.y[dev_mask], test_size=val_fraction_of_dev, seed=seed
                )
        else:
            X_tr_raw, X_val_raw, y_tr, y_val = _safe_split_arrays(
                dataset.X[dev_mask], dataset.y[dev_mask], test_size=val_fraction_of_dev, seed=seed
            )
    else:
        if (
            dataset.predefined_split is not None
            and seed == 0
            and np.any(dataset.predefined_split == 0)
            and np.any(dataset.predefined_split == 1)
        ):
            dev_mask = dataset.predefined_split == 0
            te_mask = dataset.predefined_split == 1
            X_dev, y_dev = dataset.X[dev_mask], dataset.y[dev_mask]
            X_te_raw, y_te = dataset.X[te_mask], dataset.y[te_mask]
        else:
            X_dev, X_te_raw, y_dev, y_te = _safe_split_arrays(
                dataset.X, dataset.y, test_size=test_size, seed=seed
            )
        X_tr_raw, X_val_raw, y_tr, y_val = _safe_split_arrays(
            X_dev, y_dev, test_size=val_fraction_of_dev, seed=seed
        )

    return (
        np.ascontiguousarray(X_tr_raw, dtype=np.float32),
        np.ascontiguousarray(y_tr, dtype=np.int64),
        np.ascontiguousarray(X_val_raw, dtype=np.float32),
        np.ascontiguousarray(y_val, dtype=np.int64),
        np.ascontiguousarray(X_te_raw, dtype=np.float32),
        np.ascontiguousarray(y_te, dtype=np.int64),
    )


def build_edge_mlp_features(
    front: SavitzkyGolaySNVTransform,
    X_tr_raw: np.ndarray,
    X_val_raw: np.ndarray,
    X_te_raw: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[np.ndarray, np.ndarray, np.ndarray],
    DeterministicFeatureNormalizer,
]:
    """Per-sample 6-channel front-end plus the `EdgeMLP` feature vectors used by Wave 8.

    Returns the raw channel stacks `(X_ch_tr, X_ch_val, X_ch_te)`, `(F_tr, F_val, F_te)` (compact
    per-sample edge physics features with train-only z-scoring, clipped to `[-8, 8]` for static
    ONNX qlinear) and the fitted edge-feature normalizer.
    """
    X_ch_tr_raw = front.transform_multiscale_channels(X_tr_raw)
    X_ch_val_raw = front.transform_multiscale_channels(X_val_raw)
    X_ch_te_raw = front.transform_multiscale_channels(X_te_raw)
    F_tr_raw = front.transform_edge_features(X_tr_raw, precomputed_ch6=X_ch_tr_raw)
    F_val_raw = front.transform_edge_features(X_val_raw, precomputed_ch6=X_ch_val_raw)
    F_te_raw = front.transform_edge_features(X_te_raw, precomputed_ch6=X_ch_te_raw)
    edge_norm = DeterministicFeatureNormalizer(kind="zscore").fit(F_tr_raw)
    feats = tuple(
        np.ascontiguousarray(np.clip(edge_norm.transform(F_raw), -8.0, 8.0), dtype=np.float32)
        for F_raw in (F_tr_raw, F_val_raw, F_te_raw)
    )
    return X_ch_tr_raw, X_ch_val_raw, X_ch_te_raw, feats, edge_norm  # type: ignore[return-value]


def run_dataset_gpu_distill_quantize(
    dataset: LoadedEdgeDataset,
    *,
    split_mode: Literal["random", "temporal"] = "random",
    teacher_epochs: int = 120,
    student_epochs: int = 150,
    spectral_student_epochs: int = 140,
    temperature: float = 4.0,
    alpha: float = 0.25,
    beta_feat: float = 0.20,
    edge_hidden: tuple[int, ...] = (96, 64),
    device: str = "auto",
    seed: int = 0,
    smoke: bool = False,
    require_commercial_use: bool = True,
) -> dict[str, Any]:
    """Run full Wave 8 GPU Teacher -> Feature-Aligned KD Student -> `WHT+GPTQ W4A8` + `ONNX qlinear`."""
    verify_dataset_license(dataset.spec, require_commercial_use=require_commercial_use)
    dev_str, hw_name = resolve_compute_device(device)
    if HAS_TORCH and dev_str == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    X_tr_raw, y_tr, X_val_raw, y_val, X_te_raw, y_te = prepare_raw_splits(
        dataset, split_mode=split_mode, seed=seed
    )
    if smoke:
        rng_sm = np.random.default_rng(seed)
        if len(y_tr) > 128:
            idx_tr = rng_sm.choice(len(y_tr), size=128, replace=False)
            X_tr_raw, y_tr = X_tr_raw[idx_tr], y_tr[idx_tr]
        if len(y_val) > 64:
            idx_va = rng_sm.choice(len(y_val), size=64, replace=False)
            X_val_raw, y_val = X_val_raw[idx_va], y_val[idx_va]
        if len(y_te) > 64:
            idx_te = rng_sm.choice(len(y_te), size=64, replace=False)
            X_te_raw, y_te = X_te_raw[idx_te], y_te[idx_te]
        teacher_epochs = min(teacher_epochs, 4)
        student_epochs = min(student_epochs, 5)
        spectral_student_epochs = min(spectral_student_epochs, 4)

    # Zero-leakage per-sample physical front-end
    front = SavitzkyGolaySNVTransform(modality=dataset.spec.modality)
    X_ch_tr_raw, X_ch_val_raw, X_ch_te_raw, (F_tr, F_val, F_te), edge_norm = build_edge_mlp_features(
        front, X_tr_raw, X_val_raw, X_te_raw
    )

    # Train-only per-wavenumber standardization on physical channels (zero val/test leakage!)
    ch_mu = np.mean(X_ch_tr_raw.astype(np.float64), axis=0, keepdims=True)
    ch_sd = np.std(X_ch_tr_raw.astype(np.float64), axis=0, keepdims=True)
    ch_sd = np.where(ch_sd > 1e-6, ch_sd, 1.0)
    X_ch_tr = np.clip((X_ch_tr_raw - ch_mu) / ch_sd, -8.0, 8.0).astype(np.float32)
    X_ch_val = np.clip((X_ch_val_raw - ch_mu) / ch_sd, -8.0, 8.0).astype(np.float32)
    X_ch_te = np.clip((X_ch_te_raw - ch_mu) / ch_sd, -8.0, 8.0).astype(np.float32)

    def _bin_pool_3d(arr3d: np.ndarray, max_bins: int) -> np.ndarray:
        n_b, c_b, l_b = arr3d.shape
        if l_b <= max_bins:
            return arr3d
        pooled_out = np.empty((n_b, c_b, max_bins), dtype=np.float32)
        for bi in range(max_bins):
            s0 = (bi * l_b) // max_bins
            s1 = max(s0 + 1, ((bi + 1) * l_b) // max_bins)
            pooled_out[:, :, bi] = np.mean(arr3d[:, :, s0:s1], axis=2)
        return pooled_out

    # Anti-aliased bin-pooled 6-channel teacher input (<= 384 bins) & 3-channel [SNV, d1, d2] student input (<= 128 bins)
    X_tch_tr = _bin_pool_3d(X_ch_tr, 384)
    X_tch_val = _bin_pool_3d(X_ch_val, 384)
    X_tch_te = _bin_pool_3d(X_ch_te, 384)

    X_s3_tr = _bin_pool_3d(X_ch_tr[:, :3, :], 128)
    X_s3_val = _bin_pool_3d(X_ch_val[:, :3, :], 128)
    X_s3_te = _bin_pool_3d(X_ch_te[:, :3, :], 128)

    n_classes = int(dataset.spec.n_classes)

    # 1. Train Multi-Scale Dilated Spectral Teacher (~0.5M - 0.8M params)
    teacher, t_cache, t_diag = train_multiscale_spectral_teacher(
        X_tch_tr,
        y_tr,
        X_aux_tr=F_tr,
        X_ch_val=X_tch_val,
        y_val=y_val,
        X_aux_val=F_val,
        n_classes=n_classes,
        modality=dataset.spec.modality,
        epochs=teacher_epochs,
        device=dev_str,
        seed=seed,
    )
    t_logits_te, _ = predict_teacher_numpy(teacher, X_tch_te, F_te, device=dev_str)
    teacher_te_acc = float((t_logits_te.argmax(axis=1) == y_te).mean())

    # 2. EdgeMLP student: Matched Same-Trainer CE control vs Feature-Aligned KD + WHT+GPTQ W4A8 + ONNX qlinear
    mlp_ce, mlp_ce_diag = distill_edge_mlp_gpu(
        F_tr,
        y_tr,
        teacher_logits_tr=None,
        teacher_feats_tr=None,
        X_val=F_val,
        y_val=y_val,
        hidden_sizes=edge_hidden,
        n_classes=n_classes,
        alpha=1.0,
        beta_feat=0.0,
        epochs=student_epochs,
        device=dev_str,
        seed=seed,
    )
    mlp_ce_acc = float((mlp_ce.forward(F_te).argmax(axis=1) == y_te).mean())

    mlp_kd, mlp_kd_diag = distill_edge_mlp_gpu(
        F_tr,
        y_tr,
        teacher_logits_tr=t_cache["logits_tr"],
        teacher_feats_tr=t_cache["feats_tr"],
        X_val=F_val,
        y_val=y_val,
        hidden_sizes=edge_hidden,
        n_classes=n_classes,
        temperature=temperature,
        alpha=alpha,
        beta_feat=beta_feat,
        epochs=student_epochs,
        device=dev_str,
        seed=seed,
    )
    mlp_kd_preds = mlp_kd.forward(F_te).argmax(axis=1)
    mlp_kd_acc = float((mlp_kd_preds == y_te).mean())

    q_mlp = quantize_edge_mlp_wht_gptq(mlp_kd, F_val, bits=4, seed=seed)
    mlp_w4a8_preds = q_mlp.forward_int8(F_te, act_bits=8).argmax(axis=1)
    mlp_w4a8_acc = float((mlp_w4a8_preds == y_te).mean())
    mlp_onnx = verify_onnx_qlinear_parity(
        q_mlp.qmodel,
        X_cal=q_mlp.rotate_input(F_val),
        X_eval=q_mlp.rotate_input(F_te),
        y_eval=y_te,
        ref_preds=mlp_w4a8_preds,
        opset=21,
    )

    # 3. SpectralStudent1D: Matched Same-Trainer CE control vs Feature-Aligned KD + WHT+GPTQ W4A8 + LFT1
    s1d_ce, s1d_ce_diag = distill_spectral_student1d_gpu(
        X_s3_tr,
        y_tr,
        teacher_logits_tr=None,
        teacher_feats_tr=None,
        X_ch_val=X_s3_val,
        y_val=y_val,
        n_classes=n_classes,
        alpha=1.0,
        beta_feat=0.0,
        epochs=spectral_student_epochs,
        device=dev_str,
        seed=seed,
    )
    s1d_ce_acc = float((s1d_ce.forward(X_s3_te).argmax(axis=1) == y_te).mean())

    s1d_kd, s1d_kd_diag = distill_spectral_student1d_gpu(
        X_s3_tr,
        y_tr,
        teacher_logits_tr=t_cache["logits_tr"],
        teacher_feats_tr=t_cache["feats_tr"],
        X_ch_val=X_s3_val,
        y_val=y_val,
        n_classes=n_classes,
        temperature=temperature,
        alpha=alpha,
        beta_feat=beta_feat,
        epochs=spectral_student_epochs,
        device=dev_str,
        seed=seed,
    )
    s1d_kd_preds = s1d_kd.forward(X_s3_te).argmax(axis=1)
    s1d_kd_acc = float((s1d_kd_preds == y_te).mean())

    q_s1d = s1d_kd.quantize_wht_gptq(X_s3_val, bits=4, use_wht=True, seed=seed)
    s1d_w4a8_preds = q_s1d.forward_int8(X_s3_te, act_bits=8).argmax(axis=1)
    s1d_w4a8_acc = float((s1d_w4a8_preds == y_te).mean())

    s1d_lft1 = to_binary_buffer(q_s1d.to_quantized_model())
    _ = from_binary_buffer(s1d_lft1)

    # Also verify ONNX opset >= 21 qlinear parity on SpectralStudent1D's 2-layer head!
    s1d_head_mlp = EdgeMLP(layers=list(s1d_kd.layers[6:]))
    s1d_pool_val = s1d_kd.extract_pooled_calibration(X_s3_val)
    s1d_pool_te = s1d_kd.extract_pooled_calibration(X_s3_te)
    q_s1d_head = quantize_edge_mlp_wht_gptq(s1d_head_mlp, s1d_pool_val, bits=4, seed=seed)
    s1d_head_w4a8_preds = q_s1d_head.forward_int8(s1d_pool_te, act_bits=8).argmax(axis=1)
    s1d_head_onnx = verify_onnx_qlinear_parity(
        q_s1d_head.qmodel,
        X_cal=q_s1d_head.rotate_input(s1d_pool_val),
        X_eval=q_s1d_head.rotate_input(s1d_pool_te),
        y_eval=y_te,
        ref_preds=s1d_head_w4a8_preds,
        opset=21,
    )

    wall_s = time.perf_counter() - t0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        if (HAS_TORCH and dev_str == "cuda")
        else 0.0
    )

    return {
        "dataset_id": dataset.spec.dataset_id,
        "modality": dataset.spec.modality,
        "spdx_license": dataset.spec.spdx_license,
        "raw_sha256": dataset.raw_sha256,
        "split_mode": split_mode,
        "seed": int(seed),
        "smoke": bool(smoke),
        "device": dev_str,
        "gpu_name": hw_name if dev_str == "cuda" else None,
        "cpu_name": hw_name if dev_str != "cuda" else None,
        "wall_time_s": round(wall_s, 4),
        "peak_vram_mb": round(peak_vram_mb, 3),
        "majority_class_baseline": majority_class_baseline(y_te),
        "splits": {
            "train": int(len(y_tr)),
            "val": int(len(y_val)),
            "test": int(len(y_te)),
            "raw_features": int(dataset.spec.n_features),
            "edge_features": int(F_tr.shape[1]),
            "n_classes": n_classes,
        },
        "front_end": {
            "name": "SavitzkyGolaySNVTransform",
            "fine_window": front.resolve_windows(int(dataset.spec.n_features))[0],
            "broad_window": front.resolve_windows(int(dataset.spec.n_features))[1],
            "zero_cross_sample_leakage": True,
            "edge_normalizer_sha256": edge_norm.state_sha256(),
        },
        "teacher_multiscale_fp32": {
            "test_acc": round(teacher_te_acc, 4),
            "params": teacher.n_params,
            "fp32_bytes": teacher.fp32_bytes,
            "training": t_diag.to_dict(),
        },
        "edge_mlp_student": {
            "params": mlp_kd.n_params,
            "fp32_bytes": mlp_kd.fp32_bytes,
            "packed_4bit_bytes": q_mlp.packed_weight_bytes,
            "total_bytes_with_wht": q_mlp.total_bytes_with_wht,
            "lft1_total_bytes": mlp_onnx["lft1_total_bytes"],
            "same_trainer_ce_fp32_acc": round(mlp_ce_acc, 4),
            "kd_feat_fp32_acc": round(mlp_kd_acc, 4),
            "wht_gptq_w4a8_acc": round(mlp_w4a8_acc, 4),
            "w4a8_vs_fp32_agreement": round(float((mlp_w4a8_preds == mlp_kd_preds).mean()), 4),
            "onnx_qlinear": mlp_onnx,
            "ce_training": mlp_ce_diag.to_dict(),
            "kd_training": mlp_kd_diag.to_dict(),
        },
        "spectral_student1d": {
            "params": s1d_kd.n_params,
            "fp32_bytes": s1d_kd.fp32_bytes,
            "packed_4bit_bytes": q_s1d.packed_weight_bytes,
            "lft1_total_bytes": int(len(s1d_lft1)),
            "same_trainer_ce_fp32_acc": round(s1d_ce_acc, 4),
            "kd_feat_fp32_acc": round(s1d_kd_acc, 4),
            "wht_gptq_w4a8_acc": round(s1d_w4a8_acc, 4),
            "w4a8_vs_fp32_agreement": round(float((s1d_w4a8_preds == s1d_kd_preds).mean()), 4),
            "head_onnx_qlinear": s1d_head_onnx,
            "ce_training": s1d_ce_diag.to_dict(),
            "kd_training": s1d_kd_diag.to_dict(),
        },
    }


# ============================================================================
# 5. Block-Cholesky GPTQ Benchmark & Native Compiled C99 Hardware Bridge
# ============================================================================


def benchmark_block_cholesky_gptq(
    W: np.ndarray,
    X_cal: np.ndarray,
    *,
    bits: int = 4,
    block_size: int = 32,
    n_repeats: int = 2,
) -> dict[str, Any]:
    """Benchmark column-wise scalar GPTQ vs Lazy Batch / Block-Cholesky GPTQ (`block_size=32`)."""
    W_f32 = np.asarray(W, dtype=np.float32)
    X_f32 = np.asarray(X_cal, dtype=np.float32)
    if X_f32.ndim == 1:
        X_f32 = X_f32.reshape(1, -1)

    scalar_times: list[float] = []
    q_scalar: np.ndarray | None = None
    s_scalar: np.ndarray | None = None
    for _ in range(max(1, int(n_repeats))):
        t0 = time.perf_counter()
        q_s, s_s, _ = gptq_quantize_weights(
            W_f32,
            bits=bits,
            X_cal=X_f32,
            per_channel=True,
            mode="symmetric_full" if bits == 4 else "symmetric",
            clip_search="activation_mse",
            block_size=1,
            legacy_scalar=True,
        )
        scalar_times.append(time.perf_counter() - t0)
        q_scalar, s_scalar = q_s, s_s

    block_times: list[float] = []
    q_block: np.ndarray | None = None
    s_block: np.ndarray | None = None
    for _ in range(max(1, int(n_repeats))):
        t0 = time.perf_counter()
        q_b, s_b, _ = gptq_quantize_weights(
            W_f32,
            bits=bits,
            X_cal=X_f32,
            per_channel=True,
            mode="symmetric_full" if bits == 4 else "symmetric",
            clip_search="activation_mse",
            block_size=block_size,
            legacy_scalar=False,
        )
        block_times.append(time.perf_counter() - t0)
        q_block, s_block = q_b, s_b

    assert q_scalar is not None and s_scalar is not None and q_block is not None and s_block is not None
    y_ref = X_f32.astype(np.float64) @ W_f32.astype(np.float64)
    y_scalar = X_f32.astype(np.float64) @ (q_scalar.astype(np.float64) * s_scalar.astype(np.float64))
    y_block = X_f32.astype(np.float64) @ (q_block.astype(np.float64) * s_block.astype(np.float64))
    mse_scalar = float(np.mean(np.square(y_ref - y_scalar)))
    mse_block = float(np.mean(np.square(y_ref - y_block)))
    code_exact = float(np.mean(q_scalar == q_block))

    t_s_med = float(np.median(scalar_times))
    t_b_med = max(float(np.median(block_times)), 1e-9)
    return {
        "shape": [int(W_f32.shape[0]), int(W_f32.shape[1])],
        "n_cal": int(X_f32.shape[0]),
        "bits": int(bits),
        "block_size": int(block_size),
        "scalar_gptq_median_ms": round(1e3 * t_s_med, 3),
        "block_cholesky_gptq_median_ms": round(1e3 * t_b_med, 3),
        "speedup_x": round(t_s_med / t_b_med, 3),
        "scalar_act_mse": mse_scalar,
        "block_cholesky_act_mse": mse_block,
        "abs_mse_diff": abs(mse_scalar - mse_block),
        "rel_mse_diff": abs(mse_scalar - mse_block) / max(mse_scalar, 1e-15),
        "code_exact_match_rate": round(code_exact, 6),
    }


def simulate_c99_spectrum_e2e(
    front: SavitzkyGolaySNVTransform,
    X_raw: np.ndarray,
    *,
    n_pool_bins: int,
    pool_mu_f32: np.ndarray,
    pool_inv_sd_f32: np.ndarray,
    fixed_spec: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bit-exact Python reference matching freestanding C99 `<prefix>_infer_spectrum_e2e`.

    Executes:
      1. `front.simulate_c99(X_raw)` -> `[SNV(x), d1(x), d2(x)]` in `float32`
      2. Deterministic 3-channel bin pooling `(3, L) -> (3 * n_pool_bins,)` in `float32`
      3. Train-only standardization `(pooled - mu) * inv_sd`, `[-8, +8]` clip, and IEEE round-to-even
         `np.rint(z * inv_in_scale)` -> `int8_t [-127, 127]`
      4. `simulate_c99_fixed_point(fixed_spec, x_q, x_is_quantized_int8=True)` -> `int32_t` logits.
    """
    from .export_c import simulate_c99_fixed_point

    x_arr = np.asarray(X_raw, dtype=np.float32)
    squeeze = x_arr.ndim == 1
    x2d = x_arr.reshape(1, -1) if squeeze else x_arr
    n, length = x2d.shape
    ch3 = front.simulate_c99(x2d)  # (N, 3, L) float32

    d_feat = 3 * int(n_pool_bins)
    mu_arr = np.asarray(pool_mu_f32, dtype=np.float32).reshape(d_feat)
    inv_sd_arr = np.asarray(pool_inv_sd_f32, dtype=np.float32).reshape(d_feat)
    inv_in_scale = np.float32(1.0 / max(float(fixed_spec["input_scale"]), 1e-12))

    xq_out = np.empty((n, d_feat), dtype=np.int8)
    for row_i in range(n):
        k = 0
        for c_i in range(3):
            for b_i in range(int(n_pool_bins)):
                s0 = (b_i * length) // int(n_pool_bins)
                s1 = max(s0 + 1, ((b_i + 1) * length) // int(n_pool_bins))
                acc = np.float32(0.0)
                for idx in range(s0, s1):
                    acc = np.float32(acc + ch3[row_i, c_i, idx])
                pooled = np.float32(acc / np.float32(s1 - s0))
                z = np.float32(np.float32(pooled - mu_arr[k]) * inv_sd_arr[k])
                if z < np.float32(-8.0):
                    z = np.float32(-8.0)
                elif z > np.float32(8.0):
                    z = np.float32(8.0)
                scaled = np.float32(z * inv_in_scale)
                if scaled < np.float32(-127.0):
                    scaled = np.float32(-127.0)
                elif scaled > np.float32(127.0):
                    scaled = np.float32(127.0)
                xq_out[row_i, k] = np.int8(int(np.rint(float(scaled))))
                k += 1

    logits_i32, _ = simulate_c99_fixed_point(fixed_spec, xq_out, x_is_quantized_int8=True)
    preds = logits_i32.argmax(axis=1).astype(np.int32)
    if squeeze:
        return xq_out[0], logits_i32[0], preds[0]
    return xq_out, logits_i32, preds


def export_combined_c99_translation_unit(
    qmodel: QuantizedModel,
    *,
    front: SavitzkyGolaySNVTransform | None = None,
    raw_seq_len: int | None = None,
    n_pool_bins: int | None = None,
    pool_mu_f32: np.ndarray | None = None,
    pool_inv_sd_f32: np.ndarray | None = None,
    input_scale: float | None = None,
    X_cal: np.ndarray | None = None,
    prefix: str = "lab_feet_rt",
) -> tuple[str, dict[str, Any]]:
    """Emit a self-contained freestanding C99 `.c` translation unit combining SG-SNV + W4A8 fixed-point.

    Integrates:
      1. `SavitzkyGolaySNVTransform.export_c99_front_end_header` (`SNV + SG d1/d2`) when `front` is supplied,
      2. `export_c99_header` (`export-c-header`: packed two's-complement `4-bit W4A8` `int32` accumulator),
      3. Exported C ABI batch & nanosecond hardware-clock benchmark functions for `ctypes` execution.
    """
    from .export_c import _sanitize_c_ident, export_c99_header, prepare_fixed_point_model

    c_prefix = _sanitize_c_ident(prefix)
    fe_prefix = f"{c_prefix}_sgsnv"
    model_prefix = f"{c_prefix}_w4a8"

    fixed_spec = prepare_fixed_point_model(qmodel, input_scale=input_scale, X_cal=X_cal)
    model_hdr = export_c99_header(
        qmodel,
        prefix=model_prefix,
        input_scale=fixed_spec["input_scale"],
        X_cal=X_cal,
    )
    d_in = int(fixed_spec["input_dim"])
    d_out = int(fixed_spec["output_dim"])
    inv_in_scale = float(np.float32(1.0 / max(float(fixed_spec["input_scale"]), 1e-12)))

    has_e2e_fe = (
        front is not None
        and raw_seq_len is not None
        and n_pool_bins is not None
        and pool_mu_f32 is not None
        and pool_inv_sd_f32 is not None
    )
    if has_e2e_fe:
        assert front is not None and raw_seq_len is not None and n_pool_bins is not None
        assert pool_mu_f32 is not None and pool_inv_sd_f32 is not None
        if 3 * int(n_pool_bins) != d_in:
            raise ValueError(
                f"3 * n_pool_bins ({3 * int(n_pool_bins)}) must equal qmodel input_dim ({d_in})."
            )
        fe_hdr = front.export_c99_front_end_header(int(raw_seq_len), prefix=fe_prefix)
        mu_vals = ", ".join(f"{float(np.float32(v)):.9e}f" for v in np.asarray(pool_mu_f32).ravel())
        isd_vals = ", ".join(f"{float(np.float32(v)):.9e}f" for v in np.asarray(pool_inv_sd_f32).ravel())
    else:
        fe_front = front if front is not None else SavitzkyGolaySNVTransform()
        eff_raw_len = max(11, int(raw_seq_len) if raw_seq_len is not None else max(11, d_in))
        fe_hdr = fe_front.export_c99_front_end_header(eff_raw_len, prefix=fe_prefix)
        mu_vals = ""
        isd_vals = ""

    lines: list[str] = [
        "/* Auto-generated self-contained C99 translation unit: SG-SNV front-end + W4A8 fixed-point runtime. */",
        "#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)",
        "#define _POSIX_C_SOURCE 200809L",
        "#endif",
        "#include <math.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#if defined(_WIN32)",
        "#include <windows.h>",
        "#define LAB_FEET_API __declspec(dllexport)",
        "#else",
        "#include <time.h>",
        '#define LAB_FEET_API __attribute__((visibility("default")))',
        "#endif",
        "",
        fe_hdr,
        model_hdr,
        "static inline double lab_feet_monotonic_ns(void) {",
        "#if defined(_WIN32)",
        "    LARGE_INTEGER freq, cnt;",
        "    QueryPerformanceFrequency(&freq);",
        "    QueryPerformanceCounter(&cnt);",
        "    return ((double)cnt.QuadPart * 1.0e9) / (double)freq.QuadPart;",
        "#else",
        "    struct timespec ts;",
        "    clock_gettime(CLOCK_MONOTONIC, &ts);",
        "    return (double)ts.tv_sec * 1.0e9 + (double)ts.tv_nsec;",
        "#endif",
        "}",
        "",
        "LAB_FEET_API void lab_feet_c99_transform_3ch_batch(",
        "    const float *x_raw_batch,",
        "    size_t n_samples,",
        "    float *out_3xL_batch",
        ") {",
        "    size_t s;",
        f"    const size_t raw_len = (size_t){fe_prefix.upper()}_LEN;",
        "    for (s = 0u; s < n_samples; ++s) {",
        f"        {fe_prefix}_transform_3ch(x_raw_batch + s * raw_len, out_3xL_batch + s * 3u * raw_len);",
        "    }",
        "}",
        "",
        "LAB_FEET_API void lab_feet_c99_infer_fixed_batch(",
        "    const int8_t *x_q_batch,",
        "    size_t n_samples,",
        "    int32_t *out_logits_i32,",
        "    int32_t *out_preds",
        ") {",
        "    int8_t arena[LAB_FEET_SCRATCH_BYTES];",
        "    size_t s;",
        "    for (s = 0u; s < n_samples; ++s) {",
        f"        int pred = {model_prefix}_infer_fixed(",
        f"            x_q_batch + s * {d_in}u,",
        f"            out_logits_i32 + s * {d_out}u,",
        "            arena",
        "        );",
        "        if (out_preds != NULL) out_preds[s] = (int32_t)pred;",
        "    }",
        "}",
        "",
        "LAB_FEET_API int32_t lab_feet_c99_bench_fixed_ns(",
        "    const int8_t *x_q_batch,",
        "    size_t n_samples,",
        "    size_t n_warmup,",
        "    size_t n_outer,",
        "    size_t inner_rep,",
        "    double *out_per_sample_ns,",
        "    double *out_amortized_ns",
        ") {",
        "    int8_t arena[LAB_FEET_SCRATCH_BYTES];",
        f"    int32_t logits[{d_out}];",
        "    volatile int32_t sink = 0;",
        "    size_t w, o, r, idx = 0u;",
        "    if (n_samples == 0u || inner_rep == 0u) return 0;",
        "    for (w = 0u; w < n_warmup; ++w) {",
        "        size_t s_idx = w % n_samples;",
        f"        sink ^= (int32_t){model_prefix}_infer_fixed(x_q_batch + s_idx * {d_in}u, logits, arena);",
        "        sink ^= logits[0];",
        "    }",
        "    double t_all0 = lab_feet_monotonic_ns();",
        "    for (o = 0u; o < n_outer; ++o) {",
        "        double t0 = lab_feet_monotonic_ns();",
        "        for (r = 0u; r < inner_rep; ++r) {",
        "            size_t s_idx = idx % n_samples;",
        "            ++idx;",
        f"            int pred = {model_prefix}_infer_fixed(x_q_batch + s_idx * {d_in}u, logits, arena);",
        "            sink += (int32_t)pred + (logits[0] & 3);",
        "        }",
        "        double t1 = lab_feet_monotonic_ns();",
        "        if (out_per_sample_ns != NULL) out_per_sample_ns[o] = (t1 - t0) / (double)inner_rep;",
        "    }",
        "    double t_all1 = lab_feet_monotonic_ns();",
        "    if (out_amortized_ns != NULL && n_outer > 0u) {",
        "        *out_amortized_ns = (t_all1 - t_all0) / (double)(n_outer * inner_rep);",
        "    }",
        "    return (int32_t)sink;",
        "}",
    ]

    if has_e2e_fe:
        assert raw_seq_len is not None and n_pool_bins is not None
        L_u = int(raw_seq_len)
        B_u = int(n_pool_bins)
        lines.extend(
            [
                "",
                f"LAB_FEET_ALIGN16 static const float {c_prefix}_pool_mu[{d_in}] = {{ {mu_vals} }};",
                f"LAB_FEET_ALIGN16 static const float {c_prefix}_pool_inv_sd[{d_in}] = {{ {isd_vals} }};",
                "",
                f"static inline int {c_prefix}_infer_spectrum_e2e(",
                "    const float *x_raw,",
                "    int8_t *out_xq,",
                "    int32_t *out_logits_i32,",
                "    int8_t *arena",
                ") {",
                f"    float ch3_buf[{3 * L_u}];",
                f"    int8_t local_xq[{d_in}];",
                "    int8_t *xq_ptr = (out_xq != NULL) ? out_xq : local_xq;",
                f"    {fe_prefix}_transform_3ch(x_raw, ch3_buf);",
                "    size_t c, b, idx, k = 0u;",
                "    for (c = 0u; c < 3u; ++c) {",
                f"        const float *ch_ptr = ch3_buf + c * {L_u}u;",
                f"        for (b = 0u; b < {B_u}u; ++b) {{",
                f"            size_t s0 = (b * {L_u}u) / {B_u}u;",
                f"            size_t s1 = ((b + 1u) * {L_u}u) / {B_u}u;",
                "            if (s1 <= s0) s1 = s0 + 1u;",
                "            float acc = 0.0f;",
                "            for (idx = s0; idx < s1; ++idx) acc += ch_ptr[idx];",
                "            float pooled = acc / (float)(s1 - s0);",
                f"            float z = (pooled - {c_prefix}_pool_mu[k]) * {c_prefix}_pool_inv_sd[k];",
                "            if (z < -8.0f) z = -8.0f;",
                "            if (z > 8.0f) z = 8.0f;",
                f"            float scaled = z * {inv_in_scale:.9e}f;",
                "            if (scaled < -127.0f) scaled = -127.0f;",
                "            if (scaled > 127.0f) scaled = 127.0f;",
                "            xq_ptr[k] = (int8_t)((int32_t)rint((double)scaled));",
                "            ++k;",
                "        }",
                "    }",
                f"    return {model_prefix}_infer_fixed(xq_ptr, out_logits_i32, arena);",
                "}",
                "",
                "LAB_FEET_API void lab_feet_c99_infer_spectrum_batch(",
                "    const float *x_raw_batch,",
                "    size_t n_samples,",
                "    int8_t *out_xq_batch,",
                "    int32_t *out_logits_i32,",
                "    int32_t *out_preds",
                ") {",
                "    int8_t arena[LAB_FEET_SCRATCH_BYTES];",
                "    size_t s;",
                "    for (s = 0u; s < n_samples; ++s) {",
                f"        int8_t *xq_s = (out_xq_batch != NULL) ? (out_xq_batch + s * {d_in}u) : NULL;",
                f"        int pred = {c_prefix}_infer_spectrum_e2e(",
                f"            x_raw_batch + s * {L_u}u,",
                "            xq_s,",
                f"            out_logits_i32 + s * {d_out}u,",
                "            arena",
                "        );",
                "        if (out_preds != NULL) out_preds[s] = (int32_t)pred;",
                "    }",
                "}",
                "",
                "LAB_FEET_API int32_t lab_feet_c99_bench_spectrum_e2e_ns(",
                "    const float *x_raw_batch,",
                "    size_t n_samples,",
                "    size_t n_warmup,",
                "    size_t n_outer,",
                "    size_t inner_rep,",
                "    double *out_per_sample_ns,",
                "    double *out_amortized_ns",
                ") {",
                "    int8_t arena[LAB_FEET_SCRATCH_BYTES];",
                f"    int32_t logits[{d_out}];",
                "    volatile int32_t sink = 0;",
                "    size_t w, o, r, idx = 0u;",
                "    if (n_samples == 0u || inner_rep == 0u) return 0;",
                "    for (w = 0u; w < n_warmup; ++w) {",
                "        size_t s_idx = w % n_samples;",
                f"        sink ^= (int32_t){c_prefix}_infer_spectrum_e2e(x_raw_batch + s_idx * {L_u}u, NULL, logits, arena);",
                "        sink ^= logits[0];",
                "    }",
                "    double t_all0 = lab_feet_monotonic_ns();",
                "    for (o = 0u; o < n_outer; ++o) {",
                "        double t0 = lab_feet_monotonic_ns();",
                "        for (r = 0u; r < inner_rep; ++r) {",
                "            size_t s_idx = idx % n_samples;",
                "            ++idx;",
                f"            int pred = {c_prefix}_infer_spectrum_e2e(x_raw_batch + s_idx * {L_u}u, NULL, logits, arena);",
                "            sink += (int32_t)pred + (logits[0] & 3);",
                "        }",
                "        double t1 = lab_feet_monotonic_ns();",
                "        if (out_per_sample_ns != NULL) out_per_sample_ns[o] = (t1 - t0) / (double)inner_rep;",
                "    }",
                "    double t_all1 = lab_feet_monotonic_ns();",
                "    if (out_amortized_ns != NULL && n_outer > 0u) {",
                "        *out_amortized_ns = (t_all1 - t_all0) / (double)(n_outer * inner_rep);",
                "    }",
                "    return (int32_t)sink;",
                "}",
            ]
        )

    lines.append("")
    return "\n".join(lines), fixed_spec


def _summarize_ns_samples(ns_arr: np.ndarray, amortized_ns: float) -> dict[str, float]:
    us_arr = np.asarray(ns_arr, dtype=np.float64) * 1e-3
    p25, p50, p75, p95, p99 = np.percentile(us_arr, [25.0, 50.0, 75.0, 95.0, 99.0])
    return {
        "median_ns": round(float(p50 * 1e3), 2),
        "amortized_mean_ns": round(float(amortized_ns), 2),
        "median_us": round(float(p50), 4),
        "amortized_mean_us": round(float(amortized_ns * 1e-3), 4),
        "p95_us": round(float(p95), 4),
        "p99_us": round(float(p99), 4),
        "iqr_us": round(float(p75 - p25), 4),
    }


def compile_and_benchmark_native_c99(
    qmodel: QuantizedModel,
    X_eval_float: np.ndarray,
    *,
    y_eval: np.ndarray | None = None,
    X_cal: np.ndarray | None = None,
    front: SavitzkyGolaySNVTransform | None = None,
    X_raw_spectra: np.ndarray | None = None,
    n_pool_bins: int | None = None,
    pool_mu_f32: np.ndarray | None = None,
    pool_inv_sd_f32: np.ndarray | None = None,
    prefix: str = "lab_feet_rt",
    n_warmup: int = 256,
    n_outer: int = 1000,
    inner_rep: int = 16,
    py_sim_iters: int = 400,
    require_compiler: bool = False,
) -> dict[str, Any]:
    """Generate, compile (`gcc -O3 -march=native`), verify 100.0% bit-exact parity, and time C99 kernel."""
    import ctypes
    import os
    import shutil
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    from .export_c import quantize_input_for_c99, simulate_c99_fixed_point
    from .runtime import latency_stats

    raw_len = int(X_raw_spectra.shape[1]) if X_raw_spectra is not None else None
    c_src, fixed_spec = export_combined_c99_translation_unit(
        qmodel,
        front=front,
        raw_seq_len=raw_len,
        n_pool_bins=n_pool_bins,
        pool_mu_f32=pool_mu_f32,
        pool_inv_sd_f32=pool_inv_sd_f32,
        X_cal=X_cal,
        prefix=prefix,
    )

    x_eval_f32 = np.ascontiguousarray(X_eval_float, dtype=np.float32)
    if x_eval_f32.ndim == 1:
        x_eval_f32 = x_eval_f32.reshape(1, -1)
    n_eval, d_in = x_eval_f32.shape
    d_out = int(fixed_spec["output_dim"])
    x_q_eval = np.ascontiguousarray(quantize_input_for_c99(x_eval_f32, fixed_spec["input_scale"]), dtype=np.int8)

    py_logits_i32, _ = simulate_c99_fixed_point(fixed_spec, x_q_eval, x_is_quantized_int8=True)
    py_preds = py_logits_i32.argmax(axis=1).astype(np.int32)
    py_lat = latency_stats(
        lambda sample: simulate_c99_fixed_point(fixed_spec, sample, x_is_quantized_int8=True)[0],
        x_q_eval,
        n_warmup=min(64, py_sim_iters),
        n_timing=py_sim_iters,
    )

    gcc_bin = shutil.which("gcc")
    if gcc_bin is None:
        if require_compiler:
            raise RuntimeError("gcc compiler not found in PATH while require_compiler=True.")
        return {
            "compiled": False,
            "skip_reason": f"gcc not found in PATH on platform={sys.platform}",
            "c99_source_bytes": len(c_src.encode("utf-8")),
            "python_c99_sim_median_us": round(py_lat.median_us, 3),
        }

    ver_proc = subprocess.run([gcc_bin, "--version"], capture_output=True, text=True, check=False)
    gcc_version = ver_proc.stdout.splitlines()[0].strip() if ver_proc.stdout else "gcc"

    is_win = sys.platform == "win32"
    lib_ext = ".dll" if is_win else (".dylib" if sys.platform == "darwin" else ".so")

    with tempfile.TemporaryDirectory(prefix="lab_feet_c99_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        c_file = tmp_p / f"{prefix}.c"
        lib_file = tmp_p / f"lib{prefix}{lib_ext}"
        c_file.write_text(c_src, encoding="utf-8")

        base_flags = ["-std=c99", "-O3", "-ffp-contract=off", "-shared"]
        if not is_win:
            base_flags.append("-fPIC")
        else:
            base_flags.append("-static-libgcc")
        link_tail = [] if is_win else ["-lm"]

        cmd_native = [gcc_bin, *base_flags, "-march=native", str(c_file), "-o", str(lib_file), *link_tail]
        comp = subprocess.run(cmd_native, capture_output=True, text=True, check=False)
        used_flags = [*base_flags, "-march=native"]
        if comp.returncode != 0:
            # Fallback for cross-virtualized runners where -march=native is unsupported
            cmd_portable = [gcc_bin, *base_flags, str(c_file), "-o", str(lib_file), *link_tail]
            comp = subprocess.run(cmd_portable, capture_output=True, text=True, check=False)
            used_flags = list(base_flags)

        if comp.returncode != 0:
            if require_compiler or not is_win:
                raise RuntimeError(f"C99 compilation failed ({comp.returncode}): {comp.stderr}")
            return {
                "compiled": False,
                "skip_reason": f"Windows gcc compilation skipped: {comp.stderr.strip()[:200]}",
                "c99_source_bytes": len(c_src.encode("utf-8")),
                "python_c99_sim_median_us": round(py_lat.median_us, 3),
            }

        dll_dir_ctx = None
        if is_win and hasattr(os, "add_dll_directory"):
            dll_dir_ctx = os.add_dll_directory(str(Path(gcc_bin).resolve().parent))

        lib = None
        try:
            lib = ctypes.CDLL(str(lib_file))

            # 1. Batch fixed-point verification (`100.0%` bit-exact int32 output parity)
            fn_fixed_batch = lib.lab_feet_c99_infer_fixed_batch
            fn_fixed_batch.argtypes = [
                ctypes.POINTER(ctypes.c_int8),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
            ]
            fn_fixed_batch.restype = None

            c_logits = np.empty((n_eval, d_out), dtype=np.int32)
            c_preds = np.empty(n_eval, dtype=np.int32)
            fn_fixed_batch(
                x_q_eval.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                ctypes.c_size_t(n_eval),
                c_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                c_preds.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )

            max_abs_diff_i32 = int(np.max(np.abs(c_logits.astype(np.int64) - py_logits_i32.astype(np.int64))))
            bit_exact_logit_rate = float(np.mean(c_logits == py_logits_i32))
            pred_exact_rate = float(np.mean(c_preds == py_preds))

            # 2. Native nanosecond batch-1 fixed-point benchmark
            fn_bench_fixed = lib.lab_feet_c99_bench_fixed_ns
            fn_bench_fixed.argtypes = [
                ctypes.POINTER(ctypes.c_int8),
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
            ]
            fn_bench_fixed.restype = ctypes.c_int32

            per_sample_ns = np.empty(n_outer, dtype=np.float64)
            amortized_ns = ctypes.c_double(0.0)
            _ = fn_bench_fixed(
                x_q_eval.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                ctypes.c_size_t(n_eval),
                ctypes.c_size_t(n_warmup),
                ctypes.c_size_t(n_outer),
                ctypes.c_size_t(inner_rep),
                per_sample_ns.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(amortized_ns),
            )
            native_fixed_lat = _summarize_ns_samples(per_sample_ns, float(amortized_ns.value))

            # Measure Python -> ctypes single-sample call latency as well
            one_logit = np.empty(d_out, dtype=np.int32)
            one_pred = np.empty(1, dtype=np.int32)
            out_lp = one_logit.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            out_pp = one_pred.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            ctypes_samples_us = np.empty(min(500, n_outer), dtype=np.float64)
            for wi in range(64):
                row_view = x_q_eval[wi % n_eval]
                fn_fixed_batch(row_view.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), 1, out_lp, out_pp)
            for ti in range(len(ctypes_samples_us)):
                row_view = x_q_eval[ti % n_eval]
                ptr_in = row_view.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))
                t_c0 = time.perf_counter_ns()
                fn_fixed_batch(ptr_in, 1, out_lp, out_pp)
                ctypes_samples_us[ti] = (time.perf_counter_ns() - t_c0) * 1e-3

            # 3. Optional end-to-end raw spectrum `SNV + SG d1/d2` -> `int8` -> `4-bit W4A8` verification & timing
            e2e_report: dict[str, Any] | None = None
            if (
                front is not None
                and X_raw_spectra is not None
                and n_pool_bins is not None
                and pool_mu_f32 is not None
                and pool_inv_sd_f32 is not None
            ):
                x_raw_c = np.ascontiguousarray(X_raw_spectra, dtype=np.float32)
                n_spec = int(x_raw_c.shape[0])
                py_xq_e2e, py_log_e2e, py_pred_e2e = simulate_c99_spectrum_e2e(
                    front,
                    x_raw_c,
                    n_pool_bins=n_pool_bins,
                    pool_mu_f32=pool_mu_f32,
                    pool_inv_sd_f32=pool_inv_sd_f32,
                    fixed_spec=fixed_spec,
                )
                py_e2e_lat = latency_stats(
                    lambda s_raw: simulate_c99_spectrum_e2e(
                        front,
                        s_raw,
                        n_pool_bins=n_pool_bins,
                        pool_mu_f32=pool_mu_f32,
                        pool_inv_sd_f32=pool_inv_sd_f32,
                        fixed_spec=fixed_spec,
                    )[1],
                    x_raw_c,
                    n_warmup=16,
                    n_timing=min(80, max(20, py_sim_iters // 5)),
                )

                fn_spec_batch = lib.lab_feet_c99_infer_spectrum_batch
                fn_spec_batch.argtypes = [
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_int8),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                ]
                fn_spec_batch.restype = None

                c_xq_e2e = np.empty((n_spec, d_in), dtype=np.int8)
                c_log_e2e = np.empty((n_spec, d_out), dtype=np.int32)
                c_pred_e2e = np.empty(n_spec, dtype=np.int32)
                fn_spec_batch(
                    x_raw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_size_t(n_spec),
                    c_xq_e2e.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    c_log_e2e.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    c_pred_e2e.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )

                fn_bench_e2e = lib.lab_feet_c99_bench_spectrum_e2e_ns
                fn_bench_e2e.argtypes = [
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                ]
                fn_bench_e2e.restype = ctypes.c_int32

                e2e_ns = np.empty(n_outer, dtype=np.float64)
                e2e_amort_ns = ctypes.c_double(0.0)
                eff_inner_e2e = max(1, inner_rep // 2)
                _ = fn_bench_e2e(
                    x_raw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_size_t(n_spec),
                    ctypes.c_size_t(min(n_warmup, 128)),
                    ctypes.c_size_t(n_outer),
                    ctypes.c_size_t(eff_inner_e2e),
                    e2e_ns.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.byref(e2e_amort_ns),
                )
                native_e2e_lat = _summarize_ns_samples(e2e_ns, float(e2e_amort_ns.value))

                e2e_max_xq_diff = int(np.max(np.abs(c_xq_e2e.astype(np.int32) - py_xq_e2e.astype(np.int32))))
                e2e_max_log_diff = int(np.max(np.abs(c_log_e2e.astype(np.int64) - py_log_e2e.astype(np.int64))))
                e2e_report = {
                    "raw_seq_len": int(x_raw_c.shape[1]),
                    "n_pool_bins": int(n_pool_bins),
                    "n_eval_spectra": n_spec,
                    "xq_bit_exact_rate": round(float(np.mean(c_xq_e2e == py_xq_e2e)), 6),
                    "xq_max_abs_diff_i8": e2e_max_xq_diff,
                    "logit_bit_exact_rate": round(float(np.mean(c_log_e2e == py_log_e2e)), 6),
                    "logit_max_abs_diff_i32": e2e_max_log_diff,
                    "top1_agreement_with_py_c99": round(float(np.mean(c_pred_e2e == py_pred_e2e)), 6),
                    "test_acc": (
                        round(float(np.mean(c_pred_e2e == np.asarray(y_eval, dtype=np.int32))), 4)
                        if y_eval is not None
                        else None
                    ),
                    "native_c99_e2e_latency": native_e2e_lat,
                    "python_c99_e2e_sim_median_us": round(py_e2e_lat.median_us, 3),
                    "speedup_vs_python_e2e_sim_x": round(
                        py_e2e_lat.median_us / max(native_e2e_lat["median_us"], 1e-6), 2
                    ),
                }

            shared_lib_bytes = int(lib_file.stat().st_size)
        finally:
            if is_win and lib is not None:
                import _ctypes

                _ctypes.FreeLibrary(lib._handle)  # type: ignore[arg-type]
            if dll_dir_ctx is not None:
                dll_dir_ctx.close()

    test_acc = (
        round(float(np.mean(c_preds == np.asarray(y_eval, dtype=np.int32))), 4)
        if y_eval is not None
        else None
    )
    return {
        "compiled": True,
        "compiler": gcc_version,
        "cflags": used_flags,
        "c99_source_bytes": len(c_src.encode("utf-8")),
        "shared_library_bytes": shared_lib_bytes,
        "packed_weight_payload_bytes": int(qmodel.nbytes),
        "scratch_arena_bytes": int(fixed_spec["scratch_bytes"]),
        "input_dim": d_in,
        "output_dim": d_out,
        "n_eval_samples": n_eval,
        "test_acc": test_acc,
        "fixed_point_parity": {
            "bit_exact_logit_rate": round(bit_exact_logit_rate, 6),
            "max_abs_diff_i32": max_abs_diff_i32,
            "top1_agreement_with_py_c99": round(pred_exact_rate, 6),
            "is_100pct_bit_exact": bool(max_abs_diff_i32 == 0 and bit_exact_logit_rate == 1.0),
        },
        "native_c99_w4a8_latency": native_fixed_lat,
        "ctypes_single_call_median_us": round(float(np.median(ctypes_samples_us)), 4),
        "python_c99_sim_median_us": round(py_lat.median_us, 3),
        "python_c99_sim_p95_us": round(py_lat.p95_us, 3),
        "speedup_vs_python_c99_sim_x": round(
            py_lat.median_us / max(native_fixed_lat["median_us"], 1e-6), 2
        ),
        "e2e_sgsnv_plus_w4a8": e2e_report,
    }


__all__ = [
    "EdgeMLP",
    "HAS_TORCH",
    "MultiScaleSpectralTeacher1D",
    "QuantizedEdgeMLP",
    "QuantizedSpectralStudent1D",
    "SavitzkyGolaySNVTransform",
    "SpectralStudent1D",
    "benchmark_block_cholesky_gptq",
    "compile_and_benchmark_native_c99",
    "compute_savgol_kernel",
    "default_savgol_windows",
    "distill_edge_mlp_gpu",
    "distill_spectral_student1d_gpu",
    "export_combined_c99_translation_unit",
    "prepare_raw_splits",
    "quantize_edge_mlp_wht_gptq",
    "resolve_compute_device",
    "run_dataset_gpu_distill_quantize",
    "simulate_c99_spectrum_e2e",
    "train_multiscale_spectral_teacher",
    "verify_onnx_qlinear_parity",
]
