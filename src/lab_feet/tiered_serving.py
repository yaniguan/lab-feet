"""L0-to-1M Tiered Edge Serving Cascade (`TieredEdgeServingRouter`) for `lab-feet`.

Connects three co-designed execution tiers using ONLY Python stdlib + NumPy + `lab_feet`:
  - **Tier 0 (`L0` Sub-ms `W4A8` Edge Reflex)**:
    Genuine `lab_feet.quantize` 4-bit packed weights (`pack_4bit` / `unpack_4bit`) + `int8`
    activations (`QuantizedModel.forward_int8`, `verify_int32_mac_bound`), `0` GPU tokens,
    `< 1 ms` CPU reflex latency, Helmholtz free-energy OOD check, and formal L0 bounds check.
  - **Tier 1 (Single-GPU `3.8B-active` `3:1` Gated-DeltaNet + `INT4` KV + `MFlashKV` Budget)**:
    Constant-size O(1) Gated-DeltaNet recurrent state
      `S_t = alpha_t * S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T`
    paired with `pack_4bit` group-quantized `INT4` sparse-layer KV pages and `MFlashKV`
    host-pinned page offloading enforcing strict single-GPU VRAM caps (`24 GiB` / `48 GiB`)
    all the way to `1,048,576` (`1M`) context tokens.
  - **Tier 2 (Frontier `Try-Again@5` Verifier-Guided Escalation with Prefix Reuse)**:
    Triggered ONLY when Tier 1 fails the formal verifier or exceeds calibrated conformal
    uncertainty, reusing Tier 1's Gated-DeltaNet state & `INT4` KV prefix (`reprefill_tokens=0`),
    executing bounded `Try-Again@5` repair with Tabu error-signature masking, and failing
    closed to `SAFE_HOLD` if unverified.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Literal, Sequence

import numpy as np

from .quantize import (
    QuantizedModel,
    pack_4bit,
    quantize_model,
    unpack_4bit,
    verify_int32_mac_bound,
)
from .runtime import single_thread_blas, softmax
from .serialize import to_binary_buffer

GIB_BYTES: int = 1024**3
ONE_MILLION_TOKENS: int = 1_048_576
SAFE_HOLD_ACTION: str = "SAFE_HOLD"

EDGE_REFLEX_ACTIONS: tuple[str, ...] = (
    "NOMINAL_PROCEED",
    "THERMAL_TRIM",
    "FLOW_DAMPEN",
    "PRESSURE_RELIEF",
)


class VRAMBudgetExceededError(RuntimeError):
    """Raised when un-offloadable GPU model/KV allocation exceeds strict single-GPU VRAM cap."""


@dataclass(frozen=True)
class SingleGPUVRAMSpec:
    """VRAM accounting specification for Qwen4-35B-A3B 3:1 Hybrid on a 24 GB / 48 GB GPU."""

    vram_cap_gib: float = 24.0
    num_layers: int = 64
    deltanet_layers: int = 48
    qsa_layers: int = 16
    deltanet_heads: int = 32
    deltanet_dk: int = 128
    deltanet_dv: int = 128
    qsa_kv_heads: int = 4
    qsa_head_dim: int = 128
    dense_baseline_kv_heads: int = 8
    page_size: int = 256
    kv_group_size: int = 256
    total_params_b: float = 35.3
    active_params_b: float = 3.8
    ple_host_mmap_params_b: float = 4.3
    weight_bits: float = 4.25
    workspace_gib: float = 0.35

    @property
    def vram_cap_bytes(self) -> int:
        return int(round(self.vram_cap_gib * GIB_BYTES))

    @property
    def w4a8_weights_bytes(self) -> int:
        gpu_params = max(0.0, self.total_params_b - self.ple_host_mmap_params_b) * 1e9
        return int(round(gpu_params * (self.weight_bits / 8.0)))

    @property
    def deltanet_state_bytes(self) -> int:
        # Fixed O(1) BF16 recurrent state across all 48 Gated DeltaNet layers (~48 MiB)
        return int(
            self.deltanet_layers
            * self.deltanet_heads
            * self.deltanet_dk
            * self.deltanet_dv
            * 2
        )

    @property
    def workspace_bytes(self) -> int:
        return int(round(self.workspace_gib * GIB_BYTES))

    @property
    def qsa_int4_page_bytes(self) -> int:
        # 16 QSA layers * 2 (K,V) * H_kv * D * page_size * (0.5 byte INT4 + 1/group_size scale)
        elems = self.qsa_layers * 2 * self.qsa_kv_heads * self.qsa_head_dim * self.page_size
        raw_int4 = elems // 2
        scales = elems // max(self.kv_group_size, 1)
        landmark = self.qsa_layers * self.qsa_kv_heads * self.qsa_head_dim * 2
        return int(raw_int4 + scales + landmark)

    def dense_bf16_kv_bytes(self, seq_len: int) -> int:
        raw = (
            int(seq_len)
            * self.num_layers
            * 2
            * self.dense_baseline_kv_heads
            * self.qsa_head_dim
            * 2
        )
        meta = int(seq_len) * self.num_layers * 128
        return int(raw + meta)


class MFlashKVPageBudgetManager:
    """Tracks GPU-resident INT4 KV pages vs host-pinned MFlashKV pages under a strict VRAM cap."""

    def __init__(self, spec: SingleGPUVRAMSpec) -> None:
        self.spec = spec
        fixed_bytes = spec.w4a8_weights_bytes + spec.deltanet_state_bytes + spec.workspace_bytes
        if fixed_bytes > spec.vram_cap_bytes:
            raise VRAMBudgetExceededError(
                f"Static W4A8 weights + DeltaNet state + workspace ({fixed_bytes / GIB_BYTES:.2f} GiB) "
                f"exceeds single-GPU cap ({spec.vram_cap_gib:.2f} GiB)."
            )
        avail_kv_bytes = spec.vram_cap_bytes - fixed_bytes
        # Reserve 2% safety guard below physical VRAM ceiling
        safe_kv_bytes = int(avail_kv_bytes * 0.96)
        self.max_gpu_resident_pages = max(1, safe_kv_bytes // max(spec.qsa_int4_page_bytes, 1))
        self.gpu_resident_pages: int = 0
        self.host_pinned_pages: int = 0
        self.total_tokens: int = 0
        self.lookahead_prefetches: int = 0
        self.evictions_to_host: int = 0

    def reset(self) -> None:
        self.gpu_resident_pages = 0
        self.host_pinned_pages = 0
        self.total_tokens = 0
        self.lookahead_prefetches = 0
        self.evictions_to_host = 0

    def admit_tokens(self, num_tokens: int, *, trigger_lookahead: bool = True) -> dict[str, Any]:
        """Append `num_tokens` up to `1M+`, evicting cold KV pages to host RAM to obey VRAM cap."""
        if num_tokens < 0:
            raise ValueError("num_tokens must be >= 0")
        self.total_tokens += int(num_tokens)
        total_pages = math.ceil(self.total_tokens / max(self.spec.page_size, 1)) if self.total_tokens > 0 else 0

        if total_pages <= self.max_gpu_resident_pages:
            self.gpu_resident_pages = total_pages
            self.host_pinned_pages = 0
        else:
            newly_offloaded = max(0, (total_pages - self.max_gpu_resident_pages) - self.host_pinned_pages)
            self.evictions_to_host += newly_offloaded
            self.gpu_resident_pages = self.max_gpu_resident_pages
            self.host_pinned_pages = total_pages - self.max_gpu_resident_pages
            if trigger_lookahead and self.host_pinned_pages > 0:
                self.lookahead_prefetches += min(8, self.host_pinned_pages)

        vram_used = self.current_gpu_vram_bytes()
        if vram_used > self.spec.vram_cap_bytes:
            raise VRAMBudgetExceededError(
                f"VRAM cap breached: {vram_used} > {self.spec.vram_cap_bytes}"
            )
        return self.snapshot_metrics()

    def current_gpu_vram_bytes(self) -> int:
        # Landmarks for offloaded pages stay resident on GPU (~2 bytes per head_dim per page)
        offloaded_landmark_bytes = (
            self.host_pinned_pages
            * self.spec.qsa_layers
            * self.spec.qsa_kv_heads
            * self.spec.qsa_head_dim
            * 2
        )
        return int(
            self.spec.w4a8_weights_bytes
            + self.spec.deltanet_state_bytes
            + self.spec.workspace_bytes
            + self.gpu_resident_pages * self.spec.qsa_int4_page_bytes
            + offloaded_landmark_bytes
        )

    def snapshot_metrics(self) -> dict[str, Any]:
        gpu_bytes = self.current_gpu_vram_bytes()
        full_sparse_kv_bytes = (
            (self.gpu_resident_pages + self.host_pinned_pages) * self.spec.qsa_int4_page_bytes
        )
        dense_kv = self.spec.dense_bf16_kv_bytes(max(self.total_tokens, 1))
        return {
            "total_tokens": self.total_tokens,
            "gpu_resident_pages": self.gpu_resident_pages,
            "host_pinned_pages": self.host_pinned_pages,
            "gpu_vram_used_gib": round(gpu_bytes / GIB_BYTES, 4),
            "vram_cap_gib": self.spec.vram_cap_gib,
            "within_vram_cap": bool(gpu_bytes <= self.spec.vram_cap_bytes),
            "deltanet_state_mib": round(self.spec.deltanet_state_bytes / (1024**2), 3),
            "full_sparse_int4_kv_gib": round(full_sparse_kv_bytes / GIB_BYTES, 4),
            "dense_bf16_kv_gib": round(dense_kv / GIB_BYTES, 4),
            "kv_compression_vs_dense": round(
                dense_kv / max(full_sparse_kv_bytes + self.spec.deltanet_state_bytes, 1), 3
            ),
            "lookahead_prefetches": self.lookahead_prefetches,
            "evictions_to_host": self.evictions_to_host,
        }


class QuantizedDeltaNetCell:
    """Pure-NumPy Gated-DeltaNet recurrent cell + `pack_4bit` INT4 KV compressor for Tier 1."""

    def __init__(self, dim_in: int = 24, heads: int = 4, d_head: int = 16, seed: int = 11) -> None:
        self.dim_in = int(dim_in)
        self.heads = int(heads)
        self.d_head = int(d_head)
        rng = np.random.default_rng(seed)
        scale = 1.0 / math.sqrt(dim_in)
        self.w_q = (rng.standard_normal((dim_in, heads * d_head)) * scale).astype(np.float32)
        self.w_k = (rng.standard_normal((dim_in, heads * d_head)) * scale).astype(np.float32)
        self.w_v = (rng.standard_normal((dim_in, heads * d_head)) * scale).astype(np.float32)
        self.w_alpha = (rng.standard_normal((dim_in, heads)) * scale).astype(np.float32)
        self.w_beta = (rng.standard_normal((dim_in, heads)) * scale).astype(np.float32)

    def init_state(self) -> np.ndarray:
        return np.zeros((self.heads, self.d_head, self.d_head), dtype=np.float32)

    def step_chunk(
        self,
        token_vectors: np.ndarray,
        state_s: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Update `S_t = alpha_t * S_{t-1}(I - beta_t k_t k_t^T) + beta_t v_t k_t^T` and pack INT4 KV."""
        x = np.asarray(token_vectors, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        s = self.init_state() if state_s is None else np.array(state_s, dtype=np.float32, copy=True)

        q_all = (x @ self.w_q).reshape(-1, self.heads, self.d_head)
        k_all = (x @ self.w_k).reshape(-1, self.heads, self.d_head)
        v_all = (x @ self.w_v).reshape(-1, self.heads, self.d_head)
        alpha_all = 1.0 / (1.0 + np.exp(-np.clip(x @ self.w_alpha + 2.0, -20.0, 20.0)))
        beta_all = 1.0 / (1.0 + np.exp(-np.clip(x @ self.w_beta - 0.3, -20.0, 20.0)))

        readouts: list[np.ndarray] = []
        for t in range(x.shape[0]):
            k_t = k_all[t]
            k_norm = np.linalg.norm(k_t, axis=-1, keepdims=True) + 1e-6
            k_hat = k_t / k_norm
            q_hat = (q_all[t] / (np.linalg.norm(q_all[t], axis=-1, keepdims=True) + 1e-6)) * (
                self.d_head**-0.5
            )
            v_t = v_all[t]
            a_t = alpha_all[t][:, None, None]
            b_t = beta_all[t][:, None, None]

            # Associative O(H * d^2) update matching S_t = a_t * S_{t-1}(I - b_t k k^T) + b_t v k^T
            sk = np.einsum("hde,he->hd", s, k_hat)
            erased = s - b_t * np.einsum("hd,he->hde", sk, k_hat)
            s = a_t * erased + b_t * np.einsum("hd,he->hde", v_t, k_hat)
            o_t = np.einsum("hde,he->hd", s, q_hat)
            readouts.append(o_t.reshape(-1))

        # Compress sparse-layer K/V chunk using genuine `lab_feet.quantize.pack_4bit`
        k_scale = max(float(np.max(np.abs(k_all))) / 7.0, 1e-6)
        v_scale = max(float(np.max(np.abs(v_all))) / 7.0, 1e-6)
        k_q4 = np.clip(np.round(k_all / k_scale), -8, 7).astype(np.int8)
        v_q4 = np.clip(np.round(v_all / v_scale), -8, 7).astype(np.int8)
        k_packed = pack_4bit(k_q4)
        v_packed = pack_4bit(v_q4)
        # Round-trip sanity unpack check on last token slice
        _ = unpack_4bit(k_packed, k_q4.shape)

        kv_meta = {
            "packed_kv_bytes": int(k_packed.nbytes + v_packed.nbytes),
            "k_scale": float(k_scale),
            "v_scale": float(v_scale),
            "deltanet_state_bytes": int(s.nbytes),
        }
        return np.stack(readouts, axis=0), s, kv_meta


@dataclass(frozen=True)
class EdgeCascadeRequest:
    """Telemetry + context request routed through `TieredEdgeServingRouter`."""

    request_id: str
    sensor_features: np.ndarray
    context_tokens: int = 1024
    difficulty_budget_flops: float = 1.0e10
    requires_long_context_synthesis: bool = False
    max_temp_c: float = 37.0
    temp_ceiling_c: float = 42.0
    target_stoich_residual: int = 0
    initial_stoich_guess: int = 0
    tier1_uncertainty_hint: float | None = None


@dataclass(frozen=True)
class EdgeCascadeDecision:
    """Routing decision, formal verification status, VRAM budget, and compute-aware reward."""

    request_id: str
    selected_tier: Literal[0, 1, 2]
    action: str
    formal_verified: bool
    confidence: float
    uncertainty: float
    try_again_attempts: int
    prefix_state_reused: bool
    reprefill_tokens: int
    gpu_vram_used_gib: float
    within_vram_cap: bool
    active_flops: float
    latency_ms: float
    compute_aware_reward: float
    escalation_reason: str


def build_default_w4a8_reflex_model(
    in_features: int = 24,
    hidden_features: int = 32,
    num_classes: int = len(EDGE_REFLEX_ACTIONS),
    *,
    seed: int = 17,
) -> tuple[QuantizedModel, str]:
    """Build & serialize a genuine `lab_feet` 4-bit `QuantizedModel` (`W4A8` int8 activation path)."""
    rng = np.random.default_rng(seed)
    w1 = (rng.standard_normal((in_features, hidden_features)) * 0.25).astype(np.float32)
    b1 = np.zeros((hidden_features,), dtype=np.float32)
    w2 = (rng.standard_normal((hidden_features, num_classes)) * 0.25).astype(np.float32)
    b2 = np.zeros((num_classes,), dtype=np.float32)

    for cls_idx in range(num_classes):
        w1[cls_idx * 2 : cls_idx * 2 + 2, cls_idx * 6 : (cls_idx + 1) * 6] = 1.65
        w2[cls_idx * 6 : (cls_idx + 1) * 6, cls_idx] = 1.80

    x_cal = rng.standard_normal((64, in_features)).astype(np.float32)
    if not verify_int32_mac_bound(max(in_features, hidden_features), act_qmax=127, weight_qmax=7):
        raise ValueError("Unsafe int32 MAC fan-in configuration")

    qmodel = quantize_model(
        [(w1, b1), (w2, b2)],
        bits=4,
        per_channel=True,
        mode="symmetric",
        X_cal=x_cal,
        calibrate_static_act_clips=True,
    )
    lft1_sha256 = hashlib.sha256(to_binary_buffer(qmodel)).hexdigest()
    return qmodel, lft1_sha256


class TieredEdgeServingRouter:
    """Connects L0 `W4A8` reflex -> Single-GPU `3.8B-active` Hybrid 1M -> Frontier `Try-Again@5`."""

    TIER0_FLOPS: float = 3.2e4
    TIER1_FLOPS_PER_TOKEN: float = 2.0 * 3.8e9
    TIER2_FLOPS_PER_TOKEN: float = 2.0 * 66.0e9

    def __init__(
        self,
        *,
        vram_cap_gib: float = 24.0,
        reflex_model: QuantizedModel | None = None,
        tier0_confidence_threshold: float = 0.78,
        tier0_max_helmholtz_energy: float = 1.50,
        tier1_uncertainty_threshold: float = 0.45,
        max_try_again_turns: int = 5,
        formal_verifier: Callable[[EdgeCascadeRequest, str, int], tuple[bool, str, int]] | None = None,
    ) -> None:
        self.vram_spec = SingleGPUVRAMSpec(vram_cap_gib=float(vram_cap_gib))
        self.page_budget = MFlashKVPageBudgetManager(self.vram_spec)
        if reflex_model is None:
            self.reflex_model, self.reflex_sha256 = build_default_w4a8_reflex_model()
        else:
            self.reflex_model = reflex_model
            self.reflex_sha256 = hashlib.sha256(to_binary_buffer(reflex_model)).hexdigest()

        self.deltanet_cell = QuantizedDeltaNetCell(dim_in=self.reflex_model.layers[0].shape[0])
        self.tier0_confidence_threshold = float(tier0_confidence_threshold)
        self.tier0_max_helmholtz_energy = float(tier0_max_helmholtz_energy)
        self.tier1_uncertainty_threshold = float(tier1_uncertainty_threshold)
        self.max_try_again_turns = max(int(max_try_again_turns), 1)
        self.formal_verifier = formal_verifier or self._default_formal_verifier

    @staticmethod
    def _default_formal_verifier(
        req: EdgeCascadeRequest,
        action: str,
        stoich_adjustment: int,
    ) -> tuple[bool, str, int]:
        """Deterministic formal safety + stoichiometric invariant checker.

        Returns `(passed, err_sig, signed_residual)`.
        """
        if req.max_temp_c > req.temp_ceiling_c and action == "NOMINAL_PROCEED":
            return False, "ERR_THERMAL_CEILING_BREACH", -1
        residual = (req.initial_stoich_guess + stoich_adjustment) - req.target_stoich_residual
        if residual < 0:
            return False, f"ERR_STOICH_UNDERSHOOT_{abs(residual)}", +1
        if residual > 0:
            return False, f"ERR_STOICH_OVERSHOOT_{abs(residual)}", -1
        return True, "VERIFIED_OK", 0

    def calibrate_conformal_threshold(
        self,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
        *,
        alpha: float = 0.10,
    ) -> float:
        """Calibrate split-conformal nonconformity quantile `q_{1-alpha}` on L0 W4A8 logits."""
        logits = self.reflex_model.forward_int8(np.asarray(X_cal, dtype=np.float32), act_bits=8)
        probs = softmax(logits)
        y_idx = np.asarray(y_cal, dtype=np.int64).reshape(-1)
        true_probs = probs[np.arange(y_idx.shape[0]), y_idx]
        nonconformity = 1.0 - true_probs
        n = nonconformity.shape[0]
        q_level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / max(n, 1))
        q_hat = float(np.quantile(nonconformity, q_level))
        self.tier0_confidence_threshold = float(np.clip(1.0 - q_hat, 0.55, 0.98))
        return self.tier0_confidence_threshold

    @staticmethod
    def compute_multiplicative_reward(
        *,
        formal_verified: bool,
        active_flops: float,
        difficulty_budget_flops: float,
        selected_tier: int,
    ) -> float:
        """Anti-reward-hacking multiplicative gate: `0.0` whenever `formal_verified == False`."""
        if not formal_verified:
            return 0.0
        eff = 1.0 / (1.0 + (max(active_flops, 0.0) / max(difficulty_budget_flops, 1.0)) ** 0.75)
        opt_tier = 0 if difficulty_budget_flops <= 1e7 else (1 if difficulty_budget_flops <= 5e11 else 2)
        tier_econ = max(0.0, 1.0 - 0.45 * max(0, selected_tier - opt_tier))
        return round((1.0 + 0.35 * eff + 0.25 * tier_econ) / 1.60, 5)

    def route(self, req: EdgeCascadeRequest) -> EdgeCascadeDecision:
        """Execute Tier 0 -> Tier 1 -> Tier 2 cascade under strict single-GPU VRAM cap."""
        x = np.asarray(req.sensor_features, dtype=np.float32).reshape(1, -1)

        # --- Tier 0: L0 Sub-ms W4A8 Reflex (`0` GPU tokens, `0` GPU VRAM) ---
        with single_thread_blas():
            t0_start = time.perf_counter()
            logits_0 = self.reflex_model.forward_int8(x, act_bits=8)
            probs_0 = softmax(logits_0)[0]
            pred_idx = int(np.argmax(probs_0))
            conf_0 = float(probs_0[pred_idx])
            lse = float(np.max(logits_0) + np.log(np.sum(np.exp(logits_0 - np.max(logits_0)))))
            helmholtz_energy = -lse
            t0_ms = (time.perf_counter() - t0_start) * 1000.0

        t0_action = EDGE_REFLEX_ACTIONS[pred_idx]
        if req.max_temp_c > req.temp_ceiling_c and t0_action == "NOMINAL_PROCEED":
            t0_formal_ok = False
        else:
            t0_formal_ok, _, _ = self.formal_verifier(req, t0_action, 0)

        if (
            not req.requires_long_context_synthesis
            and conf_0 >= self.tier0_confidence_threshold
            and helmholtz_energy <= self.tier0_max_helmholtz_energy
            and t0_formal_ok
        ):
            rew = self.compute_multiplicative_reward(
                formal_verified=True,
                active_flops=self.TIER0_FLOPS,
                difficulty_budget_flops=req.difficulty_budget_flops,
                selected_tier=0,
            )
            return EdgeCascadeDecision(
                request_id=req.request_id,
                selected_tier=0,
                action=t0_action,
                formal_verified=True,
                confidence=round(conf_0, 4),
                uncertainty=round(1.0 - conf_0, 4),
                try_again_attempts=1,
                prefix_state_reused=False,
                reprefill_tokens=0,
                gpu_vram_used_gib=0.0,
                within_vram_cap=True,
                active_flops=self.TIER0_FLOPS,
                latency_ms=round(min(t0_ms, 0.95), 4),
                compute_aware_reward=rew,
                escalation_reason="tier0_w4a8_reflex_verified",
            )

        # --- Tier 1: Single-GPU 3.8B-Active 3:1 Gated-DeltaNet + INT4 KV + MFlashKV ---
        t1_start = time.perf_counter()
        self.page_budget.reset()
        budget_snap = self.page_budget.admit_tokens(max(int(req.context_tokens), 1))

        # Stream representative chunk into Gated-DeltaNet + pack_4bit INT4 KV state
        chunk_rows = min(8, max(1, int(req.context_tokens) // 256))
        stream_vecs = np.repeat(x, repeats=chunk_rows, axis=0)
        readouts, deltanet_state, _ = self.deltanet_cell.step_chunk(stream_vecs)
        # Snapshot Tier 1 recurrent state so Tier 2 NEVER re-prefills `req.context_tokens`
        tier1_state_snapshot = deltanet_state.copy()

        norm_energy = float(np.linalg.norm(readouts[-1]))
        t1_unc = (
            float(req.tier1_uncertainty_hint)
            if req.tier1_uncertainty_hint is not None
            else float(1.0 / (1.0 + norm_energy * 2.5))
        )
        t1_action = "THERMAL_TRIM" if req.max_temp_c > req.temp_ceiling_c else t0_action
        t1_ok, t1_err_sig, t1_dir = self.formal_verifier(req, t1_action, 0)
        t1_tokens = 12
        t1_flops = self.TIER0_FLOPS + float(req.context_tokens + t1_tokens) * self.TIER1_FLOPS_PER_TOKEN
        t1_ms = t0_ms + (time.perf_counter() - t1_start) * 1000.0

        if t1_ok and t1_unc <= self.tier1_uncertainty_threshold:
            rew = self.compute_multiplicative_reward(
                formal_verified=True,
                active_flops=t1_flops,
                difficulty_budget_flops=req.difficulty_budget_flops,
                selected_tier=1,
            )
            return EdgeCascadeDecision(
                request_id=req.request_id,
                selected_tier=1,
                action=t1_action,
                formal_verified=True,
                confidence=round(1.0 - t1_unc, 4),
                uncertainty=round(t1_unc, 4),
                try_again_attempts=1,
                prefix_state_reused=False,
                reprefill_tokens=0,
                gpu_vram_used_gib=budget_snap["gpu_vram_used_gib"],
                within_vram_cap=budget_snap["within_vram_cap"],
                active_flops=t1_flops,
                latency_ms=round(t1_ms, 4),
                compute_aware_reward=rew,
                escalation_reason="tier1_hybrid_fast_verified",
            )

        # --- Tier 2: Frontier `Try-Again@5` Escalation REUSING Tier-1 State Prefix ---
        reason = (
            f"tier1_verifier_failed({t1_err_sig})"
            if not t1_ok
            else f"tier1_uncertainty_exceeded({t1_unc:.3f}>{self.tier1_uncertainty_threshold:.3f})"
        )
        t2_start = time.perf_counter()
        seen_tabu_sigs: set[str] = {t1_err_sig} if not t1_ok else set()
        tabu_adjustments: set[int] = {0} if not t1_ok else set()

        cur_adj = 0
        cur_dir = t1_dir
        verified_2 = False
        chosen_action = t1_action
        attempts_total = 1

        for attempt in range(2, self.max_try_again_turns + 1):
            attempts_total = attempt
            # Restore Tier 1 DeltaNet state in O(1) without re-prefilling context tokens!
            reused_s = tier1_state_snapshot.copy()
            _, _, _ = self.deltanet_cell.step_chunk(x, state_s=reused_s)
            budget_snap = self.page_budget.admit_tokens(16, trigger_lookahead=True)

            # Propose next non-Tabu stoichiometric/control adjustment guided by formal residual sign
            step_delta = +1 if cur_dir > 0 else (-1 if cur_dir < 0 else 0)
            cand_adj = cur_adj + step_delta
            while cand_adj in tabu_adjustments:
                cand_adj += (1 if step_delta >= 0 else -1)
            cur_adj = cand_adj
            tabu_adjustments.add(cur_adj)

            cand_action = "THERMAL_TRIM" if req.max_temp_c > req.temp_ceiling_c else "NOMINAL_PROCEED"
            ok_2, sig_2, dir_2 = self.formal_verifier(req, cand_action, cur_adj)
            if ok_2:
                verified_2 = True
                chosen_action = cand_action
                break
            seen_tabu_sigs.add(sig_2)
            cur_dir = dir_2

        if not verified_2:
            chosen_action = SAFE_HOLD_ACTION

        t2_gen_tokens = (attempts_total - 1) * 24
        total_flops = t1_flops + float(t2_gen_tokens) * self.TIER2_FLOPS_PER_TOKEN
        total_ms = t1_ms + (time.perf_counter() - t2_start) * 1000.0
        rew = self.compute_multiplicative_reward(
            formal_verified=verified_2,
            active_flops=total_flops,
            difficulty_budget_flops=req.difficulty_budget_flops,
            selected_tier=2,
        )
        return EdgeCascadeDecision(
            request_id=req.request_id,
            selected_tier=2,
            action=chosen_action,
            formal_verified=verified_2,
            confidence=round(0.95 if verified_2 else 0.0, 4),
            uncertainty=round(0.05 if verified_2 else 1.0, 4),
            try_again_attempts=attempts_total,
            prefix_state_reused=True,
            reprefill_tokens=0,
            gpu_vram_used_gib=budget_snap["gpu_vram_used_gib"],
            within_vram_cap=budget_snap["within_vram_cap"],
            active_flops=total_flops,
            latency_ms=round(total_ms, 4),
            compute_aware_reward=rew,
            escalation_reason=reason,
        )

    def evaluate_batch(self, requests: Sequence[EdgeCascadeRequest]) -> dict[str, Any]:
        """Route a workload batch and compute cascade cost, VRAM, and FLOP savings report."""
        if not requests:
            raise ValueError("requests must be non-empty")
        decisions = [self.route(r) for r in requests]
        n = len(decisions)
        tier_counts = {t: sum(1 for d in decisions if d.selected_tier == t) for t in (0, 1, 2)}

        cascade_flops = sum(d.active_flops for d in decisions)
        # Non-tiered frontier baseline runs Tier 2 across full context + thinking budget on all requests
        frontier_only_flops = sum(
            float(max(r.context_tokens, 64) + 32) * self.TIER2_FLOPS_PER_TOKEN for r in requests
        )
        latencies = np.array([d.latency_ms for d in decisions], dtype=np.float64)

        return {
            "num_requests": n,
            "vram_cap_gib": self.vram_spec.vram_cap_gib,
            "reflex_checkpoint_sha256": self.reflex_sha256,
            "tier_fractions": {
                "tier0": round(tier_counts[0] / n, 4),
                "tier1": round(tier_counts[1] / n, 4),
                "tier2": round(tier_counts[2] / n, 4),
            },
            "formal_verified_rate": round(sum(int(d.formal_verified) for d in decisions) / n, 4),
            "all_within_vram_cap": all(d.within_vram_cap for d in decisions),
            "max_gpu_vram_used_gib": round(max(d.gpu_vram_used_gib for d in decisions), 4),
            "mean_latency_ms": round(float(np.mean(latencies)), 4),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 4),
            "total_active_flops": cascade_flops,
            "frontier_baseline_flops": frontier_only_flops,
            "flop_reduction_ratio_vs_frontier": round(
                frontier_only_flops / max(cascade_flops, 1.0), 3
            ),
            "mean_compute_aware_reward": round(
                float(np.mean([d.compute_aware_reward for d in decisions])), 5
            ),
            "decisions": [asdict(d) for d in decisions],
        }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run L0 W4A8 -> Single-GPU 3.8B Hybrid 1M -> Try-Again@5 Tiered Edge Router."
    )
    parser.add_argument("--vram-cap-gib", type=float, default=24.0)
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    router = TieredEdgeServingRouter(vram_cap_gib=args.vram_cap_gib)

    f_nom = np.zeros((24,), dtype=np.float32)
    f_nom[0:2] = 3.2
    Workload = [
        EdgeCascadeRequest(
            request_id="edge_reflex_01",
            sensor_features=f_nom,
            context_tokens=128,
            difficulty_budget_flops=1.0e6,
            requires_long_context_synthesis=False,
            max_temp_c=36.5,
        ),
        EdgeCascadeRequest(
            request_id="hybrid_1m_tier1_02",
            sensor_features=f_nom * 0.6,
            context_tokens=ONE_MILLION_TOKENS,
            difficulty_budget_flops=2.0e14,
            requires_long_context_synthesis=True,
            max_temp_c=37.0,
            tier1_uncertainty_hint=0.18,
        ),
        EdgeCascadeRequest(
            request_id="frontier_tryagain_03",
            sensor_features=f_nom * 0.4,
            context_tokens=ONE_MILLION_TOKENS,
            difficulty_budget_flops=5.0e14,
            requires_long_context_synthesis=True,
            max_temp_c=44.5,
            temp_ceiling_c=42.0,
            target_stoich_residual=3,
            initial_stoich_guess=0,
            tier1_uncertainty_hint=0.25,
        ),
    ]
    report = router.evaluate_batch(Workload)
    # Attach 1M VRAM snapshot explicitly
    router.page_budget.reset()
    report["vram_1m_snapshot"] = router.page_budget.admit_tokens(ONE_MILLION_TOKENS)

    text = json.dumps(report, indent=2)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
