"""Tests for L0-to-1M Tiered Edge Serving Cascade (`lab_feet.tiered_serving`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lab_feet.tiered_serving import (
    ONE_MILLION_TOKENS,
    SAFE_HOLD_ACTION,
    EdgeCascadeRequest,
    MFlashKVPageBudgetManager,
    QuantizedDeltaNetCell,
    SingleGPUVRAMSpec,
    TieredEdgeServingRouter,
    VRAMBudgetExceededError,
    main,
)


def test_vram_budget_enforces_24gb_and_48gb_caps_up_to_1m() -> None:
    spec_24 = SingleGPUVRAMSpec(vram_cap_gib=24.0)
    mgr_24 = MFlashKVPageBudgetManager(spec_24)
    for tok in (4096, 65_536, 262_144, ONE_MILLION_TOKENS):
        mgr_24.reset()
        snap = mgr_24.admit_tokens(tok)
        assert snap["within_vram_cap"] is True
        assert snap["gpu_vram_used_gib"] <= 24.0
        assert snap["deltanet_state_mib"] == pytest.approx(48.0)

    snap_1m_24 = mgr_24.snapshot_metrics()
    assert snap_1m_24["kv_compression_vs_dense"] >= 32.0
    assert snap_1m_24["host_pinned_pages"] > 0
    assert snap_1m_24["evictions_to_host"] > 0

    spec_48 = SingleGPUVRAMSpec(vram_cap_gib=48.0)
    mgr_48 = MFlashKVPageBudgetManager(spec_48)
    snap_1m_48 = mgr_48.admit_tokens(ONE_MILLION_TOKENS)
    assert snap_1m_48["within_vram_cap"] is True
    assert snap_1m_48["gpu_vram_used_gib"] < 25.0
    assert snap_1m_48["host_pinned_pages"] == 0

    with pytest.raises(VRAMBudgetExceededError):
        MFlashKVPageBudgetManager(SingleGPUVRAMSpec(vram_cap_gib=12.0))


def test_quantized_deltanet_cell_exact_recurrence_and_constant_state() -> None:
    cell = QuantizedDeltaNetCell(dim_in=16, heads=3, d_head=8, seed=5)
    rng = np.random.default_rng(5)
    x_short = rng.standard_normal((4, 16)).astype(np.float32)
    x_long = rng.standard_normal((32, 16)).astype(np.float32)

    out_s, state_s, meta_s = cell.step_chunk(x_short)
    out_l, state_l, meta_l = cell.step_chunk(x_long)
    assert out_s.shape == (4, 24)
    assert out_l.shape == (32, 24)
    assert state_s.shape == (3, 8, 8)
    assert meta_s["deltanet_state_bytes"] == meta_l["deltanet_state_bytes"]

    # Verify step-by-step streaming matches monolithic chunk execution to float32 precision
    s_iter = cell.init_state()
    outs_iter = []
    for t in range(x_short.shape[0]):
        o_t, s_iter, _ = cell.step_chunk(x_short[t : t + 1], state_s=s_iter)
        outs_iter.append(o_t[0])
    np.testing.assert_allclose(np.stack(outs_iter, axis=0), out_s, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(s_iter, state_s, rtol=1e-5, atol=1e-5)


def test_tier0_subms_reflex_and_tier1_to_tier2_escalation() -> None:
    router = TieredEdgeServingRouter(vram_cap_gib=24.0)
    assert len(router.reflex_sha256) == 64

    f_nom = np.zeros((24,), dtype=np.float32)
    f_nom[0:2] = 3.5
    d0 = router.route(
        EdgeCascadeRequest(
            request_id="r0",
            sensor_features=f_nom,
            context_tokens=128,
            difficulty_budget_flops=1e6,
            requires_long_context_synthesis=False,
            max_temp_c=36.0,
        )
    )
    assert d0.selected_tier == 0
    assert d0.formal_verified is True
    assert d0.gpu_vram_used_gib == 0.0
    assert d0.latency_ms < 1.0
    assert d0.compute_aware_reward > 0.9

    d1 = router.route(
        EdgeCascadeRequest(
            request_id="r1",
            sensor_features=f_nom * 0.5,
            context_tokens=ONE_MILLION_TOKENS,
            difficulty_budget_flops=2e14,
            requires_long_context_synthesis=True,
            max_temp_c=36.0,
            tier1_uncertainty_hint=0.15,
        )
    )
    assert d1.selected_tier == 1
    assert d1.formal_verified is True
    assert d1.within_vram_cap is True
    assert d1.gpu_vram_used_gib <= 24.0

    d2 = router.route(
        EdgeCascadeRequest(
            request_id="r2",
            sensor_features=f_nom * 0.4,
            context_tokens=ONE_MILLION_TOKENS,
            difficulty_budget_flops=5e14,
            requires_long_context_synthesis=True,
            max_temp_c=45.0,
            temp_ceiling_c=42.0,
            target_stoich_residual=3,
            initial_stoich_guess=0,
            tier1_uncertainty_hint=0.20,
        )
    )
    assert d2.selected_tier == 2
    assert d2.formal_verified is True
    assert d2.action == "THERMAL_TRIM"
    assert d2.prefix_state_reused is True
    assert d2.reprefill_tokens == 0
    assert d2.try_again_attempts == 4


def test_unverified_request_fails_closed_with_zero_reward_anti_hack_gate() -> None:
    router = TieredEdgeServingRouter(vram_cap_gib=24.0, max_try_again_turns=5)
    f = np.zeros((24,), dtype=np.float32)
    # Residual = 25 cannot be bridged in 5 unit steps -> must fail closed to SAFE_HOLD & 0.0 reward
    d_fail = router.route(
        EdgeCascadeRequest(
            request_id="r_impossible",
            sensor_features=f,
            context_tokens=4096,
            difficulty_budget_flops=1e15,
            requires_long_context_synthesis=True,
            target_stoich_residual=25,
            initial_stoich_guess=0,
        )
    )
    assert d_fail.selected_tier == 2
    assert d_fail.formal_verified is False
    assert d_fail.action == SAFE_HOLD_ACTION
    assert d_fail.compute_aware_reward == 0.0


def test_conformal_calibration_and_cli_json_export(tmp_path: Path) -> None:
    router = TieredEdgeServingRouter(vram_cap_gib=24.0)
    rng = np.random.default_rng(123)
    x_cal = np.zeros((32, 24), dtype=np.float32)
    y_cal = np.zeros((32,), dtype=np.int64)
    for i in range(32):
        cls = i % 4
        y_cal[i] = cls
        x_cal[i, cls * 2 : cls * 2 + 2] = 3.0 + float(rng.normal(0.0, 0.1))

    tau = router.calibrate_conformal_threshold(x_cal, y_cal, alpha=0.10)
    assert 0.55 <= tau <= 0.98

    out_json = tmp_path / "tiered_report.json"
    rc = main(["--vram-cap-gib", "24", "--json-out", str(out_json)])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["formal_verified_rate"] == 1.0
    assert payload["all_within_vram_cap"] is True
    assert payload["flop_reduction_ratio_vs_frontier"] > 10.0
    assert payload["vram_1m_snapshot"]["kv_compression_vs_dense"] >= 32.0
