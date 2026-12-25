import numpy as np
import pytest

from lab_feet.frontier import test_time_batch_normalize as batch_ttn
from lab_feet.streaming_ttn import StreamingTTN, stream_normalize


def _src(d=4):
    return np.zeros(d), np.ones(d)


def test_window_matches_full_batch_ttn_on_last_sample():
    rng = np.random.default_rng(0)
    X = rng.normal(2.0, 3.0, size=(16, 4))
    mu, sd = _src()
    ttn = StreamingTTN(mu, sd, mode="window", k=16, prior_strength=16.0)
    out = stream_normalize(X, ttn)
    ref = batch_ttn(X, source_mean=mu, source_std=sd, prior_strength=16.0)
    np.testing.assert_allclose(out[-1], ref[-1], rtol=1e-5, atol=1e-5)


def test_window_is_causal_and_bounded():
    X = np.arange(20, dtype=float).reshape(10, 2)
    ttn = StreamingTTN(np.zeros(2), np.ones(2), mode="window", k=3)
    for row in X:
        ttn.update(row)
    np.testing.assert_allclose(ttn._mean, X[-3:].mean(axis=0))
    np.testing.assert_allclose(ttn._var, X[-3:].var(axis=0))


def test_ema_tracks_shift():
    rng = np.random.default_rng(1)
    ttn = StreamingTTN(np.zeros(3), np.ones(3), mode="ema", rate=0.05)
    for _ in range(400):
        ttn.update(rng.normal(5.0, 1.0, size=3))
    assert np.all(np.abs(ttn._mean - 5.0) < 0.5)
    assert np.all(np.abs(ttn._var - 1.0) < 0.6)


def test_shrinkage_pulls_shifted_stream_toward_source():
    rng = np.random.default_rng(2)
    ttn = StreamingTTN(np.zeros(2), np.ones(2), mode="ema", rate=0.02, prior_strength=4.0)
    outs = stream_normalize(rng.normal(10.0, 1.0, size=(500, 2)), ttn)
    assert np.abs(outs[-100:].mean()) < 1.5  # re-centred near the source mean


def test_freeze_keeps_state():
    ttn = StreamingTTN(np.zeros(2), np.ones(2), mode="ema", rate=0.1)
    ttn.update(np.array([1.0, 1.0]))
    before = (ttn.count, ttn._mean.copy(), ttn._var.copy())
    ttn.step(np.array([100.0, 100.0]), freeze=True)
    assert ttn.count == before[0]
    np.testing.assert_array_equal(ttn._mean, before[1])
    np.testing.assert_array_equal(ttn._var, before[2])


def test_fixed_point_state_is_on_int16_grid():
    ttn = StreamingTTN(np.zeros(3), np.ones(3), mode="ema", rate=0.05, fixed_point=True, frac_bits=8)
    rng = np.random.default_rng(3)
    for _ in range(50):
        ttn.update(rng.normal(size=3))
    for arr in (ttn._mean, ttn._var):
        q = arr * 256.0
        np.testing.assert_allclose(q, np.rint(q))
        assert np.all(np.abs(q) <= 32767)


def test_state_bytes():
    mu, sd = np.zeros(128), np.ones(128)
    assert StreamingTTN(mu, sd, mode="ema").state_bytes() == 2 * 128 * 2 + 2
    assert StreamingTTN(mu, sd, mode="window", k=8).state_bytes() == 8 * 128 * 2 + 2
    assert StreamingTTN(np.zeros(32), np.ones(32), mode="ema").state_bytes() == 130


def test_single_sample_returns_input():
    ttn = StreamingTTN(np.zeros(2), np.ones(2), mode="window", k=1)
    x = np.array([3.0, -2.0])
    np.testing.assert_allclose(ttn.step(x), x)


@pytest.mark.parametrize("kwargs", [{"mode": "bad"}, {"mode": "window", "k": 0}, {"mode": "ema", "rate": 0.0}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        StreamingTTN(np.zeros(2), np.ones(2), **kwargs)


# --- #47: label-shift robust modes -----------------------------------------------------------


def _label_blocked_stream(offset, *, run_len=150, n_classes=3, d=4, seed=0):
    """Class means at +-3 on one axis each, label runs of ``run_len``, constant ``offset`` drift."""
    rng = np.random.default_rng(seed)
    class_means = np.zeros((n_classes, d))
    for c in range(n_classes):
        class_means[c, c % d] = 3.0 if c % 2 == 0 else -3.0
    y = np.repeat(np.arange(n_classes), run_len)
    y = np.concatenate([y, y])  # two passes over all classes
    X = class_means[y] + rng.normal(0.0, 0.3, size=(len(y), d)) + offset
    src_mean = class_means.mean(axis=0)
    src_std = np.sqrt(np.var(class_means, axis=0) + 0.09)
    return X, y, class_means, src_mean, src_std


def _nearest_mean_predict(class_means):
    return lambda row: int(np.argmin(np.sum((class_means - row) ** 2, axis=1)))


def test_class_ema_recovers_offset_on_label_blocked_stream_without_cancelling_classes():
    offset = np.array([1.2, -0.8, 0.5, 0.0])
    X, y, cm, mu, sd = _label_blocked_stream(offset)
    ttn = StreamingTTN(mu, sd, mode="class_ema", rate=0.02, prior_strength=4.0, source_class_means=cm)
    out = stream_normalize(X, ttn, predict=_nearest_mean_predict(cm))
    np.testing.assert_allclose(ttn.drift_offset(), offset, atol=0.15)
    # Class signal survives: late samples sit near their own source class mean.
    late = slice(len(y) // 2, None)
    resid = out[late] - cm[y[late]]
    assert np.abs(resid.mean(axis=0)).max() < 0.25
    acc = np.mean([_nearest_mean_predict(cm)(r) == t for r, t in zip(out[late], y[late])])
    assert acc > 0.99


def test_plain_ema_cancels_class_signal_on_the_same_stream():
    """The failure mode from #47: a long single-class run is read as drift."""
    offset = np.array([1.2, -0.8, 0.5, 0.0])
    X, y, cm, mu, sd = _label_blocked_stream(offset)
    ttn = StreamingTTN(mu, sd, mode="ema", rate=0.02, prior_strength=4.0)
    out = stream_normalize(X, ttn)
    late = slice(len(y) // 2, None)
    # Inside each run the normalized samples drift toward the global source mean.
    acc = np.mean([_nearest_mean_predict(cm)(r) == t for r, t in zip(out[late], y[late])])
    assert acc < 0.9


def test_balanced_window_caps_each_predicted_class():
    X, _, cm, mu, sd = _label_blocked_stream(np.zeros(4), run_len=40)
    ttn = StreamingTTN(mu, sd, mode="balanced_window", k=6, source_class_means=cm)
    assert ttn.class_cap == 2
    predict = _nearest_mean_predict(cm)
    for row in X[:120]:
        ttn.step(row, predict=predict)
        counts = np.bincount(ttn._slot_cls[ttn._slot_cls >= 0], minlength=3)
        # A 40-sample run of one class never takes more than its cap of slots.
        assert counts.max() <= ttn.class_cap
    # After a full pass the window holds two samples of every class.
    np.testing.assert_array_equal(np.bincount(ttn._slot_cls, minlength=3), [2, 2, 2])


def test_balanced_window_recovers_offset_on_label_blocked_stream():
    offset = np.array([1.0, -1.0, 0.5, 0.0])
    X, _, cm, mu, sd = _label_blocked_stream(offset)
    ttn = StreamingTTN(mu, sd, mode="balanced_window", k=12, prior_strength=0.0, source_class_means=cm)
    stream_normalize(X, ttn, predict=_nearest_mean_predict(cm))
    np.testing.assert_allclose(ttn._mean - cm.mean(axis=0), offset, atol=0.25)


def test_class_modes_need_predictions_and_class_means():
    mu, sd = np.zeros(2), np.ones(2)
    with pytest.raises(ValueError):
        StreamingTTN(mu, sd, mode="class_ema")
    ttn = StreamingTTN(mu, sd, mode="class_ema", source_class_means=np.eye(2))
    with pytest.raises(ValueError):
        ttn.step(np.zeros(2))
    with pytest.raises(ValueError):
        ttn.update(np.zeros(2), predicted_class=5)


def test_class_mode_freeze_and_fixed_point_state():
    cm = np.array([[1.0, 0.0], [0.0, 1.0]])
    ttn = StreamingTTN(np.zeros(2), np.ones(2), mode="class_ema", rate=0.1, fixed_point=True, source_class_means=cm)
    ttn.step(np.array([1.3, 0.2]), predict=lambda r: 0)
    before = (ttn.count, ttn._cls_off.copy())
    ttn.step(np.array([50.0, 50.0]), freeze=True, predict=lambda r: 1)
    assert ttn.count == before[0]
    np.testing.assert_array_equal(ttn._cls_off, before[1])
    q = ttn._cls_off * 256.0
    np.testing.assert_allclose(q, np.rint(q))


def test_class_mode_state_bytes():
    cm32 = np.zeros((6, 32))
    assert StreamingTTN(np.zeros(32), np.ones(32), mode="class_ema", source_class_means=cm32).state_bytes() == 6 * 32 * 2 + 2 + 1
    assert (
        StreamingTTN(np.zeros(32), np.ones(32), mode="balanced_window", k=6, source_class_means=cm32).state_bytes()
        == 6 * 32 * 2 + 6 + 2
    )
    cm128 = np.zeros((6, 128))
    assert StreamingTTN(np.zeros(128), np.ones(128), mode="class_ema", source_class_means=cm128).state_bytes() > 512


def test_committed_replay_receipt_is_consistent_with_criteria_and_readme():
    """#47: the receipt records the label-shift robust modes and the README quotes it."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    rep = json.loads((root / "benchmarks" / "results" / "streaming_ttn_gas_drift.json").read_text(encoding="utf-8"))
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "benchmarks/results/streaming_ttn_gas_drift.json" in readme
    for tag in ("full_128d", "mcu_32d"):
        out = rep[tag]
        modes = {r["mode"] for r in out["runs"]}
        assert {"window", "ema", "class_ema", "balanced_window"} <= modes
        assert all(r.get("k") != 1 for r in out["runs"] if r["mode"] == "window")
        for run in out["runs"]:
            c = run["criteria"]
            assert c["within_sram_budget"] == (run["state_bytes"] <= out["sram_budget_bytes"])
        for s in out["settings_meeting_success_in_both_orders"]:
            assert s["state_bytes"] <= out["sram_budget_bytes"]
        best = out["best_file_order_batch6_by_mode"]["class_ema"]
        assert f"{best['batch6_accepted_accuracy_pct']:.2f}" in readme
    # Label-blocked file order: class_ema meets the accuracy rule in both orders at 128 features.
    ok = rep["full_128d"]["settings_meeting_accuracy_rule_in_both_orders_ignoring_sram_budget"]
    assert ok and all(s["mode"] == "class_ema" for s in ok)
