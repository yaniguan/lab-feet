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
