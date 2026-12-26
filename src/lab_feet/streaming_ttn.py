"""Causal streaming test-time normalization for drifting sensors (#42).

`test_time_batch_normalize` in :mod:`lab_feet.frontier` uses the mean and std
of a whole chronological batch, which an edge node beside an instrument never
sees. :class:`StreamingTTN` keeps per-feature running statistics that only use
samples seen so far, with either

* ``mode="window"``: a ring buffer of the last ``k`` samples, or
* ``mode="ema"``: an exponential moving average with rate ``rate``,

and applies the same empirical-Bayes shrinkage toward the source statistics as
the batch version (``w = n_eff / (n_eff + prior_strength)``). Updates can be
frozen while the drift monitor holds (``SAFE_HOLD``), so out-of-distribution
samples do not pull the statistics.

Both modes fail on label-blocked streams (#47): inside a long run of one class
the running mean is that class's mean, so subtracting it as "drift" removes
the class signal. Two label-shift robust modes use the classifier's prediction
``c_hat`` on the normalized sample (normalize, predict, then update):

* ``mode="class_ema"``: one EMA of ``x - source_class_means[c_hat]`` per
  predicted class; the drift offset is the average over classes seen so far,
  so a run of one class only moves that class's slot (category-balanced, as
  in RoTTA, CVPR 2023). Mean offset only; the scale is left at the source std.
* ``mode="balanced_window"``: a window of ``k`` samples holding at most
  ``ceil(k / C)`` per predicted class (prediction-balanced reservoir, as in
  NOTE, NeurIPS 2022); mean and std come from that window and the reference
  mean is the class-balanced source mean.

With ``fixed_point=True`` the state (window slots, running mean and variance)
is rounded to signed 16-bit integers with ``frac_bits`` fractional bits after
every update, mirroring what a C99 port would store. :meth:`state_bytes` gives
the analytic SRAM cost of that state.

:func:`replay_gas_drift_streaming` replays UCI gas-sensor drift Batches 2..10
through the existing int4 classifier and the TTN+CRC abstention, unchanged
except for the normalizer.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np

from .frontier import (
    calibrate_conformal_quantile,
    compute_aurc,
    msp_uncertainty_score,
    test_time_batch_normalize,
)

StreamMode = Literal["window", "ema", "class_ema", "balanced_window"]
CLASS_MODES = ("class_ema", "balanced_window")

INT16_MIN = -(1 << 15)
INT16_MAX = (1 << 15) - 1


def _to_fixed(x: np.ndarray, frac_bits: int) -> np.ndarray:
    scale = float(1 << frac_bits)
    q = np.clip(np.rint(np.asarray(x, dtype=np.float64) * scale), INT16_MIN, INT16_MAX)
    return q / scale


@dataclass
class StreamingTTN:
    """Per-feature causal normalizer with shrinkage toward source statistics."""

    source_mean: np.ndarray
    source_std: np.ndarray
    mode: StreamMode = "ema"
    k: int = 32
    rate: float = 0.05
    prior_strength: float = 16.0
    fixed_point: bool = False
    frac_bits: int = 8
    eps: float = 1e-5
    source_class_means: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.source_mean = np.asarray(self.source_mean, dtype=np.float64).ravel()
        self.source_std = np.maximum(np.asarray(self.source_std, dtype=np.float64).ravel(), self.eps)
        if self.source_mean.shape != self.source_std.shape:
            raise ValueError("source_mean and source_std must have the same shape")
        if self.mode not in ("window", "ema", *CLASS_MODES):
            raise ValueError(f"unknown mode {self.mode!r}")
        if self.mode in ("window", "balanced_window") and self.k < 1:
            raise ValueError("window size k must be >= 1")
        if self.mode in ("ema", "class_ema") and not (0.0 < self.rate <= 1.0):
            raise ValueError("EMA rate must be in (0, 1]")
        if not (0 <= self.frac_bits <= 14):
            raise ValueError("frac_bits must be in [0, 14]")
        if self.mode in CLASS_MODES:
            if self.source_class_means is None:
                raise ValueError(f"mode {self.mode!r} needs source_class_means")
            cm = np.asarray(self.source_class_means, dtype=np.float64)
            if cm.ndim != 2 or cm.shape[1] != self.source_mean.size:
                raise ValueError("source_class_means must have shape (n_classes, n_features)")
            self.source_class_means = cm
        self.reset()

    @property
    def n_features(self) -> int:
        return int(self.source_mean.size)

    @property
    def n_classes(self) -> int:
        return 0 if self.source_class_means is None else int(self.source_class_means.shape[0])

    @property
    def class_cap(self) -> int:
        """Per-class slot cap of the prediction-balanced window."""
        return -(-self.k // max(1, self.n_classes))

    def reset(self) -> None:
        d = self.n_features
        self.count = 0
        ring_slots = self.k if self.mode in ("window", "balanced_window") else 0
        self._ring = np.zeros((ring_slots, d), dtype=np.float64)
        self._head = 0
        self._mean = self.source_mean.copy()
        self._var = np.square(self.source_std)
        # Prediction-balanced window: class label per slot (-1 = empty), insertion stamp per slot.
        self._slot_cls = np.full(ring_slots, -1, dtype=np.int64)
        self._slot_age = np.zeros(ring_slots, dtype=np.int64)
        # Per-class drift EMA: offset per predicted class and a seen flag per class.
        self._cls_off = np.zeros((self.n_classes, d), dtype=np.float64)
        self._cls_seen = np.zeros(self.n_classes, dtype=bool)

    def _q(self, x: np.ndarray) -> np.ndarray:
        return _to_fixed(x, self.frac_bits) if self.fixed_point else x

    def update(self, x: np.ndarray, predicted_class: int | None = None) -> None:
        """Add one sample to the running statistics.

        Class modes need ``predicted_class``, the classifier's output on the
        normalized sample.
        """
        x = self._q(np.asarray(x, dtype=np.float64).ravel())
        if x.size != self.n_features:
            raise ValueError(f"expected {self.n_features} features, got {x.size}")
        if self.mode in CLASS_MODES:
            if predicted_class is None or not (0 <= int(predicted_class) < self.n_classes):
                raise ValueError(f"mode {self.mode!r} needs predicted_class in [0, {self.n_classes})")
            c = int(predicted_class)
        self.count += 1
        if self.mode == "window":
            self._ring[self._head] = x
            self._head = (self._head + 1) % self.k
            n = min(self.count, self.k)
            buf = self._ring[:n] if self.count < self.k else self._ring
            self._mean = buf.mean(axis=0)
            self._var = buf.var(axis=0)
        elif self.mode == "ema":
            if self.count == 1:
                self._mean = x.copy()
                self._var = np.zeros_like(x)
            else:
                delta = x - self._mean
                self._mean = self._mean + self.rate * delta
                self._var = (1.0 - self.rate) * (self._var + self.rate * delta * delta)
        elif self.mode == "class_ema":
            assert self.source_class_means is not None
            resid = x - self.source_class_means[c]
            if not self._cls_seen[c]:
                self._cls_off[c] = resid
                self._cls_seen[c] = True
            else:
                self._cls_off[c] = self._cls_off[c] + self.rate * (resid - self._cls_off[c])
            self._cls_off[c] = self._q(self._cls_off[c])
            return
        else:  # balanced_window
            self._insert_balanced(x, c)
            filled = self._slot_cls >= 0
            buf = self._ring[filled]
            self._mean = buf.mean(axis=0)
            self._var = buf.var(axis=0)
        self._mean = self._q(self._mean)
        self._var = np.maximum(self._q(self._var), 0.0)

    def _insert_balanced(self, x: np.ndarray, c: int) -> None:
        empty = np.flatnonzero(self._slot_cls < 0)
        counts = np.bincount(self._slot_cls[self._slot_cls >= 0], minlength=self.n_classes)
        if counts[c] >= self.class_cap:
            # Class at its cap: replace its oldest slot.
            own = np.flatnonzero(self._slot_cls == c)
            slot = int(own[np.argmin(self._slot_age[own])])
        elif empty.size:
            slot = int(empty[0])
        else:
            # Full window: evict the oldest slot of the most represented class.
            top = int(np.argmax(counts))
            own = np.flatnonzero(self._slot_cls == top)
            slot = int(own[np.argmin(self._slot_age[own])])
        self._ring[slot] = x
        self._slot_cls[slot] = c
        self._slot_age[slot] = self.count

    def effective_n(self) -> float:
        if self.mode == "window":
            return float(min(self.count, self.k))
        if self.mode == "balanced_window":
            return float(np.count_nonzero(self._slot_cls >= 0))
        # Effective sample size of an EMA: (2 - rate) / rate at steady state.
        return float(min(self.count, (2.0 - self.rate) / self.rate))

    def drift_offset(self) -> np.ndarray:
        """Current per-feature drift offset estimate of ``class_ema`` (zeros before any update)."""
        if not np.any(self._cls_seen):
            return np.zeros(self.n_features)
        return self._cls_off[self._cls_seen].mean(axis=0)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Normalize one sample (or rows) with the current statistics."""
        x = np.asarray(x, dtype=np.float64)
        n_eff = self.effective_n()
        if n_eff < 2:
            return x.astype(np.float32)
        w = n_eff / (n_eff + max(0.0, float(self.prior_strength)))
        if self.mode == "class_ema":
            return (x - w * self.drift_offset()).astype(np.float32)
        ref_mean = self.source_mean
        if self.mode == "balanced_window":
            assert self.source_class_means is not None
            ref_mean = self.source_class_means.mean(axis=0)
        sd = np.sqrt(self._var)
        sd = np.where(sd > self.eps, sd, self.source_std)
        eff_mu = w * self._mean + (1.0 - w) * ref_mean
        eff_sd = np.maximum(w * sd + (1.0 - w) * self.source_std, self.eps)
        return (((x - eff_mu) / eff_sd) * self.source_std + ref_mean).astype(np.float32)

    def step(
        self,
        x: np.ndarray,
        *,
        freeze: bool = False,
        predict: Callable[[np.ndarray], int] | None = None,
    ) -> np.ndarray:
        """Update with ``x`` (unless frozen) and return its normalized value.

        Class modes normalize ``x`` with the current state first, classify the
        result with ``predict`` and then update with that predicted class.
        """
        if self.mode in CLASS_MODES:
            if predict is None:
                raise ValueError(f"mode {self.mode!r} needs a predict callable")
            out = self.normalize(x)
            if not freeze:
                self.update(x, predicted_class=int(predict(out)))
            return out
        if not freeze:
            self.update(x)
        return self.normalize(x)

    def state_bytes(self, bytes_per_value: int = 2, counter_bytes: int = 2) -> int:
        """Analytic SRAM bytes of the fixed-point state.

        Window: ``k`` ring slots of ``d`` int16 values plus a counter (mean and
        variance are recomputed from the ring). EMA: int16 mean and variance
        per feature plus a counter. Class EMA: ``C x d`` int16 offsets, a
        counter and one seen bit per class. Balanced window: ``k`` ring slots,
        one class byte per slot and a counter (insertion order is kept by
        compacting the ring, so no per-slot timestamps). Source statistics and
        class means are constants in flash and are not counted.
        """
        d = self.n_features
        if self.mode == "window":
            return self.k * d * bytes_per_value + counter_bytes
        if self.mode == "class_ema":
            return self.n_classes * d * bytes_per_value + counter_bytes + -(-self.n_classes // 8)
        if self.mode == "balanced_window":
            return self.k * d * bytes_per_value + self.k + counter_bytes
        return 2 * d * bytes_per_value + counter_bytes


def stream_normalize(
    X: np.ndarray,
    ttn: StreamingTTN,
    *,
    freeze_mask: np.ndarray | None = None,
    predict: Callable[[np.ndarray], int] | None = None,
) -> np.ndarray:
    """Run ``ttn.step`` over rows of ``X`` in order (state carries over)."""
    X = np.asarray(X, dtype=np.float64)
    out = np.empty(X.shape, dtype=np.float32)
    for i in range(X.shape[0]):
        out[i] = ttn.step(
            X[i],
            freeze=bool(freeze_mask[i]) if freeze_mask is not None else False,
            predict=predict,
        )
    return out


def _abstainer_metrics(preds: np.ndarray, y: np.ndarray, u: np.ndarray, tau: float) -> dict[str, float]:
    n = int(len(y))
    corr = preds == y
    abstain = u > tau
    n_acc = n - int(abstain.sum())
    return {
        "coverage_pct": round(100.0 * n_acc / max(1, n), 4),
        "accepted_accuracy_pct": round(100.0 * int((corr & ~abstain).sum()) / n_acc, 4) if n_acc else 100.0,
        "silent_error_rate_pct": round(100.0 * int((~corr & ~abstain).sum()) / max(1, n), 4),
        "aurc": round(float(compute_aurc(u, corr)), 4),
    }


def fit_drift_artifacts(dataset: Any, *, max_monitor_features: int | None = None, seed: int = 0) -> dict[str, Any]:
    """Fit the classifier and TTN+CRC threshold exactly as
    :func:`lab_feet.datasets.evaluate_temporal_drift_abstaining_int4` does
    (Batch 1 source, 60/20/20 split, same normalizer, feature selection,
    classifier and conformal threshold)."""
    from .datasets import (
        DeterministicFeatureNormalizer,
        _load_drift_classifier_cls,
        _safe_split_arrays,
    )

    unique_batches = sorted(int(b) for b in np.unique(dataset.batch_ids))
    src_set = {unique_batches[0]}
    src_mask = np.isin(dataset.batch_ids, list(src_set))
    X_src_dev, _, y_src_dev, _ = _safe_split_arrays(dataset.X[src_mask], dataset.y[src_mask], test_size=0.20, seed=seed)
    X_tr_raw, X_cal_raw, y_tr, y_cal = _safe_split_arrays(X_src_dev, y_src_dev, test_size=0.25, seed=seed)
    norm = DeterministicFeatureNormalizer(kind=dataset.spec.default_normalizer).fit(X_tr_raw)
    X_tr_full = norm.transform(X_tr_raw)
    X_cal_full = norm.transform(X_cal_raw)
    if max_monitor_features is not None and max_monitor_features < dataset.spec.n_features:
        overall_mean = np.mean(X_tr_full, axis=0)
        between_var = np.zeros(dataset.spec.n_features, dtype=np.float64)
        for c in range(dataset.spec.n_classes):
            c_mask = y_tr == c
            if np.any(c_mask):
                diff = np.mean(X_tr_full[c_mask], axis=0) - overall_mean
                between_var += float(np.sum(c_mask)) * np.square(diff)
        feat_idx = np.sort(np.argsort(-between_var, kind="mergesort")[:max_monitor_features])
    else:
        feat_idx = np.arange(dataset.spec.n_features, dtype=np.int64)
    X_tr, X_cal = X_tr_full[:, feat_idx], X_cal_full[:, feat_idx]
    clf = _load_drift_classifier_cls()(n_features=int(feat_idx.size), n_hidden=32, n_classes=dataset.spec.n_classes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        clf.fit_and_calibrate(X_tr, y_tr, X_cal, y_cal, seed=seed)
    cal_5gate = float(np.mean([clf.predict_drift_abstaining_int4(X_cal[i]).abstained for i in range(len(X_cal))]))
    src_mean = np.mean(X_tr, axis=0)
    src_std = np.maximum(np.std(X_tr, axis=0), 1e-5)
    src_class_means = np.stack(
        [X_tr[y_tr == c].mean(axis=0) if np.any(y_tr == c) else src_mean for c in range(dataset.spec.n_classes)]
    )
    X_cal_ttn = test_time_batch_normalize(X_cal, source_mean=src_mean, source_std=src_std)
    cal_u = msp_uncertainty_score(clf.predict_int4_logits(X_cal_ttn, dequantize=True, react_rectify=True))
    tau = calibrate_conformal_quantile(cal_u, alpha=max(cal_5gate, 0.05))
    return {
        "clf": clf,
        "norm": norm,
        "feat_idx": feat_idx,
        "source_mean": src_mean,
        "source_std": src_std,
        "source_class_means": src_class_means,
        "tau_ttn_crc": float(tau),
        "source_batches": sorted(src_set),
        "drift_batches": [b for b in unique_batches if b not in src_set],
    }


def replay_gas_drift_streaming(
    dataset: Any,
    *,
    windows: Sequence[int] = (8, 32, 128),
    ema_rates: Sequence[float] = (0.01, 0.05, 0.2),
    class_ema_rates: Sequence[float] = (0.005, 0.01, 0.02),
    balanced_windows: Sequence[int] = (6, 12, 36),
    orders: Sequence[str] = ("file", "shuffled"),
    max_monitor_features: int | None = None,
    fixed_point: bool = True,
    prior_strength: float = 16.0,
    seed: int = 0,
    sram_budget_bytes: int = 512,
) -> dict[str, Any]:
    """Replay drift Batches 2..10 as one causal stream per ordering.

    ``file`` keeps the file order inside each batch; ``shuffled`` permutes
    samples within each batch with ``seed``. Batch order is always
    chronological, and the normalizer state carries over between batches.
    The raw batch files are blocked by label, so ``file`` order is the
    label-shifted stream a bench instrument produces (#47). A window of
    ``k = 1`` never reaches two effective samples and is the identity, so it is
    not in the default grid.
    """
    art = fit_drift_artifacts(dataset, max_monitor_features=max_monitor_features, seed=seed)
    clf, tau = art["clf"], art["tau_ttn_crc"]
    batches: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for b in art["drift_batches"]:
        mask = dataset.batch_ids == b
        Xb = art["norm"].transform(dataset.X[mask])[:, art["feat_idx"]]
        yb = dataset.y[mask]
        hold = np.array([clf.predict_drift_abstaining_int4(Xb[i]).abstained for i in range(len(Xb))], dtype=bool)
        batches.append((b, Xb, yb, hold))

    def _predict(Xn: np.ndarray, y: np.ndarray) -> dict[str, float]:
        logits = clf.predict_int4_logits(Xn, dequantize=True, react_rectify=True)
        return _abstainer_metrics(logits.argmax(axis=1), y, msp_uncertainty_score(logits), tau)

    reference: dict[str, Any] = {}
    for b, Xb, yb, _ in batches:
        naive = np.array([clf.predict_naive_int4_argmax(Xb[i]).class_id for i in range(len(Xb))])
        naive_acc = 100.0 * float(np.mean(naive == yb))
        full = _predict(test_time_batch_normalize(Xb, source_mean=art["source_mean"], source_std=art["source_std"]), yb)
        reference[str(b)] = {
            "n_samples": int(len(yb)),
            "naive_int4_accuracy_pct": round(naive_acc, 4),
            "naive_int4_silent_error_rate_pct": round(100.0 - naive_acc, 4),
            "full_batch_ttn_crc": full,
            "no_ttn_crc": _predict(Xb.astype(np.float32), yb),
        }

    configs: list[dict[str, Any]] = []
    for k in windows:
        configs.append({"mode": "window", "k": int(k)})
    for r in ema_rates:
        configs.append({"mode": "ema", "rate": float(r)})
    for r in class_ema_rates:
        configs.append({"mode": "class_ema", "rate": float(r)})
    for k in balanced_windows:
        configs.append({"mode": "balanced_window", "k": int(k)})

    def _predict_one(row: np.ndarray) -> int:
        return int(clf.predict_int4_logits(row[None, :], dequantize=True, react_rectify=True)[0].argmax())

    runs: list[dict[str, Any]] = []
    for order in orders:
        rng = np.random.default_rng(seed)
        perms = {b: (rng.permutation(len(yb)) if order == "shuffled" else np.arange(len(yb))) for b, _, yb, _ in batches}
        for cfg in configs:
            for freeze in (False, True):
                ttn = StreamingTTN(
                    art["source_mean"],
                    art["source_std"],
                    mode=cfg["mode"],
                    k=cfg.get("k", 32),
                    rate=cfg.get("rate", 0.05),
                    prior_strength=prior_strength,
                    fixed_point=fixed_point,
                    source_class_means=art["source_class_means"] if cfg["mode"] in CLASS_MODES else None,
                )
                per_batch: dict[str, Any] = {}
                for b, Xb, yb, hold in batches:
                    p = perms[b]
                    Xn = stream_normalize(
                        Xb[p],
                        ttn,
                        freeze_mask=hold[p] if freeze else None,
                        predict=_predict_one if cfg["mode"] in CLASS_MODES else None,
                    )
                    per_batch[str(b)] = _predict(Xn, yb[p])
                runs.append(
                    {
                        "order": order,
                        **cfg,
                        "freeze_on_safe_hold": freeze,
                        "state_bytes": ttn.state_bytes(),
                        "per_batch": per_batch,
                    }
                )

    def _ok(run: dict[str, Any]) -> dict[str, Any]:
        b6 = run["per_batch"].get("6", {}).get("accepted_accuracy_pct")
        silent_ok = all(
            run["per_batch"][b]["silent_error_rate_pct"] <= reference[b]["naive_int4_silent_error_rate_pct"]
            for b in run["per_batch"]
        )
        wins = sum(
            run["per_batch"][b]["accepted_accuracy_pct"] >= reference[b]["naive_int4_accuracy_pct"] + 5.0
            for b in run["per_batch"]
        )
        return {
            "within_sram_budget": run["state_bytes"] <= sram_budget_bytes,
            "batch6_accepted_accuracy_pct": b6,
            "batch6_ge_half_gap": b6 is not None and b6 >= 69.5,
            "silent_error_le_naive_all_batches": silent_ok,
            "batches_beating_naive_by_5pts": int(wins),
        }

    for run in runs:
        run["criteria"] = _ok(run)

    def _key(run: dict[str, Any]) -> tuple:
        return (run["mode"], run.get("k"), run.get("rate"), run["freeze_on_safe_hold"])

    success = []
    for run in runs:
        if run["order"] != "file":
            continue
        twin = next(r for r in runs if r["order"] == "shuffled" and _key(r) == _key(run)) if "shuffled" in orders else None
        both = [run] + ([twin] if twin else [])
        if all(
            r["criteria"]["within_sram_budget"]
            and r["criteria"]["batch6_ge_half_gap"]
            and r["criteria"]["silent_error_le_naive_all_batches"]
            for r in both
        ):
            success.append({k: run.get(k) for k in ("mode", "k", "rate", "freeze_on_safe_hold", "state_bytes")})

    best_file_order_batch6 = {}
    for mode in sorted({r["mode"] for r in runs}):
        cands = [r for r in runs if r["order"] == "file" and r["mode"] == mode]
        top = max(cands, key=lambda r: r["criteria"]["batch6_accepted_accuracy_pct"])
        best_file_order_batch6[mode] = {
            **{k: top.get(k) for k in ("k", "rate", "freeze_on_safe_hold", "state_bytes")},
            "batch6_accepted_accuracy_pct": top["criteria"]["batch6_accepted_accuracy_pct"],
        }

    def _meets_rule_ignoring_budget(run: dict[str, Any]) -> bool:
        c = run["criteria"]
        return bool(c["batch6_ge_half_gap"] and c["silent_error_le_naive_all_batches"])

    accuracy_rule_both_orders_any_budget = [
        {k: run.get(k) for k in ("mode", "k", "rate", "freeze_on_safe_hold", "state_bytes")}
        for run in runs
        if run["order"] == "file"
        and _meets_rule_ignoring_budget(run)
        and all(
            _meets_rule_ignoring_budget(r)
            for r in runs
            if r["order"] != "file" and _key(r) == _key(run)
        )
    ]

    return {
        "dataset_id": dataset.spec.dataset_id,
        "seed": seed,
        "n_features": int(art["feat_idx"].size),
        "fixed_point_state": fixed_point,
        "frac_bits": 8,
        "prior_strength": prior_strength,
        "tau_ttn_crc": round(tau, 6),
        "sram_budget_bytes": sram_budget_bytes,
        "reference": reference,
        "runs": runs,
        "settings_meeting_success_in_both_orders": success,
        "settings_meeting_accuracy_rule_in_both_orders_ignoring_sram_budget": accuracy_rule_both_orders_any_budget,
        "best_file_order_batch6_by_mode": best_file_order_batch6,
    }


__all__ = [
    "CLASS_MODES",
    "StreamingTTN",
    "fit_drift_artifacts",
    "replay_gas_drift_streaming",
    "stream_normalize",
]
