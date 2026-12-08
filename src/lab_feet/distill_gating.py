"""Teacher-quality gating for distillation, benchmark arms (#43).

Arms, all with the same student architecture and trainer:

- ``ce``: same-trainer CE student (``alpha = 1.0``).
- ``kl_ce``: the current fixed objective (``alpha = 0.25``, ``T = 4``).
- ``dataset_gate``: ``kl_ce`` unless the teacher is worse than a CE student on
  an inner gate split carved from train, in which case ``ce``.
- ``sample_mask``: ``kl_ce`` with the KL term dropped on training samples the
  teacher misclassifies.
- ``sample_mask_conf``: as above, scaled by teacher confidence in the label.
- ``tuned``: ``(alpha, T)`` picked on the inner gate split from a small grid,
  then retrained on the full train split.

The validation split is only used for checkpoint selection and quantizer
calibration, as in :func:`lab_feet.datasets.run_open_dataset_distill_quantize`;
gate and grid decisions use the inner split only, so validation data never
selects the model a second time.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.neural_network import MLPClassifier

from .distill import (
    dataset_level_kd_gate,
    distill_kl_student,
    fit_sklearn_mlp,
    teacher_kl_sample_weights,
)
from .frontier import quantize_model_wht_gptq
from .runtime import accuracy, forward

ARMS: tuple[str, ...] = ("ce", "kl_ce", "dataset_gate", "sample_mask", "sample_mask_conf", "tuned")
DEFAULT_GRID: tuple[tuple[float, float], ...] = tuple(
    (a, t) for a in (0.25, 0.5, 0.75, 1.0) for t in (2.0, 4.0)
)


def _teacher_logits(teacher: MLPClassifier, X: np.ndarray, n_classes: int) -> tuple[Any, np.ndarray]:
    from .datasets import _expand_teacher_logits_to_n_classes

    return _expand_teacher_logits_to_n_classes(teacher, X, n_classes)


def run_gating_arms(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    n_classes: int,
    *,
    seed: int = 0,
    teacher_hidden: tuple[int, ...] = (128, 64),
    student_hidden: tuple[int, ...] = (32,),
    teacher_max_iter: int = 260,
    student_epochs: int = 180,
    alpha: float = 0.25,
    temperature: float = 4.0,
    grid: Sequence[tuple[float, float]] = DEFAULT_GRID,
    gate_fraction: float = 0.2,
    include_wht_gptq: bool = True,
    split_fn: Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Train every arm on one split and return test (and W4A8) accuracies."""
    if split_fn is None:
        from .datasets import _safe_split_arrays as split_fn  # noqa: N806

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        teacher = MLPClassifier(hidden_layer_sizes=teacher_hidden, max_iter=teacher_max_iter, random_state=seed)
        fit_sklearn_mlp(teacher, X_tr, y_tr)
    t_layers, t_logits_tr = _teacher_logits(teacher, X_tr, n_classes)

    # Inner gate split carved from train only.
    X_in, X_gate, y_in, y_gate = split_fn(X_tr, y_tr, test_size=gate_fraction, seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        teacher_in = MLPClassifier(hidden_layer_sizes=teacher_hidden, max_iter=teacher_max_iter, random_state=seed)
        fit_sklearn_mlp(teacher_in, X_in, y_in)
    t_in_layers, t_logits_in = _teacher_logits(teacher_in, X_in, n_classes)

    def _train(Xa, ya, tl, a, t, w=None, Xv=None, yv=None):
        layers, _ = distill_kl_student(
            Xa, ya, tl, X_val=Xv, y_val=yv, hidden_sizes=student_hidden, temperature=t,
            alpha=a, epochs=student_epochs, seed=seed, kl_sample_weights=w,
        )
        return layers

    # Inner-split decisions (no validation data involved).
    grid_scores = []
    for a, t in grid:
        layers = _train(X_in, y_in, t_logits_in, a, t)
        grid_scores.append({"alpha": a, "temperature": t, "gate_acc": round(accuracy(layers, X_gate, y_gate), 4)})
    ce_gate_acc = next(g["gate_acc"] for g in grid_scores if g["alpha"] == 1.0 and g["temperature"] == temperature) \
        if any(g["alpha"] == 1.0 and g["temperature"] == temperature for g in grid_scores) \
        else accuracy(_train(X_in, y_in, t_logits_in, 1.0, temperature), X_gate, y_gate)
    teacher_gate_acc = accuracy(t_in_layers, X_gate, y_gate)
    gate = dataset_level_kd_gate(teacher_gate_acc, ce_gate_acc, alpha=alpha)
    best = max(grid_scores, key=lambda g: (g["gate_acc"], -abs(g["alpha"] - alpha)))

    arms_layers: dict[str, Any] = {}
    arms_layers["ce"] = _train(X_tr, y_tr, t_logits_tr, 1.0, temperature, Xv=X_val, yv=y_val)
    arms_layers["kl_ce"] = _train(X_tr, y_tr, t_logits_tr, alpha, temperature, Xv=X_val, yv=y_val)
    arms_layers["dataset_gate"] = arms_layers["kl_ce"] if gate["use_kd"] else arms_layers["ce"]
    for arm, mode in (("sample_mask", "mask"), ("sample_mask_conf", "mask_conf")):
        w = teacher_kl_sample_weights(t_logits_tr, y_tr, mode=mode)
        arms_layers[arm] = _train(X_tr, y_tr, t_logits_tr, alpha, temperature, w=w, Xv=X_val, yv=y_val)
    if best["alpha"] == 1.0 and best["temperature"] == temperature:
        arms_layers["tuned"] = arms_layers["ce"]
    elif best["alpha"] == alpha and best["temperature"] == temperature:
        arms_layers["tuned"] = arms_layers["kl_ce"]
    else:
        arms_layers["tuned"] = _train(X_tr, y_tr, t_logits_tr, best["alpha"], best["temperature"], Xv=X_val, yv=y_val)

    out: dict[str, Any] = {
        "seed": int(seed),
        "teacher_test_acc": round(accuracy(t_layers, X_te, y_te), 4),
        "teacher_train_acc": round(float((t_logits_tr.argmax(axis=1) == y_tr).mean()), 4),
        "gate": gate,
        "tuned_choice": {"alpha": best["alpha"], "temperature": best["temperature"]},
        "grid": grid_scores,
        "arms": {},
    }
    for arm in ARMS:
        layers = arms_layers[arm]
        row = {"test_acc": round(float((forward(layers, X_te).argmax(axis=1) == y_te).mean()), 4)}
        if include_wht_gptq:
            q = quantize_model_wht_gptq(layers, bits=4, X_cal=X_val, seed=seed)
            row["wht_gptq_w4a8_test_acc"] = round(float((q.forward_int8(X_te, act_bits=8).argmax(axis=1) == y_te).mean()), 4)
        out["arms"][arm] = row
    return out


def summarize(per_run: Sequence[dict[str, Any]], *, tie_eps: float = 0.0) -> dict[str, Any]:
    """Mean accuracy per arm and win/tie/loss against ``ce`` and ``tuned``."""
    summary: dict[str, Any] = {}
    for arm in ARMS:
        accs = [r["arms"][arm]["test_acc"] for r in per_run]
        row: dict[str, Any] = {"mean_test_acc": round(float(np.mean(accs)), 4)}
        q = [r["arms"][arm].get("wht_gptq_w4a8_test_acc") for r in per_run]
        if all(v is not None for v in q):
            row["mean_wht_gptq_w4a8_test_acc"] = round(float(np.mean(q)), 4)
        for ref in ("ce", "tuned"):
            if arm == ref:
                continue
            d = [r["arms"][arm]["test_acc"] - r["arms"][ref]["test_acc"] for r in per_run]
            row[f"wtl_vs_{ref}"] = [
                int(sum(x > tie_eps for x in d)),
                int(sum(abs(x) <= tie_eps for x in d)),
                int(sum(x < -tie_eps for x in d)),
            ]
            row[f"mean_diff_vs_{ref}"] = round(float(np.mean(d)), 4)
        summary[arm] = row
    return summary


__all__ = ["ARMS", "DEFAULT_GRID", "run_gating_arms", "summarize"]
