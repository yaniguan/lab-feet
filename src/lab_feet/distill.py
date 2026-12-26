"""Knowledge distillation: zero-mean logit MSE, hybrid KL(T^2) + CE Adam trainer, and scoped sklearn fit."""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from .runtime import accuracy, forward, softmax


@dataclass(frozen=True)
class TrainingDiagnostics:
    """Convergence diagnostics captured without mutating global warning filters."""

    n_iter: int
    final_loss: float
    converged: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_sklearn_mlp(model: Any, X: np.ndarray, y: np.ndarray) -> TrainingDiagnostics:
    """Fit a scikit-learn MLP inside a scoped `catch_warnings` block and record convergence."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    hit_cap = any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return TrainingDiagnostics(
        n_iter=int(getattr(model, "n_iter_", 0)),
        final_loss=float(getattr(model, "loss_", float("nan"))),
        converged=not hit_cap,
    )


def zero_mean_logits(logits: np.ndarray) -> np.ndarray:
    """Subtract sample-wise mean across classes (`sum_k z_{i,k} = 0`), required for Hinton MSE <-> KL equivalence."""
    arr = np.asarray(logits, dtype=np.float32)
    return arr - np.mean(arr, axis=1, keepdims=True)


def _log_softmax(z: np.ndarray) -> np.ndarray:
    z64 = np.asarray(z, dtype=np.float64)
    shifted = z64 - np.max(z64, axis=1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    return shifted - log_sum_exp


def kl_divergence_soft_targets(
    teacher_logits: np.ndarray,
    student_logits: np.ndarray,
    temperature: float,
) -> float:
    """Compute batch-mean `T^2 * KL(softmax(z_t / T) || softmax(z_s / T))` in float64."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}.")
    log_p = _log_softmax(teacher_logits / temperature)
    log_q = _log_softmax(student_logits / temperature)
    p = np.exp(log_p)
    kl_per_sample = np.sum(p * (log_p - log_q), axis=1)
    return float((temperature**2) * np.mean(kl_per_sample))


def _weighted_kl(
    teacher_logits: np.ndarray,
    student_logits: np.ndarray,
    temperature: float,
    weights: np.ndarray,
) -> float:
    """Batch-mean `T^2 * w_i * KL_i` (same scale as `kl_divergence_soft_targets` when `w = 1`)."""
    log_p = _log_softmax(np.asarray(teacher_logits, dtype=np.float64) / temperature)
    log_q = _log_softmax(np.asarray(student_logits, dtype=np.float64) / temperature)
    kl = np.sum(np.exp(log_p) * (log_p - log_q), axis=1)
    return float((temperature**2) * np.mean(np.asarray(weights, dtype=np.float64) * kl))


def teacher_kl_sample_weights(
    teacher_logits: np.ndarray,
    y: np.ndarray,
    *,
    mode: str = "mask",
) -> np.ndarray:
    """Per-sample KL weights from teacher quality on the training labels (#43).

    - `"mask"`: 1 where the teacher's argmax equals the label, 0 where it is wrong.
    - `"mask_conf"`: the mask times the teacher's softmax probability of the true label.
    - `"none"`: all ones (the current fixed-alpha objective).
    """
    z = np.asarray(teacher_logits, dtype=np.float64)
    y_i = np.asarray(y, dtype=np.int64)
    if z.ndim != 2 or z.shape[0] != y_i.shape[0]:
        raise ValueError("teacher_logits must be (n, C) with one label per row.")
    if mode == "none":
        return np.ones(len(y_i), dtype=np.float32)
    correct = (z.argmax(axis=1) == y_i).astype(np.float64)
    if mode == "mask":
        return correct.astype(np.float32)
    if mode == "mask_conf":
        p_true = softmax(z)[np.arange(len(y_i)), y_i]
        return (correct * p_true).astype(np.float32)
    raise ValueError(f"unknown mode {mode!r}; expected 'none', 'mask' or 'mask_conf'.")


def dataset_level_kd_gate(
    teacher_gate_acc: float,
    ce_student_gate_acc: float,
    *,
    alpha: float = 0.25,
    teacher_train_acc: float | None = None,
) -> dict[str, float | bool | str]:
    """Dataset-level distillation gate (#43, #49).

    If the teacher is less accurate than a same-trainer CE student on a held-out gate split, fall back
    to pure CE (`alpha = 1.0`); otherwise keep `alpha`. Returns the decision for the run report.

    `teacher_gate_acc` comes from a proxy teacher fit without the gate split, which can converge very
    differently from the teacher that actually produces the soft targets. When `teacher_train_acc`
    (that teacher's accuracy on its own training data, an optimistic bound on its held-out accuracy)
    is given, the gate uses `min(teacher_gate_acc, teacher_train_acc)`: a teacher that does not fit
    its training data as well as the CE student generalizes cannot be the better target.
    """
    eff_teacher = float(teacher_gate_acc)
    bound_by_train = False
    if teacher_train_acc is not None and float(teacher_train_acc) < eff_teacher:
        eff_teacher = float(teacher_train_acc)
        bound_by_train = True
    use_kd = eff_teacher >= float(ce_student_gate_acc)
    out: dict[str, float | bool | str] = {
        "teacher_gate_acc": round(float(teacher_gate_acc), 4),
        "ce_student_gate_acc": round(float(ce_student_gate_acc), 4),
        "use_kd": bool(use_kd),
        "alpha": float(alpha) if use_kd else 1.0,
    }
    if teacher_train_acc is not None:
        out["teacher_train_acc"] = round(float(teacher_train_acc), 4)
        out["teacher_bound_by_train_acc"] = bound_by_train
    if use_kd:
        out["reason"] = "teacher >= CE student on gate split"
    elif bound_by_train:
        out["reason"] = "teacher train accuracy < CE student on gate split; fall back to CE"
    else:
        out["reason"] = "teacher < CE student on gate split; fall back to CE"
    return out


def distill_kl_student(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    teacher_logits_tr: np.ndarray,
    *,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    hidden_sizes: tuple[int, ...] = (32,),
    temperature: float = 4.0,
    alpha: float = 0.25,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 64,
    epochs: int = 220,
    seed: int = 0,
    kl_sample_weights: np.ndarray | None = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], TrainingDiagnostics]:
    """Train a ReLU MLP student with exact hybrid KL-divergence (`T^2` scaled) + hard-label CE loss.

    Objective:
        L(theta) = (1 - alpha) * T^2 * KL(p_T || q_T) + alpha * CE(y, z_s) + 0.5 * wd * ||W||_F^2

    `kl_sample_weights` (optional, shape `(n_samples,)`, values in `[0, 1]`) scales the KL term per
    training sample, e.g. from `teacher_kl_sample_weights` to drop the soft target on samples the
    teacher misclassifies (#43). `None` keeps the unweighted objective exactly.

    Uses a scoped `np.random.default_rng(seed)` (never mutating global RNG state) and selects
    the best checkpoint on `(X_val, y_val)` when validation data is supplied.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}.")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}.")
    if len(hidden_sizes) < 1:
        raise ValueError("hidden_sizes must have at least one hidden layer.")

    w_kl: np.ndarray | None = None
    if kl_sample_weights is not None:
        w_kl = np.asarray(kl_sample_weights, dtype=np.float32).reshape(-1)
        if w_kl.shape[0] != np.asarray(X_tr).shape[0]:
            raise ValueError("kl_sample_weights must have one weight per training sample.")
        if not np.all(np.isfinite(w_kl)) or np.any(w_kl < 0.0) or np.any(w_kl > 1.0):
            raise ValueError("kl_sample_weights must be finite and in [0, 1].")

    rng = np.random.default_rng(seed)
    X_f = np.asarray(X_tr, dtype=np.float32)
    y_i = np.asarray(y_tr, dtype=np.int64)
    n_samples, d_in = X_f.shape
    n_classes = int(teacher_logits_tr.shape[1])

    # Precompute softened teacher probability distribution p_T = softmax(z_t / T)
    p_teacher = softmax((np.asarray(teacher_logits_tr, dtype=np.float64) / temperature)).astype(np.float32)

    # He / Glorot initialization using scoped Generator
    dims = [d_in, *hidden_sizes, n_classes]
    Ws: list[np.ndarray] = []
    bs: list[np.ndarray] = []
    for idx in range(len(dims) - 1):
        fan_in, fan_out = dims[idx], dims[idx + 1]
        scale = np.sqrt(2.0 / fan_in) if idx < len(dims) - 2 else np.sqrt(2.0 / (fan_in + fan_out))
        Ws.append(rng.normal(0.0, scale, size=(fan_in, fan_out)).astype(np.float32))
        bs.append(np.zeros(fan_out, dtype=np.float32))

    # Adam first and second moments
    mW = [np.zeros_like(W) for W in Ws]
    vW = [np.zeros_like(W) for W in Ws]
    mb = [np.zeros_like(b) for b in bs]
    vb = [np.zeros_like(b) for b in bs]
    beta1, beta2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)

    step = 0
    best_val_score = -float("inf")
    best_val_acc = -float("inf")
    best_train_loss = float("inf")
    last_improve_epoch = 0
    best_layers = [(W.copy(), b.copy()) for W, b in zip(Ws, bs)]
    final_loss = float("nan")
    L = len(Ws)

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n_samples)
        epoch_loss_sum = 0.0

        for start in range(0, n_samples, batch_size):
            idx_b = perm[start : start + batch_size]
            xb = X_f[idx_b]
            yb = y_i[idx_b]
            pt_b = p_teacher[idx_b]
            bsz = float(len(idx_b))

            # Forward pass caching pre-activations and activations
            acts: list[np.ndarray] = [xb]
            pre_acts: list[np.ndarray] = []
            h = xb
            for l_idx in range(L - 1):
                z_hid = h @ Ws[l_idx] + bs[l_idx]
                pre_acts.append(z_hid)
                h = np.maximum(z_hid, np.float32(0.0))
                acts.append(h)
            z_out = h @ Ws[-1] + bs[-1]

            # Soft-target gradient: d/dz_s [T^2 * KL(p_T || q_T)] = T * (softmax(z_s / T) - p_T)
            q_soft = softmax(z_out / np.float32(temperature)).astype(np.float32)
            grad_kl = np.float32(temperature) * (q_soft - pt_b)
            if w_kl is not None:
                grad_kl = grad_kl * w_kl[idx_b][:, None]

            # Hard-label gradient: d/dz_s [CE(y, z_s)] = softmax(z_s) - one_hot(y)
            q_hard = softmax(z_out).astype(np.float32)
            grad_ce = q_hard.copy()
            grad_ce[np.arange(len(idx_b)), yb] -= np.float32(1.0)

            dz = ((np.float32(1.0 - alpha) * grad_kl) + (np.float32(alpha) * grad_ce)) / np.float32(bsz)

            # Track batch loss
            if w_kl is None:
                kl_val = kl_divergence_soft_targets(
                    teacher_logits_tr[idx_b], z_out, temperature
                )
            else:
                kl_val = _weighted_kl(teacher_logits_tr[idx_b], z_out, temperature, w_kl[idx_b])
            log_q1 = _log_softmax(z_out)
            ce_val = float(-np.mean(log_q1[np.arange(len(idx_b)), yb]))
            epoch_loss_sum += ((1.0 - alpha) * kl_val + alpha * ce_val) * bsz

            # Backward pass across all layers
            gWs: list[np.ndarray] = [np.empty(0, dtype=np.float32)] * L
            gbs: list[np.ndarray] = [np.empty(0, dtype=np.float32)] * L
            grad_cur = dz
            for l_idx in range(L - 1, -1, -1):
                gWs[l_idx] = acts[l_idx].T @ grad_cur + np.float32(weight_decay) * Ws[l_idx]
                gbs[l_idx] = np.sum(grad_cur, axis=0)
                if l_idx > 0:
                    dh = grad_cur @ Ws[l_idx].T
                    grad_cur = dh * (pre_acts[l_idx - 1] > 0.0).astype(np.float32)

            # Adam parameter update
            step += 1
            bc1 = np.float32(1.0 - float(beta1) ** step)
            bc2 = np.float32(1.0 - float(beta2) ** step)
            lr_t = np.float32(lr) * np.sqrt(bc2) / bc1

            for l_idx in range(L):
                mW[l_idx] = beta1 * mW[l_idx] + (np.float32(1.0) - beta1) * gWs[l_idx]
                vW[l_idx] = beta2 * vW[l_idx] + (np.float32(1.0) - beta2) * (gWs[l_idx] * gWs[l_idx])
                Ws[l_idx] -= lr_t * mW[l_idx] / (np.sqrt(vW[l_idx]) + eps)

                mb[l_idx] = beta1 * mb[l_idx] + (np.float32(1.0) - beta1) * gbs[l_idx]
                vb[l_idx] = beta2 * vb[l_idx] + (np.float32(1.0) - beta2) * (gbs[l_idx] * gbs[l_idx])
                bs[l_idx] -= lr_t * mb[l_idx] / (np.sqrt(vb[l_idx]) + eps)

        final_loss = epoch_loss_sum / float(n_samples)
        cur_layers = [(W.copy(), b.copy()) for W, b in zip(Ws, bs)]
        if X_val is not None and y_val is not None:
            val_acc = accuracy(cur_layers, X_val, y_val)
            if val_acc > best_val_acc + 1e-6:
                best_val_acc = val_acc
                last_improve_epoch = epoch
            # Tie-break equal validation accuracies in favor of lower validation CE loss
            val_logits = forward(cur_layers, X_val)
            val_ce = float(-np.mean(_log_softmax(val_logits)[np.arange(len(y_val)), y_val]))
            score = val_acc - 1e-4 * val_ce
            if score >= best_val_score:
                best_val_score = score
                best_layers = cur_layers
        else:
            if final_loss < best_train_loss - 1e-3:
                best_train_loss = final_loss
                last_improve_epoch = epoch
            best_layers = cur_layers

    # Converged iff training ran beyond the stagnation window and validation accuracy (or train loss)
    # plateaued without improvement over the final `stagnation_window` epochs (#37).
    stagnation_window = max(3, min(20, epochs // 10))
    converged = bool(epochs > stagnation_window and (epochs - last_improve_epoch) >= stagnation_window)

    return best_layers, TrainingDiagnostics(
        n_iter=epochs,
        final_loss=float(final_loss),
        converged=converged,
    )
