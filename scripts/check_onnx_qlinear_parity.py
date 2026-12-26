"""CPU parity check: ONNX ``qlinear`` export vs ``forward_int8`` on the Wave 8 EdgeMLP path (#48).

The Wave 8 receipt (``wave8_real10_gpu.json``) was produced on GPU with the
pre-#48 exporter. This script re-trains same-trainer CE ``EdgeMLP`` students on
CPU on the same random splits and edge features (``build_edge_mlp_features``),
quantizes them with ``quantize_edge_mlp_wht_gptq`` exactly as Wave 8 does, and
measures ONNX Runtime top-1 agreement with ``forward_int8`` for

* ``exporter_current``: the exporter now in the tree, and
* ``exporter_legacy``: the same model with its static clips removed, which
  selects the old calibrated ``QLinearMatMul`` graph.

Only exporter parity is measured; the students are CPU CE students, not the
GPU KD students, so accuracies are not comparable to the Wave 8 columns.

Example::

    python scripts/check_onnx_qlinear_parity.py --data-dir data \
        --json-out benchmarks/results/onnx_qlinear_parity_cpu.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lab_feet.datasets import OPEN_EDGE_DATASETS, load_open_edge_dataset
from lab_feet.spectral_gpu import (
    SavitzkyGolaySNVTransform,
    build_edge_mlp_features,
    distill_edge_mlp_gpu,
    prepare_raw_splits,
    quantize_edge_mlp_wht_gptq,
    verify_onnx_qlinear_parity,
)


def _agg(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "per_seed": [round(float(v), 4) for v in arr],
    }


def run_one(ds_id: str, data_dir: str, seed: int, epochs: int, hidden: tuple[int, ...]) -> dict[str, Any]:
    ds = load_open_edge_dataset(ds_id, data_dir=data_dir)
    X_tr_raw, y_tr, X_val_raw, y_val, X_te_raw, y_te = prepare_raw_splits(ds, split_mode="random", seed=seed)
    front = SavitzkyGolaySNVTransform(modality=ds.spec.modality)
    _, _, _, (F_tr, F_val, F_te), _ = build_edge_mlp_features(front, X_tr_raw, X_val_raw, X_te_raw)
    student, _ = distill_edge_mlp_gpu(
        F_tr, y_tr, X_val=F_val, y_val=y_val, hidden_sizes=hidden, n_classes=ds.spec.n_classes,
        alpha=1.0, beta_feat=0.0, epochs=epochs, device="cpu", seed=seed,
    )
    q = quantize_edge_mlp_wht_gptq(student, F_val, bits=4, seed=seed)
    w4a8_preds = q.forward_int8(F_te, act_bits=8).argmax(axis=1)
    kw: dict[str, Any] = {
        "X_cal": q.rotate_input(F_val),
        "X_eval": q.rotate_input(F_te),
        "y_eval": y_te,
        "ref_preds": w4a8_preds,
        "opset": 21,
    }
    current = verify_onnx_qlinear_parity(q.qmodel, **kw)
    legacy = verify_onnx_qlinear_parity(replace(q.qmodel, calibrated_act_clip_max=None), **kw)
    return {
        "seed": seed,
        "n_test": len(y_te),
        "w4a8_acc": round(float((w4a8_preds == y_te).mean()), 4),
        "exporter_current": current,
        "exporter_legacy": legacy,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--dataset", action="append", default=None)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    ds_ids = args.dataset or list(OPEN_EDGE_DATASETS)
    hidden = (96, 64)

    t0 = time.time()
    out: dict[str, Any] = {
        "issue": 48,
        "split": "random",
        "student": {"kind": "EdgeMLP same-trainer CE (CPU)", "hidden_sizes": list(hidden), "epochs": args.epochs},
        "quantizer": "quantize_edge_mlp_wht_gptq bits=4, W4A8",
        "python": platform.python_version(),
        "seeds": seeds,
        "datasets": {},
    }
    for ds_id in ds_ids:
        runs = [run_one(ds_id, args.data_dir, s, args.epochs, hidden) for s in seeds]
        row: dict[str, Any] = {"w4a8_acc": _agg([r["w4a8_acc"] for r in runs])}
        for tag in ("exporter_current", "exporter_legacy"):
            row[tag] = {
                "onnx_top1_agreement_with_w4a8": _agg([r[tag]["qlinear_top1_agreement_with_w4a8"] for r in runs]),
                "onnx_acc": _agg([r[tag]["qlinear_test_acc"] for r in runs]),
                "graph_is_forward_int8": all(r[tag]["graph_is_forward_int8"] for r in runs),
                "ort_executed": all(r[tag]["ort_executed"] for r in runs),
                "ort_py_allclose": all(bool(r[tag]["ort_py_allclose"]) for r in runs),
            }
        row["per_seed"] = runs
        out["datasets"][ds_id] = row
        print(
            f"{ds_id:<26} w4a8 {row['w4a8_acc']['mean']:.4f} | agreement current min "
            f"{row['exporter_current']['onnx_top1_agreement_with_w4a8']['min']:.4f} | legacy min "
            f"{row['exporter_legacy']['onnx_top1_agreement_with_w4a8']['min']:.4f} ({time.time() - t0:.0f}s)",
            flush=True,
        )
    cur_min = min(r["exporter_current"]["onnx_top1_agreement_with_w4a8"]["min"] for r in out["datasets"].values())
    leg_min = min(r["exporter_legacy"]["onnx_top1_agreement_with_w4a8"]["min"] for r in out["datasets"].values())
    out["summary"] = {
        "min_agreement_current": cur_min,
        "min_agreement_legacy": leg_min,
        "current_meets_0_99_everywhere": bool(cur_min >= 0.99),
        "onnx_acc_ge_w4a8_acc_everywhere": all(
            a >= w - 1e-9
            for r in out["datasets"].values()
            for a, w in zip(r["exporter_current"]["onnx_acc"]["per_seed"], r["w4a8_acc"]["per_seed"])
        ),
    }
    out["wall_seconds"] = round(time.time() - t0, 1)
    print(json.dumps(out["summary"], indent=1))
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
