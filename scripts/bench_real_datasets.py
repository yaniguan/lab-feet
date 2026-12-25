"""Regenerate rows of ``benchmarks/results/real_datasets_2026.json`` (``datasets_3seed``, #46).

For every dataset passed with ``--dataset`` this reruns
:func:`lab_feet.datasets.run_open_dataset_distill_quantize` on the random split
and (when the dataset has batches) on the batch split for each seed, and
replaces that dataset's entry. Every entry in the file, rerun or not, gets the
label-only fields that do not need training:

* ``batch_split_kind`` and ``batch_class_counts`` (class counts per batch id),
* per split ``majority_class_baseline`` (best constant-predictor accuracy on the
  test split) and ``teacher_within_2pts_of_majority``.

Example::

    python scripts/bench_real_datasets.py --data-dir data \
        --dataset uci_hydraulic_vibration --dataset cwru_bearing_vibration
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lab_feet.datasets import (
    LoadedEdgeDataset,
    load_open_edge_dataset,
    majority_class_baseline,
    prepare_distill_quantize_splits,
    run_open_dataset_distill_quantize,
)

DEFAULT_JSON = ROOT / "benchmarks" / "results" / "real_datasets_2026.json"
NEAR_MAJORITY_TOL = 0.02

# (entry key, run-report path) for the aggregated accuracy columns.
_ACC_COLUMNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("teacher_fp32", ("teacher_fp32", "test_acc")),
    ("student_ce_fp32", ("student_ce_fp32", "test_acc")),
    ("student_kl_fp32", ("student_kl_fp32", "test_acc")),
    ("student_int8_w8a8", ("student_int8_w8a8", "test_acc")),
    ("student_int4_pc_mse_w4a8", ("student_int4_pc_mse", "w4a8_test_acc")),
    ("student_int4_wht_gptq_w4a8", ("student_int4_wht_gptq", "w4a8_test_acc")),
)


def _agg(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
    }


def _get(d: dict[str, Any], path: tuple[str, ...]) -> Any:
    for key in path:
        d = d[key]
    return d


def batch_class_counts(ds: LoadedEdgeDataset) -> dict[str, list[int]] | None:
    if ds.batch_ids is None:
        return None
    return {
        str(int(b)): np.bincount(ds.y[ds.batch_ids == b], minlength=ds.spec.n_classes).astype(int).tolist()
        for b in np.unique(ds.batch_ids)
    }


def _near_majority(split: dict[str, Any]) -> bool:
    return bool(split["teacher_fp32"]["mean"] <= split["majority_class_baseline"]["mean"] + NEAR_MAJORITY_TOL)


def aggregate_split(runs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"splits": runs[0]["splits"]}
    if runs[0].get("batch_split_kind"):
        out["batch_split_kind"] = runs[0]["batch_split_kind"]
    for key, path in _ACC_COLUMNS:
        out[key] = _agg([float(_get(r, path)) for r in runs])
    out["majority_class_baseline"] = _agg([r["majority_class_baseline"] for r in runs])
    out["teacher_within_2pts_of_majority"] = _near_majority(out)
    out["test_class_counts_per_seed"] = [r["test_class_counts"] for r in runs]
    for key, src in (("teacher_fp32", "teacher_fp32"), ("student_kl_fp32", "student_kl_fp32")):
        out[key]["balanced_accuracy"] = _agg([r[src]["balanced_accuracy"] for r in runs])
        out[key]["confusion_matrix_sum_over_seeds"] = np.sum(
            [np.asarray(r[src]["confusion_matrix"]) for r in runs], axis=0
        ).astype(int).tolist()
    out["student_int4_wht_gptq_w4a8"]["balanced_accuracy"] = _agg(
        [r["student_int4_wht_gptq"]["w4a8_breakdown"]["balanced_accuracy"] for r in runs]
    )
    return out


def rerun_entry(ds: LoadedEdgeDataset, seeds: list[int]) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "dataset_id": ds.spec.dataset_id,
        "spdx_license": ds.spec.spdx_license,
        "modality": ds.spec.modality,
        "n_samples": len(ds.y),
        "n_features": int(ds.spec.n_features),
        "n_classes": int(ds.spec.n_classes),
        "archive_bytes": ds.spec.expected_archive_bytes,
        "raw_sha256": ds.raw_sha256,
        "seeds": seeds,
        "batch_split_kind": ds.spec.batch_split_kind,
        "batch_class_counts": batch_class_counts(ds),
    }
    modes = ["random"] + (["temporal"] if ds.spec.has_temporal_drift_batches and ds.batch_ids is not None else [])
    for mode in modes:
        runs = []
        for s in seeds:
            t0 = time.time()
            runs.append(run_open_dataset_distill_quantize(ds, split_mode=mode, seed=s))
            print(f"  {ds.spec.dataset_id} {mode} seed {s}: teacher {runs[-1]['teacher_fp32']['test_acc']} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        split = aggregate_split(runs)
        if mode == "random":
            split_key = "random_split"
            entry["random_split"] = split
            entry["random_split"]["student_params"] = runs[0]["student_kl_fp32"]["params"]
            entry["random_split"]["student_int4_bytes"] = runs[0]["student_int4_pc_mse"]["weight_bytes"]
        else:
            split_key = "temporal_split"
            entry[split_key] = split
    return entry


def add_label_fields(entry: dict[str, Any], ds: LoadedEdgeDataset) -> None:
    """Attach majority baselines and batch metadata to an existing entry (no training)."""
    entry["batch_split_kind"] = ds.spec.batch_split_kind
    entry["batch_class_counts"] = batch_class_counts(ds)
    for split_key, mode in (("random_split", "random"), ("temporal_split", "temporal")):
        split = entry.get(split_key)
        if split is None:
            continue
        counts, baselines = [], []
        for s in entry["seeds"]:
            _, _, _, _, _, y_te, _ = prepare_distill_quantize_splits(ds, split_mode=mode, seed=s)
            # Stored `splits` are seed 0's (the archive's predefined split, when it has one).
            if s == entry["seeds"][0] and len(y_te) != split["splits"]["test"]:
                raise AssertionError(
                    f"{ds.spec.dataset_id} {mode} seed {s}: test size {len(y_te)} != stored {split['splits']['test']}"
                )
            counts.append(np.bincount(y_te, minlength=ds.spec.n_classes).astype(int).tolist())
            baselines.append(majority_class_baseline(y_te))
        if mode == "temporal":
            split["batch_split_kind"] = ds.spec.batch_split_kind
        split["majority_class_baseline"] = _agg(baselines)
        split["teacher_within_2pts_of_majority"] = _near_majority(split)
        split["test_class_counts_per_seed"] = counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--dataset", action="append", default=[], help="dataset to retrain (repeatable)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--json", default=str(DEFAULT_JSON), help="results file updated in place")
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    path = Path(args.json)
    report = json.loads(path.read_text(encoding="utf-8"))
    entries: dict[str, Any] = report["datasets_3seed"]
    for ds_id in list(entries):
        ds = load_open_edge_dataset(ds_id, data_dir=args.data_dir)
        if ds_id in args.dataset:
            print(f"rerun {ds_id}", flush=True)
            entries[ds_id] = rerun_entry(ds, seeds)
        else:
            add_label_fields(entries[ds_id], ds)
        for split_key in ("random_split", "temporal_split"):
            split = entries[ds_id].get(split_key)
            if split is not None:
                print(f"{ds_id} {split_key}: teacher {split['teacher_fp32']['mean']} "
                      f"majority {split['majority_class_baseline']['mean']}"
                      + ("  <- within 2 pts of majority" if split["teacher_within_2pts_of_majority"] else ""))
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
