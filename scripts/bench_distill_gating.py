#!/usr/bin/env python3
"""CPU benchmark for teacher-quality distillation gating (#43, #49).

Runs the six arms of ``lab_feet.distill_gating`` on the sklearn digits split
(``--digits-seeds`` seeds) and on every requested open dataset in ``--data-dir``
(``--seeds`` random splits each, more for datasets in ``SEED_OVERRIDES``).

A missing dataset archive is an error unless ``--allow-skip`` is passed, so a
partial run cannot silently stand in for the full result. Skipped entries only
record the exception type, never local paths.

Example::

    python scripts/bench_distill_gating.py --data-dir data \
        --json-out benchmarks/results/distill_gating.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lab_feet.datasets import (  # noqa: E402
    load_open_edge_dataset,
    majority_class_baseline,
    prepare_distill_quantize_splits,
)
from lab_feet.distill_gating import gate_success_criteria, run_gating_arms, summarize  # noqa: E402

DEFAULT_DATASETS = (
    "mnist1d",
    "uci_gas_sensor_drift",
    "cwru_bearing_vibration",
    "uci_hydraulic_vibration",
    "sers_bacteria_raman_2026",
    "ethanol_nir_spectroscopy",
    "olive_oil_ftir",
    "coffee_ftir",
    "meat_ftir",
    "uci_har_inertial",
)

# Ethanol NIR is the one dataset where the teacher loses to CE by ~0.29 and CE has std ~0.1 (#49).
SEED_OVERRIDES: dict[str, int] = {"ethanol_nir_spectroscopy": 5}


def _parse_seed_overrides(items: list[str]) -> dict[str, int]:
    out = dict(SEED_OVERRIDES)
    for item in items:
        ds_id, sep, n = item.partition("=")
        if not sep or not n.isdigit():
            raise SystemExit(f"--dataset-seeds expects DATASET=N, got {item!r}")
        out[ds_id] = int(n)
    return out


def digits_splits(seed: int):
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float32)
    X_dev, X_te, y_dev, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    X_tr, X_val, y_tr, y_val = train_test_split(X_dev, y_dev, test_size=0.2, stratify=y_dev, random_state=seed)
    return X_tr, y_tr, X_val, y_val, X_te, y_te


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--datasets", nargs="*", default=list(DEFAULT_DATASETS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--digits-seeds", type=int, default=10)
    ap.add_argument("--max-train", type=int, default=4000, help="subsample large train splits (0 = no cap)")
    ap.add_argument(
        "--dataset-seeds", action="append", default=[], metavar="DATASET=N",
        help="per-dataset seed count (repeatable); defaults: "
        + ", ".join(f"{k}={v}" for k, v in SEED_OVERRIDES.items()),
    )
    ap.add_argument(
        "--allow-skip", action="store_true",
        help="record missing datasets under 'skipped' instead of failing",
    )
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)
    seed_overrides = _parse_seed_overrides(args.dataset_seeds)

    loaded = {}
    skipped: dict[str, dict[str, str]] = {}
    for ds_id in args.datasets:
        try:
            loaded[ds_id] = load_open_edge_dataset(ds_id, data_dir=args.data_dir)
        except Exception as exc:  # missing archive, integrity failure
            skipped[ds_id] = {"error": type(exc).__name__}
            print(f"missing {ds_id}: {type(exc).__name__}", file=sys.stderr, flush=True)
    if skipped and not args.allow_skip:
        print(
            f"error: {len(skipped)} dataset(s) unavailable: {', '.join(skipped)}. Fetch them with "
            "`python scripts/fetch_open_datasets.py --dataset <id>` or pass --allow-skip.",
            file=sys.stderr,
        )
        return 2

    report: dict = {"issues": [43, 49], "datasets": {}, "skipped": skipped}
    t0 = time.time()
    if args.digits_seeds > 0:
        runs = []
        for s in range(args.digits_seeds):
            X_tr, y_tr, X_val, y_val, X_te, y_te = digits_splits(s)
            runs.append(run_gating_arms(X_tr, y_tr, X_val, y_val, X_te, y_te, 10, seed=s))
        report["datasets"]["sklearn_digits"] = {"n_seeds": len(runs), "summary": summarize(runs), "runs": runs}
        print(f"digits done ({time.time() - t0:.0f}s)", flush=True)

    for ds_id, ds in loaded.items():
        runs = []
        for s in range(seed_overrides.get(ds_id, args.seeds)):
            X_tr, y_tr, X_val, y_val, X_te, y_te, _ = prepare_distill_quantize_splits(ds, split_mode="random", seed=s)
            capped = False
            if args.max_train and len(X_tr) > args.max_train:
                idx = np.random.default_rng(s).choice(len(X_tr), args.max_train, replace=False)
                X_tr, y_tr, capped = X_tr[idx], y_tr[idx], True
            r = run_gating_arms(X_tr, y_tr, X_val, y_val, X_te, y_te, ds.spec.n_classes, seed=s)
            r["train_capped_to"] = int(len(X_tr)) if capped else None
            r["majority_class_baseline"] = majority_class_baseline(y_te)
            runs.append(r)
        report["datasets"][ds_id] = {
            "n_seeds": len(runs),
            "mean_majority_class_baseline": round(float(np.mean([r["majority_class_baseline"] for r in runs])), 4),
            "summary": summarize(runs),
            "runs": runs,
        }
        print(f"{ds_id} done ({time.time() - t0:.0f}s): " + json.dumps({a: v["mean_test_acc"] for a, v in report["datasets"][ds_id]["summary"].items()}), flush=True)

    open_ds = [k for k in report["datasets"] if k != "sklearn_digits"]
    if open_ds:
        pooled = [r for k in open_ds for r in report["datasets"][k]["runs"]]
        report["pooled_open_datasets"] = {"datasets": open_ds, "n_runs": len(pooled), "summary": summarize(pooled)}
        per_ds_means = {
            arm: round(float(np.mean([report["datasets"][k]["summary"][arm]["mean_test_acc"] for k in open_ds])), 4)
            for arm in report["datasets"][open_ds[0]]["summary"]
        }
        report["pooled_open_datasets"]["mean_of_dataset_means"] = per_ds_means
        report["success_criteria"] = gate_success_criteria(
            {k: report["datasets"][k]["runs"] for k in open_ds}
        )
    report["wall_seconds"] = round(time.time() - t0, 1)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report.get("success_criteria", {}), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
