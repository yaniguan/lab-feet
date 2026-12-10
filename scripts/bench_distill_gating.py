#!/usr/bin/env python3
"""CPU benchmark for teacher-quality distillation gating (#43).

Runs the six arms of ``lab_feet.distill_gating`` on the sklearn digits split
(``--digits-seeds`` seeds) and on every requested open dataset that is present
in ``--data-dir`` (``--seeds`` random splits each).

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

from lab_feet.datasets import load_open_edge_dataset, prepare_distill_quantize_splits  # noqa: E402
from lab_feet.distill_gating import run_gating_arms, summarize  # noqa: E402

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
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    report: dict = {"issue": 43, "datasets": {}, "skipped": {}}
    t0 = time.time()
    if args.digits_seeds > 0:
        runs = []
        for s in range(args.digits_seeds):
            X_tr, y_tr, X_val, y_val, X_te, y_te = digits_splits(s)
            runs.append(run_gating_arms(X_tr, y_tr, X_val, y_val, X_te, y_te, 10, seed=s))
        report["datasets"]["sklearn_digits"] = {"n_seeds": len(runs), "summary": summarize(runs), "runs": runs}
        print(f"digits done ({time.time() - t0:.0f}s)", flush=True)

    for ds_id in args.datasets:
        try:
            ds = load_open_edge_dataset(ds_id, data_dir=args.data_dir)
        except Exception as exc:  # missing archive, unreachable host
            report["skipped"][ds_id] = f"{type(exc).__name__}: {exc}"[:200]
            print(f"skip {ds_id}: {report['skipped'][ds_id]}", flush=True)
            continue
        runs = []
        for s in range(args.seeds):
            X_tr, y_tr, X_val, y_val, X_te, y_te, _ = prepare_distill_quantize_splits(ds, split_mode="random", seed=s)
            capped = False
            if args.max_train and len(X_tr) > args.max_train:
                idx = np.random.default_rng(s).choice(len(X_tr), args.max_train, replace=False)
                X_tr, y_tr, capped = X_tr[idx], y_tr[idx], True
            r = run_gating_arms(X_tr, y_tr, X_val, y_val, X_te, y_te, ds.spec.n_classes, seed=s)
            r["train_capped_to"] = int(len(X_tr)) if capped else None
            runs.append(r)
        report["datasets"][ds_id] = {"n_seeds": len(runs), "summary": summarize(runs), "runs": runs}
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
    report["wall_seconds"] = round(time.time() - t0, 1)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report.get("pooled_open_datasets", {}), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
