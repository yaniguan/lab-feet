#!/usr/bin/env python3
"""Replay UCI gas-sensor drift Batches 2..10 with causal streaming TTN (#42, #47).

Example::

    python scripts/replay_streaming_ttn.py --data-dir data \
        --json-out benchmarks/results/streaming_ttn_gas_drift.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lab_feet.datasets import load_open_edge_dataset  # noqa: E402
from lab_feet.streaming_ttn import replay_gas_drift_streaming  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--float-state", action="store_true", help="keep float64 state instead of int16 fixed point")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    ds = load_open_edge_dataset("uci_gas_sensor_drift", data_dir=args.data_dir)
    out = {}
    for tag, mmf in (("full_128d", None), ("mcu_32d", 32)):
        out[tag] = replay_gas_drift_streaming(
            ds, max_monitor_features=mmf, fixed_point=not args.float_state, seed=args.seed
        )
        ref6 = out[tag]["reference"]["6"]
        print(
            f"[{tag}] batch 6: naive int4 {ref6['naive_int4_accuracy_pct']}%, "
            f"full-batch TTN+CRC {ref6['full_batch_ttn_crc']['accepted_accuracy_pct']}%"
        )
        for run in out[tag]["runs"]:
            c = run["criteria"]
            print(
                f"  {run['order']:8s} {run['mode']:6s} k={run.get('k')} rate={run.get('rate')} "
                f"freeze={run['freeze_on_safe_hold']!s:5s} bytes={run['state_bytes']:6d} "
                f"b6={c['batch6_accepted_accuracy_pct']:.2f} silent_ok={c['silent_error_le_naive_all_batches']} "
                f"wins5={c['batches_beating_naive_by_5pts']}"
            )
        print(f"  success settings: {out[tag]['settings_meeting_success_in_both_orders']}")
        print(
            "  accuracy rule met in both orders (any SRAM): "
            f"{out[tag]['settings_meeting_accuracy_rule_in_both_orders_ignoring_sram_budget']}"
        )
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
