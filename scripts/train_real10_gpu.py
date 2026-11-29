"""Wave 8 GPU multi-seed benchmark across all 10 SHA-256-verified open edge & spectral datasets.

Executes:
  - 3 seeds (`0, 1, 2` by default) across all 10 datasets in `OPEN_EDGE_DATASETS` on both
    `random` stratified splits and `temporal` chronological/regime batch-heldout splits.
  - Zero-leakage `SavitzkyGolaySNVTransform` -> `MultiScaleSpectralTeacher1D` (`~0.64M-0.72M` params)
    -> feature-aligned KD (`T^2 * KL + alpha * CE + beta * cosine_feature_loss` vs matched
    `same-trainer CE` controls) -> `EdgeMLP` & `SpectralStudent1D` -> `WHT + Cholesky GPTQ W4A8`
    (`int32` accumulators) -> `LFT1` binary + `ONNX opset >= 21 qlinear` parity verification.
  - `uci_gas_sensor_drift` Batches `2..10` drift abstention (`5-gate`, `MSP`, `Energy`, `TTN+CRC`).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SRC_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lab_feet.datasets import (  # noqa: E402
    DEFAULT_DATA_DIR,
    OPEN_EDGE_DATASETS,
    evaluate_temporal_drift_abstaining_int4,
    load_open_edge_dataset,
)
from lab_feet.runtime import cpu_model  # noqa: E402
from lab_feet.spectral_gpu import (  # noqa: E402
    HAS_TORCH,
    resolve_compute_device,
    run_dataset_gpu_distill_quantize,
)

if HAS_TORCH:
    import torch


def _agg_metric(values: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
        "per_seed": [round(float(v), 4) for v in arr],
    }


def summarize_seed_runs(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-seed `run_dataset_gpu_distill_quantize` dictionaries into `mean +- std` summary."""
    r0 = seed_runs[0]
    mlp0 = r0["edge_mlp_student"]
    s1d0 = r0["spectral_student1d"]

    best_w4a8 = [
        max(r["edge_mlp_student"]["wht_gptq_w4a8_acc"], r["spectral_student1d"]["wht_gptq_w4a8_acc"])
        for r in seed_runs
    ]
    return {
        "splits": r0["splits"],
        "front_end": r0["front_end"],
        "wall_time_s_total": round(float(sum(r["wall_time_s"] for r in seed_runs)), 4),
        "peak_vram_mb_max": round(float(max(r["peak_vram_mb"] for r in seed_runs)), 3),
        "teacher_multiscale_fp32": {
            "params": r0["teacher_multiscale_fp32"]["params"],
            "fp32_bytes": r0["teacher_multiscale_fp32"]["fp32_bytes"],
            "test_acc": _agg_metric([r["teacher_multiscale_fp32"]["test_acc"] for r in seed_runs]),
        },
        "edge_mlp_student": {
            "params": mlp0["params"],
            "fp32_bytes": mlp0["fp32_bytes"],
            "packed_4bit_bytes": mlp0["packed_4bit_bytes"],
            "total_bytes_with_wht": mlp0["total_bytes_with_wht"],
            "lft1_total_bytes": mlp0["lft1_total_bytes"],
            "onnx_proto_bytes": mlp0["onnx_qlinear"]["onnx_proto_bytes"],
            "same_trainer_ce_fp32_acc": _agg_metric(
                [r["edge_mlp_student"]["same_trainer_ce_fp32_acc"] for r in seed_runs]
            ),
            "kd_feat_fp32_acc": _agg_metric(
                [r["edge_mlp_student"]["kd_feat_fp32_acc"] for r in seed_runs]
            ),
            "wht_gptq_w4a8_acc": _agg_metric(
                [r["edge_mlp_student"]["wht_gptq_w4a8_acc"] for r in seed_runs]
            ),
            "onnx_qlinear_acc": _agg_metric(
                [r["edge_mlp_student"]["onnx_qlinear"]["qlinear_test_acc"] for r in seed_runs]
            ),
            "onnx_qlinear_top1_agreement": _agg_metric(
                [
                    r["edge_mlp_student"]["onnx_qlinear"]["qlinear_top1_agreement_with_w4a8"]
                    for r in seed_runs
                ]
            ),
        },
        "spectral_student1d": {
            "params": s1d0["params"],
            "fp32_bytes": s1d0["fp32_bytes"],
            "packed_4bit_bytes": s1d0["packed_4bit_bytes"],
            "lft1_total_bytes": s1d0["lft1_total_bytes"],
            "same_trainer_ce_fp32_acc": _agg_metric(
                [r["spectral_student1d"]["same_trainer_ce_fp32_acc"] for r in seed_runs]
            ),
            "kd_feat_fp32_acc": _agg_metric(
                [r["spectral_student1d"]["kd_feat_fp32_acc"] for r in seed_runs]
            ),
            "wht_gptq_w4a8_acc": _agg_metric(
                [r["spectral_student1d"]["wht_gptq_w4a8_acc"] for r in seed_runs]
            ),
            "head_onnx_qlinear_top1_agreement": _agg_metric(
                [
                    r["spectral_student1d"]["head_onnx_qlinear"]["qlinear_top1_agreement_with_w4a8"]
                    for r in seed_runs
                ]
            ),
        },
        "best_w4a8_student_acc": _agg_metric(best_w4a8),
        "per_seed_details": seed_runs,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run Wave 8 GPU Multi-Scale Spectral Teacher + W4A8 Distillation across 10 open datasets."
    )
    p.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help="Directory holding SHA-256-verified dataset archives (default: data/).",
    )
    p.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        default=None,
        help="Optional dataset_id filter (repeatable; defaults to all 10 OPEN_EDGE_DATASETS).",
    )
    p.add_argument(
        "--seeds",
        default=None,
        help="Comma-separated integer seeds (default: '0,1,2', or '0' under --smoke).",
    )
    p.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Execution device ('auto' prefers CUDA when available).",
    )
    p.add_argument("--teacher-epochs", type=int, default=120)
    p.add_argument("--student-epochs", type=int, default=150)
    p.add_argument("--spectral-student-epochs", type=int, default=140)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Fast end-to-end smoke verification on bounded samples and epochs.",
    )
    p.add_argument(
        "--skip-drift",
        action="store_true",
        help="Skip uci_gas_sensor_drift Batches 2..10 abstention evaluation.",
    )
    p.add_argument(
        "--auto-download",
        action="store_true",
        help="Download missing dataset archives automatically before training.",
    )
    p.add_argument(
        "--allow-unverified-sha256",
        action="store_true",
        help="Allow custom synthetic test fixtures with non-registry SHA-256 digests.",
    )
    p.add_argument(
        "--json-out",
        default=str(REPO_ROOT / "benchmarks" / "results" / "wave8_real10_gpu.json"),
        help="Output JSON receipt path.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.seeds is not None:
        seeds = [int(tok.strip()) for tok in args.seeds.split(",") if tok.strip()]
    else:
        seeds = [0] if args.smoke else [0, 1, 2]

    selected_ids = list(args.datasets) if args.datasets else list(OPEN_EDGE_DATASETS.keys())
    dev_str, hw_name = resolve_compute_device(args.device)
    if HAS_TORCH and dev_str == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    slurm_job_name = os.environ.get("SLURM_JOB_NAME")

    t_global0 = time.perf_counter()
    max_vram_mb = 0.0
    datasets_out: dict[str, Any] = {}
    data_dir = Path(args.data_dir)

    print(
        f"[Wave8 lab-feet] device={dev_str} hw={hw_name!r} slurm_job_id={slurm_job_id} "
        f"seeds={seeds} datasets={len(selected_ids)} smoke={args.smoke}",
        flush=True,
    )

    for ds_id in selected_ids:
        loaded = load_open_edge_dataset(
            ds_id,
            data_dir=data_dir,
            auto_download=args.auto_download,
            allow_unverified_sha256=args.allow_unverified_sha256,
        )
        archive_file = data_dir / loaded.spec.dataset_id / loaded.spec.resolved_archive_filename()
        archive_bytes = int(archive_file.stat().st_size) if archive_file.is_file() else loaded.spec.expected_archive_bytes

        rand_runs: list[dict[str, Any]] = []
        for s in seeds:
            rep_r = run_dataset_gpu_distill_quantize(
                loaded,
                split_mode="random",
                teacher_epochs=args.teacher_epochs,
                student_epochs=args.student_epochs,
                spectral_student_epochs=args.spectral_student_epochs,
                device=dev_str,
                seed=s,
                smoke=args.smoke,
            )
            max_vram_mb = max(max_vram_mb, float(rep_r["peak_vram_mb"]))
            rand_runs.append(rep_r)

        rand_summary = summarize_seed_runs(rand_runs)

        temp_summary: dict[str, Any] | None = None
        if loaded.spec.has_temporal_drift_batches and loaded.batch_ids is not None:
            temp_runs: list[dict[str, Any]] = []
            for s in seeds:
                rep_t = run_dataset_gpu_distill_quantize(
                    loaded,
                    split_mode="temporal",
                    teacher_epochs=args.teacher_epochs,
                    student_epochs=args.student_epochs,
                    spectral_student_epochs=args.spectral_student_epochs,
                    device=dev_str,
                    seed=s,
                    smoke=args.smoke,
                )
                max_vram_mb = max(max_vram_mb, float(rep_t["peak_vram_mb"]))
                temp_runs.append(rep_t)
            temp_summary = summarize_seed_runs(temp_runs)

        entry: dict[str, Any] = {
            "dataset_id": loaded.spec.dataset_id,
            "spdx_license": loaded.spec.spdx_license,
            "modality": loaded.spec.modality,
            "n_samples": int(loaded.X.shape[0]),
            "n_features": int(loaded.X.shape[1]),
            "n_classes": int(loaded.spec.n_classes),
            "archive_bytes": archive_bytes,
            "raw_sha256": loaded.raw_sha256,
            "has_temporal_drift_batches": loaded.spec.has_temporal_drift_batches,
            "seeds": seeds,
            "random_split": rand_summary,
        }
        if temp_summary is not None:
            entry["temporal_split"] = temp_summary
        datasets_out[ds_id] = entry

        r_t_acc = rand_summary["teacher_multiscale_fp32"]["test_acc"]["mean"]
        r_m_w4 = rand_summary["edge_mlp_student"]["wht_gptq_w4a8_acc"]["mean"]
        r_s_w4 = rand_summary["spectral_student1d"]["wht_gptq_w4a8_acc"]["mean"]
        r_ox_ag = rand_summary["edge_mlp_student"]["onnx_qlinear_top1_agreement"]["mean"]
        msg = (
            f"  [{ds_id:<25}] random: teacher={r_t_acc:.4f} | "
            f"EdgeMLP-W4A8={r_m_w4:.4f} (ONNX-agree={r_ox_ag:.4f}) | "
            f"SpecS1D-W4A8={r_s_w4:.4f}"
        )
        if temp_summary is not None:
            t_t_acc = temp_summary["teacher_multiscale_fp32"]["test_acc"]["mean"]
            t_m_w4 = temp_summary["edge_mlp_student"]["wht_gptq_w4a8_acc"]["mean"]
            t_s_w4 = temp_summary["spectral_student1d"]["wht_gptq_w4a8_acc"]["mean"]
            msg += f" || temporal: teacher={t_t_acc:.4f} | EdgeMLP-W4A8={t_m_w4:.4f} | SpecS1D-W4A8={t_s_w4:.4f}"
        print(msg, flush=True)

    drift_out: dict[str, Any] | None = None
    if not args.skip_drift and "uci_gas_sensor_drift" in selected_ids:
        gas_loaded = load_open_edge_dataset(
            "uci_gas_sensor_drift",
            data_dir=data_dir,
            auto_download=args.auto_download,
            allow_unverified_sha256=args.allow_unverified_sha256,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            drift_128 = evaluate_temporal_drift_abstaining_int4(
                gas_loaded, max_monitor_features=None, seed=seeds[0]
            )
        drift_32 = evaluate_temporal_drift_abstaining_int4(
            gas_loaded, max_monitor_features=32, seed=seeds[0]
        )
        drift_out = {
            "seed": int(seeds[0]),
            "full_128d_948B": drift_128,
            "compact_32d_276B": drift_32,
        }
        print(
            f"  [uci_gas_sensor_drift Batches 2..10] evaluated 5-gate, MSP, Energy & TTN+CRC "
            f"(32d SRAM={drift_32['extra_sram_bytes']} B, 128d SRAM={drift_128['extra_sram_bytes']} B)",
            flush=True,
        )

    total_wall_s = time.perf_counter() - t_global0
    payload: dict[str, Any] = {
        "schema_version": "lab-feet-wave8-gpu/v1",
        "device": dev_str,
        "gpu_name": hw_name if dev_str == "cuda" else None,
        "cpu_name": cpu_model(),
        "torch_version": getattr(torch, "__version__", None) if HAS_TORCH else None,
        "slurm_job_id": slurm_job_id,
        "slurm_job_name": slurm_job_name,
        "hostname": socket.gethostname(),
        "smoke": bool(args.smoke),
        "seeds": seeds,
        "total_wall_time_s": round(total_wall_s, 4),
        "max_peak_vram_mb": round(max_vram_mb, 3),
        "datasets_3seed" if len(seeds) == 3 and not args.smoke else "datasets": datasets_out,
        "uci_gas_sensor_drift_abstention": drift_out,
    }

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[Wave8 lab-feet] Wrote JSON receipt -> {out_path} ({total_wall_s:.2f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
