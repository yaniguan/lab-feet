"""Structure and internal-consistency checks for the archived Wave 8 GPU receipt.

Uses only the standard library so it runs without torch or GPU access.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RECEIPT_PATHS = [REPO_ROOT / "benchmarks" / "results" / "wave8_real10_gpu.json"]

TOP_LEVEL_KEYS = {
    "schema_version",
    "device",
    "gpu_name",
    "cpu_name",
    "cpu_workers",
    "threads_per_worker",
    "torch_version",
    "slurm_job_id",
    "slurm_job_name",
    "hostname",
    "smoke",
    "seeds",
    "total_wall_time_s",
    "max_peak_vram_mb",
    "datasets_3seed",
    "uci_gas_sensor_drift_abstention",
    "annotations",
}
DATASET_KEYS = {
    "dataset_id",
    "spdx_license",
    "modality",
    "n_samples",
    "n_features",
    "n_classes",
    "archive_bytes",
    "raw_sha256",
    "has_temporal_drift_batches",
    "batch_split_kind",
    "seeds",
    "random_split",
}
SPLIT_KEYS = {
    "splits",
    "majority_class_baseline",
    "front_end",
    "wall_time_s_total",
    "peak_vram_mb_max",
    "teacher_multiscale_fp32",
    "edge_mlp_student",
    "spectral_student1d",
    "best_w4a8_student_acc",
    "per_seed_details",
}
AGG_KEYS = {"mean", "std", "min", "max", "per_seed"}
METRIC_PATHS = [
    ("teacher_multiscale_fp32", "test_acc"),
    ("edge_mlp_student", "same_trainer_ce_fp32_acc"),
    ("edge_mlp_student", "kd_feat_fp32_acc"),
    ("edge_mlp_student", "wht_gptq_w4a8_acc"),
    ("edge_mlp_student", "onnx_qlinear_acc"),
    ("edge_mlp_student", "onnx_qlinear_top1_agreement"),
    ("spectral_student1d", "same_trainer_ce_fp32_acc"),
    ("spectral_student1d", "kd_feat_fp32_acc"),
    ("spectral_student1d", "wht_gptq_w4a8_acc"),
    ("spectral_student1d", "head_onnx_qlinear_top1_agreement"),
    ("best_w4a8_student_acc",),
    ("majority_class_baseline",),
]
# Per-seed values and aggregates are each rounded to 4 decimals from unrounded inputs.
MEAN_TOL = 1.5e-4
STD_TOL = 2.5e-4


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _get(obj: dict[str, Any], path: tuple[str, ...]) -> Any:
    for key in path:
        obj = obj[key]
    return obj


def _iter_splits(receipt: dict[str, Any]):
    for ds_id, entry in receipt["datasets_3seed"].items():
        for split_name in ("random_split", "temporal_split"):
            if split_name in entry:
                yield ds_id, split_name, entry[split_name]


@pytest.fixture(params=RECEIPT_PATHS, ids=lambda p: p.name)
def receipt(request: pytest.FixtureRequest) -> dict[str, Any]:
    path: Path = request.param
    assert path.is_file(), f"missing receipt {path.name}"
    return _load(path)


def test_top_level_structure(receipt: dict[str, Any]) -> None:
    assert set(receipt) == TOP_LEVEL_KEYS
    assert receipt["schema_version"] == "lab-feet-wave8-gpu/v1"
    assert receipt["device"] == "cuda"
    assert isinstance(receipt["gpu_name"], str) and receipt["gpu_name"]
    assert receipt["hostname"] == "redacted"
    assert receipt["smoke"] is False
    assert receipt["seeds"] == [0, 1, 2]
    assert receipt["total_wall_time_s"] > 0
    assert receipt["max_peak_vram_mb"] > 0


def test_dataset_entries_match_writer(receipt: dict[str, Any]) -> None:
    datasets = receipt["datasets_3seed"]
    assert len(datasets) == 10
    for ds_id, entry in datasets.items():
        expected = set(DATASET_KEYS)
        if entry["has_temporal_drift_batches"]:
            expected.add("temporal_split")
        assert set(entry) == expected, ds_id
        assert entry["dataset_id"] == ds_id
        assert entry["seeds"] == receipt["seeds"]
        assert len(entry["raw_sha256"]) == 64


def test_split_summaries_and_per_seed_details(receipt: dict[str, Any]) -> None:
    seeds = receipt["seeds"]
    max_vram = 0.0
    for ds_id, split_name, summary in _iter_splits(receipt):
        assert set(summary) == SPLIT_KEYS, (ds_id, split_name)
        details = summary["per_seed_details"]
        assert [d["seed"] for d in details] == seeds
        assert {d["dataset_id"] for d in details} == {ds_id}
        assert {d["split_mode"] for d in details} == {split_name.split("_")[0]}
        assert math.isclose(
            summary["wall_time_s_total"], sum(d["wall_time_s"] for d in details), abs_tol=1e-3
        )
        assert math.isclose(
            summary["peak_vram_mb_max"], max(d["peak_vram_mb"] for d in details), abs_tol=1e-3
        )
        max_vram = max(max_vram, summary["peak_vram_mb_max"])
    assert math.isclose(receipt["max_peak_vram_mb"], max_vram, abs_tol=1e-3)


def test_aggregates_consistent_with_per_seed(receipt: dict[str, Any]) -> None:
    n_seeds = len(receipt["seeds"])
    for ds_id, split_name, summary in _iter_splits(receipt):
        for path in METRIC_PATHS:
            agg = _get(summary, path)
            where = (ds_id, split_name, *path)
            assert set(agg) == AGG_KEYS, where
            vals = agg["per_seed"]
            assert len(vals) == n_seeds, where
            mean = sum(vals) / len(vals)
            std = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
            assert abs(agg["mean"] - mean) <= MEAN_TOL, where
            assert abs(agg["std"] - std) <= STD_TOL, where
            assert agg["min"] == min(vals), where
            assert agg["max"] == max(vals), where
            assert all(0.0 <= v <= 1.0 for v in vals), where


def test_best_w4a8_is_per_seed_max_of_students(receipt: dict[str, Any]) -> None:
    for ds_id, split_name, summary in _iter_splits(receipt):
        mlp = summary["edge_mlp_student"]["wht_gptq_w4a8_acc"]["per_seed"]
        s1d = summary["spectral_student1d"]["wht_gptq_w4a8_acc"]["per_seed"]
        best = summary["best_w4a8_student_acc"]["per_seed"]
        assert best == [max(a, b) for a, b in zip(mlp, s1d)], (ds_id, split_name)


def test_drift_abstention_block(receipt: dict[str, Any]) -> None:
    drift = receipt["uci_gas_sensor_drift_abstention"]
    assert set(drift) == {"seed", "full_128d_948B", "compact_32d_276B"}
    assert drift["seed"] == receipt["seeds"][0]
    assert drift["full_128d_948B"]["extra_sram_bytes"] == 948
    assert drift["compact_32d_276B"]["extra_sram_bytes"] == 276
    for variant in ("full_128d_948B", "compact_32d_276B"):
        batches = drift[variant]["drift_batches"]
        assert [b["batch_id"] for b in batches] == list(range(2, 11))


def test_majority_baselines_match_per_seed_details_and_near_majority_rows_are_annotated(
    receipt: dict[str, Any],
) -> None:
    """#46: every split carries its majority-class baseline; a teacher within 2 points of it is flagged."""
    annotations = receipt["annotations"]
    for ds_id, split_name, summary in _iter_splits(receipt):
        per_seed = [d["majority_class_baseline"] for d in summary["per_seed_details"]]
        assert summary["majority_class_baseline"]["per_seed"] == per_seed, (ds_id, split_name)
        teacher = summary["teacher_multiscale_fp32"]["test_acc"]["mean"]
        if teacher <= summary["majority_class_baseline"]["mean"] + 0.02:
            assert ds_id in annotations or f"{ds_id}.{split_name}" in annotations, (ds_id, split_name)
    assert receipt["datasets_3seed"]["cwru_bearing_vibration"]["batch_split_kind"] == "severity_extrapolation"
    assert receipt["datasets_3seed"]["uci_hydraulic_vibration"]["batch_split_kind"] == "cooler_regime"
    assert receipt["datasets_3seed"]["uci_gas_sensor_drift"]["batch_split_kind"] == "chronological"
