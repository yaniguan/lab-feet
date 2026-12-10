"""Verify, inspect, and manifest IndPenSim & UCI Gas Sensor Drift bioprocess logs into `data/bioprocess_logs/`.

Verifies SPDX licenses (`CC-BY-4.0`, `Apache-2.0`, `MIT`) and pinned SHA-256 digests for:
  - `indpensim_bench` (`10.5281/zenodo.24544536`, `Apache-2.0`,
    `24544536_indpensim_bench.zip` SHA-256 `9acc1f3f4e03232e8b72214ae9b0e526d4392b3db119afc649ca461468734e03`)
  - `uci_gas_sensor_drift` (`10.24432/C5RP6W`, `CC-BY-4.0`,
    `gas_sensor_array_drift_dataset.zip` SHA-256 `91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4`)
  - `indpensim_mendeley` (`10.17632/pdnjz7zz5x.1`, `CC-BY-4.0`) & `penicillium_zenodo` (`10.5281/zenodo.24375106`, `MIT`)

Writes a deterministic SHA-256 provenance manifest to gitignored `data/bioprocess_logs/manifest.json`.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

for _blas_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_blas_var, "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SRC_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lab_feet.bioprocess_log_pipeline import (  # noqa: E402
    BIOPROCESS_SOURCES,
    INDPENSIM_FAULT_COL,
    INDPENSIM_NO_RAMAN_FLAG_COL,
    INDPENSIM_PROCESS_23_COLS,
    INDPENSIM_RAMAN_N_COLS,
    INDPENSIM_RAMAN_START_COL_IDX,
    UCI_GAS_BATCH_MONTH_SPANS,
    generate_synthetic_indpensim_csv_text,
    inspect_indpensim_bench_archive,
    load_uci_gas_sensor_drift,
    parse_indpensim_csv,
    run_indpensim_pipeline,
    run_uci_gas_drift_pipeline,
    verify_bioprocess_archive_sha256,
    verify_bioprocess_license,
)
from lab_feet.datasets import DEFAULT_DATA_DIR, fetch_open_edge_dataset_archive  # noqa: E402

DEFAULT_BIOPROCESS_DIR = DEFAULT_DATA_DIR / "bioprocess_logs"
# Extra cache locations are config-driven: set LAB_FEET_ZENODO_CACHE_DIR to a directory
# holding previously downloaded Zenodo archives. The repo-relative default is checked first.
_DEFAULT_ZENODO_CACHE_CANDIDATES: tuple[Path, ...] = (
    DEFAULT_DATA_DIR / "zenodo_cache",
)


def _discover_indpensim_bench_zip(
    explicit_path: str | Path | None,
    output_dir: Path,
) -> Path | None:
    if explicit_path is not None:
        p = Path(explicit_path)
        if not p.is_file():
            raise FileNotFoundError(f"Explicit --indpensim-bench-zip not found at {p}.")
        return p

    fname = BIOPROCESS_SOURCES["indpensim_bench"].archive_filename
    candidates: list[Path] = [output_dir / fname, DEFAULT_DATA_DIR / "indpensim_bench" / fname]
    env_cache = os.environ.get("LAB_FEET_ZENODO_CACHE_DIR")
    if env_cache:
        candidates.append(Path(env_cache) / fname)
    for cand_dir in _DEFAULT_ZENODO_CACHE_CANDIDATES:
        candidates.append(cand_dir / fname)

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _discover_uci_gas_zip(
    explicit_path: str | Path | None,
    output_dir: Path,
    *,
    download_if_missing: bool = False,
    commercial_only: bool = True,
    allow_unverified_sha256: bool = False,
) -> Path | None:
    if explicit_path is not None:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Explicit --uci-gas-zip not found at {p}.")
        return p

    fname = BIOPROCESS_SOURCES["uci_gas_sensor_drift"].archive_filename
    for cand in (
        output_dir / fname,
        DEFAULT_DATA_DIR / "uci_gas_sensor_drift" / fname,
    ):
        if cand.is_file():
            return cand

    if download_if_missing:
        return fetch_open_edge_dataset_archive(
            "uci_gas_sensor_drift",
            data_dir=DEFAULT_DATA_DIR,
            require_commercial_use=commercial_only,
            allow_unverified_sha256=allow_unverified_sha256,
        )
    return None


def build_bioprocess_manifest(
    *,
    output_dir: str | Path = DEFAULT_BIOPROCESS_DIR,
    indpensim_bench_zip: str | Path | None = None,
    uci_gas_zip: str | Path | None = None,
    download_uci: bool = False,
    smoke_pipeline: bool = False,
    commercial_only: bool = True,
    allow_unverified_sha256: bool = False,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """Verify sources, inspect cached IndPenSim & UCI Gas Drift archives, and write `manifest.json`."""
    out_dir = Path(output_dir)

    verified_sources: dict[str, Any] = {}
    for src_id, spec in BIOPROCESS_SOURCES.items():
        verify_bioprocess_license(spec, commercial_only=commercial_only)
        verified_sources[src_id] = spec.to_dict()

    # 1. Inspect 24544536_indpensim_bench.zip if available locally
    resolved_bench = _discover_indpensim_bench_zip(indpensim_bench_zip, out_dir)
    if resolved_bench is not None:
        indpensim_bench_report = inspect_indpensim_bench_archive(
            resolved_bench,
            commercial_only=commercial_only,
            allow_unverified_sha256=allow_unverified_sha256,
        )
        indpensim_bench_report["present"] = True
    else:
        indpensim_bench_report = {
            "present": False,
            "source_id": "indpensim_bench",
            "expected_sha256": BIOPROCESS_SOURCES["indpensim_bench"].expected_sha256,
            "spdx_license": BIOPROCESS_SOURCES["indpensim_bench"].spdx_license,
        }

    # 2. Inspect UCI Gas Sensor Array Drift if available locally (or downloaded on demand)
    resolved_uci = _discover_uci_gas_zip(
        uci_gas_zip,
        out_dir,
        download_if_missing=download_uci,
        commercial_only=commercial_only,
        allow_unverified_sha256=allow_unverified_sha256,
    )
    if resolved_uci is not None:
        if resolved_uci.is_file() and resolved_uci.suffix.lower() == ".zip":
            uci_sha, uci_bytes = verify_bioprocess_archive_sha256(
                BIOPROCESS_SOURCES["uci_gas_sensor_drift"],
                resolved_uci,
                allow_unverified_sha256=allow_unverified_sha256,
            )
        else:
            uci_sha, uci_bytes = "", 0
        ds_gas = load_uci_gas_sensor_drift(
            resolved_uci,
            commercial_only=commercial_only,
            verify_pinned_sha256=False,
        )
        batch_counts = {
            str(b): {
                "n_samples": int((ds_gas.batch_ids == b).sum()),
                "month_span": list(UCI_GAS_BATCH_MONTH_SPANS.get(b, (b, b))),
            }
            for b in ds_gas.distinct_batches
        }
        uci_report: dict[str, Any] = {
            "present": True,
            "source_id": "uci_gas_sensor_drift",
            "doi": BIOPROCESS_SOURCES["uci_gas_sensor_drift"].doi,
            "spdx_license": ds_gas.spdx_license,
            "archive_path": str(resolved_uci),
            "archive_bytes": uci_bytes,
            "sha256": uci_sha or ds_gas.raw_sha256,
            "n_samples": int(ds_gas.X.shape[0]),
            "n_features": int(ds_gas.X.shape[1]),
            "n_classes": 6,
            "distinct_batches": list(ds_gas.distinct_batches),
            "batches": batch_counts,
        }
    else:
        ds_gas = None
        uci_report = {
            "present": False,
            "source_id": "uci_gas_sensor_drift",
            "doi": BIOPROCESS_SOURCES["uci_gas_sensor_drift"].doi,
            "expected_sha256": BIOPROCESS_SOURCES["uci_gas_sensor_drift"].expected_sha256,
            "spdx_license": BIOPROCESS_SOURCES["uci_gas_sensor_drift"].spdx_license,
        }

    # 3. Canonical IndPenSim V3 schema & regime conventions
    indpensim_schema = {
        "mendeley_doi": BIOPROCESS_SOURCES["indpensim_mendeley"].doi,
        "mendeley_spdx_license": BIOPROCESS_SOURCES["indpensim_mendeley"].spdx_license,
        "penicillium_doi": BIOPROCESS_SOURCES["penicillium_zenodo"].doi,
        "penicillium_spdx_license": BIOPROCESS_SOURCES["penicillium_zenodo"].spdx_license,
        "process_feature_cols_23": list(INDPENSIM_PROCESS_23_COLS),
        "fault_col": INDPENSIM_FAULT_COL,
        "no_raman_flag_col": INDPENSIM_NO_RAMAN_FLAG_COL,
        "raman_start_col_idx": INDPENSIM_RAMAN_START_COL_IDX,
        "raman_n_cols": INDPENSIM_RAMAN_N_COLS,
        "batch_regimes": {
            "recipe_driven": [1, 30],
            "operator_controlled": [31, 60],
            "raman_apc": [61, 90],
            "fault_injected": [91, 100],
        },
    }

    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "commercial_only_verified": commercial_only,
        "sources": verified_sources,
        "indpensim_bench_archive": indpensim_bench_report,
        "indpensim_schema_metadata": indpensim_schema,
        "uci_gas_sensor_drift": uci_report,
    }

    if smoke_pipeline:
        ds_syn = parse_indpensim_csv(
            io.StringIO(generate_synthetic_indpensim_csv_text(seed=0)),
            commercial_only=commercial_only,
        )
        rep_ind = run_indpensim_pipeline(ds_syn, commercial_only=commercial_only)
        rep_ind.pop("_packet_bytes", None)
        smoke_section: dict[str, Any] = {"indpensim_smoke": rep_ind}
        if ds_gas is not None and len(ds_gas.distinct_batches) >= 3:
            b_all = ds_gas.distinct_batches
            if set(b_all) >= {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}:
                rep_gas = run_uci_gas_drift_pipeline(ds_gas, commercial_only=commercial_only)
            else:
                rep_gas = run_uci_gas_drift_pipeline(
                    ds_gas,
                    train_batches=b_all[: max(1, len(b_all) - 2)],
                    val_batches=(b_all[-2],),
                    test_batches=(b_all[-1],),
                    commercial_only=commercial_only,
                )
            rep_gas.pop("_packet_bytes", None)
            smoke_section["uci_gas_sensor_drift_smoke"] = rep_gas
        manifest["smoke_pipeline"] = smoke_section

    if write_manifest:
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        manifest["manifest_path"] = str(manifest_path)

    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify SPDX provenance & SHA-256 digests for IndPenSim (24544536_indpensim_bench.zip) "
            "and UCI Gas Sensor Array Drift into gitignored data/bioprocess_logs/."
        )
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List registered bioprocess & sensor-drift dataset sources and exit.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_BIOPROCESS_DIR),
        help="Target gitignored directory for manifest.json (default: data/bioprocess_logs/).",
    )
    parser.add_argument(
        "--indpensim-bench-zip",
        default=None,
        help="Optional explicit path to 24544536_indpensim_bench.zip.",
    )
    parser.add_argument(
        "--uci-gas-zip",
        default=None,
        help="Optional explicit path to UCI Gas Sensor Drift .zip or batch directory.",
    )
    parser.add_argument(
        "--download-uci",
        action="store_true",
        help="Download UCI Gas Sensor Array Drift on-demand if not already cached locally.",
    )
    parser.add_argument(
        "--smoke-pipeline",
        action="store_true",
        help="Run Stage 1-3 bioprocess & sensor-drift quantization + CRC-32 smoke verification.",
    )
    parser.add_argument(
        "--allow-non-commercial",
        action="store_true",
        help="Disable strict commercial-only SPDX license gate.",
    )
    parser.add_argument(
        "--allow-unverified-sha256",
        action="store_true",
        help="Allow archives whose SHA-256 differs from pinned registry values.",
    )
    parser.add_argument(
        "--no-write-manifest",
        action="store_true",
        help="Inspect and print report without writing data/bioprocess_logs/manifest.json.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    commercial_only = not args.allow_non_commercial

    if args.list:
        rows = []
        for spec in BIOPROCESS_SOURCES.values():
            verify_bioprocess_license(spec, commercial_only=commercial_only)
            rows.append(spec.to_dict())
        if args.json:
            print(json.dumps({"sources": rows}, indent=2))
        else:
            for r in rows:
                sha_short = (r["expected_sha256"][:16] + "...") if r["expected_sha256"] else "metadata-only"
                print(
                    f"{r['source_id']:<24} {r['spdx_license']:<12} doi={r['doi']:<24} sha256={sha_short}"
                )
        return 0

    manifest = build_bioprocess_manifest(
        output_dir=args.output_dir,
        indpensim_bench_zip=args.indpensim_bench_zip,
        uci_gas_zip=args.uci_gas_zip,
        download_uci=args.download_uci,
        smoke_pipeline=args.smoke_pipeline,
        commercial_only=commercial_only,
        allow_unverified_sha256=args.allow_unverified_sha256,
        write_manifest=not args.no_write_manifest,
    )
    if args.json:
        print(json.dumps(manifest, indent=2))
    else:
        bench = manifest["indpensim_bench_archive"]
        uci = manifest["uci_gas_sensor_drift"]
        print(
            f"indpensim_bench: present={bench['present']} license={bench['spdx_license']} "
            + (
                f"bytes={bench['archive_bytes']} sha256={bench['sha256'][:16]}... "
                f"configs={bench['n_yaml_configs']}"
                if bench["present"]
                else ""
            )
        )
        print(
            f"uci_gas_sensor_drift: present={uci['present']} license={uci['spdx_license']} "
            + (
                f"samples={uci['n_samples']} batches={len(uci['distinct_batches'])} "
                f"sha256={uci['sha256'][:16]}..."
                if uci["present"]
                else ""
            )
        )
        if "manifest_path" in manifest:
            print(f"Wrote SHA-256 manifest to {manifest['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
