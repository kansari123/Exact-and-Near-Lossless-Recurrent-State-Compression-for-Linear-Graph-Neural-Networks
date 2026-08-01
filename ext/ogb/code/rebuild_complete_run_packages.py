#!/usr/bin/env python3
"""Rebuild complete, self-consistent OGB run ZIPs from canonical OGB records.

The uploaded ogbn-arxiv archive advertised files it did not contain. Its original
bytes are preserved under ``archive/incomplete_raw_packages``. The active run ZIPs
are reconstructed from the normalized independent records without changing any
measured values.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw_packages"
ARCHIVE = ROOT / "archive" / "incomplete_raw_packages"
RECORDS = (
    (
        ROOT / "results/runs/ogbn-arxiv/ogbn_arxiv_independent_results.json",
        RAW / "ogbn_arxiv_K2_20260729T171358Z.zip",
        "ogbn_arxiv_independent_results.json",
    ),
    (
        ROOT / "results/runs/ogbn-products/ogbn_products_independent_results.json",
        RAW / "ogbn_products_K2_20260729T171521Z.zip",
        "ogbn_products_independent_results.json",
    ),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_figures(data: dict[str, Any], directory: Path) -> None:
    nr = int(data["spectrum"]["numerical_rank"])
    full = 100.0 * float(data["full_model"]["ogb_evaluator_accuracy"]["test"])
    x = [100.0 * int(row["rank"]) / nr for row in data["sweep"]]

    plt.figure(figsize=(7.2, 4.8))
    plt.plot(x, [100.0 * float(row["ogb_test_accuracy"]) for row in data["sweep"]], marker="o")
    plt.axhline(full, linewidth=1.0, linestyle="--")
    plt.xlabel("Retained order (% of numerical rank)")
    plt.ylabel("Test accuracy (%)")
    plt.title(f"{data['dataset']}: test accuracy versus retained order")
    plt.tight_layout()
    plt.savefig(directory / "test_accuracy_vs_rank.png", dpi=220)
    plt.close()

    plt.figure(figsize=(7.2, 4.8))
    plt.plot(x, [float(row["certified_coverage_pct"]) for row in data["sweep"]], marker="o")
    plt.xlabel("Retained order (% of numerical rank)")
    plt.ylabel("Certified nodes (%)")
    plt.ylim(0, 100.5)
    plt.title(f"{data['dataset']}: class-preservation certificate coverage")
    plt.tight_layout()
    plt.savefig(directory / "certificate_coverage_vs_rank.png", dpi=220)
    plt.close()

    truncated = [row for row in data["sweep"] if bool(row["theorem_bound_check_included"])]
    plt.figure(figsize=(7.2, 4.8))
    plt.plot(
        [100.0 * int(row["rank"]) / nr for row in truncated],
        [float(row["aggregate_over_tail"]) for row in truncated],
        marker="o",
    )
    plt.axhline(1.0, linewidth=1.0)
    plt.xlabel("Retained order (% of numerical rank)")
    plt.ylabel("Aggregate error / lower bound")
    plt.title(f"{data['dataset']}: truncated-rank optimality ratio")
    plt.tight_layout()
    plt.savefig(directory / "optimality_ratio_vs_rank.png", dpi=220)
    plt.close()

    singular = np.asarray(data["spectrum"]["singular_values"], dtype=float)
    plt.figure(figsize=(7.2, 4.8))
    plt.semilogy(np.arange(1, len(singular) + 1), np.maximum(singular, np.finfo(float).tiny), marker="o", markersize=3)
    plt.axvline(nr + 0.5, linewidth=1.0, linestyle="--")
    plt.xlabel("Singular-value index")
    plt.ylabel("Singular value")
    plt.title(f"{data['dataset']}: snapshot spectrum")
    plt.tight_layout()
    plt.savefig(directory / "singular_spectrum.png", dpi=220)
    plt.close()


def reconstruct(record_path: Path, output_zip: Path, record_name: str) -> None:
    data = json.loads(record_path.read_text(encoding="utf-8"))
    nr = int(data["spectrum"]["numerical_rank"])
    exact = next(row for row in data["sweep"] if int(row["rank"]) == nr)
    row80 = min(
        [row for row in data["sweep"] if int(row["rank"]) < nr],
        key=lambda row: abs(int(row["rank"]) / nr - 0.8),
    )

    with tempfile.TemporaryDirectory(prefix="gnn_mor_ogb_complete_") as temp:
        directory = Path(temp)
        (directory / record_name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        # Compatibility checkpoint: byte-identical to the canonical normalized record.
        shutil.copy2(directory / record_name, directory / "results_checkpoint.json")
        (directory / "rank_sweep_full.json").write_text(json.dumps(data["sweep"], indent=2) + "\n", encoding="utf-8")

        sweep_rows: list[dict[str, Any]] = []
        for row in data["sweep"]:
            sweep_rows.append({
                "rank": int(row["rank"]),
                "rank_fraction_of_numerical_rank_pct": float(row["rank_fraction_of_numerical_rank_pct"]),
                "ogb_test_accuracy": float(row["ogb_test_accuracy"]),
                "agreement_with_full_pct": float(row["agreement_with_full_pct"]),
                "certified_coverage_pct": float(row["certified_coverage_pct"]),
                "false_certified_count": int(row["false_certified_count"]),
                "relative_final_F": float(row["relative_final_F"]),
                "max_abs_final_error": float(row["max_abs_final_error"]),
                "aggregate_error": float(row["aggregate_error"]),
                "tail_lower_bound": float(row["tail_lower_bound"]),
                "aggregate_over_tail": "" if row["aggregate_over_tail"] is None else float(row["aggregate_over_tail"]),
                "theorem_bound_check_included": bool(row["theorem_bound_check_included"]),
                "aggregate_quasi_bound_strict_pass": bool(row["aggregate_quasi_bound_pass"]),
                "final_bound_strict_pass": bool(row["final_bound_pass"]),
                "bound_check_status": row["bound_check_status"],
            })
        write_csv(directory / "rank_sweep.csv", sweep_rows)
        singular = np.asarray(data["spectrum"]["singular_values"], dtype=np.float64)
        write_csv(directory / "singular_values.csv", [
            {"index": index + 1, "singular_value": float(value)}
            for index, value in enumerate(singular)
        ])
        np.save(directory / "singular_values.npy", singular)
        make_figures(data, directory)

        summary = f"""# Complete GNN-MOR benchmark package: {data['dataset']}

- Synthetic data used: **no**
- Nodes/classes: {int(data['dataset_summary']['nodes']):,} / {int(data['dataset_summary']['classes'])}
- Returned full SGC test accuracy: {100.0 * float(data['full_model']['ogb_evaluator_accuracy']['test']):.4f}%
- Numerical snapshot rank: {nr}/{len(data['spectrum']['singular_values'])} at relative tolerance 1e-10
- Optimizer reported success: **{str(bool(data['classifier']['metadata']['success'])).lower()}** after {int(data['classifier']['metadata']['iterations'])} iterations

## Exact numerical-rank result

- Maximum absolute two-hop logit error: `{float(exact['max_abs_final_error']):.6e}`
- Prediction agreement: `{float(exact['agreement_with_full_pct']):.6f}%`
- Strict theorem-bound row included: **no**; the singular tail and residual are at the floating-point floor

## Nearest 80%-rank tested result

- Rank: `{int(row80['rank'])}` ({float(row80['rank_fraction_of_numerical_rank_pct']):.3f}% of numerical rank)
- Test accuracy: `{100.0 * float(row80['ogb_test_accuracy']):.6f}%`
- Full-model agreement: `{float(row80['agreement_with_full_pct']):.6f}%`
- Certified coverage: `{float(row80['certified_coverage_pct']):.6f}%`
- Aggregate error / universal lower bound: `{float(row80['aggregate_over_tail']):.12f}`

## Included files

- `{record_name}` and `results_checkpoint.json`: complete normalized independent result record
- `rank_sweep.csv` and `rank_sweep_full.json`: complete rank sweep
- `singular_values.csv` and `singular_values.npy`: complete spectrum
- `singular_spectrum.png`, `test_accuracy_vs_rank.png`, `certificate_coverage_vs_rank.png`, and `optimality_ratio_vs_rank.png`
- `PROVENANCE.md` and `SHA256SUMS`
"""
        (directory / "SUMMARY.md").write_text(summary, encoding="utf-8")
        provenance = f"""# Provenance

This package was reconstructed by `code/rebuild_complete_run_packages.py` from
`{record_path.relative_to(ROOT).as_posix()}`. The measured arrays and metrics
were not rerun or altered. The canonical record is publication-normalized from
the preserved independent source record identified inside its
`publication_normalization` field.

The originally uploaded ogbn-arxiv ZIP advertised files that were absent. Its
unaltered bytes are preserved under `archive/incomplete_raw_packages/`; this
active ZIP is the complete, self-consistent replacement.
"""
        (directory / "PROVENANCE.md").write_text(provenance, encoding="utf-8")

        checksum_paths = sorted(path for path in directory.iterdir() if path.name != "SHA256SUMS")
        (directory / "SHA256SUMS").write_text(
            "".join(f"{sha256(path)}  {path.name}\n" for path in checksum_paths),
            encoding="utf-8",
        )

        output_zip.parent.mkdir(parents=True, exist_ok=True)
        # Write deterministic ZIP metadata so rebuilding does not invalidate the
        # release checksum manifest merely because filesystem mtimes changed.
        with zipfile.ZipFile(output_zip, "w") as archive:
            for path in sorted(directory.iterdir()):
                info = zipfile.ZipInfo(path.name, date_time=(2026, 7, 30, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                archive.writestr(
                    info,
                    path.read_bytes(),
                    compress_type=zipfile.ZIP_DEFLATED,
                    compresslevel=9,
                )
    print(f"wrote complete package {output_zip}")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    for record_path, output_zip, record_name in RECORDS:
        if output_zip.exists():
            archived = ARCHIVE / f"{output_zip.stem}_ORIGINAL_UPLOAD{output_zip.suffix}"
            if not archived.exists():
                shutil.copy2(output_zip, archived)
        reconstruct(record_path, output_zip, record_name)


if __name__ == "__main__":
    main()
