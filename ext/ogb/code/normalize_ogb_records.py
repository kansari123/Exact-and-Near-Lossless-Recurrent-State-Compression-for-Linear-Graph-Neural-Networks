#!/usr/bin/env python3
"""Normalize the preserved independent OGB records for publication use.

The source JSONs are immutable copies of the uploaded run records.  This script
creates neutral, publication-facing records, renames historical ``official``
fields, and separates strict theorem-bound checks from roundoff-aware execution
checks.  Measured arrays and metric values are not recomputed or altered.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RECORDS = (
    (
        ROOT / "source_records/ogbn-arxiv/ogbn_arxiv_independent_source.json",
        ROOT / "results/runs/ogbn-arxiv/ogbn_arxiv_independent_results.json",
    ),
    (
        ROOT / "source_records/ogbn-products/ogbn_products_independent_source.json",
        ROOT / "results/runs/ogbn-products/ogbn_products_independent_results.json",
    ),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize(source_path: Path) -> dict[str, Any]:
    source = json.loads(source_path.read_text(encoding="utf-8"))
    data = copy.deepcopy(source)
    numerical_rank = int(data["spectrum"]["numerical_rank"])

    independent = bool(data.pop("fresh_official_ogb_execution"))
    data["independent_ogb_execution"] = independent
    data["schema_version"] = "2.1-publication-normalized"

    full_model = data["full_model"]
    full_model["ogb_evaluator_accuracy"] = full_model.pop(
        "official_ogb_evaluator_accuracy"
    )

    for row in data["sweep"]:
        row["ogb_test_accuracy"] = row.pop("official_ogb_test_accuracy")
        rank = int(row["rank"])

        old_aggregate_tolerance_pass = bool(row.pop("aggregate_quasi_bound_pass"))
        old_final_tolerance_pass = bool(row.pop("final_bound_pass"))
        aggregate_strict = bool(
            float(row["aggregate_error"])
            <= float(row["aggregate_quasi_upper_bound"])
        )
        final_strict = bool(
            float(row["final_error"]) <= float(row["final_upper_bound"])
        )

        row["aggregate_quasi_bound_pass"] = aggregate_strict
        row["final_bound_pass"] = final_strict
        row[
            "aggregate_quasi_bound_pass_with_recorded_roundoff_tolerance"
        ] = old_aggregate_tolerance_pass
        row[
            "final_bound_pass_with_recorded_roundoff_tolerance"
        ] = old_final_tolerance_pass

        full_numerical_rank = rank == numerical_rank
        row["theorem_bound_check_included"] = not full_numerical_rank
        if full_numerical_rank:
            row["aggregate_over_tail_raw"] = row["aggregate_over_tail"]
            row["aggregate_over_tail"] = None
            row["bound_check_status"] = (
                "full tolerance-defined rank: strict stored-value inequalities "
                "are not met because the singular tail and reconstruction residual "
                "are both at the floating-point floor; excluded from theorem-bound "
                "validation"
            )
        elif aggregate_strict and final_strict:
            row["bound_check_status"] = "strict stored-value inequalities pass"
        else:
            row["bound_check_status"] = "strict stored-value inequality failure"

    data["publication_normalization"] = {
        "source_record": source_path.relative_to(ROOT).as_posix(),
        "source_sha256": sha256(source_path),
        "measured_values_recomputed": False,
        "field_name_changes": [
            "fresh_official_ogb_execution -> independent_ogb_execution",
            "official_ogb_evaluator_accuracy -> ogb_evaluator_accuracy",
            "official_ogb_test_accuracy -> ogb_test_accuracy",
        ],
        "bound_flag_correction": (
            "aggregate_quasi_bound_pass and final_bound_pass now mean strict "
            "comparison of the stored error and stored bound. Historical "
            "roundoff-aware flags are retained in explicitly named fields. Full "
            "tolerance-defined-rank rows are excluded from theorem-bound validation."
        ),
    }
    return data


def main() -> None:
    for source, output in RECORDS:
        output.parent.mkdir(parents=True, exist_ok=True)
        normalized = normalize(source)
        output.write_text(json.dumps(normalized, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {output}")


if __name__ == "__main__":
    main()
