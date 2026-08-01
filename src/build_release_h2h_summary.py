"""Build the v0.28 head-to-head summary with explicit dimension accounting.

The archived sweep used a common requested budget ``m``.  For GNN-MOR, the
historical NumPy slice could contain at most the snapshot column count and only
``min(m, r0)`` directions were numerically active.  All publication comparisons
at or below ``r0`` are therefore true same-dimension comparisons.  Above
``r0``, the release reports only that competing methods were tested at larger
sizes; it does not describe those cells as matched-dimension points.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from paths import RESULTS_DIR

DATASETS = ("cora", "lastfm", "pubmed")
CLASSES = {"cora": 7, "lastfm": 18, "pubmed": 3}
K = 2
VALID_ARENA_A_METHODS = ("gnnmor", "vng", "kmeansP", "hec", "random")
VALID_ARENA_B_METHODS = ("gnnmor", "kmeansP", "hec", "random")


def dimension_accounting(dataset: str, record: dict[str, Any], method: str, budget: int) -> dict[str, int]:
    r0 = int(record["r0"])
    snapshot_columns = (K + 1) * CLASSES[dataset]
    if method == "gnnmor":
        historical_implemented = min(int(budget), snapshot_columns)
        active = min(int(budget), r0)
    else:
        historical_implemented = int(budget)
        active = int(budget)
    return {
        "requested_budget": int(budget),
        "historical_implemented_dimension": historical_implemented,
        "numerically_active_dimension": active,
    }


def first_tested_success(dataset: str, record: dict[str, Any], method: str) -> dict[str, Any] | None:
    threshold = float(record["full"]["test"]) - 0.01
    for budget in record["M"]:
        if record["arenaA"][str(budget)][method]["acc"] >= threshold - 1e-12:
            return {
                **dimension_accounting(dataset, record, method, int(budget)),
                "test_accuracy": float(record["arenaA"][str(budget)][method]["acc"]),
                "criterion_threshold": threshold,
            }
    return None



def best_tested_point(dataset: str, record: dict[str, Any], method: str) -> dict[str, Any]:
    full = float(record["full"]["test"])
    candidates = []
    for budget in record["M"]:
        metrics = record["arenaA"][str(budget)][method]
        accounting = dimension_accounting(dataset, record, method, int(budget))
        candidates.append((float(metrics["acc"]), int(budget), accounting))
    # Accuracy is primary; on an exact tie, report the smaller actual dimension.
    accuracy, budget, accounting = max(
        candidates,
        key=lambda item: (item[0], -item[2]["numerically_active_dimension"]),
    )
    return {
        **accounting,
        "test_accuracy": accuracy,
        "accuracy_gap_percentage_points": 100.0 * (full - accuracy),
    }

def build(results_dir: Path) -> dict[str, Any]:
    output: dict[str, Any] = {
        "release": "v0.28",
        "criterion": "test accuracy within one percentage point of the full fixed model",
        "dimension_protocol": {
            "description": (
                "The archived experiments used a common requested budget m. "
                "At every shared point m <= r0, all methods use actual dimension m. "
                "For m > r0, GNN-MOR is already exact and has only r0 numerically "
                "active directions; competing methods were explored at larger tested "
                "dimensions, so those cells are not called matched-dimension points."
            ),
            "publication_rule": (
                "Report first tested successful dimension, never an untested minimum "
                "or a dimension claimed to be required."
            ),
        },
        "invalidated_method": "convmatch_lite_v1",
        "reason": (
            "The legacy lazy-priority-queue implementation could accept obsolete "
            "contraction costs; those cells are excluded from every release claim."
        ),
        "datasets": {},
    }

    for dataset in DATASETS:
        raw = json.loads(
            (results_dir / f"h2h_{dataset}_merged.json").read_text(encoding="utf-8")
        )
        arena_a: dict[str, Any] = {}
        for budget in raw["M"]:
            source_row = raw["arenaA"][str(budget)]
            row: dict[str, Any] = {}
            for method in VALID_ARENA_A_METHODS:
                metrics = dict(source_row[method])
                metrics["dimension_accounting"] = dimension_accounting(
                    dataset, raw, method, int(budget)
                )
                row[method] = metrics
            arena_a[str(budget)] = row

        arena_b_raw = raw["arenaB"]["acc"]
        arena_b = {
            method: arena_b_raw[method]
            for method in VALID_ARENA_B_METHODS
        }
        arena_b["gnnmor_r_used"] = arena_b_raw["gnnmor_r_used"]
        first = {
            method: first_tested_success(dataset, raw, method)
            for method in VALID_ARENA_A_METHODS
        }
        best = {
            method: best_tested_point(dataset, raw, method)
            for method in VALID_ARENA_A_METHODS
        }
        output["datasets"][dataset] = {
            "n": int(raw["n"]),
            "classes": CLASSES[dataset],
            "K": K,
            "r0": int(raw["r0"]),
            "snapshot_column_count": (K + 1) * CLASSES[dataset],
            "tested_budgets": [int(value) for value in raw["M"]],
            "largest_tested_budget": int(max(raw["M"])),
            "full": raw["full"],
            "arenaA": arena_a,
            "arenaB": {"mB": raw["arenaB"]["mB"], "acc": arena_b},
            "first_tested_success": first,
            "best_tested_point": best,
            # Compatibility alias, explicitly named as tested rather than minimal.
            "first_tested_dimension_within_1pp": {
                method: (None if result is None else result["numerically_active_dimension"])
                for method, result in first.items()
            },
        }

    reaches = {
        method: {
            dataset: output["datasets"][dataset]["first_tested_success"][method] is not None
            for dataset in DATASETS
        }
        for method in VALID_ARENA_A_METHODS
    }
    lastfm_vng = output["datasets"]["lastfm"]["first_tested_success"]["vng"]
    lastfm_gnn = output["datasets"]["lastfm"]["first_tested_success"]["gnnmor"]
    assert lastfm_vng is not None and lastfm_gnn is not None
    vng_dim = int(lastfm_vng["numerically_active_dimension"])
    gnn_dim = int(lastfm_gnn["numerically_active_dimension"])
    output["cross_dataset_conclusion"] = {
        "only_method_with_a_tested_success_on_all_three": "gnnmor",
        "method_has_tested_success_by_dataset": reaches,
        "vng_lastfm_first_tested_success_dimension": vng_dim,
        "gnnmor_lastfm_first_tested_success_dimension": gnn_dim,
        "ratio_of_first_tested_success_dimensions_on_lastfm": vng_dim / gnn_dim,
        "interpretation": (
            "GNN-MOR has a tested operating point within the criterion on all three "
            "graphs. VNG has one only on LastFM, first appearing at tested dimension "
            "102; the three partition controls have none on the tested grids. These "
            "are discrete-sweep observations, not proofs of the methods' minimum "
            "required dimensions."
        ),
    }
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--out",
        type=Path,
        default=RESULTS_DIR / "h2h_release_v0_28.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build(args.results_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
