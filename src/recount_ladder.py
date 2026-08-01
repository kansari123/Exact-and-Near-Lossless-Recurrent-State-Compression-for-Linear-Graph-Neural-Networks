"""Recompute the ladder work table from archived JSON records.

The legacy records charge one avoidable ``M @ 0`` multiplication per CG solve
and omit the explicit ``A @ V`` used to form the reduced operator. This script
retains the raw numbers for provenance and writes the corrected descriptive
accounting used by the v0.28 publication release.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from paths import RESULTS_DIR

INPUTS = (
    ("cora", "cora_r1.json"),
    ("lastfm", "lastfm_r1.json"),
    ("pubmed", "pubmed_s0.json"),
    ("ogbn-arxiv", "teleport_sources/ogbn_arxiv_scale_run.json"),
    ("ogbn-products", "teleport_sources/ogbn_products_scale_run.json"),
)


def recount(results_dir: Path) -> list[dict]:
    rows = []
    for display_name, filename in INPUTS:
        record = json.loads((results_dir / filename).read_text(encoding="utf-8"))
        exact_key = "h1" if "h1" in record else "s1"
        ladder_key = "h3" if "h3" in record else "s3"
        ladder = record[ladder_key]
        evaluated_alphas = [float(rung["alpha"]) for rung in ladder["rungs"]]
        costed_alphas = [
            float(rung["alpha"]) for rung in ladder["rungs"]
            if bool(rung.get("included_in_cg_cost", rung.get("barred", False)))
        ]
        barred_rungs = len(costed_alphas)
        n_classes = int(record["classes"])
        serial_solves = barred_rungs * n_classes
        accounting_version = ladder.get("accounting_version", "legacy_pre_v0_19")
        if accounting_version == "v0.19_corrected":
            corrected_cg = int(
                ladder.get("cg_total_barred_corrected", ladder["cg_total_barred"])
            )
            raw_cg = int(
                ladder.get(
                    "cg_total_barred_registered_legacy",
                    corrected_cg + serial_solves,
                )
            )
        else:
            raw_cg = int(ladder["cg_total_barred"])
            corrected_cg = raw_cg - serial_solves
        expansion = int(ladder["basis_matvecs_measured"])
        projection = int(ladder["projection_matvecs"] if "projection_matvecs" in ladder else ladder["r"])
        complete_setup = int(
            ladder.get("complete_setup_matvecs", expansion + projection)
        )
        registered_basis = int(
            ladder.get(
                "basis_matvecs_registered_legacy",
                ladder.get("basis_matvecs_registered"),
            )
        )
        rows.append(
            {
                "dataset": display_name,
                "n": int(record["n"]),
                "classes": n_classes,
                "numerical_snapshot_rank": int(record[exact_key]["rank"]),
                "exact_rank": int(record[exact_key]["rank"]),  # legacy alias
                "state_dimension_reduction": float(
                    record[exact_key]["state_dimension_reduction"]
                    if "state_dimension_reduction" in record[exact_key]
                    else record[exact_key]["compression"]
                ),
                "evaluated_teleport_values": len(evaluated_alphas),
                "evaluated_alphas": evaluated_alphas,
                "costed_teleport_values": len(costed_alphas),
                "costed_alphas": costed_alphas,
                "excluded_from_cg_cost": [
                    alpha for alpha in evaluated_alphas if alpha not in costed_alphas
                ],
                "barred_rungs": barred_rungs,  # legacy alias
                "serial_cg_solves": serial_solves,
                "legacy_registered_basis_matvecs": registered_basis,
                "basis_expansion_matvecs": expansion,
                "projection_matvecs": projection,
                "complete_reduced_setup_matvecs": complete_setup,
                "legacy_cg_matvecs": raw_cg,
                "removed_zero_initial_guess_matvecs": serial_solves,
                "corrected_serial_cg_matvecs": corrected_cg,
                "legacy_registered_ratio": float(
                    raw_cg / registered_basis
                ),
                "corrected_serial_cg_over_complete_setup": float(
                    corrected_cg / complete_setup
                ),
                "scope": (
                    "sparse operator applications only; dense reduced solves, "
                    "decoding, setup memory traffic, and wall time are excluded"
                ),
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=RESULTS_DIR / "ladder_accounting_v0_28.json",
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        default=RESULTS_DIR / "ladder_accounting_v0_28.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = recount(args.results_dir)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    with args.csv_out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            f"{row['dataset']:<14} "
            f"{row['corrected_serial_cg_over_complete_setup']:.3f}x"
        )
    print(f"wrote {args.json_out}")
    print(f"wrote {args.csv_out}")


if __name__ == "__main__":
    main()
