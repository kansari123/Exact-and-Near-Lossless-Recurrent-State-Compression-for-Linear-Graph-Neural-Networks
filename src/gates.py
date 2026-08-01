"""Evaluate registered CPU clauses and disclose corrected ladder accounting."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from paths import RESULTS_DIR


def audited_ladder_counts(ladder: dict, n_classes: int) -> dict[str, int]:
    """Return registered and corrected counts for legacy or v0.19 records."""
    barred = [rung for rung in ladder["rungs"] if rung["barred"]]
    serial_solves = len(barred) * int(n_classes)
    version = ladder.get("accounting_version", "legacy_pre_v0_19")
    registered_basis = int(
        ladder.get(
            "basis_matvecs_registered_legacy",
            ladder.get("basis_matvecs_registered"),
        )
    )
    if version == "v0.19_corrected":
        corrected_cg = int(
            ladder.get("cg_total_barred_corrected", ladder["cg_total_barred"])
        )
        registered_cg = int(
            ladder.get(
                "cg_total_barred_registered_legacy",
                corrected_cg + serial_solves,
            )
        )
    else:
        registered_cg = int(ladder["cg_total_barred"])
        corrected_cg = registered_cg - serial_solves
    expansion = int(ladder["basis_matvecs_measured"])
    projection = int(ladder["projection_matvecs"] if "projection_matvecs" in ladder else ladder["r"])
    complete_setup = int(
        ladder.get("complete_setup_matvecs", expansion + projection)
    )
    return {
        "serial_solves": serial_solves,
        "registered_basis": registered_basis,
        "registered_cg": registered_cg,
        "corrected_cg": corrected_cg,
        "complete_setup": complete_setup,
    }


def check(name: str, tag: str, results_dir: Path) -> bool:
    record = json.loads((results_dir / f"{name}_{tag}.json").read_text(encoding="utf-8"))
    rows = []

    def clause(identifier, bar, value, ok, note=""):
        rows.append((identifier, bar, value, "PASS" if ok else "FAIL", note))

    h1 = record["h1"]
    clause(
        "C-H1a",
        "max dev <= 1e-8",
        f"{h1['max_abs_dev']:.3e}",
        h1["max_abs_dev"] <= 1e-8,
        "KILL" if h1["max_abs_dev"] > 1e-6 else "",
    )
    clause(
        "C-H1b",
        "agreement = 100.000%",
        f"{100*h1['agreement']:.3f}%",
        h1["agreement"] == 1.0,
    )
    clause(
        "C-H1c",
        "state-dimension reduction >= 100x",
        f"{h1['compression']:.1f}x (r={h1['rank']})",
        h1["compression"] >= 100,
    )

    full_accuracy = record["sgc"]["test"]
    rstar = record["h2"]["rstar"]
    entry = next(item for item in record["h2"]["sweep"] if item["r"] == rstar)
    clause(
        "C-H2a",
        f"acc(r*={rstar}) >= full - 1.0pp",
        f"{100*entry['test_acc']:.2f}% vs full {100*full_accuracy:.2f}%",
        entry["test_acc"] >= full_accuracy - 0.010000001,
    )
    control = record["h2"]["control_relF"]
    if control < 1e-2:
        clause(
            "C-H2b",
            "Krylov relF <= control/10 (floor 1e-2)",
            f"control {control:.3e} below floor",
            True,
            "VOID (floored)",
        )
    else:
        clause(
            "C-H2b",
            "Krylov relF <= control/10",
            f"{entry['relF_test']:.3e} vs control {control:.3e}",
            entry["relF_test"] <= control / 10,
        )

    rank_b = record["h2b"]["rank"]
    full_b = next(item for item in record["h2b"]["sweep"] if item["r"] == rank_b)
    clause(
        "C-H2b-exact",
        "design dev <= 1e-8",
        f"{full_b['design_max_abs_dev']:.3e}",
        full_b["design_max_abs_dev"] <= 1e-8,
    )
    pca_accuracy = record["sgc_p32"]["test"]
    rank64 = next(item["test_acc"] for item in record["h2b"]["sweep"] if item["r"] == 64)
    clause(
        "C-H2b-64",
        "acc(r=64) >= SGC-P32 - 1.0pp",
        f"{100*rank64:.2f}% vs P32 {100*pca_accuracy:.2f}%",
        rank64 >= pca_accuracy - 0.010000001,
    )

    ladder = record["h3"]
    barred = [rung for rung in ladder["rungs"] if rung["barred"]]
    worst_rel_f = max(rung["relF"] for rung in barred)
    worst_agreement = min(rung["agreement"] for rung in barred)
    clause(
        "C-H3a",
        "max relF <= 1e-3 and agree >= 99.5%",
        f"relF {worst_rel_f:.3e}, agree {100*worst_agreement:.3f}%",
        worst_rel_f <= 1e-3 and worst_agreement >= 0.995,
        "KILL" if worst_agreement < 0.98 else "",
    )

    # Preserve the preregistered clause exactly, then disclose the corrected
    # complete accounting without pretending it was the original gate.
    counts = audited_ladder_counts(ladder, int(record["classes"]))
    registered_basis = counts["registered_basis"]
    registered_cg = counts["registered_cg"]
    clause(
        "C-H3b-reg",
        "registered basis count <= serial CG/3",
        f"{registered_basis} vs {registered_cg} ({registered_cg/registered_basis:.2f}x)",
        registered_basis <= registered_cg / 3,
        "legacy registered accounting",
    )
    corrected_cg = counts["corrected_cg"]
    complete_setup = counts["complete_setup"]
    corrected_ratio = corrected_cg / complete_setup

    print(f"\n=== {name} [{tag}] ===")
    width = max(len(item[0]) for item in rows)
    for identifier, bar, value, status, note in rows:
        print(f"{identifier:<{width}}  {status:<4}  {value:<42}  [{bar}] {note}")
    print(
        "H3 corrected disclosure: "
        f"serial CG {corrected_cg} / complete setup {complete_setup} "
        f"= {corrected_ratio:.3f}x; sparse-operator applications only"
    )
    return all(item[3] == "PASS" for item in rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", nargs="?", default="r1")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("cora", "lastfm"),
        default=("cora", "lastfm"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outcomes = [check(name, args.tag, args.results_dir) for name in args.datasets]
    passed = all(outcomes)
    print(
        "\nREGISTERED CLAUSES PASS; corrected H3 accounting is disclosed separately"
        if passed
        else "\nFAILURES PRESENT"
    )
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
