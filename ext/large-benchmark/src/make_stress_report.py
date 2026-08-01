#!/usr/bin/env python3
"""Regenerate the deterministic large-scale stress report and figure."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SOURCE = RESULTS / "stress_ogbn_arxiv_scale_realistic.json"


def main() -> None:
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    rows = data["sweep"]
    fields = [
        "rank", "rank_fraction_pct", "tail_lower_bound", "aggregate_error",
        "aggregate_over_tail", "quasi_upper_bound", "quasi_bound_pass",
        "final_error", "final_upper_bound", "final_bound_pass",
        "relative_final_F", "accuracy_pct", "agreement_with_full_pct",
        "certified_coverage_pct", "certified_count",
        "certificate_precision_pct", "max_certificate_bound_violation",
        "basis_float32_MiB", "basis_float64_MiB", "walltime_s",
    ]
    csv_path = RESULTS / "fresh_arxiv_scale_certificate_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{key: row.get(key) for key in fields} for row in rows])

    FIGURES.mkdir(parents=True, exist_ok=True)
    fractions = [row["rank_fraction_pct"] for row in rows]
    plt.figure(figsize=(7.4, 4.8))
    plt.plot(fractions, [row["accuracy_pct"] for row in rows], marker="o", label="accuracy vs synthetic labels")
    plt.plot(fractions, [row["agreement_with_full_pct"] for row in rows], marker="o", label="agreement with full model")
    plt.plot(fractions, [row["certified_coverage_pct"] for row in rows], marker="o", label="certified agreement coverage")
    plt.xlabel("Retained fraction of selected snapshot rank (%)")
    plt.ylabel("Nodes (%)")
    plt.ylim(0, 102)
    plt.title("Deterministic 169,343-node certificate stress test")
    plt.legend()
    plt.tight_layout()
    figure_path = FIGURES / "fresh_certificate_vs_rank.png"
    plt.savefig(figure_path, dpi=180)
    plt.close()

    by_rank = {int(row["rank"]): row for row in rows}
    table = []
    for row in rows:
        ratio = "--" if row["aggregate_over_tail"] is None else f"{row['aggregate_over_tail']:.4f}x"
        table.append(
            f"| {row['rank']} ({row['rank_fraction_pct']:.1f}%) | "
            f"{row['agreement_with_full_pct']:.2f}% | "
            f"{row['certified_coverage_pct']:.2f}% | "
            f"{row['accuracy_pct']:.2f}% | {ratio} |"
        )
    resolved = [row["aggregate_over_tail"] for row in rows if row["aggregate_over_tail"] is not None]
    max_violation = max(row["max_certificate_bound_violation"] for row in rows)
    min_precision = min(row["certificate_precision_pct"] for row in rows if row["certified_count"] > 0)
    lines = [
        "# Deterministic OGB-scale certificate stress test", "",
        "## Scope", "",
        "This extension tests numerical scaling of the truncation bounds and nodewise certificate on a deterministic synthetic graph with the node/class scale of ogbn-arxiv. It is a synthetic stress test, not an OGB dataset result, and is not used as a substitute for the OGB experiments under `../ogb/`.", "",
        "## Recorded run", "",
        f"- Nodes/classes/depth: {data['n']:,} / {data['classes']} / K={data['K']}.",
        f"- Selected numerical snapshot rank: {data['snapshot_rank']} / {data['class_width_ceiling']} under the stored tolerance rule.",
        f"- Archived wall time: {data['walltime_s']:.2f} s; peak resident memory: {data['peak_rss_MiB']:.1f} MiB.",
        f"- Maximum recorded certificate-bound violation: {max_violation:.3e}.",
        f"- Minimum certificate precision among nonempty certified sets: {min_precision:.3f}%.",
        f"- Realized aggregate-error / singular-tail-lower-bound range below full rank: {min(resolved):.4f}x to {max(resolved):.4f}x.", "",
        "| retained rank | full-model agreement | certified coverage | synthetic accuracy | aggregate error / lower bound |",
        "|---:|---:|---:|---:|---:|",
        *table, "",
        "## Interpretation", "",
        "The certificate is conservative but sound on this recorded stress case: it leaves some agreeing nodes uncertified while producing no recorded false certificate or bound violation. The Galerkin trajectory error is close to the universal rank-constrained lower bound on the tested truncations. These statements concern this synthetic stress construction only.", "",
        "## Reproduce derivatives", "",
        "```bash",
        "python src/make_stress_report.py",
        "```", "",
        "Regenerating the underlying stress JSON is substantially heavier:", "",
        "```bash",
        "python src/run_scale_stress.py --n 169343 --classes 40 --signal 1.2 --noise 0.8 --within-offsets 2 --cross-edges 2 --ranks 40 60 80 96 108 117 120 --output results/stress_ogbn_arxiv_scale_realistic.json",
        "```", "",
        "The historical command record contains absolute paths from its original runtime; it is retained only as provenance and is not the recommended command.", "",
    ]
    (ROOT / "BENCHMARK-REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {csv_path}")
    print(f"wrote {figure_path}")
    print(f"wrote {ROOT / 'BENCHMARK-REPORT.md'}")


if __name__ == "__main__":
    main()
