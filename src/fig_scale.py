#!/usr/bin/env python3
"""Regenerate the scale/accounting overview from v0.28 canonical records."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paths import PAPER_DIR, RESULTS_DIR, ROOT

rows = json.loads((RESULTS_DIR / "ladder_accounting_v0_28.json").read_text(encoding="utf-8"))


def exact_error(dataset: str) -> float:
    if dataset in {"cora", "lastfm", "pubmed"}:
        filename, section = {
            "cora": ("cora_r1.json", "h1"),
            "lastfm": ("lastfm_r1.json", "h1"),
            "pubmed": ("pubmed_s0.json", "s1"),
        }[dataset]
        record = json.loads((RESULTS_DIR / filename).read_text(encoding="utf-8"))
        return float(record[section]["max_abs_dev"])
    slug = dataset.replace("-", "_")
    path = ROOT / "ext" / "ogb" / "results" / "runs" / dataset / f"{slug}_independent_results.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    rank = int(record["spectrum"]["numerical_rank"])
    exact = next(row for row in record["sweep"] if int(row["rank"]) == rank)
    return float(exact["max_abs_final_error"])


fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.5))
node_counts = [int(row["n"]) for row in rows]
errors = [exact_error(str(row["dataset"])) for row in rows]

axis = axes[0]
axis.loglog(node_counts, errors, "o-")
axis.axhline(1e-8, linestyle="--", linewidth=1)
for row, error in zip(rows, errors):
    axis.annotate(
        f"{float(row['state_dimension_reduction']):.0f}x",
        (int(row["n"]), error),
        textcoords="offset points",
        xytext=(0, -14),
        ha="center",
        fontsize=7,
    )
axis.set_xlabel("number of nodes n")
axis.set_ylabel("maximum absolute two-hop logit error")
axis.set_title("Exact reconstruction across graph scale")

axis = axes[1]
ratios = [float(row["corrected_serial_cg_over_complete_setup"]) for row in rows]
axis.semilogx(node_counts, ratios, "s-")
axis.axhline(1.0, linestyle="--", linewidth=1)
axis.set_ylim(0, max(ratios) + 0.8)
axis.set_xlabel("number of nodes n")
axis.set_ylabel("serial-CG work / complete reduced setup")
axis.set_title("Five costed values in the six-value sweep")
for row, ratio in zip(rows, ratios):
    axis.annotate(
        f"{ratio:.1f}x",
        (int(row["n"]), ratio),
        textcoords="offset points",
        xytext=(0, 8),
        ha="center",
        fontsize=7,
    )

fig.tight_layout()
PAPER_DIR.mkdir(parents=True, exist_ok=True)
out = PAPER_DIR / "fig_scale_v0_28.png"
fig.savefig(out, dpi=220)
plt.close(fig)
print(f"wrote {out}")
