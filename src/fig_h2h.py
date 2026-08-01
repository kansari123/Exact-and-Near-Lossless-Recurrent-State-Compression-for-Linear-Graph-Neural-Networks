#!/usr/bin/env python3
"""Regenerate the v0.28 discrete-dimension comparison figure."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paths import PAPER_DIR, RESULTS_DIR

METHODS = (
    ("gnnmor", "GNN-MOR", "o-"),
    ("vng", "VNG", "s-"),
    ("kmeansP", "feature k-means", "^-"),
    ("hec", "edge contraction", "d-"),
    ("random", "random partition", "x-"),
)
summary = json.loads((RESULTS_DIR / "h2h_release_v0_28.json").read_text(encoding="utf-8"))

fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
for axis, dataset in zip(axes, ("cora", "lastfm", "pubmed")):
    record = summary["datasets"][dataset]
    budgets = [int(value) for value in record["tested_budgets"]]
    for key, label, marker in METHODS:
        if key == "gnnmor":
            # Above r0 the historical routine saturated at the exact trajectory
            # dimension, so those cells are not equal-actual-dimension comparisons.
            used = [m for m in budgets if m <= int(record["r0"])]
        else:
            used = budgets
        axis.semilogx(
            used,
            [100.0 * float(record["arenaA"][str(m)][key]["acc"]) for m in used],
            marker,
            markersize=4,
            label=label,
        )
    full_accuracy = 100.0 * float(record["full"]["test"])
    axis.axhline(full_accuracy, linestyle="--", linewidth=1)
    axis.axhline(full_accuracy - 1.0, linestyle="-.", linewidth=1)
    axis.axvline(int(record["r0"]), linestyle=":", linewidth=1)
    axis.set_title(f"{dataset}  (n={record['n']}, r0={record['r0']})")
    axis.set_xlabel("actual latent dimension (log scale)")
    axis.set_ylabel("served test accuracy (%)")
    if dataset == "cora":
        axis.legend(fontsize=7, ncol=2)
fig.suptitle(
    "Only GNN-MOR meets the one-point criterion on all three sampled grids",
    y=1.02,
    fontsize=11,
)
fig.tight_layout()
PAPER_DIR.mkdir(parents=True, exist_ok=True)
out = PAPER_DIR / "fig_h2h_v0_28.png"
fig.savefig(out, dpi=220, bbox_inches="tight")
plt.close(fig)
print(f"wrote {out}")
