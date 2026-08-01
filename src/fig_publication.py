#!/usr/bin/env python3
"""Generate v0.28 publication figures directly from canonical result records."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "figs"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(PAPER / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def small_exact_record(filename: str, section: str) -> dict[str, float | int | str]:
    data = load_json(ROOT / "results" / filename)
    row = data[section]
    return {
        "name": str(data["name"]),
        "n": int(data["n"]),
        "rank": int(row["rank"]),
        "error": float(row["max_abs_dev"]),
        "ratio": float(row["compression"]),
    }


def ogb_paths() -> list[Path]:
    base = ROOT / "ext" / "ogb" / "results" / "runs"
    return [
        base / "ogbn-arxiv" / "ogbn_arxiv_independent_results.json",
        base / "ogbn-products" / "ogbn_products_independent_results.json",
    ]


def ogb_exact_record(path: Path) -> dict[str, float | int | str]:
    data = load_json(path)
    numerical_rank = int(data["spectrum"]["numerical_rank"])
    exact = next(row for row in data["sweep"] if int(row["rank"]) == numerical_rank)
    nodes = int(data["dataset_summary"]["nodes"])
    return {
        "name": str(data["dataset"]),
        "n": nodes,
        "rank": numerical_rank,
        "error": float(exact["max_abs_final_error"]),
        "ratio": nodes / numerical_rank,
    }


def exact_scale() -> None:
    records = [
        small_exact_record("cora_r1.json", "h1"),
        small_exact_record("lastfm_r1.json", "h1"),
        small_exact_record("pubmed_s0.json", "s1"),
        *(ogb_exact_record(path) for path in ogb_paths()),
    ]
    fig, ax = plt.subplots(figsize=(7.1, 4.4))
    ax.scatter([r["n"] for r in records], [r["error"] for r in records], s=55)
    ax.axhline(1e-8, linestyle="--", linewidth=1.2, label="validation threshold")
    for record in records:
        ax.annotate(
            f"{record['name']}\n{record['ratio']:,.0f}x",
            (record["n"], record["error"]),
            xytext=(7, 8),
            textcoords="offset points",
            fontsize=8.5,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of nodes, $n$")
    ax.set_ylabel("Maximum absolute two-hop logit error")
    ax.set_title("Exact reconstruction across graph scale")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig_exact_scale_v0_28.png")


def ogb_accuracy() -> None:
    fig, ax = plt.subplots(figsize=(7.1, 4.4))
    for path in ogb_paths():
        data = load_json(path)
        full = 100.0 * float(data["full_model"]["ogb_evaluator_accuracy"]["test"])
        x = [float(row["rank_fraction_of_numerical_rank_pct"]) for row in data["sweep"]]
        y = [100.0 * float(row["ogb_test_accuracy"]) - full for row in data["sweep"]]
        ax.plot(x, y, marker="o", linewidth=1.8, label=data["dataset"])
    ax.axhline(0.0, linestyle="--", linewidth=1.1)
    ax.set_xlabel("Retained order (% of numerical rank)")
    ax.set_ylabel("Change in test accuracy (percentage points)")
    ax.set_title("OGB truncation experiments")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig_ogb_accuracy_v0_28.png")


def ogb_certificate() -> None:
    fig, ax = plt.subplots(figsize=(7.1, 4.4))
    for path in ogb_paths():
        data = load_json(path)
        x = [float(row["rank_fraction_of_numerical_rank_pct"]) for row in data["sweep"]]
        y = [float(row["certified_coverage_pct"]) for row in data["sweep"]]
        ax.plot(x, y, marker="o", linewidth=1.8, label=data["dataset"])
    ax.set_xlabel("Retained order (% of numerical rank)")
    ax.set_ylabel("Certified nodes (%)")
    ax.set_ylim(0, 102)
    ax.set_title("Nodewise class-preservation certificates")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "fig_ogb_certificate_v0_28.png")


def teleport_work() -> None:
    records = load_json(ROOT / "results" / "ladder_accounting_v0_28.json")
    names = [
        str(row["dataset"]).replace("lastfm", "LastFM").replace("cora", "Cora").replace("pubmed", "Pubmed")
        for row in records
    ]
    ratios = [float(row["corrected_serial_cg_over_complete_setup"]) for row in records]
    assert {int(row["evaluated_teleport_values"]) for row in records} == {6}
    assert {int(row["costed_teleport_values"]) for row in records} == {5}
    fig, ax = plt.subplots(figsize=(7.1, 4.1))
    bars = ax.bar(names, ratios)
    ax.axhline(1.0, linestyle="--", linewidth=1.1)
    ax.set_ylabel("Serial CG work / shared-basis setup")
    ax.set_title("Sparse-operator cost for five costed values in a six-value sweep")
    ax.tick_params(axis="x", rotation=18)
    ax.set_ylim(0, max(ratios) + 0.8)
    for bar, ratio in zip(bars, ratios):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.08,
            f"{ratio:.2f}x",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    save(fig, "fig_teleport_work_v0_28.png")


def main() -> None:
    PAPER.mkdir(parents=True, exist_ok=True)
    exact_scale()
    ogb_accuracy()
    ogb_certificate()
    teleport_work()
    print(f"Generated v0.28 publication figures in {PAPER}")


if __name__ == "__main__":
    main()
