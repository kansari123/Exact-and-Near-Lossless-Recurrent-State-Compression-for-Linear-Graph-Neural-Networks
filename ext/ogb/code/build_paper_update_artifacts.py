#!/usr/bin/env python3
"""Build tables, figures, and validation reports from canonical OGB records.

No training or downloading occurs here. All publication artifacts are derived from
the canonical ogbn-arxiv and ogbn-products records normalized by
``normalize_ogb_records.py``. Full numerical-rank rows are excluded from
error/lower-bound validation because both quantities are at the floating-point floor.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARXIV_JSON = ROOT / "results/runs/ogbn-arxiv/ogbn_arxiv_independent_results.json"
PRODUCTS_JSON = ROOT / "results/runs/ogbn-products/ogbn_products_independent_results.json"
DERIVED = ROOT / "results/derived"
FIGURES = ROOT / "figures"
LATEX_DIR = DERIVED / "latex"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value: float) -> float:
    return 100.0 * float(value)


def full_test(data: dict[str, Any]) -> float:
    return pct(data["full_model"]["ogb_evaluator_accuracy"]["test"])


def closest_fraction_row(data: dict[str, Any], target: float) -> dict[str, Any]:
    rank = int(data["spectrum"]["numerical_rank"])
    candidates = [row for row in data["sweep"] if int(row["rank"]) < rank]
    return min(candidates, key=lambda row: abs(float(row["rank"]) / rank - target))


def exact_row(data: dict[str, Any]) -> dict[str, Any]:
    rank = int(data["spectrum"]["numerical_rank"])
    return next(row for row in data["sweep"] if int(row["rank"]) == rank)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def normalized_sweep_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    numerical_rank = int(data["spectrum"]["numerical_rank"])
    classes = int(data["dataset_summary"]["classes"])
    horizon = int(data["configuration"]["K"])
    centered_ceiling = min(
        int(data["dataset_summary"]["nodes"]), (horizon + 1) * (classes - 1)
    )
    full_accuracy = full_test(data)
    rows: list[dict[str, Any]] = []
    for row in data["sweep"]:
        rank = int(row["rank"])
        included = bool(row["theorem_bound_check_included"])
        rows.append(
            {
                "dataset": data["dataset"],
                "rank": rank,
                "rank_fraction_numerical_pct": 100.0 * rank / numerical_rank,
                "rank_fraction_centered_ceiling_pct": 100.0 * rank / centered_ceiling,
                "test_accuracy_pct": pct(row["ogb_test_accuracy"]),
                "test_accuracy_delta_pp": pct(row["ogb_test_accuracy"]) - full_accuracy,
                "agreement_with_full_pct": float(row["agreement_with_full_pct"]),
                "certified_coverage_all_pct": float(row["certified_coverage_pct"]),
                "certified_coverage_test_pct": float(row["certified_coverage_by_split_pct"]["test"]),
                "certificate_precision_pct": float(row["certificate_precision_pct"]),
                "false_certified_count": int(row["false_certified_count"]),
                "relative_final_F": float(row["relative_final_F"]),
                "max_abs_final_error": float(row["max_abs_final_error"]),
                "tail_lower_bound": float(row["tail_lower_bound"]),
                "aggregate_error": float(row["aggregate_error"]),
                "aggregate_over_tail": row["aggregate_over_tail"] if included else "",
                "theorem_bound_check_included": included,
                "aggregate_quasi_bound_strict_pass": bool(row["aggregate_quasi_bound_pass"]),
                "final_bound_strict_pass": bool(row["final_bound_pass"]),
                "aggregate_roundoff_tolerance_pass": bool(row["aggregate_quasi_bound_pass_with_recorded_roundoff_tolerance"]),
                "final_roundoff_tolerance_pass": bool(row["final_bound_pass_with_recorded_roundoff_tolerance"]),
                "bound_check_status": row["bound_check_status"],
                "basis_float32_MiB": float(row["basis_float32_MiB"]),
                "frozen_logits_float32_MiB": float(data["full_model"]["full_logits_float32_MiB"]),
                "basis_to_one_logit_matrix_ratio": float(row["basis_to_frozen_logits_float32_ratio"]),
                "rank_walltime_s": float(row["rank_walltime_s"]),
                "rank_peak_gpu_MiB": float(row["rank_peak_gpu_MiB"]),
            }
        )
    return rows


def validation_for(data: dict[str, Any]) -> dict[str, Any]:
    numerical_rank = int(data["spectrum"]["numerical_rank"])
    exact = exact_row(data)
    truncated = [row for row in data["sweep"] if bool(row["theorem_bound_check_included"])]
    classes = int(data["dataset_summary"]["classes"])
    horizon = int(data["configuration"]["K"])
    centered_ceiling = (horizon + 1) * (classes - 1)
    manual = data["full_model"]["accuracy"]
    evaluator = data["full_model"]["ogb_evaluator_accuracy"]
    return {
        "dataset": data["dataset"],
        "canonical_record": data["publication_normalization"]["source_record"],
        "independent_ogb_execution": bool(data["independent_ogb_execution"]),
        "synthetic_data_used": bool(data["synthetic_data_used"]),
        "completed": bool(data["completed"]),
        "manual_evaluator_accuracy_max_abs_difference": max(
            abs(float(manual[split]) - float(evaluator[split]))
            for split in ("train", "valid", "test")
        ),
        "numerical_rank": numerical_rank,
        "centered_softmax_ceiling": centered_ceiling,
        "rank_within_centered_ceiling": numerical_rank <= centered_ceiling,
        "smallest_retained_singular_value": float(data["spectrum"]["smallest_retained_singular_value"]),
        "largest_discarded_singular_value": float(data["spectrum"]["largest_discarded_singular_value"]),
        "exact_rank_relative_final_F": float(exact["relative_final_F"]),
        "exact_rank_max_abs_final_error": float(exact["max_abs_final_error"]),
        "exact_rank_agreement_pct": float(exact["agreement_with_full_pct"]),
        "exact_rank_strict_aggregate_bound_pass": bool(exact["aggregate_quasi_bound_pass"]),
        "exact_rank_strict_final_bound_pass": bool(exact["final_bound_pass"]),
        "exact_rank_roundoff_aggregate_pass": bool(exact["aggregate_quasi_bound_pass_with_recorded_roundoff_tolerance"]),
        "exact_rank_roundoff_final_pass": bool(exact["final_bound_pass_with_recorded_roundoff_tolerance"]),
        "exact_rank_included_in_theorem_bound_validation": bool(exact["theorem_bound_check_included"]),
        "exact_rank_bound_check_status": exact["bound_check_status"],
        "all_sweep_false_certified_count": sum(int(row["false_certified_count"]) for row in data["sweep"]),
        "max_certificate_bound_violation": max(float(row["max_certificate_bound_violation"]) for row in data["sweep"]),
        "truncated_optimality_ratio_min": min(float(row["aggregate_over_tail"]) for row in truncated),
        "truncated_optimality_ratio_max": max(float(row["aggregate_over_tail"]) for row in truncated),
        "all_truncated_quasi_bounds_strictly_pass": all(bool(row["aggregate_quasi_bound_pass"]) for row in truncated),
        "all_truncated_final_bounds_strictly_pass": all(bool(row["final_bound_pass"]) for row in truncated),
        "optimizer_reported_success": bool(data["classifier"]["metadata"]["success"]),
        "optimizer_message": str(data["classifier"]["metadata"]["message"]),
        "optimizer_iterations": int(data["classifier"]["metadata"]["iterations"]),
    }


def make_figures(data_list: list[dict[str, Any]]) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7.2, 4.8))
    for data in data_list:
        nr = int(data["spectrum"]["numerical_rank"])
        x = [100.0 * int(row["rank"]) / nr for row in data["sweep"]]
        y = [pct(row["ogb_test_accuracy"]) - full_test(data) for row in data["sweep"]]
        plt.plot(x, y, marker="o", label=data["dataset"])
    plt.axhline(0.0, linewidth=1.0)
    plt.xlabel("Retained order (% of tolerance-defined numerical rank)")
    plt.ylabel("Test-accuracy change (percentage points)")
    plt.title("Accuracy under structured truncation in the OGB experiments")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "ogb_accuracy_delta_vs_rank.png", dpi=220)
    plt.close()

    plt.figure(figsize=(7.2, 4.8))
    for data in data_list:
        nr = int(data["spectrum"]["numerical_rank"])
        x = [100.0 * int(row["rank"]) / nr for row in data["sweep"]]
        y = [float(row["agreement_with_full_pct"]) for row in data["sweep"]]
        plt.plot(x, y, marker="o", label=data["dataset"])
    plt.xlabel("Retained order (% of tolerance-defined numerical rank)")
    plt.ylabel("Prediction agreement with full model (%)")
    plt.title("Prediction agreement in the OGB experiments")
    plt.ylim(70, 100.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "ogb_prediction_agreement_vs_rank.png", dpi=220)
    plt.close()

    plt.figure(figsize=(7.2, 4.8))
    for data in data_list:
        nr = int(data["spectrum"]["numerical_rank"])
        x = [100.0 * int(row["rank"]) / nr for row in data["sweep"]]
        y = [float(row["certified_coverage_pct"]) for row in data["sweep"]]
        plt.plot(x, y, marker="o", label=data["dataset"])
    plt.xlabel("Retained order (% of tolerance-defined numerical rank)")
    plt.ylabel("Nodes certified to preserve full-model argmax (%)")
    plt.title("Nodewise class-preservation certificates")
    plt.ylim(0, 100.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "ogb_certificate_coverage_vs_rank.png", dpi=220)
    plt.close()

    plt.figure(figsize=(7.2, 4.8))
    for data in data_list:
        nr = int(data["spectrum"]["numerical_rank"])
        rows = [row for row in data["sweep"] if bool(row["theorem_bound_check_included"])]
        x = [100.0 * int(row["rank"]) / nr for row in rows]
        y = [float(row["aggregate_over_tail"]) for row in rows]
        plt.plot(x, y, marker="o", label=data["dataset"])
    plt.axhline(1.0, linewidth=1.0)
    plt.xlabel("Retained order (% of tolerance-defined numerical rank)")
    plt.ylabel("Aggregate error / universal rank-m lower bound")
    plt.title("Strict bound ratios for truncated rows only")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "ogb_optimality_ratio_truncated_only.png", dpi=220)
    plt.close()

    plt.figure(figsize=(7.2, 4.8))
    for data in data_list:
        nr = int(data["spectrum"]["numerical_rank"])
        x = [100.0 * int(row["rank"]) / nr for row in data["sweep"]]
        y = [float(row["basis_to_frozen_logits_float32_ratio"]) for row in data["sweep"]]
        plt.plot(x, y, marker="o", label=data["dataset"])
    plt.axhline(1.0, linewidth=1.0)
    plt.axhline(3.0, linewidth=1.0, linestyle="--")
    plt.xlabel("Retained order (% of tolerance-defined numerical rank)")
    plt.ylabel("Float32 basis size / one frozen logit matrix")
    plt.title("Reusable basis storage versus cached logits")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "ogb_basis_storage_ratio_vs_rank.png", dpi=220)
    plt.close()

    for data in data_list:
        singular = np.asarray(data["spectrum"]["singular_values"], dtype=float)
        nr = int(data["spectrum"]["numerical_rank"])
        plt.figure(figsize=(7.2, 4.8))
        plt.semilogy(np.arange(1, len(singular) + 1), np.maximum(singular, np.finfo(float).tiny), marker="o", markersize=3)
        plt.axvline(nr + 0.5, linewidth=1.0, linestyle="--")
        plt.xlabel("Singular-value index")
        plt.ylabel("Singular value")
        plt.title(f"Snapshot spectrum: {data['dataset']} (numerical rank {nr})")
        plt.tight_layout()
        plt.savefig(FIGURES / f"ogb_singular_spectrum_{data['dataset'].replace('-', '_')}.png", dpi=220)
        plt.close()


def make_latex_tables(data_list: list[dict[str, Any]]) -> None:
    LATEX_DIR.mkdir(parents=True, exist_ok=True)
    key = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{OGB truncation results. Accuracy changes are relative to the returned full two-hop SGC model.}",
        r"\label{tab:ogb-key}", r"\small", r"\begin{tabular}{lrrrrrr}", r"\hline",
        r"Dataset & Full acc. & Rank & $\Delta$ acc. & Agreement & Certified & Error/LB \\", r"\hline",
    ]
    for data in data_list:
        row = closest_fraction_row(data, 0.8)
        key.append(
            f"{data['dataset']} & {full_test(data):.4f}\\% & {int(row['rank'])}/{int(data['spectrum']['numerical_rank'])} & "
            f"{pct(row['ogb_test_accuracy']) - full_test(data):+.4f} pp & {float(row['agreement_with_full_pct']):.4f}\\% & "
            f"{float(row['certified_coverage_pct']):.4f}\\% & {float(row['aggregate_over_tail']):.4f}$\\times$ " + r"\\"
        )
    key += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (LATEX_DIR / "ogb_key_results_table.tex").write_text("\n".join(key) + "\n", encoding="utf-8")

    exact = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Tolerance-defined numerical realizations in the OGB experiments. Full-rank theorem-bound flags are excluded because residuals and singular tails are at the floating-point floor.}",
        r"\label{tab:ogb-exact}", r"\small", r"\begin{tabular}{lrrrrr}", r"\hline",
        r"Dataset & Nodes & Classes & Numerical order & Max. logit error & Agreement \\", r"\hline",
    ]
    for data in data_list:
        row = exact_row(data)
        exact.append(
            f"{data['dataset']} & {int(data['dataset_summary']['nodes']):,} & {int(data['dataset_summary']['classes'])} & "
            f"{int(data['spectrum']['numerical_rank'])} & {float(row['max_abs_final_error']):.3e} & "
            f"{float(row['agreement_with_full_pct']):.6f}\\% " + r"\\"
        )
    exact += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (LATEX_DIR / "ogb_exact_results_table.tex").write_text("\n".join(exact) + "\n", encoding="utf-8")



def sync_run_directory(data: dict[str, Any]) -> None:
    """Keep each active run folder canonical and internally consistent.

    Historical derivatives from the uploaded archives used permissive full-rank
    bound flags and, for ogbn-products, legacy field names. Those bytes remain in
    ``archive/incomplete_raw_packages``. The active folders contain only the
    normalized independent record and derivatives regenerated from it.
    """
    run_dir = ROOT / "results" / "runs" / data["dataset"]
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "rank_sweep.csv",
        "rank_sweep_full.json",
        "results_checkpoint.json",
        "singular_values.csv",
        "singular_values.npy",
        "singular_spectrum.png",
        "test_accuracy_vs_rank.png",
        "certificate_coverage_vs_rank.png",
        "optimality_ratio_vs_rank.png",
        "SEE_COMBINED_accuracy_delta_vs_rank.png",
        "SEE_COMBINED_certificate_coverage_vs_rank.png",
        "SEE_COMBINED_optimality_ratio_truncated_only.png",
    ):
        path = run_dir / name
        if path.exists():
            path.unlink()

    rows = normalized_sweep_rows(data)
    write_csv(run_dir / "rank_sweep_REGENERATED_FROM_JSON.csv", rows)
    singular = np.asarray(data["spectrum"]["singular_values"], dtype=float)
    write_csv(
        run_dir / "singular_values_REGENERATED_FROM_JSON.csv",
        [
            {"index": index + 1, "singular_value": float(value)}
            for index, value in enumerate(singular)
        ],
    )
    nr = int(data["spectrum"]["numerical_rank"])
    plt.figure(figsize=(7.2, 4.8))
    plt.semilogy(
        np.arange(1, len(singular) + 1),
        np.maximum(singular, np.finfo(float).tiny),
        marker="o",
        markersize=3,
    )
    plt.axvline(nr + 0.5, linewidth=1.0, linestyle="--")
    plt.xlabel("Singular-value index")
    plt.ylabel("Singular value")
    plt.title(f"Snapshot spectrum: {data['dataset']} (numerical rank {nr})")
    plt.tight_layout()
    plt.savefig(run_dir / "singular_spectrum_REGENERATED_FROM_JSON.png", dpi=220)
    plt.close()

    exact = exact_row(data)
    row80 = closest_fraction_row(data, 0.8)
    record_name = f"{data['dataset'].replace('-', '_')}_independent_results.json"
    optimizer = data["classifier"]["metadata"]
    summary = f"""# Independent GNN-MOR record: {data['dataset']}

- Synthetic data used: **no**
- Nodes/classes: {int(data['dataset_summary']['nodes']):,} / {int(data['dataset_summary']['classes'])}
- Returned full SGC test accuracy: {full_test(data):.4f}%
- Selected numerical snapshot rank: {nr}/{len(singular)} at relative tolerance `1e-10`
- Optimizer: {int(optimizer['iterations'])} iterations, `success={str(bool(optimizer['success'])).lower()}`, `{optimizer['message']}`

## Selected numerical-rank check

- Maximum absolute final-logit error: `{float(exact['max_abs_final_error']):.6e}`
- Relative final Frobenius error: `{float(exact['relative_final_F']):.6e}`
- Final prediction agreement: `{float(exact['agreement_with_full_pct']):.6f}%`
- Strict theorem-bound validation: **excluded** because the singular tail and residual are both at the floating-point floor; strict stored-value pass flags are `false`

## Nearest tested cut to 80% of numerical rank

- Rank: `{int(row80['rank'])}` ({float(row80['rank_fraction_of_numerical_rank_pct']):.3f}% of numerical rank)
- Test accuracy: `{100.0 * float(row80['ogb_test_accuracy']):.6f}%`
- Accuracy change: `{100.0 * float(row80['ogb_test_accuracy']) - full_test(data):+.6f}` percentage points
- Full-model agreement: `{float(row80['agreement_with_full_pct']):.6f}%`
- Certified coverage: `{float(row80['certified_coverage_pct']):.6f}%`
- Aggregate error / universal lower bound: `{float(row80['aggregate_over_tail']):.12f}`

## Active files

- `{record_name}`: canonical normalized independent result record
- `rank_sweep_REGENERATED_FROM_JSON.csv`
- `singular_values_REGENERATED_FROM_JSON.csv`
- `singular_spectrum_REGENERATED_FROM_JSON.png`
- `REGENERATION_NOTE.md`

The complete self-contained run ZIP is in `../../../raw_packages/`. Original
uploaded packages, including the incomplete ogbn-arxiv archive, are preserved
under `../../../archive/incomplete_raw_packages/`.
"""
    (run_dir / "SUMMARY.md").write_text(summary, encoding="utf-8")
    note = f"""# Regeneration note

All derivatives in this active folder are deterministically regenerated from
`{record_name}` by:

```bash
python code/build_paper_update_artifacts.py
```

The canonical JSON records the reported {data['dataset']} experiment and
is the sole source for the paper's reported OGB exactness, accuracy, truncation,
and certificate claims. Earlier scale records are stored at the release root
and are used only for the teleport-family experiment. Historical uploaded ZIPs
are preserved under `archive/incomplete_raw_packages`; the active run ZIPs are
complete reconstructed packages.
"""
    (run_dir / "REGENERATION_NOTE.md").write_text(note, encoding="utf-8")

def main() -> None:
    DERIVED.mkdir(parents=True, exist_ok=True)
    data_list = [load_json(ARXIV_JSON), load_json(PRODUCTS_JSON)]

    for data in data_list:
        sync_run_directory(data)

    all_rows: list[dict[str, Any]] = []
    for data in data_list:
        rows = normalized_sweep_rows(data)
        all_rows.extend(rows)
        slug = data["dataset"].replace("-", "_")
        write_csv(DERIVED / f"{slug}_rank_sweep_regenerated.csv", rows)
        singular_rows = [
            {"index": index + 1, "singular_value": float(value)}
            for index, value in enumerate(data["spectrum"]["singular_values"])
        ]
        write_csv(DERIVED / f"{slug}_singular_values_regenerated.csv", singular_rows)
    write_csv(DERIVED / "ogb_combined_rank_sweep_regenerated.csv", all_rows)

    summary_rows: list[dict[str, Any]] = []
    for data in data_list:
        row80 = closest_fraction_row(data, 0.8)
        row90 = closest_fraction_row(data, 0.9)
        exact = exact_row(data)
        nr = int(data["spectrum"]["numerical_rank"])
        classes = int(data["dataset_summary"]["classes"])
        horizon = int(data["configuration"]["K"])
        ceiling = (horizon + 1) * (classes - 1)
        summary_rows.append({
            "dataset": data["dataset"],
            "nodes": int(data["dataset_summary"]["nodes"]),
            "classes": classes,
            "full_test_accuracy_pct": full_test(data),
            "numerical_rank": nr,
            "centered_ceiling_(K+1)(C-1)": ceiling,
            "exact_max_abs_final_error": float(exact["max_abs_final_error"]),
            "exact_relative_final_F": float(exact["relative_final_F"]),
            "exact_agreement_pct": float(exact["agreement_with_full_pct"]),
            "exact_strict_bound_check_included": bool(exact["theorem_bound_check_included"]),
            "rank_near_80pct": int(row80["rank"]),
            "rank80_test_accuracy_pct": pct(row80["ogb_test_accuracy"]),
            "rank80_accuracy_delta_pp": pct(row80["ogb_test_accuracy"]) - full_test(data),
            "rank80_agreement_pct": float(row80["agreement_with_full_pct"]),
            "rank80_certified_all_pct": float(row80["certified_coverage_pct"]),
            "rank80_error_over_lower_bound": float(row80["aggregate_over_tail"]),
            "rank_near_90pct": int(row90["rank"]),
            "rank90_accuracy_delta_pp": pct(row90["ogb_test_accuracy"]) - full_test(data),
            "optimizer_success": bool(data["classifier"]["metadata"]["success"]),
            "optimizer_iterations": int(data["classifier"]["metadata"]["iterations"]),
            "all_false_certificates": sum(int(row["false_certified_count"]) for row in data["sweep"]),
        })
    write_csv(DERIVED / "ogb_paper_summary.csv", summary_rows)

    validations = [validation_for(data) for data in data_list]
    report = {
        "source_files": [str(ARXIV_JSON.relative_to(ROOT)), str(PRODUCTS_JSON.relative_to(ROOT))],
        "main_result_policy": "The canonical ogbn-arxiv and ogbn-products records provide exactness, truncation, certificate, and accuracy claims in the paper. Earlier scale records are retained outside this extension only for the teleport-family experiment.",
        "datasets": validations,
        "global_checks": {
            "all_independent_records": all(v["independent_ogb_execution"] for v in validations),
            "no_synthetic_data": all(not v["synthetic_data_used"] for v in validations),
            "all_completed": all(v["completed"] for v in validations),
            "zero_false_certificates": all(v["all_sweep_false_certified_count"] == 0 for v in validations),
            "all_truncated_strict_quasi_bounds_pass": all(v["all_truncated_quasi_bounds_strictly_pass"] for v in validations),
            "all_truncated_strict_final_bounds_pass": all(v["all_truncated_final_bounds_strictly_pass"] for v in validations),
            "full_rank_rows_excluded_from_strict_bound_validation": all(not v["exact_rank_included_in_theorem_bound_validation"] for v in validations),
            "optimizer_convergence_warning_present": any(not v["optimizer_reported_success"] for v in validations),
        },
        "floating_point_note": "At full tolerance-defined numerical rank, stored residuals can exceed bounds whose right-hand side is at the floating-point floor. Strict flags are therefore false and those rows are excluded; the historical tolerance-aware flags are retained separately.",
    }
    (DERIVED / "ogb_validation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = ["INDEPENDENT OGB RESULT VALIDATION", "=" * 34]
    for value in validations:
        lines += [
            f"Dataset: {value['dataset']}",
            f"  numerical rank / centered ceiling: {value['numerical_rank']} / {value['centered_softmax_ceiling']}",
            f"  exact max absolute final error: {value['exact_rank_max_abs_final_error']:.3e}",
            f"  exact agreement: {value['exact_rank_agreement_pct']:.6f}%",
            f"  full-rank strict aggregate/final flags: {value['exact_rank_strict_aggregate_bound_pass']} / {value['exact_rank_strict_final_bound_pass']}",
            f"  full-rank roundoff-aware aggregate/final flags: {value['exact_rank_roundoff_aggregate_pass']} / {value['exact_rank_roundoff_final_pass']}",
            f"  included in theorem-bound validation: {value['exact_rank_included_in_theorem_bound_validation']}",
            f"  truncated error/lower-bound range: {value['truncated_optimality_ratio_min']:.6f} to {value['truncated_optimality_ratio_max']:.6f}",
            f"  optimizer: success={value['optimizer_reported_success']}, iterations={value['optimizer_iterations']}, message={value['optimizer_message']}",
            "",
        ]
    lines += [
        "Publication rule: use only these independent records for OGB exactness, accuracy, truncation, and certificates.",
        "Publication rule: omit the full numerical-rank point from error/lower-bound claims and plots.",
        "Publication rule: numerical rank is tolerance-defined, not an algebraic rank certificate.",
    ]
    (DERIVED / "ogb_validation_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    validation_md = [
        "# OGB validation summary",
        "",
        "The canonical ogbn-arxiv and ogbn-products records provide the",
        "sources for the paper's reported OGB exactness, accuracy, truncation, and",
        "certificate results. Earlier scale records are used only for the",
        "teleport-family experiment.",
        "",
        "## Current status",
        "",
        "- Both runs are non-synthetic and use the standard OGB splits and evaluator.",
        "- Both classifier optimizations stopped at the 300-iteration cap; reported",
        "  curves concern the returned fixed weights, not certified optimizer optima.",
        "- At selected numerical rank, prediction agreement is 100%, but strict",
        "  theorem-bound flags are false and those rows are excluded because the",
        "  singular tail and residual are both at the floating-point floor.",
        "- Every truncated row used for theorem-bound claims passes the strict stored-value checks.",
        "- No false class-preservation certificate occurs in either sweep.",
        "- Active run ZIPs are complete reconstructed packages; original uploads are",
        "  preserved under `archive/incomplete_raw_packages/`.",
        "",
        "## Selected results",
        "",
        "| Dataset | Numerical order | Exact max logit error | ~80% tested order | Accuracy change | Certified nodes |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for data in data_list:
        exact = exact_row(data)
        row80 = closest_fraction_row(data, 0.8)
        validation_md.append(
            f"| {data['dataset']} | {int(data['spectrum']['numerical_rank'])} | "
            f"{float(exact['max_abs_final_error']):.3e} | {int(row80['rank'])} | "
            f"{pct(row80['ogb_test_accuracy']) - full_test(data):+.4f} pp | "
            f"{float(row80['certified_coverage_pct']):.4f}% |"
        )
    validation_md += [
        "",
        "Machine-readable details are in `ogb_validation_report.json`; the regenerated",
        "rank sweeps and paper summary are in this directory.",
    ]
    (DERIVED / "VALIDATION_SUMMARY.md").write_text("\n".join(validation_md) + "\n", encoding="utf-8")

    make_figures(data_list)
    make_latex_tables(data_list)
    print("Regenerated OGB publication artifacts.")


if __name__ == "__main__":
    main()
