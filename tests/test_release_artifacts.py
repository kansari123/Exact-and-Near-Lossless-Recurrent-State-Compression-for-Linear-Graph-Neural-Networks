from __future__ import annotations

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_no_machine_specific_source_paths():
    offenders = []
    for directory in (
        ROOT / "src",
        ROOT / "ext" / "minimality" / "src",
        ROOT / "ext" / "large-benchmark" / "src",
        ROOT / "ext" / "ogb" / "code",
    ):
        for path in directory.glob("*.py"):
            text = path.read_text(encoding="utf-8")
            if "/home/claude" in text or "/mnt/data/gnn_mor" in text:
                offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []


def test_h2h_uses_first_tested_success_and_actual_dimension_accounting():
    summary = load(ROOT / "results" / "h2h_release_v0_28.json")
    assert summary["invalidated_method"] == "convmatch_lite_v1"
    conclusion = summary["cross_dataset_conclusion"]
    assert conclusion["only_method_with_a_tested_success_on_all_three"] == "gnnmor"
    assert conclusion["vng_lastfm_first_tested_success_dimension"] == 102
    assert conclusion["gnnmor_lastfm_first_tested_success_dimension"] == 41
    assert "not proofs" in conclusion["interpretation"]

    expected = {
        "cora": {"gnnmor": 15, "vng": None},
        "lastfm": {"gnnmor": 41, "vng": 102},
        "pubmed": {"gnnmor": 5, "vng": None},
    }
    for dataset, record in summary["datasets"].items():
        assert record["first_tested_dimension_within_1pp"]["gnnmor"] == expected[dataset]["gnnmor"]
        assert record["first_tested_dimension_within_1pp"]["vng"] == expected[dataset]["vng"]
        r0 = int(record["r0"])
        for budget in record["tested_budgets"]:
            cell = record["arenaA"][str(budget)]["gnnmor"]["dimension_accounting"]
            assert cell["numerically_active_dimension"] == min(int(budget), r0)
            if int(budget) <= r0:
                assert cell["numerically_active_dimension"] == int(budget)
            else:
                assert cell["numerically_active_dimension"] < int(budget)
        for row in record["arenaA"].values():
            assert "convmatch_lite" not in row

    expected_best = {
        "cora": {
            "vng": (0.768, 2.7, 136),
            "kmeansP": (0.767, 2.8, 136),
            "random": (0.319, 47.6, 9),
            "hec": (0.35, 44.5, 136),
        },
        "lastfm": {
            "vng": (0.7362588652482269, 0.5614657210401885, 382),
            "kmeansP": (0.557033096926714, 18.484042553191482, 382),
            "random": (0.21365248226950354, 52.82210401891253, 26),
            "hec": (0.22709810874704492, 51.47754137115839, 382),
        },
        "pubmed": {
            "vng": (0.768, 1.1, 986),
            "kmeansP": (0.767, 1.2, 986),
            "random": (0.407, 37.2, 3),
            "hec": (0.455, 32.4, 986),
        },
    }
    for dataset, methods in expected_best.items():
        for method, (accuracy, gap, dimension) in methods.items():
            point = summary["datasets"][dataset]["best_tested_point"][method]
            assert abs(point["test_accuracy"] - accuracy) < 1e-12
            assert abs(point["accuracy_gap_percentage_points"] - gap) < 1e-10
            assert point["numerically_active_dimension"] == dimension


def test_ladder_accounts_for_six_evaluated_but_five_costed_values():
    rows = load(ROOT / "results" / "ladder_accounting_v0_28.json")
    ratios = []
    for row in rows:
        assert row["evaluated_teleport_values"] == 6
        assert row["evaluated_alphas"] == [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
        assert row["costed_teleport_values"] == 5
        assert row["costed_alphas"] == [0.1, 0.15, 0.2, 0.3, 0.5]
        assert row["excluded_from_cg_cost"] == [0.05]
        assert row["complete_reduced_setup_matvecs"] == row["basis_expansion_matvecs"] + row["projection_matvecs"]
        assert row["corrected_serial_cg_matvecs"] == row["legacy_cg_matvecs"] - row["removed_zero_initial_guess_matvecs"]
        ratios.append(row["corrected_serial_cg_over_complete_setup"])
    assert min(ratios) > 2.70
    assert max(ratios) < 3.90


def test_independent_ogb_records_are_canonical_and_bound_flags_are_honest():
    for dataset, filename in (
        ("ogbn-arxiv", "ogbn_arxiv_independent_results.json"),
        ("ogbn-products", "ogbn_products_independent_results.json"),
    ):
        path = ROOT / "ext" / "ogb" / "results" / "runs" / dataset / filename
        data = load(path)
        assert data["independent_ogb_execution"] is True
        assert data["classifier"]["metadata"]["success"] is False
        assert data["classifier"]["metadata"]["iterations"] == 300
        rank = int(data["spectrum"]["numerical_rank"])
        exact = next(row for row in data["sweep"] if int(row["rank"]) == rank)
        assert exact["theorem_bound_check_included"] is False
        assert exact["aggregate_quasi_bound_pass"] is False
        assert exact["final_bound_pass"] is False
        assert exact["aggregate_quasi_bound_pass_with_recorded_roundoff_tolerance"] is True
        assert exact["final_bound_pass_with_recorded_roundoff_tolerance"] is True
        assert exact["aggregate_over_tail"] is None
        truncated = [row for row in data["sweep"] if row["theorem_bound_check_included"]]
        assert truncated
        assert all(row["aggregate_quasi_bound_pass"] for row in truncated)
        assert all(row["final_bound_pass"] for row in truncated)


def test_complete_ogb_run_zips_contain_every_advertised_file():
    required_common = {
        "SUMMARY.md",
        "PROVENANCE.md",
        "SHA256SUMS",
        "results_checkpoint.json",
        "rank_sweep.csv",
        "rank_sweep_full.json",
        "singular_values.csv",
        "singular_values.npy",
        "singular_spectrum.png",
        "test_accuracy_vs_rank.png",
        "certificate_coverage_vs_rank.png",
        "optimality_ratio_vs_rank.png",
    }
    for dataset, zipname, recordname in (
        ("ogbn-arxiv", "ogbn_arxiv_K2_20260729T171358Z.zip", "ogbn_arxiv_independent_results.json"),
        ("ogbn-products", "ogbn_products_K2_20260729T171521Z.zip", "ogbn_products_independent_results.json"),
    ):
        path = ROOT / "ext" / "ogb" / "raw_packages" / zipname
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            assert required_common | {recordname} <= names
            assert archive.testzip() is None
            summary = archive.read("SUMMARY.md").decode("utf-8")
            for name in required_common - {"SUMMARY.md"}:
                assert name in summary or name in {"SHA256SUMS", "PROVENANCE.md"}
    archived = ROOT / "ext" / "ogb" / "archive" / "incomplete_raw_packages" / "ogbn_arxiv_K2_20260729T171358Z_ORIGINAL_UPLOAD.zip"
    assert archived.is_file()


def test_license_and_generated_figures_exist():
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in license_text
    assert "Copyright (c) 2026 Kamran Ansari" in license_text
    for name in (
        "fig_exact_scale_v0_28.png",
        "fig_ogb_accuracy_v0_28.png",
        "fig_ogb_certificate_v0_28.png",
        "fig_teleport_work_v0_28.png",
        "fig_h2h_v0_28.png",
    ):
        assert (ROOT / "figs" / name).is_file()


def test_no_stale_versioned_manuscript_in_canonical_paper_directory():
    for version in ("v0_19", "v0_22", "v0_25", "v0_26", "v0_27"):
        assert not (ROOT / "paper" / f"gnn_mor_exact_{version}.tex").exists()
        assert not (ROOT / "paper" / f"gnn_mor_exact_{version}.pdf").exists()


def test_active_ogb_surface_uses_neutral_naming():
    code = ROOT / "ext" / "ogb" / "code"
    assert (code / "gnn_mor_ogb_gpu.ipynb").is_file()
    assert (code / "gnn_mor_ogb_gpu_export.py").is_file()
    assert not (code / "gnn_mor_official_ogb_gpu.ipynb").exists()
    assert not (code / "gnn_mor_official_ogb_gpu_export.py").exists()
    for path in (
        ROOT / "ext" / "ogb" / "START_HERE.md",
        ROOT / "ext" / "ogb" / "PACKAGE_INDEX.md",
        ROOT / "ext" / "ogb" / "results" / "runs" / "ogbn-arxiv" / "SUMMARY.md",
        ROOT / "ext" / "ogb" / "results" / "runs" / "ogbn-products" / "SUMMARY.md",
    ):
        text = path.read_text(encoding="utf-8").lower()
        assert "official ogb" not in text
        assert "official gnn-mor" not in text


def test_ogb_notebook_package_is_neutral_and_licensed():
    path = ROOT / "ext" / "ogb" / "raw_packages" / "gnn_mor_ogb_gpu_notebook_package.zip"
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        assert {
            "gnn_mor_ogb_gpu.ipynb",
            "gnn_mor_ogb_gpu_export.py",
            "RUN-INSTRUCTIONS.md",
            "LICENSE",
            "NOTICE.md",
        } <= names
        assert not any("official" in name.lower() for name in names)
        assert archive.testzip() is None


def test_ogb_rerun_code_separates_strict_and_roundoff_bound_flags():
    export = (ROOT / "ext" / "ogb" / "code" / "gnn_mor_ogb_gpu_export.py").read_text(encoding="utf-8")
    compact = (ROOT / "ext" / "ogb" / "code" / "run_ogb_certified.py").read_text(encoding="utf-8")
    for text in (export, compact):
        assert "theorem_bound_check_included" in text
        assert "roundoff_tolerance" in text
        assert "full tolerance-defined rank" in text
    assert '"aggregate_quasi_bound_pass": bool(aggregate_strict_pass)' in export
    assert '"final_bound_pass": bool(final_strict_pass)' in export
    assert "'quasi_bound_pass':aggregate_strict" in compact
    assert "'final_bound_pass':final_strict" in compact
