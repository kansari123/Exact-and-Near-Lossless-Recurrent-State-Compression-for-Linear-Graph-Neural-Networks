# OGB extension index

## Entry points

- `START_HERE.md`: evidence policy, caveats, and commands.
- `VERIFY_EXTENSION.sh`: deterministic verifier.

## Canonical records

- `results/runs/ogbn-arxiv/ogbn_arxiv_independent_results.json`
- `results/runs/ogbn-products/ogbn_products_independent_results.json`
- `results/derived/ogb_validation_report.json`
- `results/derived/VALIDATION_SUMMARY.md`
- `results/derived/ogb_paper_summary.csv`

## Code

- `code/normalize_ogb_records.py`: converts immutable source records to neutral
  publication-facing records and corrects bound-flag semantics.
- `code/build_paper_update_artifacts.py`: regenerates tables, figures, and
  validation reports from the canonical OGB records.
- `code/rebuild_complete_run_packages.py`: creates complete self-consistent run
  ZIPs and preserves original uploads.
- `code/rebuild_notebook_package.py`: creates the neutral licensed rerun-notebook ZIP.
- `code/theory_checks.py`: deterministic mathematical checks.
- `code/gnn_mor_ogb_gpu.ipynb` and `code/gnn_mor_ogb_gpu_export.py`:
  neutral rerun notebook and script for the standard OGB datasets.

## Provenance

- `source_records/`: immutable copies of the canonical OGB records.
- `raw_packages/`: complete reconstructed run packages.
- `archive/incomplete_raw_packages/`: original uploaded packages, including the
  incomplete ogbn-arxiv ZIP.
- `figures/`, `results/derived/`: deterministic derivatives.
