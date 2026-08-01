# OGB evidence extension

This directory validates the two OGB experiments used for the main
ogbn-arxiv and ogbn-products results in the v0.28 paper. Earlier OGB scale
records live in the release-root `results/teleport_sources/` directory and are
used only for the teleport-family experiment.

## Canonical result records

- `results/runs/ogbn-arxiv/ogbn_arxiv_independent_results.json`
- `results/runs/ogbn-products/ogbn_products_independent_results.json`
- `results/derived/ogb_validation_report.json`
- `results/derived/ogb_paper_summary.csv`

Both classifier records report `success=false` after 300 L-BFGS iterations.
All accuracy and truncation statements therefore concern the returned fixed
weights, not certified optimizer optima. Ranks 117 and 126 are numerical ranks
under a relative `1e-10` cutoff.

At full tolerance-defined rank, strict stored-value theorem-bound flags are
false because the singular tail and reconstruction residual are both at the
floating-point floor. Those rows are excluded from bound validation. The
roundoff-aware historical flags are retained separately, and all truncated
rows used for bound claims pass the strict checks.

## Rebuild and validate

```bash
python code/normalize_ogb_records.py
python code/build_paper_update_artifacts.py
python code/rebuild_complete_run_packages.py
python code/rebuild_notebook_package.py
./VERIFY_EXTENSION.sh
```

The scripts perform no training, no download, and no synthetic fallback.

## Run packages

The active ZIPs in `raw_packages/` are complete reconstructed packages with
all advertised records, tables, spectra, figures, provenance, and checksums.
The original incomplete ogbn-arxiv upload is preserved byte-for-byte under
`archive/incomplete_raw_packages/`.
