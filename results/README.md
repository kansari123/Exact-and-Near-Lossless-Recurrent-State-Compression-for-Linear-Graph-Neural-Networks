# Result records

## Main CPU records

The Cora, LastFM, and Pubmed JSONs contain the deterministic small-graph
experiments. Exact-scale values used in the paper come from `cora_r1.json`,
`lastfm_r1.json`, and `pubmed_s0.json`.

## Canonical v0.28 summaries

- `h2h_release_v0_28.json`: discrete comparison grid, actual-dimension
  accounting, and first tested successful dimensions.
- `ladder_accounting_v0_28.json` and `.csv`: corrected teleport operator counts.

The head-to-head summary excludes invalid ConvMatch-lite v1 cells. Above
GNN-MOR's exact order, its historical implementation saturates, so those cells
are not equal-actual-dimension comparisons.

## Teleport-only OGB records

`teleport_sources/` contains earlier OGB scale records used only for the
teleport-family approximation and operator-count experiment. The paper's main
OGB exactness, accuracy, truncation, and certificate claims instead use the
canonical records under `ext/ogb/results/runs/`.

Six teleport values were evaluated. The approximation summary and serial-CG
cost ratio consistently use the five values with `alpha >= 0.1`; `alpha=0.05`
is excluded from both.
