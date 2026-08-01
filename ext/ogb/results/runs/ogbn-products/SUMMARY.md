# Independent GNN-MOR record: ogbn-products

- Synthetic data used: **no**
- Nodes/classes: 2,449,029 / 47
- Returned full SGC test accuracy: 69.6305%
- Selected numerical snapshot rank: 126/141 at relative tolerance `1e-10`
- Optimizer: 300 iterations, `success=false`, `STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT`

## Selected numerical-rank check

- Maximum absolute final-logit error: `1.055014e-09`
- Relative final Frobenius error: `1.702293e-13`
- Final prediction agreement: `100.000000%`
- Strict theorem-bound validation: **excluded** because the singular tail and residual are both at the floating-point floor; strict stored-value pass flags are `false`

## Nearest tested cut to 80% of numerical rank

- Rank: `101` (80.159% of numerical rank)
- Test accuracy: `69.588508%`
- Accuracy change: `-0.041977` percentage points
- Full-model agreement: `99.135453%`
- Certified coverage: `95.858563%`
- Aggregate error / universal lower bound: `1.019158553562`

## Active files

- `ogbn_products_independent_results.json`: canonical normalized independent result record
- `rank_sweep_REGENERATED_FROM_JSON.csv`
- `singular_values_REGENERATED_FROM_JSON.csv`
- `singular_spectrum_REGENERATED_FROM_JSON.png`
- `REGENERATION_NOTE.md`

The complete self-contained run ZIP is in `../../../raw_packages/`. Original
uploaded packages, including the incomplete ogbn-arxiv archive, are preserved
under `../../../archive/incomplete_raw_packages/`.
