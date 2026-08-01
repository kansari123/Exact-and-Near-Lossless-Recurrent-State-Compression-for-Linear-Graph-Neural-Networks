# Independent GNN-MOR record: ogbn-arxiv

- Synthetic data used: **no**
- Nodes/classes: 169,343 / 40
- Returned full SGC test accuracy: 69.0883%
- Selected numerical snapshot rank: 117/120 at relative tolerance `1e-10`
- Optimizer: 300 iterations, `success=false`, `STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT`

## Selected numerical-rank check

- Maximum absolute final-logit error: `2.229683e-11`
- Relative final Frobenius error: `1.335590e-13`
- Final prediction agreement: `100.000000%`
- Strict theorem-bound validation: **excluded** because the singular tail and residual are both at the floating-point floor; strict stored-value pass flags are `false`

## Nearest tested cut to 80% of numerical rank

- Rank: `94` (80.342% of numerical rank)
- Test accuracy: `68.746785%`
- Accuracy change: `-0.341543` percentage points
- Full-model agreement: `97.238740%`
- Certified coverage: `86.915314%`
- Aggregate error / universal lower bound: `1.019966161322`

## Active files

- `ogbn_arxiv_independent_results.json`: canonical normalized independent result record
- `rank_sweep_REGENERATED_FROM_JSON.csv`
- `singular_values_REGENERATED_FROM_JSON.csv`
- `singular_spectrum_REGENERATED_FROM_JSON.png`
- `REGENERATION_NOTE.md`

The complete self-contained run ZIP is in `../../../raw_packages/`. Original
uploaded packages, including the incomplete ogbn-arxiv archive, are preserved
under `../../../archive/incomplete_raw_packages/`.
