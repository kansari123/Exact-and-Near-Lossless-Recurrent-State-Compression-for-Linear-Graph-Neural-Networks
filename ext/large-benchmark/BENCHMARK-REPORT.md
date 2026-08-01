# Deterministic OGB-scale certificate stress test

## Scope

This extension tests numerical scaling of the truncation bounds and nodewise certificate on a deterministic synthetic graph with the node/class scale of ogbn-arxiv. It is a synthetic stress test, not an OGB dataset result, and is not used as a substitute for the OGB experiments under `../ogb/`.

## Recorded run

- Nodes/classes/depth: 169,343 / 40 / K=2.
- Selected numerical snapshot rank: 120 / 120 under the stored tolerance rule.
- Archived wall time: 11.70 s; peak resident memory: 1420.1 MiB.
- Maximum recorded certificate-bound violation: 0.000e+00.
- Minimum certificate precision among nonempty certified sets: 100.000%.
- Realized aggregate-error / singular-tail-lower-bound range below full rank: 1.0055x to 1.0423x.

| retained rank | full-model agreement | certified coverage | synthetic accuracy | aggregate error / lower bound |
|---:|---:|---:|---:|---:|
| 40 (33.3%) | 37.35% | 0.00% | 32.45% | 1.0423x |
| 60 (50.0%) | 49.79% | 0.00% | 46.65% | 1.0394x |
| 80 (66.7%) | 74.98% | 14.89% | 68.02% | 1.0065x |
| 96 (80.0%) | 81.51% | 34.90% | 71.95% | 1.0056x |
| 108 (90.0%) | 87.64% | 55.29% | 74.65% | 1.0055x |
| 117 (97.5%) | 94.27% | 78.64% | 76.40% | 1.0055x |
| 120 (100.0%) | 100.00% | 100.00% | 76.99% | -- |

## Interpretation

The certificate is conservative but sound on this recorded stress case: it leaves some agreeing nodes uncertified while producing no recorded false certificate or bound violation. The Galerkin trajectory error is close to the universal rank-constrained lower bound on the tested truncations. These statements concern this synthetic stress construction only.

## Reproduce derivatives

```bash
python src/make_stress_report.py
```

Regenerating the underlying stress JSON is substantially heavier:

```bash
python src/run_scale_stress.py --n 169343 --classes 40 --signal 1.2 --noise 0.8 --within-offsets 2 --cross-edges 2 --ranks 40 60 80 96 108 117 120 --output results/stress_ogbn_arxiv_scale_realistic.json
```

The historical command record contains absolute paths from its original runtime; it is retained only as provenance and is not the recommended command.
