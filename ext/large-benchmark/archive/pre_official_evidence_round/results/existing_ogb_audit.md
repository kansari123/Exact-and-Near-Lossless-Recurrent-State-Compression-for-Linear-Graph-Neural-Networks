# Audit of the Existing OGB Runs

These are deterministic calculations from the result JSON files in the supplied handoff. The OGB jobs themselves were executed previously, not rerun in this session.

## ogbn-arxiv

- Nodes/classes: 169,343 / 40.
- Recorded snapshot rank: **117** out of the class-width ceiling 120 (97.5%).
- The rank-117 basis reproduces the recorded model to near-machine precision. Strict algebraic minimality at that exact order is **not yet verified**, because the singular values below the package's 1e-10 cutoff were not saved.
- Recorded exactness: max logit error 1.880e-11; argmax agreement 100.000%.
- Dense exact basis storage: 75.7 MiB in float32 or 151.3 MiB in float64.
- Frozen-logit baseline: 25.8 MiB in float32; the basis is 2.93x larger.
- Full 3-moment table: 77.5 MiB in float32; the basis is 0.976x its size.

| rank | exact-rank fraction | test accuracy | drop from full | test relF |
|---:|---:|---:|---:|---:|
| 29 | 24.8% | 63.949% | 5.107 pp | 0.23265 |
| 58 | 49.6% | 67.280% | 1.776 pp | 0.11692 |
| 94 | 80.3% | 68.722% | 0.333 pp | 0.03591 |
| 117 | 100.0% | 69.055% | 0.000 pp | 0.00000 |

## ogbn-products

- Nodes/classes: 2,449,029 / 47.
- Recorded snapshot rank: **126** out of the class-width ceiling 141 (89.4%).
- The rank-126 basis reproduces the recorded model to near-machine precision. Strict algebraic minimality at that exact order is **not yet verified**, because the singular values below the package's 1e-10 cutoff were not saved.
- Recorded exactness: max logit error 6.257e-10; argmax agreement 100.000%.
- Dense exact basis storage: 1177.2 MiB in float32 or 2354.4 MiB in float64.
- Frozen-logit baseline: 439.1 MiB in float32; the basis is 2.68x larger.
- Full 3-moment table: 1317.3 MiB in float32; the basis is 0.894x its size.

| rank | exact-rank fraction | test accuracy | drop from full | test relF |
|---:|---:|---:|---:|---:|
| 31 | 24.6% | 58.264% | 11.367 pp | 0.31516 |
| 63 | 50.0% | 67.119% | 2.511 pp | 0.11053 |
| 101 | 80.2% | 69.589% | 0.042 pp | 0.02048 |
| 126 | 100.0% | 69.630% | 0.000 pp | 0.00000 |

## Immediate interpretation

- The recorded numerical order is near the generic class-width ceiling on both datasets, so there is little additional numerically exact rank compression beyond replacing feature width by class width.
- The 80% rank truncations preserve test accuracy closely in the recorded runs, but the new singular-tail lower bound and nodewise certificates cannot be reconstructed from these JSONs because singular values, bases, and logits were not saved.
- The reported `n/r` number is a state-dimension ratio, not an end-to-end storage ratio. A frozen-logit table is smaller than the dense basis for one fixed model.
