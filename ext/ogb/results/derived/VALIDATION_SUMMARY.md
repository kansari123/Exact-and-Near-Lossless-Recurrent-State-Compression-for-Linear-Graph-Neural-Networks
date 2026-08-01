# OGB validation summary

The canonical ogbn-arxiv and ogbn-products records provide the
sources for the paper's reported OGB exactness, accuracy, truncation, and
certificate results. Earlier scale records are used only for the
teleport-family experiment.

## Current status

- Both runs are non-synthetic and use the standard OGB splits and evaluator.
- Both classifier optimizations stopped at the 300-iteration cap; reported
  curves concern the returned fixed weights, not certified optimizer optima.
- At selected numerical rank, prediction agreement is 100%, but strict
  theorem-bound flags are false and those rows are excluded because the
  singular tail and residual are both at the floating-point floor.
- Every truncated row used for theorem-bound claims passes the strict stored-value checks.
- No false class-preservation certificate occurs in either sweep.
- Active run ZIPs are complete reconstructed packages; original uploads are
  preserved under `archive/incomplete_raw_packages/`.

## Selected results

| Dataset | Numerical order | Exact max logit error | ~80% tested order | Accuracy change | Certified nodes |
|---|---:|---:|---:|---:|---:|
| ogbn-arxiv | 117 | 2.230e-11 | 94 | -0.3415 pp | 86.9153% |
| ogbn-products | 126 | 1.055e-09 | 101 | -0.0420 pp | 95.8586% |

Machine-readable details are in `ogb_validation_report.json`; the regenerated
rank sweeps and paper summary are in this directory.
