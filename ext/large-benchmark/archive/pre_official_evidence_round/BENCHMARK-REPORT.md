# Large-Benchmark Test of the GNN-MOR Extensions

## Bottom line

**The extension passes the tests that can be executed locally, and the supplied OGB results are consistent with the main application claim. The strongest new empirical result is that the truncated Galerkin model ran very close to the universal rank-m error lower bound, while the nodewise certificate never falsely certified a disagreement.**

There are three distinct evidence levels below. They must not be conflated.

1. **Fresh algebraic unit tests:** rerun in this session; all passed.
2. **Actual OGB benchmark evidence:** audited from the supplied result JSONs; the original GPU jobs were not rerun in this session.
3. **Fresh large-scale certificate test:** rerun in this session at the exact node/class scale of ogbn-arxiv, but on a deterministic synthetic homophilic graph because the official OGB archive was unavailable in this runtime.

## 1. Fresh theorem checks

- Nonsymmetric exactness error: `7.99e-15`.
- Generic tightness construction reached the full `(K+1)C` rank.
- Quasi-optimal, polynomial, and final-moment bounds all passed.
- Elementwise certificate had zero bound violations and no false certifications.
- Time-varying and fixed-port extensions passed.

## 2. Actual OGB results from the supplied handoff

### ogbn-arxiv

- Nodes/classes: 169,343 / 40.
- Recorded numerical snapshot rank: **117 / 120** (97.5% of the class-width ceiling).
- Rank-117 reproduction: max logit deviation `1.880e-11` and 100.000% argmax agreement.
- The 80% rank point (`r=94`) loses only 0.333 percentage points of test accuracy, with test relative Frobenius error 0.03591.
- Dense basis storage is 75.7 MiB in float32, versus 25.8 MiB for frozen logits.

### ogbn-products

- Nodes/classes: 2,449,029 / 47.
- Recorded numerical snapshot rank: **126 / 141** (89.4% of the class-width ceiling).
- Rank-126 reproduction: max logit deviation `6.257e-10` and 100.000% argmax agreement.
- The 80% rank point (`r=101`) loses only 0.042 percentage points of test accuracy, with test relative Frobenius error 0.02048.
- Dense basis storage is 1177.2 MiB in float32, versus 439.1 MiB for frozen logits.

### Exact-minimality nuance

The theorem says that the **algebraic** snapshot rank is the minimum exact shared realization order. The supplied OGB files saved only a tolerance-defined rank, not the singular values. Therefore, ranks 117 and 126 are demonstrated numerically exact orders, but strict algebraic minimality at precisely those values is not yet established. Saving the spectrum in the rerun resolves this.

## 3. Fresh 169,343-node certificate stress test

- Nodes/classes/depth: 169,343 / 40 / K=2.
- Full-model synthetic-task accuracy: 76.994%.
- Snapshot rank: 120 / 120; smallest-to-largest singular-value ratio `0.0865`, so this case is genuinely full rank rather than tolerance-truncated.
- Fresh CPU wall time: 11.70 s; peak resident memory: 1420.1 MiB.
- Every singular-tail lower-bound and quasi-optimality test passed.
- Maximum elementwise certificate-bound violation across every tested rank: `0` to reported precision.
- Certificate precision was 100% at every rank with at least one certified node.

| retained rank | full-model agreement | certified coverage | synthetic accuracy | aggregate error / universal lower bound |
|---:|---:|---:|---:|---:|
| 40 (33.3%) | 37.35% | 0.00% | 32.45% | 1.0423x |
| 60 (50.0%) | 49.79% | 0.00% | 46.65% | 1.0394x |
| 80 (66.7%) | 74.98% | 14.89% | 68.02% | 1.0065x |
| 96 (80.0%) | 81.51% | 34.90% | 71.95% | 1.0056x |
| 108 (90.0%) | 87.64% | 55.29% | 74.65% | 1.0055x |
| 117 (97.5%) | 94.27% | 78.64% | 76.40% | 1.0055x |
| 120 (100.0%) | 100.00% | 100.00% | 76.99% | — |

### What this means

- The lower bound is useful, not decorative. At ranks 80 through 117, the realized aggregate error was only about **1.006×** the best error any rank-m representation could possibly attain.
- The certificate is mathematically sound but conservative. At rank 117 it certified 78.64% of all nodes while empirical agreement was 94.27%. It refused to certify many correct predictions, but it did not certify any wrong agreement.
- Exact rank 120 recovered the entire trajectory to roughly `1e-14` relative error and certified every node.

## Verdict

**Supported now:**
- Post-training class-width reduction scales to OGB-sized node counts.
- The supplied actual OGB runs show near-machine exact reproduction and strong 80%-rank accuracy retention.
- The new approximation lower bound, quasi-optimality result, and nodewise certificate work at 169,343-node scale.
- On the fresh stress case, Galerkin truncation is nearly information-theoretically optimal in aggregate moment error.

**Not yet supported:**
- A claimed certificate-coverage percentage on the official ogbn-arxiv or ogbn-products data.
- Strict exact minimality at the package's tolerance-defined ranks 117 and 126.
- A storage advantage for one frozen model over simply storing logits.
- A full ogbn-products certificate run in this 6 GiB CPU environment.

## Decisive official rerun

Use `src/run_ogb_certified.py`. It saves the singular spectrum, universal lower bound, realized error/lower-bound ratio, test accuracy, full-model agreement, certificate coverage, certificate precision, storage, runtime, and peak GPU memory for every retained rank. The supplied script has passed its local smoke test.

