# Audit of independent OGB GNN-MOR runs

## Bottom line

Both uploaded result files are completed non-synthetic OGB runs (`synthetic_data_used=false`), with the expected benchmark dimensions and agreement between the manually computed accuracy and the OGB evaluator. The core result survives on real large benchmarks:

- At the tolerance-defined rank, the two-hop SGC output is reproduced to about 1e-13 relative Frobenius error with 100% final prediction agreement.
- At roughly 80% of numerical rank, test accuracy falls by only 0.3415 percentage points on ogbn-arxiv and 0.0420 percentage points on ogbn-products.
- The prediction-preservation certificate produced zero false certificates at every tested rank.
- Away from the numerical-zero floor, aggregate Galerkin error is only about 1.013x to 1.025x the universal rank-m lower bound.

## Key results

| Dataset | Nodes | Full test accuracy | Numerical rank | ~80% rank: accuracy | Accuracy delta | Agreement | Certified coverage | Test-split coverage | Error/lower bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ogbn-arxiv | 169,343 | 69.0883% | 117/120 | r=94: 68.7468% | -0.3415 pp | 97.2387% | 86.9153% | 87.7024% | 1.0200x |
| ogbn-products | 2,449,029 | 69.6305% | 126/141 | r=101: 69.5885% | -0.0420 pp | 99.1355% | 95.8586% | 95.5931% | 1.0192x |

At roughly 90% rank:

| Dataset | Rank | Test accuracy | Accuracy delta | Agreement | Certified coverage | Test-split coverage |
|---|---:|---:|---:|---:|---:|---:|
| ogbn-arxiv | 106 | 69.0348% | -0.0535 pp | 98.9064% | 95.0461% | 95.5085% |
| ogbn-products | 114 | 69.6270% | -0.0035 pp | 99.9461% | 99.6936% | 99.6725% |

## Exact numerical-rank checks

| Dataset | Maximum final-logit error | Relative Frobenius error | Final prediction agreement | Certified coverage | False certificates |
|---|---:|---:|---:|---:|---:|
| ogbn-arxiv | 2.230e-11 | 1.336e-13 | 100.000000% | 100.000000% | 0 |
| ogbn-products | 1.055e-09 | 1.702e-13 | 100.000000% | 99.970601% | 0 |

The retained/discarded singular-value gaps are approximately 4.90e+11 on arxiv and 2.44e+11 on Products. This is overwhelming numerical evidence for ranks 117 and 126, although floating-point computation alone is not a formal proof of algebraic rank.

## Important interpretation

The certificate guarantees that the reduced model agrees with the full SGC model. It does not guarantee that either model is correct relative to the ground-truth label.

The strongest empirical claim is therefore:

> A heavily truncated realization can preserve the trained model's predictions on most nodes, and the method can mathematically certify that preservation node by node.

## Problems to fix before using the results in a paper

1. **Do not use the optimality ratio at the tolerance-defined full rank.** The singular tail is at the numerical-zero floor, while floating-point reconstruction error remains around 1e-9 to 1e-8 in aggregate. This creates meaningless ratios of 22x and 201x. The optimality plot should omit points whose tail is below a numerical-floor threshold.
2. **The pass flags at the exact numerical rank are misleading.** The raw computed errors exceed the stated theory upper bounds there, but a broad absolute tolerance makes the Boolean fields report `true`. Report the bound only for well-resolved truncated ranks and report a separate numerical exactness residual at full numerical rank.
3. **Both L-BFGS runs hit the 300-iteration limit.** This does not affect the realization theorem for the resulting fixed W, but the paper should rerun with a higher limit or demonstrate that weights, accuracy, rank, and compression curves are stable.
4. **The arxiv ZIP is incomplete.** It contains only `SUMMARY.md` and the final JSON despite claiming to contain spectra, CSVs, checkpoints, and figures. The JSON still contains the complete metrics and singular values, so the missing files can be regenerated.
5. **The Products identity-query argmax agreement is 99.1557% despite a 5.98e-14 relative value error.** This indicates exact or near ties. Claim numerical function-value reproduction, not universal floating-point argmax identity for every polynomial query.
6. **No serving-speed result was measured.** The recorded per-rank time includes graph operations needed to construct certificates. It is not the latency of graph-free reduced inference.
7. **This is not smaller than one frozen output block at useful ranks.** At the ~80% points, the representation is 2.35x and 2.15x the size of one float32 logit matrix. It becomes storage-competitive when replacing roughly three or more separately cached filter outputs, not one fixed output.

## New structural insight exposed by the spectra

For a regularized multinomial softmax classifier, the data loss is invariant to adding the same feature vector to every class-weight column. The minimum-norm solution is therefore class-centered, W 1 = 0. Consequently Z0 1 = 0 and every propagated block A^k Z0 has at most C-1 independent class channels.

This sharpens the generic ceiling from

    (K+1) C

to

    (K+1) rank(Z0) <= (K+1)(C-1).

For ogbn-arxiv with K=2 and C=40, the sharpened ceiling is 3*39=117, exactly the observed numerical rank. The arxiv result therefore appears generically full after removing the redundant common-logit direction. Products has rank 126 below its centered ceiling 3*46=138, revealing an additional 12 dimensions of task-specific dependence.

A cleaner implementation should build the realization in C-1 class-contrast coordinates. That removes known zero directions, improves conditioning, and gives a stronger theorem and tighter headline bound.

## Recommended paper-level headline

> On ogbn-arxiv and ogbn-products, the post-training class-score trajectory admits tolerance-defined realizations of orders 117 and 126. Retaining about 80% of these orders changes test accuracy by only 0.342 and 0.042 percentage points, certifies full-model prediction preservation on 86.9% and 95.9% of all nodes, and achieves aggregate trajectory error within about 2% of the universal rank-constrained lower bound.
