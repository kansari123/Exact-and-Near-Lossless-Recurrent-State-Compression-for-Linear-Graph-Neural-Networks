# Exact and Near-Lossless Recurrent-State Compression for Linear Graph Neural Networks

This is the **v0.28 publication release** of GNN-MOR. It preserves the
validated mathematics and benchmark measurements while presenting the
compression and comparison results in publication-ready language. It also
retains the code, numerical-reporting, reproducibility, and packaging fixes
introduced in the preceding cleanup.

Canonical manuscript files:

- `paper/gnn_mor_exact.pdf`
- `paper/gnn_mor_exact.tex`
- `paper/gnn_mor_exact_v0_28.pdf`
- `paper/gnn_mor_exact_v0_28.tex`
- `paper/gnn_mor_abstract_arxiv.txt`

## Central result

For a fixed trained linear GNN, let `Z0 = XW` be the post-training class-score
block and let `S_K = [Z0, A Z0, ..., A^K Z0]`. Projection onto `range(S_K)`
exactly reproduces the complete score trajectory through depth `K`. Its rank is
the minimum order among linear finite-horizon realizations with one transition
shared across class channels. For a **bias-free linear softmax classifier with
a strictly positive L2 penalty**, the order is at most `(K+1)(C-1)`.

The theorem is an exact-algebraic statement about the complete trajectory. The
experimental ranks are tolerance-defined numerical ranks.

## Empirical findings and precise scope

- Exact recurrent states use 18 of 2,708 dimensions on Cora (150.4-fold
  reduction), 51 of 7,624 on LastFM (149.5-fold), 6 of 19,717 on Pubmed
  (3,286.2-fold), 117 of 169,343 on ogbn-arxiv (1,447.4-fold), and 126 of
  2,449,029 on ogbn-products (19,436.7-fold). These are recurrent-state
  reductions, not graph-storage ratios.
- The recorded ogbn-arxiv and ogbn-products experiments provide the reported
  OGB exactness, accuracy, truncation, and certificate values. Both classifier
  optimizations stopped at the 300-iteration cap.
- At the specific tested cuts nearest 80% of numerical order, OGB test accuracy
  changes by 0.34 and 0.04 percentage points and the certificate covers 86.92%
  and 95.86% of nodes. This does not establish a universal 80% rule.
- In discrete dimension sweeps, the full-model accuracies are 79.5%, 74.19%,
  and 77.9% on Cora, LastFM, and Pubmed. GNN-MOR first enters the one-point band
  at dimensions 15, 41, and 5 with 78.6%, 73.46%, and 77.7% accuracy. VNG's
  best tested gaps are 2.7, 0.56, and 1.1 percentage points and it enters the
  band only on LastFM, first at dimension 102. Feature k-means' best gaps are
  2.8, 18.48, and 1.2 points; random partitioning's are 47.6, 52.82, and 37.2;
  edge contraction's are 44.5, 51.48, and 32.4. These are sampled-grid
  observations, not proofs of minimum required dimension.
- Dimensions are genuinely equal across methods only through GNN-MOR's exact
  order. Above that order, GNN-MOR's historical implementation saturates while
  the alternatives continue to use larger requested budgets; those cells are
  not described as matched-dimension comparisons.
- Six teleport values were evaluated, but the archived serial-CG work ratio and
  approximation summary consistently use the five values with `alpha >= 0.1`.

## Numerical-bound reporting

The canonical OGB JSONs distinguish strict stored-value checks from the
roundoff-aware checks used in the original execution. At full tolerance-defined
rank, the singular tail and residual are both at the floating-point floor, so
strict flags are false and those rows are excluded from error-to-bound
validation. All truncated rows used for theorem-bound claims pass the strict
stored-value inequalities. This is a numerical reporting correction, not a
failure of the exact-arithmetic theorem.

## Code and packaging fixes

- `block_arnoldi` now uses order-invariant SVD rank detection. A regression test
  covers the case where an early dependent column previously hid a later
  independent column.
- Publication figures load values from canonical result records instead of
  embedding benchmark numbers in plotting code.
- The incomplete uploaded ogbn-arxiv ZIP is preserved under
  `ext/ogb/archive/incomplete_raw_packages/`. The active OGB run ZIPs are
  complete reconstructed packages with all advertised records, spectra,
  tables, figures, provenance, and checksums.
- Original software is released under the MIT License. Third-party datasets
  retain their original terms; see `LICENSE` and `NOTICE.md`.

## Validate the release

```bash
python -m pip install -r requirements.txt
./VERIFY_RELEASE.sh
```

The root command runs the regression suite and verifies every checksum
manifest. To regenerate all deterministic reports, run `./REBUILD_ARTIFACTS.sh`
first. The supplementary commands below additionally rerun their full
mathematical checks and can be executed independently:

```bash
./ext/minimality/VERIFY_EXTENSION.sh
./ext/large-benchmark/VERIFY_EXTENSION.sh
./ext/ogb/VERIFY_EXTENSION.sh
```

## Reproduce CPU experiments

Public datasets are not silently downloaded. First run:

```bash
python src/download_data.py
```

Then use:

```bash
python src/run_all.py rerun
python src/run_scale.py rerun
python src/h2h.py cora rerun
python src/h2h.py lastfm rerun
python src/h2h.py pubmed rerun
```

Corrected ConvMatch-lite is opt-in and has no claimed real-graph benchmark
number in the paper.

## Directory map

- `paper/`: canonical v0.28 paper, abstract, and generated figures.
- `src/`: portable experiments, accounting, result builders, and figure code.
- `tests/`: mathematical, regression, provenance, and release-integrity tests.
- `results/`: CPU records, teleport-only OGB scale records, and v0.28 summaries.
- `ext/ogb/`: canonical OGB records and complete run packages.
- `ext/minimality/`, `ext/large-benchmark/`: companion evidence packages.
- `archive/`: superseded material retained only for provenance.
