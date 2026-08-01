# SCALE-REPORT: GNN-MOR v0.1s

Scale round per REGISTRATION-SCALE.md (frozen 21:36 UTC, AMENDMENT-S1 at
21:38 UTC, both before their respective numbers). Purpose: scale the
regimes that passed v0.1 to larger graphs; carry the known truncation
weakness as a measured trend.

## S0: Pubmed, executed and verified in-sandbox

n=19717, d=500, 3 classes, split 60/500/1000. Full SGC (fixed a priori
spec, unbarred): 77.90% test, 77.00% val. Determinism: full rerun
identical excluding wall time.

| Clause | Result | Value |
|---|---|---|
| C-S1a dev <= 1e-8 | PASS | 8.669e-12 |
| C-S1b agreement 100% | PASS | 100.000% |
| C-S1c compression >= 500x | PASS | 3286x (rank 6) |
| C-S2a acc(r*=5) >= full - 1pp | PASS | 77.70% vs 77.90% |
| C-S2b relF <= control/10 | FAIL | 1.173e-1 vs 9.999e-1 (8.5x) |
| C-S3a ladder relF <= 1e-3, agree >= 99.5% | PASS | 2.664e-6, 100.000% |
| C-S3b matvecs <= CG/3 | PASS | 72 vs 378 (5.25x) |

Failure mechanism (C-S2b): the rank-6 moment space loses 12% of logit
energy when one dimension is cut, but with 3 classes the argmax is robust,
so accuracy drops only 0.2 pp while the logit-error bar misses its 10x
margin at 8.5x. Third dataset, same task-blind truncation weakness, same
sign. The accuracy bar and the logit bar dissociate here; both are
reported.

## Scale trend across verified rungs (v0.1 R1 plus S0)

| Graph | n | Exact rank | Compression | Exactness dev | Ladder worst barred relF | Cost ratio vs CG |
|---|---|---|---|---|---|---|
| Cora | 2708 | 18 | 150x | 6.6e-12 | 1.7e-6 | 5.2x |
| LastFM | 7624 | 51 | 149x | 3.8e-11 | 1.3e-7 | 5.6x |
| Pubmed | 19717 | 6 | 3286x | 8.7e-12 | 2.7e-6 | 5.25x |

The exact regime and the ladder are flat in error across a 7x range of n;
compression scales as n over (K+1)C, exactly as the theory says it should.

## S1 and S2: delegated to the Colab notebook

gnn_mor_scale_colab.ipynb contains: the registration embedded as a frozen
markdown cell, a smoke rung (synthetic, 30 seconds, any runtime) to
validate plumbing before GPU time, the barred ogbn-arxiv rung, the
exploratory ogbn-products rung, its own gate cell, a determinism cell that
reports rather than assumes, figures, and a deviations printout. Hardware
tiers are stated at the top of the notebook: T4 sufficient for arxiv
(float64, 5 to 10 minutes; CPU only 15 to 25 minutes), A100 40 GB with
High-RAM required for products (approx 11 GB basis block, 20 to 40
minutes). float64 is mandatory for all barred quantities.

## Deviations

- load_pubmed added to src/data.py as a new function; no v0.1 code path
  modified (diff disclosed here).
- AMENDMENT-S1: OGB signed embeddings are not row-normalized (the v0.1
  normalization divides by row sums, undefined for signed rows); declared
  before any S1/S2 number exists.
- ogbn rungs cannot be executed in this sandbox (no network route to OGB
  hosting, no torch). The notebook's code cells are mirrored line by line
  from the S0 implementation verified here and every cell passed a syntax
  gate plus nbformat schema validation, but end-to-end notebook execution
  is NOT verified in-session. The smoke rung exists to close that gap
  cheaply on the Colab side before any GPU spend.

## Verification summary

- S0: gate script evaluated all clauses; determinism rerun identical;
  results preserved as results/pubmed_s0.json and pubmed_s0check.json.
- Notebook: nbformat schema VALID, all code cells compile, no em dashes,
  registration embedded verbatim with a no-edit-after-run instruction.
