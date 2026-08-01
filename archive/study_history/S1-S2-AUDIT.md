# AUDIT: S1 (ogbn-arxiv) and S2 (ogbn-products) returned results

2026-07-28. Audit of Kamran-executed notebook rungs against
REGISTRATION-SCALE.md. Gate math re-evaluated programmatically in-session
from the uploaded JSONs; internal consistency checks (r* formula,
compression arithmetic, full-rank exactness echo, matvec bookkeeping,
spec fields) all pass on both files.

## S1: ogbn-arxiv, BARRED rung. Verdict: 7/7 PASS

Tesla T4 (the registered tier), float64, 110 s. Full SGC comparator
69.06% test, consistent with untuned SGC-class results on this benchmark;
comparator healthy.

| Clause | Result | Value |
|---|---|---|
| C-S1a dev <= 1e-8 | PASS | 1.880e-11 |
| C-S1b agreement 100% | PASS | 100.0000% over 169,343 nodes |
| C-S1c compression >= 500x | PASS | 1447x (rank 117) |
| C-S2a acc(r*=94) >= full - 1pp | PASS | 68.72 vs 69.06 (0.33 pp) |
| C-S2b relF <= control/10 | PASS | 3.59e-2 vs 1.00 (27.8x) |
| C-S3a ladder relF <= 1e-3, agree >= 99.5% | PASS | 9.91e-7, 100.000% |
| C-S3b matvecs <= CG/3 | PASS | 960 vs 5181 (5.4x) |

a = 0.05 diagnostic: relF 4.22e-5, agreement 99.995%. No CG caps hit.
First rung on which every clause passes, including both truncation
clauses.

## S2: ogbn-products, EXPLORATORY (unbarred by registration)

A100-SXM4-80GB, float64, 133 s. Informal readout against the S1 bars:
6 of 7 quantities inside, 1 outside.

- Exactness at 2,449,029 nodes: rank 126, deviation 6.26e-10, agreement
  100.0000%, operator compression 19,437x. Largest exact reduction of the
  program.
- Truncation at r* = 101: accuracy drop 0.04 pp, relF 2.05e-2 (48.8x
  better than control). Both inside the S1 bars informally.
- Ladder with q = 12: the a = 0.1 rung sits at relF 1.70e-3, above the
  1e-3 S1 bar; agreement 99.903% is inside. All other barred rungs are
  under (3.6e-4 down to 2.3e-8). This is exactly the q = 12 conditioning
  risk named in the registration when S2 was declared exploratory; the
  unbarred call is vindicated by the data, and the fix is known
  (q = 16 to 20 at about 15 to 18 GB basis memory, feasible on the 80 GB
  card that was actually used).
- Cost 564 vs CG 3335 (5.9x). No caps hit.

## Scale trend, five graphs, 900x range in n

| Graph | n | Rank | Compression | Exact dev | Agreement | Ladder worst barred | Cost ratio |
|---|---|---|---|---|---|---|---|
| Cora | 2,708 | 18 | 150x | 6.6e-12 | 100% | 1.7e-6 | 5.2x |
| LastFM | 7,624 | 51 | 149x | 3.8e-11 | 100% | 1.3e-7 | 5.6x |
| Pubmed | 19,717 | 6 | 3,286x | 8.7e-12 | 100% | 2.7e-6 | 5.25x |
| ogbn-arxiv | 169,343 | 117 | 1,447x | 1.9e-11 | 100% | 9.9e-7 | 5.4x |
| ogbn-products | 2,449,029 | 126 | 19,437x | 6.3e-10 | 100% | 1.7e-3 (q=12) | 5.9x |

- Exactness deviation grows slowly with n and stays two orders under the
  bar at 2.45M nodes. Agreement is 100% everywhere.
- The cost ratio is pinned at 5.2x to 5.9x across the entire range: both
  sides of that ratio (CG iteration counts and q_eff x C) are independent
  of n, so the ratio should be scale-free, and it measures as such.
- Truncation story refined: under the uniform r* = 80% of rank rule, the
  truncation clauses pass on every rung where the rule was applied
  (Pubmed accuracy, arxiv both, products both informally). The v0.1
  LastFM failure was a 63%-of-rank cut, and Pubmed's logit-bar miss was a
  rank-6 quantization edge. Depth of cut, not scale, is the operative
  variable. v0.2's task-aware projection is therefore about extending cut
  depth, not rescuing shallow cuts.

## Flags, stated at equal prominence

- Compression here is OPERATOR dimension (n over rank), not end-to-end
  storage. For all-node readout the basis V must be kept: at products
  that is 2.45M x 126 float64, about 2.5 GB. Serving-storage claims are a
  different quantity and wait for the VNG head-to-head in v0.2. Do not
  quote 19,437x as a memory number.
- The notebook's determinism-cell verdicts are not captured in the JSON
  schema (my design gap). Determinism of these two runs is therefore not
  audited; the cell output would need to be pasted to close it. Schema
  fix queued for the next notebook revision (dump gates and determinism
  into the JSON).
- Environment delta: Colab ran numpy 2.0.2 and torch 2.11 versus the
  sandbox numpy 2.4.4; bars are environment-independent but
  cross-environment bit-determinism is not claimed.
- ogbn-arxiv uses a temporal split and ogbn-products a sales-rank split
  with known train/test distribution shift (train 88.7% vs test 69.6% is
  expected there, not a defect).
