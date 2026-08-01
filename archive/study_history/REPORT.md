# GNN-MOR v0.1: moment-matched input-output reduction of linear GNNs

Registered experiment, 2026-07-28. Registration frozen at 21:06 UTC before any
computation; two labeled amendments (AMENDMENT-1 pre-computation, AMENDMENT-2
declaring repair round R1). Environment: numpy 2.4.4, scipy 1.17.1, float64,
seed 434343. Datasets: Cora (n=2708, 7 classes) and LastFM Asia (n=7624,
18 classes). Reference model: SGC, K=2. All bars and kill criteria are in
REGISTRATION.md and predate all numbers.

## Headline

- The exactness claim survives contact with data. On both datasets, in both
  rounds, a reduced operator of dimension equal to the numerical rank of the
  K+1 block Krylov space reproduces the trained model's logits at every node
  (worst deviation 3.8e-11) with 100.000% prediction agreement at roughly
  150x compression (2708 -> 18, 7624 -> 51).
- The ladder amortization survives. One 24-block Arnoldi basis serves all six
  teleport rungs of the APPNP resolvent family at worst barred relative error
  1.7e-6 and 100.000% agreement, at 5.2x to 5.6x fewer matrix-vector products
  than conjugate gradients run to equal accuracy per rung. The unbarred
  a=0.05 diagnostic rung also lands at 8.8e-5 or better.
- The compressive regime below the exact rank fails its bars. Energy-optimal
  SVD truncation of the moment space is task-blind, and the discarded
  directions carry class signal. This is the honest negative result of the
  round and the target of the next one.

## Round structure

- Round 0: registered spec as frozen. Cora 8/9 PASS. LastFM 7/9 as scored,
  but the LastFM comparators were degenerate (full SGC 33.2% test, SGC-P32
  2.9% test, below uniform on 18 classes), so its clause outcomes are
  uninformative. The comparator bug is mine: the registered trainer
  (weight decay 1e-4 on the raw design) is scale-fragile, and LastFM's
  propagated training rows have mean absolute entry 1.1e-4, so the ridge
  term choked the fit (|W| ceiling near 3.9 on both models).
- Round R1 (declared in AMENDMENT-2): sole change is a single-scalar
  normalization inside the trainer (design divided by the RMS of its
  training-row entries; weight decay, iterations, tolerances, init
  unchanged). Per-column standardization was tested as a candidate and
  rejected because it repairs LastFM (78.1%) while breaking Cora
  (79.4% -> 65.9%, sparse-feature noise amplification with 140 training
  rows). The scalar repair leaves Cora essentially unchanged
  (79.4% -> 79.5%) and restores LastFM (33.2% -> 74.2%).
- Round 0 artifacts are preserved unmodified (results/*_run.json).

## Clause outcomes, both rounds

Cora:

| Clause | Round 0 | Round R1 |
|---|---|---|
| C-H1a max abs dev <= 1e-8 | PASS 2.1e-14 | PASS 6.6e-12 |
| C-H1b agreement = 100% | PASS 100.000% | PASS 100.000% |
| C-H1c compression >= 100x | PASS 150.4x (r=18) | PASS 150.4x (r=18) |
| C-H2a acc(r*=16) >= full - 1pp | PASS 79.60 vs 79.40 | PASS 79.00 vs 79.50 |
| C-H2b Krylov <= control/10 | PASS 4.8e-2 vs 1.0 | PASS 6.5e-2 vs 1.0 |
| C-H2b-exact design dev <= 1e-8 | PASS 1.3e-15 | PASS 1.3e-15 |
| C-H2b-64 acc(r=64) >= P32 - 1pp | FAIL 73.70 vs 75.00 | FAIL 65.50 vs 69.70 |
| C-H3a relF <= 1e-3, agree >= 99.5% | PASS 1.5e-6, 100% | PASS 1.7e-6, 100% |
| C-H3b matvecs <= CG/3 | PASS 168 vs 903 | PASS 168 vs 868 |

LastFM Asia:

| Clause | Round 0 (degenerate comparators) | Round R1 |
|---|---|---|
| C-H1a | PASS 4.3e-15 | PASS 3.8e-11 |
| C-H1b | PASS 100.000% | PASS 100.000% |
| C-H1c | PASS 149.5x (r=51) | PASS 149.5x (r=51) |
| C-H2a acc(r*=32) >= full - 1pp | FAIL 29.82 vs 33.23 | FAIL 71.96 vs 74.19 |
| C-H2b Krylov <= control/10 | PASS 8.2e-2 vs 1.0 | FAIL 1.7e-1 vs 1.0 (5.9x) |
| C-H2b-exact | PASS 1.7e-15 | PASS 1.7e-15 |
| C-H2b-64 | PASS 2.45 vs 2.91 (uninformative) | FAIL 41.70 vs 48.68 |
| C-H3a | PASS 9.9e-8, 100% | PASS 1.3e-7, 100% |
| C-H3b | PASS 432 vs 2480 | PASS 432 vs 2398 |

Tally: Cora 8/9 both rounds. LastFM R1 6/9. Every H1, H2b-exact, H3 clause
passes on every dataset in every round.

## Mechanisms for the failures

- C-H2b-64 (Cora, both rounds; LastFM R1): the truncation criterion keeps the
  top singular directions of the block matrix [X_p | A X_p | A^2 X_p]. That
  is energy-optimal reconstruction of the moment space, not
  prediction-optimal selection. The clause fails under two different trainer
  specs with the same sign, so the mechanism is the truncation, not the
  trainer. Fix direction for the next round: output-weighted or label-aware
  port weighting before truncation (two-sided or gradient-weighted
  projections), which is also where CONVMATCH and VNG comparisons belong.
- C-H2a (LastFM, R1): 71.96% at r*=32 against 74.19% full, a 2.23 pp drop
  against a 1 pp bar. The registered r* cuts proportionally deeper on LastFM
  (r*/rank = 32/51 = 63%) than on Cora (16/18 = 89%), so the bar is harder
  there by construction. Reported as registered; the constant is not touched
  this session.
- C-H2b (LastFM, R1): Krylov error at r* is 5.9x below the random-basis
  control against a 10x bar. Same truncation mechanism as above; the healthy
  comparator exposes it, the degenerate round-0 one did not.

## Diagnostics worth keeping

- AMENDMENT-1 is vindicated by the data. On LastFM R1, the two separately
  trained full-rank models differ by 1.56 in max logit deviation and agree on
  99.93% of nodes, while their design matrices agree to 1.7e-15. The
  moment object is exact; L-BFGS paths in the separable regime are not. The
  barred clause correctly tests the former.
- Absolute accuracies are unbarred and below tuned literature values
  (Cora SGC is typically near 81%; this fixed a priori spec gives 79.5%).
  All bars are internal and relative by design.

## Deviations

- The LastFM mirror named in the registration (benedekrozemberczki/datasets)
  does not contain the files; they were fetched from the same author's
  FEATHER repository tarball instead. Shape gates passed (n=7624, d=7842,
  18 classes).
- numpy 2.4 emits a cosmetic VisibleDeprecationWarning when unpickling the
  Planetoid files; loader output is shape-gated and unaffected.
- H2b "PCA-32" is uncentered truncated SVD (scipy svds, seeded v0), as
  implemented; stated here for precision.

## Verification

- Automated gate script (src/gates.py) evaluated every clause for both
  rounds; outputs reproduced in this report.
- Determinism: full R1 rerun compared field-by-field excluding wall time;
  identical on both datasets (results/*_r1check.json preserved as evidence).
- Both figures rendered and visually inspected in-session.
- CG equal-accuracy targets were reached on every barred rung (no cap hits),
  so the H3 cost comparison is at genuinely equal accuracy.
- Not verified this session: behavior on nonlinear GNNs, graphs beyond these
  two, and any head-to-head against external reduction baselines.

## Limitations

- Linear models only (SGC, APPNP propagation). The exactness theorem does not
  extend to nonlinear message passing; that boundary is the point of the
  theorem, and the nonlinear case is untested here.
- Two small graphs, one seed, one split each. No external baselines
  (CONVMATCH, VNG, coarsening) this round.
- The compressive regime as registered (task-blind truncation) failed its
  bars and should be treated as an open problem, not a capability.

## Files

- REGISTRATION.md: frozen bars, kill criteria, two labeled amendments.
- src/: data.py, core.py, run_all.py, gates.py, figures.py.
- results/: cora_run.json, lastfm_run.json (round 0), cora_r1.json,
  lastfm_r1.json (R1), *_r1check.json (determinism evidence).
- figures/: fig1_acc_vs_r.png, fig2_ladder.png (R1).
- Data fetch for reproduction: Planetoid Cora files from the
  kimiyoung/planetoid repository; LastFM Asia CSV/JSON from the
  benedekrozemberczki/FEATHER repository tarball.
