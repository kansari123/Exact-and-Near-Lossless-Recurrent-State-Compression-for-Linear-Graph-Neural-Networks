# REGISTRATION: GNN-MOR v0.1
## Moment-matched input-output reduction of linear GNNs

Frozen: 2026-07-28 21:06 UTC, before any computation.
Environment: numpy 2.4.4, scipy 1.17.1, float64 throughout. Seed: 434343.

## Scope

Classical test of two claims from the MOR-to-GNN mapping:

1. Train-then-reduce exactness (H1): the logits of a trained K-layer linear GNN
   (SGC) live in the block Krylov space K_{K+1}(A_hat, XW). A reduced operator
   built by orthogonal projection onto that space reproduces the full model's
   output at every node, at a compression of two orders of magnitude.
2. Compressive regime (H2, H2b): truncating below the exact rank trades
   accuracy for size gracefully, and beats a random-subspace control.
3. Ladder amortization (H3): one block-Krylov reduced model of the propagation
   operator serves the entire APPNP teleport ladder (resolvent family), at a
   fraction of the matrix-vector cost of solving each rung separately.

Nonlinear GNNs are out of scope for this round. No comparison against
CONVMATCH / VNG / coarsening baselines this round (future work); the only
comparisons are internal controls registered below.

## Datasets and splits

- Cora (primary): Planetoid files from the kimiyoung/planetoid GitHub repo.
  Standard split: 140 train / 500 val / 1000 test (test.index order restored).
  Expected shape gates: n=2708, d=1433, classes=7. Features row-normalized.
- LastFM Asia (replication arm): from the benedekrozemberczki/datasets GitHub
  mirror. Arm is ACTIVE only if the fetch succeeds; a fetch failure is
  disclosed, not silently dropped. Split: 20 per class train, 500 val, rest
  test, stratified, seed 434343. Features row-normalized. Expected n=7624,
  18 classes.
- A_hat = D^{-1/2} (A + I) D^{-1/2}, symmetric, undirected, deduplicated.

## Reference models (fixed a priori, absolute accuracy UNBARRED)

- SGC: logits = A_hat^K X W, K=2. W trained by L-BFGS (maxiter 300) on
  softmax cross-entropy + weight decay 1e-4, zero init. Validation set is not
  used for tuning (nothing is tuned); val accuracy reported as context only.
- SGC-P32 (comparator for H2b only): same, on PCA-32 features
  (scipy.sparse.linalg.svds, k=32, seeded v0). The H2b bar is against
  SGC-P32, not full SGC, to isolate reduction error from feature compression.
- Z0 := X W (n x C block). All reductions act on this trained block.

## Method spec

- Block Krylov space: K_q(A_hat, Z0) = span{Z0, A_hat Z0, ..., A_hat^{q-1} Z0}.
- H1 basis: SVD of the explicitly formed block matrix [Z0 | A_hat Z0 | A_hat^2 Z0]
  (q = K+1 = 3), numerical rank at relative tolerance 1e-10. V = top-rank left
  singular vectors. Reduced model: A_r = V^T A_hat V, Z_r = V^T Z0,
  reduced logits = V A_r^K Z_r.
- H2 truncation: V_r = top-r left singular vectors of the same q=3 block matrix.
  Sweeps: Cora r in {4, 8, 12, 16, full rank}; LastFM r in {8, 16, 24, 32,
  full rank}. Starred size r* = 16 (Cora), 32 (LastFM).
- H2 control: random orthonormal basis (Gaussian, QR), same r*, same seed
  stream, same reduced pipeline.
- H2b (reduce-then-train): basis from K_3(A_hat, X_p32) with the p=32 PCA
  features (block width 32, q=3, so dim <= 96). Truncation sweep r in
  {16, 32, 64, full rank}. Train W_r on the reduced system (predictions
  e_i^T V_r A_r^K X_r W_r), same optimizer spec.
- H3: block Arnoldi with full reorthogonalization (CGS2), q=24 blocks on
  K_24(A_hat, Z0), within-block deflation at relative 1e-10, effective q
  recorded. Resolvent family y(a) = a (I - (1-a) A_hat)^{-1} Z0 for teleport
  ladder a in {0.05, 0.1, 0.15, 0.2, 0.3, 0.5}. Reference: sparse LU direct
  solve per rung. Reduced: a V (I - (1-a) A_r)^{-1} V^T Z0.
- H3 cost accounting: reduced cost = q_eff x C single-vector matvecs (basis
  build; small dense solves excluded and disclosed as such). Classical
  comparator: CG per rung per column on the SPD system, stopped at the first
  iteration whose TRUE relative l2 error (against the direct solve) is <= the
  reduced model's relative Frobenius error on that rung; matvecs = iterations,
  summed over barred rungs and all C columns.

## Clauses (bars frozen; all reported PASS/FAIL at equal prominence)

- C-H1a: max abs deviation, reduced vs full logits, over ALL nodes <= 1e-8.
  KILL if > 1e-6 (theory or implementation wrong).
- C-H1b: argmax prediction agreement over all nodes = 100.000%.
- C-H1c: compression n / rank >= 100x.
- C-H2a: test accuracy at r* >= full-SGC test accuracy minus 1.0 pp.
- C-H2b: Krylov relative Frobenius logit error at test ports at r* <= 1/10 of
  the random-control error at r*. FLOOR: comparison VOID if control error
  < 1e-2 (nothing to beat).
- C-H2b-exact: reduce-then-train at full rank agrees with SGC-P32: max abs
  logit deviation <= 1e-8 and 100.000% argmax agreement (all nodes).
- C-H2b-64: reduce-then-train test accuracy at r=64 >= SGC-P32 test accuracy
  minus 1.0 pp.
- C-H3a: max over barred rungs (a >= 0.1) of relative Frobenius propagation
  error <= 1e-3, AND per-rung argmax agreement (all nodes) >= 99.5%.
  a = 0.05 is a DIAGNOSTIC rung: reported, unbarred.
  KILL if any barred rung agreement < 98%.
- C-H3b: reduced matvec total <= 1/3 of the CG equal-accuracy matvec total
  over barred rungs.

## Hygiene

- No within-session retuning of any registered constant. Failures reported
  with mechanisms at equal prominence. Bugs owned by name. Any repair is a
  declared, labeled round with the failed round preserved. Any deviation from
  this document is listed in REPORT under Deviations.
- Verification plan: (a) automated gate script evaluating every clause from
  the results JSONs; (b) full determinism rerun, JSON compare excluding
  wall-time fields; (c) figures generated and visually inspected in-session
  if the image channel works, else flagged as not inspected.
- LastFM arm uses identical clauses with its own full-SGC / SGC-P32
  comparators and its own r*.

## AMENDMENT-1 (2026-07-28 21:09 UTC, pre-computation, labeled)

Reason: C-H2b-exact as originally worded compares two separately trained
L-BFGS models, which conflates optimizer convergence noise with the
moment-matching claim. The exactness claim is about the moment object (the
design matrix), not the optimizer. Amended BEFORE any numbers were computed:

- C-H2b-exact (amended): max abs deviation between the full-rank reduced
  design V A_r^K X_r and the direct design A_hat^K X_p32, over all entries,
  <= 1e-8. KILL if > 1e-6.
- The two-trained-model logit comparison originally in this clause is kept as
  an UNBARRED diagnostic. Full optimizer spec disclosed: L-BFGS maxiter 300,
  ftol 1e-15, gtol 1e-10, zero init.

No other clause touched. No numbers existed at amendment time.

## AMENDMENT-2: DECLARED REPAIR ROUND R1 (2026-07-28 21:14 UTC, post round 0)

Round 0 ran to completion and is PRESERVED (results/*_run.json). Outcomes:
Cora 8/9 PASS (C-H2b-64 FAIL), LastFM 7/9 (C-H2a FAIL, and C-H2b-64 "PASS"
between two degenerate models, judged uninformative).

Mechanism (owned): the a priori trainer spec is scale-fragile. Weight decay
1e-4 interacts with raw design scale; LastFM's propagated training rows have
mean absolute entry 1.1e-4 (Cora is orders larger), so the ridge term choked
the fit (|W| ceiling ~3.9 on both LastFM models; SGC-P32 at 2.9% test, below
uniform on 18 classes). This is a comparator-adequacy bug in my registered
spec, not a reduction failure. Bug owned by Claude.

Repair candidates tested (disclosed diagnostics, not bar evaluations):
per-column standardization fixes LastFM (78.1%) but breaks Cora
(79.4% -> 65.9%, sparse-feature noise amplification with 140 training rows);
REJECTED. Single-scalar normalization (design divided by the RMS of its
training-row entries) fixes LastFM (74.2%) and leaves Cora essentially
unchanged (79.4% -> 79.5%); ADOPTED.

R1 change, exact and sole: train_softmax divides the design by one scalar,
the RMS of training-row entries. wd, maxiter, tolerances, init unchanged.
All clauses re-evaluated in R1 (results/*_r1.json); both rounds reported at
equal prominence. No bar, sweep, or dataset constant is touched.
