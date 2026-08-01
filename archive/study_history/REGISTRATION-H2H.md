# REGISTRATION: GNN-MOR H2H (head-to-head round)

Frozen: 2026-07-28 23:00 UTC, before any head-to-head computation.
Purpose: the matched-size comparison the paper's Limitations names as
missing: GNN-MOR versus VNG, CONVMATCH-style coarsening, and standard
coarsening baselines. Datasets: Cora, LastFM Asia, Pubmed (in-sandbox;
OGB head-to-head is future notebook work, out of scope here). Spec carried:
R1 trainer, K=2, seed 434343, float64, environment numpy 2.4.4 scipy 1.17.1.

## Matched size

All methods are compared at the same STATE DIMENSION m: for GNN-MOR the
truncated basis dimension, for partition methods the number of supernodes,
for VNG the number of virtual nodes. Per graph, the sweep is the sorted
deduplicated set
  M = { ceil(r0/2), ceil(0.8 r0), r0, 2 r0, ceil(0.01 n), ceil(0.02 n),
        ceil(0.05 n) },
where r0 is the exact Krylov rank measured in prior rounds (18, 51, 6).
Parameter-count context (dense m x m for ours, sparse coarse graphs for
partitions) is reported but the matched variable is m.

## Arena A: serving a trained model (train-then-reduce)

The full SGC (R1 spec) trained on the full graph is fixed. Every method
produces approximate logits for that SAME model; nothing is retrained.
Metrics at test ports: accuracy, argmax agreement with the full model,
relative Frobenius logit error.

- GNN-MOR: V_m = top-m left singular vectors of [Z0 | A_hat Z0 | A_hat^2 Z0],
  logits = V_m (V_m^T A_hat V_m)^K V_m^T Z0.
- VNG (faithful reimplementation from Si et al., ICLR 2023, Algorithm 1):
  compressed set S = all non-test nodes (their training block, adapted to
  the transductive datasets; disclosed). Layer features X_bar = [X, A_hat X]
  restricted to S (SGC has no intermediate nonlinearity; disclosed).
  Weights gamma_j = column sums of A_hat[S,S]. Weighted k-means on X_bar
  with c = m clusters (seeded, scipy kmeans2, minit ++). E per their Eq. 9.
  X_vr = E X_S. A_vr = argmin_H ||H E X_bar - E A_hat[S,S] X_bar||_F via
  their Theorem 1 closed form at full rank k = c (their rank cap is a
  storage optimization; disclosed). Serving per their Eq. 2/3 with the
  zero test-to-stored block convention: with a = A_hat[test,S],
  abar = A_hat[test,test], logits(test) =
  (a Pi) A_vr X_vr W + abar (a Pi) X_vr W + abar^2 X_test W.
- ConvMatch-lite (labeled lite; objective from Dickens et al. Eq. 6):
  greedy edge contraction over ALL nodes minimizing the L1 change of the
  matched one-hop convolution output, evaluated on 32-dim PCA signals for
  tractability (their A-CONVMATCH likewise trades exactness for scale;
  disclosed). Contraction until m supernodes; if edge candidates exhaust,
  merge nearest supernodes by signal distance. CONTINGENCY: if the Pubmed
  contraction exceeds the session compute budget, ConvMatch-lite is run on
  Cora and LastFM only and Pubmed is reported as not run.
- Partition baselines over all nodes: Random (seeded), Kmeans-P (k-means
  on 32-dim PCA of A_hat^2 X, seeded), HEM (iterated heavy-edge matching
  on A_hat weights until m supernodes).
- Partition serving: coarse adjacency by cluster summation plus self loops,
  symmetric normalization, supernode features = gamma-weighted member
  means (same E convention as VNG), logits lifted by membership; metrics
  at test ports against the full model.

## Arena B: reduce-then-train (the coarsening methods' home setting)

One size only, m_B = ceil(0.05 n). Partitions and ConvMatch-lite: train a
fresh softmax (R1 trainer) on the coarse design A_hat_c^K X_c with
supernode labels = majority vote over TRAIN members (supernodes without a
train member excluded from the loss); test nodes take their supernode's
prediction. GNN-MOR entry: the reduce-then-train pipeline from v0.1
(PCA-32 block basis truncated to m_B, trained with the same spec). The
feature-width asymmetry (ours 32-dim, theirs full features) is disclosed
and works against no one uniformly; it is reported, not hidden.

## Clauses

- C-A1 (exactness edge, per graph): at m = r0, GNN-MOR test-port agreement
  = 100.000% and accuracy gap = 0.00 pp; AND every baseline's test-port
  agreement at m = r0 is <= 95%. The second half is a falsifiable
  prediction about the baselines; if any baseline exceeds 95% the clause
  FAILS and is reported as such.
- C-A2 (match ratio, per graph): define m_match(method) = smallest m in M
  reaching test accuracy >= full - 1.0 pp. Bar: m_match(GNN-MOR) <= r0 AND
  for every baseline m_match(baseline) >= 5 x m_match(GNN-MOR) (methods
  that never match within M are assigned m_match = infinity, satisfying
  the ratio). KILL if any baseline's m_match <= 2 x m_match(GNN-MOR).
- C-A3 (VNG's ground, per graph): at m = ceil(0.01 n), GNN-MOR test-port
  logit relF <= VNG's test-port logit relF.
- C-B1 (their arena, parity probe, per graph): GNN-MOR arena-B test
  accuracy at m_B within 2.0 pp of the best baseline's arena-B accuracy.
  A FAIL here is informative, not a program kill, and is expected to be
  possible given the feature-width asymmetry.

## Hygiene

- All constructions above are reimplementations from the cited papers'
  equations, not the authors' code; VNG follows Algorithm 1 with the two
  disclosed adaptations; ConvMatch-lite is labeled lite throughout and is
  not represented as CONVMATCH.
- Seeds 434343 (+offsets per site). Determinism: full arena-A rerun
  compared excluding wall time.
- Failures at equal prominence; no constant retuned after numbers exist;
  repairs only as labeled rounds.

## AMENDMENT-H2H-1 (2026-07-29 00:14 UTC, labeled, before the affected cells)

The scipy kmeans2 '++' initializer specified for VNG's weighted k-means is
computationally infeasible inside this session's per-call limits at large c
on the stacked layer features (measured: the initialization alone exceeds
the call budget at LastFM c=382; Pubmed c=986 would be worse). The
initializer is replaced by an in-house vectorized k-means++ (the standard
algorithm: first center seeded uniform, subsequent centers sampled with
probability proportional to squared distance to the nearest chosen center),
seeded from the registered stream. Same algorithm family, different RNG
draw than scipy's internal implementation. The weighted EM iterations (15)
and every other VNG element are unchanged. For consistency, ALL VNG cells
are computed under this initializer; the partial LastFM cells computed
minutes earlier under the scipy initializer are discarded and recomputed,
before any clause was evaluated. No threshold is touched.
