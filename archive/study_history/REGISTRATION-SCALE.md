# REGISTRATION: GNN-MOR v0.1s (scale round)

Frozen: 2026-07-28 21:36 UTC, before any scale-round computation.
Purpose: scale the regimes that PASSED v0.1 (exactness H1, ladder H3, and
the serving story) to larger graphs. The task-blind truncation regime that
FAILED v0.1 is carried as a registered bar to measure its scale trend, with
the v0.1 verdict unchanged: its fix (task-aware projection plus an error
bound) is v0.2 scope, not this round.

## Rungs

- S0 (in-sandbox, executed this session): Pubmed, Planetoid files from the
  kimiyoung/planetoid repo. Expected gates: n=19717, d=500, classes=3,
  split 60 train / 500 val / 1000 test. Sandbox: 1 CPU core, 3 GB RAM,
  float64 numpy/scipy.
- S1 (Colab notebook, executed by Kamran): ogbn-arxiv via the ogb package
  (NodePropPredDataset, numpy interface). Expected n=169343, d=128,
  classes=40, official split. BARRED rung.
- S2 (Colab notebook, optional arm): ogbn-products. Expected n approx 2.4M,
  classes=47. EXPLORATORY, unbarred: all quantities reported, no pass/fail,
  because block-memory constraints force per-rung parameter changes (q=12)
  that cannot be pre-verified here. Deviations from S1 parameters are
  printed by the notebook itself.

## Hardware tiers (stated here and inside the notebook)

- S1 arxiv: any Colab GPU (T4 16 GB sufficient) in float64, minutes; CPU
  only also works with roughly 10 to 20 minutes runtime. High-RAM not
  required.
- S2 products: A100 40 GB with High-RAM runtime recommended; H3 basis uses
  q=12 and float64, approx 11 GB device memory for the basis block plus
  temporaries. Not attempted below this tier.
- Exactness clauses require float64 everywhere (bars are float64-scaled).
  float32 is not permitted for any barred quantity.

## Spec carried from v0.1/R1 (unchanged)

K=2. Trainer: L-BFGS maxiter 300, ftol 1e-15, gtol 1e-10, zero init,
wd 1e-4, single-scalar RMS normalization of the design (R1 spec).
Seed 434343. A_hat symmetric normalized with self loops, deduplicated.
Features row-normalized. Teleport ladder a in {0.05, 0.1, 0.15, 0.2, 0.3,
0.5}; barred rungs a >= 0.1. q_H3 = 24 (S0, S1); q_H3 = 12 (S2, disclosed).
Rank tolerance 1e-10 relative.

## Design change from v0.1, declared

v0.1 fixed r* per dataset ad hoc, cutting to 89% of exact rank on Cora but
63% on LastFM, which made the H2a bar unevenly hard. This round uses a
uniform rule: r* = ceil(0.8 x exact rank). Applied to all rungs. This is a
registration design repair, declared before any scale numbers exist.

## Clauses (S0 and S1; identical bars, per-dataset comparators)

- C-S1a: reduced vs full logits, max abs deviation over all nodes <= 1e-8.
  KILL > 1e-6.
- C-S1b: argmax agreement = 100.000%.
- C-S1c: compression n / rank >= 500x.
- C-S2a: test accuracy at r* = ceil(0.8 x rank) >= full minus 1.0 pp.
  (Scale trend of the known v0.1 failure mode; a FAIL here is expected
  and informative, not a program kill.)
- C-S2b: Krylov relative Frobenius logit error at test ports at r* <= 1/10
  of random-orthonormal control at r*. FLOOR: void if control < 1e-2.
- C-S3a: max over barred rungs of relative Frobenius propagation error
  <= 1e-3 AND per-rung agreement >= 99.5%. KILL if any barred rung < 98%.
  a = 0.05 diagnostic, unbarred.
- C-S3b: reduced matvecs (q_eff x C accounting) <= 1/3 of CG
  equal-accuracy matvecs over barred rungs.
- Reference for S0 resolvent: sparse LU. Reference for S1/S2: float64 CG to
  relative residual 1e-12 (LU fill-in at scale is not assumed); the
  equal-accuracy comparator remains CG to the reduced model's per-rung
  error, exactly as v0.1.

## Hygiene

- No retuning of any constant after numbers exist. Failures reported with
  mechanisms at equal prominence. Repairs are declared labeled rounds.
- S0 verification: gate script, determinism rerun (JSON compare excluding
  wall time), figures inspected if the image channel permits.
- S1/S2 verification is delegated to the notebook: it contains its own gate
  cell and determinism cell and prints a deviations section; GPU sparse
  kernels may be nondeterministic, so the determinism cell REPORTS rather
  than assumes, and a CPU-exact fallback flag is provided.
- The notebook embeds this registration verbatim in a markdown cell and
  instructs that bars are not edited after the first run cell executes.

## AMENDMENT-S1 (2026-07-28 21:38 UTC, pre-S1, labeled)

The v0.1 feature row normalization divides by the row sum, which is
undefined and numerically unstable for signed rows. Pubmed (S0) has
nonnegative bag-of-words features and used the original normalization;
ogbn-arxiv and ogbn-products node features are signed dense embeddings.
For S1 and S2 ONLY, row normalization is skipped and features are used as
provided by OGB. The R1 trainer scalar absorbs global scale. Declared
before any S1 or S2 number exists. No bar is touched.
