# AUDIT-ADJUDICATION: external audit of gnn_mor_handoff_full (v0.2-era zip)

2026-07-29. The audit was run against the v0.2-era package; the paper has
since moved through v0.3 (claim calibration), v0.4 (minimality), v0.5
(simplification), v0.6 (benchmark), v0.7 (compression clarity). Each
finding below is adjudicated against the CURRENT release with in-session
verification where possible. Dispositions: UPHELD (fixed in v0.8),
UPHELD-QUEUED (paper text corrected now, experiment redo queued),
ALREADY-FIXED (resolved in v0.3-v0.7), NOT-VERIFIED-HERE (accepted on the
audit's specific evidence, flagged as such).

## Critical findings

1. Fixed-block exactness presented as full model compression: MOSTLY
   ALREADY-FIXED (v0.3 removed "entire input-output behavior", added the
   realization remark and boundary; v0.5-v0.7 carry it). UPHELD residue:
   the title still read broad; retitled in v0.8 to "Exact Fixed-Block
   Krylov Realizations of Trained Linear Graph Filters" (Kamran may veto);
   abstract states the bound at rank(Z0) level and the float64-tolerance
   qualifier.
2. Cached logits beat the stand-in for single-output replay: ALREADY-FIXED
   in substance (v0.6 storage numbers, v0.7 bytes paragraph). UPHELD
   residue: the compression paragraph now also prices cached moments and
   names repeated filter/resolvent queries as the intended use.
3. Ladder comparator is serial per-value CG, not multi-shift: UPHELD-
   QUEUED. Verified in code. The paper now scopes the claim to "versus one
   CG solve per value and column", discloses that multi-shift and shifted
   block solvers are the natural stronger baselines and were not run, and
   the redo is queued.
4. VNG evaluated under its block-triangular convention against the
   symmetric target: UPHELD-QUEUED. Verified in code: the served two-hop
   output omits the test-to-stored-to-test term. Disclosed in the paper as
   a second asymmetry; symmetric-adaptation rerun queued.
5. HEC is not heavy-edge contraction: UPHELD. Verified: A_bin.data set to
   1.0 before the contraction sort, so all weights were equal and the
   order was lexicographic. My implementation error, owned. Relabeled in
   the paper as an unweighted deterministic edge-contraction control;
   weighted rerun queued.

## Major findings

6. Softmax gauge gives (K+1)(C-1): UPHELD, and verified numerically here:
   ||W 1||_inf = 1.5e-10 on Cora, Z0 column sums ~1e-10, rank 18 =
   (K+1)(C-1) exactly; 51, 6, 117 equal the bound on the other three;
   only ogbn-products (126 of 138) sits below it. New Proposition in
   v0.8; the Scope remark's earlier "not structure in the data" reading
   is corrected: four of five shortfalls ARE structural (the head), and
   only products shows data-dependent deficiency.
7. n/r is dimension, not storage: ALREADY-FIXED (v0.6/v0.7).
8. Random ambient control near error one: UPHELD. Verified: 0.9994
   (Cora) and 0.99993 (Pubmed) in the archived JSONs. Reframed as a
   sanity floor; harder controls queued.
9. Arena B trains on all rows: UPHELD. Reframed in the paper as a
   representation comparison, not a training-compression result.
10. Requested m above the block width silently saturates: UPHELD.
    Verified: the basis has 21 columns on Cora. Presented as budgets in
    v0.8; all match sizes lie at or below exact rank and are unaffected.
11. Single seed, causal overreach: PARTIALLY ALREADY-FIXED (v0.5 removed
    "operative variable" and universal-boundary language); v0.8 narrows
    "partitions were never the competition" to the implementations
    tested.

## Definite errors (all verified present, all fixed in v0.8)

12. "Three hundred times inside" the 1e-8 threshold: actual margin is
    10^-8 / 6.3e-10 = 15.9. Fixed to "sixteen times". My arithmetic
    error.
13. Full-depth ladder range 5.2-5.4: actual 5.17-5.55. Superseded by the
    corrected-count ledger (see 14).
14. CG initialization matvec counted (M @ 0): verified in core.py.
    Corrected serial-CG ratios: 4.96, 5.34, 5.04, 5.19, 5.50 (range
    5.0-5.5). The as-executed archived implementation also recomputes AV
    to form the projected operator (verified in code), which the
    registered counter did not include; the audit's recount of that
    executed cost (2.8x to 4.0x) is structure-verified here and cited as
    the audit's figure pending an independent recount. The standard
    Arnoldi recurrence recovers the registered algorithmic count.
15. "33% of basis" reverses retained/removed: the r=64 points retain 67%
    of a 96-column basis. Relabeled throughout.
16. H2H-REPORT "2.7x" minimum: wrong (LastFM is 2.49x); errata appended
    to the report. The current paper carries 2.5x only.
17. m = 1% n: stated as ceil(0.01 n) in the caption.
18. Bibliography: all four verified in the source and fixed (Chen-
    Greenbaum-Musco-Musco SIMAX 44(2) 2023 replacing the wrong
    author/venue; Wang-Li arXiv:2501.02565 title/authors; SGC author
    order Wu, Zhang, Souza; hashemi/gao survey contents un-swapped).

## Robustness, packaging, reproducibility

19. Trainer convergence diagnostics, SVD tolerance sensitivity, pivoted
    QR deflation, orthogonality records, CG guards: UPHELD-QUEUED
    (engineering hardening list in HANDOFF; none changes an archived
    number's meaning, all improve auditability).
20. Checksum self-entry, stale figure entries, missing LIT-CHECK and
    S1-S2-AUDIT: ALREADY-FIXED (v0.3 packaging repair; current manifest
    verifies with the manifest excluded from itself).
21. Hard-coded paths, no lockfile, no tests, no license, unexecuted
    notebook: UPHELD-QUEUED. requirements.txt with pinned versions ships
    in v0.8; portability pass, tests, license choice (Kamran's call), and
    executed-notebook evidence are queued.

## Audit claims not adopted as stated

- "The advertised 5-6x advantage is not established": adopted in
  substance but stated precisely: the measured 5.0-5.5x against serial
  per-value CG IS established by the archive under the corrected counter;
  what is not established is any advantage over amortized multi-shift
  solvers, and the paper now says exactly that.
- Title and rescue-path structure: adopted in spirit; the reframing the
  audit asks for (fixed-source realization plus repeated-query engine)
  matches the v0.5-v0.7 direction and is completed rather than restarted.
