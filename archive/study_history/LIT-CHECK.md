# LIT-CHECK: GNN-MOR positioning
2026-07-28. Registered check per Conjecture-1 discipline: kill list frozen
before searching, verdicts below, limits stated at the end.

## Kill list (frozen before interpretation)

- K-N1 train-then-reduce port framing: killed by any post-training Krylov or
  moment-based reduction of a trained GNN.
- K-N2 reduced operator freed from graph constraint: killed by any GNN
  compression whose reduced object is already unconstrained.
- K-N3 v0.2 wedge, label-aware closed-form projection: killed by label-aware
  reduction with closed-form construction or guarantees.
- K-N4 heterophily wedge: killed by coarsening already robust under
  heterophily or signed structure.
- Ledger items to pin: multi-damping Krylov (H3 reframe), SR-PPR identity,
  network-system MOR, Kron reduction in ML, rational Krylov f(A)b,
  precomputation-style serving.

## Query log (11 probes, this session)

1. graph coarsening convolution matching (CONVMATCH confirm)
2. VNG serving graph compression (VNG confirm)
3. Krylov subspace GNN spectral filter (AdaptKry, LanczosNet cluster)
4. personalized PageRank multiple damping shifted Krylov (H3 kill)
5. model order reduction GNN moment matching (direct-hit probe)
6. label-aware graph coarsening (K-N3 probe A)
7. graph condensation kernel ridge regression closed form (K-N3 probe B)
8. heterophily coarsening ACE (K-N4)
9. successor representation personalized PageRank (identity pin)
10. rational Krylov GNN inference (depth-side probe)
11. Kron reduction Schur complement GNN (port-side probe)

## Verdicts

### N1, train-then-reduce port framing: STANDS, with mandatory fencing
No occupant found for post-training moment-based reduction of a trained GNN
with output-fidelity guarantees. Direct MOR-GNN probes return classical
circuit MOR, network-system MOR, and the reverse direction (neural nets
assisting MOR). Fencing required: Kron reduction is the classical exact-port
ancestor (Dorfler and Bullo 2012; Shuman et al. multilevel extension) and is
already catalogued in graph-ML reduction surveys, so the claim must be
"moment matching for trained-GNN serving with fidelity guarantees", never
"first port reduction on graphs". VNG (ICLR 2023) is the nearest occupant of
the serving cell (least squares, layer-wise, no multi-moment guarantees) and
is the mandatory head-to-head baseline.

### N2, reduced operator need not be a graph: STANDS, weakly novel
Coarsening and condensation lines both constrain the small object to be a
graph (partition C^T A C, or synthesized adjacency). Structure-free
condensation (SFGC) drops the graph but synthesizes training data rather
than reducing a model. The observation is worth one paragraph, not a pillar.

### N3, label-aware closed-form reduction: ERODED, reframe required
The condensation literature reached closed-form and label-aware:
GC-SNTK (WWW 2024) reformulates condensation as kernel ridge regression
with a closed-form solution; GCGP (2025) does it with Gaussian processes;
KIDD (KDD 2023) is KRR for graph-level distillation; OpenGC combines KRR
with non-parametric convolution. So "label-aware + closed-form" is occupied.
What remains open, and what v0.2 must claim instead: label-aware projection
with a fidelity theorem to a GIVEN trained model. The condensation line has
no model-fidelity guarantees; its closed forms solve the inner training
problem, not the reduction-error problem. The dividing line for the paper:
does the small object come with an exactness or error bound relative to the
deployed model. Ours yes, theirs no.

### N4, heterophily wedge: STANDS, sharpened by fresh prior art
ACE (arXiv 2607.21885, July 2026) confirms empirically and via a mutual
information argument that partition coarsening degrades badly under
heterophily, and remedies it with a learned plug-in (projector plus
auxiliary loss). AH-UGC (2025) hashes a heterophily-aware feature mix, still
partition-based. Segarra group (2025) adapts clusters during training.
All three PATCH the partition mechanism with learning; none change the
mechanism. Open claim for v0.2: a reduction whose fidelity bound is
independent of homophily level by construction (moment matching is
sign-blind). ACE also supplies the baseline table and datasets for the
heterophily arm. "First heterophily-capable reduction" is NOT claimable.

### H3 ladder: OCCUPIED, demoted to supporting demo (prior finding)
Wu, Wang, Jin (SIAM J. Sci. Comput. 2012) solve PageRank with multiple
damping factors by shifted Krylov; a 2018 batch-damping paper proves the
shared-subspace fact outright. Cite both; keep H3 as a demo of transfer,
not a contribution.

### SR-PPR identity: NOW FORMALLY PUBLISHED, cite, do not claim
Millidge, "Equivalence of Personalized PageRank and Successor
Representations" (arXiv 2512.24722, Dec 2025) proves the exact identity
behind the APPNP-as-policy-evaluation observation. With Dayan 1993, this
closes the question. The amortization machinery remains ours; the identity
does not.

## Citation ledger (mandatory, by role)

- Baselines to beat: CONVMATCH (Dickens et al., WWW 2024 companion), VNG
  (Si et al., ICLR 2023), SCAL (Huang et al., KDD 2021).
- Frameworks to fence against: graph condensation survey (arXiv 2401.11720),
  graph reduction survey (arXiv 2402.03358), GC-SNTK, GCGP, KIDD, SFGC.
- Heterophily arm: ACE (arXiv 2607.21885), AH-UGC (arXiv 2505.15842),
  Loukas JMLR 2019 for spectral-guarantee coarsening.
- Krylov-in-GNN architectures (idea-adjacent, not reductions): LanczosNet
  (ICLR 2019), AdaptKry (WWW 2024), ARMA GNNs (Bianchi et al.), CayleyNet,
  Isufi et al. ARMA graph filters (GSP line).
- NLA machinery used, never claimed: block Krylov moment matching (PRIMA
  lineage; Bai 2002 survey), rational Krylov and f(A)b (Guttel; Amsel,
  Chen, Greenbaum, Musco, Musco NeurIPS 2024), shifted systems (Frommer;
  Wu-Wang-Jin 2012), Kron reduction (Dorfler-Bullo 2012).
- Identities: Dayan 1993; Millidge arXiv 2512.24722.
- Serving-adjacent precomputation (cited from training knowledge, not
  re-searched): SGC (ICML 2019), SIGN, PPRGo (KDD 2020), EIGNN/IGNN
  implicit-depth architectures.
- MOR of network dynamical systems (nearest MOR-side neighbor): Cheng and
  Scherpen line; H2 moment matching of linear network systems
  (arXiv 1902.03348).

## Occupancy map

- Occupied: rational filters as architectures; Krylov bases for filter
  training; partition coarsening (task-blind and heterophily-patched);
  label-aware condensation, including closed-form KRR; multi-damping shifted
  Krylov; SR-PPR identity; Kron reduction as a known ML coarsening option.
- Open after this check: post-training moment-matched reduction of a
  trained GNN with exactness at rank and (to be delivered) error bounds
  below rank; label-aware two-sided projection with model-fidelity
  guarantees; fidelity bounds independent of homophily; ladder amortization
  as packaged serving capability (demo, not claim).

## Positioning consequences for the v0.2 registration

- Contribution sentence must be guarantee-anchored: reduction of a deployed
  linear GNN with exact output reproduction at the moment rank and a
  provable error bound under label-aware truncation, evaluated against
  CONVMATCH, VNG, and coarsening at matched size, including heterophilic
  graphs.
- Banned claims: first MOR-GNN connection, first rational filters, first
  Krylov in GNNs, first heterophily-capable reduction, the SR-PPR identity,
  the multi-alpha amortization mechanism.
- v0.2 must include the bound, not just the method: without a truncation
  error bound the wedge against KRR condensation collapses to empirics.

## Not verified in this check

- Search-engine coverage only; no systematic Semantic Scholar or Scopus
  crawl, no citation-graph walk, non-arXiv venues sampled only as ranked.
- The 2026 arXiv firehose means a same-quarter occupant could be missed.
- Precomputation-serving line cited from training knowledge without a fresh
  probe.
- One fetch (ACE full text) was rate-limited; characterization rests on the
  abstract and a search snippet set.
