# Release notes: v0.20 publication rewrite

## Purpose

v0.20 replaces the audit-shaped v0.19 manuscript with a publication-oriented
research paper. The corrected mathematics and valid experiment records are
preserved; the scientific setting, gap, contributions, theorem-to-experiment
flow, discussion, and limitations are rewritten from the ground up.

## Manuscript changes

- New title: *Minimal Post-Training Realizations of Linear Graph Neural
  Networks with Certified Truncation*.
- New abstract that opens with the linear-GNN setting and post-training
  representation problem before introducing the method.
- New introduction organized around repeated linear queries, the distinction
  from graph coarsening and condensation, the score-block insight, formal
  contributions, empirical questions, and scope.
- Unified exactness and minimum-order result for channel-shared finite-horizon
  realizations.
- Clear separation between algebraic rank and tolerance-defined numerical
  rank, state-dimension reduction and storage, degree-`K` exactness and deeper
  approximate resolvent reuse, and fixed-model fidelity and inductive serving.
- Certified truncation theory and the official OGB results now appear in a
  direct theorem-to-evidence sequence.
- New discussion section explaining what the result means, when it is useful,
  and how it differs from graph compression.
- Audit history, optimizer status, baseline invalidation, parity checks, and
  accounting details moved to limitations or appendices rather than dominating
  the abstract and introduction.

## Figures and tables

- Added publication figures for exact reconstruction across graph scale,
  official OGB accuracy under truncation, certificate coverage, and corrected
  teleport operator counts.
- Retained the sanitized matched-dimension comparison figure.
- Rebuilt tables around the questions asked in the text rather than release
  bookkeeping.

## Package changes

- Promoted v0.20 source, PDF, and arXiv abstract to the canonical unversioned
  filenames.
- Archived v0.19 manuscript files and v0.19 derived summaries for provenance.
- Versioned canonical derived files as
  `results/h2h_release_v0_20.json` and
  `results/ladder_accounting_v0_20.{json,csv}`.
- Added `src/fig_publication.py` and updated release tests and verification for
  v0.20.
- Updated the README, handoff, extension pointers, and checksum manifests.
- Separated the fast canonical release verifier from the three deterministic
  supplement verifiers so each evidence package can be checked independently.

## Scientific evidence

No replacement benchmark result was fabricated. The underlying valid records
remain the corrected v0.19 evidence:

- selected numerical orders 18, 51, 6, 117, and 126 with 100% original-model
  prediction agreement;
- official OGB 80%-rank accuracy changes of 0.34 and 0.04 percentage points;
- certificate coverage of 86.92% and 95.86% with no observed false
  certificates;
- sanitized matched-dimension comparisons with invalid ConvMatch-lite v1 cells
  excluded; and
- corrected teleport sparse-operator ratios of 2.717x to 3.862x.

The two fresh official OGB optimizations still carry their recorded
300-iteration-limit caveat. Corrected ConvMatch-lite v2 still has no claimed
real-graph benchmark result.
