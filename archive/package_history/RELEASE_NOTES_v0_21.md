# GNN-MOR v0.21 release notes

## Purpose of this release

v0.21 is a publication-context revision. The mathematics, validated numerical
results, and evidence boundaries from v0.20 are retained. The manuscript was
rewritten where a new reader most needs orientation, so it explains the
problem before presenting the reduction.

## Manuscript changes

- The abstract now defines graph neural networks, explains what makes a GNN
  linear, identifies the repeated-query setting, and states the practical
  question before introducing the snapshot matrix.
- The introduction now explains message passing, the roles of `A`, `X`, `W`,
  and `p(A)`, and why one immutable logit table is not the target workload.
- The distinction between graph compression and model-order reduction is made
  before the related-work comparison.
- The score-first identity `A^k XW = A^k Z0` is motivated in words before the
  class-width rank bound is used.
- A four-step overview figure now walks the reader from trained class scores to
  the reusable reduced recurrence.
- Short intuition paragraphs were added before the minimum-order theorem, the
  softmax-gauge proposition, the truncation analysis, the nodewise certificate,
  and the experimental protocol.
- Results and discussion now lead with the scientific question each table or
  figure answers rather than only reporting numbers.
- The scope remains explicit: this is a realization of one fixed trained linear
  computation, not a smaller graph for retraining or unseen inputs.

## Scientific content retained

The release makes no new benchmark claim and changes no validated result. In
particular:

- the exact finite-horizon realization order is `rank(S_K)` within the stated
  channel-shared recurrence class;
- exact polynomial reuse is guaranteed through degree `K`;
- the regularized bias-free softmax gauge gives the bound
  `(K+1)(C-1)`;
- experimental ranks remain tolerance-defined numerical ranks;
- whole-graph decoding still retains the `n x r` basis and costs `O(n r C)`;
- the two official OGB optimizations reached the 300-iteration cap;
- corrected ConvMatch-lite v2 has no claimed real-graph benchmark value; and
- teleport ratios count sparse operator applications, not wall-clock time.

## Release organization

Canonical files are:

- `paper/gnn_mor_exact.pdf`
- `paper/gnn_mor_exact.tex`
- `paper/gnn_mor_exact_v0_21.pdf`
- `paper/gnn_mor_exact_v0_21.tex`
- `paper/gnn_mor_abstract_arxiv.txt`
- `paper/gnn_mor_abstract_arxiv_v0_21.txt`

The v0.20 paper, abstract, figures, release notes, derived summaries, and root
manifest are retained under `archive/` for provenance.

## Validation

The final package is checked by `./VERIFY_RELEASE.sh`, which runs the unit and
regression tests, regenerates canonical derived summaries and figures, compares
canonical files with their versioned copies, and verifies the root SHA-256
manifest. Each evidence extension also has its own deterministic verifier.
