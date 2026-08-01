# GNN-MOR v0.26 release notes

## Purpose

v0.26 makes the paper's main practical result visible in the title while
preserving the exact scientific scope. The new title is:

> **Exact and Near-Lossless Recurrent-State Compression for Linear Graph Neural Networks**

The title distinguishes the two regimes demonstrated by the paper: exact
finite-horizon recurrent-state realization at the selected full reduced order,
and near-lossless predictive accuracy after additional truncation.

## Manuscript changes

- Replaces the previous systems-oriented title with a result-oriented title
  that explicitly names exact and near-lossless recurrent-state compression.
- Defines **near-lossless** as test accuracy within one percentage point of the
  full trained model.
- Clarifies that near-lossless does not mean exact logits, exact graph
  reconstruction, or lossless compression of total model storage.
- States in the abstract that the full reduced dimension is exact, whereas
  lower-dimensional truncation is empirically near-lossless and accompanied by
  error bounds and nodewise prediction certificates.
- Makes the near-lossless OGB operating points explicit in the results,
  discussion, and conclusion.
- Retains the comparison conclusion: GNN-MOR is the only tested method to meet
  the one-point criterion on Cora, LastFM, and Pubmed; VNG reaches it only on
  LastFM at 102 dimensions versus 41 for GNN-MOR; feature k-means, random
  partitioning, and simple edge contraction reach it on none of the three.

## Scientific content

No theorem, model run, benchmark value, table entry, figure data, or evidence
boundary has changed. The exact recurrent orders, truncation results,
certificate coverage, matched-dimension comparison, and teleport accounting
are unchanged from v0.25.

## Canonical files

- `paper/gnn_mor_exact.pdf`
- `paper/gnn_mor_exact.tex`
- `paper/gnn_mor_exact_v0_26.pdf`
- `paper/gnn_mor_exact_v0_26.tex`
- `paper/gnn_mor_abstract_arxiv.txt`
- `paper/gnn_mor_abstract_arxiv_v0_26.txt`
