# GNN-MOR v0.22 release notes

## Purpose of this release

v0.22 corrects the abstract's level of presentation. The v0.21 abstract moved
from context directly into notation and theorem formulas, forcing readers to
parse the construction before the paper had introduced its objects. The new
abstract contains no equations or unexplained symbols. It states, in order,
what linear GNNs are, why repeated post-training queries matter, what reduced
model is constructed, what is proved, what approximation guarantees are added,
and what the experiments find.

## Abstract changes

- Removed the snapshot-matrix formula, rank notation, recurrence equations, and
  softmax rank inequality from the abstract.
- Replaced them with a verbal but technically precise description of the
  reachable score space, exact minimum-order realization, softmax redundancy,
  structured truncation, and nodewise prediction certificate.
- Kept the main quantitative evidence: exact numerical orders of 6--126 on five
  public graphs; 0.34 and 0.04 percentage-point accuracy changes at about 80%
  retained state on the official OGB runs; and certified coverage of 86.9% and
  95.9% with no observed false certificates.
- Retained the essential scope statement that the method is for repeated
  post-training computations, not graph compression or replacement of a cached
  immutable output.

## Scientific content

No theorem, experiment, benchmark value, figure, table, or evidence boundary
has changed from v0.21. The mathematical notation begins in the introduction,
where the graph operator, feature matrix, classifier, score block, propagation
horizon, and snapshot space are introduced in sequence.

## Canonical files

- `paper/gnn_mor_exact.pdf`
- `paper/gnn_mor_exact.tex`
- `paper/gnn_mor_exact_v0_22.pdf`
- `paper/gnn_mor_exact_v0_22.tex`
- `paper/gnn_mor_abstract_arxiv.txt`
- `paper/gnn_mor_abstract_arxiv_v0_22.txt`

The v0.21 manuscript, abstract, figures, release notes, derived summaries, and
root manifest are retained under `archive/` for provenance.
