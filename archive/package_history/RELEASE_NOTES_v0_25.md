# GNN-MOR v0.25 release notes

## Purpose

v0.25 sharpens the benchmark comparison without changing any scientific data.
The previous manuscript reported the relevant numbers, but it did not state
forcefully enough that GNN-MOR is the only tested method to satisfy the
matched-accuracy criterion across the complete three-graph comparison.

## Manuscript changes

- Describes ogbn-arxiv and ogbn-products simply as Open Graph Benchmark
  datasets and refers to the experiments as independent OGB runs.
- States in the abstract that GNN-MOR is the only tested method to come within
  one percentage point of full-model accuracy on all three matched-dimension
  graphs.
- Makes the comparison quantitative: GNN-MOR uses dimensions 15, 41, and 5;
  VNG reaches the criterion only on LastFM and needs 102 dimensions, 2.49x
  GNN-MOR's 41; random partitioning, feature k-means, and simple edge
  contraction reach the criterion on none of the three graphs.
- Repeats that conclusion, with the same scope, in the introduction,
  contribution summary, experimental protocol, results, discussion, and
  conclusion.
- Renames the main comparison subsection to make the cross-dataset result
  immediately visible.
- Adds the one-percentage-point criterion to the head-to-head figure and states
  in its title and caption that only GNN-MOR meets the criterion on all three
  graphs.
- Notes that a controlled symmetric VNG adaptation changes no match-size
  verdict.

## Scope retained

The paper still treats this as a fixed-model, transductive fidelity comparison
per latent dimension. It does not claim universal superiority over VNG's
broader inductive-serving objective, task-aware graph coarsening, graph
condensation, or untested methods.

## Scientific content

No theorem, model run, benchmark value, table entry, or evidence boundary has
changed. The exact recurrent orders, truncation results, certificate coverage,
and teleport accounting are unchanged from v0.24.

## Canonical files

- `paper/gnn_mor_exact.pdf`
- `paper/gnn_mor_exact.tex`
- `paper/gnn_mor_exact_v0_25.pdf`
- `paper/gnn_mor_exact_v0_25.tex`
- `paper/gnn_mor_abstract_arxiv.txt`
- `paper/gnn_mor_abstract_arxiv_v0_25.txt`
