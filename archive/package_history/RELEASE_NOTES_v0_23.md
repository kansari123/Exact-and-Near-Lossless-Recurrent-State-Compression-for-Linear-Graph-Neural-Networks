# GNN-MOR v0.23 release notes

## Purpose of this release

v0.23 keeps the equation-free, reader-first abstract from v0.22 but restores two
pieces of context that a publication abstract should not assume. First, it
expands the Open Graph Benchmark (OGB) on first use and explains that it is a
standard collection of datasets and evaluation protocols for graph machine
learning. Second, it restores the validated matched-dimension comparison with
VNG and the three valid partition baselines.

## Abstract and introduction changes

- The third abstract paragraph now identifies `ogbn-products` as an OGB dataset
  and explains what OGB is.
- The abstract now reports the fixed-model comparison on Cora, LastFM, and
  Pubmed: GNN-MOR reaches the one-percentage-point accuracy threshold on all
  three graphs; VNG reaches it only on LastFM and requires dimension 102 rather
  than 41; feature-k-means, random partitioning, and simple edge contraction do
  not reach the threshold within the tested sweeps.
- The abstract immediately states the comparison boundary: it evaluates
  fidelity to one fixed transductive model and does not test VNG's broader
  inductive-serving objective.
- The introduction's empirical summary now gives the same comparison rather
  than referring to it only generically.
- No formula or unexplained mathematical notation was reintroduced into the
  abstract.

## Scientific content

No theorem, experiment, benchmark value, figure, table, or evidence boundary
changed. The comparison uses the already validated release records. Invalid
ConvMatch-lite v1 cells remain excluded, and no result is claimed for the
corrected ConvMatch-lite implementation on the benchmark graphs.

## Canonical files

- `paper/gnn_mor_exact.pdf`
- `paper/gnn_mor_exact.tex`
- `paper/gnn_mor_exact_v0_23.pdf`
- `paper/gnn_mor_exact_v0_23.tex`
- `paper/gnn_mor_abstract_arxiv.txt`
- `paper/gnn_mor_abstract_arxiv_v0_23.txt`

The v0.22 manuscript, abstract, figures, release notes, derived-summary
manifest, and root checksum manifest are retained under `archive/` for
provenance.
