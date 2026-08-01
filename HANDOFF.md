# GNN-MOR v0.28 handoff

## Canonical deliverables

- Paper: `paper/gnn_mor_exact.pdf` and `.tex`
- Versioned paper: `paper/gnn_mor_exact_v0_28.pdf` and `.tex`
- arXiv abstract: `paper/gnn_mor_abstract_arxiv.txt`
- Release notes: `RELEASE_NOTES_v0_28.md`
- Root release verification: `./VERIFY_RELEASE.sh`
- Deterministic artifact regeneration: `./REBUILD_ARTIFACTS.sh`
- Full supplementary theory reruns: each `ext/*/VERIFY_EXTENSION.sh`

Do not use files under `archive/` as current evidence.

## Claim language to preserve

The theorem may say **minimum order** for the complete finite-horizon trajectory
within the channel-shared recurrence class. The baseline experiments should say
**first tested successful dimension** or **not reached on the tested grid**.
They do not identify an untested continuous minimum.

GNN-MOR's first successful tested dimensions are 15, 41, and 5, with test
accuracies of 78.6%, 73.46%, and 77.7%. VNG's best tested gaps are 2.7, 0.56,
and 1.1 percentage points; it has a successful tested point only on LastFM,
first at actual dimension 102 rather than GNN-MOR's 41. Feature k-means' best
gaps are 2.8, 18.48, and 1.2 points. Random partitioning and edge contraction
remain at least 32.4 points below the full model on every graph. Requested
dimensions above GNN-MOR's exact order are not equal actual dimensions because
GNN-MOR saturates there.

Near-lossless means a particular tested point remains within one percentage
point of its returned full model. It is not a universal retained-rank rule.

## OGB evidence policy

Use only:

- `ext/ogb/results/runs/ogbn-arxiv/ogbn_arxiv_independent_results.json`
- `ext/ogb/results/runs/ogbn-products/ogbn_products_independent_results.json`

for the paper's reported OGB exactness, accuracy, truncation, and certificate
values. The records under `results/teleport_sources/` are used for the separate
teleport-family experiment. Both OGB optimizations stopped at 300 iterations
with `success=false`.

Full numerical-rank rows have strict theorem-bound flags set to false and are
excluded from bound validation because both sides are at the floating-point
floor. Truncated rows used in the paper pass the strict stored-value checks.

## Key corrected artifacts

- `results/h2h_release_v0_28.json`: dimension accounting and first-tested
  successes.
- `results/ladder_accounting_v0_28.json`: six evaluated teleport values, five
  costed values.
- `src/core.py`: order-invariant block-Arnoldi rank detection.
- `ext/ogb/raw_packages/*.zip`: complete self-consistent run packages.
- `LICENSE`: MIT software license.

## Rebuild

```bash
python ext/ogb/code/normalize_ogb_records.py
python ext/ogb/code/build_paper_update_artifacts.py
python ext/ogb/code/rebuild_complete_run_packages.py
python src/build_release_h2h_summary.py
python src/recount_ladder.py
python src/fig_publication.py
PYTHONPATH=src python src/fig_h2h.py
python -m pytest -q
```
