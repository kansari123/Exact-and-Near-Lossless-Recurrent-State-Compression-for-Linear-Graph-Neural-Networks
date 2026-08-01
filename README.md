<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <img alt="GNN-MOR: graph-sized states collapsing to a small reachable basis" src="assets/banner-light.svg" width="100%">
</picture>

<h1 align="center">Exact and Near-Lossless Recurrent-State Compression<br>for Linear Graph Neural Networks</h1>

<p align="center"><b>GNN-MOR</b>: post-training model-order reduction for trained linear GNNs</p>

<p align="center">
  <img alt="arXiv: coming soon" src="https://img.shields.io/badge/arXiv-coming_soon-b31b1b">
  <a href="https://kansari123.github.io/Exact-and-Near-Lossless-Recurrent-State-Compression-for-Linear-Graph-Neural-Networks/"><img alt="Project page" src="https://img.shields.io/badge/project_page-live-2b6cb0"></a>
  <img alt="Reproduction verified in session" src="https://img.shields.io/badge/reproduction-verified-2f855a">
  <img alt="Tested on Python 3.12" src="https://img.shields.io/badge/tested-python_3.12-3776ab">
  <img alt="Dependencies" src="https://img.shields.io/badge/deps-numpy_%7C_scipy_%7C_matplotlib-555555">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-000000"></a>
</p>

<p align="center">Kamran Ansari, Stanford University. Contact: <a href="mailto:ansarik@stanford.edu">ansarik@stanford.edu</a></p>

> [!IMPORTANT]
> Every number in this README and on the project page is taken from the canonical result records in this repository. To verify the whole release on your machine:
> ```bash
> python -m pip install -r requirements.txt
> ./VERIFY_RELEASE.sh
> ```

**A trained linear GNN's score trajectory lives in a small reachable subspace. Projecting onto that subspace reproduces the model exactly, with as few as 6 state dimensions replacing 19,717 on Pubmed and 126 replacing 2,449,029 on ogbn-products.**

## The approach

A linear GNN propagates class scores with a fixed graph operator: the depth-k scores are A^k Z0, where A is the n x n graph operator and Z0 = XW is the n x C post-training score block. GNN-MOR stacks the snapshots S_K = [Z0, A Z0, ..., A^K Z0], takes an SVD to get an orthonormal basis V of numerical rank r, and forms the reduced model A_r = V^T A V, Z_r = V^T Z0. The identity

```
V A_r^k Z_r = A^k Z0   for every 0 <= k <= K
```

holds exactly, so the complete score trajectory and every polynomial filter within the horizon run in r dimensions instead of n. The paper proves r is the minimum order among linear recurrent realizations that share one transition across class channels, and that for a bias-free linear softmax classifier with a strictly positive L2 penalty and two propagation steps, r is at most 3(C-1) for C classes, independent of graph size. Truncating below r comes with trajectory-error bounds and nodewise certificates.

```mermaid
flowchart LR
  A["Trained linear GNN (A, W)"] --> B["Snapshots S_K = [Z0, A Z0, ..., A^K Z0]"]
  B --> C["SVD: rank r, basis V"]
  C --> D["Reduced model (A_r, Z_r, V)"]
  D --> E["Exact trajectories and polynomial filters"]
  D --> F["Truncation with bounds and nodewise certificates"]
```

## What is exact, and what is not

Exact at full reduced order: the complete score trajectory through the horizon, every polynomial filter within it, on all five tested graphs (Cora, LastFM Asia, Pubmed, ogbn-arxiv, ogbn-products). Not removed: whole-graph readout still uses the n x r decoder, so output storage stays graph-sized. Dataset-dependent: truncation below the exact order; the 80% cuts on ogbn-arxiv and ogbn-products cost 0.34 and 0.04 accuracy points with 86.9% and 95.9% of nodes certified, and both OGB classifier fits stopped at the 300-iteration cap. Sampled grids: the baseline comparison reports first tested successes, not proofs of minimum dimension.

## Advantage over graph-sized computation

Repeated queries to a trained linear GNN (filter comparisons, depth sweeps, diffusion families) are normally run as recurrences with one state coordinate per node. GNN-MOR runs them in the reachable order instead: 18 dimensions instead of 2,708 on Cora, 51 instead of 7,624 on LastFM, 6 instead of 19,717 on Pubmed, 117 instead of 169,343 on ogbn-arxiv, and 126 instead of 2,449,029 on ogbn-products. In the teleport-family experiment, the archived serial conjugate-gradient baseline applies the graph operator 2.72 to 3.86 times more often than the complete reduced setup, measured per dataset as 2.95, 2.89, 3.86, 2.72, and 3.21.

## Advantage over other reduction methods

Four alternatives were tested on the same sampled dimension grids: VNG, feature k-means, random partitioning, and simple edge contraction. GNN-MOR is the only method with a tested success (within one percentage point of the full model) on all three community graphs, and it reaches exactness at the reachable order, which no alternative does at any tested budget. VNG is the strongest alternative and succeeds only on LastFM, first at 102 actual dimensions versus GNN-MOR's 41.

| Method | Cora (full 79.5%) | LastFM (full 74.19%) | Pubmed (full 77.9%) |
| --- | --- | --- | --- |
| GNN-MOR, first within 1 pp | 78.6% (-0.9 pp), m=15 | 73.46% (-0.72 pp), m=41 | 77.7% (-0.2 pp), m=5 |
| GNN-MOR, exact | 79.5% (0 pp), m=18 | 74.19% (0 pp), m=51 | 77.9% (0 pp), m=6 |
| VNG, best tested | 76.8% (-2.7 pp), m=136 | 73.63% (-0.56 pp), m=382 | 76.8% (-1.1 pp), m=986 |
| Feature k-means, best tested | 76.7% (-2.8 pp), m=136 | 55.70% (-18.48 pp), m=382 | 76.7% (-1.2 pp), m=986 |
| Random partition, best tested | 31.9% (-47.6 pp), m=9 | 21.37% (-52.82 pp), m=26 | 40.7% (-37.2 pp), m=3 |
| Edge contraction, best tested | 35.0% (-44.5 pp), m=136 | 22.71% (-51.48 pp), m=382 | 45.5% (-32.4 pp), m=986 |

Dimensions are matched across methods only up to GNN-MOR's exact order; above it, GNN-MOR saturates while the alternatives keep using larger budgets, so those cells are best tested points rather than matched-dimension comparisons.

## Figure gallery

| | |
| --- | --- |
| ![Exact reproduction across scales](figs/fig_exact_scale_v0_28.png) Exact reproduction holds from 2,708 to 2,449,029 nodes; the recurrent state stays at the exact order. | ![OGB accuracy vs rank](figs/fig_ogb_accuracy_v0_28.png) Test accuracy versus retained rank on ogbn-arxiv and ogbn-products; the tested 80% cuts sit 0.34 and 0.04 points below full. |
| ![Certificate coverage](figs/fig_ogb_certificate_v0_28.png) Nodewise certificate coverage versus rank; 86.9% and 95.9% of nodes certified at the tested cuts, with zero false certificates. | ![Head-to-head comparison](figs/fig_h2h_v0_28.png) Accuracy versus dimension for GNN-MOR and the four alternatives on Cora, LastFM, and Pubmed. |
| ![Teleport-family work accounting](figs/fig_teleport_work_v0_28.png) Operator applications for the teleport family; serial CG uses 2.72 to 3.86 times more than the complete reduced setup. | |

## Reproduce

```bash
python -m pip install -r requirements.txt
./VERIFY_RELEASE.sh                      # regression tests + all SHA-256 manifests
./REBUILD_ARTIFACTS.sh                   # regenerate every deterministic report and figure
ext/minimality/VERIFY_EXTENSION.sh       # supplementary theory rerun
ext/large-benchmark/VERIFY_EXTENSION.sh  # supplementary stress rerun
ext/ogb/VERIFY_EXTENSION.sh              # OGB record and package rerun
python src/download_data.py              # fetch public datasets for the CPU experiments
python src/run_all.py rerun              # rerun the CPU experiments
```

## Repository map

- `src/`: portable experiments, accounting, result builders, figure code
- `tests/`: mathematical, regression, provenance, and release-integrity tests
- `results/`: CPU records, teleport-family records, release summaries
- `ext/ogb/`: canonical OGB records and complete run packages
- `ext/minimality/`, `ext/large-benchmark/`: companion evidence packages
- `figs/`: paper figures
- `docs/`: project page
- `archive/`: superseded material retained for provenance only
- `RELEASE_README_v0_28.md`, `RELEASE_NOTES_v0_28.md`: the original release documentation, kept verbatim

## Cite

```bibtex
@misc{ansari2026gnnmor,
  title  = {Exact and Near-Lossless Recurrent-State Compression for Linear Graph Neural Networks},
  author = {Ansari, Kamran},
  year   = {2026},
  note   = {arXiv ID pending}
}
```

Code is MIT licensed (see `LICENSE` and `NOTICE.md`). Public benchmark datasets remain subject to their original terms and are not redistributed here.
