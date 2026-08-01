# Run instructions: OGB GNN-MOR benchmark

This package contains a self-contained Jupyter notebook that runs only on real
Open Graph Benchmark data. It has no synthetic fallback.

## First run: ogbn-arxiv

1. Upload `gnn_mor_ogb_gpu.ipynb` to Google Colab, Kaggle, or a CUDA
   Jupyter server.
2. Select a GPU runtime.
3. Leave `DATASET = "ogbn-arxiv"` in the configuration cell.
4. Run all cells from top to bottom.
5. Download the result ZIP printed by the final cell.

The run trains a two-hop SGC model on the standard OGB split, saves the complete
snapshot singular spectrum, checks near-machine reconstruction at the selected
numerical rank, sweeps retained rank, computes the universal singular-tail
error lower bound, measures Galerkin optimality, and runs nodewise
class-preservation certificates. Inspect the recorded optimizer status; the
preserved release runs both reached the 300-iteration cap.

## Second run: ogbn-products

1. Start a fresh high-memory GPU runtime with high host RAM.
2. Change only `DATASET = "ogbn-products"`.
3. Restart the kernel/runtime and run all cells.
4. Keep the default safety guard unless you knowingly want to attempt the run
   on less memory.

The notebook's default Products guard expects at least 30 GiB of GPU memory and
40 GiB of currently available host RAM. The code is memory-aware, but the full
float64 QR/SVD and certificate sweep are still substantial.

## Persistence and recovery

- The notebook writes `results_checkpoint.json` after every completed retained
  rank.
- Set `USE_GOOGLE_DRIVE = True` to place caches and outputs in Google Drive.
- The normalized adjacency and trained classifier are cached for later reruns.
- Keep `SAVE_NODE_LEVEL_OUTPUTS = False` unless per-node predictions and
  certificate masks are needed.

## Result files to return

The final ZIP includes `results_checkpoint.json`, the structured result JSON,
rank and singular-value files, exact- and truncated-rank metrics, certificate
coverage and false-certificate counts, figures, and hardware/timing metadata.
