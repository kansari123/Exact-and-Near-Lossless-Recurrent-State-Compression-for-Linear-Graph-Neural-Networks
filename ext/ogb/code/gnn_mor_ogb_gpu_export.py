# Auto-exported code cells from gnn_mor_ogb_gpu.ipynb
# Markdown explanations remain in the notebook. This file is for code review only.


# %% [notebook code cell 2]
# Install the only packages that are not consistently preinstalled in notebook runtimes.
import sys, subprocess
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "ogb>=1.1.1", "psutil", "numba"
])
print("Dependencies installed.")

# %% [notebook code cell 3]
# Imports, reproducibility, and hardware report.
import gc
import json
import math
import os
import platform
import shutil
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import scipy
import scipy.sparse as sp
from scipy.optimize import minimize
from numba import njit, prange

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import matplotlib.pyplot as plt
import ogb
from ogb.nodeproppred import NodePropPredDataset, Evaluator

SEED = 434343
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True, warn_only=True)

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is not available. In Colab choose Runtime > Change runtime type > GPU, "
        "then restart and run all cells."
    )

device = torch.device("cuda")
DTYPE = torch.float64
GPU_NAME = torch.cuda.get_device_name(0)
GPU_GIB = torch.cuda.get_device_properties(0).total_memory / 2**30
RAM_AVAILABLE_GIB = psutil.virtual_memory().available / 2**30

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__, "| CUDA runtime:", torch.version.cuda)
print("OGB:", ogb.__version__, "| SciPy:", scipy.__version__)
print("GPU:", GPU_NAME, f"({GPU_GIB:.1f} GiB)")
print(f"Host RAM currently available: {RAM_AVAILABLE_GIB:.1f} GiB")

# %% [notebook code cell 4]
# ========================= USER CONFIGURATION =========================
DATASET = "ogbn-arxiv"          # "ogbn-arxiv" or "ogbn-products"
K = 2                           # theorem/benchmark horizon
RANK_TOL = 1e-10                # relative singular-value threshold
WEIGHT_DECAY = 1e-4
LBFGS_MAXITER = 300
RANK_FRACTIONS = [0.25, 0.50, 0.67, 0.80, 0.90, 0.975, 1.00]
RANKS_OVERRIDE = []             # e.g. [80, 96, 108, 117]; empty uses fractions

# Real-data checks to run.
RUN_POLYNOMIAL_QUERY_CHECKS = True
RUN_CERTIFICATE_SWEEP = True
SAVE_NODE_LEVEL_OUTPUTS = False # Can create large files on ogbn-products.

# Caching and output. Local Colab storage is fastest.
USE_GOOGLE_DRIVE = False
DEFAULT_NOTEBOOK_ROOT = Path("/content") if Path("/content").exists() else Path.cwd()
DATA_ROOT_LOCAL = DEFAULT_NOTEBOOK_ROOT / "ogb_data"
OUTPUT_ROOT_LOCAL = DEFAULT_NOTEBOOK_ROOT / "gnn_mor_ogb_runs"
CACHE_NORMALIZED_ADJACENCY = True
CACHE_TRAINED_CLASSIFIER = True
AUTO_DOWNLOAD_RESULT_ZIP = False

# Memory controls.
CERTIFICATE_CHUNK_ROWS = 200_000 if DATASET == "ogbn-products" else 50_000
ALLOW_LOW_MEMORY_PRODUCTS = False
PRODUCTS_MIN_GPU_GIB = 30.0
PRODUCTS_MIN_AVAILABLE_RAM_GIB = 40.0

assert DATASET in {"ogbn-arxiv", "ogbn-products"}, "No synthetic dataset is supported."
assert K == 2, "This notebook's certificate and report cells are currently written for K=2."

if DATASET == "ogbn-products":
    low_gpu = GPU_GIB < PRODUCTS_MIN_GPU_GIB
    low_ram = RAM_AVAILABLE_GIB < PRODUCTS_MIN_AVAILABLE_RAM_GIB
    if (low_gpu or low_ram) and not ALLOW_LOW_MEMORY_PRODUCTS:
        raise RuntimeError(
            f"ogbn-products guard stopped the run: GPU={GPU_GIB:.1f} GiB, "
            f"available RAM={RAM_AVAILABLE_GIB:.1f} GiB. Use a high-memory runtime, "
            "or deliberately set ALLOW_LOW_MEMORY_PRODUCTS=True."
        )

print("Dataset:", DATASET)
print("Rank fractions:", RANK_FRACTIONS)
print("Certificate chunk rows:", CERTIFICATE_CHUNK_ROWS)

# %% [notebook code cell 5]
# Optional persistent output in Google Drive.
if USE_GOOGLE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        DATA_ROOT = Path("/content/drive/MyDrive/gnn_mor_cache")
        OUTPUT_ROOT = Path("/content/drive/MyDrive/gnn_mor_ogb_runs")
    except Exception as exc:
        raise RuntimeError("Google Drive mounting failed.") from exc
else:
    DATA_ROOT = DATA_ROOT_LOCAL
    OUTPUT_ROOT = OUTPUT_ROOT_LOCAL

DATA_ROOT.mkdir(parents=True, exist_ok=True)
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
RUN_STAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
RUN_DIR = OUTPUT_ROOT / f"{DATASET.replace('-', '_')}_K{K}_{RUN_STAMP}"
RUN_DIR.mkdir(parents=True, exist_ok=False)
CHECKPOINT_JSON = RUN_DIR / "results_checkpoint.json"

print("Dataset/cache root:", DATA_ROOT)
print("Run output directory:", RUN_DIR)

# %% [notebook code cell 6]
# Core utilities.
def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def gpu_memory_mib() -> dict:
    sync_cuda()
    return {
        "allocated_MiB": torch.cuda.memory_allocated() / 2**20,
        "reserved_MiB": torch.cuda.memory_reserved() / 2**20,
        "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
    }


def cleanup_cuda() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Cannot JSON-serialize {type(obj)}")


def write_checkpoint(payload: dict) -> None:
    tmp = CHECKPOINT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=json_default))
    tmp.replace(CHECKPOINT_JSON)


@njit(parallel=True, cache=False)
def normalize_csr_inplace(indptr, indices, data, inv_sqrt_degree):
    """Replace binary CSR values by d_i^{-1/2} d_j^{-1/2} without extra edge arrays."""
    n = inv_sqrt_degree.shape[0]
    for i in prange(n):
        left = indptr[i]
        right = indptr[i + 1]
        di = inv_sqrt_degree[i]
        for p in range(left, right):
            data[p] = di * inv_sqrt_degree[indices[p]]


def build_normalized_adjacency(edge_index: np.ndarray, n: int, dataset_name: str) -> sp.csr_matrix:
    """Build the handoff operator: binary symmetric adjacency + self-loops + D^-1/2 A D^-1/2."""
    src = np.asarray(edge_index[0])
    dst = np.asarray(edge_index[1])
    print(f"Building CSR from {src.size:,} loaded edges ...")

    # uint8 keeps the temporary COO/CSR values small. Values become float64 only after deduplication.
    A = sp.coo_matrix(
        (np.ones(src.size, dtype=np.uint8), (src, dst)),
        shape=(n, n),
    ).tocsr()
    A.sum_duplicates()
    A.data[:] = 1

    if dataset_name == "ogbn-arxiv":
        # The citation graph is directed; the registered SGC operator is symmetrized.
        A = A.maximum(A.transpose()).tocsr()
    elif dataset_name == "ogbn-products":
        # OGB loads undirected datasets with bidirectional edges already present.
        pass
    else:
        raise ValueError(dataset_name)

    A.setdiag(1)
    A.eliminate_zeros()
    A.sort_indices()
    A.data = np.ones(A.nnz, dtype=np.float64)

    degree = np.diff(A.indptr).astype(np.float64, copy=False)
    if np.any(degree <= 0):
        raise RuntimeError("A node has zero degree even after adding self-loops.")
    inv = 1.0 / np.sqrt(degree)
    normalize_csr_inplace(A.indptr, A.indices, A.data, inv)
    A.sort_indices()
    return A


def train_softmax_lbfgs(F_train: np.ndarray, y_train: np.ndarray, classes: int):
    """Deterministic multinomial logistic regression matching the original handoff."""
    F_train = np.asarray(F_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.int64)
    scale = float(np.sqrt(np.mean(F_train * F_train)))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    F = F_train / scale
    rows = np.arange(F.shape[0])
    d = F.shape[1]

    history = {"calls": 0, "last_loss": None}

    def objective(w_flat):
        W = w_flat.reshape(d, classes)
        Z = F @ W
        Z -= Z.max(axis=1, keepdims=True)
        expZ = np.exp(Z)
        probs = expZ / expZ.sum(axis=1, keepdims=True)
        loss = -np.log(probs[rows, y_train] + 1e-300).mean()
        loss += 0.5 * WEIGHT_DECAY * np.sum(W * W)
        probs[rows, y_train] -= 1.0
        grad = F.T @ probs / F.shape[0] + WEIGHT_DECAY * W
        history["calls"] += 1
        history["last_loss"] = float(loss)
        return float(loss), grad.ravel()

    start = time.perf_counter()
    result = minimize(
        objective,
        np.zeros(d * classes, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": LBFGS_MAXITER, "ftol": 1e-15, "gtol": 1e-10},
    )
    W = result.x.reshape(d, classes) / scale
    metadata = {
        "success": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "iterations": int(result.nit),
        "function_calls": int(result.nfev),
        "last_loss": history["last_loss"],
        "feature_rms_scale": scale,
        "walltime_s": time.perf_counter() - start,
    }
    return W, metadata


def hfactor(rho: float = 1.0, horizon: int = 2) -> float:
    H = np.zeros((horizon + 1, horizon + 1), dtype=np.float64)
    for i in range(horizon + 1):
        for j in range(i + 1):
            H[i, j] = rho ** (i - j)
    return float(np.linalg.norm(H, 2))


def chunk_ranges(n: int, chunk_rows: int):
    for start in range(0, n, chunk_rows):
        yield start, min(n, start + chunk_rows)


@torch.inference_mode()
def squared_frobenius_difference(A: torch.Tensor, B: torch.Tensor, chunk_rows: int) -> float:
    total = torch.zeros((), dtype=torch.float64, device=A.device)
    for start, end in chunk_ranges(A.shape[0], chunk_rows):
        diff = A[start:end] - B[start:end]
        total += torch.sum(diff * diff)
    return float(total.item())


@torch.inference_mode()
def squared_frobenius_norm(A: torch.Tensor, chunk_rows: int) -> float:
    total = torch.zeros((), dtype=torch.float64, device=A.device)
    for start, end in chunk_ranges(A.shape[0], chunk_rows):
        block = A[start:end]
        total += torch.sum(block * block)
    return float(total.item())


@torch.inference_mode()
def max_abs_difference(A: torch.Tensor, B: torch.Tensor, chunk_rows: int) -> float:
    value = torch.zeros((), dtype=torch.float64, device=A.device)
    for start, end in chunk_ranges(A.shape[0], chunk_rows):
        value = torch.maximum(value, torch.max(torch.abs(A[start:end] - B[start:end])))
    return float(value.item())


@torch.inference_mode()
def fill_abs_difference(out: torch.Tensor, A: torch.Tensor, B: torch.Tensor, chunk_rows: int) -> None:
    for start, end in chunk_ranges(A.shape[0], chunk_rows):
        out[start:end] = torch.abs(A[start:end] - B[start:end])


@torch.inference_mode()
def add_abs_difference_(target: torch.Tensor, A: torch.Tensor, B: torch.Tensor, chunk_rows: int) -> None:
    for start, end in chunk_ranges(A.shape[0], chunk_rows):
        target[start:end].add_(torch.abs(A[start:end] - B[start:end]))


@torch.inference_mode()
def tall_svd_via_qr(Kmat: torch.Tensor):
    """Stable SVD of a very tall, narrow matrix: K = Q R, then SVD(R)."""
    Q0, R = torch.linalg.qr(Kmat, mode="reduced")
    Ur, singular_values, Vh = torch.linalg.svd(R, full_matrices=False)
    U = Q0 @ Ur
    del Q0, R, Ur, Vh
    cleanup_cuda()
    return U, singular_values

# %% [notebook code cell 7]
# Load the OGB dataset. No synthetic path exists in this notebook.
phase_start = time.perf_counter()
dataset_obj = NodePropPredDataset(name=DATASET, root=str(DATA_ROOT))
graph, labels = dataset_obj[0]
split = dataset_obj.get_idx_split()
evaluator = Evaluator(name=DATASET)

n = int(graph["num_nodes"])
X_np = np.asarray(graph["node_feat"])  # retain OGB's compact host dtype until GPU transfer
y_np = np.asarray(labels).reshape(-1).astype(np.int64, copy=False)
edge_index = np.asarray(graph["edge_index"])
train_idx = np.asarray(split["train"], dtype=np.int64)
valid_idx = np.asarray(split["valid"], dtype=np.int64)
test_idx = np.asarray(split["test"], dtype=np.int64)
classes = int(y_np.max() + 1)
feature_dim = int(X_np.shape[1])

expected = {
    "ogbn-arxiv": (169_343, 40),
    "ogbn-products": (2_449_029, 47),
}
assert (n, classes) == expected[DATASET], (
    f"Unexpected dataset dimensions: got {(n, classes)}, expected {expected[DATASET]}"
)

print(f"Loaded {DATASET}: n={n:,}, edges={edge_index.shape[1]:,}, d={feature_dim}, C={classes}")
print(f"Split sizes: train={len(train_idx):,}, valid={len(valid_idx):,}, test={len(test_idx):,}")
print(f"Load wall time: {time.perf_counter() - phase_start:.2f} s")

# Drop wrappers while preserving the arrays needed below.
del graph, labels, split, dataset_obj
cleanup_cuda()

# %% [notebook code cell 8]
# Build or load the normalized sparse operator, then transfer it to the GPU.
adj_cache = DATA_ROOT / f"{DATASET}_symnorm_selfloops_float64.npz"
phase_start = time.perf_counter()

if CACHE_NORMALIZED_ADJACENCY and adj_cache.exists():
    print("Loading cached normalized adjacency:", adj_cache)
    A_cpu = sp.load_npz(adj_cache).tocsr()
else:
    A_cpu = build_normalized_adjacency(edge_index, n, DATASET)
    if CACHE_NORMALIZED_ADJACENCY:
        print("Saving normalized adjacency cache:", adj_cache)
        sp.save_npz(adj_cache, A_cpu, compressed=False)

assert A_cpu.shape == (n, n)
assert A_cpu.nnz >= n
print(f"Normalized CSR: nnz={A_cpu.nnz:,}, dtype={A_cpu.data.dtype}")

del edge_index
cleanup_cuda()

# PyTorch accepts int32 or int64 CSR indices. Preserving SciPy's compact index type saves memory.
crow = torch.as_tensor(A_cpu.indptr, device=device)
col = torch.as_tensor(A_cpu.indices, device=device)
val = torch.as_tensor(A_cpu.data, dtype=DTYPE, device=device)
A_gpu = torch.sparse_csr_tensor(crow, col, val, size=(n, n), dtype=DTYPE, device=device)
del crow, col, val, A_cpu
cleanup_cuda()

@torch.inference_mode()
def spmm(M: torch.Tensor) -> torch.Tensor:
    return torch.sparse.mm(A_gpu, M)

print(f"Adjacency build/load + GPU transfer: {time.perf_counter() - phase_start:.2f} s")
print("GPU memory:", gpu_memory_mib())

# %% [notebook code cell 9]
# Train or load the real SGC classifier, then form Z0 = XW and the full graph moments.
classifier_cache = DATA_ROOT / (
    f"{DATASET}_sgcK{K}_seed{SEED}_wd{WEIGHT_DECAY:g}_maxiter{LBFGS_MAXITER}_W.npz"
)
phase_start = time.perf_counter()
torch.cuda.reset_peak_memory_stats()

W_np = None
trainer_metadata = None
trained_fresh = True
if CACHE_TRAINED_CLASSIFIER and classifier_cache.exists():
    cached = np.load(classifier_cache, allow_pickle=False)
    W_candidate = np.asarray(cached["W"], dtype=np.float64)
    if W_candidate.shape == (feature_dim, classes):
        W_np = W_candidate
        trained_fresh = False
        trainer_metadata = json.loads(str(cached["metadata_json"].item()))
        print("Loaded cached classifier:", classifier_cache)
    else:
        print("Ignoring incompatible classifier cache with shape", W_candidate.shape)

X_gpu = torch.as_tensor(X_np, dtype=DTYPE, device=device)
del X_np
cleanup_cuda()

associativity_check = None
if W_np is None:
    propagated_features = X_gpu
    for _ in range(K):
        propagated_features = spmm(propagated_features)

    train_index_gpu = torch.as_tensor(train_idx, dtype=torch.long, device=device)
    F_train = propagated_features.index_select(0, train_index_gpu).cpu().numpy()
    del train_index_gpu
    W_np, trainer_metadata = train_softmax_lbfgs(F_train, y_np[train_idx], classes)
    del F_train

    if CACHE_TRAINED_CLASSIFIER:
        np.savez(
            classifier_cache,
            W=W_np,
            metadata_json=np.asarray(json.dumps(trainer_metadata)),
        )
        print("Saved classifier cache:", classifier_cache)

    W_gpu = torch.as_tensor(W_np, dtype=DTYPE, device=device)
    logits_feature_first = propagated_features @ W_gpu
else:
    W_gpu = torch.as_tensor(W_np, dtype=DTYPE, device=device)
    logits_feature_first = None

Z0 = X_gpu @ W_gpu
del X_gpu
cleanup_cuda()

M0 = Z0
M1 = spmm(M0)
M2 = spmm(M1)
full_logits = M2

if logits_feature_first is not None:
    associativity_check = {
        "max_abs": max_abs_difference(logits_feature_first, M2, CERTIFICATE_CHUNK_ROWS),
        "relative_F": math.sqrt(
            squared_frobenius_difference(logits_feature_first, M2, CERTIFICATE_CHUNK_ROWS)
            / max(squared_frobenius_norm(M2, CERTIFICATE_CHUNK_ROWS), 1e-300)
        ),
    }
    del logits_feature_first, propagated_features

full_pred = full_logits.argmax(dim=1)
y_gpu = torch.as_tensor(y_np, dtype=torch.long, device=device)
split_gpu = {
    "train": torch.as_tensor(train_idx, dtype=torch.long, device=device),
    "valid": torch.as_tensor(valid_idx, dtype=torch.long, device=device),
    "test": torch.as_tensor(test_idx, dtype=torch.long, device=device),
}

@torch.inference_mode()
def split_accuracy(pred: torch.Tensor, index: torch.Tensor) -> float:
    return float((pred.index_select(0, index) == y_gpu.index_select(0, index)).double().mean().item())

full_accuracy = {name: split_accuracy(full_pred, idx) for name, idx in split_gpu.items()}
full_accuracy_ogb = {}
for split_name, index_np in (("train", train_idx), ("valid", valid_idx), ("test", test_idx)):
    index_gpu = split_gpu[split_name]
    split_prediction = full_pred.index_select(0, index_gpu).cpu().numpy().reshape(-1, 1)
    full_accuracy_ogb[split_name] = float(evaluator.eval({
        "y_true": y_np[index_np].reshape(-1, 1),
        "y_pred": split_prediction,
    })["acc"])
    if abs(full_accuracy_ogb[split_name] - full_accuracy[split_name]) > 1e-12:
        raise RuntimeError("Manual accuracy disagrees with the OGB evaluator.")

full_norm_sq = squared_frobenius_norm(M2, CERTIFICATE_CHUNK_ROWS)
snapshot_norm_sq = sum(squared_frobenius_norm(M, CERTIFICATE_CHUNK_ROWS) for M in (M0, M1, M2))

print("Classifier trained fresh:", trained_fresh)
print("Trainer metadata:", trainer_metadata)
print("Full SGC accuracy (OGB evaluator):", full_accuracy_ogb)
print("Feature-first vs score-first associativity check:", associativity_check)
print(f"Model/moment phase wall time: {time.perf_counter() - phase_start:.2f} s")
print("GPU memory:", gpu_memory_mib())

# %% [notebook code cell 10]
# Build the real snapshot matrix and compute its complete singular spectrum.
phase_start = time.perf_counter()
torch.cuda.reset_peak_memory_stats()

snapshot_matrix = torch.cat([M0, M1, M2], dim=1)
class_width_ceiling = snapshot_matrix.shape[1]
print("Snapshot matrix:", tuple(snapshot_matrix.shape), "| float64 GiB:", snapshot_matrix.numel() * 8 / 2**30)

U, singular_values = tall_svd_via_qr(snapshot_matrix)
del snapshot_matrix
cleanup_cuda()

if singular_values.numel() == 0 or singular_values[0] <= 0:
    raise RuntimeError("Degenerate snapshot matrix.")
rank = int((singular_values > RANK_TOL * singular_values[0]).sum().item())
if rank < 1:
    raise RuntimeError("Tolerance-defined rank is zero.")

Q_exact = U[:, :rank]
identity = torch.eye(rank, dtype=DTYPE, device=device)
orthogonality_defect = float(torch.linalg.norm(Q_exact.T @ Q_exact - identity).item())

# Project once at the maximum retained rank; every smaller rank uses leading principal blocks.
AQ_exact = spmm(Q_exact)
T_exact = Q_exact.T @ AQ_exact
E_exact = Q_exact.T @ M0
del AQ_exact, identity
cleanup_cuda()

spectrum_np = singular_values.detach().cpu().numpy()
np.save(RUN_DIR / "singular_values.npy", spectrum_np)
pd.DataFrame({
    "index": np.arange(1, len(spectrum_np) + 1),
    "singular_value": spectrum_np,
    "relative_to_largest": spectrum_np / spectrum_np[0],
}).to_csv(RUN_DIR / "singular_values.csv", index=False)

spectrum_summary = {
    "rank_tolerance_relative": RANK_TOL,
    "numerical_rank": rank,
    "class_width_ceiling": int(class_width_ceiling),
    "rank_utilization_pct": 100.0 * rank / class_width_ceiling,
    "largest_singular_value": float(spectrum_np[0]),
    "smallest_retained_singular_value": float(spectrum_np[rank - 1]),
    "largest_discarded_singular_value": float(spectrum_np[rank]) if rank < len(spectrum_np) else 0.0,
    "smallest_to_largest_ratio": float(spectrum_np[-1] / spectrum_np[0]),
    "orthogonality_defect_F": orthogonality_defect,
    "singular_values": spectrum_np.tolist(),
    "walltime_s": time.perf_counter() - phase_start,
    "phase_peak_gpu_MiB": torch.cuda.max_memory_allocated() / 2**20,
}
print(json.dumps({k: v for k, v in spectrum_summary.items() if k != "singular_values"}, indent=2))

# %% [notebook code cell 11]
# Validate that the exact-rank realization reproduces several degree-2 graph filters.
polynomial_query_results = []
if RUN_POLYNOMIAL_QUERY_CHECKS:
    query_coefficients = {
        "identity": [1.0, 0.0, 0.0],
        "one_hop": [0.0, 1.0, 0.0],
        "two_hop_sgc": [0.0, 0.0, 1.0],
        "uniform_average": [1/3, 1/3, 1/3],
        "residual_mix": [0.20, 0.30, 0.50],
    }
    reduced_states = [E_exact, T_exact @ E_exact]
    reduced_states.append(T_exact @ reduced_states[-1])

    for name, coeffs in query_coefficients.items():
        full_query = torch.zeros_like(M0)
        reduced_small = torch.zeros_like(E_exact)
        for coefficient, full_state, reduced_state in zip(coeffs, (M0, M1, M2), reduced_states):
            full_query.add_(full_state, alpha=float(coefficient))
            reduced_small.add_(reduced_state, alpha=float(coefficient))
        reduced_query = Q_exact @ reduced_small
        full_query_norm_sq = squared_frobenius_norm(full_query, CERTIFICATE_CHUNK_ROWS)
        error_sq = squared_frobenius_difference(full_query, reduced_query, CERTIFICATE_CHUNK_ROWS)
        full_query_pred = full_query.argmax(dim=1)
        reduced_query_pred = reduced_query.argmax(dim=1)
        polynomial_query_results.append({
            "name": name,
            "coefficients": coeffs,
            "max_abs_error": max_abs_difference(full_query, reduced_query, CERTIFICATE_CHUNK_ROWS),
            "relative_F_error": math.sqrt(error_sq / max(full_query_norm_sq, 1e-300)),
            "prediction_agreement_pct": 100.0 * float(
                (full_query_pred == reduced_query_pred).double().mean().item()
            ),
        })
        del full_query, reduced_small, reduced_query, full_query_pred, reduced_query_pred
        cleanup_cuda()

    display(pd.DataFrame(polynomial_query_results))
else:
    print("Polynomial query checks disabled.")

# %% [notebook code cell 12]
# Rank-sweep implementation: universal lower bound, quasi-optimality, accuracy, and certificates.
HORIZON_FACTOR_RHO1 = hfactor(1.0, K)
FINAL_FACTOR_RHO1 = math.sqrt(K + 1)

run_results = {
    "schema_version": 2,
    "independent_ogb_execution": True,
    "synthetic_data_used": False,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "dataset": DATASET,
    "dataset_summary": {
        "nodes": n,
        "classes": classes,
        "feature_dim": feature_dim,
        "train_nodes": len(train_idx),
        "valid_nodes": len(valid_idx),
        "test_nodes": len(test_idx),
        "normalized_adjacency_nnz": int(A_gpu._nnz()),
    },
    "configuration": {
        "seed": SEED,
        "K": K,
        "rank_tolerance": RANK_TOL,
        "weight_decay": WEIGHT_DECAY,
        "lbfgs_maxiter": LBFGS_MAXITER,
        "rank_fractions": RANK_FRACTIONS,
        "ranks_override": RANKS_OVERRIDE,
        "dtype": str(DTYPE),
        "certificate_chunk_rows": CERTIFICATE_CHUNK_ROWS,
    },
    "environment": {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "ogb": ogb.__version__,
        "scipy": scipy.__version__,
        "gpu_name": GPU_NAME,
        "gpu_total_GiB": GPU_GIB,
        "host_available_GiB_at_start": RAM_AVAILABLE_GIB,
    },
    "classifier": {
        "trained_fresh": trained_fresh,
        "metadata": trainer_metadata,
        "cache_path": str(classifier_cache),
    },
    "full_model": {
        "accuracy": full_accuracy,
        "ogb_evaluator_accuracy": full_accuracy_ogb,
        "feature_first_score_first_associativity": associativity_check,
        "full_logits_float32_MiB": n * classes * 4 / 2**20,
        "full_logits_float64_MiB": n * classes * 8 / 2**20,
    },
    "spectrum": spectrum_summary,
    "polynomial_query_checks": polynomial_query_results,
    "theory_constants": {
        "rho_bound": 1.0,
        "aggregate_quasi_factor": HORIZON_FACTOR_RHO1,
        "final_moment_factor": FINAL_FACTOR_RHO1,
    },
    "sweep": [],
}
write_checkpoint(run_results)

if RANKS_OVERRIDE:
    ranks_to_run = sorted({int(r) for r in RANKS_OVERRIDE if 1 <= int(r) <= rank})
else:
    ranks_to_run = sorted({
        max(1, min(rank, int(math.ceil(float(fraction) * rank))))
        for fraction in RANK_FRACTIONS
    })
if rank not in ranks_to_run:
    ranks_to_run.append(rank)
    ranks_to_run.sort()

print("Numerical rank:", rank)
print("Ranks to run:", ranks_to_run)
print("Aggregate quasi-optimal factor (rho=1):", HORIZON_FACTOR_RHO1)


@torch.inference_mode()
def certificate_and_prediction_metrics(H2: torch.Tensor, B: torch.Tensor):
    pred = torch.empty(n, dtype=torch.long, device=device)
    certified = torch.empty(n, dtype=torch.bool, device=device)
    max_violation = torch.zeros((), dtype=torch.float64, device=device)

    for start, end in chunk_ranges(n, CERTIFICATE_CHUNK_ROWS):
        logits_block = H2[start:end]
        bound_block = B[start:end]
        full_block = full_logits[start:end]
        pred_block = logits_block.argmax(dim=1)
        pred[start:end] = pred_block

        chosen = pred_block[:, None]
        lower = logits_block.gather(1, chosen).squeeze(1) - bound_block.gather(1, chosen).squeeze(1)
        upper = logits_block + bound_block
        upper.scatter_(1, chosen, -torch.inf)
        certified[start:end] = lower > upper.max(dim=1).values

        violation_block = torch.max(torch.abs(full_block - logits_block) - bound_block)
        max_violation = torch.maximum(max_violation, violation_block)

    agreement_mask = pred == full_pred
    false_certified = certified & (~agreement_mask)
    test_prediction_np = pred.index_select(0, split_gpu["test"]).cpu().numpy().reshape(-1, 1)
    ogb_test_accuracy_value = float(evaluator.eval({
        "y_true": y_np[test_idx].reshape(-1, 1),
        "y_pred": test_prediction_np,
    })["acc"])

    metrics = {
        "agreement_with_full_pct": 100.0 * float(agreement_mask.double().mean().item()),
        "certified_coverage_pct": 100.0 * float(certified.double().mean().item()),
        "certified_count": int(certified.sum().item()),
        "false_certified_count": int(false_certified.sum().item()),
        "certificate_precision_pct": (
            100.0 * float(agreement_mask[certified].double().mean().item())
            if bool(certified.any().item()) else 100.0
        ),
        "max_certificate_bound_violation": max(0.0, float(max_violation.item())),
        "accuracy": {name: split_accuracy(pred, idx) for name, idx in split_gpu.items()},
        "ogb_test_accuracy": ogb_test_accuracy_value,
        "certified_coverage_by_split_pct": {
            name: 100.0 * float(certified.index_select(0, idx).double().mean().item())
            for name, idx in split_gpu.items()
        },
    }
    return metrics, pred, certified


@torch.inference_mode()
def evaluate_rank(m: int) -> dict:
    sync_cuda()
    torch.cuda.reset_peak_memory_stats()
    start_time = time.perf_counter()

    Q = U[:, :m]
    T = T_exact[:m, :m]
    E = E_exact[:m]

    # Step 0.
    H0 = Q @ E
    error0_sq = squared_frobenius_difference(M0, H0, CERTIFICATE_CHUNK_ROWS)
    B = torch.empty_like(M0)
    fill_abs_difference(B, M0, H0, CERTIFICATE_CHUNK_ROWS)

    # Step 1 and first residual contribution.
    AH0 = spmm(H0)
    X1 = T @ E
    H1 = Q @ X1
    error1_sq = squared_frobenius_difference(M1, H1, CERTIFICATE_CHUNK_ROWS)
    B_next = spmm(B)
    del B
    add_abs_difference_(B_next, AH0, H1, CERTIFICATE_CHUNK_ROWS)
    del H0, AH0
    cleanup_cuda()

    # Step 2 and second residual contribution.
    AH1 = spmm(H1)
    X2 = T @ X1
    H2 = Q @ X2
    error2_sq = squared_frobenius_difference(M2, H2, CERTIFICATE_CHUNK_ROWS)
    B = spmm(B_next)
    del B_next
    add_abs_difference_(B, AH1, H2, CERTIFICATE_CHUNK_ROWS)
    del H1, AH1, X1, X2
    cleanup_cuda()

    metrics, pred, certified = certificate_and_prediction_metrics(H2, B)

    aggregate_error = math.sqrt(error0_sq + error1_sq + error2_sq)
    final_error = math.sqrt(error2_sq)
    tail_lower_bound = float(torch.linalg.norm(singular_values[m:]).item())
    quasi_upper = HORIZON_FACTOR_RHO1 * tail_lower_bound
    final_upper = FINAL_FACTOR_RHO1 * tail_lower_bound

    tolerance_aggregate = 2e-7 * max(1.0, aggregate_error, math.sqrt(snapshot_norm_sq))
    tolerance_final = 2e-7 * max(1.0, final_error, math.sqrt(full_norm_sq))
    aggregate_strict_pass = aggregate_error <= quasi_upper
    final_strict_pass = final_error <= final_upper
    aggregate_roundoff_pass = aggregate_error <= quasi_upper + tolerance_aggregate
    final_roundoff_pass = final_error <= final_upper + tolerance_final
    full_numerical_rank = int(m) == int(rank)
    bound_check_status = (
        "full tolerance-defined rank: excluded from theorem-bound validation "
        "because the singular tail and residual are at the floating-point floor"
        if full_numerical_rank
        else (
            "strict stored-value inequalities pass"
            if aggregate_strict_pass and final_strict_pass
            else "strict stored-value inequality failure"
        )
    )

    result = {
        "rank": int(m),
        "rank_fraction_of_numerical_rank_pct": 100.0 * m / rank,
        "rank_fraction_of_class_width_ceiling_pct": 100.0 * m / class_width_ceiling,
        "tail_lower_bound": tail_lower_bound,
        "aggregate_error": aggregate_error,
        "aggregate_over_tail": (
            None if full_numerical_rank or tail_lower_bound == 0
            else aggregate_error / tail_lower_bound
        ),
        "aggregate_quasi_upper_bound": quasi_upper,
        "aggregate_quasi_bound_pass": bool(aggregate_strict_pass),
        "aggregate_quasi_bound_pass_with_recorded_roundoff_tolerance": bool(aggregate_roundoff_pass),
        "final_error": final_error,
        "relative_final_F": final_error / max(math.sqrt(full_norm_sq), 1e-300),
        "final_upper_bound": final_upper,
        "final_bound_pass": bool(final_strict_pass),
        "final_bound_pass_with_recorded_roundoff_tolerance": bool(final_roundoff_pass),
        "theorem_bound_check_included": not full_numerical_rank,
        "bound_check_status": bound_check_status,
        "max_abs_final_error": max_abs_difference(M2, H2, CERTIFICATE_CHUNK_ROWS),
        **metrics,
        "basis_float32_MiB": (n * m + m * m + m * classes) * 4 / 2**20,
        "basis_float64_MiB": (n * m + m * m + m * classes) * 8 / 2**20,
        "basis_to_frozen_logits_float32_ratio": (
            (n * m + m * m + m * classes) / (n * classes)
        ),
        "rank_walltime_s": time.perf_counter() - start_time,
        "rank_peak_gpu_MiB": torch.cuda.max_memory_allocated() / 2**20,
    }

    if SAVE_NODE_LEVEL_OUTPUTS:
        node_file = RUN_DIR / f"node_outputs_rank_{m}.npz"
        np.savez_compressed(
            node_file,
            prediction=pred.cpu().numpy().astype(np.int16),
            certified=certified.cpu().numpy(),
            full_prediction=full_pred.cpu().numpy().astype(np.int16),
        )
        result["node_output_file"] = str(node_file)

    del H2, B, pred, certified
    cleanup_cuda()
    return result

# %% [notebook code cell 13]
# Execute the real-data certificate sweep and checkpoint after every rank.
if RUN_CERTIFICATE_SWEEP:
    sweep_start = time.perf_counter()
    for m in ranks_to_run:
        print("\n" + "=" * 80)
        print(f"Running rank {m}/{rank} on {DATASET}")
        rank_result = evaluate_rank(m)
        run_results["sweep"].append(rank_result)
        run_results["sweep_walltime_s_so_far"] = time.perf_counter() - sweep_start
        write_checkpoint(run_results)
        print(json.dumps(rank_result, indent=2))
else:
    print("Certificate sweep disabled.")

run_results["completed"] = True
run_results["completed_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
run_results["final_gpu_memory"] = gpu_memory_mib()
write_checkpoint(run_results)
print("\nCheckpoint written:", CHECKPOINT_JSON)

# %% [notebook code cell 14]
# Tables and decisive summaries.
sweep_df = pd.DataFrame(run_results["sweep"])
if not sweep_df.empty:
    columns = [
        "rank",
        "rank_fraction_of_numerical_rank_pct",
        "accuracy",
        "ogb_test_accuracy",
        "agreement_with_full_pct",
        "certified_coverage_pct",
        "certificate_precision_pct",
        "false_certified_count",
        "relative_final_F",
        "aggregate_over_tail",
        "max_abs_final_error",
        "rank_walltime_s",
        "rank_peak_gpu_MiB",
    ]
    display(sweep_df[columns])
    sweep_df.to_json(RUN_DIR / "rank_sweep_full.json", orient="records", indent=2)

    flat_rows = []
    for row in run_results["sweep"]:
        flat = {k: v for k, v in row.items() if not isinstance(v, dict)}
        for split_name, value in row["accuracy"].items():
            flat[f"accuracy_{split_name}"] = value
        for split_name, value in row["certified_coverage_by_split_pct"].items():
            flat[f"certified_coverage_{split_name}_pct"] = value
        flat_rows.append(flat)
    pd.DataFrame(flat_rows).to_csv(RUN_DIR / "rank_sweep.csv", index=False)

    exact_row = next(row for row in run_results["sweep"] if row["rank"] == rank)
    print("\nExact numerical-rank reproduction:")
    print("  max abs final-logit error:", exact_row["max_abs_final_error"])
    print("  prediction agreement:", exact_row["agreement_with_full_pct"], "%")
    print("  certified coverage:", exact_row["certified_coverage_pct"], "%")
    print("  false certificates:", exact_row["false_certified_count"])

    near_80 = min(run_results["sweep"], key=lambda row: abs(row["rank_fraction_of_numerical_rank_pct"] - 80.0))
    print("\nNearest 80%-rank point:")
    print(json.dumps(near_80, indent=2))

# %% [notebook code cell 15]
# Figures. Each metric gets its own figure for legibility.
if not sweep_df.empty:
    x = sweep_df["rank_fraction_of_numerical_rank_pct"]

    plt.figure(figsize=(7.5, 4.5))
    plt.semilogy(
        np.arange(1, len(spectrum_np) + 1),
        spectrum_np / spectrum_np[0],
        marker="o",
        markersize=3,
    )
    plt.axhline(RANK_TOL, linestyle="--")
    plt.axvline(rank, linestyle=":")
    plt.xlabel("Singular-value index")
    plt.ylabel("Singular value / largest")
    plt.title(f"{DATASET}: complete snapshot singular spectrum")
    plt.tight_layout()
    plt.savefig(RUN_DIR / "singular_spectrum.png", dpi=180)
    plt.show()

    plt.figure(figsize=(7.5, 4.5))
    test_accuracy = [100.0 * row["accuracy"]["test"] for row in run_results["sweep"]]
    plt.plot(x, test_accuracy, marker="o", label="Reduced test accuracy")
    plt.axhline(100.0 * full_accuracy["test"], linestyle="--", label="Full SGC")
    plt.xlabel("Retained numerical rank (%)")
    plt.ylabel("Test accuracy (%)")
    plt.title(f"{DATASET}: accuracy versus retained rank")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RUN_DIR / "test_accuracy_vs_rank.png", dpi=180)
    plt.show()

    plt.figure(figsize=(7.5, 4.5))
    plt.plot(x, sweep_df["agreement_with_full_pct"], marker="o", label="Empirical agreement")
    plt.plot(x, sweep_df["certified_coverage_pct"], marker="s", label="Certified agreement")
    plt.xlabel("Retained numerical rank (%)")
    plt.ylabel("Nodes (%)")
    plt.title(f"{DATASET}: full-model agreement and certified coverage")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RUN_DIR / "certificate_coverage_vs_rank.png", dpi=180)
    plt.show()

    ratio_df = sweep_df.dropna(subset=["aggregate_over_tail"])
    if not ratio_df.empty:
        plt.figure(figsize=(7.5, 4.5))
        plt.plot(
            ratio_df["rank_fraction_of_numerical_rank_pct"],
            ratio_df["aggregate_over_tail"],
            marker="o",
        )
        plt.axhline(1.0, linestyle="--")
        plt.axhline(HORIZON_FACTOR_RHO1, linestyle=":")
        plt.xlabel("Retained numerical rank (%)")
        plt.ylabel("Realized aggregate error / universal lower bound")
        plt.title(f"{DATASET}: distance from the best possible rank-m error")
        plt.tight_layout()
        plt.savefig(RUN_DIR / "optimality_ratio_vs_rank.png", dpi=180)
        plt.show()

# %% [notebook code cell 16]
# Create a concise human-readable summary and package all outputs.
def pct(value):
    return f"{100.0 * value:.4f}%"

summary_lines = [
    f"# GNN-MOR benchmark: {DATASET}",
    "",
    "- Synthetic data used: **no**",
    f"- Nodes/classes: {n:,} / {classes}",
    f"- Full SGC test accuracy: {pct(full_accuracy_ogb['test'])}",
    f"- Numerical snapshot rank: {rank}/{class_width_ceiling} at relative tolerance {RANK_TOL:g}",
    f"- GPU: {GPU_NAME} ({GPU_GIB:.1f} GiB)",
    "",
]

if run_results["sweep"]:
    exact_row = next(row for row in run_results["sweep"] if row["rank"] == rank)
    near_80 = min(run_results["sweep"], key=lambda row: abs(row["rank_fraction_of_numerical_rank_pct"] - 80.0))
    summary_lines += [
        "## Exact numerical-rank result",
        "",
        f"- Maximum absolute logit error: `{exact_row['max_abs_final_error']:.6e}`",
        f"- Prediction agreement: `{exact_row['agreement_with_full_pct']:.6f}%`",
        f"- Certified coverage: `{exact_row['certified_coverage_pct']:.6f}%`",
        f"- False certificates: `{exact_row['false_certified_count']}`",
        "",
        "## Nearest 80%-rank result",
        "",
        f"- Rank: `{near_80['rank']}` ({near_80['rank_fraction_of_numerical_rank_pct']:.3f}% of numerical rank)",
        f"- Test accuracy: `{100.0 * near_80['accuracy']['test']:.6f}%`",
        f"- Full-model agreement: `{near_80['agreement_with_full_pct']:.6f}%`",
        f"- Certified coverage: `{near_80['certified_coverage_pct']:.6f}%`",
        f"- Aggregate error / universal lower bound: `{near_80['aggregate_over_tail']}`",
        "",
    ]

summary_lines += [
    "## Files",
    "",
    "- `results_checkpoint.json`: complete structured results",
    "- `rank_sweep.csv`: flattened rank sweep",
    "- `singular_values.csv` and `.npy`: complete spectrum",
    "- PNG figures: spectrum, accuracy, certification, and optimality",
]

summary_path = RUN_DIR / "SUMMARY.md"
summary_path.write_text("\n".join(summary_lines) + "\n")

# Final non-checkpoint result name.
final_json = RUN_DIR / f"{DATASET.replace('-', '_')}_independent_results.json"
final_json.write_text(json.dumps(run_results, indent=2, default=json_default))

zip_base = OUTPUT_ROOT / RUN_DIR.name
zip_path = Path(shutil.make_archive(str(zip_base), "zip", root_dir=RUN_DIR))
print("Summary:", summary_path)
print("Final JSON:", final_json)
print("Result ZIP:", zip_path)
print(f"ZIP size: {zip_path.stat().st_size / 2**20:.2f} MiB")

if AUTO_DOWNLOAD_RESULT_ZIP:
    try:
        from google.colab import files
        files.download(str(zip_path))
    except Exception as exc:
        warnings.warn(f"Automatic download failed: {exc}")
else:
    print("Set AUTO_DOWNLOAD_RESULT_ZIP=True and rerun this cell, or download the ZIP from the file browser.")
