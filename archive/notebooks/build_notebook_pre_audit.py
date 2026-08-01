"""Builds gnn_mor_scale_colab.ipynb programmatically. Every code cell is
syntax-checked with compile() before the notebook is written."""
import argparse
import json
from pathlib import Path

MD = []
CODE = []

MD_HARDWARE = """# GNN-MOR v0.1s: scale rungs S1 and S2 (Colab)

Moment-matched reduction of trained linear GNNs, scaled to OGB graphs.
Companion to the sandbox package (REGISTRATION-SCALE.md, S0 = Pubmed).

## What GPU you need

- SMOKE (synthetic, n=3000): any runtime, CPU is fine, about 30 seconds.
  Run this first to validate the notebook end to end before spending GPU
  time.
- ogbn-arxiv (S1, the barred rung): a free-tier T4 (16 GB) is sufficient.
  Peak device memory is about 8 GB in float64. Estimated 5 to 10 minutes on
  T4, 15 to 25 minutes on CPU only. High-RAM not required.
- ogbn-products (S2, exploratory rung): A100 40 GB plus the High-RAM CPU
  runtime. The H3 basis block alone is about 11 GB in float64 and the graph
  another 1.5 GB. Do not attempt on T4. Estimated 20 to 40 minutes.

Runtime menu: Runtime, then Change runtime type, then select the GPU tier.

## Precision policy

All barred quantities run in float64. float32 is not permitted for any bar
(the exactness bars are float64-scaled). This is why the T4 estimate is
minutes, not seconds; T4 float64 throughput is low but the FLOP counts here
are modest.

## Determinism note

GPU sparse kernels are not guaranteed bit-deterministic. The determinism
cell below REPORTS the outcome of a full rerun rather than assuming it.
For a bit-exact check, set DEVICE_OVERRIDE = "cpu" in the config cell and
rerun (slower)."""

MD_REGISTRATION = """## Registration (frozen 2026-07-28 21:36 UTC, amended 21:38 UTC, before any S1/S2 numbers)

Do not edit the bars in this cell or the gates cell after the first run
cell has executed. If a change is needed, declare a labeled amendment in
this cell with a timestamp and a reason, and keep prior results.

Spec carried from v0.1/R1: K=2; trainer L-BFGS maxiter 300, ftol 1e-15,
gtol 1e-10, zero init, wd 1e-4, single-scalar RMS design normalization;
seed 434343; A_hat symmetric normalized with self loops, deduplicated;
teleport ladder a in {0.05, 0.1, 0.15, 0.2, 0.3, 0.5}, barred rungs
a >= 0.1; rank tolerance 1e-10 relative; q_H3 = 24 for arxiv, 12 for
products (memory, disclosed). AMENDMENT-S1: OGB features are signed
embeddings, so row normalization is skipped for S1/S2 (S0 Pubmed kept it).
Uniform truncation rule: r* = ceil(0.8 x exact rank).

Clauses for S1 (ogbn-arxiv), evaluated by the gates cell:

- C-S1a: reduced vs full logits, max abs deviation over ALL nodes <= 1e-8.
  KILL > 1e-6.
- C-S1b: argmax agreement = 100.000 percent.
- C-S1c: compression n / rank >= 500x.
- C-S2a: test accuracy at r* >= full minus 1.0 pp. A FAIL is the expected
  scale trend of the v0.1 truncation weakness, informative, not a kill.
- C-S2b: Krylov relF at test ports at r* <= 1/10 of the random-basis
  control. FLOOR: void if control < 1e-2.
- C-S3a: max over barred rungs of relative Frobenius propagation error
  <= 1e-3 AND per-rung agreement >= 99.5 percent. KILL if any barred rung
  < 98 percent. a = 0.05 is diagnostic, unbarred.
- C-S3b: reduced matvecs (q_eff x C accounting) <= 1/3 of CG
  equal-accuracy matvecs over barred rungs.

S2 (ogbn-products) is EXPLORATORY: identical quantities are computed and
reported with no pass/fail. Resolvent reference for S1/S2 is float64 CG to
relative residual 1e-12 (sparse LU fill-in is not assumed at this scale)."""

C_INSTALL = "%pip install -q ogb\n"

C_SETUP = '''import json, math, time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
import torch

SEED = 434343
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True, warn_only=True)
DT = torch.float64

DEVICE_OVERRIDE = None   # set to "cpu" for a bit-exact determinism check
dev = torch.device(DEVICE_OVERRIDE or ("cuda" if torch.cuda.is_available() else "cpu"))
gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "none"
print("device:", dev, "|", gpu_name)
if dev.type == "cuda":
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print("gpu memory: %.1f GB" % total_gb)
'''

C_CONFIG = '''# ---- config (registered constants; do not tune after running) ----
DATASET = "smoke"   # "smoke" -> "ogbn-arxiv" (S1, barred) -> "ogbn-products" (S2, exploratory)

K = 2
ALPHAS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
BARRED = [a for a in ALPHAS if a >= 0.1]
RANK_TOL = 1e-10
WD, MAXITER = 1e-4, 300
Q_H3 = 12 if DATASET == "ogbn-products" else 24
EXPLORATORY = (DATASET == "ogbn-products")

if DATASET == "ogbn-products":
    ok_gpu = dev.type == "cuda" and torch.cuda.get_device_properties(0).total_memory > 30e9
    if not ok_gpu:
        print("WARNING: ogbn-products is registered for A100 40 GB + High-RAM only.")
        print("Current device does not meet that tier. Expect out-of-memory.")
print("dataset:", DATASET, "| q_h3:", Q_H3, "| exploratory:", EXPLORATORY)
'''

C_DATA = '''def build_a_hat(edge_index, n):
    A = sp.coo_matrix((np.ones(edge_index.shape[1]), (edge_index[0], edge_index[1])),
                      shape=(n, n)).tocsr()
    A = A + A.T
    A.data[:] = 1.0
    A.setdiag(0)
    A.eliminate_zeros()
    A = A + sp.eye(n, format="csr")
    d = np.asarray(A.sum(axis=1)).ravel()
    dinv = 1.0 / np.sqrt(d)
    return sp.csr_matrix(sp.diags(dinv) @ A @ sp.diags(dinv))

if DATASET == "smoke":
    n, C, dfeat = 3000, 5, 32
    rng = np.random.default_rng(SEED)
    y = rng.integers(0, C, n)
    p_in, p_out = 0.010, 0.001
    blocks = [[p_in if i == j else p_out for j in range(C)] for i in range(C)]
    rows, cols = [], []
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < blocks[y[i]][y[j]]:
                rows += [i, j]; cols += [j, i]
    ei = np.array([rows, cols])
    X = rng.standard_normal((n, dfeat)) * 0.1
    centers = rng.standard_normal((C, dfeat))
    X = X + centers[y]                      # signed features, like OGB
    itr = np.sort(rng.permutation(n)[:300])
    rest = np.setdiff1d(np.arange(n), itr)
    iva, ite = np.sort(rest[:300]), np.sort(rest[300:])
else:
    from ogb.nodeproppred import NodePropPredDataset
    dso = NodePropPredDataset(name=DATASET)
    graph, labels = dso[0]
    split = dso.get_idx_split()
    n = graph["num_nodes"]
    y = labels.reshape(-1).astype(np.int64)
    ei = graph["edge_index"]
    X = np.asarray(graph["node_feat"], dtype=np.float64)  # AMENDMENT-S1: no row normalization
    itr, iva, ite = split["train"], split["valid"], split["test"]
    C = int(y.max() + 1)

A_hat = build_a_hat(ei, n)
X = np.asarray(X, dtype=np.float64)
A_t = torch.sparse_csr_tensor(
    torch.from_numpy(A_hat.indptr).to(torch.int64),
    torch.from_numpy(A_hat.indices).to(torch.int64),
    torch.from_numpy(A_hat.data), size=(n, n), dtype=DT, device=dev)
print(DATASET, "| n", n, "| d", X.shape[1], "| classes", C,
      "| edges (sym, no loops)", (A_hat.nnz - n) // 2,
      "| train/val/test", len(itr), len(iva), len(ite))
'''

cells_part1 = [
    ("md", MD_HARDWARE),
    ("md", MD_REGISTRATION),
    ("code", C_INSTALL),
    ("code", C_SETUP),
    ("code", C_CONFIG),
    ("code", C_DATA),
]

if __name__ == "__main__":
    print("part 1 defines", len(cells_part1), "cells")

C_PIPELINE = '''# ---- pipeline (mirrors the verified S0 numpy implementation, torch float64) ----
import os

def spmm(M):
    return torch.matmul(A_t, M)

def mv(v):
    return torch.matmul(A_t, v.unsqueeze(1)).squeeze(1)

def train_softmax_np(F_np, yv, idx, Cn, wd=WD, maxiter=MAXITER):
    Ftr = np.asarray(F_np[idx], dtype=np.float64)
    s = float(np.sqrt((Ftr ** 2).mean()))
    s = s if s > 0 else 1.0
    Ftr = Ftr / s
    m, dd = Ftr.shape
    yl = yv[idx]
    Yoh = np.zeros((m, Cn)); Yoh[np.arange(m), yl] = 1.0
    def obj(w):
        W = w.reshape(dd, Cn)
        Z = Ftr @ W; Z = Z - Z.max(axis=1, keepdims=True)
        E = np.exp(Z); P = E / E.sum(axis=1, keepdims=True)
        loss = -np.log(P[np.arange(m), yl] + 1e-300).mean() + 0.5 * wd * (W * W).sum()
        G = Ftr.T @ (P - Yoh) / m + wd * W
        return loss, G.ravel()
    res = minimize(obj, np.zeros(dd * Cn), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=maxiter, ftol=1e-15, gtol=1e-10))
    return res.x.reshape(dd, Cn) / s

def acc_of(L_t, idx):
    ii = torch.from_numpy(np.asarray(idx)).to(dev)
    pred = L_t[ii].argmax(1).cpu().numpy()
    return float((pred == y[np.asarray(idx)]).mean())

def block_matrix_t(Z0_t, q):
    blocks = [Z0_t]
    for _ in range(q - 1):
        blocks.append(spmm(blocks[-1]))
    return torch.cat(blocks, dim=1)

def svd_basis_t(Kmat):
    U, s, _ = torch.linalg.svd(Kmat, full_matrices=False)
    rank = int((s > RANK_TOL * s[0]).sum().item())
    return U, s, rank

def reduced_logits_t(V, Z0_t):
    Ar = V.T @ spmm(V)
    R = V.T @ Z0_t
    for _ in range(K):
        R = Ar @ R
    return V @ R, Ar

def orth_cols(M, tol_abs):
    Q, R = torch.linalg.qr(M)
    keep = torch.abs(torch.diagonal(R)) > tol_abs
    return Q[:, keep]

def block_arnoldi_t(Z0_t, q):
    scale = torch.linalg.norm(Z0_t)
    V = orth_cols(Z0_t.clone(), RANK_TOL * scale)
    blocks = [V]; matvecs = 0; q_eff = 1
    for _ in range(q - 1):
        Wb = spmm(blocks[-1]); matvecs += blocks[-1].shape[1]
        for _p in range(2):
            Wb = Wb - V @ (V.T @ Wb)
        Wq = orth_cols(Wb, RANK_TOL * scale)
        if Wq.shape[1] == 0:
            break
        blocks.append(Wq); V = torch.cat([V, Wq], dim=1); q_eff += 1
    return V, q_eff, matvecs

def cg_reference(a, B_t, rtol=1e-12, cap=3000):
    Xs = torch.zeros_like(B_t)
    for j in range(B_t.shape[1]):
        b = B_t[:, j]
        x = torch.zeros_like(b)
        r = b - (x - (1 - a) * mv(x))
        p = r.clone(); rs = torch.dot(r, r)
        bn = torch.linalg.norm(b)
        for _ in range(cap):
            if torch.sqrt(rs) / bn <= rtol:
                break
            Mp = p - (1 - a) * mv(p)
            al = rs / torch.dot(p, Mp)
            x = x + al * p; r = r - al * Mp
            rs2 = torch.dot(r, r); p = r + (rs2 / rs) * p; rs = rs2
        Xs[:, j] = x
    return Xs

def cg_to_true_error(a, b, x_ref, target_rel, cap=5000):
    x = torch.zeros_like(b)
    r = b - (x - (1 - a) * mv(x)); matvecs = 1
    p = r.clone(); rs = torch.dot(r, r)
    refn = torch.linalg.norm(x_ref)
    for _ in range(cap):
        if torch.linalg.norm(x - x_ref) / refn <= target_rel:
            return matvecs, True
        Mp = p - (1 - a) * mv(p); matvecs += 1
        al = rs / torch.dot(p, Mp)
        x = x + al * p; r = r - al * Mp
        rs2 = torch.dot(r, r); p = r + (rs2 / rs) * p; rs = rs2
    return matvecs, bool((torch.linalg.norm(x - x_ref) / refn <= target_rel).item())
'''

C_RUN = '''def run_pipeline():
    t0 = time.time()
    out = dict(name=DATASET, n=int(n), classes=int(C))
    X_t = torch.from_numpy(X).to(dev, DT)
    P_t = X_t.clone()
    for _ in range(K):
        P_t = spmm(P_t)
    W = train_softmax_np(P_t.cpu().numpy(), y, itr, C)
    W_t = torch.from_numpy(W).to(dev, DT)
    L_full = P_t @ W_t
    out["sgc"] = dict(train=acc_of(L_full, itr), val=acc_of(L_full, iva),
                      test=acc_of(L_full, ite))
    Z0_t = X_t @ W_t

    U, s, rank = svd_basis_t(block_matrix_t(Z0_t, K + 1))
    V = U[:, :rank]
    L_red, _ = reduced_logits_t(V, Z0_t)
    out["s1"] = dict(rank=int(rank),
                     max_abs_dev=float((L_red - L_full).abs().max().item()),
                     agreement=float((L_red.argmax(1) == L_full.argmax(1)).double().mean().item()),
                     compression=float(n / rank))

    rstar = math.ceil(0.8 * rank)
    te = torch.from_numpy(np.asarray(ite)).to(dev)
    sweep = []
    for r in sorted(set([max(2, rank // 4), rank // 2, rstar, rank])):
        Lr, _ = reduced_logits_t(U[:, :r], Z0_t)
        relF = float((torch.linalg.norm((Lr - L_full)[te]) / torch.linalg.norm(L_full[te])).item())
        sweep.append(dict(r=int(r), test_acc=acc_of(Lr, ite), relF_test=relF))
    g = torch.from_numpy(
        np.random.default_rng(SEED + 1).standard_normal((n, rstar))).to(dev, DT)
    Qc, _ = torch.linalg.qr(g)
    Lc, _ = reduced_logits_t(Qc, Z0_t)
    out["s2"] = dict(rstar=int(rstar), sweep=sweep,
                     control_relF=float((torch.linalg.norm((Lc - L_full)[te])
                                         / torch.linalg.norm(L_full[te])).item()))

    Vh, q_eff, mvc = block_arnoldi_t(Z0_t, Q_H3)
    Ar = Vh.T @ spmm(Vh); Zr = Vh.T @ Z0_t
    I_r = torch.eye(Vh.shape[1], dtype=DT, device=dev)
    rungs, cg_total, cg_ok = [], 0, True
    for a in ALPHAS:
        Yref = a * cg_reference(a, Z0_t)
        Yred = a * (Vh @ torch.linalg.solve(I_r - (1 - a) * Ar, Zr))
        relF = float((torch.linalg.norm(Yred - Yref) / torch.linalg.norm(Yref)).item())
        rec = dict(alpha=a, relF=relF, barred=a >= 0.1,
                   agreement=float((Yred.argmax(1) == Yref.argmax(1)).double().mean().item()))
        if a >= 0.1:
            mv_rung = 0
            for j in range(C):
                m_j, ok = cg_to_true_error(a, Z0_t[:, j], Yref[:, j] / a, relF)
                mv_rung += m_j; cg_ok = cg_ok and ok
            rec["cg_matvecs"] = int(mv_rung); cg_total += mv_rung
        rungs.append(rec)
    out["s3"] = dict(q_eff=int(q_eff), r=int(Vh.shape[1]),
                     basis_matvecs_registered=int(q_eff * C),
                     basis_matvecs_measured=int(mvc),
                     cg_total_barred=int(cg_total),
                     cg_targets_reached=bool(cg_ok), rungs=rungs)
    out["meta"] = dict(seed=SEED, K=K, q_h3=Q_H3, device=str(dev), gpu=gpu_name,
                       dtype="float64", torch=torch.__version__,
                       numpy=np.__version__, dataset=DATASET,
                       amendment_s1="row normalization skipped for OGB features")
    out["walltime_s"] = round(time.time() - t0, 2)
    return out

RES = run_pipeline()
outdir = "/content" if os.path.isdir("/content") else "."
path = os.path.join(outdir, "gnn_mor_" + DATASET.replace("-", "_") + "_result.json")
json.dump(RES, open(path, "w"), indent=1)
print("written:", path, "| walltime", RES["walltime_s"], "s")
print("full model:", RES["sgc"], "| exact rank:", RES["s1"]["rank"],
      "| compression: %.0fx" % RES["s1"]["compression"])
'''

C_GATES = '''def gates(R, exploratory=EXPLORATORY):
    s1, s2, s3 = R["s1"], R["s2"], R["s3"]
    full = R["sgc"]["test"]
    acc_star = next(x["test_acc"] for x in s2["sweep"] if x["r"] == s2["rstar"])
    relF_star = next(x["relF_test"] for x in s2["sweep"] if x["r"] == s2["rstar"])
    barred = [g for g in s3["rungs"] if g["barred"]]
    rows = [
        ("C-S1a", "dev <= 1e-8 (KILL > 1e-6)", "%.3e" % s1["max_abs_dev"],
         s1["max_abs_dev"] <= 1e-8),
        ("C-S1b", "agreement = 100%", "%.3f%%" % (100 * s1["agreement"]),
         s1["agreement"] == 1.0),
        ("C-S1c", "compression >= 500x", "%.0fx (rank %d)" % (s1["compression"], s1["rank"]),
         s1["compression"] >= 500),
        ("C-S2a", "acc(r*) >= full - 1pp",
         "%.2f%% vs %.2f%% (r*=%d)" % (100 * acc_star, 100 * full, s2["rstar"]),
         acc_star >= full - 0.010000001),
        ("C-S2b", "relF <= control/10 (floor 1e-2)",
         "%.3e vs %.3e" % (relF_star, s2["control_relF"]),
         (s2["control_relF"] < 1e-2) or (relF_star <= s2["control_relF"] / 10)),
        ("C-S3a", "relF <= 1e-3, agree >= 99.5%",
         "relF %.3e, agree %.3f%%" % (max(g["relF"] for g in barred),
                                      100 * min(g["agreement"] for g in barred)),
         max(g["relF"] for g in barred) <= 1e-3
         and min(g["agreement"] for g in barred) >= 0.995),
        ("C-S3b", "matvecs <= CG/3",
         "%d vs CG %d%s" % (s3["basis_matvecs_registered"], s3["cg_total_barred"],
                            "" if s3["cg_targets_reached"] else " [CG cap hit]"),
         s3["basis_matvecs_registered"] <= s3["cg_total_barred"] / 3),
    ]
    tag = "EXPLORATORY, unbarred" if exploratory else "BARRED"
    print("=== " + R["name"] + " [" + tag + "] ===")
    for cid, bar, val, ok in rows:
        verdict = "----" if exploratory else ("PASS" if ok else "FAIL")
        print("%-6s %-4s %-44s [%s]" % (cid, verdict, val, bar))
    print("a=0.05 diagnostic relF: %.2e" % s3["rungs"][0]["relF"])
    if DATASET == "smoke":
        print("NOTE: smoke run is a plumbing check; the barred rung is ogbn-arxiv.")

gates(RES)
'''

C_DETERMINISM = '''RES2 = run_pipeline()
a = {k: v for k, v in RES.items() if k != "walltime_s"}
b = {k: v for k, v in RES2.items() if k != "walltime_s"}
same = json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
print("determinism (full rerun, wall time excluded):",
      "IDENTICAL" if same else "NOT bit-identical")
if not same:
    print("GPU sparse kernels can differ in last bits between runs.")
    print("For a bit-exact check set DEVICE_OVERRIDE = \\'cpu\\' in the config cell,")
    print("restart the runtime, and run all cells again.")
    print("s1 dev delta: %.3e" % abs(RES["s1"]["max_abs_dev"] - RES2["s1"]["max_abs_dev"]))
    print("s3 relF max delta: %.3e" % max(abs(x["relF"] - z["relF"])
          for x, z in zip(RES["s3"]["rungs"], RES2["s3"]["rungs"])))
'''

C_FIGURES = '''import matplotlib.pyplot as plt
s2p, s3p = RES["s2"], RES["s3"]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
ax = axes[0]
ax.plot([x["r"] for x in s2p["sweep"]], [100 * x["test_acc"] for x in s2p["sweep"]], "o-")
ax.axhline(100 * RES["sgc"]["test"], ls="--", c="k", lw=1)
ax.set_xlabel("reduced dimension r"); ax.set_ylabel("test accuracy (%)")
ax.set_title(RES["name"] + ": accuracy vs r (rank %d)" % RES["s1"]["rank"])
ax = axes[1]
ax.semilogy([g["alpha"] for g in s3p["rungs"]], [g["relF"] for g in s3p["rungs"]], "s-")
ax.axhline(1e-3, ls="--", c="r", lw=1); ax.axvline(0.1, ls=":", c="gray", lw=1)
ax.set_xlabel("teleport alpha"); ax.set_ylabel("relative Frobenius error")
ax.set_title("one basis, whole ladder")
ax = axes[2]
ax.bar([0], [s3p["basis_matvecs_registered"]], 0.5)
ax.bar([1], [s3p["cg_total_barred"]], 0.5)
ax.set_xticks([0, 1]); ax.set_xticklabels(["reduced", "CG equal acc"])
ax.set_ylabel("matrix-vector products"); ax.set_title("ladder cost, barred rungs")
fig.tight_layout(); plt.show()
'''

C_CLOSEOUT = '''print("Deviations and handoff")
print("- q_h3 used:", Q_H3, "(24 registered for arxiv, 12 for products)")
print("- AMENDMENT-S1: OGB features used without row normalization (signed embeddings)")
print("- dtype float64 on", str(dev), "| CG reference rtol 1e-12")
if RES["s3"].get("cg_targets_reached") is False:
    print("- NOTE: at least one CG equal-accuracy target hit the iteration cap; the")
    print("  cost comparison understates CG cost (conservative for the bar)")
print("- send the result JSON back for the audit:",
      "gnn_mor_" + DATASET.replace("-", "_") + "_result.json")
print("- workflow: smoke -> ogbn-arxiv (barred) -> optionally ogbn-products (A100)")
'''

MD_CLOSE = """## After running

Order of operations: run everything once with DATASET = "smoke" (30 seconds,
any runtime) to validate the plumbing, then set DATASET = "ogbn-arxiv",
restart the runtime, and run all cells for the barred S1 rung. The optional
S2 rung (DATASET = "ogbn-products") is exploratory and reported unbarred;
it requires the A100 40 GB High-RAM tier.

Send back the result JSON (and the gate cell output) for the audit. Both
rounds of the sandbox package plus this notebook's results go into the same
evidence chain; failures are reported at the same prominence as passes."""


def make_nb():
    cells = []
    def md(src):
        cells.append(dict(cell_type="markdown", metadata={}, source=src.splitlines(keepends=True)))
    def code(src):
        body = "".join(l for l in src.splitlines(keepends=True) if not l.lstrip().startswith("%"))
        compile(body, "<cell>", "exec")   # syntax gate
        cells.append(dict(cell_type="code", metadata={}, execution_count=None,
                          outputs=[], source=src.splitlines(keepends=True)))
    md(MD_HARDWARE)
    md(MD_REGISTRATION)
    code(C_INSTALL)
    code(C_SETUP)
    code(C_CONFIG)
    code(C_DATA)
    code(C_PIPELINE)
    code(C_RUN)
    code(C_GATES)
    code(C_DETERMINISM)
    code(C_FIGURES)
    code(C_CLOSEOUT)
    md(MD_CLOSE)
    nb = dict(nbformat=4, nbformat_minor=5,
              metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                            language_info=dict(name="python", version="3.11"),
                            colab=dict(provenance=[]), accelerator="GPU"),
              cells=cells)
    return nb


def parse_args():
    parser = argparse.ArgumentParser(description="Build the portable OGB Colab notebook")
    default = Path(__file__).resolve().parents[1] / "gnn_mor_scale_colab.ipynb"
    parser.add_argument("--out", type=Path, default=default)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    notebook = make_nb()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print("notebook written:", args.out, "| cells:", len(notebook["cells"]))
