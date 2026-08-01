"""Run the matched-state-dimension comparison with portable paths.

Legacy ConvMatch-lite v1 results are invalid. The corrected version-safe v2
surrogate is opt-in and writes a distinct ``_cmlv2`` result file.
"""
import argparse
import heapq
import json
import math
import os
import time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.cluster.vq import kmeans2
from scipy.sparse.linalg import svds

from data import load_cora, load_lastfm, load_pubmed, SEED
from core import train_softmax, propagate, block_matrix, svd_basis
from paths import DATA_DIR, LABEL_CACHE_DIR, RESULTS_DIR

K = 2
R0 = dict(cora=18, lastfm=51, pubmed=6)


def pca32(X, seed_off):
    v0 = np.random.default_rng(SEED + seed_off).standard_normal(min(X.shape))
    _, s, vt = svds(sp.csr_matrix(X, dtype=np.float64), k=32, v0=v0)
    return np.asarray(X @ vt[np.argsort(-s)].T)


def metrics(L_approx, L_full, y, ite):
    d = L_approx[ite] - L_full[ite]
    return dict(acc=float((L_approx[ite].argmax(1) == y[ite]).mean()),
                agree=float((L_approx[ite].argmax(1) == L_full[ite].argmax(1)).mean()),
                relF=float(np.linalg.norm(d) / np.linalg.norm(L_full[ite])))


# ---------- partitions ----------
def part_random(n, m, seed_off):
    rng = np.random.default_rng(SEED + seed_off)
    lab = rng.integers(0, m, n)
    lab[rng.permutation(n)[:m]] = np.arange(m)      # ensure nonempty
    return lab


def fix_empty(lab, m, ref):
    for c in np.setdiff1d(np.arange(m), np.unique(lab)):
        big = np.bincount(lab, minlength=m).argmax()
        members = np.where(lab == big)[0]
        far = members[np.argmax(np.linalg.norm(ref[members] - ref[members].mean(0), axis=1))]
        lab[far] = c
    return lab


def part_kmeans(ref32, m, seed_off):
    _, lab = kmeans2(ref32, m, minit="++", seed=SEED + seed_off, iter=15)
    return fix_empty(lab, m, ref32)


def part_hec(A_bin, n, targets):
    """Deterministic unweighted edge contraction at each target size.

    The historical registration called this weighted heavy-edge contraction,
    but the implementation receives a binarized adjacency. Release claims and
    figures label it as an unweighted control.
    """
    A_coo = sp.coo_matrix(sp.triu(A_bin, k=1))
    order = np.lexsort((A_coo.col, A_coo.row, -A_coo.data))
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    comps = n
    out = {}
    ti = sorted(targets, reverse=True)
    for idx in order:
        if not ti:
            break
        u, v = find(A_coo.row[idx]), find(A_coo.col[idx])
        if u != v:
            parent[u] = v
            comps -= 1
            if ti and comps == ti[0]:
                roots = np.array([find(i) for i in range(n)])
                _, lab = np.unique(roots, return_inverse=True)
                out[comps] = lab.copy()
                ti.pop(0)
    while ti:                                        # graph disconnected: merge arbitrary roots
        roots = np.array([find(i) for i in range(n)])
        uniq = np.unique(roots)
        parent[uniq[0]] = uniq[1]
        comps -= 1
        if comps == ti[0]:
            roots = np.array([find(i) for i in range(n)])
            _, lab = np.unique(roots, return_inverse=True)
            out[comps] = lab.copy()
            ti.pop(0)
    return out


def part_convmatch_lite(A_bin, sig, gamma, targets, *, return_stats=False):
    """Greedy edge contraction with version-safe lazy priority updates.

    The legacy implementation validated the versions of the *original* edge
    endpoints rather than their current disjoint-set roots.  It could therefore
    accept an obsolete cost after a merge.  This implementation only accepts a
    heap entry when both endpoints are still roots with matching versions.

    This remains a documented ``lite`` surrogate, not the released CONVMATCH
    implementation.  Disconnected components use a deterministic nearest-signal
    fallback rather than a random merge.
    """
    n = sig.shape[0]
    parent = np.arange(n)
    weights = np.maximum(gamma.copy().astype(np.float64), 1e-15)
    weighted_sums = sig * weights[:, None]
    version = np.zeros(n, dtype=np.int64)

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return int(node)

    def cost(left, right):
        mean_left = weighted_sums[left] / weights[left]
        mean_right = weighted_sums[right] / weights[right]
        ward_weight = weights[left] * weights[right] / (weights[left] + weights[right])
        return float(ward_weight * np.abs(mean_left - mean_right).sum())

    heap = []
    seen = set()

    def push_current(left, right):
        left, right = find(left), find(right)
        if left == right:
            return
        if left > right:
            left, right = right, left
        key = (left, right, int(version[left]), int(version[right]))
        if key in seen:
            return
        seen.add(key)
        heapq.heappush(
            heap,
            (cost(left, right), left, right, int(version[left]), int(version[right])),
        )

    upper = sp.coo_matrix(sp.triu(A_bin, k=1))
    for row, col in zip(upper.row, upper.col):
        push_current(int(row), int(col))

    components = n
    snapshots = {}
    pending = sorted(set(int(t) for t in targets), reverse=True)
    stale_pops = 0
    accepted_merges = 0
    fallback_merges = 0

    while pending:
        if heap:
            _, left, right, left_version, right_version = heapq.heappop(heap)
            current_left, current_right = find(left), find(right)
            valid = (
                current_left == left
                and current_right == right
                and current_left != current_right
                and version[left] == left_version
                and version[right] == right_version
            )
            if not valid:
                stale_pops += 1
                if current_left != current_right:
                    push_current(current_left, current_right)
                continue
            merge_from, merge_into = left, right
        else:
            roots = np.array(sorted({find(i) for i in range(n)}), dtype=int)
            if roots.size < 2:
                raise RuntimeError("no pair remains before all requested targets were reached")
            # Fallback is only used between disconnected components.  Choose the
            # deterministic nearest pair in signature space, breaking ties by id.
            best = None
            for offset, left in enumerate(roots[:-1]):
                mean_left = weighted_sums[left] / weights[left]
                remaining = roots[offset + 1:]
                means = weighted_sums[remaining] / weights[remaining, None]
                distances = np.abs(means - mean_left).sum(axis=1)
                index = int(np.argmin(distances))
                right = int(remaining[index])
                candidate = (float(distances[index]), int(left), right)
                if best is None or candidate < best:
                    best = candidate
            _, merge_from, merge_into = best
            fallback_merges += 1

        parent[merge_from] = merge_into
        version[merge_from] += 1
        weighted_sums[merge_into] += weighted_sums[merge_from]
        weights[merge_into] += weights[merge_from]
        version[merge_into] += 1
        components -= 1
        accepted_merges += 1

        if components == pending[0]:
            roots = np.array([find(i) for i in range(n)])
            _, labels = np.unique(roots, return_inverse=True)
            snapshots[components] = labels.copy()
            pending.pop(0)

    stats = {
        "algorithm": "convmatch_lite_v2_version_safe",
        "accepted_merges": int(accepted_merges),
        "stale_heap_entries_rejected": int(stale_pops),
        "deterministic_fallback_merges": int(fallback_merges),
    }
    return (snapshots, stats) if return_stats else snapshots


def coarse_serve(lab, m, A_bin, X, W, gamma, K):
    n = A_bin.shape[0]
    C = sp.csr_matrix((np.ones(n), (np.arange(n), lab)), shape=(n, m))
    Ac = (C.T @ A_bin @ C).tolil()
    Ac.setdiag(np.asarray(Ac.diagonal()).ravel() + 1.0)  # self loops
    Ac = sp.csr_matrix(Ac)
    d = np.asarray(Ac.sum(1)).ravel()
    dinv = 1.0 / np.sqrt(np.maximum(d, 1e-12))
    Ahc = sp.csr_matrix(sp.diags(dinv) @ Ac @ sp.diags(dinv))
    gw = gamma / np.maximum(np.bincount(lab, weights=gamma, minlength=m)[lab], 1e-12)
    E = sp.csr_matrix((gw, (lab, np.arange(n))), shape=(m, n))
    EX = E @ X
    Xc = np.asarray(EX.todense()) if sp.issparse(EX) else np.asarray(EX)
    Pc = Xc
    for _ in range(K):
        Pc = Ahc @ Pc
    return np.asarray(Pc @ W)[lab]                   # lifted logits, n x C


def weighted_kmeans(Xb, gamma, c, seed_off, iters=15, ckpt=None):
    """Registered spec unchanged (kmeans2 ++ seed, 15 EM iters). ckpt makes the
    state resumable across calls: lab after init and after each iter is saved;
    resume recomputes centers from lab, which is exactly what the loop does."""
    import os
    start = 0
    lab = None
    if ckpt:
        for it in range(iters, -1, -1):
            p = f"{ckpt}_it{it}.npy"
            if os.path.exists(p):
                lab = np.load(p)
                start = it
                break
    if lab is None:
        rng = np.random.default_rng(SEED + seed_off)
        n0 = Xb.shape[0]
        x2 = (Xb * Xb).sum(1)
        centers = [int(rng.integers(n0))]
        dmin = np.maximum(x2 + x2[centers[0]] - 2 * (Xb @ Xb[centers[0]]), 0.0)
        for _ in range(c - 1):
            p = dmin / max(dmin.sum(), 1e-300)
            nxt = int(rng.choice(n0, p=p))
            centers.append(nxt)
            d_new = np.maximum(x2 + x2[nxt] - 2 * (Xb @ Xb[nxt]), 0.0)
            dmin = np.minimum(dmin, d_new)
        cent0 = Xb[np.array(centers)]
        d2 = (Xb * Xb).sum(1)[:, None] - 2 * Xb @ cent0.T + (cent0 * cent0).sum(1)[None, :]
        lab = fix_empty(d2.argmin(1), c, Xb)
        if ckpt:
            np.save(f"{ckpt}_it0.npy", lab)
    nrows = Xb.shape[0]
    Xb2 = (Xb * Xb).sum(1)[:, None]
    for it in range(start, iters):
        wsum = np.bincount(lab, weights=gamma, minlength=c)
        Wm = sp.csr_matrix((gamma, (lab, np.arange(nrows))), shape=(c, nrows))
        cent = np.asarray(Wm @ Xb) / np.maximum(wsum, 1e-12)[:, None]
        d2 = Xb2 - 2 * Xb @ cent.T + (cent * cent).sum(1)[None, :]
        lab = fix_empty(d2.argmin(1), c, Xb)
        if ckpt:
            np.save(f"{ckpt}_it{it + 1}.npy", lab)
    return lab


def vng_serve(lab, c, A_hat, X, W, S_idx, te_idx, K):
    A_SS = sp.csr_matrix(A_hat[np.ix_(S_idx, S_idx)])
    a = sp.csr_matrix(A_hat[np.ix_(te_idx, S_idx)])
    abar = sp.csr_matrix(A_hat[np.ix_(te_idx, te_idx)])
    X_S = np.asarray(X[S_idx].todense() if sp.issparse(X) else X[S_idx])
    Xbar = np.hstack([X_S, np.asarray(A_SS @ X_S)])
    gamma = np.asarray(A_SS.sum(0)).ravel()
    gw = gamma / np.maximum(np.bincount(lab, weights=gamma, minlength=c)[lab], 1e-12)
    E = sp.csr_matrix((gw, (lab, np.arange(len(S_idx)))), shape=(c, len(S_idx)))
    Xvr = np.asarray(E @ X_S)
    P = np.asarray(E @ Xbar)
    Q = np.asarray(E @ (A_SS @ Xbar))
    Avr = Q @ np.linalg.pinv(P)                      # their Thm 1 at full rank k=c
    Pi = sp.csr_matrix((np.ones(len(S_idx)), (np.arange(len(S_idx)), lab)),
                       shape=(len(S_idx), c))
    avr = np.asarray((a @ Pi).todense())
    XteW = np.asarray(X[te_idx] @ W) if sp.issparse(X) else X[te_idx] @ W
    XvrW = Xvr @ W
    L_te = avr @ (Avr @ XvrW) + np.asarray(abar @ (avr @ XvrW))         + np.asarray(abar @ np.asarray(abar @ XteW))
    return L_te                                      # test rows only


def cached_labels(name, method, builder, targets, cache_dir=LABEL_CACHE_DIR):
    """Load or construct cached partitions under a caller-selected directory."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    todo = [m for m in targets if not (cache_dir / f"{name}_{method}_{m}.npy").exists()]
    if todo:
        labels = builder(sorted(todo))
        for m, lab in labels.items():
            np.save(cache_dir / f"{name}_{method}_{m}.npy", lab)
    return {m: np.load(cache_dir / f"{name}_{method}_{m}.npy") for m in targets}


def run_graph(ds, do_convmatch=False, m_only=None, do_a=True, do_b=True,
              cache_dir=LABEL_CACHE_DIR):
    name, A, X, y = ds["name"], ds["A_hat"], ds["X"], ds["y"]
    itr, ite = ds["idx_train"], ds["idx_test"]
    n = A.shape[0]
    C = int(y.max() + 1)
    P = propagate(A, X, K)
    W = train_softmax(P, y, itr, C)
    L_full = np.asarray(P @ W)
    Z0 = np.asarray(X @ W)
    U, s, rank = svd_basis(block_matrix(A, Z0, K + 1))
    assert rank == R0[name], f"rank drift {rank} vs {R0[name]}"
    r0 = rank
    M = sorted(set([math.ceil(r0 / 2), math.ceil(0.8 * r0), r0, 2 * r0,
                    math.ceil(0.01 * n), math.ceil(0.02 * n), math.ceil(0.05 * n)]))
    A_bin = sp.csr_matrix(A.copy())
    A_bin.setdiag(0)
    A_bin.eliminate_zeros()
    A_bin.data[:] = 1.0
    gamma = np.asarray(A.sum(0)).ravel()
    ref32 = pca32(propagate(A, X, K), 11)
    sig32 = pca32(A @ X, 12)
    S_idx = np.setdiff1d(np.arange(n), ite)
    A_SS_g = sp.csr_matrix(A[np.ix_(S_idx, S_idx)])
    X_S_g = np.asarray(X[S_idx].todense())
    Xbar_S = np.hstack([X_S_g, np.asarray(A_SS_g @ X_S_g)])
    gamma_S = np.asarray(A_SS_g.sum(0)).ravel()
    out = dict(
        name=name,
        n=n,
        r0=r0,
        M=M,
        full=dict(test=float((L_full[ite].argmax(1) == y[ite]).mean())),
        convmatch_lite_included=bool(do_convmatch),
        convmatch_lite_version=("v2_version_safe" if do_convmatch else None),
    )

    mB = math.ceil(0.05 * n)
    MA = [m for m in M if (m_only is None or m in m_only)] if do_a else []
    need = sorted(set(M + [mB]))     # cache all targets in one contraction pass
    t0 = time.time()
    hec_labs = cached_labels(
        name, "hec", lambda t: part_hec(A_bin, n, t), need, cache_dir=cache_dir
    )
    print(f"[{name}] hec labels {time.time()-t0:.1f}s", flush=True)
    t0 = time.time()
    cm_labs = cached_labels(
        name,
        "cml_v2",
        lambda t: part_convmatch_lite(A_bin, sig32, gamma, t),
        need,
        cache_dir=cache_dir,
    ) if do_convmatch else {}
    print(f"[{name}] convmatch labels {time.time()-t0:.1f}s", flush=True)

    res = {}
    for m in MA:
        t0 = time.time()
        row = {}
        # GNN-MOR has no reason to allocate numerical-null directions beyond
        # the selected trajectory rank.  For dimension-budget sweeps we cap its
        # actual recurrence at min(m, r0) and record the executed dimension.
        gnn_dimension = min(int(m), int(r0))
        Vm = U[:, :gnn_dimension]
        Ar = Vm.T @ (A @ Vm)
        R = Vm.T @ Z0
        for _ in range(K):
            R = Ar @ R
        row["gnnmor"] = metrics(Vm @ R, L_full, y, ite)
        row["gnnmor"]["actual_dimension"] = gnn_dimension
        row["random"] = metrics(coarse_serve(part_random(n, m, 21 + m), m, A_bin, X, W, gamma, K), L_full, y, ite)
        row["random"]["actual_dimension"] = int(m)
        row["kmeansP"] = metrics(coarse_serve(part_kmeans(ref32, m, 31 + m), m, A_bin, X, W, gamma, K), L_full, y, ite)
        row["kmeansP"]["actual_dimension"] = int(m)
        row["hec"] = metrics(coarse_serve(hec_labs[m], m, A_bin, X, W, gamma, K), L_full, y, ite)
        row["hec"]["actual_dimension"] = int(m)
        if do_convmatch:
            row["convmatch_lite"] = metrics(coarse_serve(cm_labs[m], m, A_bin, X, W, gamma, K), L_full, y, ite)
            row["convmatch_lite"]["actual_dimension"] = int(m)
        c = min(m, len(S_idx))
        lab_v = weighted_kmeans(Xbar_S, gamma_S, c, 41 + m,
                                ckpt=str(Path(cache_dir) / f"{name}_vng_{m}"))
        L_te = vng_serve(lab_v, c, A, X, W, S_idx, ite, K)
        Lv = L_full.copy()
        Lv[ite] = L_te
        row["vng"] = metrics(Lv, L_full, y, ite)
        row["vng"]["actual_dimension"] = int(c)
        res[int(m)] = row
        print(f"[{name}] m={m} done {time.time()-t0:.1f}s", flush=True)
    out["arenaA"] = res
    if not do_b:
        return out

    arenaB = {}
    for meth, lab in [("random", part_random(n, mB, 61)),
                      ("kmeansP", part_kmeans(ref32, mB, 62)),
                      ("hec", hec_labs[mB])] + ([("convmatch_lite", cm_labs[mB])] if do_convmatch else []):
        Cmat = sp.csr_matrix((np.ones(n), (np.arange(n), lab)), shape=(n, mB))
        Ac = (Cmat.T @ A_bin @ Cmat).tolil()
        Ac.setdiag(np.asarray(Ac.diagonal()).ravel() + 1.0)
        Ac = sp.csr_matrix(Ac)
        d = np.asarray(Ac.sum(1)).ravel()
        dinv = 1.0 / np.sqrt(np.maximum(d, 1e-12))
        Ahc = sp.csr_matrix(sp.diags(dinv) @ Ac @ sp.diags(dinv))
        gw = gamma / np.maximum(np.bincount(lab, weights=gamma, minlength=mB)[lab], 1e-12)
        E = sp.csr_matrix((gw, (lab, np.arange(n))), shape=(mB, n))
        EXb = E @ X
        Pc = np.asarray(EXb.todense()) if sp.issparse(EXb) else np.asarray(EXb)
        for _ in range(K):
            Pc = Ahc @ Pc
        ylab = np.full(mB, -1)
        for s_id in range(mB):
            mem = np.intersect1d(np.where(lab == s_id)[0], itr)
            if len(mem):
                ylab[s_id] = np.bincount(y[mem]).argmax()
        keep = ylab >= 0
        Wc = train_softmax(Pc[keep], ylab[keep], np.arange(keep.sum()), C)
        arenaB[meth] = float(((Pc @ Wc)[lab][ite].argmax(1) == y[ite]).mean())
    Xp = pca32(X, 2)
    Ub, sb, rb = svd_basis(block_matrix(A, Xp, K + 1))
    r = min(mB, rb)
    Vr = Ub[:, :r]
    Arb = Vr.T @ (A @ Vr)
    Rb = Vr.T @ Xp
    for _ in range(K):
        Rb = Arb @ Rb
    Mdes = Vr @ Rb
    Wr = train_softmax(Mdes, y, itr, C)
    arenaB["gnnmor"] = float(((Mdes @ Wr)[ite].argmax(1) == y[ite]).mean())
    arenaB["gnnmor_r_used"] = int(r)
    out["arenaB"] = dict(mB=mB, acc=arenaB)
    return out


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("cora", "lastfm", "pubmed"))
    parser.add_argument("tag", nargs="?", default="run")
    parser.add_argument("m_only", nargs="?", help="comma-separated state dimensions")
    parser.add_argument("--skip-b", action="store_true")
    parser.add_argument("--only-b", action="store_true")
    parser.add_argument(
        "--include-convmatch-lite",
        action="store_true",
        help="run the corrected v2 lite surrogate; legacy v1 cells are invalid",
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--cache-dir", type=Path, default=LABEL_CACHE_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    selected = None
    if args.m_only:
        selected = {int(value) for value in args.m_only.split(",")}
    do_a = not args.only_b
    do_b = not args.skip_b
    if args.only_b and args.skip_b:
        raise SystemExit("--only-b and --skip-b are mutually exclusive")

    loader = {"cora": load_cora, "lastfm": load_lastfm, "pubmed": load_pubmed}[args.dataset]
    started = time.time()
    result = run_graph(
        loader(str(args.data_dir)),
        do_convmatch=args.include_convmatch_lite,
        m_only=selected,
        do_a=do_a,
        do_b=do_b,
        cache_dir=args.cache_dir,
    )
    result["walltime_s"] = round(time.time() - started, 2)
    result["data_dir"] = str(args.data_dir.resolve())
    suffix = args.tag
    if selected is not None:
        suffix += "_part" + "-".join(str(value) for value in sorted(selected))
    if not do_a:
        suffix += "_bonly"
    if args.include_convmatch_lite:
        suffix += "_cmlv2"
    args.results_dir.mkdir(parents=True, exist_ok=True)
    path = args.results_dir / f"h2h_{args.dataset}_{suffix}.json"
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(args.dataset, "done", result["walltime_s"], "s ->", path)


if __name__ == "__main__":
    main()
