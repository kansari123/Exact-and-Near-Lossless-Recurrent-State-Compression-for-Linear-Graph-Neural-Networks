"""Dataset loaders for the preserved CPU protocol.

Historical registrations are retained under ``archive/study_history``.
"""
import json
import pickle
import numpy as np
import scipy.sparse as sp

SEED = 434343


def _row_normalize(X):
    X = sp.csr_matrix(X, dtype=np.float64)
    rs = np.asarray(X.sum(axis=1)).ravel()
    inv = np.zeros_like(rs)
    nz = rs != 0
    inv[nz] = 1.0 / rs[nz]
    return sp.diags(inv) @ X


def _sym_norm_adj(A, n):
    """A_hat = D^-1/2 (A + I) D^-1/2 on a deduplicated, symmetric, loop-free A."""
    A = sp.coo_matrix(A, shape=(n, n), dtype=np.float64)
    A = sp.csr_matrix(A)
    A = A + A.T                      # symmetrize
    A.data[:] = 1.0                  # binarize / dedupe
    A.setdiag(0)
    A.eliminate_zeros()
    A = A + sp.eye(n, format="csr")
    d = np.asarray(A.sum(axis=1)).ravel()
    dinv = 1.0 / np.sqrt(d)
    return sp.csr_matrix(sp.diags(dinv) @ A @ sp.diags(dinv))


def load_cora(root):
    def pk(name):
        with open(f"{root}/ind.cora.{name}", "rb") as f:
            return pickle.load(f, encoding="latin1")

    x, y, tx, ty, allx, ally, graph = (pk(n) for n in
                                       ["x", "y", "tx", "ty", "allx", "ally", "graph"])
    test_idx = np.loadtxt(f"{root}/ind.cora.test.index", dtype=int)
    test_range = np.sort(test_idx)

    X = sp.vstack([allx, tx]).tolil()
    X[test_idx, :] = X[test_range, :]
    Y = np.vstack([ally, ty])
    Y[test_idx, :] = Y[test_range, :]
    y_lab = Y.argmax(axis=1)

    n = X.shape[0]
    rows, cols = [], []
    for src, nbrs in graph.items():
        for dst in nbrs:
            rows.append(src)
            cols.append(dst)
    A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))

    idx_train = np.arange(140)
    idx_val = np.arange(140, 640)
    idx_test = test_range
    return dict(name="cora", A_hat=_sym_norm_adj(A, n), X=_row_normalize(X),
                y=y_lab, idx_train=idx_train, idx_val=idx_val, idx_test=idx_test)


def load_pubmed(root):
    """Load Pubmed through the same Planetoid pipeline as Cora."""
    def pk(name):
        with open(f"{root}/ind.pubmed.{name}", "rb") as f:
            return pickle.load(f, encoding="latin1")

    x, y, tx, ty, allx, ally, graph = (pk(n) for n in
                                       ["x", "y", "tx", "ty", "allx", "ally", "graph"])
    test_idx = np.loadtxt(f"{root}/ind.pubmed.test.index", dtype=int)
    test_range = np.sort(test_idx)

    X = sp.vstack([allx, tx]).tolil()
    X[test_idx, :] = X[test_range, :]
    Y = np.vstack([ally, ty])
    Y[test_idx, :] = Y[test_range, :]
    y_lab = Y.argmax(axis=1)

    n = X.shape[0]
    rows, cols = [], []
    for src, nbrs in graph.items():
        for dst in nbrs:
            rows.append(src)
            cols.append(dst)
    A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))

    idx_train = np.arange(60)
    idx_val = np.arange(60, 560)
    idx_test = test_range
    return dict(name="pubmed", A_hat=_sym_norm_adj(A, n), X=_row_normalize(X),
                y=y_lab, idx_train=idx_train, idx_val=idx_val, idx_test=idx_test)


def load_lastfm(root):
    feat = json.load(open(f"{root}/lastfm_asia_features.json"))
    n = len(feat)
    d = 1 + max(max(v) for v in feat.values() if v)
    rows, cols = [], []
    for k, v in feat.items():
        for j in v:
            rows.append(int(k))
            cols.append(j)
    X = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, d))

    tgt = np.loadtxt(f"{root}/lastfm_asia_target.csv", dtype=int,
                     delimiter=",", skiprows=1)
    y = np.zeros(n, dtype=int)
    y[tgt[:, 0]] = tgt[:, 1]

    e = np.loadtxt(f"{root}/lastfm_asia_edges.csv", dtype=int,
                   delimiter=",", skiprows=1)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))

    # Registered split: 20 per class train, 500 val, rest test, seed 434343.
    rng = np.random.default_rng(SEED)
    idx_train = []
    for c in range(y.max() + 1):
        members = np.where(y == c)[0]
        idx_train.extend(rng.permutation(members)[:20])
    idx_train = np.array(sorted(idx_train))
    rest = np.setdiff1d(np.arange(n), idx_train)
    rest = rng.permutation(rest)
    idx_val = np.sort(rest[:500])
    idx_test = np.sort(rest[500:])
    return dict(name="lastfm", A_hat=_sym_norm_adj(A, n), X=_row_normalize(X),
                y=y, idx_train=idx_train, idx_val=idx_val, idx_test=idx_test)
