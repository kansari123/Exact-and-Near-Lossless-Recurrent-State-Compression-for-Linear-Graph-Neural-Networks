#!/usr/bin/env python3
"""Numerical sanity checks for the GNN-MOR minimality and certification results.

These tests do not prove the theorems; they check the algebra on random and
constructive examples, including nonsymmetric and nonnegative operators.
"""
from __future__ import annotations

import numpy as np


def snapshots(A: np.ndarray, Z: np.ndarray, K: int) -> list[np.ndarray]:
    out = [np.asarray(Z, dtype=float)]
    for _ in range(K):
        out.append(A @ out[-1])
    return out


def snapshot_matrix(A: np.ndarray, Z: np.ndarray, K: int) -> np.ndarray:
    return np.hstack(snapshots(A, Z, K))


def numerical_rank(M: np.ndarray, rtol: float = 1e-11) -> int:
    s = np.linalg.svd(M, compute_uv=False)
    return int(np.sum(s > rtol * s[0])) if s.size and s[0] > 0 else 0


def exact_basis(M: np.ndarray, rtol: float = 1e-11) -> tuple[np.ndarray, np.ndarray, int]:
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    r = int(np.sum(s > rtol * s[0])) if s.size and s[0] > 0 else 0
    return U[:, :r], s, r


def reduced_moments(A: np.ndarray, Q: np.ndarray, Z: np.ndarray, K: int) -> list[np.ndarray]:
    T = Q.T @ A @ Q
    Y = Q @ (Q.T @ Z)
    out = [Y]
    for _ in range(K):
        Y = Q @ (T @ (Q.T @ Y))
        out.append(Y)
    return out


def reduced_moments_fast(A: np.ndarray, Q: np.ndarray, Z: np.ndarray, K: int) -> list[np.ndarray]:
    T = Q.T @ A @ Q
    X = Q.T @ Z
    out = [Q @ X]
    for _ in range(K):
        X = T @ X
        out.append(Q @ X)
    return out


def horizon_matrix(rho: float, K: int) -> np.ndarray:
    H = np.zeros((K + 1, K + 1))
    for i in range(K + 1):
        for j in range(i + 1):
            H[i, j] = rho ** (i - j)
    return H


def normalize_symmetric(A: np.ndarray, target_norm: float = 0.9) -> np.ndarray:
    A = 0.5 * (A + A.T)
    norm = np.linalg.norm(A, 2)
    return target_norm * A / norm


def test_exact_minimality_nonsymmetric(rng: np.random.Generator) -> dict[str, float]:
    n, C, K = 31, 4, 3
    A = rng.normal(size=(n, n)) / np.sqrt(n)
    A *= 0.75 / np.linalg.norm(A, 2)
    Z = rng.normal(size=(n, C))
    M = snapshot_matrix(A, Z, K)
    V, s, r = exact_basis(M)
    T = V.T @ A @ V
    E = V.T @ Z
    X = E.copy()
    max_err = 0.0
    for k in range(K + 1):
        if k:
            X = T @ X
        err = np.max(np.abs(V @ X - snapshots(A, Z, K)[k]))
        max_err = max(max_err, float(err))
    assert max_err < 2e-10
    assert r == numerical_rank(M)
    # Every order-(r-1) shared decoder produces a horizontal matrix of rank <= r-1.
    # Eckart-Young therefore leaves at least the last nonzero singular value.
    assert s[r - 1] > 1e-9
    return {"rank": float(r), "max_exactness_error": max_err, "rank_r_minus_1_floor": float(s[r - 1])}


def test_generic_tight_symmetric() -> dict[str, float]:
    C, K = 3, 4
    n = (K + 1) * C
    lambdas = []
    Z = np.zeros((n, C))
    for c in range(C):
        rows = np.arange(c * (K + 1), (c + 1) * (K + 1))
        # Distinct eigenvalues in each support block give a Vandermonde block.
        vals = np.linspace(-0.85 + 0.07 * c, 0.8 - 0.05 * c, K + 1)
        lambdas.extend(vals.tolist())
        Z[rows, c] = 1.0
    A = np.diag(np.asarray(lambdas))
    M = snapshot_matrix(A, Z, K)
    r = np.linalg.matrix_rank(M, tol=1e-11)
    assert r == (K + 1) * C
    return {"rank": float(r), "upper_bound": float((K + 1) * C)}


def test_quasioptimal_and_polynomial_bounds(rng: np.random.Generator) -> dict[str, float]:
    n, C, K, m = 52, 3, 4, 7
    A = normalize_symmetric(rng.normal(size=(n, n)), target_norm=0.88)
    rho = np.linalg.norm(A, 2)
    Z = rng.normal(size=(n, C))
    full = snapshots(A, Z, K)
    M = np.hstack(full)
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    Q = U[:, :m]
    approx = reduced_moments_fast(A, Q, Z, K)
    tail = float(np.sqrt(np.sum(s[m:] ** 2)))
    aggregate = float(np.sqrt(sum(np.linalg.norm(x - y, "fro") ** 2 for x, y in zip(full, approx))))
    Hnorm = float(np.linalg.norm(horizon_matrix(rho, K), 2))
    assert aggregate <= Hnorm * tail * (1 + 2e-12)

    theta = rng.normal(size=K + 1)
    full_p = sum(theta[k] * full[k] for k in range(K + 1))
    approx_p = sum(theta[k] * approx[k] for k in range(K + 1))
    weights = np.array([
        sum(abs(theta[k]) * rho ** (k - j) for k in range(j, K + 1))
        for j in range(K + 1)
    ])
    p_error = float(np.linalg.norm(full_p - approx_p, "fro"))
    p_bound = float(np.linalg.norm(weights) * tail)
    assert p_error <= p_bound * (1 + 2e-12)

    # Final SGC moment bound.
    final_error = float(np.linalg.norm(full[K] - approx[K], "fro"))
    final_factor = float(np.sqrt(sum(rho ** (2 * (K - j)) for j in range(K + 1))))
    assert final_error <= final_factor * tail * (1 + 2e-12)
    return {
        "tail_energy": tail,
        "aggregate_dynamic_error": aggregate,
        "quasioptimal_upper_bound": Hnorm * tail,
        "polynomial_error": p_error,
        "polynomial_upper_bound": p_bound,
        "final_moment_error": final_error,
        "final_moment_upper_bound": final_factor * tail,
    }


def make_nonnegative_symmetric_operator(rng: np.random.Generator, n: int) -> np.ndarray:
    W = rng.uniform(0.0, 1.0, size=(n, n))
    W = 0.5 * (W + W.T)
    W += np.eye(n)
    d = W.sum(axis=1)
    Dinv = np.diag(1.0 / np.sqrt(d))
    return Dinv @ W @ Dinv


def test_elementwise_certificate(rng: np.random.Generator) -> dict[str, float]:
    n, C, K, m = 45, 4, 3, 6
    A = make_nonnegative_symmetric_operator(rng, n)
    Z = rng.normal(scale=0.4, size=(n, C))
    # Add a class-dependent signal so at least some robust predictions exist.
    Z[:, 0] += 2.5
    full = snapshots(A, Z, K)
    M = np.hstack(full)
    U, _, _ = np.linalg.svd(M, full_matrices=False)
    Q = U[:, :m]
    P = Q @ Q.T

    approx = [P @ Z]
    residuals = []
    for _ in range(K):
        nxt = P @ (A @ approx[-1])
        residuals.append(A @ approx[-1] - nxt)
        approx.append(nxt)

    # Recurrence |E_{k+1}| <= |A||E_k| + |R_k|.
    B = np.abs(full[0] - approx[0])
    for j in range(K):
        B = np.abs(A) @ B + np.abs(residuals[j])
    true_error = np.abs(full[K] - approx[K])
    slack = float(np.max(true_error - B))
    assert slack <= 2e-12

    pred = np.argmax(approx[K], axis=1)
    certified = np.zeros(n, dtype=bool)
    for i in range(n):
        c = pred[i]
        lower = approx[K][i, c] - B[i, c]
        upper_other = max(approx[K][i, j] + B[i, j] for j in range(C) if j != c)
        certified[i] = lower > upper_other
    full_pred = np.argmax(full[K], axis=1)
    assert np.all(full_pred[certified] == pred[certified])
    return {
        "max_elementwise_bound_violation": max(0.0, slack),
        "certified_fraction": float(np.mean(certified)),
        "certified_count": float(np.sum(certified)),
    }


def test_time_varying_extension(rng: np.random.Generator) -> dict[str, float]:
    n, C, K = 29, 3, 4
    operators = []
    for _ in range(K):
        A = rng.normal(size=(n, n)) / np.sqrt(n)
        A *= 0.7 / np.linalg.norm(A, 2)
        operators.append(A)
    states = [rng.normal(size=(n, C))]
    for A in operators:
        states.append(A @ states[-1])
    M = np.hstack(states)
    V, _, r = exact_basis(M)
    X = V.T @ states[0]
    max_err = float(np.max(np.abs(V @ X - states[0])))
    for ell, A in enumerate(operators):
        B = V.T @ A @ V
        X = B @ X
        max_err = max(max_err, float(np.max(np.abs(V @ X - states[ell + 1]))))
    assert max_err < 2e-10
    assert r == numerical_rank(M)
    return {"rank": float(r), "max_exactness_error": max_err}


def orth_basis(M: np.ndarray, tol: float = 1e-11) -> np.ndarray:
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    r = int(np.sum(s > tol * s[0])) if s.size and s[0] > 0 else 0
    return U[:, :r]


def test_port_hankel_rank(rng: np.random.Generator) -> dict[str, float]:
    n, C, q = 12, 2, 3
    A = rng.normal(size=(n, n)) / np.sqrt(n)
    A *= 0.7 / np.linalg.norm(A, 2)
    Z = rng.normal(size=(n, C))
    S = rng.normal(size=(q, n))

    reach = snapshot_matrix(A, Z, n - 1)
    Vr = orth_basis(reach)
    obs_blocks = []
    SAj = S.copy()
    for _ in range(n):
        obs_blocks.append(SAj)
        SAj = SAj @ A
    O = np.vstack(obs_blocks)
    quotient_dim = np.linalg.matrix_rank(O @ Vr, tol=1e-10)

    Y = snapshots(A, Z, 2 * n - 2)
    Y = [S @ X for X in Y]
    H = np.block([[Y[i + j] for j in range(n)] for i in range(n)])
    hankel_rank = np.linalg.matrix_rank(H, tol=1e-10)
    assert hankel_rank == quotient_dim
    return {"reachable_rank": float(Vr.shape[1]), "port_minimal_order": float(hankel_rank)}


def main() -> None:
    rng = np.random.default_rng(434343)
    tests = {
        "exact_minimality_nonsymmetric": test_exact_minimality_nonsymmetric(rng),
        "generic_tight_symmetric": test_generic_tight_symmetric(),
        "quasioptimal_and_polynomial_bounds": test_quasioptimal_and_polynomial_bounds(rng),
        "elementwise_certificate": test_elementwise_certificate(rng),
        "time_varying_extension": test_time_varying_extension(rng),
        "port_hankel_rank": test_port_hankel_rank(rng),
    }
    print("All theory checks passed.\n")
    for name, vals in tests.items():
        print(name)
        for key, value in vals.items():
            print(f"  {key}: {value:.12g}")


if __name__ == "__main__":
    main()
