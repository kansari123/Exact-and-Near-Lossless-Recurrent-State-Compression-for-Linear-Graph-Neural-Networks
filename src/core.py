"""Core numerical machinery for the GNN-MOR experiments."""
from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.sparse.linalg import splu

RANK_TOL = 1e-10
WD = 1e-4
MAXITER = 300


def softmax(z: np.ndarray) -> np.ndarray:
    """Row-wise stable softmax."""
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / exp_z.sum(axis=1, keepdims=True)


def train_softmax(
    features: np.ndarray | sp.spmatrix,
    labels: np.ndarray,
    idx_train: np.ndarray,
    n_class: int,
    wd: float = WD,
    maxiter: int = MAXITER,
    *,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Train deterministic L-BFGS softmax regression.

    The design is divided by one scalar, the RMS of all training-design
    entries. The returned weights fold that scalar back in, so callers still
    evaluate ``features @ W``. ``return_info=True`` exposes optimizer status;
    hitting the iteration cap must not be mistaken for convergence.
    """
    f_train = features[idx_train]
    if sp.issparse(f_train):
        f_train = f_train.toarray()
    f_train = np.asarray(f_train, dtype=np.float64)
    if f_train.ndim != 2 or f_train.shape[0] == 0:
        raise ValueError("training design must be a nonempty 2-D matrix")

    scale = float(np.sqrt(np.mean(f_train**2)))
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0
    f_scaled = f_train / scale

    y_train = np.asarray(labels[idx_train], dtype=np.int64)
    n_rows, n_features = f_scaled.shape
    y_onehot = np.zeros((n_rows, n_class), dtype=np.float64)
    y_onehot[np.arange(n_rows), y_train] = 1.0

    def objective(flat_w: np.ndarray) -> tuple[float, np.ndarray]:
        weights = flat_w.reshape(n_features, n_class)
        probabilities = softmax(f_scaled @ weights)
        loss = -np.log(probabilities[np.arange(n_rows), y_train] + 1e-300).mean()
        loss += 0.5 * wd * float(np.sum(weights * weights))
        gradient = f_scaled.T @ (probabilities - y_onehot) / n_rows + wd * weights
        return float(loss), gradient.ravel()

    result = minimize(
        objective,
        np.zeros(n_features * n_class, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-10},
    )
    weights = result.x.reshape(n_features, n_class) / scale
    if not return_info:
        return weights

    info = {
        "success": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "iterations": int(getattr(result, "nit", -1)),
        "function_evaluations": int(getattr(result, "nfev", -1)),
        "loss": float(result.fun),
        "maxiter": int(maxiter),
        "weight_decay": float(wd),
        "design_rms_scale": float(scale),
    }
    return weights, info


def accuracy(logits: np.ndarray, labels: np.ndarray, indices: np.ndarray) -> float:
    """Classification accuracy on ``indices``."""
    return float((logits[indices].argmax(axis=1) == labels[indices]).mean())


def propagate(operator, features, depth: int):
    """Return ``operator**depth @ features`` by repeated multiplication."""
    propagated = features
    for _ in range(depth):
        propagated = operator @ propagated
    return propagated


def block_matrix(operator, z0: np.ndarray, q: int) -> np.ndarray:
    """Form ``[Z0 | A Z0 | ... | A^(q-1) Z0]`` explicitly."""
    if q < 1:
        raise ValueError("q must be at least 1")
    blocks = [np.asarray(z0, dtype=np.float64)]
    for _ in range(q - 1):
        blocks.append(np.asarray(operator @ blocks[-1]))
    return np.hstack(blocks)


def svd_basis(matrix: np.ndarray, tol: float = RANK_TOL) -> tuple[np.ndarray, np.ndarray, int]:
    """Return left singular vectors and a *numerical* relative rank.

    The theorem uses exact algebraic rank. Experiments identify it numerically
    with ``s_i > tol * s_1`` and report the tolerance and spectral gap.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    u, singular_values, _ = np.linalg.svd(matrix, full_matrices=False)
    if singular_values.size == 0 or singular_values[0] == 0.0:
        return u, singular_values, 0
    rank = int(np.count_nonzero(singular_values > tol * singular_values[0]))
    return u, singular_values, rank


def reduced_logits(operator, basis: np.ndarray, z0: np.ndarray, depth: int) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the channel-shared reduced recurrence and decode it."""
    reduced_operator = basis.T @ (operator @ basis)
    state = basis.T @ z0
    for _ in range(depth):
        state = reduced_operator @ state
    return basis @ state, reduced_operator


def block_arnoldi(operator, z0: np.ndarray, q: int, tol: float = RANK_TOL) -> tuple[np.ndarray, int, int]:
    """Build a block-Krylov basis with CGS2 and within-block deflation.

    ``matvecs`` counts equivalent single-vector operator applications during
    basis expansion. Forming ``V.T @ (A @ V)`` later costs another
    ``V.shape[1]`` equivalent applications and is accounted for separately.
    """
    if q < 1:
        raise ValueError("q must be at least 1")

    def orthonormal_columns(block: np.ndarray, tol_abs: float) -> np.ndarray:
        """Return an order-invariant orthonormal basis for ``range(block)``.

        An unpivoted QR rank test based only on ``diag(R)`` can lose an
        independent column when it follows a zero or dependent column.  A thin
        SVD is inexpensive here because each Arnoldi block has only the class
        width, and its singular values give a column-order-invariant rank test.
        """
        block = np.asarray(block, dtype=np.float64)
        if block.ndim != 2:
            raise ValueError("Arnoldi block must be a 2-D matrix")
        if block.shape[1] == 0:
            return np.empty((block.shape[0], 0), dtype=np.float64)
        left, singular_values, _ = np.linalg.svd(block, full_matrices=False)
        rank = int(np.count_nonzero(singular_values > tol_abs))
        return left[:, :rank]

    z0 = np.asarray(z0, dtype=np.float64)
    scale = float(np.linalg.norm(z0))
    scale = scale if scale > 0.0 else 1.0
    basis = orthonormal_columns(z0, tol * scale)
    blocks = [basis]
    matvecs = 0
    q_eff = 1
    if basis.shape[1] == 0:
        return basis, q_eff, matvecs

    for _ in range(q - 1):
        candidate = np.asarray(operator @ blocks[-1])
        matvecs += blocks[-1].shape[1]
        for _pass in range(2):
            candidate = candidate - basis @ (basis.T @ candidate)
        new_block = orthonormal_columns(candidate, tol * scale)
        if new_block.shape[1] == 0:
            break
        blocks.append(new_block)
        basis = np.hstack([basis, new_block])
        q_eff += 1
    return basis, q_eff, matvecs


def cg_to_true_error(matrix, rhs: np.ndarray, reference: np.ndarray, target_rel: float, cap: int = 5000) -> tuple[int, bool]:
    """Run CG until true relative 2-norm error reaches ``target_rel``.

    The zero initial guess does not require a matrix-vector product, so the
    count begins at zero. This corrects legacy accounting that charged one
    avoidable multiplication for ``M @ 0``.
    """
    rhs = np.asarray(rhs, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    x = np.zeros_like(rhs)
    reference_norm = float(np.linalg.norm(reference))
    if reference_norm == 0.0:
        return 0, bool(np.linalg.norm(x - reference) == 0.0)

    def reached() -> bool:
        return bool(np.linalg.norm(x - reference) / reference_norm <= target_rel)

    if reached():
        return 0, True

    residual = rhs.copy()  # rhs - M @ 0
    direction = residual.copy()
    residual_sq = float(residual @ residual)
    matvecs = 0

    for _ in range(cap):
        m_direction = np.asarray(matrix @ direction)
        matvecs += 1
        denominator = float(direction @ m_direction)
        if not np.isfinite(denominator) or denominator <= 0.0:
            return matvecs, False
        step = residual_sq / denominator
        x = x + step * direction
        residual = residual - step * m_direction
        if reached():
            return matvecs, True
        new_residual_sq = float(residual @ residual)
        if residual_sq == 0.0:
            return matvecs, reached()
        direction = residual + (new_residual_sq / residual_sq) * direction
        residual_sq = new_residual_sq
    return matvecs, reached()


def direct_resolvent(operator, z0: np.ndarray, alpha: float) -> np.ndarray:
    """Reference ``alpha * (I - (1-alpha) A)^(-1) Z0`` via sparse LU."""
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must lie in (0, 1]")
    n = operator.shape[0]
    system = sp.csc_matrix(sp.eye(n, format="csc") - (1.0 - alpha) * operator)
    lu = splu(system)
    solved = np.column_stack([lu.solve(z0[:, j]) for j in range(z0.shape[1])])
    return alpha * solved
