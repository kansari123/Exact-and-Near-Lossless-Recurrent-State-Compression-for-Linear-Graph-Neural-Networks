from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from core import block_arnoldi, block_matrix, cg_to_true_error, reduced_logits, svd_basis


def test_finite_horizon_reconstruction():
    rng = np.random.default_rng(7)
    dense = rng.normal(size=(12, 12))
    operator = sp.csr_matrix((dense + dense.T) / 20.0)
    z0 = rng.normal(size=(12, 3))
    depth = 2
    left, _, rank = svd_basis(block_matrix(operator, z0, depth + 1))
    basis = left[:, :rank]
    for power in range(depth + 1):
        reduced, _ = reduced_logits(operator, basis, z0, power)
        full = z0.copy()
        for _ in range(power):
            full = operator @ full
        assert np.max(np.abs(reduced - full)) < 1e-11


def test_cg_does_not_charge_matrix_times_zero():
    matrix = sp.eye(5, format="csr")
    rhs = np.arange(1.0, 6.0)
    matvecs, reached = cg_to_true_error(matrix, rhs, rhs, target_rel=1e-14)
    assert reached
    assert matvecs == 1


def test_zero_matrix_has_zero_numerical_rank():
    _, singular_values, rank = svd_basis(np.zeros((5, 3)))
    assert rank == 0
    assert np.all(singular_values == 0)


def test_block_arnoldi_rank_is_invariant_to_dependent_column_order():
    """Regression: unpivoted QR-diagonal screening lost the final direction."""
    e1 = np.array([1.0, 0.0, 0.0, 0.0])
    e2 = np.array([0.0, 1.0, 0.0, 0.0])
    first = np.column_stack([e1, e1, e2])
    permuted = np.column_stack([e2, e1, e1])
    operator = sp.eye(4, format="csr")

    basis_first, q_first, mv_first = block_arnoldi(operator, first, q=1)
    basis_permuted, q_permuted, mv_permuted = block_arnoldi(
        operator, permuted, q=1
    )

    assert basis_first.shape == (4, 2)
    assert basis_permuted.shape == (4, 2)
    assert q_first == q_permuted == 1
    assert mv_first == mv_permuted == 0
    target_projector = np.diag([1.0, 1.0, 0.0, 0.0])
    assert np.linalg.norm(basis_first @ basis_first.T - target_projector) < 1e-12
    assert np.linalg.norm(basis_permuted @ basis_permuted.T - target_projector) < 1e-12
