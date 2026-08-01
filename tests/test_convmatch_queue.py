from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from h2h import part_convmatch_lite


def same_partition(labels, groups):
    observed = {frozenset(np.where(labels == value)[0]) for value in np.unique(labels)}
    expected = {frozenset(group) for group in groups}
    return observed == expected


def test_stale_priority_entry_is_rejected_regression():
    """Four-node counterexample that changed the legacy v1 partition.

    V1 accepted an entry stored at 1.58782956 after its true current cost had
    become 3.48947446. V2 must reject that stale entry and merge {0,3} with 1.
    """
    adjacency = sp.csr_matrix(
        np.array(
            [
                [0, 1, 1, 1],
                [1, 0, 1, 0],
                [1, 1, 0, 1],
                [1, 0, 1, 0],
            ],
            dtype=float,
        )
    )
    signatures = np.array(
        [
            [0.386579017, -0.223638926, -0.701690809],
            [-1.79571318, 0.818325622, -0.571032902],
            [0.000785525063, -1.06364272, 1.30171450],
            [0.747872942, 0.980875909, -0.110418688],
        ]
    )
    gamma = np.array([0.65707303, 1.77900115, 1.95381066, 1.05104698])

    snapshots, stats = part_convmatch_lite(
        adjacency, signatures, gamma, [2], return_stats=True
    )
    assert same_partition(snapshots[2], ({0, 1, 3}, {2}))
    assert stats["stale_heap_entries_rejected"] >= 1
    assert stats["algorithm"] == "convmatch_lite_v2_version_safe"


def test_disconnected_fallback_is_deterministic():
    adjacency = sp.csr_matrix((4, 4), dtype=float)
    signatures = np.array([[0.0], [4.0], [4.1], [10.0]])
    gamma = np.ones(4)
    first, first_stats = part_convmatch_lite(
        adjacency, signatures, gamma, [2], return_stats=True
    )
    second, second_stats = part_convmatch_lite(
        adjacency, signatures, gamma, [2], return_stats=True
    )
    assert np.array_equal(first[2], second[2])
    assert first_stats == second_stats
    assert first_stats["deterministic_fallback_merges"] == 2
