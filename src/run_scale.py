"""Run the registered Pubmed scale rung with portable paths."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse as sp

from core import (
    accuracy,
    block_arnoldi,
    block_matrix,
    cg_to_true_error,
    direct_resolvent,
    propagate,
    reduced_logits,
    svd_basis,
    train_softmax,
)
from data import SEED, load_pubmed
from paths import DATA_DIR, RESULTS_DIR

K = 2
ALPHAS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
COSTED_ALPHAS = [alpha for alpha in ALPHAS if alpha >= 0.1]
Q_H3 = 24


def run(dataset: dict) -> dict:
    name = dataset["name"]
    operator = dataset["A_hat"]
    features = dataset["X"]
    labels = dataset["y"]
    idx_train = dataset["idx_train"]
    idx_val = dataset["idx_val"]
    idx_test = dataset["idx_test"]
    n = operator.shape[0]
    n_classes = int(labels.max() + 1)
    out: dict = {"name": name, "n": n, "classes": n_classes}

    propagated = propagate(operator, features, K)
    weights, optimizer = train_softmax(
        propagated, labels, idx_train, n_classes, return_info=True
    )
    full_logits = np.asarray(propagated @ weights)
    out["optimizer"] = optimizer
    out["sgc"] = {
        "train": accuracy(full_logits, labels, idx_train),
        "val": accuracy(full_logits, labels, idx_val),
        "test": accuracy(full_logits, labels, idx_test),
    }
    z0 = np.asarray(features @ weights)

    left, singular_values, rank = svd_basis(block_matrix(operator, z0, K + 1))
    basis = left[:, :rank]
    reduced, _ = reduced_logits(operator, basis, z0, K)
    gap = None
    if 0 < rank < singular_values.size and singular_values[rank] > 0:
        gap = float(singular_values[rank - 1] / singular_values[rank])
    out["s1"] = {
        "rank": rank,
        "rank_rule": "s_i > 1e-10 * s_1",
        "rank_boundary_gap": gap,
        "max_abs_dev": float(np.max(np.abs(reduced - full_logits))),
        "agreement": float((reduced.argmax(1) == full_logits.argmax(1)).mean()),
        "state_dimension_reduction": n / rank,
        "compression": n / rank,
    }

    rstar = math.ceil(0.8 * rank)
    sweep = []
    for reduced_rank in sorted({max(2, rank // 4), rank // 2, rstar, rank}):
        logits, _ = reduced_logits(operator, left[:, :reduced_rank], z0, K)
        sweep.append(
            {
                "r": int(reduced_rank),
                "test_acc": accuracy(logits, labels, idx_test),
                "relF_test": float(
                    np.linalg.norm((logits - full_logits)[idx_test])
                    / np.linalg.norm(full_logits[idx_test])
                ),
            }
        )
    random_basis, _ = np.linalg.qr(
        np.random.default_rng(SEED + 1).standard_normal((n, rstar))
    )
    random_logits, _ = reduced_logits(operator, random_basis, z0, K)
    out["s2"] = {
        "rstar": int(rstar),
        "sweep": sweep,
        "control_relF": float(
            np.linalg.norm((random_logits - full_logits)[idx_test])
            / np.linalg.norm(full_logits[idx_test])
        ),
    }

    ladder_basis, q_eff, basis_matvecs = block_arnoldi(operator, z0, Q_H3)
    reduced_operator = ladder_basis.T @ (operator @ ladder_basis)
    reduced_z0 = ladder_basis.T @ z0
    identity = np.eye(ladder_basis.shape[1])
    rungs = []
    cg_total = 0
    cg_all_ok = True
    barred_solve_count = 0
    for alpha in ALPHAS:
        reference = direct_resolvent(operator, z0, alpha)
        approximation = alpha * (
            ladder_basis
            @ np.linalg.solve(identity - (1.0 - alpha) * reduced_operator, reduced_z0)
        )
        relative_frobenius = float(
            np.linalg.norm(approximation - reference) / np.linalg.norm(reference)
        )
        record = {
            "alpha": alpha,
            "relF": relative_frobenius,
            "barred": alpha in COSTED_ALPHAS,
            "included_in_cg_cost": alpha in COSTED_ALPHAS,
            "agreement": float(
                (approximation.argmax(1) == reference.argmax(1)).mean()
            ),
        }
        if alpha in COSTED_ALPHAS:
            system = sp.csr_matrix(sp.eye(n) - (1.0 - alpha) * operator)
            rung_matvecs = 0
            for column in range(n_classes):
                matvecs, ok = cg_to_true_error(
                    system,
                    z0[:, column],
                    reference[:, column] / alpha,
                    relative_frobenius,
                )
                rung_matvecs += matvecs
                barred_solve_count += 1
                cg_all_ok &= ok
            record["cg_matvecs"] = rung_matvecs
            record["cg_stopping_rule"] = (
                "each column uses the rung aggregate relative-Frobenius target"
            )
            cg_total += rung_matvecs
        rungs.append(record)

    complete_setup = int(basis_matvecs + ladder_basis.shape[1])
    registered_basis = int(q_eff * n_classes)
    registered_cg = int(cg_total + barred_solve_count)
    out["s3"] = {
        "q_eff": q_eff,
        "r": int(ladder_basis.shape[1]),
        "accounting_version": "v0.19_corrected",
        "basis_matvecs_registered_legacy": registered_basis,
        "basis_matvecs_measured": int(basis_matvecs),
        "projection_matvecs": int(ladder_basis.shape[1]),
        "complete_setup_matvecs": complete_setup,
        "cg_total_barred": int(cg_total),
        "cg_total_barred_corrected": int(cg_total),
        "cg_total_barred_registered_legacy": registered_cg,
        "barred_serial_solve_count": int(barred_solve_count),
        "cg_targets_reached": bool(cg_all_ok),
        "serial_cg_over_complete_setup": float(cg_total / complete_setup),
        "evaluated_teleport_values": len(ALPHAS),
        "evaluated_alphas": ALPHAS,
        "costed_teleport_values": len(COSTED_ALPHAS),
        "costed_alphas": COSTED_ALPHAS,
        "excluded_from_cg_cost": [alpha for alpha in ALPHAS if alpha not in COSTED_ALPHAS],
        "rungs": rungs,
    }
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", nargs="?", default="s0")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    result = run(load_pubmed(str(args.data_dir)))
    result["meta"] = {
        "seed": SEED,
        "K": K,
        "q_h3": Q_H3,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "data_dir": str(args.data_dir.resolve()),
    }
    result["walltime_s"] = round(time.time() - started, 2)
    path = args.results_dir / f"pubmed_{args.tag}.json"
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"pubmed: {result['walltime_s']}s -> {path}")
    if not result["optimizer"]["success"]:
        print(f"WARNING: optimizer did not converge: {result['optimizer']['message']}")


if __name__ == "__main__":
    main()
