"""Run the registered Cora and LastFM experiments.

The command is path-portable and never downloads data implicitly. See
``python src/download_data.py --help`` before the first run.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse as sp
from scipy.sparse.linalg import svds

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
from data import SEED, load_cora, load_lastfm
from paths import DATA_DIR, RESULTS_DIR

K = 2
ALPHAS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
COSTED_ALPHAS = [alpha for alpha in ALPHAS if alpha >= 0.1]
Q_H3 = 24
P_PCA = 32
SWEEP = {"cora": [4, 8, 12, 16], "lastfm": [8, 16, 24, 32]}
RSTAR = {"cora": 16, "lastfm": 32}
SWEEP_B = [16, 32, 64]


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

    # Exact finite-horizon moment realization, q = K + 1.
    left, singular_values, rank = svd_basis(block_matrix(operator, z0, K + 1))
    basis = left[:, :rank]
    reduced, _ = reduced_logits(operator, basis, z0, K)
    gap = None
    if 0 < rank < singular_values.size and singular_values[rank] > 0:
        gap = float(singular_values[rank - 1] / singular_values[rank])
    out["h1"] = {
        "rank": rank,
        "rank_rule": "s_i > 1e-10 * s_1",
        "rank_boundary_gap": gap,
        "max_abs_dev": float(np.max(np.abs(reduced - full_logits))),
        "agreement": float((reduced.argmax(1) == full_logits.argmax(1)).mean()),
        "state_dimension_reduction": n / rank,
        "compression": n / rank,  # legacy field retained for older tooling
    }

    sweep = []
    for reduced_rank in SWEEP[name] + [rank]:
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
        np.random.default_rng(SEED + 1).standard_normal((n, RSTAR[name]))
    )
    random_logits, _ = reduced_logits(operator, random_basis, z0, K)
    out["h2"] = {
        "sweep": sweep,
        "rstar": RSTAR[name],
        "control_relF": float(
            np.linalg.norm((random_logits - full_logits)[idx_test])
            / np.linalg.norm(full_logits[idx_test])
        ),
    }

    # Reduce-then-train control on PCA-32 features.
    v0 = np.random.default_rng(SEED + 2).standard_normal(min(features.shape))
    _, pca_values, pca_vectors = svds(features, k=P_PCA, v0=v0)
    pca_vectors = pca_vectors[np.argsort(-pca_values)]
    features_pca = np.asarray(features @ pca_vectors.T)
    propagated_pca = propagate(operator, features_pca, K)
    weights_pca = train_softmax(propagated_pca, labels, idx_train, n_classes)
    logits_pca = propagated_pca @ weights_pca
    out["sgc_p32"] = {
        "test": accuracy(logits_pca, labels, idx_test),
        "val": accuracy(logits_pca, labels, idx_val),
    }
    left_b, _, rank_b = svd_basis(block_matrix(operator, features_pca, K + 1))
    sweep_b = []
    for reduced_rank in SWEEP_B + [rank_b]:
        basis_b = left_b[:, :reduced_rank]
        operator_b = basis_b.T @ (operator @ basis_b)
        state_b = basis_b.T @ features_pca
        for _ in range(K):
            state_b = operator_b @ state_b
        design = basis_b @ state_b
        reduced_weights = train_softmax(design, labels, idx_train, n_classes)
        logits = design @ reduced_weights
        record = {"r": int(reduced_rank), "test_acc": accuracy(logits, labels, idx_test)}
        if reduced_rank == rank_b:
            record["design_max_abs_dev"] = float(np.max(np.abs(design - propagated_pca)))
            record["model_logit_dev_diag"] = float(np.max(np.abs(logits - logits_pca)))
            record["model_agree_diag"] = float(
                (logits.argmax(1) == logits_pca.argmax(1)).mean()
            )
        sweep_b.append(record)
    out["h2b"] = {"rank": rank_b, "sweep": sweep_b}

    # One Arnoldi basis for the teleport ladder.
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
    out["h3"] = {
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
    parser.add_argument("tag", nargs="?", default="run", help="output tag")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("cora", "lastfm"),
        default=("cora", "lastfm"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    loaders = {"cora": load_cora, "lastfm": load_lastfm}
    for name in args.datasets:
        started = time.time()
        result = run(loaders[name](str(args.data_dir)))
        result["meta"] = {
            "seed": SEED,
            "K": K,
            "q_h3": Q_H3,
            "p_pca": P_PCA,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "data_dir": str(args.data_dir.resolve()),
        }
        result["walltime_s"] = round(time.time() - started, 2)
        path = args.results_dir / f"{result['name']}_{args.tag}.json"
        path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print(f"{result['name']}: {result['walltime_s']}s -> {path}")
        if not result["optimizer"]["success"]:
            print(f"WARNING: optimizer did not converge: {result['optimizer']['message']}")


if __name__ == "__main__":
    main()
