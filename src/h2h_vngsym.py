"""Recompute the registered symmetric-adaptation VNG repair round."""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from core import propagate, train_softmax
from data import load_cora, load_lastfm, load_pubmed
from h2h import metrics, vng_serve
from paths import DATA_DIR, LABEL_CACHE_DIR, RESULTS_DIR


def final_label(name: str, dimension: int, cache_dir: Path) -> np.ndarray:
    files = glob.glob(str(cache_dir / f"{name}_vng_{dimension}_it*.npy"))
    if not files:
        raise FileNotFoundError(
            f"no VNG checkpoint for {name}, m={dimension}; run src/h2h.py first"
        )
    iteration = max(
        int(re.search(r"_it(\d+)\.npy$", filename).group(1)) for filename in files
    )
    return np.load(cache_dir / f"{name}_vng_{dimension}_it{iteration}.npy")


def vng_serve_sym(lab, c, operator, features, weights, source_idx, test_idx, depth):
    """Native VNG construction plus the omitted symmetric two-hop term."""
    a_ss = sp.csr_matrix(operator[np.ix_(source_idx, source_idx)])
    a_test_source = sp.csr_matrix(operator[np.ix_(test_idx, source_idx)])
    a_source_test = sp.csr_matrix(operator[np.ix_(source_idx, test_idx)])
    a_test_test = sp.csr_matrix(operator[np.ix_(test_idx, test_idx)])
    x_source = np.asarray(
        features[source_idx].todense() if sp.issparse(features) else features[source_idx]
    )
    xbar = np.hstack([x_source, np.asarray(a_ss @ x_source)])
    gamma = np.asarray(a_ss.sum(0)).ravel()
    group_weights = gamma / np.maximum(
        np.bincount(lab, weights=gamma, minlength=c)[lab], 1e-12
    )
    encoder = sp.csr_matrix(
        (group_weights, (lab, np.arange(len(source_idx)))), shape=(c, len(source_idx))
    )
    x_virtual = np.asarray(encoder @ x_source)
    p_matrix = np.asarray(encoder @ xbar)
    q_matrix = np.asarray(encoder @ (a_ss @ xbar))
    a_virtual = q_matrix @ np.linalg.pinv(p_matrix)
    lift = sp.csr_matrix(
        (np.ones(len(source_idx)), (np.arange(len(source_idx)), lab)),
        shape=(len(source_idx), c),
    )
    a_test_virtual = np.asarray((a_test_source @ lift).todense())
    x_test_w = (
        np.asarray(features[test_idx] @ weights)
        if sp.issparse(features)
        else features[test_idx] @ weights
    )
    x_virtual_w = x_virtual @ weights
    return (
        a_test_virtual @ (a_virtual @ x_virtual_w)
        + np.asarray(a_test_test @ (a_test_virtual @ x_virtual_w))
        + np.asarray(a_test_test @ np.asarray(a_test_test @ x_test_w))
        + a_test_virtual @ np.asarray(encoder @ np.asarray(a_source_test @ x_test_w))
    )


def run(data_dir: Path, results_dir: Path, cache_dir: Path) -> dict:
    output = {}
    loaders = {"cora": load_cora, "lastfm": load_lastfm, "pubmed": load_pubmed}
    for dataset_name, loader in loaders.items():
        archived = json.loads(
            (results_dir / f"h2h_{dataset_name}_merged.json").read_text(encoding="utf-8")
        )
        dataset = loader(str(data_dir))
        operator, features, labels = dataset["A_hat"], dataset["X"], dataset["y"]
        idx_train, idx_test = dataset["idx_train"], dataset["idx_test"]
        n_classes = int(labels.max()) + 1
        propagated = propagate(operator, features, 2)
        weights = train_softmax(propagated, labels, idx_train, n_classes)
        full_test_logits = np.asarray(propagated @ weights)[idx_test]
        source_idx = np.setdiff1d(np.arange(operator.shape[0]), idx_test)
        full_accuracy = float((full_test_logits.argmax(1) == labels[idx_test]).mean())
        checks = []
        rows = {}
        for dimension in archived["M"]:
            lab = final_label(dataset_name, dimension, cache_dir)
            native = vng_serve(
                lab, dimension, operator, features, weights, source_idx, idx_test, 2
            )
            native_metrics = metrics(
                native, full_test_logits, labels[idx_test], np.arange(len(idx_test))
            )
            archived_native = archived["arenaA"][str(dimension)]["vng"]
            ok = all(
                abs(native_metrics[key] - archived_native[key]) < 1e-9
                for key in ("acc", "agree", "relF")
            )
            checks.append(ok)
            symmetric = vng_serve_sym(
                lab, dimension, operator, features, weights, source_idx, idx_test, 2
            )
            symmetric_metrics = metrics(
                symmetric, full_test_logits, labels[idx_test], np.arange(len(idx_test))
            )
            rows[dimension] = {
                "native": {key: float(archived_native[key]) for key in ("acc", "agree", "relF")},
                "native_recomputed": {key: float(native_metrics[key]) for key in ("acc", "agree", "relF")},
                "g0_ok": bool(ok),
                "sym": {key: float(symmetric_metrics[key]) for key in ("acc", "agree", "relF")},
            }

        def first_match(key):
            for dimension in archived["M"]:
                if rows[dimension][key]["acc"] >= full_accuracy - 0.01:
                    return dimension
            return None

        output[dataset_name] = {
            "n": operator.shape[0],
            "M": archived["M"],
            "full_acc": full_accuracy,
            "rows": rows,
            "g0_all": bool(all(checks)),
            "m_match_native": first_match("native_recomputed"),
            "m_match_sym": first_match("sym"),
        }
        if not all(checks):
            raise RuntimeError(f"G0 recomputation mismatch on {dataset_name}")
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--cache-dir", type=Path, default=LABEL_CACHE_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "h2h_vngsym.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = run(args.data_dir, args.results_dir, args.cache_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
