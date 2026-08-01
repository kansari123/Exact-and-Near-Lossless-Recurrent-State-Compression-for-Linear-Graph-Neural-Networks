#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
CACHE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/gnn_mor_release_verify.XXXXXX")"
trap 'rm -rf "$CACHE_ROOT"' EXIT
export PYTHONPYCACHEPREFIX="$CACHE_ROOT/pycache"
mkdir -p "$PYTHONPYCACHEPREFIX"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

echo '[release] running unit and regression tests'
python -m pytest -q -p no:cacheprovider

echo '[release] verifying extension manifests'
python src/verify_manifest.py ext/minimality/SHA256SUMS --root ext/minimality
python src/verify_manifest.py ext/large-benchmark/SHA256SUMS --root ext/large-benchmark
python src/verify_manifest.py ext/ogb/SHA256SUMS --root ext/ogb

echo '[release] verifying root manifest'
python src/verify_manifest.py SHA256SUMS --root .
echo 'GNN-MOR v0.28 publication release verification passed.'
echo 'Run REBUILD_ARTIFACTS.sh to regenerate deterministic reports and figures.'
echo 'Run each ext/*/VERIFY_EXTENSION.sh for the full supplementary theory reruns.'
