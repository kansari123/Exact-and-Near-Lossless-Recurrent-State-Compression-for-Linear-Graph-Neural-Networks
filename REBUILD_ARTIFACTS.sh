#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg
CACHE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/gnn_mor_rebuild.XXXXXX")"
trap 'rm -rf "$CACHE_ROOT"' EXIT
export MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
export PYTHONPYCACHEPREFIX="$CACHE_ROOT/pycache"
mkdir -p "$MPLCONFIGDIR" "$PYTHONPYCACHEPREFIX"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

python ext/ogb/code/normalize_ogb_records.py
python ext/ogb/code/build_paper_update_artifacts.py
python ext/ogb/code/rebuild_complete_run_packages.py
python ext/ogb/code/rebuild_notebook_package.py
(cd ext/large-benchmark && python src/make_stress_report.py)
python src/recount_ladder.py
python src/build_release_h2h_summary.py
python src/fig_publication.py
python src/fig_h2h.py
python src/fig_scale.py

echo 'Deterministic v0.28 artifacts rebuilt. Run ./VERIFY_RELEASE.sh next.'
