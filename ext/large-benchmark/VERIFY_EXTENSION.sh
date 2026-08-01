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
CACHE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/gnn_mor_large_verify.XXXXXX")"
trap 'rm -rf "$CACHE_ROOT"' EXIT
export MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
export PYTHONPYCACHEPREFIX="$CACHE_ROOT/pycache"
mkdir -p "$MPLCONFIGDIR" "$PYTHONPYCACHEPREFIX"
echo '[large] regenerating report and figure'
python src/make_stress_report.py
echo '[large] rerunning companion theory checks'
python ../minimality/src/theory_checks.py > "$CACHE_ROOT/theory_checks.txt"
echo '[large] comparing theory output'
diff -u results/theory_checks.txt "$CACHE_ROOT/theory_checks.txt"
echo '[large] syntax-checking Python sources'
python - <<'PYCODE'
import ast
from pathlib import Path
paths = sorted(Path("src").glob("*.py"))
for path in paths:
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
print(f"Syntax-checked {len(paths)} Python files.")
PYCODE
echo '[large] verifying checksums'
python ../../src/verify_manifest.py SHA256SUMS --root .
