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
CACHE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/gnn_mor_ogb_verify.XXXXXX")"
trap 'rm -rf "$CACHE_ROOT"' EXIT
export MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
export PYTHONPYCACHEPREFIX="$CACHE_ROOT/pycache"
mkdir -p "$MPLCONFIGDIR" "$PYTHONPYCACHEPREFIX"

echo '[ogb] normalizing independent records'
python code/normalize_ogb_records.py
echo '[ogb] regenerating derived tables and figures'
python code/build_paper_update_artifacts.py
echo '[ogb] rebuilding complete run packages'
python code/rebuild_complete_run_packages.py
python code/rebuild_notebook_package.py
echo '[ogb] checking complete ZIP contents'
python - <<'PYCODE'
import zipfile
from pathlib import Path
required = {
    'SUMMARY.md','PROVENANCE.md','SHA256SUMS','results_checkpoint.json',
    'rank_sweep.csv','rank_sweep_full.json','singular_values.csv',
    'singular_values.npy','singular_spectrum.png','test_accuracy_vs_rank.png',
    'certificate_coverage_vs_rank.png','optimality_ratio_vs_rank.png'
}
for path in sorted(Path('raw_packages').glob('ogbn_*K2*.zip')):
    with zipfile.ZipFile(path) as zf:
        names=set(zf.namelist())
        assert required <= names, (path, required-names)
        assert zf.testzip() is None
    print(f'checked {path}')
PYCODE
echo '[ogb] rerunning theory checks'
python code/theory_checks.py > "$CACHE_ROOT/theory_checks.txt"
diff -u theory/theory_checks_output.txt "$CACHE_ROOT/theory_checks.txt"
echo '[ogb] syntax-checking Python sources'
python - <<'PYCODE'
import ast
from pathlib import Path
paths = sorted(Path('code').glob('*.py'))
for path in paths:
    ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
print(f'Syntax-checked {len(paths)} Python files.')
PYCODE
echo '[ogb] verifying checksums'
python ../../src/verify_manifest.py SHA256SUMS --root .
