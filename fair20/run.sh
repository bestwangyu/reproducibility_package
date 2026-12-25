#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:-status}
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/ijpr_runs/.mplconfig"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python_bin=${PYTHON_BIN:-/Library/Frameworks/Python.framework/Versions/3.12/bin/python3}
case "$stage" in
    status) exec "$python_bin" -u -m fair20.run status ;;
    prepare|formal) ;;
    *) echo "Usage: bash fair20/run.sh {prepare|formal|status}" >&2; exit 2 ;;
esac
logs=ijpr_runs/fair20_01/logs
mkdir -p "$logs"
"$python_bin" -u -m fair20.run "$stage" 2>&1 | tee "$logs/${stage}_$(date +%Y%m%dT%H%M%S)_$$.log"
