#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:-status}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/ijpr_runs/.mplconfig"
py=${PYTHON_BIN:-/Library/Frameworks/Python.framework/Versions/3.12/bin/python3}
case "$stage" in
    status) exec "$py" -u -m p05.run status ;;
    smoke|formal) ;;
    *) echo "Use: bash p05/run.sh {smoke|formal|status}" >&2; exit 2 ;;
esac
logs=ijpr_runs/p05_online_01/logs
mkdir -p "$logs"
"$py" -u -m p05.run "$stage" 2>&1 | tee "$logs/${stage}_$(date +%Y%m%dT%H%M%S)_$$.log"
