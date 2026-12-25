#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/ijpr_runs/.mplconfig"
py=${PYTHON_BIN:-/Library/Frameworks/Python.framework/Versions/3.12/bin/python3}
out=${1:-ijpr_runs/p06a_online_diagnostic_01}
mkdir -p ijpr_runs/p06a_logs
"$py" -u -m p06a.diagnose --output-dir "$out" 2>&1 | tee "ijpr_runs/p06a_logs/p06a_$(date +%Y%m%dT%H%M%S)_$$.log"
