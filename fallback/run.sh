#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:-status}
run=${FALLBACK_RUN:-fallback_01}
[[ "$run" =~ ^fallback_[A-Za-z0-9_-]+$ ]] || exit 2
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/ijpr_runs/.mplconfig"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python_bin=${PYTHON_BIN:-/Library/Frameworks/Python.framework/Versions/3.12/bin/python3}
if [[ "$stage" == status ]]; then
    exec "$python_bin" -u -m fallback.run status --run "$run"
fi
mkdir -p "ijpr_runs/$run/logs"
"$python_bin" -u -m fallback.run "$stage" --run "$run" 2>&1 | tee "ijpr_runs/$run/logs/${stage}_$(date +%Y%m%dT%H%M%S)_$$.log"
