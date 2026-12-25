#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR="$PWD/ijpr_runs/.mplconfig"
py=${PYTHON_BIN:-/Library/Frameworks/Python.framework/Versions/3.12/bin/python3}
stage=${1:-status}
export P07_ID=${P07_ID:-p07_01}
[[ "$P07_ID" =~ ^p07_[a-zA-Z0-9_-]+$ ]] || { echo "Invalid P07_ID"; exit 2; }
case "$stage" in
  status|verify) exec "$py" -u -m p07.run "$stage" ;;
  all|smoke|formal) ;;
  *) echo "Use: bash p07/run.sh {all|smoke|formal|status|verify}" >&2; exit 2 ;;
esac
logs="ijpr_runs/$P07_ID/logs"
mkdir -p "$logs"
"$py" -u -m p07.run "$stage" 2>&1 | tee "$logs/${stage}_$(date +%Y%m%dT%H%M%S)_$$.log"
