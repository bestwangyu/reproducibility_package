#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:-smoke}
out=${2:-ijpr_runs/p06b_prefix_k5_${stage}_01}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${PYTHON_BIN:-/Library/Frameworks/Python.framework/Versions/3.12/bin/python3}
mkdir -p ijpr_runs/p06b_logs
"$py" -u -m p06b.run "$stage" --output-dir "$out" 2>&1 | tee "ijpr_runs/p06b_logs/p06b_${stage}_$(date +%Y%m%dT%H%M%S)_$$.log"
