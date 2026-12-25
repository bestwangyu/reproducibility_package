#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
stage=${1:-smoke}
case "$stage" in
    smoke|formal|dev|test|status|pack) ;;
    *) echo "Use: bash run_ijpr.sh smoke|formal|dev|test|status|pack" >&2; exit 2 ;;
esac
run=${RUN_ID:-mac_01}
[[ "$run" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || { echo "Invalid RUN_ID" >&2; exit 2; }
python_bin=${PYTHON_BIN:-python3}
mac_python=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3
if [[ -z "${PYTHON_BIN:-}" && -x "$mac_python" ]]; then
    python_bin="$mac_python"
fi
device=${DEVICE:-cpu}
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/ijpr_runs/.mplconfig"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root="ijpr_runs/$run"
if [[ "$stage" == status ]]; then
    exec "$python_bin" -u run_ijpr.py status --run "$run"
fi
mkdir -p "$root/logs" "$MPLCONFIGDIR"
log="$root/logs/${stage}_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
echo "stage=$stage  device=$device  python=$python_bin  log=$log"
"$python_bin" -u run_ijpr.py "$stage" --device "$device" --run "$run" 2>&1 | tee "$log"
