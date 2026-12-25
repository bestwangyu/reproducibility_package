#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
task=${1:-status}
stage=${2:-formal}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/ijpr_runs/.mplconfig"
py=${PYTHON_BIN:-/Library/Frameworks/Python.framework/Versions/3.12/bin/python3}
if [[ "$task" == status ]]; then
    exec "$py" -u -m confirmation.run status
fi
case "$stage" in smoke|formal) ;; *) echo "Use smoke or formal" >&2; exit 2 ;; esac
logs=ijpr_runs/confirmation_01/logs
mkdir -p "$logs"
run_one() {
    "$py" -u -m confirmation.run "$1" "$stage" 2>&1 | tee "$logs/${1}_${stage}_$(date +%Y%m%dT%H%M%S)_$$.log"
}
case "$task" in
    p02|p03|compare) run_one "$task" ;;
    both)
        run_one p02 &
        pid2=$!
        run_one p03 &
        pid3=$!
        failed=0
        wait "$pid2" || failed=1
        wait "$pid3" || failed=1
        if (( failed )); then echo "Check $logs before retrying" >&2; exit 1; fi
        run_one compare
        echo "PASS both $stage"
        ;;
    *) echo "Use: bash confirmation/run.sh {both|p02|p03|compare|status} [smoke|formal]" >&2; exit 2 ;;
esac
