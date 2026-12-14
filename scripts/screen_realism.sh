#!/usr/bin/env bash
# Sector screening (scripts/screen_sector.sh, morning only, scenario c0 unless SCEN=c0,punta-sube; 1 process at 100 % CPU) under one signal_realism variant
# (docs/capacidad-semaforos.md): Webster plan recomputed with the variant (5 seeds), decomposition +
# sensitivity + M1-M8 (3 seeds), max-pressure reference (3 seeds). Outputs in results/realism/<tag>/.
#   scripts/screen_realism.sh <stem> <tag> '<signal_realism JSON or preset>'
# SEMAFOROS_CORE_PATH (optional): directory with a semaforos_core build to put first on PYTHONPATH.
set -euo pipefail
cd "$(dirname "$0")/.."
st=$1; tag=$2; export SEMAFOROS_SIGNAL_REALISM=${3:-}
if [ -n "${SEMAFOROS_CORE_PATH:-}" ]; then
  ls $SEMAFOROS_CORE_PATH/semaforos_core/*.so > /dev/null 2>&1 || { echo "no core build in $SEMAFOROS_CORE_PATH, using build/realism-core"; SEMAFOROS_CORE_PATH=$PWD/build/realism-core; }
  ls $SEMAFOROS_CORE_PATH/semaforos_core/*.so > /dev/null || exit 1
  export PYTHONPATH=$SEMAFOROS_CORE_PATH
fi
PY=".venv/bin/python"
RUN="systemd-run --user --scope -p CPUQuota=100% -p MemoryMax=8G --quiet -E SEMAFOROS_SIGNAL_REALISM -E PYTHONPATH --"
city=data/cities/$st.json
d=results/realism/$tag; mkdir -p $d
w7=$d/controls-$st-c40.json
[ -f $w7 ] || $RUN $PY compare_controls.py --city $city --engine rust --min-green 5 --max-green 60 --static-hour 7 --controls webster --seeds 5 --processes 1 --out $w7 > /dev/null
[ -f $d/diag-$st.json ] || $RUN $PY scripts/diag_demora.py --city $city --webster $w7 --cma '' --net '' --static-hour 7 \
    --scenarios ${SCEN:-c0} --flows-sc c0 --no-extras --seeds 3001,3002,3003 --processes 1 --out $d/diag-$st.json
[ -f $d/mp-$st.json ] || $RUN $PY validate_policy.py --city $city --webster $w7 --controls webster,max_pressure --nets '' \
    --scenarios ${SCEN:-c0} --static-hour 7 --seeds 3001,3002,3003 --processes 1 --out $d/mp-$st.json
echo "done $st $tag"
