#!/usr/bin/env bash
# Demand stress of one sector (docs/busqueda-sector-e4.md, 'what would need to be true'): demand x LEVEL in c0 (hour 7),
# Webster recomputed at that level, decomposition + sensitivity + M1-M8, max-pressure.
#   scripts/stress_sector.sh <stem> <level>
set -euo pipefail
cd "$(dirname "$0")/.."
st=$1; lv=$2
PY=".venv/bin/python"
RUN="systemd-run --user --scope -p CPUQuota=200% -p MemoryMax=8G --quiet --"
city=data/cities/$st.json
w=results/controls-$st-c40-x$lv.json
[ -f $w ] || $RUN $PY compare_controls.py --city $city --engine rust --min-green 5 --max-green 60 --static-hour 7 --traffic $lv --controls webster --seeds 5 --processes 2 --out $w > /dev/null
[ -f results/diag-$st-x$lv.json ] || $RUN $PY scripts/diag_demora.py --city $city --webster $w --cma '' --net '' --static-hour 7 --level $lv \
    --scenarios c0 --no-extras --seeds 3001,3002,3003 --processes 2 --out results/diag-$st-x$lv.json
echo "done $st x$lv"
