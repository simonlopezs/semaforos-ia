#!/usr/bin/env bash
# Screening of one sector for E4 (docs/busqueda-sector-e4.md): Webster plans (hour 7 and 18, cycle floor 40 s),
# decomposition + sensitivity + M1-M8 (scripts/diag_demora.py), max-pressure reference (validate_policy.py).
# Needs data/cities/<stem>.json, data/demand/<stem>-cordon.json (+ -calibracion.json). 3 seeds, 2 processes.
#   scripts/screen_sector.sh <stem>
set -euo pipefail
cd "$(dirname "$0")/.."
st=$1
PY=".venv/bin/python"
RUN="systemd-run --user --scope -p CPUQuota=200% -p MemoryMax=8G --quiet --"
city=data/cities/$st.json
w7=results/controls-$st-c40.json
w18=results/controls-$st-c40-h18.json
[ -f $w7 ]  || $RUN $PY compare_controls.py --city $city --engine rust --min-green 5 --max-green 60 --static-hour 7  --controls webster --seeds 5 --processes 2 --out $w7  > /dev/null
[ -f $w18 ] || $RUN $PY compare_controls.py --city $city --engine rust --min-green 5 --max-green 60 --static-hour 18 --controls webster --seeds 5 --processes 2 --out $w18 > /dev/null
[ -f results/diag-$st.json ] || $RUN $PY scripts/diag_demora.py --city $city --webster $w7 --cma '' --net '' --static-hour 7 \
    --scenarios c0,punta-sube --flows-sc c0 --no-extras --seeds 3001,3002,3003 --processes 2 --out results/diag-$st.json
[ -f results/diag-$st-tarde.json ] || $RUN $PY scripts/diag_demora.py --city $city --webster $w18 --cma '' --net '' --static-hour 18 \
    --scenarios punta-tarde --flows-sc punta-tarde --no-extras --seeds 3001,3002,3003 --processes 2 --out results/diag-$st-tarde.json
[ -f results/mp-$st.json ] || $RUN $PY validate_policy.py --city $city --webster $w7 --controls webster,max_pressure --nets '' \
    --scenarios c0,punta-sube --static-hour 7 --seeds 3001,3002,3003 --processes 2 --out results/mp-$st.json
[ -f results/mp-$st-tarde.json ] || $RUN $PY validate_policy.py --city $city --webster $w18 --controls webster,max_pressure --nets '' \
    --scenarios punta-tarde --seeds 3001,3002,3003 --processes 2 --out results/mp-$st-tarde.json
echo "done $st"
