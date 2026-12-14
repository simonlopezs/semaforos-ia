#!/usr/bin/env python3
"""Per-entry demand of the cut vs. physical capacity (companion of docs/revision-realismo-2026-12.md).

Reads the cordon file (data/demand/<cut>-cordon.json) and the city cut, applies the scaling of
eod_demand.apply_eod_demand (urban x growth x urban month factor, intercity x month factor) and
lists, for one hour, each border entry (veh/h by kind, street, lanes, capacity lanes x sat. flow)
and the exits (what each border exit must absorb). No simulation.

    .venv/bin/python scripts/audit_demanda_entradas.py --hour 7 --growth 1.5 --out results/audit-demanda-entradas.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.simulation.eod_demand import month_factor, urban_month_factor      # noqa: E402

SAT = {"motorway": 2000.0, "trunk": 2000.0}      # veh/h/lane; 1800 elsewhere (assignment.SAT_FLOW)
SAT_DEFAULT = 1800.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="data/cities/la-serena-aguirre-ruta5-v1.json")
    ap.add_argument("--cordon", default="data/demand/la-serena-aguirre-ruta5-cordon.json")
    ap.add_argument("--hour", type=int, default=7)
    ap.add_argument("--growth", type=float, default=1.5)
    ap.add_argument("--month", type=int, default=0)
    ap.add_argument("--out", default="results/audit-demanda-entradas.json")
    a = ap.parse_args()
    city = json.loads(Path(a.city).read_text())
    cord = json.loads(Path(a.cordon).read_text())
    lat0, lon0 = city["origin_latlon"]
    kx, ky = math.cos(math.radians(lat0)) * 111_320.0, 110_540.0
    uf = urban_month_factor(a.month) if a.month else 1.0
    inf = month_factor(a.month) if a.month else 1.0
    st = {s["key"]: s for s in city["streets"]}
    inode = {i["key"]: i for i in city["intersections"]}

    def pos(node):    # a cut with an entry buffer (osm_import --entry-buffer) refers to where the street crosses the bbox
        i = inode[node]
        return tuple(i.get("anchor", (i["x"], i["y"])))

    def border(table, ll):
        x, y = (ll[1] - lon0) * kx, (ll[0] - lat0) * ky
        best = min(table, key=lambda e: math.dist(pos(e["node"]), (x, y)))
        return best, math.dist(pos(best["node"]), (x, y))

    def info(e):
        s = st[e["street"]]
        cls = s["class"]
        lanes = s["lanes"]
        return {"street": s.get("name") or cls, "class": cls, "lanes": lanes, "speed": s["speed_kmh"],
                "cap_veh_h": lanes * SAT.get(cls, SAT_DEFAULT)}

    ent = defaultdict(lambda: {"urban": 0.0, "intercity": 0.0, "to_inside": 0.0, "through": 0.0})
    ext = defaultdict(lambda: {"urban": 0.0, "intercity": 0.0})
    inside_gen = 0.0
    for ok, oref, dk, dref, h, kind, veh in cord["rows"]:
        if h != a.hour:
            continue
        v = veh * (a.growth * uf if kind == "urban" else inf)
        if ok == "border":
            e, d = border(city["entries"], oref)
            if d < 60:
                ent[e["node"]][kind] += v
                ent[e["node"]]["through" if dk == "border" else "to_inside"] += v
        else:
            inside_gen += v
        if dk == "border":
            e, d = border(city["exits"], dref)
            if d < 60:
                ext[e["node"]][kind] += v
    rows = []
    for e in city["entries"]:
        r = ent.get(e["node"])
        if not r:
            continue
        i = info(e)
        dem = r["urban"] + r["intercity"]
        n = inode[e["node"]]
        rows.append({"node": e["node"], "lat": round(lat0 + n["y"] / ky, 5), "lon": round(lon0 + n["x"] / kx, 5),
                     **i, "urban": round(r["urban"]), "intercity": round(r["intercity"]), "demand": round(dem),
                     "through": round(r["through"]), "to_inside": round(r["to_inside"]),
                     "ratio": round(dem / i["cap_veh_h"], 2)})
    erows = []
    for e in city["exits"]:
        r = ext.get(e["node"])
        if not r:
            continue
        i = info(e)
        n = inode[e["node"]]
        d = r["urban"] + r["intercity"]
        erows.append({"node": e["node"], "lat": round(lat0 + n["y"] / ky, 5), "lon": round(lon0 + n["x"] / kx, 5),
                      **i, "demand_to_exit": round(d), "ratio": round(d / i["cap_veh_h"], 2)})
    rows.sort(key=lambda r: -r["demand"])
    erows.sort(key=lambda r: -r["demand_to_exit"])
    res = {"hour": a.hour, "growth": a.growth, "month": a.month, "entries": rows, "exits": erows,
           "totals": {"entry_demand": sum(r["demand"] for r in rows), "inside_generated": round(inside_gen),
                      "exit_demand": sum(r["demand_to_exit"] for r in erows),
                      "entry_capacity": sum(r["cap_veh_h"] for r in rows)}}
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(res["totals"])
    for r in rows:
        print(f'{r["demand"]:6d} cap {r["cap_veh_h"]:6.0f} x{r["ratio"]:<5} {r["class"]:10s}{r["lanes"]}l {r["street"][:30]:30s} {r["lat"]},{r["lon"]}  urb {r["urban"]} int {r["intercity"]} thr {r["through"]}')
    print("EXITS")
    for r in erows[:15]:
        print(f'{r["demand_to_exit"]:6d} cap {r["cap_veh_h"]:6.0f} x{r["ratio"]:<5} {r["class"]:10s}{r["lanes"]}l {r["street"][:30]:30s} {r["lat"]},{r["lon"]}')


if __name__ == "__main__":
    main()
