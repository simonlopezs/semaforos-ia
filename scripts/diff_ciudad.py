#!/usr/bin/env python3
"""Before/after summary of two network JSONs of the same cut (osm_import output).

Lists the signals added or removed (with street names and lat/lon), the
complexes, the banned movements per junction (with the turn and the street
names) and checks that nodes, streets and borders are the same.

    .venv/bin/python scripts/diff_ciudad.py data/cities/la-serena-aguirre-ruta5-v1.json \
        data/cities/la-serena-aguirre-ruta5.json --out results/diff-ciudad-aguirre-v1-v2.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.simulation.cities.osm_import import _bearing, _turn  # noqa: E402


def load(p):
    return json.loads(Path(p).read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    b, n = load(a.before), load(a.after)
    lat0, lon0 = n["origin_latlon"]
    kx, ky = math.cos(math.radians(lat0)) * 111_320.0, 110_540.0
    st = {s["key"]: s for s in n["streets"]}
    nodes = {i["key"]: i for i in n["intersections"]}

    def ll(k):
        i = nodes[k]
        return [round(lat0 + i["y"] / ky, 5), round(lon0 + i["x"] / kx, 5)]

    def label(k):
        names = sorted({s["name"] or s["class"] for s in n["streets"] if k in (s["from"], s["to"])})
        return " / ".join(names[:3])

    def heading_in(s, k):
        p = s["points"]
        return _bearing(p[-2], p[-1]) if s["to"] == k else _bearing(p[1], p[0])

    def heading_out(s, k):
        p = s["points"]
        return _bearing(p[0], p[1]) if s["from"] == k else _bearing(p[-1], p[-2])

    same = {
        "intersections": sorted(i["key"] for i in b["intersections"]) == sorted(nodes),
        "streets": [(s["from"], s["to"], s["oneway"], s["lanes"]) for s in b["streets"]]
        == [(s["from"], s["to"], s["oneway"], s["lanes"]) for s in n["streets"]],
        "entries": b["entries"] == n["entries"], "exits": b["exits"] == n["exits"],
        "priority_unchanged_on_unsignalised": sum(
            1 for i0 in b["intersections"] for i1 in [nodes.get(i0["key"])]
            if i1 and not i0["signal"] and not i1["signal"] and i0["priority"] != i1["priority"]) == 0,
    }
    sb = {s["node"]: s for s in b["signals"]}
    sn = {s["node"]: s for s in n["signals"]}
    added = [{"node": k, "label": label(k), "latlon": ll(k), "stages": sn[k]["stages"],
              "complex": sn[k]["complex"]} for k in sorted(set(sn) - set(sb))]
    removed = [{"node": k, "label": label(k), "latlon": ll(k)} for k in sorted(set(sb) - set(sn))]
    restaged = [k for k in sorted(set(sb) & set(sn)) if sb[k]["stages"] != sn[k]["stages"]]
    bans = []
    for i in n["intersections"]:
        for fk, tk in i.get("banned", []):
            f, t = st[fk], st[tk]
            bans.append({"node": i["key"], "label": label(i["key"]), "latlon": ll(i["key"]),
                         "from": f"{fk} {f['name'] or f['class']}", "to": f"{tk} {t['name'] or t['class']}",
                         "turn": _turn(heading_in(f, i["key"]), heading_out(t, i["key"]))})
    out = {
        "before": a.before, "after": a.after, "same_topology": same,
        "signals": {"before": len(sb), "after": len(sn),
                    "complexes_before": len({s["complex"] for s in b["signals"]}),
                    "complexes_after": len({s["complex"] for s in n["signals"]}),
                    "added": added, "removed": removed, "restaged": restaged},
        "banned_movements": {"n": len(bans), "junctions": len({x["node"] for x in bans}), "list": bans},
        "report_before": b.get("report"), "report_after": n.get("report"),
    }
    print(json.dumps({k: v for k, v in out.items() if k not in ("report_before", "report_after")},
                     indent=1, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
