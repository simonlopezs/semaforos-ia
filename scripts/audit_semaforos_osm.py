#!/usr/bin/env python3
"""Audit of the signalised set of a city cut against OpenStreetMap (live Overpass, bbox only).

Companion of docs/revision-realismo-2026-12.md. Sends ONLY the bbox of the cut to the public
Overpass API (`highway=traffic_signals`, `crossing=traffic_signals`), clusters the OSM signal
nodes (junction signals: nodes within CLUSTER_M of each other are one real junction) and
compares each cluster with the model's controllers; also lists, for every non-signalised
node of a list of hot nodes (results/audit-top-nodos.json), the OSM signals within 80 m.

    .venv/bin/python scripts/audit_semaforos_osm.py data/cities/la-serena-aguirre-ruta5-v1.json \
        --top results/audit-top-nodos.json --out results/audit-semaforos-osm.json
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

CLUSTER_M = 45.0
MATCH_M = 60.0


def fetch(bbox, cache: Path) -> list[dict]:
    if cache.exists() and cache.stat().st_size > 100:
        return json.loads(cache.read_text())["elements"]
    s, w, n, e = bbox
    q = (f'[out:json][timeout:60];(node["highway"="traffic_signals"]({s},{w},{n},{e});'
         f'node["crossing"="traffic_signals"]({s},{w},{n},{e}););out body;')
    for wait in (0, 20, 60, 120):                      # Overpass answers 502/429 when busy: back off
        time.sleep(wait)
        out = subprocess.run(["curl", "-s", "--max-time", "90", "-A", "semaforos-ia-audit",
                              "--data-urlencode", f"data={q}", "https://overpass-api.de/api/interpreter"],
                             capture_output=True, text=True).stdout
        if out.lstrip().startswith("{"):
            break
    else:
        raise SystemExit("Overpass busy; retry later")
    cache.write_text(out)
    return json.loads(out)["elements"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("city")
    ap.add_argument("--top", default=None)
    ap.add_argument("--cache", default="results/overpass-signals-cut.json")
    ap.add_argument("--out", default="results/audit-semaforos-osm.json")
    a = ap.parse_args()
    city = json.loads(Path(a.city).read_text())
    s, w, n, e = city["bbox"]
    lat0, lon0 = city["origin_latlon"]
    kx, ky = math.cos(math.radians((s + n) / 2)) * 111_320.0, 110_540.0
    el = fetch(city["bbox"], Path(a.cache))
    xy = lambda p: ((p["lon"] - lon0) * kx, (p["lat"] - lat0) * ky)           # noqa: E731
    ll = lambda x, y: (lat0 + y / ky, lon0 + x / kx)                          # noqa: E731

    junc = [p for p in el if p["tags"].get("highway") == "traffic_signals"]
    cross = [p for p in el if p["tags"].get("crossing") == "traffic_signals"]
    ints = city["intersections"]
    sig_nodes = [i for i in ints if i["signal"]]
    names = {}
    for st in city["streets"]:
        for k in (st["from"], st["to"]):
            names.setdefault(k, set()).add(st.get("name") or st["class"])
    label = lambda i: " / ".join(sorted(names.get(i["key"], []))[:3])        # noqa: E731

    # cluster the junction signals
    cl = []
    for p in junc:
        x, y = xy(p)
        for c in cl:
            if math.hypot(c["x"] / c["n"] - x, c["y"] / c["n"] - y) <= CLUSTER_M:
                c["x"] += x; c["y"] += y; c["n"] += 1; c["ids"].append(p["id"])
                break
        else:
            cl.append({"x": x, "y": y, "n": 1, "ids": [p["id"]]})
    rows = []
    for c in cl:
        x, y = c["x"] / c["n"], c["y"] / c["n"]
        near = min(ints, key=lambda i: math.hypot(i["x"] - x, i["y"] - y))
        dn = math.hypot(near["x"] - x, near["y"] - y)
        sg = [i for i in sig_nodes if math.hypot(i["x"] - x, i["y"] - y) <= MATCH_M]
        lat, lon = ll(x, y)
        rows.append({"lat": round(lat, 5), "lon": round(lon, 5), "osm_nodes": c["n"], "ids": c["ids"],
                     "modelled": bool(sg), "model_nodes": [i["key"] for i in sg],
                     "nearest_node": near["key"], "nearest_dist_m": round(dn), "nearest_label": label(near),
                     "nearest_border": near["border"], "nearest_signal": near["signal"]})
    miss = [r for r in rows if not r["modelled"]]
    # model controllers without an OSM junction signal within MATCH_M
    extra = []
    for i in sig_nodes:
        if not any(math.hypot(i["x"] - xy(p)[0], i["y"] - xy(p)[1]) <= MATCH_M for p in junc):
            lat, lon = ll(i["x"], i["y"])
            extra.append({"key": i["key"], "label": label(i), "lat": round(lat, 5), "lon": round(lon, 5)})
    # pedestrian crossing signals near no controller (they stop traffic in reality)
    ped = []
    for p in cross:
        x, y = xy(p)
        if not any(math.hypot(i["x"] - x, i["y"] - y) <= MATCH_M for i in sig_nodes):
            ped.append({"id": p["id"], "lat": p["lat"], "lon": p["lon"]})
    res = {"bbox": city["bbox"], "osm_junction_signal_nodes": len(junc), "osm_junction_signal_clusters": len(cl),
           "osm_crossing_signal_nodes": len(cross), "model_signalised_nodes": len(sig_nodes),
           "model_complexes": len({sg["complex"] for sg in city["signals"]}),
           "clusters_modelled": len(rows) - len(miss), "clusters_not_modelled": miss,
           "model_signals_without_osm_node": extra, "crossing_signals_without_controller": ped}
    if a.top:
        top = json.loads(Path(a.top).read_text())
        seen, hot = set(), []
        for r in top:
            for t in r["top_nodes"]:
                k = (round(t["xy_m"][0]), round(t["xy_m"][1]))
                if k in seen or t["kind"] == "signalized":
                    continue
                seen.add(k)
                x, y = t["xy_m"]
                lat, lon = ll(x, y)
                near = [{"id": p["id"], "tag": p["tags"].get("highway") if "highway" in p["tags"] and
                         p["tags"]["highway"] == "traffic_signals" else "crossing=traffic_signals",
                         "dist_m": round(math.hypot(xy(p)[0] - x, xy(p)[1] - y))}
                        for p in el if math.hypot(xy(p)[0] - x, xy(p)[1] - y) <= 80]
                hot.append({"label": t["label"], "kind": t["kind"], "lat": round(lat, 5), "lon": round(lon, 5),
                            "osm_signals_within_80m": sorted(near, key=lambda q: q["dist_m"])})
        res["hot_unsignalised_nodes"] = hot
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print({k: v for k, v in res.items() if not isinstance(v, list)}, "missing", len(miss), "extra", len(extra),
          "ped", len(ped))


if __name__ == "__main__":
    main()
