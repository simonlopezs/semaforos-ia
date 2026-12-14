"""
Static traffic assignment of the EOD demand on the whole conurbation, and
the cordon matrix of a cut-out (which trips enter, leave or cross it, and
where).

    python -m src.simulation.assignment data/cities/la-serena-coquimbo.json \\
        --cutout data/cities/la-serena-aguirre-ruta5-v1.json \\
        -o data/demand/la-serena-aguirre-ruta5-cordon.json

Method (classic four-step "assignment" step, kept simple):
  * Graph: the conurbation network JSON (osm_import), one directed link per
    street and direction. Free-flow time = length / speed, plus a delay at
    the downstream junction (signal SIGNAL_DELAY_S, yield YIELD_DELAY_S).
    Capacity = lanes × SAT_FLOW, halved at signals.
  * Zones: each EOD zone loads at up to CONNECTORS junctions inside it
    (local streets). Intercity traffic loads at the main-road entries on
    the city limits (eod_demand.INTERCITY_VEH_DAY), half crossing to another
    entry, half to the zones by attraction.
  * Each hour is assigned incrementally (INCREMENTS slices, shortest paths
    by current time, BPR delays updated in between).
  * Cordon: every path is followed through the cut-out's bbox. Where it
    crosses the bbox edge, the nearest border node of the cut-out network
    is its entry or exit; a path that starts (ends) inside starts (ends)
    at its zone's points. Positions are stored as lat/lon so the file does
    not depend on either network's local metres.

Volumes are at survey level (growth 1, survey months); eod_demand applies
growth and the month factor when it loads the cordon file.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

from src.simulation.eod_demand import DEFAULT_EOD, INTERCITY_VEH_DAY, _point_in_ring

SAT_FLOW = 1800.0       # veh/h per lane
SIGNAL_DELAY_S = 15.0
YIELD_DELAY_S = 4.0
CONNECTORS = 3
INCREMENTS = 4
BORDER_MATCH_M = 120.0
REPORT_HOURS = (7, 13, 18)   # survey peaks: morning, lunch, evening


class Network:
    def __init__(self, net: dict):
        self.net = net
        lat0, lon0 = net["origin_latlon"]
        self.lat0, self.lon0 = lat0, lon0
        self.kx = math.cos(math.radians(lat0)) * 111_320.0
        self.ky = 110_540.0
        self.nodes = {i["key"]: i for i in net["intersections"]}
        self.links = []          # (from, to, t0, cap, pts)
        self.out = defaultdict(list)
        for s in net["streets"]:
            L = sum(math.dist(p, q) for p, q in zip(s["points"], s["points"][1:]))
            v = max(5.0, s["speed_kmh"] / 3.6)
            for a, b, pts in ((s["from"], s["to"], s["points"]),
                              (s["to"], s["from"], s["points"][::-1])):
                if (a, b) != (s["from"], s["to"]) and s["oneway"]:
                    continue
                nb = self.nodes[b]
                junction = SIGNAL_DELAY_S if nb["signal"] else (
                    YIELD_DELAY_S if nb["priority"] and s["key"] not in nb["priority"] else 0.0)
                cap = s["lanes"] * SAT_FLOW * (0.5 if nb["signal"] else 1.0)
                k = len(self.links)
                self.links.append({"a": a, "b": b, "t0": L / v + junction, "cap": cap,
                                   "pts": pts, "class": s["class"],
                                   "name": s["name"] or s["class"]})
                self.out[a].append(k)

    def latlon(self, x, y):
        return (self.lat0 + y / self.ky, self.lon0 + x / self.kx)

    def xy(self, lat, lon):
        return ((lon - self.lon0) * self.kx, (lat - self.lat0) * self.ky)

    def shortest_tree(self, src: str, cost: list[float]) -> dict[str, int]:
        """Dijkstra from src: node → incoming link on the shortest path."""
        dist = {src: 0.0}
        pred: dict[str, int] = {}
        heap = [(0.0, src)]
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist.get(u, math.inf):
                continue
            for k in self.out[u]:
                v = self.links[k]["b"]
                nd = d + cost[k]
                if nd < dist.get(v, math.inf):
                    dist[v] = nd
                    pred[v] = k
                    heapq.heappush(heap, (nd, v))
        return pred


def _path(pred: dict[str, int], links, dst: str) -> list[int]:
    """Links from the tree's root to `dst`, in order."""
    out = []
    node = dst
    while node in pred:
        k = pred[node]
        out.append(k)
        node = links[k]["a"]
    return out[::-1]


def assign(full_path: Path, cutout_path: Path, eod_path: Path = DEFAULT_EOD, seed: int = 3) -> dict:
    t_start = time.time()
    full = Network(json.loads(full_path.read_text()))
    cut_net = json.loads(cutout_path.read_text())
    cut = Network(cut_net)
    eod = json.loads(eod_path.read_text())
    rng = random.Random(seed)

    # Cut-out bbox in full-network metres
    s, w, n, e = cut_net["bbox"]
    x0, y0 = full.xy(s, w)
    x1, y1 = full.xy(n, e)

    def inside(p):
        return x0 <= p[0] <= x1 and y0 <= p[1] <= y1

    # Zones and their connector nodes in the full network
    zones = {}
    for zid, z in eod["zones"].items():
        rings = [[full.xy(lat, lon) for lat, lon in r] for r in z["rings_latlon"]]
        zones[int(zid)] = rings
    local = {"residential", "living_street", "unclassified", "tertiary", "secondary", "primary"}
    node_ok = set()
    for s_ in full.net["streets"]:
        if s_["class"] in local:
            node_ok.add(s_["from"])
            node_ok.add(s_["to"])
    # Connectors must reach and be reached from the rest of the network
    cost0 = [lk["t0"] for lk in full.links]
    some = sorted(k for k, nd in full.nodes.items() if not nd["border"] and full.out[k])[0]
    fwd = set(full.shortest_tree(some, cost0)) | {some}
    rev_adj = defaultdict(list)
    for lk in full.links:
        rev_adj[lk["b"]].append(lk["a"])
    back, stack = {some}, [some]
    while stack:
        u = stack.pop()
        for v in rev_adj[u]:
            if v not in back:
                back.add(v)
                stack.append(v)
    connected = fwd & back
    in_zone = defaultdict(list)
    for key, nd in full.nodes.items():
        if nd["border"] or key not in node_ok or key not in connected:
            continue
        for zid, rings in zones.items():
            if any(_point_in_ring(nd["x"], nd["y"], r) for r in rings):
                in_zone[zid].append(key)
                break
    connectors = {}
    for zid, keys in in_zone.items():
        keys = sorted(keys)
        connectors[zid] = rng.sample(keys, k=min(CONNECTORS, len(keys)))

    # Intercity entries/exits: main roads at the conurbation's limits. The
    # two carriageways of a road are separate border nodes (one in, one
    # out): group border nodes within 150 m into one access.
    flow_of = {}
    for s_ in full.net["streets"]:
        for end in (s_["from"], s_["to"]):
            if full.nodes[end]["border"] and INTERCITY_VEH_DAY.get(s_["class"]):
                flow_of[end] = max(flow_of.get(end, 0.0), INTERCITY_VEH_DAY[s_["class"]])
    has_in = {lk["b"] for lk in full.links}
    groups: list[list[str]] = []
    for node in sorted(flow_of):
        p = (full.nodes[node]["x"], full.nodes[node]["y"])
        for g in groups:
            q = (full.nodes[g[0]]["x"], full.nodes[g[0]]["y"])
            if math.dist(p, q) < 150.0:
                g.append(node)
                break
        else:
            groups.append([node])
    accesses = []   # (entry nodes, exit nodes, veh/day per direction)
    for g in groups:
        ins = [x for x in g if full.out[x]]
        outs = [x for x in g if x in has_in]
        if ins and outs:
            accesses.append((ins, outs, max(flow_of[x] for x in g)))

    # Demand per hour: (origin node, destination node, veh, tag)
    hourly = eod["vehicles_by_hour"]
    tot_h = sum(hourly)
    attract = defaultdict(float)
    for _, d, _, veh in eod["od"]:
        if d in connectors:
            attract[d] += veh
    att_tot = sum(attract.values())
    demand = defaultdict(list)
    for o, d, h, veh in eod["od"]:
        co, cd = connectors.get(o), connectors.get(d)
        if not co or not cd or o == d:
            continue
        share = veh / (len(co) * len(cd))
        for a in co:
            for b in cd:
                if a != b:
                    demand[h].append((a, b, share, ("urban", o, d)))
    for i, (ins, outs, per_day) in enumerate(accesses):
        others = [acc for j, acc in enumerate(accesses) if j != i]
        for h in range(24):
            v = per_day * hourly[h] / tot_h
            for o_ins, o_outs, _ in others:
                share = v * 0.5 / len(others) / (len(ins) * len(o_outs))
                for a in ins:
                    for b in o_outs:
                        demand[h].append((a, b, share, ("intercity", None, None)))
            rest = v * (0.5 if others else 1.0)
            for zid, a_ in attract.items():
                for c in connectors[zid]:
                    vv = rest * a_ / att_tot / len(connectors[zid])
                    for a in ins:
                        demand[h].append((a, c, vv / len(ins), ("intercity", None, zid)))
                    for b in outs:
                        demand[h].append((c, b, vv / len(outs), ("intercity", zid, None)))

    # Links of the full network that touch the cut-out, and where they cross it
    cut_entries, cut_exits = [], []
    for i in cut_net["intersections"]:
        if i["border"]:
            ax, ay = i.get("anchor", (i["x"], i["y"]))   # bbox crossing when the cut has an entry buffer
            lat, lon = cut.latlon(ax, ay)
            p = full.xy(lat, lon)
            cut_entries.append(p)
            cut_exits.append(p)

    def nearest_border(p):
        best, bd = None, BORDER_MATCH_M
        for q in cut_entries:
            d = math.dist(p, q)
            if d < bd:
                best, bd = q, d
        return best

    # Assignment, hour by hour
    junction_flow = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    cordon = defaultdict(float)   # (o kind, o ref, d kind, d ref, hour, tag) → veh
    stats = defaultdict(float)
    for h in range(24):
        trips = demand.get(h, [])
        if not trips:
            continue
        flow = [0.0] * len(full.links)
        by_origin = defaultdict(list)
        for a, b, v, tag in trips:
            by_origin[a].append((b, v, tag))
        busy = sum(v for _, _, v, _ in trips) > 0.3 * max(hourly) * 1.0
        incs = INCREMENTS if busy else 1
        for step in range(incs):
            cost = [lk["t0"] * (1 + 0.15 * (flow[k] / lk["cap"]) ** 4)
                    for k, lk in enumerate(full.links)]
            for a, rows in by_origin.items():
                pred = full.shortest_tree(a, cost)
                for b, v, tag in rows:
                    if b not in pred:
                        stats["unroutable"] += v / incs
                        continue
                    path = _path(pred, full.links, b)
                    for k in path:
                        flow[k] += v / incs
                    _cordon(path, full.links, inside, nearest_border, full.nodes,
                            a, b, v / incs, h, tag, cordon, stats)
        if h in REPORT_HOURS:
            for k, f in enumerate(flow):
                if f > 0:
                    lk = full.links[k]
                    junction_flow[lk["b"]][h][lk["name"]] += f
        print(f"hour {h:2d}: {sum(v for _, _, v, _ in trips):8.0f} veh, "
              f"{len(by_origin)} origins, {incs} increments, {time.time() - t_start:.0f}s", flush=True)

    # Store with lat/lon positions
    def ref(kind, r):
        if kind == "border":
            lat, lon = full.latlon(*r)
            return [round(lat, 7), round(lon, 7)]
        return r

    rows = [[ok, ref(ok, orf), dk, ref(dk, drf), h, tag, round(v, 3)]
            for (ok, orf, dk, drf, h, tag), v in sorted(cordon.items(), key=str) if v > 0.01]
    junctions = {}
    for node, hours in junction_flow.items():
        nd = full.nodes[node]
        peak = max(sum(v.values()) for v in hours.values())
        if nd["border"] or (not nd["signal"] and peak < 1500):
            continue
        lat, lon = full.latlon(nd["x"], nd["y"])
        junctions[node] = {
            "latlon": [round(lat, 6), round(lon, 6)], "signal": nd["signal"],
            "veh_h": {str(h): {name: round(v) for name, v in sorted(a.items())}
                      for h, a in sorted(hours.items())},
        }
    return {
        "full_network": full_path.name, "cutout": cutout_path.name,
        "junction_flows_survey_level": junctions,
        "rows_format": ["origin kind", "origin (zone id | [lat, lon])",
                        "destination kind", "destination", "hour", "urban|intercity", "veh/h"],
        "rows": rows,
        "report": {k: round(v) for k, v in stats.items()},
    }


def _cordon(path, links, inside, nearest_border, nodes, a, b, v, h, tag, cordon, stats):
    """Split one assigned path into its pieces inside the cut-out."""
    kind, zo, zd = tag
    pos = lambda node: (nodes[node]["x"], nodes[node]["y"])  # noqa: E731
    cur_in = inside(pos(a))
    start = ("zone", zo) if cur_in and zo is not None else None
    if cur_in and zo is None:
        start = ("border", nearest_border(pos(a)) or pos(a))
    for k in path:
        lk = links[k]
        nxt_in = inside(pos(lk["b"]))
        if nxt_in == cur_in:
            # may cross the box and come back within one link: ignore
            continue
        cross = _crossing(lk["pts"], inside)
        border = nearest_border(cross) if cross else None
        if nxt_in:
            start = ("border", border) if border else None
            if border is None:
                stats["unmatched_crossing"] += v
        else:
            if start and border:
                _add(cordon, start, ("border", border), h, kind, v)
                stats["through" if start[0] == "border" else "outbound"] += v
            elif start:
                stats["unmatched_crossing"] += v
            start = None
        cur_in = nxt_in
    if cur_in and start:
        end = ("zone", zd) if zd is not None else None
        if end:
            _add(cordon, start, end, h, kind, v)
            stats["inbound" if start[0] == "border" else "inside"] += v


def _crossing(pts, inside):
    for p, q in zip(pts, pts[1:]):
        if inside(p) != inside(q):
            return ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2) if math.dist(p, q) < 30 else \
                _bisect(p, q, inside)
    return None


def _bisect(p, q, inside):
    a, b = p, q
    for _ in range(20):
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if inside(m) == inside(a):
            a = m
        else:
            b = m
    return a


def _add(cordon, o, d, h, kind, v):
    ok, orf = o
    dk, drf = d
    cordon[(ok, tuple(orf) if ok == "border" else orf,
            dk, tuple(drf) if dk == "border" else drf, h, kind)] += v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("full_network")
    ap.add_argument("--cutout", required=True)
    ap.add_argument("--eod", default=str(DEFAULT_EOD))
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()
    out = assign(Path(args.full_network), Path(args.cutout), Path(args.eod))
    Path(args.output).write_text(json.dumps(out, separators=(",", ":")))
    print(json.dumps(out["report"], indent=1), len(out["rows"]), "rows")


if __name__ == "__main__":
    main()
