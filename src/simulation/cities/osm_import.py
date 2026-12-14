"""
OpenStreetMap → network JSON for the simulator.

    python -m src.simulation.cities.osm_import data/osm/la-serena-centro.json \\
        --bbox -29.9110,-71.2640,-29.8950,-71.2400 -o data/cities/la-serena-centro.json

With --fetch the Overpass answer is downloaded first (and saved to the
given input path).

Input: an Overpass API JSON answer with the drivable ways of an area and
their nodes (see data/osm/README.md for the query). Pure Python, no
dependencies. Output: a network description that `osm_city.build_osm_city`
turns into a City; it is deterministic (same input, same file).

Steps:
  1. Keep drivable ways, motorways included (grade-separated: they only
     meet other roads at their ramps). Read one-way (implied on roundabouts
     and motorways), lanes, maxspeed, class, name.
  2. Project to metres (equirectangular around the bbox centre; x East,
     y North) and split ways at junctions (nodes shared by several ways).
  3. Clip: keep edges with at least one end inside the bbox. Ends outside
     become border nodes (where traffic enters and leaves the map).
  4. Merge junction nodes so close that not even one car fits between
     their stop lines (less than STORAGE_M once each junction's half
     width is taken off). Nodes further apart stay separate junctions: a
     boulevard's two carriageways are two crossings joined by a short
     link across the median, where vehicles wait.
  5. Signals: a traffic_signals node on a junction signalises it; one on
     the approach (how Chile is usually mapped: at the stop line) signalises
     the junction it leads to if within SIGNAL_SNAP_M, or within
     SIGNAL_SNAP_FAR_M when it is not a pedestrian crossing's (not tagged
     crossing, no crossing=traffic_signals node within PED_SIGNAL_M): stop
     lines set back from wide junctions. Others are mid-block
     pedestrian crossings and are reported, not modelled. Signalised nodes
     with fewer than 3 legs are dropped. Signals joined by links shorter than
     COMPLEX_M (both carriageways of a boulevard) form a complex: same
     axes, same stage order, same timing, so they switch together.
     Field checks (data/osm/verificacion-terreno.json, see `load_field`)
     can force a junction to be signalised.
  6. Join edges through pass-through nodes (2 legs, same attributes).
  7. Keep the strongly connected part of the network (every trip can get
     anywhere and leave), counting the outside as one node joined to every
     border node.
  8. Stages: the approaches of each signal split into two groups by axis
     (one axis per complex). When every approach shares one axis (merges,
     ramps, Y junctions, one-way pairs), the approaches are split into the
     two groups that keep each named street together and are furthest
     apart in angle (`_split_fallback`) instead of dropping the signal.
     Unsignalised junctions: the streets of the highest class have priority
     (roundabout ring over its entries); equal classes → right-hand rule.
  9. Banned movements (`intersections[].banned`, [in street, out street]):
     OSM turn restrictions (relations type=restriction: no_* / only_*, via a
     node or a way, also when the via node or way lies inside a merged
     junction) and right-in/right-out field checks (only right turns and
     the major road's through movements). A ban that would leave an
     approach with no way out is not applied. The Rust core routes around
     banned movements; the Python reference simulator ignores them.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

DRIVABLE = {
    "motorway": 7, "motorway_link": 5,
    "trunk": 6, "primary": 5, "secondary": 4, "tertiary": 3,
    "unclassified": 2, "residential": 2, "living_street": 1,
    "trunk_link": 5, "primary_link": 4, "secondary_link": 3, "tertiary_link": 2,
}
DEFAULT_SPEED_KMH = {"motorway": 100, "motorway_link": 60, "trunk": 60, "trunk_link": 50,
                     "living_street": 20}
URBAN_SPEED_KMH = 50          # Chilean urban limit
DEFAULT_LANES_ONEWAY = {"motorway": 2, "trunk": 2, "primary": 2, "secondary": 2}
LANE_WIDTH = 3.5
STORAGE_M = 7.0               # room for one car between two stop lines; less → one junction
COMPLEX_M = 40.0              # signals joined by a link this short run as one complex
SIGNAL_SNAP_M = 35.0          # approach signal → junction ahead within this
SIGNAL_SNAP_FAR_M = 50.0      # … or within this if not a pedestrian crossing signal
PED_SIGNAL_M = 15.0           # a signal this close to a signalised crossing is the crossing's
ROUNDABOUT_RANK = 10

OVERPASS_URLS = (
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)
OVERPASS_QUERY = (
    '[out:json][timeout:180];(way["highway"~"^(motorway|trunk|primary|secondary|tertiary|'
    'unclassified|residential|living_street|motorway_link|trunk_link|primary_link|'
    'secondary_link|tertiary_link)$"]({bbox});node["highway"="traffic_signals"]({bbox});'
    'node["highway"~"^(stop|give_way)$"]({bbox});rel["type"="restriction"]({bbox}););'
    '(._;>;);out body;'
)
RESTRICTION_QUERY = '[out:json][timeout:90];rel["type"="restriction"]({bbox});out body;'
FIELD_DEFAULT = "data/osm/verificacion-terreno.json"


def fetch_overpass(bbox: tuple[float, float, float, float], path: str,
                   query: str = OVERPASS_QUERY) -> None:
    """Download drivable ways and signals of `bbox` (S, W, N, E) to `path`,
    trying each Overpass server in turn."""
    q = query.format(bbox=",".join(f"{x:.6f}" for x in bbox))
    body = urllib.parse.urlencode({"data": q}).encode()
    last: Exception | None = None
    for attempt in range(3):
        for url in OVERPASS_URLS:
            try:
                req = urllib.request.Request(
                    url, data=body, headers={"User-Agent": "semaforos-ia-importer/0.1"}
                )
                with urllib.request.urlopen(req, timeout=300) as r:
                    raw = r.read()
                json.loads(raw)  # an error page is not JSON
                with open(path, "wb") as f:
                    f.write(raw)
                return
            except Exception as e:  # noqa: BLE001 - try the next server
                last = e
        time.sleep(20 * (attempt + 1))
    raise RuntimeError(f"Overpass download failed: {last}")


def _num(v, default=None):
    try:
        return float(str(v).split(";")[0].strip())
    except (TypeError, ValueError):
        return default


class _UF:
    def __init__(self):
        self.p: dict = {}

    def find(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # deterministic root: smallest id
            lo, hi = sorted((ra, rb))
            self.p[hi] = lo


def _bearing(p, q) -> float:
    return math.degrees(math.atan2(q[1] - p[1], q[0] - p[0])) % 360.0


def _length(pts) -> float:
    return sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))


def load_field(path, bbox) -> list[dict]:
    """Field checks (Street View or on site) that override the map, for the
    points inside `bbox`. File: {"points": [{"name", "latlon": [lat, lon],
    "radius_m", "signal": true | "riro": "<major road name>", "source"}]}:
      signal  the junctions within radius_m are signalised;
      riro    right-in / right-out: at the junctions within radius_m where
              the major road meets other streets, only right turns and the
              major road's through movements are allowed (raised median)."""
    p = Path(path)
    if not p.exists():
        return []
    s, w, n, e = bbox
    return [pt for pt in json.loads(p.read_text())["points"]
            if s <= pt["latlon"][0] <= n and w <= pt["latlon"][1] <= e]


def _turn(in_heading: float, out_heading: float) -> str:
    """movements.classify_turn, on the headings at the junction."""
    d = ((out_heading - in_heading + 180.0) % 360.0) - 180.0
    if abs(d) >= 150.0:
        return "u_turn"
    if d > 30.0:
        return "left"
    if d < -30.0:
        return "right"
    return "through"


def _rev(ed: dict) -> dict:
    """The same two-way edge, walked the other way."""
    return {**ed, "a": ed["b"], "b": ed["a"], "pts": ed["pts"][::-1],
            "ma": ed["mb"], "mb": ed["ma"], "wa": ed["wb"], "wb": ed["wa"]}


def import_overpass(data: dict, bbox: tuple[float, float, float, float], name: str = "",
                    restrictions: list[dict] | None = None, field: list[dict] | None = None,
                    entry_buffer_m: float = 0.0) -> dict:
    """`restrictions`: extra relation elements (type=restriction) besides
    those in `data`; `field`: field checks (`load_field`); `entry_buffer_m`:
    every street that crosses the bbox is prolonged this far beyond the
    edge, along its real geometry (or up to the next OSM junction), so that
    the entry link is not a few metres between the border and the first
    junction (a vehicle born on a 10 m link queues at once and the entry
    wait is an artefact of the cut). The border node sits at the end of the
    prolongation and keeps the bbox crossing as `anchor` (x, y), which is
    what the cordon (assignment.py) and the demand (eod_demand.py) use."""
    s, w, n, e = bbox
    lat0, lon0 = (s + n) / 2.0, (w + e) / 2.0
    kx = math.cos(math.radians(lat0)) * 111_320.0
    ky = 110_540.0

    elements = data["elements"]
    osm_nodes = {el["id"]: el for el in elements if el["type"] == "node"}

    cut_xy: dict[int, tuple[float, float]] = {}  # border nodes made by clipping
    anchor_xy: dict[int, tuple[float, float]] = {}  # where the street crosses the bbox

    def xy(nid):
        if nid in cut_xy:
            return cut_xy[nid]
        nd = osm_nodes[nid]
        return ((nd["lon"] - lon0) * kx, (nd["lat"] - lat0) * ky)

    box = ((w - lon0) * kx, (s - lat0) * ky, (e - lon0) * kx, (n - lat0) * ky)

    def clip(pts):
        """Cut a polyline that starts inside the box where it first leaves it."""
        x0, y0, x1, y1 = box
        out = [pts[0]]
        for p, q in zip(pts, pts[1:]):
            if x0 <= q[0] <= x1 and y0 <= q[1] <= y1:
                out.append(q)
                continue
            # first exit: smallest t in (0, 1] where the segment meets the box
            t = 1.0
            for i, (lo, hi) in enumerate(((x0, x1), (y0, y1))):
                d = q[i] - p[i]
                for lim in (lo, hi):
                    if d and 0.0 < (lim - p[i]) / d <= t:
                        tt = (lim - p[i]) / d
                        o = p[1 - i] + tt * (q[1 - i] - p[1 - i])
                        olo, ohi = (y0, y1) if i == 0 else (x0, x1)
                        if olo - 1e-6 <= o <= ohi + 1e-6:
                            t = tt
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
            break
        return out

    node_ways: dict[int, list[tuple[int, int]]] = defaultdict(list)  # filled once the ways are read

    def outward(ed, rev):
        """Points of the street beyond its end that lies outside the box: the rest of
        its OSM way and, when the way ends, the straightest continuation (same name
        preferred) through the junction, up to 12 hops."""
        wn, i0, i1 = ed["way"]
        step = -1 if rev else 1
        j = i0 if rev else i1                     # index in the way of the outside end
        seen = {ed["osm_id"]}
        for _ in range(12):
            k = j + step
            while 0 <= k < len(wn):
                yield xy(wn[k])
                j = k
                k += step
            if not 0 <= j - step < len(wn):
                return
            here, prev = xy(wn[j]), xy(wn[j - step])
            h = math.atan2(here[1] - prev[1], here[0] - prev[0])
            best = None
            for wi, pos in node_ways.get(wn[j], ()):
                w2 = ways[wi]
                if w2["osm_id"] in seen:
                    continue
                for st in (1, -1):
                    if not 0 <= pos + st < len(w2["nodes"]):
                        continue
                    nxt = xy(w2["nodes"][pos + st])
                    d = abs((math.atan2(nxt[1] - here[1], nxt[0] - here[0]) - h + math.pi)
                            % (2 * math.pi) - math.pi)
                    key = (d + (0.0 if w2["name"] == ed["name"] else 0.5), w2["osm_id"], st)
                    if d < math.radians(60) and (best is None or key < best[0]):
                        best = (key, wi, pos, st)
            if best is None:
                return
            _, wi, j, step = best
            seen.add(ways[wi]["osm_id"])
            wn = ways[wi]["nodes"]

    def prolong(ed, rev, clipped):
        """`clipped` is the clip of the edge's polyline (reversed when `rev`, so that it
        starts inside): add back up to entry_buffer_m of the street beyond the exit point."""
        if entry_buffer_m <= 0 or len(clipped) < 2:
            return clipped
        pts = ed["pts"][::-1] if rev else ed["pts"]
        k = len(clipped) - 1                      # pts[k-1] inside, pts[k] the first outside
        if k >= len(pts):
            return clipped
        x0, y0, x1, y1 = box
        out, left, cur = list(clipped), entry_buffer_m, clipped[-1]
        for q in itertools.chain(pts[k:], outward(ed, rev)):
            if x0 <= q[0] <= x1 and y0 <= q[1] <= y1:
                break                             # the street comes back into the map
            d = math.dist(cur, q)
            if d >= left:
                if d > 0:
                    f = left / d
                    out.append((cur[0] + f * (q[0] - cur[0]), cur[1] + f * (q[1] - cur[1])))
                return out
            out.append(q)
            left -= d
            cur = q
        return out

    def inside(nid):
        nd = osm_nodes[nid]
        return s <= nd["lat"] <= n and w <= nd["lon"] <= e

    # ---- 1. ways ---------------------------------------------------------
    ways = []
    for el in sorted((x for x in elements if x["type"] == "way"), key=lambda x: x["id"]):
        t = el.get("tags", {})
        hw = t.get("highway")
        if hw not in DRIVABLE or t.get("access") in ("no", "private") or t.get("area") == "yes":
            continue
        nodes = [nid for nid in el["nodes"] if nid in osm_nodes]
        if len(nodes) < 2:
            continue
        ring = t.get("junction") in ("roundabout", "circular")
        # OSM: roundabouts and motorways are one-way unless tagged otherwise
        implied = ring or hw in ("motorway", "motorway_link")
        ow = t.get("oneway", "yes" if implied else "no")
        if ow == "-1":
            nodes = nodes[::-1]
            oneway = True
        else:
            oneway = ow in ("yes", "true", "1")
        lanes_tag = _num(t.get("lanes"))
        if oneway:
            lanes = int(lanes_tag or DEFAULT_LANES_ONEWAY.get(hw, 1))
        else:
            fwd, bwd = _num(t.get("lanes:forward")), _num(t.get("lanes:backward"))
            if fwd or bwd:
                lanes = int(max(fwd or 1, bwd or 1))
            else:
                lanes = int(max(1, (lanes_tag or 2) // 2))
        lanes = max(1, min(lanes, 4))
        speed = _num(t.get("maxspeed"), DEFAULT_SPEED_KMH.get(hw, URBAN_SPEED_KMH))
        ways.append({
            "osm_id": el["id"], "nodes": nodes, "class": hw,
            "rank": ROUNDABOUT_RANK if ring else DRIVABLE[hw],
            "oneway": oneway, "lanes": lanes, "speed": speed,
            "name": t.get("name", ""), "roundabout": ring,
        })

    for wi, wy in enumerate(ways):
        for pos, nid in enumerate(wy["nodes"]):
            node_ways[nid].append((wi, pos))

    # ---- 2. split at junctions ------------------------------------------
    uses: dict[int, int] = defaultdict(int)
    for wy in ways:
        for nid in wy["nodes"]:
            uses[nid] += 1
        uses[wy["nodes"][0]] += 1
        uses[wy["nodes"][-1]] += 1
    junction = {nid for nid, c in uses.items() if c >= 2}

    edges = []           # each: dict with a, b (osm node ids), pts, attrs
    node_on_edge = {}    # osm node id → (edge index, metres from a, metres to b)
    for wy in ways:
        seg = [wy["nodes"][0]]
        i0 = 0
        for i1, nid in enumerate(wy["nodes"][1:], start=1):
            seg.append(nid)
            if nid in junction:
                pts = [xy(k) for k in seg]
                idx = len(edges)
                L = _length(pts)
                acc = 0.0
                for k, (p, q) in zip(seg[1:-1], zip(pts, pts[1:])):
                    acc += math.dist(p, q)
                    node_on_edge[k] = (idx, acc, L - acc)
                edges.append({
                    "a": seg[0], "b": nid, "pts": pts,
                    **{k: wy[k] for k in ("class", "rank", "oneway", "lanes", "speed",
                                           "name", "roundabout", "osm_id")},
                    "way": (wy["nodes"], i0, i1),
                })
                seg = [nid]
                i0 = i1

    # ---- 3. clip ----------------------------------------------------------
    kept = []
    border: set[int] = set()
    for ed in edges:
        ia, ib = inside(ed["a"]), inside(ed["b"])
        if not (ia or ib):
            continue
        if ed["a"] == ed["b"]:
            continue
        if not ia:
            rev = ed["pts"][::-1]
            cl = clip(rev)
            pts = prolong(ed, True, cl)[::-1]
            cut = -(len(cut_xy) + 1)
            cut_xy[cut] = pts[0]
            anchor_xy[cut] = cl[-1]
            ed["a"], ed["pts"] = cut, pts
            border.add(cut)
        if not ib:
            cl = clip(ed["pts"])
            pts = prolong(ed, False, cl)
            cut = -(len(cut_xy) + 1)
            cut_xy[cut] = pts[-1]
            anchor_xy[cut] = cl[-1]
            ed["b"], ed["pts"] = cut, pts
            border.add(cut)
        if (ed["a"] in border or ed["b"] in border) and _length(ed["pts"]) < 5.0:
            continue
        kept.append(ed)
    index_of = {id(ed): i for i, ed in enumerate(edges)}
    kept_idx = {index_of[id(ed)] for ed in kept}

    # ---- 4. merge close junctions ----------------------------------------
    # Half the widest road at each node ≈ where its stop lines sit (as
    # City.compute_intersection_sizes places them)
    half = defaultdict(float)
    for ed in kept:
        hw = ed["lanes"] * LANE_WIDTH * (1 if ed["oneway"] else 2) / 2.0
        for k in (ed["a"], ed["b"]):
            half[k] = max(half[k], hw)
    uf = _UF()
    for ed in kept:
        uf.find(ed["a"])
        uf.find(ed["b"])
        if (ed["a"] not in border and ed["b"] not in border
                and _length(ed["pts"]) < half[ed["a"]] + half[ed["b"]] + STORAGE_M):
            uf.union(ed["a"], ed["b"])
    members: dict[int, list[int]] = defaultdict(list)
    for ed in kept:
        for k in (ed["a"], ed["b"]):
            r = uf.find(k)
            if k not in members[r]:
                members[r].append(k)
    centre = {
        r: (sum(xy(k)[0] for k in ms) / len(ms), sum(xy(k)[1] for k in ms) / len(ms))
        for r, ms in members.items()
    }
    is_border = {r: any(k in border for k in ms) for r, ms in members.items()}

    E = []  # contracted edges: a, b are cluster roots
    for ed in kept:
        ra, rb = uf.find(ed["a"]), uf.find(ed["b"])
        if ra == rb:
            continue  # inside a merged crossing
        pts = [centre[ra]] + ed["pts"][1:-1] + [centre[rb]]
        E.append({**ed, "a": ra, "b": rb, "pts": pts, "src": index_of[id(ed)],
                  "yield_ends": set(), "ma": ed["a"], "mb": ed["b"],
                  "wa": ed["osm_id"], "wb": ed["osm_id"]})

    # ---- 5. signals ------------------------------------------------------
    legs = defaultdict(int)
    for ed in E:
        legs[ed["a"]] += 1
        legs[ed["b"]] += 1
    signalised: set[int] = set()
    midblock = 0
    snapped_far = 0
    # signalised pedestrian crossings: a signal next to one is theirs
    ped_signals = [xy(k) for k, nd in osm_nodes.items()
                   if nd.get("tags", {}).get("crossing") == "traffic_signals"
                   or nd.get("tags", {}).get("crossing:signals") == "yes"]
    for nid, nd in osm_nodes.items():
        if nd.get("tags", {}).get("highway") != "traffic_signals":
            continue
        if nid in uf.p and uf.find(nid) in legs:
            signalised.add(uf.find(nid))
            continue
        loc = node_on_edge.get(nid)
        if loc is None or loc[0] not in kept_idx:
            continue
        ed = edges[loc[0]]
        _, from_a, to_b = loc
        # the junction ahead: for one-way edges only the downstream end
        cands = [(to_b, ed["b"])] if ed["oneway"] else [(to_b, ed["b"]), (from_a, ed["a"])]
        near = [(d, k) for d, k in cands if d <= SIGNAL_SNAP_M]
        if not near and "crossing" not in nd.get("tags", {}) and \
                not any(math.dist(xy(nid), q) <= PED_SIGNAL_M for q in ped_signals):
            near = [(d, k) for d, k in cands if d <= SIGNAL_SNAP_FAR_M]
            snapped_far += bool(near)
        if near:
            signalised.add(uf.find(min(near)[1]))
        else:
            midblock += 1
    # field checks: junctions seen signalised on site
    lat0_, lon0_ = lat0, lon0

    def field_xy(pt):
        return ((pt["latlon"][1] - lon0_) * kx, (pt["latlon"][0] - lat0_) * ky)

    forced = set()
    for pt in field or ():
        if pt.get("signal"):
            fx, fy = field_xy(pt)
            for r in legs:
                if math.dist(centre[r], (fx, fy)) <= pt.get("radius_m", 30.0) \
                        and legs[r] >= 3 and not is_border.get(r):
                    forced.add(r)
    forced_new = forced - signalised
    signalised |= forced
    signalised = {r for r in signalised if legs[r] >= 3 and not is_border.get(r)}

    # Stop / give-way signs: the approach they sit on yields at the junction
    # ahead (direction=forward/backward says which way, for two-way streets)
    by_src = defaultdict(list)
    for ed in E:
        by_src[ed["src"]].append(ed)
    signs = 0
    for nid, nd in osm_nodes.items():
        tags = nd.get("tags", {})
        if tags.get("highway") not in ("stop", "give_way"):
            continue
        loc = node_on_edge.get(nid)
        if loc is None:
            continue
        idx, from_a, to_b = loc
        for ed in by_src.get(idx, ()):
            d = tags.get("direction")
            if ed["oneway"] or d == "forward":
                end, dist = ed["b"], to_b
            elif d == "backward":
                end, dist = ed["a"], from_a
            else:
                end, dist = (ed["b"], to_b) if to_b <= from_a else (ed["a"], from_a)
            if dist <= SIGNAL_SNAP_M:
                ed["yield_ends"].add(end)
                signs += 1

    # ---- 6. join pass-through nodes --------------------------------------
    def attrs(ed):
        return (ed["oneway"], ed["lanes"], ed["speed"], ed["class"], ed["roundabout"])

    # One pass: a merge replaces two edges by one at the far ends, so no
    # other node's number of legs changes.
    live = dict(enumerate(E))
    at = defaultdict(set)
    for k, ed in live.items():
        at[ed["a"]].add(k)
        at[ed["b"]].add(k)
    next_id = len(E)
    for node in sorted(at):
        ids = sorted(at[node])
        if len(ids) != 2 or node in signalised or is_border.get(node):
            continue
        e1, e2 = live[ids[0]], live[ids[1]]
        if attrs(e1) != attrs(e2):
            continue
        # orient e1 → node → e2
        if e1["b"] != node:
            if e1["oneway"]:
                e1, e2 = e2, e1
            else:
                e1 = _rev(e1)
        if e1["b"] != node:
            continue
        if e2["a"] != node:
            if e2["oneway"]:
                continue  # two one-ways pointing at each other: not a pass
            e2 = _rev(e2)
        if e1["a"] == e2["b"] or e1["a"] == node or e2["b"] == node:
            continue  # would form a loop
        merged = {**e1, "b": e2["b"], "pts": e1["pts"] + e2["pts"][1:],
                  "mb": e2["mb"], "wb": e2["wb"],
                  "name": e1["name"] or e2["name"],
                  "yield_ends": (e1["yield_ends"] | e2["yield_ends"]) - {node}}
        for k in ids:
            ed = live.pop(k)
            at[ed["a"]].discard(k)
            at[ed["b"]].discard(k)
        live[next_id] = merged
        at[merged["a"]].add(next_id)
        at[merged["b"]].add(next_id)
        next_id += 1
    E = list(live.values())

    # Parallel duplicates (same direction, same ends): keep the widest
    best = {}
    for ed in E:
        keys = [(ed["a"], ed["b"])] + ([] if ed["oneway"] else [(ed["b"], ed["a"])])
        for k in keys:
            if k not in best or (ed["lanes"], -_length(ed["pts"])) > (best[k]["lanes"], -_length(best[k]["pts"])):
                best[k] = ed
    E = [ed for ed in E if all(best.get(k) is ed for k in
                               [(ed["a"], ed["b"])] + ([] if ed["oneway"] else [(ed["b"], ed["a"])]))]

    # ---- 7. strongly connected part --------------------------------------
    OUT = "out"
    adj = defaultdict(set)
    for ed in E:
        adj[ed["a"]].add(ed["b"])
        if not ed["oneway"]:
            adj[ed["b"]].add(ed["a"])
    nodes_all = {ed["a"] for ed in E} | {ed["b"] for ed in E}
    for r in nodes_all:
        if is_border.get(r):
            adj[r].add(OUT)
            adj[OUT].add(r)
    comp = _largest_scc(nodes_all | {OUT}, adj)
    E = [ed for ed in E if ed["a"] in comp and ed["b"] in comp
         and (not ed["oneway"] or ed["b"] in adj[ed["a"]])]
    used = {ed["a"] for ed in E} | {ed["b"] for ed in E}
    signalised &= used

    # ---- 8. output -------------------------------------------------------
    node_key = {r: f"n{r}" for r in used}
    E.sort(key=lambda ed: (ed["a"], ed["b"], ed["osm_id"]))
    streets = []
    for i, ed in enumerate(E):
        ed["key"] = f"s{i}"
        streets.append({
            "key": ed["key"], "from": node_key[ed["a"]], "to": node_key[ed["b"]],
            "points": [[round(x, 2), round(y, 2)] for x, y in ed["pts"]],
            "oneway": ed["oneway"], "lanes": ed["lanes"], "speed_kmh": ed["speed"],
            "class": ed["class"], "rank": ed["rank"], "name": ed["name"],
            "roundabout": ed["roundabout"], "osm_way": ed["osm_id"],
        })

    at = defaultdict(list)
    for ed in E:
        at[ed["a"]].append(ed)
        at[ed["b"]].append(ed)

    def approach_heading(ed, node):
        """Travel heading of `ed` arriving at `node` (None if it can't)."""
        if ed["b"] == node:
            return _bearing(ed["pts"][-2], ed["pts"][-1])
        if not ed["oneway"]:
            return _bearing(ed["pts"][1], ed["pts"][0])
        return None

    # Signal complexes: signalised junctions joined by short links share
    # one axis split, so stage k means the same road axis at all of them
    # OSM usually maps the signal at the stop line before the first
    # carriageway only; the far carriageway is driven by the same signal.
    # One hop: a crossing within COMPLEX_M of a signal joins it (not a
    # merge or a diverge: those need two ways in and two ways out).
    def ways_in_out(node):
        n_in = sum(1 for ed in at[node] if ed["b"] == node or not ed["oneway"])
        n_out = sum(1 for ed in at[node] if ed["a"] == node or not ed["oneway"])
        return n_in, n_out

    extra = set()
    for ed in E:
        if _length(ed["pts"]) > COMPLEX_M:
            continue
        for near, far in ((ed["a"], ed["b"]), (ed["b"], ed["a"])):
            if near in signalised and far not in signalised and not is_border.get(far) \
                    and len(at[far]) >= 3 and min(ways_in_out(far)) >= 2:
                extra.add(far)
    signalised |= extra

    cx = _UF()
    for ed in E:
        if ed["a"] in signalised and ed["b"] in signalised and _length(ed["pts"]) <= COMPLEX_M:
            cx.union(ed["a"], ed["b"])
    complex_of = {r: cx.find(r) for r in signalised}
    approaches = {r: [(ed["key"], h) for ed in at[r] if (h := approach_heading(ed, r)) is not None]
                  for r in signalised}
    pooled = defaultdict(list)
    for r in sorted(signalised):
        pooled[complex_of[r]] += approaches[r]
    axis_of = {c: _main_axis(ap) for c, ap in pooled.items()}

    key_name = {ed["key"]: ed["name"] for ed in E}
    banned, ban_report = _banned_movements(E, at, used, node_key, members, uf, kept, border,
                                           data, restrictions, field, centre, is_border, kx, ky,
                                           lat0, lon0, approach_heading)

    intersections, signals, dropped_axis, split_fallback = [], [], 0, 0
    for r in sorted(used):
        stages = None
        if r in signalised:
            ap = approaches[r]
            h0 = axis_of[complex_of[r]]
            g0 = sorted(k for k, h in ap if _axis_diff(h, h0) < 45.0)
            g1 = sorted(k for k, h in ap if _axis_diff(h, h0) >= 45.0)
            stages = [g0, g1] if g0 and g1 else None
            fallback = not stages
            if fallback:
                stages = _split_fallback(ap, key_name, h0)
                split_fallback += bool(stages)
        if r in signalised and not stages:
            dropped_axis += 1
        if stages:
            signals.append({"node": node_key[r], "stages": stages,
                            "complex": node_key[complex_of[r]],
                            "headings": {k: round(h, 1) for k, h in ap},
                            **({"split": "fallback"} if fallback else {})})
        priority = [] if stages else _main_road(r, at[r])
        intersections.append({
            "key": node_key[r], "x": round(centre[r][0], 2), "y": round(centre[r][1], 2),
            "border": bool(is_border.get(r)), "signal": bool(stages),
            **({"anchor": [round(anchor[0], 2), round(anchor[1], 2)]}
               if (anchor := _anchor(members[r], anchor_xy)) and entry_buffer_m > 0 else {}),
            "roundabout": any(ed["roundabout"] for ed in at[r]),
            "priority": [] if stages else priority,
            **({"banned": banned[r]} if banned.get(r) else {}),
        })

    entries, exits = [], []
    for r in sorted(used):
        if not is_border.get(r):
            continue
        for ed in at[r]:
            if ed["a"] == r or not ed["oneway"]:
                entries.append({"node": node_key[r], "street": ed["key"],
                                "rank": DRIVABLE.get(ed["class"], 2)})
            if ed["b"] == r or not ed["oneway"]:
                exits.append({"node": node_key[r], "street": ed["key"]})

    return {
        "name": name,
        "source": "OpenStreetMap contributors (ODbL)",
        "bbox": [s, w, n, e],
        "origin_latlon": [lat0, lon0],
        "intersections": intersections,
        "streets": streets,
        "signals": signals,
        "entries": entries,
        "exits": exits,
        "report": {
            "osm_signal_nodes": sum(1 for nd in osm_nodes.values()
                                    if nd.get("tags", {}).get("highway") == "traffic_signals"),
            "signalised_junctions": len(signals),
            "signal_complexes": len({sg["complex"] for sg in signals}),
            "signals_extended_across_median": len(extra),
            "merged_junctions": sum(1 for ms in members.values() if len(ms) > 1),
            "midblock_signals_ignored": midblock,
            "signals_dropped_one_axis": dropped_axis,
            "signals_split_fallback": split_fallback,
            "signals_snapped_far": snapped_far,
            "signals_forced_by_field": len(forced_new & used),
            **ban_report,
            "stop_give_way_signs": signs,
            "junctions_right_hand_rule": sum(
                1 for i in intersections
                if not i["signal"] and not i["border"] and not i["priority"]
                and len(at[int(i["key"][1:])]) >= 3
            ),
            "streets": len(streets),
            "intersections": len(intersections),
            "border_nodes": sum(1 for i in intersections if i["border"]),
            "total_km": round(sum(_length(ed["pts"]) * (1 if ed["oneway"] else 2)
                                  for ed in E) / 1000.0, 1),
        },
    }


def _anchor(ms, anchor_xy):
    pts = [anchor_xy[k] for k in ms if k in anchor_xy]
    if not pts:
        return None
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def _split_fallback(ap: list[tuple[str, float]], key_name: dict, h0: float):
    """Two stages for a signal whose approaches all share one axis: of every
    split in two non-empty groups, the one that keeps each named street in
    one group and, among those, has the widest angle between the groups.
    Group 0 is the one nearest the complex axis `h0`. None if < 2 approaches."""
    n = len(ap)
    if n < 2:
        return None
    best = None
    for mask in range(1, 2 ** (n - 1)):
        g = [[], []]
        for i, (k, h) in enumerate(ap):
            g[(mask >> i) & 1].append((k, h))
        if not g[0] or not g[1]:
            continue
        names0 = {key_name.get(k) for k, _ in g[0]} - {""}
        names1 = {key_name.get(k) for k, _ in g[1]} - {""}
        split_names = len(names0 & names1)
        gap = min(_axis_diff(h1, h2) for _, h1 in g[0] for _, h2 in g[1])
        score = (split_names, -gap, mask)
        if best is None or score < best[0]:
            best = (score, g)
    g0, g1 = best[1]
    d0 = sum(_axis_diff(h, h0) for _, h in g0) / len(g0)
    d1 = sum(_axis_diff(h, h0) for _, h in g1) / len(g1)
    if d1 < d0:
        g0, g1 = g1, g0
    return [sorted(k for k, _ in g0), sorted(k for k, _ in g1)]


def _banned_movements(E, at, used, node_key, members, uf, kept, border, data, restrictions,
                      field, centre, is_border, kx, ky, lat0, lon0, approach_heading):
    """Movements (in street key, out street key) banned at each junction, by
    OSM turn restrictions and right-in/right-out field checks. Each movement
    is read as the chain of OSM ways it drives (the way it arrives on, the
    ways inside a merged junction, the way it leaves on) and the OSM nodes
    between them; a restriction matches its from / via / to in that chain."""
    rels = [el for el in data["elements"] if el["type"] == "relation"] + list(restrictions or [])
    seen, rules = set(), []
    unsupported = 0
    for el in rels:
        t = el.get("tags", {})
        if el["id"] in seen or t.get("type") != "restriction":
            continue
        seen.add(el["id"])
        kind = t.get("restriction") or t.get("restriction:motorcar")
        if not kind or "motorcar" in t.get("except", ""):
            continue
        fr = [m["ref"] for m in el["members"] if m["role"] == "from" and m["type"] == "way"]
        to = [m["ref"] for m in el["members"] if m["role"] == "to" and m["type"] == "way"]
        via = [(m["type"], m["ref"]) for m in el["members"] if m["role"] == "via"]
        if len(fr) != 1 or len(to) != 1 or not via or \
                not (kind.startswith("no_") or kind.startswith("only_")):
            unsupported += 1
            continue
        if via[0][0] == "node" and len(via) == 1:
            rules.append((el["id"], kind, fr[0], ("node", via[0][1]), to[0]))
        elif all(v[0] == "way" for v in via):
            rules.append((el["id"], kind, fr[0], ("ways", tuple(v[1] for v in via)), to[0]))
        else:
            unsupported += 1

    # ways inside merged junctions: member node -> [(next member node, way, metres)]
    inner = defaultdict(list)
    for ed in kept:
        a, b = ed["a"], ed["b"]
        if a in border or b in border or uf.find(a) != uf.find(b) or a == b:
            continue
        L = _length(ed["pts"])
        inner[a].append((b, ed["osm_id"], L))
        if not ed["oneway"]:
            inner[b].append((a, ed["osm_id"], L))

    def inner_path(src, dst):
        """(ways, nodes) from member src to member dst inside the junction."""
        if src == dst:
            return [], [src]
        dist, prev = {src: 0.0}, {}
        import heapq
        pq = [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if u == dst:
                break
            if d > dist[u]:
                continue
            for v, wy, L in inner[u]:
                if d + L < dist.get(v, float("inf")):
                    dist[v] = d + L
                    prev[v] = (u, wy)
                    heapq.heappush(pq, (d + L, v))
        if dst not in prev:
            return None
        ways, nodes, cur = [], [dst], dst
        while cur != src:
            u, wy = prev[cur]
            ways.append(wy)
            nodes.append(u)
            cur = u
        return ways[::-1], nodes[::-1]

    def out_heading(ed, node):
        pts = ed["pts"] if ed["a"] == node else ed["pts"][::-1]
        return _bearing(pts[0], pts[1])

    riro = []
    for pt in field or ():
        if pt.get("riro"):
            fx = (pt["latlon"][1] - lon0) * kx
            fy = (pt["latlon"][0] - lat0) * ky
            riro.append((pt, (fx, fy)))

    banned = defaultdict(set)
    hits = defaultdict(int)
    riro_nodes = set()
    for r in sorted(used):
        if is_border.get(r) or len(at[r]) < 3:
            continue
        ins = [ed for ed in at[r] if ed["b"] == r or not ed["oneway"]]
        outs = [ed for ed in at[r] if ed["a"] == r or not ed["oneway"]]
        major = None
        for pt, xy_ in riro:
            if math.dist(centre[r], xy_) <= pt.get("radius_m", 30.0) and \
                    any(ed["name"] == pt["riro"] for ed in at[r]):
                major = pt["riro"]
        for e1 in ins:
            m_in, w_in = (e1["mb"], e1["wb"]) if e1["b"] == r else (e1["ma"], e1["wa"])
            h_in = approach_heading(e1, r)
            for e2 in outs:
                if e2 is e1 and e1["oneway"]:
                    continue
                m_out, w_out = (e2["ma"], e2["wa"]) if e2["a"] == r else (e2["mb"], e2["wb"])
                path = inner_path(m_in, m_out)
                why = None
                if path is not None:
                    ways = [w_in] + path[0] + [w_out]
                    nodes = path[1]          # node i joins ways[i] and ways[i + 1]
                    for rid, kind, fr, via, to in rules:
                        for i in range(len(ways) - 1):
                            if ways[i] != fr:
                                continue
                            if via[0] == "node":
                                if nodes[i] != via[1]:
                                    continue
                                nxt = ways[i + 1]
                            else:
                                k = len(via[1])
                                if tuple(ways[i + 1:i + 1 + k]) != via[1] or i + 1 + k >= len(ways):
                                    continue
                                nxt = ways[i + 1 + k]
                            if (kind.startswith("no_") and nxt == to) or \
                                    (kind.startswith("only_") and nxt != to):
                                why = f"osm:{rid}"
                                break
                        if why:
                            break
                if not why and major:
                    turn = _turn(h_in, out_heading(e2, r))
                    both_major = e1["name"] == major and e2["name"] == major
                    if turn in ("left", "u_turn") or (turn == "through" and not both_major):
                        why = "field:riro"
                        riro_nodes.add(r)
                if why:
                    banned[r].add((e1["key"], e2["key"], why))
    # never leave an approach with no way out
    dropped = 0
    out = {}
    for r, bs in banned.items():
        ins = [ed for ed in at[r] if ed["b"] == r or not ed["oneway"]]
        outs = [ed for ed in at[r] if ed["a"] == r or not ed["oneway"]]
        keep = set()
        for e1 in ins:
            mine = {b for b in bs if b[0] == e1["key"]}
            allowed = [e2 for e2 in outs if not (e2 is e1 and e1["oneway"])
                       and e2["key"] not in {b[1] for b in mine}]
            # a U-turn back along the same street is not a way out
            if not [e2 for e2 in allowed if e2["key"] != e1["key"]]:
                dropped += len(mine)
                continue
            keep |= mine
        if keep:
            out[r] = sorted([a, b] for a, b, _ in keep)
            for _, _, why in keep:
                hits[why.split(":")[0]] += 1
    matched = {why.split(":", 1)[1] for bs in banned.values() for _, _, why in bs if why.startswith("osm:")}
    report = {
        "turn_restrictions_osm": len(rules) + unsupported,
        "turn_restrictions_matched": len(matched),
        "turn_restrictions_unsupported": unsupported,
        "banned_movements_osm": hits["osm"],
        "banned_movements_field_riro": hits["field"],
        "banned_dropped_no_way_out": dropped,
        "riro_junctions": len(riro_nodes),
        "junctions_with_bans": len(out),
    }
    return out, report


def _main_road(node, legs: list[dict]) -> list[str]:
    """
    Streets with priority at an unsignalised junction (the others yield).
    Signed approaches (stop / give way) yield to the rest. Otherwise, as
    SUMO's netconvert does, the main road is the highest class; among
    several, the pair that continues straightest (same name preferred),
    never three or more. Equal unnamed crossings: [] (right-hand rule).
    """
    if len(legs) < 3:
        return []
    signed = [ed for ed in legs if node in ed["yield_ends"]]
    if signed and len(signed) < len(legs):
        return sorted(ed["key"] for ed in legs if ed not in signed)

    def out_heading(ed):
        pts = ed["pts"] if ed["a"] == node else ed["pts"][::-1]
        return _bearing(pts[0], pts[1])

    def strength(ed):
        return (ed["rank"], ed["lanes"], ed["speed"])

    top = max(strength(ed) for ed in legs)
    best = [ed for ed in legs if strength(ed) == top]
    if len(best) == 1:
        # One stronger street: it and its straightest continuation
        main = best[0]
        rest = [ed for ed in legs if ed is not main]
        cont = max(rest, key=lambda ed: (
            abs((out_heading(ed) - out_heading(main) + 180) % 360 - 180), strength(ed)))
        return sorted([main["key"], cont["key"]])
    pairs = []
    for i, e1 in enumerate(best):
        for e2 in best[i + 1:]:
            turn = abs((out_heading(e1) - out_heading(e2) + 180) % 360 - 180)
            if turn < 135.0:
                continue  # not a through road
            same = bool(e1["name"]) and e1["name"] == e2["name"]
            pairs.append((same, turn, e1, e2))
    if not pairs:
        return []
    if len(best) == len(legs):
        # Every leg equal: only a named street that continues gets priority,
        # and only if it is the only one that does
        named = [p for p in pairs if p[0]]
        if len(named) != 1:
            return []
        pairs = named
    pairs.sort(key=lambda p: (p[0], p[1]), reverse=True)
    _, _, e1, e2 = pairs[0]
    return sorted([e1["key"], e2["key"]])


def _largest_scc(nodes, adj) -> set:
    """Tarjan, iterative."""
    index, low, on, stack, comps = {}, {}, set(), [], []
    counter = 0
    for root in sorted(nodes, key=str):
        if root in index:
            continue
        work = [(root, iter(sorted(adj[root], key=str)))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on.add(root)
        while work:
            v, it = work[-1]
            nxt = next(it, None)
            if nxt is not None:
                if nxt not in index:
                    index[nxt] = low[nxt] = counter
                    counter += 1
                    stack.append(nxt)
                    on.add(nxt)
                    work.append((nxt, iter(sorted(adj[nxt], key=str))))
                elif nxt in on:
                    low[v] = min(low[v], index[nxt])
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[v])
            if low[v] == index[v]:
                comp = set()
                while True:
                    x = stack.pop()
                    on.discard(x)
                    comp.add(x)
                    if x == v:
                        break
                comps.append(comp)
    return max(comps, key=len)


def _split_by_axis(approaches: list[tuple[str, float]]) -> list[list[str]] | None:
    """Two stages: approaches grouped by axis (opposite headings together).
    None if they all share one axis."""
    if len(approaches) < 2:
        return None
    # Doubled angles make opposite headings coincide; best split = the axis
    # that maximises the angular gap between the two groups
    best = None
    for _, h0 in approaches:
        g1 = [k for k, h in approaches if _axis_diff(h, h0) < 45.0]
        g2 = [k for k, h in approaches if _axis_diff(h, h0) >= 45.0]
        if not g2:
            continue
        cand = (sorted(g1), sorted(g2))
        score = sum(min(_axis_diff(h, h0), 90 - _axis_diff(h, h0)) for _, h in approaches)
        if best is None or score < best[0]:
            best = (score, cand)
    if best is None:
        return None
    a, b = best[1]
    return sorted([a, b])


def _main_axis(approaches: list[tuple[str, float]]) -> float:
    """Heading of the axis that best splits the approaches in two
    perpendicular groups (see _split_by_axis); 0 if there are none."""
    best = None
    for _, h0 in approaches:
        score = sum(min(_axis_diff(h, h0), 90 - _axis_diff(h, h0)) for _, h in approaches)
        if best is None or score < best[0]:
            best = (score, h0)
    return best[1] if best else 0.0


def _axis_diff(h1: float, h2: float) -> float:
    """Angle between two axes (0–90°)."""
    d = abs(h1 - h2) % 180.0
    return min(d, 180.0 - d)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("overpass_json")
    ap.add_argument("--bbox", required=True, help="south,west,north,east")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--fetch", action="store_true", help="download from Overpass first")
    ap.add_argument("--restrictions", default=None,
                    help="Overpass JSON with the turn-restriction relations of the bbox (for "
                         "downloads made before the importer asked for them); with --fetch it "
                         "is downloaded too")
    ap.add_argument("--entry-buffer", type=float, default=0.0,
                    help="metres of every street prolonged beyond the bbox edge (0 = clip at the "
                         "edge; use 200 for a new cut, see docs/busqueda-sector-e4.md)")
    ap.add_argument("--field", default=FIELD_DEFAULT,
                    help="field checks JSON (signals seen on site, right-in/right-out); '' = none")
    args = ap.parse_args()
    bbox = tuple(float(x) for x in args.bbox.split(","))
    if args.fetch:
        fetch_overpass(bbox, args.overpass_json)  # type: ignore[arg-type]
    if args.restrictions and (args.fetch or not Path(args.restrictions).exists()):
        fetch_overpass(bbox, args.restrictions, RESTRICTION_QUERY)  # type: ignore[arg-type]
    with open(args.overpass_json) as f:
        data = json.load(f)
    rels = None
    if args.restrictions:
        rels = [el for el in json.loads(Path(args.restrictions).read_text())["elements"]
                if el["type"] == "relation"]
    field = load_field(args.field, bbox) if args.field else []
    net = import_overpass(data, bbox, name=args.name, restrictions=rels,  # type: ignore[arg-type]
                          field=field, entry_buffer_m=args.entry_buffer)
    with open(args.output, "w") as f:
        json.dump(net, f, ensure_ascii=False, separators=(",", ":"))
    print(json.dumps(net["report"], indent=1))


if __name__ == "__main__":
    main()
