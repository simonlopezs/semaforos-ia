"""
Real working-day demand from the EOD 2010 survey (data/demand/eod2010-laboral.json,
made by cities/eod_import.py) on an OSM network (the whole conurbation or a cut-out).

    city = build_osm_city("data/cities/la-serena-aguirre-ruta5-v1.json")
    demand, info = apply_eod_demand(city, "data/cities/la-serena-aguirre-ruta5-v1.json",
                                    month=2, start_hour=7.5)

What it does:
  * Each survey zone gets up to `points_per_zone` origin/destination points
    on the streets of the network that lie inside it (no trunk roads or
    ramps). The residential points `build_osm_city` made are removed.
  * Each survey trip (origin zone, destination zone, start hour, vehicles)
    is scaled by `growth` (2010 → today) and by the month factor, and
    split by how much of each zone lies inside the network's bbox:
      inside → inside    between the zones' points
      inside → outside   to the border exit on the way to the other zone
      outside → inside   from the border entry on the way
      outside → outside  through the map, only if crossing it is (nearly)
                         on the straight line between the two zones
    "On the way" is measured on straight lines (centroid → border →
    centroid), a stand-in until trips are assigned on the full network
    (docs/plan-demanda-real.md, phase D).
  * Border entries on main roads (motorway, trunk, primary) at a real edge
    of the city (the map holds ≥ 90 % of the survey's trips, or the entry
    lies outside every survey zone) carry
    intercity traffic (INTERCITY_VEH_DAY per direction, from the MOP TMDA
    of Ruta 5 and Ruta 41), which the household survey does not see.

Vehicle mix: urban trips URBAN_MIX; intercity trips carry heavy vehicles
(heavy_share(month), 19–30 % like the Ruta 5 concession). Each origin point
blends the two by the share of intercity trips it emits.

Rates change every hour following the survey (no generic profile): the
DemandModel gets an hourly origin-destination table.

Assumptions (to calibrate with counts):
  GROWTH_2010_2026: the national fleet went from 2.96 M vehicles (2008) to
    6.73 M circulation permits (2024) (INE); vehicle trips grow less than
    the fleet (more cars per household, fewer trips per car), so 1.5.
  MONTH_FACTOR: Ruta 5 Los Vilos–La Serena concession, vehicles per month,
    mean 2016–2019 (MOP leaflets), relative to the normal months the survey
    was taken in (March–June, August–November). It measures intercity
    traffic; urban trips take only URBAN_SEASON_WEIGHT of the swing.
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path

from src.simulation.demand import DemandModel
from src.simulation.models.city import City
from src.simulation.models.geometry import Point2D
from src.simulation.models.spawn_point import DespawnPoint, SpawnKind, SpawnPoint

DEFAULT_EOD = Path(__file__).resolve().parents[2] / "data/demand/eod2010-laboral.json"

GROWTH_2010_2026 = 1.5

# Demand scenarios by vehicle-fleet growth (docs/escenario-2026.md, A57). INE «Parque de vehículos en
# circulación», motorized vehicles, communes La Serena + Coquimbo: 78.084 (2010) -> 168.923 (2025) = x2,163.
# growth = fleet ratio ** elasticity of vehicle trips to the fleet (1,0 = upper bound; the default 1,5 is
# the national fleet 2008-2024 with elasticity ~0,5). Only urban trips scale; intercity entries follow the TMDA.
FLEET_2010 = 47887 + 30197
FLEET_2025 = 99723 + 69200
FLEET_RATIO_2010_2025 = FLEET_2025 / FLEET_2010
DEMAND_SCENARIOS = {
    "demanda-2026": FLEET_RATIO_2010_2025 ** 1.0,
    "demanda-2026-e075": FLEET_RATIO_2010_2025 ** 0.75,
    "demanda-2026-e05": FLEET_RATIO_2010_2025 ** 0.5,
}


def demand_growth_from_env() -> float | None:
    """SEMAFOROS_DEMAND: a scenario name of DEMAND_SCENARIOS or a number (growth factor); unset = None
    (the default GROWTH_2010_2026). Same pattern as SEMAFOROS_SIGNAL_REALISM: scripts that build their own
    spec follow it without changes."""
    import os
    raw = os.environ.get("SEMAFOROS_DEMAND", "").strip()
    if not raw:
        return None
    return DEMAND_SCENARIOS[raw] if raw in DEMAND_SCENARIOS else float(raw)
URBAN_SEASON_WEIGHT = 0.3
# Intercity vehicles per day and direction entering at a city limit, by road
# class (MOP TMDA, two-way / 2): Ruta 5 Coquimbo–La Serena 12,149; Ruta 41 3,904
INTERCITY_VEH_DAY = {"motorway": 6075.0, "trunk": 6075.0, "primary": 1952.0}

# Ruta 5 Los Vilos–La Serena, vehicles per month (MOP concession leaflets)
CONCESSION_MONTHLY = {
    2016: [733960, 841125, 493422, 386838, 398648, 385226, 482412, 424838, 455590, 481548, 439733, 531033],
    2017: [804447, 901308, 481764, 460519, 400190, 395104, 507176, 460455, 538205, 485554, 441544, 555196],
    2018: [821735, 921797, 532268, 457869, 456669, 402270, 509976, 425981, 543284, 466410, 487436, 528883],
    2019: [772873, 884212, 495668, 469515, 424903, 409671, 614839, 426995, 546650, 417745, 410738, 513877],
}
_SURVEY_MONTHS = (3, 4, 5, 6, 8, 9, 10, 11)

# Vehicle mix. The household survey has no freight: urban trips get a small
# share of light trucks; intercity traffic carries the heavy vehicles.
URBAN_MIX = {"car": 0.82, "motorcycle": 0.10, "van": 0.05, "truck": 0.03}
# Heavy vehicles (trucks + intercity buses) on Ruta 5 in the survey's normal
# months. The concession reports 19–30 % heavy depending on the month:
# freight barely follows the summer peak, so heavy traffic takes only
# HEAVY_SEASON_WEIGHT of the month's swing and its share drops in summer
# (February ≈ 19 %, June ≈ 27 %).
HEAVY_SHARE_BASE = 0.25
HEAVY_SEASON_WEIGHT = 0.5
INTERCITY_BUS_OF_HEAVY = 0.15


def month_factor(month: int) -> float:
    """Intercity traffic in `month` (1–12) relative to the survey's normal months."""
    mean = [sum(y[m] for y in CONCESSION_MONTHLY.values()) / len(CONCESSION_MONTHLY)
            for m in range(12)]
    base = sum(mean[m - 1] for m in _SURVEY_MONTHS) / len(_SURVEY_MONTHS)
    return mean[month - 1] / base


def urban_month_factor(month: int, weight: float = URBAN_SEASON_WEIGHT) -> float:
    return 1.0 + weight * (month_factor(month) - 1.0)


def heavy_share(month: int | None) -> float:
    """Share of heavy vehicles in intercity traffic in `month` (None = survey months)."""
    if not month:
        return HEAVY_SHARE_BASE
    f = month_factor(month)
    return HEAVY_SHARE_BASE * (1.0 + HEAVY_SEASON_WEIGHT * (f - 1.0)) / f


def intercity_mix(month: int | None) -> dict[str, float]:
    h = heavy_share(month)
    return {"car": 0.93 * (1.0 - h), "van": 0.05 * (1.0 - h), "motorcycle": 0.02 * (1.0 - h),
            "truck": h * (1.0 - INTERCITY_BUS_OF_HEAVY), "bus": h * INTERCITY_BUS_OF_HEAVY}


# ----------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------

def _point_in_ring(x: float, y: float, ring: list[tuple[float, float]]) -> bool:
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def _area(ring) -> float:
    return abs(sum(ring[i - 1][0] * ring[i][1] - ring[i][0] * ring[i - 1][1]
                   for i in range(len(ring)))) / 2.0


def _clip_to_box(ring, x0, y0, x1, y1):
    """Sutherland–Hodgman: the part of `ring` inside the box."""
    def clip(poly, inside, cut):
        out = []
        for i in range(len(poly)):
            p, q = poly[i - 1], poly[i]
            if inside(q):
                if not inside(p):
                    out.append(cut(p, q))
                out.append(q)
            elif inside(p):
                out.append(cut(p, q))
        return out

    def at_x(xc):
        return lambda p, q: (xc, p[1] + (q[1] - p[1]) * (xc - p[0]) / (q[0] - p[0]))

    def at_y(yc):
        return lambda p, q: (p[0] + (q[0] - p[0]) * (yc - p[1]) / (q[1] - p[1]), yc)

    poly = list(ring)
    for inside, cut in ((lambda p: p[0] >= x0, at_x(x0)), (lambda p: p[0] <= x1, at_x(x1)),
                        (lambda p: p[1] >= y0, at_y(y0)), (lambda p: p[1] <= y1, at_y(y1))):
        poly = clip(poly, inside, cut)
        if not poly:
            return []
    return poly


# ----------------------------------------------------------------------

def apply_eod_demand(
    city: City,
    network_path: str | Path,
    eod_path: str | Path = DEFAULT_EOD,
    month: int | None = None,
    growth: float | None = None,
    start_hour: float = 7.5,
    points_per_zone: int = 4,
    urban_season_weight: float = URBAN_SEASON_WEIGHT,
    intercity_veh_day: dict[str, float] | None = None,
    seed: int = 7,
    cordon_path: str | Path | None = None,
    static: bool = False,
    static_hour: int | None = None,
    calibration_path: str | Path | None = None,
    entry_capacity_path: str | Path | None | bool = None,
) -> tuple[DemandModel, dict]:
    """`static`: the demand of the busiest hour, constant all run long
    (docs/supuestos-modelo.md, punto 1); `static_hour`: freeze another hour of
    the table instead of the busiest one (time-of-day Webster plans, A35). `cordon_path`: cordon matrix from assignment.py; by default
    data/demand/<network>-cordon.json if it exists. With it, trips that
    enter, leave or cross the map follow routes on the whole conurbation
    instead of straight lines. `calibration_path`: entries scaled to a daily
    count (`_calibrate_entries`); by default data/demand/<network>-calibracion.json
    if it exists. `entry_capacity_path`: capacity-aware entry assignment (`_cap_entries`, A49);
    by default data/demand/<network>-capacidad.json if it exists; False turns it off."""
    if growth is None:
        growth = demand_growth_from_env() or GROWTH_2010_2026
    net = json.loads(Path(network_path).read_text())
    eod = json.loads(Path(eod_path).read_text())
    rng = random.Random(seed)

    lat0, lon0 = net["origin_latlon"]
    kx = math.cos(math.radians(lat0)) * 111_320.0
    ky = 110_540.0

    def xy(lat, lon):
        return ((lon - lon0) * kx, (lat - lat0) * ky)

    s, w, n, e = net["bbox"]
    bx0, by0 = xy(s, w)
    bx1, by1 = xy(n, e)

    # Zones in network metres; share of each zone inside the bbox
    zones = {}
    for zid, z in eod["zones"].items():
        rings = [[xy(lat, lon) for lat, lon in r] for r in z["rings_latlon"]]
        area = sum(_area(r) for r in rings)
        inside = sum(_area(c) for r in rings if len(c := _clip_to_box(r, bx0, by0, bx1, by1)) >= 3)
        pts = [p for r in rings for p in r]
        zones[int(zid)] = {
            "rings": rings,
            "centroid": (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)),
            "share_in": min(1.0, inside / area) if area > 0 else 0.0,
        }

    # Remove the placeholder residential points
    for sid in [k for k, sp in city.spawn_points.items() if sp.kind != SpawnKind.CITY_BORDER]:
        del city.spawn_points[sid]
    for did in [k for k, dp in city.despawn_points.items() if dp.kind != SpawnKind.CITY_BORDER]:
        del city.despawn_points[did]

    # Origin/destination points per zone
    eligible = []
    for st in city.streets.values():
        klass = st.zone  # build_osm_city stores the OSM road class here
        if klass.startswith("trunk") or klass.endswith("_link") or st.length < 30.0:
            continue
        eligible.append(st)
    by_zone = defaultdict(list)
    for st in eligible:
        mid, _ = st.point_at_distance(st.length / 2)
        for zid, z in zones.items():
            if z["share_in"] > 0 and any(_point_in_ring(mid.x, mid.y, r) for r in z["rings"]):
                by_zone[zid].append(st)
                break

    weights_veh = dict(URBAN_MIX)
    points: dict[int, list[tuple[str, str]]] = {}   # zone → [(spawn id, despawn id)]
    for zid, sts in sorted(by_zone.items()):
        # By geometry, not by id: ids are random UUIDs that differ between
        # processes, and the draw below must be the same in all of them.
        sts = sorted(sts, key=lambda st: (round(st.nodes[0].x, 3), round(st.nodes[0].y, 3),
                                          round(st.nodes[-1].x, 3), round(st.nodes[-1].y, 3)))
        k = min(points_per_zone, len(sts))
        chosen = []
        pool = list(sts)
        for _ in range(k):
            st = rng.choices(pool, weights=[x.length for x in pool], k=1)[0]
            pool.remove(st)
            chosen.append(st)
        pts = []
        for st in chosen:
            progress = rng.uniform(0.25, 0.75)
            pos, heading = st.point_at_distance(progress * st.length)
            sp = SpawnPoint(name=f"Zona {zid}@{st.name}", position=pos, kind=SpawnKind.RESIDENTIAL,
                            street_id=st.id, street_progress=progress, heading=heading,
                            spawn_rate=0.0, vehicle_type_weights=dict(weights_veh))
            dp = DespawnPoint(name=f"Zona {zid}@{st.name}", position=pos, kind=SpawnKind.RESIDENTIAL,
                              street_id=st.id, street_progress=progress, capture_radius=5.0)
            city.add_spawn_point(sp)
            city.add_despawn_point(dp)
            pts.append((sp.id, dp.id))
        points[zid] = pts

    # Borders: entries and exits by node position
    entries = defaultdict(list)   # (x, y) → spawn ids
    exits = defaultdict(list)     # (x, y) → despawn ids
    for sp in city.spawn_points.values():
        if sp.kind == SpawnKind.CITY_BORDER:
            sp.spawn_rate = 0.0
            entries[(sp.position.x, sp.position.y)].append(sp.id)
    for dp in city.despawn_points.values():
        if dp.kind == SpawnKind.CITY_BORDER:
            exits[(dp.position.x, dp.position.y)].append(dp.id)

    # A cut built with an entry buffer (osm_import --entry-buffer) has its border nodes beyond the
    # bbox: the cordon, the calibration and the straight-line rules refer to where the street
    # crosses the bbox (`anchor`)
    anchor = {(i["x"], i["y"]): tuple(i["anchor"]) for i in net["intersections"] if i.get("anchor")}
    if anchor:
        entries = defaultdict(list, {anchor.get(k, k): v for k, v in entries.items()})
        exits = defaultdict(list, {anchor.get(k, k): v for k, v in exits.items()})

    def nearest_on_way(c_from, c_to, cands):
        """Border (x, y) with the least detour from c_from to c_to."""
        best, best_d = None, float("inf")
        for b in cands:
            d = math.dist(c_from, b) + math.dist(b, c_to)
            if d < best_d:
                best, best_d = b, d
        return best, best_d

    urban_f = urban_month_factor(month, urban_season_weight) if month else 1.0
    inter_f = month_factor(month) if month else 1.0
    scale = growth * urban_f

    # od[hour][spawn id][despawn id] = veh/h
    od: dict[int, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    through_cache: dict[tuple[int, int], tuple | None] = {}
    stats = defaultdict(float)
    # veh/day each origin emits, and how much of it is intercity (sets its mix)
    emitted, emitted_intercity = defaultdict(float), defaultdict(float)

    def add(h, sids, dids, v, intercity=False):
        if not sids or not dids or v <= 0:
            return
        per = v / (len(sids) * len(dids))
        for sid in sids:
            emitted[sid] += v / len(sids)
            if intercity:
                emitted_intercity[sid] += v / len(sids)
            for did in dids:
                od[h][sid][did] += per

    entry_nodes, exit_nodes = list(entries), list(exits)
    if cordon_path is None:
        auto = DEFAULT_EOD.parent / f"{Path(network_path).stem}-cordon.json"
        cordon_path = auto if auto.exists() else None
    cordon = json.loads(Path(cordon_path).read_text()) if cordon_path else None
    if cordon:
        def border_ids(latlon, table):
            p = xy(*latlon)
            best = min(table, key=lambda b: math.dist(b, p), default=None)
            return table[best] if best and math.dist(best, p) < 60.0 else []

        for ok, oref, dk, dref, h, kind, veh in cordon["rows"]:
            sids = [x for x, _ in points.get(oref, [])] if ok == "zone" else border_ids(oref, entries)
            dids = [y for _, y in points.get(dref, [])] if dk == "zone" else border_ids(dref, exits)
            v = veh * (scale if kind == "urban" else inter_f)
            if not sids or not dids:
                stats["cordon_unmatched"] += v
                continue
            add(h, sids, dids, v, intercity=kind != "urban")
            stats["cordon_" + ("inside" if ok == dk == "zone" else
                               "through" if ok == dk == "border" else
                               "inbound" if ok == "border" else "outbound")] += v
    for o, d, h, veh in eod["od"]:
        if cordon and o != d:
            continue  # the cordon matrix has every trip between zones
        v = veh * scale
        zo, zd = zones.get(o), zones.get(d)
        if zo is None or zd is None:
            continue
        po, pd = points.get(o, []), points.get(d, [])
        fo = zo["share_in"] if po else 0.0
        fd = zd["share_in"] if pd else 0.0
        # inside → inside
        if fo and fd:
            vv = v * fo * fd
            if o == d and len(po) > 1:
                for i, (sid, _) in enumerate(po):
                    add(h, [sid], [dd for j, (_, dd) in enumerate(pd) if j != i], vv / len(po))
                stats["inside"] += vv
            elif o != d:
                add(h, [x for x, _ in po], [y for _, y in pd], vv)
                stats["inside"] += vv
        # inside → outside
        if fo and fd < 1.0 and exit_nodes and not cordon:
            b, _ = nearest_on_way(zo["centroid"], zd["centroid"], exit_nodes)
            vv = v * fo * (1.0 - fd)
            add(h, [x for x, _ in po], exits[b], vv)
            stats["outbound"] += vv
        # outside → inside
        if fd and fo < 1.0 and entry_nodes and not cordon:
            b, _ = nearest_on_way(zo["centroid"], zd["centroid"], entry_nodes)
            vv = v * (1.0 - fo) * fd
            add(h, entries[b], [y for _, y in pd], vv)
            stats["inbound"] += vv
        # outside → outside: through the map if it is on the way
        if fo < 1.0 and fd < 1.0 and entry_nodes and exit_nodes and o != d and not cordon:
            key = (o, d)
            if key not in through_cache:
                co, cd = zo["centroid"], zd["centroid"]
                straight = math.dist(co, cd)
                b_in, _ = nearest_on_way(co, cd, entry_nodes)
                b_out, rest = nearest_on_way(b_in, cd, [b for b in exit_nodes if b != b_in])
                detour = math.dist(co, b_in) + rest - straight if b_out else float("inf")
                through_cache[key] = (b_in, b_out) if detour < max(150.0, 0.1 * straight) else None
            pair = through_cache[key]
            if pair:
                vv = v * (1.0 - fo) * (1.0 - fd)
                add(h, entries[pair[0]], exits[pair[1]], vv)
                stats["through"] += vv

    # Intercity traffic on trunk borders outside every survey zone
    # Share of the survey's trips the map holds: ~1 for the conurbation,
    # whose borders are real city limits; a cut-out's borders lead to more
    # city, except where they lie outside every zone
    gen = defaultdict(float)
    for o, _, _, veh in eod["od"]:
        gen[o] += veh
    coverage = sum(v * (zones[o]["share_in"] if points.get(o) else 0.0)
                   for o, v in gen.items() if o in zones) / (sum(gen.values()) or 1.0)

    def city_limit(x, y):
        if coverage >= 0.9:
            return True
        return not any(_point_in_ring(x, y, r) for z in zones.values() for r in z["rings"])

    per_class = INTERCITY_VEH_DAY if intercity_veh_day is None else intercity_veh_day
    trunk_entries, entry_veh_day = [], {}
    for (x, y), sids in entries.items():
        sts = [city.get_street(city.spawn_points[sid].street_id) for sid in sids]
        flow = max((per_class.get(st.zone, 0.0) for st in sts if st), default=0.0)
        if flow > 0 and city_limit(x, y):
            trunk_entries.append((x, y))
            entry_veh_day[(x, y)] = flow
    if trunk_entries and not cordon:
        hourly = eod["vehicles_by_hour"]
        tot = sum(hourly)
        attract = defaultdict(float)
        for _, d, _, veh in eod["od"]:
            if points.get(d):
                attract[d] += veh
        att_tot = sum(attract.values()) or 1.0
        for b in trunk_entries:
            others = [x for x in trunk_entries if x != b]
            for h in range(24):
                v = entry_veh_day[b] * hourly[h] / tot * inter_f
                if others:
                    add(h, entries[b], [did for x in others for did in exits.get(x, [])], v * 0.5,
                        intercity=True)
                    v *= 0.5
                for zid, a in attract.items():
                    add(h, entries[b], [y for _, y in points[zid]], v * a / att_tot, intercity=True)
                stats["intercity"] += v * (2 if others else 1)

    # Entries scaled to a daily count (TMDA): data/demand/<network>-calibracion.json
    if calibration_path is None:
        auto = DEFAULT_EOD.parent / f"{Path(network_path).stem}-calibracion.json"
        calibration_path = auto if auto.exists() else None
    calibration = _calibrate_entries(od, entries, xy, calibration_path) if calibration_path else []

    # Entries cannot take more than a fraction of their lanes x saturation flow: the excess moves to
    # the nearest entries with room (data/demand/<network>-capacidad.json, A49)
    if entry_capacity_path is None:
        auto = DEFAULT_EOD.parent / f"{Path(network_path).stem}-capacidad.json"
        entry_capacity_path = auto if auto.exists() else None
    entry_cap = _cap_entries(city, od, entries, exits, emitted, emitted_intercity,
                             json.loads(Path(entry_capacity_path).read_text())) if entry_capacity_path else {}

    # Vehicle mix per origin: urban mix blended with the intercity one by
    # the share of intercity trips it emits (zone points of a cut-out get
    # intercity trips too: the cordon follows them to their destination)
    inter_mix = intercity_mix(month)
    heavy = 0.0
    for sid, tot in emitted.items():
        share = emitted_intercity[sid] / tot if tot > 0 else 0.0
        mix = {k: URBAN_MIX.get(k, 0.0) * (1.0 - share) + inter_mix.get(k, 0.0) * share
               for k in sorted(set(URBAN_MIX) | set(inter_mix))}
        city.spawn_points[sid].vehicle_type_weights = {k: round(w, 4) for k, w in mix.items() if w > 0}
        heavy += tot * (mix.get("truck", 0.0) + mix.get("bus", 0.0))

    table = {h: {sid: dict(row) for sid, row in rows.items()} for h, rows in od.items()}
    demand = DemandModel(start_hour=start_hour, od_by_hour=table)
    if static:
        # Static scenario at the busiest hour: rates and destinations of
        # that hour all run long (x.5 = exactly that hour, no blending)
        demand.frozen_hour = (demand.peak_hour() if static_hour is None else int(static_hour)) + 0.5
    info = {
        "static_hour": demand.frozen_hour,
        "zones_with_points": len(points),
        "survey_coverage": round(coverage, 3),
        "points": sum(len(p) for p in points.values()),
        "month": month, "growth": growth,
        "cordon": Path(cordon_path).name if cordon_path else None,
        "calibration": calibration,
        "entry_capacity": entry_cap,
        "urban_month_factor": round(urban_f, 3), "intercity_month_factor": round(inter_f, 3),
        "intercity_heavy_share": round(heavy_share(month), 3),
        "heavy_share": round(heavy / (sum(emitted.values()) or 1.0), 3),
        "veh_day": {k: round(v) for k, v in stats.items()},
        "veh_h_peak": round(max((sum(sum(r.values()) for r in rows.values()) for rows in table.values()),
                                default=0.0)),
    }
    return demand, info


def _calibrate_entries(od, entries, xy, path) -> list[dict]:
    """Scale the trips from some border entries so that their demand in the
    busiest hour of the table matches a daily count (TMDA): target =
    TMDA x K (share of the day in the peak hour) x D (share of the peak
    direction, or 1 - D for the other one). The same factor applies to every
    hour of the entry (it keeps the survey's hourly profile and the
    destinations). File:
      {"tmda": [{"road", "tmda_veh_day", "k", "d_peak",
                 "entries": [{"name", "latlon": [lat, lon], "direction": "peak" | "counter"}]}]}
    (docs/supuestos-modelo.md, A39-A42)."""
    cfg = json.loads(Path(path).read_text())
    peak = max(od, key=lambda h: sum(sum(r.values()) for r in od[h].values()))
    out = []
    for road in cfg.get("tmda", []):
        for ent in road["entries"]:
            p = xy(*ent["latlon"])
            best = min(entries, key=lambda b: math.dist(b, p), default=None)
            if best is None or math.dist(best, p) > 60.0:
                raise ValueError(f"calibration entry {ent['name']} is not a border entry of the network")
            sids = entries[best]
            share = road["d_peak"] if ent["direction"] == "peak" else 1.0 - road["d_peak"]
            target = road["tmda_veh_day"] * road["k"] * share
            before = sum(sum(od[peak].get(sid, {}).values()) for sid in sids)
            f = target / before if before > 0 else 1.0
            for h in od:
                for sid in sids:
                    row = od[h].get(sid)
                    if row:
                        for did in row:
                            row[did] *= f
            out.append({"name": ent["name"], "road": road["road"], "hour": peak,
                        "before_veh_h": round(before, 1), "target_veh_h": round(target, 1),
                        "factor": round(f, 4)})
    return out


ROAD_RANK = {"residential": 0, "living_street": 0, "unclassified": 0, "tertiary": 1, "secondary": 2,
             "primary": 3, "trunk": 4, "motorway": 4}
SAT_FLOW_ENTRY = {"trunk": 2000.0, "motorway": 2000.0}   # veh/h/lane, 1800 elsewhere (assignment.SAT_FLOW)


def _cap_entries(city, od, entries, exits, emitted, emitted_intercity, cfg) -> dict:
    """Capacity-aware entry assignment (A49). The static cordon assignment sends every trip by its
    shortest path and does not see what fits at the first junction, so a one-lane street can be
    handed 1.400 veh/h. Per hour, an entry emitting more than `frac` x lanes x saturation flow
    keeps that much and hands the excess (same destinations, same proportions) to the nearest
    entries of the same or a higher road class within `max_shift_m` that still have room below their own `frac` x capacity, nearest
    first. What finds no room stays where it was. Config: {"frac": 0.5, "max_shift_m": 1500}."""
    frac, reach = float(cfg.get("frac", 0.5)), float(cfg.get("max_shift_m", 1500.0))
    cap, lanes_of, rank = {}, {}, {}
    for pos, sids in entries.items():
        st = city.get_street(city.spawn_points[sids[0]].street_id)
        lanes = max(1, st.lanes_per_direction) if st else 1
        cap[pos] = frac * lanes * SAT_FLOW_ENTRY.get(st.zone if st else "", 1800.0)
        lanes_of[pos] = lanes
        rank[pos] = ROAD_RANK.get((st.zone if st else "").removesuffix("_link"), 0)
    pos_of_did = {did: pos for pos, dids in exits.items() for did in dids}
    # a trip only moves to an entry of the same or a higher road class (nobody diverts onto a residential street)
    near = {a: sorted((b for b in cap if b != a and math.dist(a, b) <= reach and rank[b] >= rank[a]),
                      key=lambda b: math.dist(a, b))
            for a in cap}
    moved = defaultdict(float)
    out = {"frac": frac, "max_shift_m": reach, "moved_veh_h_by_hour": {}, "unplaced_veh_h": 0.0, "entries": {}}
    for h in sorted(od):
        load = {pos: sum(sum(od[h].get(sid, {}).values()) for sid in sids) for pos, sids in entries.items()}
        for a in sorted(load, key=lambda p: load[p] - cap[p], reverse=True):
            excess = load[a] - cap[a]
            if excess <= 1.0:
                break
            todo = excess
            for b in near[a]:
                room = cap[b] - load[b]
                if room <= 1.0:
                    continue
                take = min(room, todo)
                # destinations of b's own position are left out (a trip cannot end where it starts)
                part = {(sid, did): v for sid in entries[a] for did, v in od[h].get(sid, {}).items()
                        if pos_of_did.get(did) != b}
                tot = sum(part.values())
                if tot <= 0:
                    continue
                take = min(take, tot)
                f = take / tot
                for (sid, did), v in part.items():
                    amount = v * f
                    od[h][sid][did] -= amount
                    share = emitted_intercity[sid] / emitted[sid] if emitted[sid] > 0 else 0.0
                    emitted[sid] -= amount
                    emitted_intercity[sid] -= amount * share
                    for tsid in entries[b]:
                        od[h][tsid][did] += amount / len(entries[b])
                        emitted[tsid] += amount / len(entries[b])
                        emitted_intercity[tsid] += amount * share / len(entries[b])
                load[a] -= take
                load[b] += take
                todo -= take
                moved[h] += take
                if todo <= 1.0:
                    break
            if todo > 1.0:
                out["unplaced_veh_h"] += todo
            if todo < excess:
                s = city.get_street(city.spawn_points[entries[a][0]].street_id)
                out["entries"][s.name if s else str(a)] = round(out["entries"].get(s.name if s else str(a), 0.0)
                                                                + excess - todo, 1)
    out["moved_veh_h_by_hour"] = {str(h): round(v) for h, v in sorted(moved.items())}
    out["unplaced_veh_h"] = round(out["unplaced_veh_h"], 1)
    return out


def _demo() -> None:
    import sys

    from src.simulation.cities.osm_city import build_osm_city
    path = sys.argv[1]
    city = build_osm_city(path)
    _, info = apply_eod_demand(city, path, month=int(sys.argv[2]) if len(sys.argv) > 2 else None)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    _demo()
