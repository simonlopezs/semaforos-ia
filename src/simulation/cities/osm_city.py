"""
City from a network JSON made by osm_import (a real map).

    city = build_osm_city("data/cities/la-serena-centro.json")

Pure Python (runs under PyPy). Each signalised junction gets a two-stage
fixed controller (one stage per axis); unsignalised junctions give priority
to the higher-class street. Traffic enters and leaves at the border nodes,
at a rate by road class, plus mid-block residential points on a share of
the local streets, as in the grid city.

Rates are placeholders until real counts arrive: `entry_rate` (veh/min by
road rank at traffic_level 1.0) and `residential_rate`.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from src.simulation.cities.grid_city import _lane_turns
from src.simulation.enums import PavementCondition, VehicleType
from src.simulation.models.city import City, CityBounds
from src.simulation.models.geometry import Point2D
from src.simulation.models.intersection import Intersection
from src.simulation.models.signal_controller import SignalController, Stage
from src.simulation.models.spawn_point import DespawnPoint, SpawnKind, SpawnPoint
from src.simulation.models.street import Street
from src.simulation.models.traffic_light import TrafficLight

LANE_WIDTH = 3.5

# veh/min per border entry by road rank (trunk 6 … living street 1)
DEFAULT_ENTRY_RATE = {6: 8.0, 5: 6.0, 4: 4.0, 3: 3.0, 2: 1.5, 1: 0.5}


def build_osm_city(
    path: str | Path,
    green: float = 30.0,
    yellow: float = 4.0,
    all_red: float = 2.0,
    entry_rate: dict[int, float] | None = None,
    residential_rate: tuple[float, float] = (0.3, 1.1),
    residential_share: float = 0.25,
    residential_total_veh_h: float | None = None,
) -> City:
    """
    `residential_total_veh_h`: total vehicles per hour (at traffic_level
    1.0) starting from residential points, spread over them with ±50 %
    variation. None: each point draws its rate from `residential_rate`
    (veh/min), which only suits small areas.
    """
    net = json.loads(Path(path).read_text())
    rates = entry_rate or DEFAULT_ENTRY_RATE

    # Bounds over every street point (curves can bulge past the nodes)
    xs = [x for s in net["streets"] for x, _ in s["points"]]
    ys = [y for s in net["streets"] for _, y in s["points"]]
    margin = 20.0
    city = City(
        name=net.get("name") or Path(path).stem,
        bounds=CityBounds(min_x=min(xs) - margin, min_y=min(ys) - margin,
                          max_x=max(xs) + margin, max_y=max(ys) + margin),
    )

    inter: dict[str, Intersection] = {}
    for i in net["intersections"]:
        node = Intersection(
            name=i["key"], position=Point2D(i["x"], i["y"]),
            is_roundabout=i.get("roundabout", False),
        )
        city.add_intersection(node)
        inter[i["key"]] = node

    streets: dict[str, Street] = {}
    rank: dict[str, int] = {}
    for s in net["streets"]:
        lanes = s["lanes"]
        a, b = inter[s["from"]], inter[s["to"]]
        st = Street(
            name=s["name"] or s["class"],
            nodes=[Point2D(x, y) for x, y in s["points"]],
            start_intersection_id=a.id,
            end_intersection_id=b.id,
            is_bidirectional=not s["oneway"],
            lanes_per_direction=lanes,
            width=lanes * LANE_WIDTH * (1 if s["oneway"] else 2),
            lane_turns={True: _lane_turns(lanes, False), False: _lane_turns(lanes, False)},
            max_speed_kmh=s["speed_kmh"],
            pavement_condition=PavementCondition.GOOD,
            zone=s["class"],
        )
        city.add_street(st)
        a.add_street(st.id)
        b.add_street(st.id)
        streets[s["key"]] = st
        rank[s["key"]] = s["rank"]

    for i in net["intersections"]:
        if i["priority"]:
            inter[i["key"]].priority_street_ids = [streets[k].id for k in i["priority"]]
        if i.get("banned"):
            inter[i["key"]].banned_movements = {(streets[a].id, streets[b].id) for a, b in i["banned"]}

    for sig in net["signals"]:
        node = inter[sig["node"]]
        for k, h in sig["headings"].items():
            city.add_traffic_light(TrafficLight(
                position=node.position, orientation_deg=h,
                intersection_id=node.id, controlled_street_id=streets[k].id,
            ))
        stages = [
            Stage(f"axis-{n}", frozenset(streets[k].id for k in group))
            for n, group in enumerate(sig["stages"])
        ]
        city.add_signal_controller(SignalController(
            intersection_id=node.id, stages=stages,
            fixed_green=[green] * len(stages), yellow=yellow, all_red=all_red,
            group=sig.get("complex"),
        ))

    # Border entries and exits
    for e in net["entries"]:
        node, st = inter[e["node"]], streets[e["street"]]
        city.add_spawn_point(SpawnPoint(
            name=f"Entry@{st.name}", position=node.position, kind=SpawnKind.CITY_BORDER,
            street_id=st.id, street_progress=0.0 if st.start_intersection_id == node.id else 1.0,
            spawn_rate=rates.get(e["rank"], 1.0),
        ))
    for x in net["exits"]:
        node, st = inter[x["node"]], streets[x["street"]]
        city.add_despawn_point(DespawnPoint(
            name=f"Exit@{st.name}", position=node.position, kind=SpawnKind.CITY_BORDER,
            street_id=st.id, street_progress=1.0 if st.end_intersection_id == node.id else 0.0,
            intersection_id=node.id, capture_radius=8.0,
        ))

    # Residential points on a share of the local streets
    rng = random.Random(42)
    local = [streets[s["key"]] for s in net["streets"]
             if s["class"] in ("residential", "living_street", "unclassified")
             and streets[s["key"]].length > 40.0]
    weights = {VehicleType.CAR.value: 0.85, VehicleType.MOTORCYCLE.value: 0.10,
               VehicleType.VAN.value: 0.05}
    chosen = rng.sample(local, k=int(len(local) * residential_share))
    for st in chosen:
        progress = rng.uniform(0.2, 0.8)
        if residential_total_veh_h is None:
            rate = rng.uniform(*residential_rate)
        else:
            rate = residential_total_veh_h / 60.0 / max(1, len(chosen)) * rng.uniform(0.5, 1.5)
        pos, heading = st.point_at_distance(progress * st.length)
        city.add_spawn_point(SpawnPoint(
            name=f"House@{st.name}", position=pos, kind=SpawnKind.RESIDENTIAL,
            street_id=st.id, street_progress=progress, heading=heading,
            spawn_rate=rate, vehicle_type_weights=weights,
        ))
        city.add_despawn_point(DespawnPoint(
            name=f"Home@{st.name}", position=pos, kind=SpawnKind.RESIDENTIAL,
            street_id=st.id, street_progress=progress, capture_radius=5.0,
        ))

    city.compute_intersection_sizes()
    return city
