"""
Saturation flow and start-up lost time, measured the way it is measured in
the street (docs/supuestos-modelo.md, punto 5).

One signalised cross with four 400 m arms and far more demand than it can
serve, every vehicle going straight through, so every approach always has
a queue. For every green, the times at which vehicles cross the stop
line give:

  saturation flow   3600 / mean headway from the 5th vehicle on (veh/h per
                    lane; HCM: the first four still accelerate)
  start-up lost     time from the start of green until the first vehicle
                    crosses, plus the extra time the first four take over
                    the saturation headway

All traffic is through traffic, to compare with the reference
(~1,800–2,000 veh/h per lane).

    .venv/bin/python -m src.simulation.capacity            # default population
"""
from __future__ import annotations

import statistics
from collections import defaultdict

from src.simulation.config import SimulationConfig
from src.simulation.demand import DemandModel
from src.simulation.models.signal_controller import Interval
from src.simulation.simulator import Simulator


ARM_M = 400.0


def _cross_network(arm: float = ARM_M, lanes: int = 1) -> dict:
    """A four-arm signalised cross in the OSM network format (osm_import)."""
    pts = {"C": (0.0, 0.0), "N": (0.0, arm), "S": (0.0, -arm), "E": (arm, 0.0), "W": (-arm, 0.0)}
    nodes = [{"key": k, "x": x, "y": y, "border": k != "C", "signal": k == "C",
              "roundabout": False, "priority": []} for k, (x, y) in pts.items()]
    streets = [{"key": f"s{k}", "from": k, "to": "C", "points": [list(pts[k]), [0.0, 0.0]],
                "oneway": False, "lanes": lanes, "speed_kmh": 50, "class": "primary", "rank": 5,
                "name": f"arm {k}", "roundabout": False, "osm_way": i}
               for i, k in enumerate("NSEW")]
    return {
        "name": "capacity-cross", "origin_latlon": [0.0, 0.0], "bbox": [0, 0, 0, 0],
        "intersections": nodes, "streets": streets,
        "signals": [{"node": "C", "stages": [["sN", "sS"], ["sE", "sW"]], "complex": "C",
                     "headings": {"sN": 270.0, "sS": 90.0, "sE": 180.0, "sW": 0.0}}],
        "entries": [{"node": k, "street": f"s{k}", "rank": 5} for k in "NSEW"],
        "exits": [{"node": k, "street": f"s{k}"} for k in "NSEW"],
    }


OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}


def measure(config: dict | None = None, seconds: float = 1800.0, seed: int = 1,
            green: float = 40.0, lanes: int = 1, mix: dict | None = None) -> dict:
    """`mix`: vehicle class weights at the entries (None = the default mix)."""
    import json
    import tempfile
    from pathlib import Path

    from src.simulation.cities.osm_city import build_osm_city
    from src.simulation.models.spawn_point import SpawnKind

    cfg = {"traffic_level": 1.0, "max_vehicles": 3000,
           "route_profile_shares": {"planned": 1.0},
           "stopper_prob_per_street": 0.0, "friction_prob_per_street": 0.0,
           **(config or {})}
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "cross.json"
        path.write_text(json.dumps(_cross_network(lanes=lanes)))
        city = build_osm_city(path, green=green, entry_rate={5: 40.0}, residential_share=0.0)
    # Everyone goes straight through: each entry's only destination is the
    # opposite exit
    exit_of = {dp.name.split("arm ")[-1]: dp.id for dp in city.despawn_points.values()}
    od = {sp.id: {exit_of[OPPOSITE[sp.name.split("arm ")[-1]]]: 1.0}
          for sp in city.spawn_points.values()}
    if mix is not None:
        for sp in city.spawn_points.values():
            sp.vehicle_type_weights = dict(mix)
    demand = DemandModel(od_weights=od, exit_share={SpawnKind.CITY_BORDER: 1.0})
    sim = Simulator(city, SimulationConfig(**cfg), seed=seed, randomize_signals=False,
                    demand=demand)
    iid = sim.signalised_ids[0]
    ctrl = sim.city.signal_controllers[iid]

    crossings: list[tuple[float, str, str]] = []
    orig = sim.metrics.on_enter_box

    def log(i, street_id, turn):
        if i == iid:
            crossings.append((sim.time, street_id, turn))
        orig(i, street_id, turn)

    sim.metrics.on_enter_box = log

    green_starts: list[tuple[float, int]] = []
    prev = (ctrl.current_stage, ctrl.interval)
    warm = 300.0
    while sim.time < warm + seconds:
        sim.step()
        now = (ctrl.current_stage, ctrl.interval)
        if now != prev and ctrl.interval is Interval.GREEN and sim.time > warm:
            green_starts.append((sim.time, ctrl.current_stage))
        prev = now

    headways: list[float] = []
    first: list[float] = []
    lost: list[float] = []
    for k, (t0, stage_i) in enumerate(green_starts[:-1]):
        t1 = green_starts[k + 1][0]
        stage = ctrl.stages[stage_i]
        per_app = defaultdict(list)
        for t, sid, turn in crossings:
            if t0 <= t < t1 and stage.grants(sid, turn):
                per_app[sid].append(t)
        for times in per_app.values():
            if len(times) < 8:
                continue
            h = [b - a for a, b in zip(times, times[1:])]
            sat = h[4:]
            headways.extend(sat)
            first.append(times[0] - t0)
            lost.append(times[4] - t0 - 5 * statistics.mean(sat))
    if not headways:
        return {"greens": len(green_starts), "error": "no saturated greens"}
    hs = statistics.mean(headways)
    return {
        "greens": len(green_starts),
        "saturation_flow_veh_h_lane": round(3600.0 / hs / lanes),
        "headway_s": round(hs, 2),
        "first_vehicle_s": round(statistics.mean(first), 2),
        "start_up_lost_s": round(statistics.mean(lost), 2),
        "samples": len(headways),
    }


if __name__ == "__main__":
    print(measure())
