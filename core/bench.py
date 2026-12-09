"""
Stage-1 benchmark: vehicle-steps per second, Rust core vs Python's
Simulator._update_vehicles, on N long one-way streets with a queue each
(leader stopped, the rest behind it, the queue discharging and following).

    nice -n 19 .venv/bin/python core/bench.py [streets] [veh_per_street] [seconds]
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import semaforos_core  # noqa: E402

from src.simulation.cities.osm_city import build_osm_city  # noqa: E402
from src.simulation.config import SimulationConfig  # noqa: E402
from src.simulation.fast_export import export_network, id_maps, lane_index, vehicle_params  # noqa: E402
from src.simulation.models.driver import Driver  # noqa: E402
from src.simulation.models.vehicle import Vehicle  # noqa: E402
from src.simulation.simulator import Simulator  # noqa: E402

LENGTH_M = 3000.0


def network(n: int) -> dict:
    nodes, streets = [], []
    for i in range(n):
        y = 50.0 * i
        nodes += [{"key": f"A{i}", "x": 0.0, "y": y, "border": True, "signal": False,
                   "roundabout": False, "priority": []},
                  {"key": f"B{i}", "x": LENGTH_M, "y": y, "border": True, "signal": False,
                   "roundabout": False, "priority": []}]
        streets.append({"key": f"s{i}", "from": f"A{i}", "to": f"B{i}",
                        "points": [[0.0, y], [LENGTH_M, y]], "oneway": True, "lanes": 1,
                        "speed_kmh": 50, "class": "primary", "rank": 5, "name": f"s{i}",
                        "roundabout": False, "osm_way": i})
    return {"name": "bench", "origin_latlon": [0.0, 0.0], "bbox": [0, 0, 0, 0],
            "intersections": nodes, "streets": streets, "signals": [], "entries": [], "exits": []}


def build(n: int, k: int):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "bench.json"
        p.write_text(json.dumps(network(n)))
        city = build_osm_city(p, residential_share=0.0)
    sim = Simulator(city, SimulationConfig(traffic_level=0.0, distraction_prob=0.0),
                    seed=1, randomize_signals=False)
    e = export_network(sim)
    core = semaforos_core.Core(e, seed=1)
    ids = id_maps(e)
    for st in city.streets.values():
        lane = lane_index(e, ids["streets"][st.id], True, 0)
        for j in range(k):
            v = Vehicle(length=4.5, max_acceleration=3.0, mass=1400.0, max_speed=38.9,
                        emergency_deceleration=9.0,
                        driver=Driver(impulsivity=0.4, headway_s=1.2, stopped_gap_m=1.0,
                                      startup_s=0.8),
                        current_street_id=st.id, forward=True, lane_pos=1500.0 - 6.0 * j)
            city.add_vehicle(v)
            core.inject(lane, v.lane_pos, 0.0, params=vehicle_params(v))
    return sim, core


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    seconds = float(sys.argv[3]) if len(sys.argv) > 3 else 60.0
    sim, core = build(n, k)
    steps = round(seconds / sim.config.physics_dt)
    nveh = n * k

    t = time.perf_counter()
    for _ in range(steps):
        sim.time += sim.config.physics_dt
        sim._street_index = None
        sim._update_vehicles(sim.config.physics_dt)
    py = time.perf_counter() - t
    assert len(sim.city.vehicles) == nveh

    t = time.perf_counter()
    core.step(seconds)
    rs = time.perf_counter() - t
    assert core.n_vehicles == nveh and core.vehicle_steps == nveh * steps

    vs = nveh * steps
    print(f"{n} streets x {k} vehicles = {nveh}, {steps} steps of {sim.config.physics_dt} s")
    print(f"python _update_vehicles: {py:7.3f} s  {vs / py:12,.0f} veh-steps/s  "
          f"{seconds / py:8.1f}x real time")
    print(f"rust   Core.step:        {rs:7.3f} s  {vs / rs:12,.0f} veh-steps/s  "
          f"{seconds / rs:8.1f}x real time")
    print(f"speed-up: {py / rs:.0f}x")


if __name__ == "__main__":
    main()
