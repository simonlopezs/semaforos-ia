"""
Benchmark: vehicle-steps per second, Rust core vs Python.

Default (stage 3): Aguirre at the static peak with routes and everything
on (lane changes, kerb stops, distraction, filtering motorcycles, driver
types; fast_replay.FULL_CONFIG). Python runs `seconds` with its own demand
(whole Simulator.step: signals, spawning, route choice, metrics),
recording each vehicle that enters; Rust replays the same entries, routes
and drivers (fast_replay). Rust time is Core.step only; the replay loop's
injections run in Python and are not counted. `stage2` uses STAGE2_CONFIG.

    nice -n 19 .venv/bin/python core/bench.py [seconds] [traffic_level] [stage2]

Stage 1: N long one-way streets with a queue each, Python's
Simulator._update_vehicles vs Core.step.

    nice -n 19 .venv/bin/python core/bench.py streets [streets] [veh_per_street] [seconds]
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


def bench_aguirre(seconds: float, traffic: float, stage2: bool = False) -> None:
    from src.simulation.fast_replay import (FULL_CONFIG, STAGE2_CONFIG, recording_sim, replay,
                                            run_python)
    sim = recording_sim("data/cities/la-serena-aguirre-ruta5-v1.json",
                        {"traffic_level": traffic, "max_vehicles": 3000}, seed=1,
                        base=STAGE2_CONFIG if stage2 else FULL_CONFIG)
    core = semaforos_core.Core(export_network(sim), seed=1)
    py = run_python(sim, seconds)
    rs = replay(core, sim.entries, seconds)
    print(f"Aguirre, static peak, traffic {traffic}, {seconds:.0f} s, routes from Python, "
          f"{'stage 2 config' if stage2 else 'full config'}")
    for name, r in (("python Simulator.step", py), ("rust   Core.step", rs)):
        vs = r["vehicle_steps"] / r["wall_s"]
        print(f"{name:22s} {r['wall_s']:8.3f} s {vs:12,.0f} veh-steps/s {seconds / r['wall_s']:9.1f}x "
              f"real time | entered {r['entered']} arrived {r['arrivals']} aborted {r['aborted']} "
              f"alive {r['alive']} box conflicts {r['box_conflicts']} "
              f"overlap corrections {r['overlap_corrections']} lane changes {r['lane_changes']}")
    print(f"speed-up: {(rs['vehicle_steps'] / rs['wall_s']) / (py['vehicle_steps'] / py['wall_s']):.0f}x "
          f"per vehicle-step")


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] != "streets":
        seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 300.0
        traffic = float(sys.argv[2]) if len(sys.argv) > 2 else 1.7
        bench_aguirre(seconds, traffic, stage2="stage2" in sys.argv[3:])
        return
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    seconds = float(sys.argv[4]) if len(sys.argv) > 4 else 60.0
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
