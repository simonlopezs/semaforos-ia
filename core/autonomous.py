"""
Stage 4: the Rust core running whole episodes on its own (demand, routes,
route choice, metrics), compared with the Python simulator on the same
EnvSpec as compare_controls.py (Aguirre, EOD demand of the static peak hour).

    # Python reference (slow: ~3–6 min per seed at traffic 1.0), JSON to stdout
    nice -n 19 .venv/bin/python core/autonomous.py python SEED [WARMUP] [SECONDS]
    # Rust, same measures
    nice -n 19 .venv/bin/python core/autonomous.py rust SEED [WARMUP] [SECONDS]
    # Benchmark: Rust autonomous for SECONDS of peak (default 3600 s)
    nice -n 19 .venv/bin/python core/autonomous.py bench [SECONDS] [PY_SECONDS]

Measures (all over the measured window, after the warm-up, unless said):
  created          vehicles that entered the network
  completed_trips  trips that arrived (metrics.window)
  delay_per_trip   delay of the trips that arrived ÷ those trips
  avg_delay_per_trip_s  as metrics.window reports it (cumulative since t=0)
  tti_mean / tti_total  TTI A and B, metrics.tti(unfinished=True) at the end
  w_tti_mean / w_tti_total / pti  of the trips that ended in the window
  spillback_s, entry_wait_s, aborted_trips, rejected_demand, total_stops
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

AGUIRRE = "data/cities/la-serena-aguirre-ruta5-v1.json"


def spec(seed: int, warmup: float, traffic: float = 1.0):
    """compare_controls.base_spec for Aguirre (static peak, fixed plan)."""
    from src.simulation.parallel import EnvSpec
    return EnvSpec(seed=seed, city=AGUIRRE,
                   config={"traffic_level": traffic, "max_vehicles": 3000},
                   demand="eod", demand_options={"static": True}, start_hour=7.5,
                   randomize_signals=False, warmup_s=warmup)


def _measures(w: dict, tti: dict, created: int, completed_delay: float, rejected: int) -> dict:
    trips = w["completed_trips"]
    return {
        "created": created,
        "completed_trips": trips,
        "delay_per_trip": completed_delay / trips if trips else 0.0,
        "avg_delay_per_trip_s": w["avg_delay_per_trip_s"],
        "total_delay_s": w["total_delay_s"],
        "total_stops": w["total_stops"],
        "tti_mean": tti["tti_mean"],
        "tti_total": tti["tti_total"],
        "w_tti_mean": w["tti_mean"],
        "w_tti_total": w["tti_total"],
        "pti": w["pti"],
        "spillback_s": w["spillback_s"],
        "entry_wait_s": w["entry_wait_s"],
        "aborted_trips": w["aborted_trips"],
        "rejected_demand": rejected,
        "vehicles_end": w["vehicles"],
    }


def python_run(seed: int, warmup: float, seconds: float) -> dict:
    from src.simulation.parallel import build_sim
    t0 = time.perf_counter()
    sim = build_sim(spec(seed, warmup))
    t1 = time.perf_counter()
    spawned, cd, rej = sim.total_spawned, sim.metrics.completed_delay_s, sim.rejected_demand
    sim.step(seconds)
    t2 = time.perf_counter()
    w = sim.metrics.window()
    out = _measures(w, sim.metrics.tti(unfinished=True), sim.total_spawned - spawned,
                    sim.metrics.completed_delay_s - cd, sim.rejected_demand - rej)
    out.update(seed=seed, engine="python", build_and_warmup_s=t1 - t0, wall_s=t2 - t1)
    return out


def rust_run(seed: int, warmup: float, seconds: float) -> dict:
    from src.simulation.fast_core import build_core
    t0 = time.perf_counter()
    core = build_core(spec(seed, warmup))
    t1 = time.perf_counter()
    spawned, cd, rej = core.total_spawned, core.completed_delay_s, core.rejected_demand
    core.step(seconds)
    t2 = time.perf_counter()
    w = core.window()
    out = _measures(w, core.tti(True), core.total_spawned - spawned,
                    core.completed_delay_s - cd, core.rejected_demand - rej)
    out.update(seed=seed, engine="rust", build_and_warmup_s=t1 - t0, wall_s=t2 - t1)
    return out


def bench(seconds: float, py_seconds: float) -> None:
    """Rust: `seconds` of the peak from an empty-but-prespawned network,
    timing the first `py_seconds` apart; Python: `py_seconds`."""
    from src.simulation.fast_core import build_core
    from src.simulation.parallel import build_sim
    t0 = time.perf_counter()
    core = build_core(spec(1, 0.0))
    t1 = time.perf_counter()
    first = min(py_seconds, seconds) if py_seconds > 0 else 0.0
    if first > 0:
        core.step(first)
    t_first = time.perf_counter()
    vs_first = core.vehicle_steps
    if seconds > first:
        core.step(seconds - first)
    t2 = time.perf_counter()
    w = core.window()
    print(f"rust   build {t1 - t0:6.2f} s | {seconds:.0f} s simulated in {t2 - t1:7.2f} s "
          f"= {seconds / (t2 - t1):7.1f}x real time | {core.vehicle_steps / (t2 - t1):,.0f} "
          f"veh-steps/s | created {core.total_spawned} trips {w['completed_trips']:.0f} "
          f"alive {w['vehicles']}")
    if py_seconds <= 0:
        return
    rs_first = t_first - t1
    print(f"rust   first {first:.0f} s in {rs_first:7.3f} s = {first / rs_first:7.1f}x real time | "
          f"{vs_first / rs_first:,.0f} veh-steps/s")
    t0 = time.perf_counter()
    sim = build_sim(spec(1, 0.0))
    t1 = time.perf_counter()
    vsteps = 0
    for _ in range(round(py_seconds / sim.config.physics_dt)):
        sim.step()
        vsteps += len(sim.city.vehicles)
    t2 = time.perf_counter()
    py_wall = t2 - t1
    print(f"python build {t1 - t0:6.2f} s | {py_seconds:.0f} s simulated in {py_wall:7.2f} s "
          f"= {py_seconds / py_wall:7.2f}x real time | {vsteps / py_wall:,.0f} veh-steps/s | "
          f"alive {len(sim.city.vehicles)}")
    print(f"speed-up on the same first {first:.0f} s: {py_wall / rs_first:.0f}x; "
          f"per vehicle-step: {(vs_first / rs_first) / (vsteps / py_wall):.0f}x")


def main() -> None:
    mode = sys.argv[1]
    if mode == "bench":
        seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 3600.0
        py_seconds = float(sys.argv[3]) if len(sys.argv) > 3 else 300.0
        bench(seconds, py_seconds)
        return
    seed = int(sys.argv[2])
    warmup = float(sys.argv[3]) if len(sys.argv) > 3 else 300.0
    seconds = float(sys.argv[4]) if len(sys.argv) > 4 else 600.0
    run = python_run if mode == "python" else rust_run
    print(json.dumps(run(seed, warmup, seconds)))


if __name__ == "__main__":
    main()
