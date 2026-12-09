"""
The same trips in both engines (docs/nucleo-rust.md, validation): run the
Python simulator with its own demand, record every vehicle that enters the
network (when, the vehicle and its driver, street, direction, position and
route), then replay those entries in the Rust core with Core.inject_route.

Only for comparing the engines and benchmarking: nothing here changes how
the Python simulator behaves (the recorder just watches _finish_spawn).

    sim = recording_sim(AGUIRRE, CONFIG, seed=1)
    core = semaforos_core.Core(export_network(sim), seed=1)   # before stepping
    py = run_python(sim, 300.0)
    rs = replay(core, sim.entries, 300.0)
"""
from __future__ import annotations

import time
from pathlib import Path

from src.simulation.cities.osm_city import build_osm_city
from src.simulation.config import SimulationConfig
from src.simulation.eod_demand import apply_eod_demand
from src.simulation.fast_export import route_streets, vehicle_params
from src.simulation.simulator import Simulator

REPO_ROOT = Path(__file__).resolve().parents[2]

# Stage 2 comparison: what the Rust core did not model then switched off
# in Python too (kerb stops, distraction, filtering motorcycles) and route
# choice (stage 4) reduced to habitual routes
STAGE2_CONFIG = {
    "distraction_prob": 0.0,
    "stopper_prob_per_street": 0.0,
    "friction_prob_per_street": 0.0,
    "moto_filter_share": 0.0,
    "route_profile_shares": {"planned": 1.0},
}
# Stage 3: everything on (SimulationConfig defaults). Navigators and erratic
# drivers still change their route on the way in Python; the replay keeps
# the route each vehicle entered with (route choice is stage 4).
FULL_CONFIG: dict = {}


class RecordingSimulator(Simulator):
    """A Simulator that keeps, in `entries`, every vehicle that entered."""

    def __init__(self, *args, **kwargs):
        self.entries: list[dict] = []
        self._s_ix: dict[str, int] | None = None
        super().__init__(*args, **kwargs)

    def _finish_spawn(self, vehicle, street, forward, at_m, route, destination_id):
        result = super()._finish_spawn(vehicle, street, forward, at_m, route, destination_id)
        if result == "ok":
            if self._s_ix is None:
                self._s_ix = {sid: i for i, sid in enumerate(self.city.streets)}
            params = vehicle_params(vehicle, list(self.config.driver_types))
            self.entries.append({
                "t": self.time,
                "streets": route_streets(self, route, street.id, {"streets": self._s_ix}),
                "forward": forward,
                "pos": vehicle.lane_pos,
                "vclass": params["vclass"],
                "params": params,
                "dest_progress": (route.destination_progress
                                  if route.destination_street_id else None),
                "optimal_time": route.optimal_time,
            })
        return result


def recording_sim(city: str | Path, config: dict, seed: int = 1, start_hour: float = 7.5,
                  static: bool = True, base: dict = STAGE2_CONFIG) -> RecordingSimulator:
    """An OSM city with EOD demand (as EnvSpec(demand="eod")), fixed-time
    signals from the network, recording its entries. `config` goes over
    `base` (STAGE2_CONFIG, or FULL_CONFIG for everything on)."""
    path = Path(city)
    path = path if path.is_absolute() else REPO_ROOT / path
    c = build_osm_city(path)
    demand, _ = apply_eod_demand(c, path, start_hour=start_hour, static=static)
    return RecordingSimulator(c, SimulationConfig(**{**base, **config}), seed=seed,
                              randomize_signals=False, demand=demand)


def run_python(sim: Simulator, seconds: float) -> dict:
    """Step `sim` for `seconds`; its measures and speed."""
    steps = round(seconds / sim.config.physics_dt)
    vsteps = 0
    t0 = time.perf_counter()
    for _ in range(steps):
        sim.step()
        vsteps += len(sim.city.vehicles)
    wall = time.perf_counter() - t0
    return {
        "arrivals": sim.total_despawned - sim.aborted_trips,
        "aborted": sim.aborted_trips,
        "box_conflicts": sim.box_conflicts,
        "overlap_corrections": sim.overlap_corrections,
        "lane_changes": sim.lane_changes,
        "lane_reroutes": sim.reroutes,
        "alive": len(sim.city.vehicles),
        "entered": len(getattr(sim, "entries", ())),
        "vehicle_steps": vsteps,
        "wall_s": wall,
    }


def replay(core, entries: list[dict], seconds: float, retry_s: float = 0.5,
           each_step=None) -> dict:
    """
    Step `core` for `seconds` in physics steps, injecting each entry when
    its time comes. An entry whose spot is taken waits and retries every
    `retry_s` (Python's entry queue). `each_step(core)` runs after every step.
    """
    dt = 0.1
    pending = sorted(entries, key=lambda x: x["t"])
    k = 0
    waiting: list[tuple[float, dict]] = []   # (retry at, entry)
    entered = 0
    wall = 0.0
    for _ in range(round(seconds / dt)):
        while k < len(pending) and pending[k]["t"] <= core.time + dt / 2:
            waiting.append((0.0, pending[k]))
            k += 1
        still = []
        for at, e in waiting:
            if at > core.time:
                still.append((at, e))
                continue
            s = core.inject_route(e["streets"], e["forward"], e["pos"], 0.0, e["vclass"],
                                  e["params"], e["dest_progress"], e["optimal_time"])
            if s is None:
                still.append((core.time + retry_s, e))
            else:
                entered += 1
        waiting = still
        t0 = time.perf_counter()
        core.step(dt)
        wall += time.perf_counter() - t0
        if each_step is not None:
            each_step(core)
    return {
        "arrivals": core.arrivals,
        "aborted": core.aborted,
        "box_conflicts": core.box_conflicts,
        "overlap_corrections": core.overlap_corrections,
        "lane_changes": core.lane_changes,
        "lane_give_ups": core.lane_give_ups,
        "alive": core.n_vehicles,
        "entered": entered,
        "waiting": len(waiting) + len(pending) - k,
        "vehicle_steps": core.vehicle_steps,
        "wall_s": wall,
    }
