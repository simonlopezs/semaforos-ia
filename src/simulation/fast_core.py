"""
The Rust core running whole episodes on its own (docs/nucleo-rust.md,
stage 4): Python builds the city, the demand and the signal plans exactly
as for the Python simulator; the core gets them exported and does the rest
(arrivals, destinations, routes, route choice, the step, metrics).

    core = build_core(EnvSpec(seed=1, city=AGUIRRE, demand="eod",
                              demand_options={"static": True}, warmup_s=300))
    core.step(600.0)
    w = core.window()          # same keys as TrafficMetrics.window()

Controllers are addressed by position in Simulator.signalised_ids, as in
parallel.py: `core.request_stage(k, stage)`, `core.signals()[k]`.

Not yet (stage 5): control policies other than "fixed" (actuated,
max_pressure run in Python on Simulator internals) and the "groups"
observation.
"""
from __future__ import annotations

from pathlib import Path

import semaforos_core

from src.simulation.cities.grid_city import build_grid_city
from src.simulation.cities.osm_city import build_osm_city
from src.simulation.config import SimulationConfig
from src.simulation.control import apply_fixed_greens
from src.simulation.demand import DemandModel
from src.simulation.eod_demand import apply_eod_demand
from src.simulation.fast_export import export_network
from src.simulation.parallel import PROFILES, REPO_ROOT, EnvSpec
from src.simulation.simulator import Simulator


class _ShellSimulator(Simulator):
    """A Simulator that only holds the built city, demand and signals for
    the export: no initial vehicles (the core pre-spawns its own)."""

    def _pre_spawn(self) -> None:
        pass


def core_from_sim(sim: Simulator, seed: int = 0, prespawn: bool = True):
    """A core on `sim`'s network, signals (as they are now) and demand.
    Vehicles already in `sim` are not copied: with `prespawn` the core
    places its own initial batch, as Simulator.__init__ does."""
    core = semaforos_core.Core(export_network(sim, demand=True), seed=seed)
    if prespawn:
        core.prespawn()
    return core


def shell_sim(spec: EnvSpec) -> Simulator:
    """build_sim's city, demand and signal plan, without vehicles."""
    path = None
    if spec.city:
        path = Path(spec.city)
        path = path if path.is_absolute() else REPO_ROOT / path
        city = build_osm_city(path, **spec.city_options)
    else:
        city = build_grid_city(**spec.grid)
    if spec.demand == "eod":
        if path is None:
            raise ValueError("demand='eod' needs an OSM city")
        demand, _ = apply_eod_demand(city, path, **{"start_hour": spec.start_hour,
                                                    **spec.demand_options})
    else:
        demand = DemandModel(profile=dict(PROFILES[spec.profile]), start_hour=spec.start_hour)
    sim = _ShellSimulator(city, SimulationConfig(**spec.config), seed=spec.seed,
                          randomize_signals=spec.randomize_signals, demand=demand)
    if not spec.external_control:
        if spec.control != "fixed":
            raise NotImplementedError(f"control {spec.control!r} on the Rust core (stage 5)")
        if "greens" in spec.control_options:
            apply_fixed_greens(sim, spec.control_options["greens"])
    return sim


def build_core(spec: EnvSpec):
    """parallel.build_sim for the Rust core: pre-spawn, warm-up, external
    control if asked, and a first window() so measures start after it."""
    if spec.obs != "approaches":
        raise NotImplementedError(f"obs {spec.obs!r} on the Rust core (stage 5)")
    core = core_from_sim(shell_sim(spec), seed=spec.seed)
    if spec.warmup_s > 0:
        core.step(spec.warmup_s)
    if spec.external_control:
        core.set_external(True)
    core.window()
    return core
