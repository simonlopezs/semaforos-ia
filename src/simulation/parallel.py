"""
Many simulations at once, one per CPU core.

The simulator is pure Python, so one process runs one core. Training or
evaluating a signal policy needs many independent episodes; this module
runs them in worker processes.

  EnvSpec       Everything needed to build one simulation (picklable): grid
                options, SimulationConfig fields, demand options, seed.
  build_sim     Builds a Simulator from an EnvSpec.
  run_many      Batch: run each spec for some seconds, return its measures.
                For evaluating fixed-time plans, parameter sweeps, etc.
  VecSim        Lock-step: N simulations stepped together. Each step takes,
                per environment, the stage requested at each signalised
                intersection, and returns per environment the observation of
                every intersection and the measures of the window. This is
                the shape a reinforcement-learning loop needs.

Workers are separate interpreters (src/simulation/worker.py) talking over
pipes, so they can be PyPy while the caller is CPython: `python="pypy"`
(or a path, or the SEMAFOROS_PYTHON environment variable) runs the engine
1.5–3× faster per core with identical results. Default: this interpreter.
EnvSpec(engine="rust") runs the compiled core instead (~50–200× faster);
its workers are always CPython.

Intersections are addressed by position in `Simulator.signalised_ids`
(a fixed order by coordinates): intersection ids are random UUIDs and
differ between processes.

Results are deterministic: the same spec gives the same numbers in any
process (see tests/test_parallel.py).
"""
from __future__ import annotations

import os
import pickle
import shutil
import subprocess
import sys
import threading
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from queue import Queue
from typing import Any

from src.simulation.cities.grid_city import build_grid_city
from src.simulation.cities.osm_city import build_osm_city
from src.simulation.config import SimulationConfig
from src.simulation.control import POLICIES, advance, apply_fixed_greens, group_observations
from src.simulation.demand import FLAT_PROFILE, WEEKDAY_PROFILE, DemandModel
from src.simulation.eod_demand import apply_eod_demand
from src.simulation.models.signal_controller import ControlMode
from src.simulation.simulator import Simulator

PROFILES = {"flat": FLAT_PROFILE, "weekday": WEEKDAY_PROFILE}


@dataclass
class EnvSpec:
    seed: int = 0
    city: str | None = None   # network JSON from osm_import (real map); None = grid
    city_options: dict[str, Any] = field(default_factory=dict)  # build_osm_city kwargs
    grid: dict[str, Any] = field(default_factory=lambda: {"cols": 4, "rows": 4, "block_size": 120})
    config: dict[str, Any] = field(default_factory=dict)      # SimulationConfig fields
    profile: str = "flat"
    start_hour: float = 8.0
    external_control: bool = False   # True: stages come from the caller (VecSim actions)
    randomize_signals: bool = True
    warmup_s: float = 0.0            # run before the first observation
    # "profile": time-of-day profile on the network's entries; "eod": real
    # working-day trips (EOD 2010) on an OSM city, apply_eod_demand kwargs in
    # demand_options.
    demand: str = "profile"
    demand_options: dict[str, Any] = field(default_factory=dict)
    # How signals run when not external_control (see control.py):
    # "fixed" (the network's plan, or control_options["greens"]),
    # "actuated", "max_pressure" (control_options = the policy's kwargs).
    control: str = "fixed"
    control_options: dict[str, Any] = field(default_factory=dict)
    # Observation and actions per VecSim step: "approaches" (one entry per
    # signal) or "groups" (control.group_observations; one action per group).
    obs: str = "approaches"
    # "python": the reference simulator; "rust": the compiled core
    # (rust_engine.RustSim, CPython workers only; docs/nucleo-rust.md).
    engine: str = "python"
    # Per-episode world randomization of the demand (A12 OD cells, A13
    # motorcycle share): `ai.randomize.WorldSample.demand_hook()`. None = the
    # calibrated demand, results unchanged. The SimulationConfig part of the
    # world (A11, A13, A14) goes in `config` (WorldSample.apply_to_spec).
    world: dict[str, Any] | None = None


def build_sim(spec: EnvSpec) -> Simulator:
    if spec.engine == "rust":
        from src.simulation.rust_engine import build_rust_sim
        return build_rust_sim(spec)
    if spec.engine != "python":
        raise ValueError(f"unknown engine {spec.engine!r}")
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
        opts = {"start_hour": spec.start_hour, **spec.demand_options}
        demand, _ = apply_eod_demand(city, path, **opts)
        if spec.world:
            from src.ai.randomize import apply_to_demand
            apply_to_demand(demand, city, spec.world)
    else:
        demand = DemandModel(profile=dict(PROFILES[spec.profile]), start_hour=spec.start_hour)
    sim = Simulator(
        city, SimulationConfig(**spec.config), seed=spec.seed,
        randomize_signals=spec.randomize_signals, demand=demand,
    )
    if not spec.external_control:
        if spec.control == "fixed":
            if "greens" in spec.control_options:
                apply_fixed_greens(sim, spec.control_options["greens"])
        elif spec.control in POLICIES:
            sim.policy = POLICIES[spec.control](**spec.control_options)
            sim.policy.prepare(sim)
        else:
            raise ValueError(f"unknown control {spec.control!r}")
    if spec.warmup_s > 0:
        advance(sim, spec.warmup_s)
    if spec.external_control:
        sim.set_control_mode(ControlMode.EXTERNAL)
    sim.metrics.window()  # measures start after the warm-up
    sim.obs_mode = spec.obs
    if spec.obs == "groups":
        group_observations(sim)  # delay per group counts from here
    return sim


# ---------------------------------------------------------------------------
# Worker processes
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_python(python: str | None = None) -> str:
    """Interpreter for the workers: a path, "pypy" (found on PATH or via uv),
    $SEMAFOROS_PYTHON, or this interpreter."""
    python = python or os.environ.get("SEMAFOROS_PYTHON")
    if not python:
        return sys.executable
    if os.path.sep in python:
        return python
    found = shutil.which(python) or shutil.which(python + "3")
    if found:
        return found
    if python.startswith("pypy") and shutil.which("uv"):
        r = subprocess.run(["uv", "python", "find", "pypy@3.11"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    raise FileNotFoundError(
        f"interpreter {python!r} not found (install PyPy with: uv python install pypy@3.11)"
    )


def worker_python(specs: list[EnvSpec], python: str | None = None) -> str:
    """resolve_python, except that the Rust engine needs CPython (the
    compiled module is built for it): PyPy is replaced, with a warning."""
    exe = resolve_python(python)
    if any(s.engine == "rust" for s in specs) and "pypy" in os.path.basename(exe).lower():
        warnings.warn(f"engine='rust' runs on CPython workers, not {exe}", stacklevel=3)
        return sys.executable
    return exe


def default_processes() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


class _Worker:
    def __init__(self, python: str):
        self.proc = subprocess.Popen(
            [python, "-m", "src.simulation.worker"],
            cwd=REPO_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )

    def send(self, cmd: str, payload=None) -> None:
        pickle.dump((cmd, payload), self.proc.stdin, protocol=4)
        self.proc.stdin.flush()

    def recv(self):
        try:
            status, value = pickle.load(self.proc.stdout)
        except EOFError:
            raise RuntimeError(f"simulation worker died (exit {self.proc.poll()})") from None
        if status != "ok":
            raise RuntimeError("simulation worker failed:\n" + value)
        return value

    def call(self, cmd: str, payload=None):
        self.send(cmd, payload)
        return self.recv()

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.send("close")
                self.proc.stdin.close()
            except (BrokenPipeError, OSError, ValueError):
                pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


# ---------------------------------------------------------------------------
# Batch runs
# ---------------------------------------------------------------------------

def run_many(
    specs: list[EnvSpec], seconds: float,
    processes: int | None = None, python: str | None = None,
    on_result=None,
) -> list[dict]:
    """Run every spec for `seconds` (after its warm-up); measures in spec order.
    Specs are handed to whichever worker is free. `on_result(i, measures)` is
    called as each run finishes (from a worker thread), e.g. to save it."""
    exe = worker_python(specs, python)
    n_workers = min(len(specs), processes or default_processes())
    jobs: Queue = Queue()
    for i, s in enumerate(specs):
        jobs.put((i, asdict(s)))
    results: list = [None] * len(specs)
    errors: list[BaseException] = []

    def drain(w: _Worker) -> None:
        try:
            while not errors:
                try:
                    i, spec = jobs.get_nowait()
                except Exception:
                    return
                results[i] = w.call("run", (spec, seconds))
                if on_result is not None:
                    on_result(i, results[i])
        except BaseException as e:  # noqa: BLE001 - reported below
            errors.append(e)

    workers = [_Worker(exe) for _ in range(n_workers)]
    try:
        threads = [threading.Thread(target=drain, args=(w,)) for w in workers]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        for w in workers:
            w.close()
    if errors:
        raise errors[0]
    return results


# ---------------------------------------------------------------------------
# Lock-step vectorised environments
# ---------------------------------------------------------------------------

class VecSim:
    """
    N simulations stepped in lock-step across worker processes.

        vec = VecSim([EnvSpec(seed=i, external_control=True) for i in range(15)],
                     python="pypy")
        obs = vec.observe()                      # [(observations, measures)] per env
        out = vec.step(5.0, actions)             # actions[env][k] = stage for
                                                 # signalised_ids[k] (or for group
                                                 # k with obs="groups"), or None
        vec.close()
    """

    def __init__(
        self, specs: list[EnvSpec], processes: int | None = None, python: str | None = None,
    ):
        self.n = len(specs)
        exe = worker_python(specs, python)
        n_workers = min(self.n, processes or default_processes())
        # Round-robin envs over workers
        self._slices = [list(range(w, self.n, n_workers)) for w in range(n_workers)]
        self._workers = [_Worker(exe) for _ in range(n_workers)]
        try:
            self._broadcast("init", [[asdict(specs[i]) for i in idx] for idx in self._slices])
        except BaseException:
            self.close()
            raise

    def _broadcast(self, cmd: str, payloads: list) -> list:
        for w, p in zip(self._workers, payloads):
            w.send(cmd, p)
        out: list = [None] * self.n
        for w, idx in zip(self._workers, self._slices):
            for i, r in zip(idx, w.recv()):
                out[i] = r
        return out

    def observe(self) -> list[tuple[list[dict], dict]]:
        return self._broadcast("observe", [None] * len(self._workers))

    def step(self, seconds: float, actions: list[list[int | None] | None] | None = None):
        """Advance every env by `seconds`; returns [(observations, window measures)]."""
        actions = actions or [None] * self.n
        return self._broadcast(
            "step", [(seconds, [actions[i] for i in idx]) for idx in self._slices]
        )

    def reset(self, specs: list[EnvSpec]):
        assert len(specs) == self.n
        return self._broadcast("reset", [[asdict(specs[i]) for i in idx] for idx in self._slices])

    def close(self) -> None:
        for w in self._workers:
            w.close()

    def __enter__(self) -> VecSim:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
