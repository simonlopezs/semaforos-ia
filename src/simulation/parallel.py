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

Intersections are addressed by position in `Simulator.signalised_ids`
(a fixed order by coordinates): intersection ids are random UUIDs and
differ between processes.

Results are deterministic: the same spec gives the same numbers in any
process (see tests/test_parallel.py).
"""
from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import asdict, dataclass, field
from typing import Any

from src.simulation.cities.grid_city import build_grid_city
from src.simulation.config import SimulationConfig
from src.simulation.demand import FLAT_PROFILE, WEEKDAY_PROFILE, DemandModel
from src.simulation.models.signal_controller import ControlMode
from src.simulation.simulator import Simulator

PROFILES = {"flat": FLAT_PROFILE, "weekday": WEEKDAY_PROFILE}


@dataclass
class EnvSpec:
    seed: int = 0
    grid: dict[str, Any] = field(default_factory=lambda: {"cols": 4, "rows": 4, "block_size": 120})
    config: dict[str, Any] = field(default_factory=dict)      # SimulationConfig fields
    profile: str = "flat"
    start_hour: float = 8.0
    external_control: bool = False   # True: stages come from the caller (VecSim actions)
    randomize_signals: bool = True
    warmup_s: float = 0.0            # run before the first observation


def build_sim(spec: EnvSpec) -> Simulator:
    city = build_grid_city(**spec.grid)
    demand = DemandModel(profile=dict(PROFILES[spec.profile]), start_hour=spec.start_hour)
    sim = Simulator(
        city, SimulationConfig(**spec.config), seed=spec.seed,
        randomize_signals=spec.randomize_signals, demand=demand,
    )
    if spec.warmup_s > 0:
        sim.step(spec.warmup_s)
    if spec.external_control:
        sim.set_control_mode(ControlMode.EXTERNAL)
    sim.metrics.window()  # measures start after the warm-up
    return sim


def _observe_all(sim: Simulator) -> list[dict]:
    queues = sim.metrics.queues()
    return [sim.observe(iid, queues) for iid in sim.signalised_ids]


# ---------------------------------------------------------------------------
# Batch runs
# ---------------------------------------------------------------------------

def _run_one(args: tuple[EnvSpec, float]) -> dict:
    spec, seconds = args
    sim = build_sim(spec)
    sim.step(seconds)
    out = sim.metrics.window()
    out["seed"] = spec.seed
    return out


def run_many(specs: list[EnvSpec], seconds: float, processes: int | None = None) -> list[dict]:
    """Run every spec for `seconds` (after its warm-up); measures in spec order."""
    processes = processes or max(1, (os.cpu_count() or 2) - 1)
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes) as pool:
        return pool.map(_run_one, [(s, seconds) for s in specs], chunksize=1)


# ---------------------------------------------------------------------------
# Lock-step vectorised environments
# ---------------------------------------------------------------------------

def _worker(conn, specs: list[dict]) -> None:
    sims = [build_sim(EnvSpec(**s)) for s in specs]
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "step":
                seconds, actions = payload
                out = []
                for sim, acts in zip(sims, actions):
                    if acts is not None:
                        ids = sim.signalised_ids
                        for k, stage in enumerate(acts):
                            if stage is not None:
                                sim.request_stage(ids[k], int(stage))
                    sim.step(seconds)
                    out.append((_observe_all(sim), sim.metrics.window()))
                conn.send(out)
            elif cmd == "observe":
                conn.send([(_observe_all(sim), sim.metrics.snapshot()) for sim in sims])
            elif cmd == "reset":
                sims = [build_sim(EnvSpec(**s)) for s in payload]
                conn.send([(_observe_all(sim), sim.metrics.snapshot()) for sim in sims])
            elif cmd == "close":
                break
    finally:
        conn.close()


class VecSim:
    """
    N simulations stepped in lock-step across worker processes.

        vec = VecSim([EnvSpec(seed=i, external_control=True) for i in range(14)])
        obs = vec.observe()                      # [(observations, measures)] per env
        out = vec.step(5.0, actions)             # actions[env][k] = stage for
                                                 # signalised_ids[k], or None
        vec.close()
    """

    def __init__(self, specs: list[EnvSpec], processes: int | None = None):
        self.n = len(specs)
        processes = min(self.n, processes or max(1, (os.cpu_count() or 2) - 1))
        ctx = mp.get_context("spawn")
        # Round-robin envs over workers
        self._slices = [list(range(w, self.n, processes)) for w in range(processes)]
        self._conns = []
        self._procs = []
        for idx in self._slices:
            parent, child = ctx.Pipe()
            p = ctx.Process(
                target=_worker, args=(child, [asdict(specs[i]) for i in idx]), daemon=True
            )
            p.start()
            child.close()
            self._conns.append(parent)
            self._procs.append(p)

    def _gather(self, replies: list[list]) -> list:
        out: list = [None] * self.n
        for idx, rep in zip(self._slices, replies):
            for i, r in zip(idx, rep):
                out[i] = r
        return out

    def observe(self) -> list[tuple[list[dict], dict]]:
        for c in self._conns:
            c.send(("observe", None))
        return self._gather([c.recv() for c in self._conns])

    def step(self, seconds: float, actions: list[list[int | None] | None] | None = None):
        """Advance every env by `seconds`; returns [(observations, window measures)]."""
        actions = actions or [None] * self.n
        for c, idx in zip(self._conns, self._slices):
            c.send(("step", (seconds, [actions[i] for i in idx])))
        return self._gather([c.recv() for c in self._conns])

    def reset(self, specs: list[EnvSpec]):
        assert len(specs) == self.n
        for c, idx in zip(self._conns, self._slices):
            c.send(("reset", [asdict(specs[i]) for i in idx]))
        return self._gather([c.recv() for c in self._conns])

    def close(self) -> None:
        for c in self._conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self._procs:
            p.join(timeout=5)

    def __enter__(self) -> VecSim:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
