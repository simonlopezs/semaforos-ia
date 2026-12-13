"""
EnvSpec(engine="rust"): the Rust core behind the Simulator interface that
worker.py and control.py use (docs/nucleo-rust.md, stage 5).

    sim = build_rust_sim(EnvSpec(seed=1, engine="rust", control="actuated", ...))
    advance(sim, 600.0)            # control.advance: the policy acts at its period
    sim.metrics.window()

RustSim keeps the shell Simulator that fast_core exported (city, signal
plans, approaches) for everything static, and reads the dynamic part from
the core: measures, queues, per-movement demand and the controllers' state.

Control policies (actuated, max_pressure) run in Python, the very classes of
control.py: every `period` seconds RustSim copies the controllers' state into
the shell's SignalController objects, control.movement_demand reads the core's
per-movement counts (Core.movement_demand) into the same dicts the Python
engine builds, the policy decides and its requests go to the core. Between
decisions the core runs on its own (one frontier crossing per period).
"""
from __future__ import annotations

from types import SimpleNamespace

import semaforos_core

from src.simulation.control import POLICIES, advance, group_observations
from src.simulation.fast_core import shell_sim
from src.simulation.fast_export import TURN_CODE, export_network
from src.simulation.models.signal_controller import ControlMode, Interval
from src.simulation.parallel import EnvSpec
from src.simulation.simulator import Simulator

_INTERVALS = [Interval.GREEN, Interval.YELLOW, Interval.ALL_RED]
_TURNS = {code: name for name, code in TURN_CODE.items()}


class _RustMetrics:
    """TrafficMetrics' read side over the core."""

    def __init__(self, sim: RustSim):
        self._sim = sim
        self._approaches = None
        self._approaches_t = None

    def window(self) -> dict:
        return self._sim.core.window()

    def snapshot(self) -> dict:
        return self._sim.core.snapshot()

    def tti(self, unfinished: bool = True) -> dict:
        return self._sim.core.tti(unfinished)

    def queues(self) -> dict:
        """metrics.queues(): {(iid, street_id): {vehicles, length_m, approaching, spillback}}."""
        q = self._sim.core.queues()
        veh, length, appr, spill = q["vehicles"], q["length_m"], q["approaching"], q["spillback"]
        return {key: {"vehicles": veh[d], "length_m": length[d],
                      "approaching": appr[d], "spillback": bool(spill[d])}
                for d, key in self._sim._dir_keys}

    @property
    def approaches(self) -> dict:
        """metrics.approaches (cumulative, read-only): {(iid, street_id): stats}."""
        t = self._sim.core.time
        if self._approaches is None or self._approaches_t != t:
            a = self._sim.core.approach_stats()
            delay, stops, arr = a["delay_s"], a["stops"], a["arrivals"]
            by_turn, spill = a["arrivals_by_turn"], a["spillback_s"]
            self._approaches = {
                key: SimpleNamespace(
                    delay_s=delay[d], stops=stops[d], arrivals=arr[d], spillback_s=spill[d],
                    arrivals_by_turn={_TURNS[i]: by_turn[4 * d + i] for i in range(4)},
                )
                for d, key in self._sim._dir_keys
            }
            self._approaches_t = t
        return self._approaches


class RustSim:
    """The part of Simulator that worker.py and control.py use, on the core."""

    is_rust = True

    def __init__(self, core, shell: Simulator, export: dict):
        self.core = core
        self._shell = shell
        self.city = shell.city
        self.config = shell.config
        self._approaches = shell._approaches
        ids = export["ids"]
        self.signalised_ids = list(ids["controllers"])
        assert self.signalised_ids == list(shell.signalised_ids)
        self._ctrl_index = {iid: k for k, iid in enumerate(self.signalised_ids)}
        self._ctrls = [self.city.signal_controllers[i] for i in self.signalised_ids]
        self.dt = float(export["config"]["dt"])
        self.metrics = _RustMetrics(self)

        street_ids, node_ids = ids["streets"], ids["nodes"]
        dirs = export["dirs"]
        # dirs ending at a node: the (iid, street_id) approach key of metrics
        self._dir_keys = [
            (d, (node_ids[n], street_ids[dirs["street"][d]]))
            for d, n in enumerate(dirs["exit_node"]) if n >= 0
        ]
        # kerb lane (highest index) of every dir: global lane index (Core.block_lane)
        self.kerb_lane: dict[int, int] = {}
        best: dict[int, int] = {}
        for l, (d, i) in enumerate(zip(export["lanes"]["dir"], export["lanes"]["index"])):
            if d not in best or i > best[d]:
                best[d], self.kerb_lane[d] = i, l
        signalised = set(self.signalised_ids)
        # dirs leaving a signalised node: movement_demand's `leaving` key
        self._leaving_keys = [
            (d, (node_ids[n], street_ids[dirs["street"][d]]))
            for d, n in enumerate(dirs["entry_node"]) if n >= 0 and node_ids[n] in signalised
        ]
        mv = export["movements"]
        self._sig_movements = [
            (m, node_ids[n], (street_ids[mv["from_street"][m]], _TURNS[mv["turn"][m]],
                              street_ids[mv["to_street"][m]]))
            for m, n in enumerate(mv["node"]) if node_ids[n] in signalised
        ]
        self._sync()

    # --- Simulator interface ---------------------------------------------

    @property
    def time(self) -> float:
        return self.core.time

    def request_stage(self, intersection_id: str, stage: int) -> None:
        self.core.request_stage(self._ctrl_index[intersection_id], int(stage))
        self.city.signal_controllers[intersection_id].requested_stage = int(stage)

    def set_plan(self, intersection_id: str, greens: list[float],
                 min_green: float = 5.0, max_green: float = 60.0) -> None:
        """New fixed greens for one node, clamped to [min_green, max_green];
        they start when its running cycle ends (Core.set_plan)."""
        self.core.set_plan(self._ctrl_index[intersection_id], list(greens), min_green, max_green)

    def set_control_mode(self, mode: ControlMode) -> None:
        self.core.set_external(mode is ControlMode.EXTERNAL)
        for ctrl in self._ctrls:
            ctrl.mode = mode

    def observe(self, intersection_id: str, queues: dict | None = None) -> dict:
        return Simulator.observe(self, intersection_id, queues)

    def _movement(self, *args):
        return self._shell._movement(*args)

    def step(self, seconds: float | None = None) -> None:
        self.core.step(self.dt if seconds is None else seconds)
        self._sync()

    def advance(self, seconds: float) -> None:
        """control.advance: step, letting the policy act every `period`
        seconds, on the same step grid as Policy.run."""
        policy = self.__dict__.get("policy")
        if policy is None:
            self.step(seconds)
            return
        dt = self.dt
        steps = max(1, round(seconds / dt))
        every = max(1, round(policy.period / dt))
        while steps > 0:
            phase = policy._k % every
            if phase == 0:
                self._sync()
                policy.act(self)
            n = min(steps, every - phase)
            self.core.step(n * dt)
            policy._k += n
            steps -= n
        self._sync()

    # --- what control.py reads ------------------------------------------

    def movement_demand(self, range_m: float):
        """control.movement_demand from Core.movement_demand: same dicts."""
        md = self.core.movement_demand(range_m)
        queued, moving, nearest, on_dir = md["queued"], md["moving"], md["nearest_m"], md["on_dir"]
        demand: dict[str, dict] = {}
        for m, iid, key in self._sig_movements:
            q, mo = queued[m], moving[m]
            if q or mo:
                demand.setdefault(iid, {})[key] = [q, mo, nearest[m]]
        leaving = {key: on_dir[d] for d, key in self._leaving_keys if on_dir[d]}
        return demand, leaving

    # --- turning matrix and parallel scenarios (core/src/probe.rs) -------

    def clone(self) -> RustSim:
        """Exact parallel scenario: a deep copy of the core (vehicles,
        signals, RNG, routes, metrics, probe counters) behind a new RustSim
        sharing the static shell. Stepped the same way, both give identical
        results. A policy (if any) is shared, not copied: use it on fixed plans."""
        twin = object.__new__(RustSim)
        twin.__dict__.update(self.__dict__)
        twin.core = self.core.clone()
        twin.metrics = _RustMetrics(twin)
        return twin

    def reseed(self, seed: int) -> None:
        """Same present, other random draws from here on (Core.reseed)."""
        self.core.reseed(int(seed))

    def probe_counters(self) -> dict:
        return self.core.probe_counters()

    def lane_intent(self, bins=(25.0, 50.0, 100.0, 150.0)) -> dict:
        return self.core.lane_intent(list(bins))

    def dir_stats(self) -> dict:
        return self.core.dir_stats()

    def _sync(self) -> None:
        """Copy the controllers' runtime state from the core to the shell."""
        plans = self.core.fixed_greens()
        for ctrl, plan, (stage, iv, t, target, req, sw) in zip(self._ctrls, plans, self.core.signal_state()):
            ctrl.fixed_green = plan
            ctrl.current_stage = stage
            ctrl.interval = _INTERVALS[iv]
            ctrl.time_in_interval = t
            ctrl.target_stage = None if target < 0 else target
            ctrl.requested_stage = None if req < 0 else req
            ctrl.switches = sw


def build_rust_sim(spec: EnvSpec) -> RustSim:
    """parallel.build_sim for engine="rust"."""
    shell = shell_sim(spec)
    policy = None
    if not spec.external_control and spec.control != "fixed":
        if spec.control not in POLICIES:
            raise ValueError(f"unknown control {spec.control!r}")
        policy = POLICIES[spec.control](**spec.control_options)
        policy.prepare(shell)   # external mode and green limits, before the export
    export = export_network(shell, demand=True)
    core = semaforos_core.Core(export, seed=spec.seed)
    core.prespawn()
    sim = RustSim(core, shell, export)
    if policy is not None:
        sim.policy = policy
    if spec.warmup_s > 0:
        advance(sim, spec.warmup_s)
    if spec.external_control:
        sim.set_control_mode(ControlMode.EXTERNAL)
    sim.metrics.window()  # measures start after the warm-up
    sim.obs_mode = spec.obs
    if spec.obs == "groups":
        group_observations(sim)  # delay per group counts from here
    return sim
