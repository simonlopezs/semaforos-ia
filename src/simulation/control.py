"""
Signal control policies to compare an agent against, and what an agent
sees of each signal group.

A *group* is a set of signals that must run as one: both carriageways of a
boulevard crossing (SignalController.group, set by the OSM importer) share
axes and stage order, so a stage index means the same thing at every
member. A signal without a group is a group of its own. Policies and the
agent decide per group and request the same stage at every member.

Baselines (what a traffic engineer would install):

  fixed         The network's own plan (equal greens; with the OSM city, 30 s
                per stage). Not a real competitor: the floor.
  webster       Fixed time with Webster's cycle and greens split by the
                critical lane flow of each stage, measured in a calibration
                run (webster_greens). The usual fixed-time plan.
  actuated      Gap-out actuated control: a green is held while vehicles keep
                reaching a presence detector near the stop line, ends after
                `gap` seconds without one (or at max_green), and skips to the
                next stage that has vehicles waiting. Like a SCATS/SCOOT-less
                actuated controller.
  max_pressure  Varaiya's max pressure: every `period` seconds, give green to
                the stage whose movements have the largest pressure, the
                vehicles waiting to make them minus those already on the
                exit street (both per lane). Throughput-optimal in theory and
                the usual reference for learned controllers.

Policies run inside the simulation process: build_sim attaches one as
`sim.policy` and `advance(sim, seconds)` lets it act at its period. With
EnvSpec(engine="rust") the same classes act on rust_engine.RustSim, which
reads the demand per movement and the signals from the Rust core.
"""
from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from src.simulation.metrics import APPROACH_RANGE_M, QUEUE_SPEED
from src.simulation.models.signal_controller import ControlMode, Interval

if TYPE_CHECKING:
    from src.simulation.simulator import Simulator

SAT_FLOW_LANE = 1800.0   # veh/h per lane of green, the usual planning value
MAX_STAGES = 4           # feature vectors are padded to this many stages


# ---------------------------------------------------------------------------
# Groups and demand per movement
# ---------------------------------------------------------------------------

def signal_groups(sim: Simulator) -> list[list[int]]:
    """Groups as lists of indexes into sim.signalised_ids, ordered by their
    first member (so the order is the same in every process)."""
    cached = sim.__dict__.get("_signal_groups")
    if cached is not None:
        return cached
    ids = sim.signalised_ids
    by_key: dict[str, list[int]] = {}
    for k, iid in enumerate(ids):
        ctrl = sim.city.signal_controllers[iid]
        by_key.setdefault(ctrl.group or iid, []).append(k)
    groups = sorted(by_key.values(), key=lambda g: g[0])
    sim.__dict__["_signal_groups"] = groups
    return groups


def movement_demand(sim: Simulator, range_m: float = APPROACH_RANGE_M):
    """
    One pass over the vehicles. Returns:
      demand[iid][(from_street_id, turn, to_street_id)] = [queued, moving, nearest_m]
          vehicles within `range_m` of the stop line of signalised `iid`,
          by the movement they will make (nearest_m: closest one, metres);
      leaving[(iid, street_id)] = vehicles on that street driving away from iid.
    On the Rust engine the core counts them (rust_engine.RustSim).
    """
    if getattr(sim, "is_rust", False):
        return sim.movement_demand(range_m)
    city = sim.city
    ctrls = city.signal_controllers
    demand: dict[str, dict] = defaultdict(dict)
    leaving: dict[tuple[str, str], int] = defaultdict(int)
    for v in city.vehicles.values():
        sid = v.current_street_id
        if not sid:
            continue
        street = city.get_street(sid)
        if street is None:
            continue
        entry = street.entry_intersection(v.forward)
        if entry in ctrls:
            leaving[(entry, sid)] += 1
        if v.box_intersection_id:
            continue
        iid = street.exit_intersection(v.forward)
        if iid not in ctrls:
            continue
        dist = street.length - city.intersections[iid].stop_line_distance - v.lane_pos
        if dist > range_m:
            continue
        mv = sim._nav(v, street)[2]
        if mv is None:
            continue  # its trip ends on this street
        rec = demand[iid].get((sid, mv.turn_name, mv.to_street_id))
        if rec is None:
            rec = demand[iid][(sid, mv.turn_name, mv.to_street_id)] = [0, 0, range_m]
        rec[0 if v.speed < QUEUE_SPEED else 1] += 1
        rec[2] = min(rec[2], max(0.0, dist))
    return demand, leaving


def _lanes_into(sim: Simulator, street_id: str, iid: str) -> int:
    st = sim.city.get_street(street_id)
    fwd = st.direction_into(iid)
    return max(1, st.lanes_in(True if fwd is None else fwd))


def _lanes_out(sim: Simulator, street_id: str, iid: str) -> int:
    st = sim.city.get_street(street_id)
    fwd = st.direction_from(iid)
    return max(1, st.lanes_in(True if fwd is None else fwd))


def stage_pressures(sim: Simulator, iid: str, demand, leaving) -> list[float]:
    """Max-pressure weight of each stage of `iid`: over the movements it
    grants that have vehicles waiting, (waiting per approach lane) minus
    (vehicles on the exit street per lane)."""
    ctrl = sim.city.signal_controllers[iid]
    out = [0.0] * len(ctrl.stages)
    for (sid, turn, to), (queued, moving, _) in demand.get(iid, {}).items():
        n = queued + moving
        if not n:
            continue
        p = n / _lanes_into(sim, sid, iid) - leaving.get((iid, to), 0) / _lanes_out(sim, to, iid)
        for s, stage in enumerate(ctrl.stages):
            if stage.grants(sid, turn):
                out[s] += p
    return out


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------

class Policy:
    """Acts every `period` seconds of simulated time."""
    period: float = 1.0

    def __init__(self) -> None:
        self._k = 0

    def prepare(self, sim: Simulator) -> None:
        sim.set_control_mode(ControlMode.EXTERNAL)

    def act(self, sim: Simulator) -> None:
        raise NotImplementedError

    def run(self, sim: Simulator, seconds: float) -> None:
        dt = sim.config.physics_dt
        steps = max(1, round(seconds / dt))
        every = max(1, round(self.period / dt))
        for _ in range(steps):
            if self._k % every == 0:
                self.act(sim)
            self._k += 1
            sim.step()

    @staticmethod
    def _request(sim: Simulator, members: list[str], stage: int) -> None:
        for iid in members:
            sim.request_stage(iid, stage)

    @staticmethod
    def _settled(sim: Simulator, members: list[str]):
        """The group's lead controller, or None while any member is changing."""
        ctrls = [sim.city.signal_controllers[i] for i in members]
        if any(c.interval is not Interval.GREEN or c.requested_stage is not None for c in ctrls):
            return None
        return ctrls[0]


class MaxPressurePolicy(Policy):
    def __init__(self, period: float = 5.0, range_m: float = APPROACH_RANGE_M,
                 min_green: float | None = 15.0, max_green: float | None = 90.0):
        super().__init__()
        self.period = period
        self.range_m = range_m
        self.min_green = min_green
        self.max_green = max_green

    def prepare(self, sim: Simulator) -> None:
        super().prepare(sim)
        _set_green_limits(sim, self.min_green, self.max_green)

    def act(self, sim: Simulator) -> None:
        demand, leaving = movement_demand(sim, self.range_m)
        ids = sim.signalised_ids
        for group in signal_groups(sim):
            members = [ids[k] for k in group]
            lead = self._settled(sim, members)
            if lead is None:
                continue
            total = [0.0] * len(lead.stages)
            for iid in members:
                for s, p in enumerate(stage_pressures(sim, iid, demand, leaving)):
                    total[s] += p
            best = max(range(len(total)), key=lambda s: (total[s], s == lead.current_stage))
            if best != lead.current_stage:
                self._request(sim, members, best)


class ActuatedPolicy(Policy):
    def __init__(self, gap: float = 2.0, detector_m: float = 30.0,
                 call_m: float = APPROACH_RANGE_M, min_green: float | None = 10.0,
                 max_green: float | None = 60.0, period: float = 1.0):
        super().__init__()
        self.period = period
        self.gap = gap
        self.detector_m = detector_m
        self.call_m = call_m
        self.min_green = min_green
        self.max_green = max_green
        self._last_detect: dict[int, float] = {}

    def prepare(self, sim: Simulator) -> None:
        super().prepare(sim)
        _set_green_limits(sim, self.min_green, self.max_green)

    def act(self, sim: Simulator) -> None:
        demand, _ = movement_demand(sim, self.call_m)
        ids = sim.signalised_ids
        now = sim.time
        for gi, group in enumerate(signal_groups(sim)):
            members = [ids[k] for k in group]
            lead = self._settled(sim, members)
            if lead is None:
                self._last_detect[gi] = now  # a new green starts with its min green
                continue
            n = len(lead.stages)
            detected = False
            calls = [False] * n
            for iid in members:
                ctrl = sim.city.signal_controllers[iid]
                for (sid, turn, _), (queued, moving, nearest) in demand.get(iid, {}).items():
                    if not queued + moving:
                        continue
                    for s, stage in enumerate(ctrl.stages):
                        if stage.grants(sid, turn):
                            calls[s] = True
                            if s == lead.current_stage and nearest <= self.detector_m:
                                detected = True
            if detected:
                self._last_detect[gi] = now
            stage = lead.stages[lead.current_stage]
            if lead.time_in_interval < stage.min_green:
                continue
            if now - self._last_detect.get(gi, 0.0) < self.gap:
                continue
            # Gap out: next stage, in order, with vehicles waiting
            for step in range(1, n):
                s = (lead.current_stage + step) % n
                if calls[s]:
                    self._request(sim, members, s)
                    break


def _set_green_limits(sim: Simulator, min_green: float | None, max_green: float | None) -> None:
    for ctrl in sim.city.signal_controllers.values():
        floor = getattr(ctrl, "ped_min_green", None) or [0.0] * len(ctrl.stages)  # signal_realism
        for st, f in zip(ctrl.stages, floor):
            if min_green is not None:
                st.min_green = max(min_green, f)
            if max_green is not None:
                st.max_green = max_green


class PulseWebsterPolicy(Policy):
    """Pulse scheme (Rust engine): every `pulse_s` a central sets, for all
    nodes at once, new fixed greens per stage (Webster on the flows of the
    previous pulse, common cycle 60-120 s, greens in [min_green, max_green]).
    Stage order is fixed, the plan is not adjusted locally within a pulse,
    and a node adopts it at the end of its current cycle (Core.set_plan).
    The first pulse runs the network's own plan."""

    def __init__(self, pulse_s: float = 300.0, min_green: float = 5.0, max_green: float = 60.0):
        super().__init__()
        self.period = pulse_s
        self.min_green = min_green
        self.max_green = max_green
        self._since: tuple[float, dict] | None = None
        self.plans: list = []   # (time, greens) per pulse, for inspection

    def prepare(self, sim: Simulator) -> None:
        pass  # signals stay fixed-time: the policy only swaps the plan

    def act(self, sim: Simulator) -> None:
        if self._since is not None and sim.time > self._since[0]:
            flows = stage_lane_flows(sim, self._since)
            greens = webster_greens(flows, signal_groups(sim), min_green=self.min_green,
                                    common_cycle=True, max_green=self.max_green)
            for iid, g in zip(sim.signalised_ids, greens):
                sim.set_plan(iid, g, self.min_green, self.max_green)
            self.plans.append((sim.time, greens))
        self._since = arrivals_snapshot(sim)


POLICIES = {"actuated": ActuatedPolicy, "max_pressure": MaxPressurePolicy,
            "pulse_webster": PulseWebsterPolicy}


def advance(sim: Simulator, seconds: float) -> None:
    """Step `sim`, letting its policy act if it has one."""
    if getattr(sim, "is_rust", False):
        sim.advance(seconds)  # same policy loop, the core steps between decisions
        return
    policy = sim.__dict__.get("policy")
    if policy is None:
        sim.step(seconds)
    else:
        policy.run(sim, seconds)


# ---------------------------------------------------------------------------
# Fixed-time plans
# ---------------------------------------------------------------------------

def arrivals_snapshot(sim: Simulator) -> tuple[float, dict]:
    """(time, cumulative stop-line arrivals per approach), the `since` of
    stage_lane_flows for a window."""
    return sim.time, {k: a.arrivals for k, a in sim.metrics.approaches.items()}


def stage_lane_flows(sim: Simulator, since: tuple[float, dict] | None = None) -> list[list[float]]:
    """Per signalised intersection (sim.signalised_ids order), per stage: the
    critical lane flow (veh/h), i.e. the busiest lane among the approaches
    the stage serves, measured by stop-line arrivals since t=0 (or since
    `since`, an arrivals_snapshot: only the window after it)."""
    t0, base = since if since is not None else (0.0, {})
    hours = max(sim.time - t0, 1.0) / 3600.0
    out = []
    for iid in sim.signalised_ids:
        ctrl = sim.city.signal_controllers[iid]
        flows = []
        for stage in ctrl.stages:
            best = 0.0
            for sid in stage.streets:
                st = sim.metrics.approaches.get((iid, sid))
                if st is None:
                    continue
                best = max(best, (st.arrivals - base.get((iid, sid), 0)) / hours / _lanes_into(sim, sid, iid))
            flows.append(best)
        out.append(flows)
    return out


# Minimum common cycle of a Webster plan (s). A46 (owner, 13-12-2026): 40 s, was 60 s.
MIN_CYCLE_S = 40.0


def webster_greens(
    flows: list[list[float]], groups: list[list[int]],
    lost_per_stage: float = 6.0, min_green: float = 10.0,
    min_cycle: float = MIN_CYCLE_S, max_cycle: float = 120.0, common_cycle: bool = True,
    max_green: float | None = None, sat_flow: float = SAT_FLOW_LANE,
    stage_min_greens: list[list[float]] | None = None,
) -> list[list[float]]:
    """
    Webster's plan from stage_lane_flows (averaged over runs): cycle
    C = (1.5 L + 5) / (1 − Y), clamped to [min_cycle, max_cycle]; green
    time after lost time split by each stage's flow ratio y = q / s.
    `common_cycle`: every group runs the longest of their cycles (signals
    a block apart need the same cycle to keep any progression; this is what
    a network plan does), each with its own split. `max_green` caps every green. Members of a group get
    the same greens (they run as one). Returns greens per signalised index.
    `sat_flow`, `lost_per_stage` and `stage_min_greens` (per signalised index and
    stage, e.g. pedestrian minimum greens; the group's largest counts and the
    cycle grows to fit them): signal_realism.webster_params. Defaults: as before.
    """
    plans = []
    for group in groups:
        n = len(flows[group[0]])
        y = [max(flows[k][s] for k in group) / sat_flow for s in range(n)]
        Y = sum(y)
        L = lost_per_stage * n
        cycle = max_cycle if Y >= 0.95 else (1.5 * L + 5.0) / (1.0 - Y)
        floor = [min_green] * n
        if stage_min_greens is not None:
            for k in group:
                if len(stage_min_greens[k]) == n:
                    floor = [max(a, b) for a, b in zip(floor, stage_min_greens[k])]
            # the cycle that gives every stage its floor and the others Webster's
            # degree of saturation (C = L + sum max(floor, y C / x_w), fixed point)
            if 0 < Y < 0.95:
                x_w = Y * cycle / (cycle - L)
                for _ in range(50):
                    new_c = L + sum(max(f, yi * cycle / x_w) for f, yi in zip(floor, y))
                    if abs(new_c - cycle) < 1e-6:
                        break
                    cycle = new_c
            cycle = max(cycle, sum(floor) + L)
        plans.append((group, y, L, min(max_cycle, max(min_cycle, cycle)), floor))
    shared = max((p[3] for p in plans), default=min_cycle)
    greens: list[list[float]] = [[] for _ in flows]
    for group, y, L, cycle, floor in plans:
        n = len(y)
        effective = max((shared if common_cycle else cycle) - L, sum(floor))
        Y = sum(y)
        if stage_min_greens is not None:
            g = _split_with_floors(effective, y, floor)
        elif Y > 0:
            g = [max(min_green, effective * yi / Y) for yi in y]
            g = [gi * effective / sum(g) for gi in g]  # min greens keep the cycle
        else:
            g = [effective / n] * n
        if max_green is not None:
            g = [min(max_green, x) for x in g]
        for k in group:
            greens[k] = g
    return greens


def _split_with_floors(effective: float, y: list[float], floor: list[float]) -> list[float]:
    """`effective` green split in proportion to y, no stage below its floor (the
    floored stages take their floor, the rest share what is left by y)."""
    n = len(y)
    fixed: dict[int, float] = {}
    while True:
        free = [s for s in range(n) if s not in fixed]
        left = effective - sum(fixed.values())
        ys = sum(y[s] for s in free)
        g = {s: (left * y[s] / ys if ys > 0 else left / len(free)) for s in free}
        low = [s for s in free if g[s] < floor[s]]
        if not low or len(free) == len(low):
            for s in low:
                g[s] = floor[s]
            g.update(fixed)
            return [g[s] for s in range(n)]
        for s in low:
            fixed[s] = floor[s]


def apply_fixed_greens(sim: Simulator, greens: list[list[float]]) -> None:
    for iid, g in zip(sim.signalised_ids, greens):
        ctrl = sim.city.signal_controllers[iid]
        if len(g) == len(ctrl.stages):
            ctrl.fixed_green = list(g)
        ctrl.current_stage = 0
        ctrl.interval = Interval.GREEN
        ctrl.time_in_interval = 0.0
        ctrl.target_stage = None


# ---------------------------------------------------------------------------
# What an agent sees and is rewarded on, per group
# ---------------------------------------------------------------------------

FEATURES = 4 * MAX_STAGES + MAX_STAGES + 3


def group_observations(sim: Simulator) -> list[dict]:
    """
    Per group: `features` (fixed length FEATURES, roughly in [0, 1]):
      per stage (padded to MAX_STAGES): queued, moving towards the line,
      vehicles on its exit streets (all /20), and its max-pressure weight /10;
      current stage one-hot; in transition; green time / 60; min green done.
    `n_stages`, `stage` (current), `delay_s` (vehicle-seconds of delay on its
    approaches since the previous call: minus it is the local reward).
    """
    demand, leaving = movement_demand(sim)
    ids = sim.signalised_ids
    ctrls = sim.city.signal_controllers
    last = sim.__dict__.setdefault("_group_delay", {})
    delay_by_iid: dict[str, float] = defaultdict(float)
    for (iid, _), st in sim.metrics.approaches.items():
        delay_by_iid[iid] += st.delay_s
    out = []
    for gi, group in enumerate(signal_groups(sim)):
        members = [ids[k] for k in group]
        lead = ctrls[members[0]]
        n = len(lead.stages)
        queued = [0.0] * MAX_STAGES
        moving = [0.0] * MAX_STAGES
        exits = [0.0] * MAX_STAGES
        press = [0.0] * MAX_STAGES
        for iid in members:
            ctrl = ctrls[iid]
            for (sid, turn, to), (q, m, _) in demand.get(iid, {}).items():
                for s, stage in enumerate(ctrl.stages[:MAX_STAGES]):
                    if stage.grants(sid, turn):
                        queued[s] += q
                        moving[s] += m
            for s, stage in enumerate(ctrl.stages[:MAX_STAGES]):
                exits[s] += sum(leaving.get((iid, to), 0) for to in _exits_of(sim, iid, stage))
            for s, p in enumerate(stage_pressures(sim, iid, demand, leaving)[:MAX_STAGES]):
                press[s] += p
        onehot = [0.0] * MAX_STAGES
        onehot[min(lead.current_stage, MAX_STAGES - 1)] = 1.0
        green = lead.interval is Interval.GREEN
        t = lead.time_in_interval if green else 0.0
        min_done = green and t >= lead.stages[lead.current_stage].min_green
        feats = (
            [x / 20 for x in queued] + [x / 20 for x in moving] + [x / 20 for x in exits]
            + [x / 10 for x in press] + onehot
            + [0.0 if green else 1.0, min(t, 120.0) / 60.0, 1.0 if min_done else 0.0]
        )
        cum = sum(delay_by_iid[i] for i in members)
        out.append({
            "features": feats,
            "n_stages": n,
            "stage": lead.current_stage,
            "delay_s": cum - last.get(gi, 0.0),
        })
        last[gi] = cum
    return out


def _exits_of(sim: Simulator, iid: str, stage) -> set[str]:
    """Streets leaving `iid` that the stage's movements can lead to."""
    cache = sim.__dict__.setdefault("_stage_exits", {})
    key = (iid, stage.name)
    if key not in cache:
        city = sim.city
        outs = [city.streets[sid] for sid in city.intersections[iid].street_ids
                if sid in city.streets and city.streets[sid].direction_from(iid) is not None]
        exits = set()
        for frm in stage.streets:
            src = city.streets.get(frm)
            if src is None:
                continue
            for to in outs:
                if to.id != frm and stage.grants(frm, sim._movement(iid, src, to).turn_name):
                    exits.add(to.id)
        cache[key] = exits
    return cache[key]
