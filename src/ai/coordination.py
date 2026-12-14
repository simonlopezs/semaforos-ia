"""
Coordination between neighbouring signals (A52, docs/coordinacion-desfases.md).

The network of E2 changes each stage's green of each node on its own. This
module adds the two levers of a network plan:

  * a COMMON CYCLE C per coordination group (nodes close to each other), and
  * an OFFSET phi per controller: the clock time (mod C) at which its stage 0
    starts, on the simulation clock.

    co = Coordination(sim, env)                 # groups, from the network
    greens = co.step(greens, d_cycle, d_phase)  # one pulse; deltas in seconds
                                                # (zeros: the plan is not touched)

How it is applied (the simplest safe transition):
  * C: the greens of each member are rescaled to `C - lost time` (min / max
    green kept) and queued with `Core.set_plan`: they enter at the end of the
    cycle in progress, like any plan (A5).
  * phi: `Core.set_sync(controller, C, phi, lo, hi)` (core/src/signal.rs).
    Every time stage 0 starts the core compares the start it expects for the
    NEXT cycle with the nearest target `phi + k * C` and lengthens or shortens
    that stage-0 green by the error, never beyond [lo, hi] (lo = max(min green,
    g0 - MAX_SHIFT_S), hi = g0 + MAX_SHIFT_S). Yellow and all-red are never
    touched and no green is cut. A large change takes several cycles; it is a
    closed loop, so after it settles the shift is 0.
  * Nothing is installed on a controller until some action touches it, so a
    zero action reproduces the base plan exactly.

Groups: connected components of the signalised nodes joined by a path of at
most `max_dist_m` metres along the streets (through unsignalised nodes), the
cycle of a group is the common cycle of its members. Members of the same
Webster group (`SignalController.group`, the two carriageways of a boulevard)
are one unit for the green-wave rule.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

MAX_SHIFT_S = 10.0       # largest change of a stage-0 green per cycle by the offset loop
PROGRESSION_KMH = 35.0   # speed of the green-wave rule


# ---------------------------------------------------------------------------
# Structure of the network
# ---------------------------------------------------------------------------

@dataclass
class Structure:
    ctrl_ids: list            # intersection id per controller index
    xy: np.ndarray            # [n, 2] metres
    unit: np.ndarray          # [n] int: Webster group (members run as one)
    group: np.ndarray         # [n] int: coordination group (-1: alone)
    links: list               # [(i, j, metres)] i < j, controllers connected within max_dist
    n_stages: list
    lost: np.ndarray          # [n] yellow + all red per cycle (n_stages * (Y + AR))
    arterial_stage: dict      # {axis index 0|1: [n] int stage index}
    axes: np.ndarray          # [2] radians: dominant axis and its perpendicular

    @property
    def n_groups(self) -> int:
        return int(self.group.max()) + 1 if len(self.group) else 0


def _street_bearing_into(city, street, iid: str) -> float | None:
    """Direction (radians, mod pi) in which the traffic of `street` arrives at `iid`."""
    pts = street.nodes
    if len(pts) < 2:
        return None
    if street.end_intersection_id == iid:
        a, b = pts[-2], pts[-1]
    elif street.start_intersection_id == iid:
        a, b = pts[1], pts[0]
    else:
        return None
    return math.atan2(b.y - a.y, b.x - a.x) % math.pi


def build_structure(sim, max_dist_m: float = 400.0) -> Structure:
    from src.simulation.control import signal_groups
    city = sim.city
    ids = list(sim.signalised_ids)
    n = len(ids)
    index = {iid: k for k, iid in enumerate(ids)}
    xy = np.array([[city.intersections[i].position.x, city.intersections[i].position.y] for i in ids])
    ctrls = [city.signal_controllers[i] for i in ids]
    unit = np.zeros(n, int)
    for u, members in enumerate(signal_groups(sim)):
        for k in members:
            unit[k] = u
    # adjacency of intersections through streets
    adj: dict[str, list] = {}
    for st in city.streets.values():
        a, b, L = st.start_intersection_id, st.end_intersection_id, st.length
        if a and b:
            adj.setdefault(a, []).append((b, L))
            adj.setdefault(b, []).append((a, L))
    links: dict[tuple, float] = {}
    for iid, i in index.items():
        dist = {iid: 0.0}
        heap = [(0.0, iid)]
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist.get(u, 1e18):
                continue
            if u != iid and u in index:
                j = index[u]
                key = (min(i, j), max(i, j))
                links[key] = min(links.get(key, 1e18), d)
                continue          # do not go through another signal
            for v, L in adj.get(u, []):
                nd = d + L
                if nd <= max_dist_m and nd < dist.get(v, 1e18):
                    dist[v] = nd
                    heapq.heappush(heap, (nd, v))
    # groups: components (units stay together)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    first_of_unit: dict[int, int] = {}
    for k in range(n):
        u = int(unit[k])
        if u in first_of_unit:
            parent[find(k)] = find(first_of_unit[u])
        else:
            first_of_unit[u] = k
    for (i, j) in links:
        parent[find(i)] = find(j)
    roots: dict[int, int] = {}
    group = np.full(n, -1, int)
    size: dict[int, int] = {}
    for k in range(n):
        size[find(k)] = size.get(find(k), 0) + 1
    for k in range(n):
        r = find(k)
        if size[r] < 2 or len(ctrls[k].stages) < 2:
            continue
        group[k] = roots.setdefault(r, len(roots))
    # dominant axis: length-weighted histogram of the link bearings (mod pi, 10 degree bins)
    hist = np.zeros(18)
    for (i, j), d in links.items():
        ang = math.atan2(xy[j, 1] - xy[i, 1], xy[j, 0] - xy[i, 0]) % math.pi
        hist[int(ang / math.pi * 18) % 18] += d
    b = int(np.argmax(hist)) if hist.sum() > 0 else 0
    a0 = (b + 0.5) * math.pi / 18
    axes = np.array([a0, (a0 + math.pi / 2) % math.pi])
    # arterial stage per axis: the stage whose approaches align best with it
    art = {0: [], 1: []}
    for k, (iid, c) in enumerate(zip(ids, ctrls)):
        for ax in (0, 1):
            score = []
            for st in c.stages:
                s = 0.0
                for sid in st.streets:
                    street = city.streets.get(sid)
                    brg = _street_bearing_into(city, street, iid) if street else None
                    if brg is not None:
                        s += abs(math.cos(brg - axes[ax]))
                score.append(s)
            art[ax].append(int(np.argmax(score)) if score else 0)
    lost = np.array([len(c.stages) * (c.yellow + c.all_red) for c in ctrls], float)
    return Structure(ids, xy, unit, group, [(i, j, d) for (i, j), d in sorted(links.items())],
                     [len(c.stages) for c in ctrls], lost, art, axes)


# ---------------------------------------------------------------------------
# Greens for a cycle
# ---------------------------------------------------------------------------

def fit_greens(greens, total: float, lo: float, hi: float) -> list[float]:
    """Greens proportional to `greens` that add up to `total`, each in [lo, hi]
    (as close as the bounds allow)."""
    g = np.maximum(np.asarray(greens, float), 1e-6)
    n = len(g)
    lo = np.broadcast_to(np.asarray(lo, float), (n,))    # a number or a floor per stage (pedestrian minimum greens)
    hi = np.broadcast_to(np.asarray(hi, float), (n,))
    total = min(max(total, float(lo.sum())), float(hi.sum()))
    free = np.ones(n, bool)
    out = np.zeros(n)
    left = total
    for _ in range(n + 1):
        s = left / g[free].sum()
        cand = g * s
        bad_lo, bad_hi = free & (cand < lo), free & (cand > hi)
        if not (bad_lo.any() or bad_hi.any()):
            out[free] = cand[free]
            break
        # fix the worst violators at their bound, redo the rest
        fix = bad_lo if bad_lo.sum() >= bad_hi.sum() else bad_hi
        out[fix] = (lo if fix is bad_lo else hi)[fix]
        left -= out[fix].sum()
        free &= ~fix
        if not free.any():
            break
    return [float(x) for x in out]


def controller_cycle(greens, lost: float) -> float:
    return float(sum(greens)) + float(lost)


# ---------------------------------------------------------------------------
# State and actions
# ---------------------------------------------------------------------------

class Coordination:
    """Cycle and offset state of a running episode (one per simulator)."""

    def __init__(self, sim, env=None, structure: Structure | None = None):
        self.sim = sim
        self.core = sim.core
        self.env = env
        self.s = structure or build_structure(sim, getattr(env, "coord_max_dist_m", 400.0))
        self.min_green = getattr(env, "min_green_s", 5.0)
        self.max_green = getattr(env, "max_green_s", 60.0)
        self.c_min = getattr(env, "cycle_min_s", 40.0)
        self.c_max = getattr(env, "cycle_max_s", 120.0)
        n = len(self.s.ctrl_ids)
        # per-stage floor: the minimum green and, with signal_realism.ped_min_green, the pedestrian floor
        # (A57: the common cycle C must hold the floors, else Core.set_plan stretches the cycle above C)
        self.floor = []
        for iid, ns in zip(self.s.ctrl_ids, self.s.n_stages):
            ped = list(getattr(sim.city.signal_controllers[iid], "ped_min_green", []) or [])
            ped = ped if len(ped) == ns else [0.0] * ns
            self.floor.append(np.maximum(self.min_green, np.asarray(ped, float)))
        self.cycle = np.zeros(self.s.n_groups)       # group cycle C (s)
        self.phase = np.full(n, np.nan)              # target phase (s on the clock mod C)
        self.touched = np.zeros(self.s.n_groups, bool)
        self.sync_on = np.zeros(n, bool)
        self.reset_from_core()

    # ---- state read from the core
    def reset_from_core(self) -> None:
        greens = [pend if pend else fixed for fixed, pend, *_ in self.core.signal_plans()]
        st = self.core.sync_state()
        for g in range(self.s.n_groups):
            m = np.nonzero(self.s.group == g)[0]
            cyc = [controller_cycle(greens[k], self.s.lost[k]) for k in m]
            self.cycle[g] = float(np.median(cyc))
        for k in range(len(self.s.ctrl_ids)):
            g = self.s.group[k]
            if g < 0:
                continue
            last = st[k][0]
            c_k = controller_cycle(greens[k], self.s.lost[k])
            self.phase[k] = (last % c_k) if not math.isnan(last) else 0.0

    def cycle_of(self, k: int) -> float:
        return float(self.cycle[self.s.group[k]])

    # ---- limits of a group's cycle
    def group_limits(self, g: int) -> tuple[float, float]:
        m = np.nonzero(self.s.group == g)[0]
        lo = max(self.c_min, max(self.s.lost[k] + float(self.floor[k].sum()) for k in m))
        hi = min(self.c_max, min(self.s.lost[k] + self.max_green * self.s.n_stages[k] for k in m))
        return lo, max(lo, hi)

    # ---- one pulse
    def step(self, greens, d_cycle=None, d_phase=None) -> list[list[float]]:
        """New greens (the caller pushes them with `Core.set_plan`) after
        applying `d_cycle[g]` (s) to each group's C and `d_phase[k]` (s) to each
        controller's phi. Installs the offset loop on the touched controllers."""
        s = self.s
        new = [list(g) for g in greens]
        d_cycle = np.zeros(s.n_groups) if d_cycle is None else np.asarray(d_cycle, float)
        d_phase = np.zeros(len(s.ctrl_ids)) if d_phase is None else np.asarray(d_phase, float)
        for g in range(s.n_groups):
            m = np.nonzero(s.group == g)[0]
            moved = d_cycle[g] != 0 or bool(np.any(d_phase[m] != 0))
            if d_cycle[g] != 0:
                lo, hi = self.group_limits(g)
                self.cycle[g] = min(hi, max(lo, self.cycle[g] + d_cycle[g]))
            if moved:
                self.touched[g] = True
            if not self.touched[g]:
                continue
            for k in m:
                self.phase[k] = (self.phase[k] + d_phase[k]) % self.cycle[g]
                total = self.cycle[g] - s.lost[k]
                if abs(sum(new[k]) - total) > 1e-6:
                    new[k] = fit_greens(new[k], total, self.floor[k], self.max_green)
        self._install(new)
        return new

    def _install(self, greens) -> None:
        s = self.s
        for k in range(len(s.ctrl_ids)):
            g = s.group[k]
            if g < 0 or not self.touched[g]:
                continue
            g0 = greens[k][0]
            lo = max(float(self.floor[k][0]), g0 - MAX_SHIFT_S)
            hi = min(self.max_green, g0 + MAX_SHIFT_S)
            self.core.set_sync(k, float(self.cycle[g]), float(self.phase[k]), float(lo), float(max(lo, hi)))
            self.sync_on[k] = True

    # ---- absolute targets (baselines, optimiser)
    def apply_targets(self, greens, cycle=None, phase=None, push=True) -> list[list[float]]:
        """Set C of every group (`cycle[g]`, None = keep) and phi of every
        controller (`phase[k]`, nan = keep), mark every group as touched."""
        s = self.s
        if cycle is not None:
            for g in range(s.n_groups):
                lo, hi = self.group_limits(g)
                self.cycle[g] = min(hi, max(lo, float(cycle[g])))
        if phase is not None:
            for k in range(len(s.ctrl_ids)):
                if s.group[k] >= 0 and not math.isnan(phase[k]):
                    self.phase[k] = float(phase[k]) % self.cycle[s.group[k]]
        self.touched[:] = True
        new = [list(g) for g in greens]
        for k in range(len(new)):
            g = s.group[k]
            if g < 0:
                continue
            total = self.cycle[g] - s.lost[k]
            if abs(sum(new[k]) - total) > 1e-6:
                new[k] = fit_greens(new[k], total, self.floor[k], self.max_green)
        if push:
            for k, g in enumerate(new):
                if len(g) >= 2:
                    self.core.set_plan(k, [float(x) for x in g], self.min_green, self.max_green)
        self._install(new)
        return new


# ---------------------------------------------------------------------------
# Green wave rule
# ---------------------------------------------------------------------------

def green_wave_phase(struct: Structure, greens, cycle, axis: int = 0, sign: int = 1,
                     speed_kmh: float = PROGRESSION_KMH) -> np.ndarray:
    """Offsets phi [n] (nan outside groups) that start the arterial stage of each
    controller when a platoon released at the start of the green of the first
    signal (along `sign` * axis) arrives: t_i = projection / speed. The origin
    of each group is its first signal along the axis (t = 0)."""
    v = speed_kmh / 3.6
    ang = struct.axes[axis]
    u = np.array([math.cos(ang), math.sin(ang)]) * sign
    out = np.full(len(struct.ctrl_ids), np.nan)
    for g in range(struct.n_groups):
        m = np.nonzero(struct.group == g)[0]
        C = float(cycle[g])
        proj = struct.xy[m] @ u
        t = (proj - proj.min()) / v
        for k, tk in zip(m, t):
            a = struct.arterial_stage[axis][k]
            pre = float(sum(greens[k][:a])) + a * (struct.lost[k] / struct.n_stages[k])
            out[k] = (tk - pre) % C
    # members of one Webster unit take the unit's mean phase (they run as one)
    for u_id in np.unique(struct.unit):
        m = np.nonzero((struct.unit == u_id) & ~np.isnan(out))[0]
        if len(m) > 1:
            ref = out[m[0]]
            out[m] = ref
    return out
