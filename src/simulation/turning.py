"""
Turning matrix by lane with intention, and a mini simulator that predicts
the next pulse (docs/supuestos-modelo.md, «Matriz de virajes y escenarios
paralelos»; study in docs/investigacion/06-matriz-virajes-mini-simulador.md).

Inputs are what Core exposes (core/src/probe.rs): cumulative counters
(`probe_counters`), the queue by lane (`lane_intent`) and the occupation
by dir (`dir_stats`), plus the static network from fast_export.

    topo = Topology.from_sim(sim)                 # RustSim
    tm = TurningMatrix(topo, half_life_s=600)
    tm.update(delta_counters, seconds)            # each pulse
    stock = estimate_stock(topo, sim.lane_intent(BINS), tm.lane_share())
    mini = MiniSim(topo, MiniParams(...))
    out = mini.run(state_from_sim(sim, topo, tm, rates), plans, horizon_s=180)

Nothing here reads a vehicle's real next movement except where it says
"oracle" (to measure the error of the estimate).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.simulation.fast_export import export_network

# lane_intent distance bins (upper edges, m from the stop line)
BINS = (10.0, 25.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0, 500.0)
BIN_MID = np.array([5.0, 17.5, 37.5, 62.5, 87.5, 125.0, 175.0, 250.0, 400.0, 700.0])
SAT_FLOW_LANE = 1646.0 / 3600.0   # veh/s per lane with the vehicle mix (measured)


# --------------------------------------------------------------------------
# network
# --------------------------------------------------------------------------

@dataclass
class Topology:
    """Static arrays of the exported network that the matrix and the mini
    simulator need. Index conventions: fast_export."""
    n_dirs: int
    n_lanes: int
    n_mv: int
    n_ctrl: int
    lane_dir: np.ndarray
    lane_mask: np.ndarray
    dir_lanes: np.ndarray
    dir_len: np.ndarray
    dir_vmax: np.ndarray
    dir_exit: np.ndarray
    dir_entry: np.ndarray
    dir_storage: np.ndarray       # lanes × room between upstream box and stop line
    mv_node: np.ndarray
    mv_from: np.ndarray
    mv_to: np.ndarray
    mv_turn: np.ndarray
    mv_ctrl: np.ndarray
    mv_grant: np.ndarray
    ctrl_node: np.ndarray
    ctrl_yellow: np.ndarray
    ctrl_all_red: np.ndarray
    # (lane, movement) pairs a lane allows: lm_lane[k], lm_mv[k]
    lm_lane: np.ndarray = field(default=None)
    lm_mv: np.ndarray = field(default=None)
    lane_ncand: np.ndarray = field(default=None)

    @classmethod
    def from_export(cls, e: dict) -> Topology:
        L, D, M, N, S, C = (e[k] for k in ("lanes", "dirs", "movements", "nodes", "streets",
                                           "controllers"))
        dir_street = np.array(D["street"])
        stop = np.array(N["stop_line"])
        exit_ = np.array(D["exit_node"])
        entry = np.array(D["entry_node"])
        length = np.array(S["length"])[dir_street]
        line = length - np.where(exit_ >= 0, stop[np.maximum(exit_, 0)], 0.0)
        up = np.where(entry >= 0, stop[np.maximum(entry, 0)], 0.0)
        lanes = np.array(D["lanes"])
        t = cls(
            n_dirs=len(dir_street), n_lanes=len(L["dir"]), n_mv=len(M["node"]),
            n_ctrl=len(C["node"]),
            lane_dir=np.array(L["dir"]), lane_mask=np.array(L["turn_mask"]),
            dir_lanes=lanes, dir_len=length, dir_vmax=np.array(S["vmax"])[dir_street],
            dir_exit=exit_, dir_entry=entry,
            dir_storage=np.maximum(line - up, 0.0) * lanes,
            mv_node=np.array(M["node"]), mv_from=np.array(M["from_dir"]),
            mv_to=np.array(M["to_dir"]), mv_turn=np.array(M["turn"]),
            mv_ctrl=np.array(M["ctrl"]), mv_grant=np.array(M["grant"], dtype=np.int64),
            ctrl_node=np.array(C["node"]), ctrl_yellow=np.array(C["yellow"]),
            ctrl_all_red=np.array(C["all_red"]),
        )
        by_dir: dict[int, list[int]] = {}
        for m, d in enumerate(t.mv_from):
            by_dir.setdefault(int(d), []).append(m)
        lm_l, lm_m, ncand = [], [], np.zeros(t.n_lanes, int)
        for lane in range(t.n_lanes):
            for m in by_dir.get(int(t.lane_dir[lane]), []):
                if (t.lane_mask[lane] >> t.mv_turn[m]) & 1:
                    lm_l.append(lane)
                    lm_m.append(m)
                    ncand[lane] += 1
        t.lm_lane, t.lm_mv, t.lane_ncand = np.array(lm_l), np.array(lm_m), ncand
        t._lm_index = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(lm_l, lm_m))}
        return t

    @classmethod
    def from_sim(cls, sim) -> Topology:
        return cls.from_export(export_network(sim._shell))

    def lm_index(self, lane: int, mv: int) -> int:
        return self._lm_index.get((lane, mv), -1)


def counter_delta(a: dict, b: dict) -> dict:
    """b − a for two probe_counters() dicts; crossed by lane as a dict."""
    out = {k: np.asarray(b[k], float) - np.asarray(a[k], float)
           for k in ("crossed", "chosen", "entered", "spawned", "left")}
    ka = dict(zip(zip(a["crossed_lane_lane"], a["crossed_lane_mv"]), a["crossed_lane_n"]))
    out["crossed_lane"] = {k: n - ka.get(k, 0)
                           for k, n in zip(zip(b["crossed_lane_lane"], b["crossed_lane_mv"]),
                                           b["crossed_lane_n"]) if n - ka.get(k, 0)}
    return out


# --------------------------------------------------------------------------
# turning matrix: fast + slow memory
# --------------------------------------------------------------------------

class TurningMatrix:
    """Shares by lane (over the movements it allows) and by approach (dir,
    over its movements). Fast memory: EMA of counts with half-life
    `half_life_s`; slow memory: all counts seen (plus `prior`, the slow
    memory of earlier days). Mixed by how much the fast one has seen:
    w = n_fast / (n_fast + k0)."""

    def __init__(self, topo: Topology, half_life_s: float = 600.0, k0: float = 30.0,
                 prior: TurningMatrix | None = None):
        self.topo, self.half_life_s, self.k0 = topo, half_life_s, k0
        n_lm, n_mv = len(topo.lm_lane), topo.n_mv
        self.fast_lm, self.slow_lm = np.zeros(n_lm), np.zeros(n_lm)
        self.fast_mv, self.slow_mv = np.zeros(n_mv), np.zeros(n_mv)
        if prior is not None:
            self.slow_lm += prior.slow_lm
            self.slow_mv += prior.slow_mv

    def update(self, lm_counts: np.ndarray, mv_counts: np.ndarray, seconds: float) -> None:
        decay = 0.5 ** (seconds / self.half_life_s)
        self.fast_lm = self.fast_lm * decay + lm_counts
        self.fast_mv = self.fast_mv * decay + mv_counts
        self.slow_lm += lm_counts
        self.slow_mv += mv_counts

    def lm_counts_from(self, crossed_lane: dict) -> np.ndarray:
        c = np.zeros(len(self.topo.lm_lane))
        for (lane, m), n in crossed_lane.items():
            k = self.topo.lm_index(int(lane), int(m))
            if k >= 0:
                c[k] += n
        return c

    @staticmethod
    def _shares(counts, groups, n_groups, k0, fast=None):
        """counts normalised within groups; uniform where a group saw nothing."""
        def norm(c):
            tot = np.bincount(groups, c, minlength=n_groups)
            size = np.bincount(groups, minlength=n_groups).astype(float)
            g = tot[groups]
            return np.where(g > 0, c / np.where(g > 0, g, 1.0), 1.0 / np.maximum(size[groups], 1)), tot
        if fast is None:
            return norm(counts)[0]
        slow_s, _ = norm(counts)
        fast_s, nf = norm(fast)
        w = (nf / (nf + k0))[groups]
        return w * fast_s + (1 - w) * slow_s

    def lane_share(self, which: str = "mixed") -> np.ndarray:
        """Per (lane, movement) pair (Topology.lm_*): share within the lane."""
        t = self.topo
        if which == "slow":
            return self._shares(self.slow_lm, t.lm_lane, t.n_lanes, self.k0)
        if which == "fast":
            return self._shares(self.fast_lm, t.lm_lane, t.n_lanes, self.k0)
        return self._shares(self.slow_lm, t.lm_lane, t.n_lanes, self.k0, self.fast_lm)

    def dir_share(self, which: str = "mixed") -> np.ndarray:
        """Per movement: share within its approach (from dir)."""
        t = self.topo
        if which == "slow":
            return self._shares(self.slow_mv, t.mv_from, t.n_dirs, self.k0)
        if which == "fast":
            return self._shares(self.fast_mv, t.mv_from, t.n_dirs, self.k0)
        return self._shares(self.slow_mv, t.mv_from, t.n_dirs, self.k0, self.fast_mv)


# --------------------------------------------------------------------------
# intention in the queue
# --------------------------------------------------------------------------

def estimate_stock(topo: Topology, intent: dict, lane_share: np.ndarray, oracle: bool = False):
    """Vehicles waiting or driving toward the line, by movement, distance bin
    and stopped/moving: arrays [n_mv, n_bins, 2] of vehicles and metres.

    Not oracle: only what a lane camera sees (vehicles per lane, bin,
    stopped). A lane allowing one movement gives it for certain; a shared
    lane is split by its lane share. Oracle: the vehicles' real next movement."""
    nb = len(BIN_MID)
    veh = np.zeros((topo.n_mv, nb, 2))
    met = np.zeros((topo.n_mv, nb, 2))
    lane = np.asarray(intent["lane"], int)
    mv = np.asarray(intent["movement"], int)
    b = np.asarray(intent["bin"], int)
    st = np.asarray(intent["stopped"], int)
    n = np.asarray(intent["vehicles"], float)
    mt = np.asarray(intent["metres"], float)
    if oracle:
        ok = mv >= 0
        np.add.at(veh, (mv[ok], b[ok], st[ok]), n[ok])
        np.add.at(met, (mv[ok], b[ok], st[ok]), mt[ok])
        return veh, met
    # per lane, bin, stopped totals (movement unknown)
    per = {}
    for la, bb, ss, nn, mm in zip(lane, b, st, n, mt):
        k = (int(la), int(bb), int(ss))
        a = per.setdefault(k, [0.0, 0.0])
        a[0] += nn
        a[1] += mm
    # lane → (movements, shares)
    order = np.argsort(topo.lm_lane, kind="stable")
    starts = np.searchsorted(topo.lm_lane[order], np.arange(topo.n_lanes + 1))
    for (la, bb, ss), (nn, mm) in per.items():
        ks = order[starts[la]:starts[la + 1]]
        if len(ks) == 0:
            continue
        sh = lane_share[ks]
        sh = sh / sh.sum() if sh.sum() > 0 else np.full(len(ks), 1 / len(ks))
        veh[topo.lm_mv[ks], bb, ss] += nn * sh
        met[topo.lm_mv[ks], bb, ss] += mm * sh
    return veh, met


def intention_shares(topo: Topology, crossed_mv: np.ndarray, stock_start: np.ndarray,
                     stock_end: np.ndarray) -> np.ndarray:
    """Arrivals per movement over a window by flow conservation: crossed +
    change of the stock waiting/driving toward the line (never negative)."""
    return np.maximum(crossed_mv + stock_end - stock_start, 0.0)


# --------------------------------------------------------------------------
# signal timeline (fixed plans, pending plan at the start of stage 0)
# --------------------------------------------------------------------------

def green_timeline(stage: int, interval: int, t_in: float, greens: list[float],
                   pending: list[float] | None, yellow: float, all_red: float,
                   horizon_s: int, plans_at: dict[int, list[float]] | None = None,
                   lost_s: float = 2.0, yellow_used_s: float = 2.0, sub: int = 5) -> np.ndarray:
    """[horizon_s, n_stages] effective green (fraction of each second) for
    one controller in fixed mode: green from `lost_s` after it starts, plus
    the first `yellow_used_s` of the yellow. `plans_at`: {second: greens}
    plans set (Core.set_plan) at that second; like the core, a plan enters
    when stage 0 starts again (at once with a single stage)."""
    n = len(greens)
    out = np.zeros((horizon_s, max(n, 1)))
    greens = list(greens)
    pending = None if pending is None else list(pending)
    dt = 1.0 / sub
    tin = t_in
    for s in range(horizon_s):
        if plans_at and s in plans_at:
            if n >= 2:
                pending = list(plans_at[s])
            else:
                greens = list(plans_at[s])
        for _ in range(sub):
            if (interval == 0 and tin >= lost_s) or (interval == 1 and tin < yellow_used_s):
                out[s, stage] += dt
            if n < 2:
                continue
            tin += dt
            while True:   # Controller.step, fixed mode
                if interval == 0:
                    if tin < greens[stage] - 1e-9:
                        break
                    tin -= greens[stage]
                    interval = 1
                elif interval == 1:
                    if tin < yellow - 1e-9:
                        break
                    tin -= yellow
                    interval = 2
                else:
                    if tin < all_red - 1e-9:
                        break
                    tin -= all_red
                    stage = (stage + 1) % n
                    if stage == 0 and pending is not None:
                        greens, pending = pending, None
                    interval = 0
    return out


def movement_green(topo: Topology, signal_state, signal_plans, horizon_s: int,
                   plans_at: dict[int, dict[int, list[float]]] | None = None) -> np.ndarray:
    """[horizon_s, n_mv] effective green of each movement (1 where it has no
    signal). `signal_state` / `signal_plans`: Core.signal_state() /
    Core.signal_plans(); `plans_at`: {second: {controller: greens}}."""
    g = np.ones((horizon_s, topo.n_mv))
    per_ctrl = {}
    for c, ((stage, iv, tin, *_), (greens, pending, yel, ar)) in enumerate(zip(signal_state, signal_plans)):
        pa = None
        if plans_at:
            pa = {s: p[c] for s, p in plans_at.items() if c in p}
        per_ctrl[c] = green_timeline(stage, iv, tin, greens, pending, yel, ar, horizon_s, pa)
    sig = np.nonzero(topo.mv_ctrl >= 0)[0]
    for m in sig:
        tl = per_ctrl[int(topo.mv_ctrl[m])]
        bits = np.array([(int(topo.mv_grant[m]) >> k) & 1 for k in range(tl.shape[1])], float)
        g[:, m] = tl @ bits
    return g


# --------------------------------------------------------------------------
# mini simulator
# --------------------------------------------------------------------------

@dataclass
class MiniParams:
    cap: np.ndarray               # veh/s per movement with effective green
    src: np.ndarray               # veh/s appearing on each dir (demand)
    sink: np.ndarray              # share of the vehicles entering a dir whose trip ends on it
    speed_factor: float = 0.7     # travel at speed_factor × vmax
    fp_stopped: float = 6.5       # m per stopped vehicle (default; the state's own if any)
    fp_moving: float = 12.0       # m per moving vehicle (default)
    spill_theta: float = 0.9      # queue ≥ theta × room of a lane: spillback
    beta: float = 0.0             # reaction to congestion (0: none)
    reactive: float = 1.0         # share of drivers that react


@dataclass
class MiniState:
    """What the mini simulator starts from (state_from_sim)."""
    q0: np.ndarray                # [n_mv] stopped vehicles toward each movement
    arr0: np.ndarray              # [T, n_mv] moving vehicles reaching the line at second t
    loose0: np.ndarray            # [n_dirs] vehicles on the dir with no movement (trip ends there)
    n_stop: np.ndarray            # [n_dirs] observed
    n_move: np.ndarray
    occ_stop: np.ndarray          # [n_dirs] observed metres
    occ_move: np.ndarray
    share: np.ndarray             # [n_mv] approach shares (sum to 1 per dir)
    signal_state: list
    signal_plans: list


def state_from_sim(sim, topo: Topology, tm: TurningMatrix, params: MiniParams,
                   oracle: bool = False, horizon_s: int = 600, intent: dict | None = None,
                   ds: dict | None = None) -> MiniState:
    intent = sim.lane_intent(BINS) if intent is None else intent
    ds = sim.dir_stats() if ds is None else ds
    return state_from_snapshot(topo, tm, params, intent, ds, sim.core.signal_state(),
                               sim.core.signal_plans(), oracle, horizon_s)


def state_from_snapshot(topo, tm, params, intent, ds, signal_state, signal_plans,
                        oracle=False, horizon_s=600) -> MiniState:
    veh, _ = estimate_stock(topo, intent, tm.lane_share(), oracle=oracle)
    q0 = veh[:, :, 1].sum(axis=1)
    v = np.maximum(topo.dir_vmax * params.speed_factor, 1.0)
    arr = np.zeros((horizon_s, topo.n_mv))
    moving = veh[:, :, 0]
    t_arr = BIN_MID[None, :] / v[topo.mv_from][:, None]
    ti = np.clip(np.round(t_arr).astype(int), 0, horizon_s - 1)
    for b in range(len(BIN_MID)):
        np.add.at(arr, (ti[:, b], np.arange(topo.n_mv)), moving[:, b])
    n_stop = np.asarray(ds["n_stopped"], float)
    n_move = np.asarray(ds["n_moving"], float)
    assigned = np.bincount(topo.mv_from, veh.sum(axis=(1, 2)), minlength=topo.n_dirs)
    loose = np.maximum(n_stop + n_move - assigned, 0.0)
    return MiniState(q0=q0, arr0=arr, loose0=loose, n_stop=n_stop, n_move=n_move,
                     occ_stop=np.asarray(ds["occ_stopped_m"], float),
                     occ_move=np.asarray(ds["occ_moving_m"], float),
                     share=tm.dir_share(), signal_state=signal_state, signal_plans=signal_plans)


class MiniSim:
    """Point-queue network model, 1 s steps. Per movement a queue at the
    stop line; per dir the vehicles driving on it (they reach the line
    after the free travel time, minus the queue already there). Discharge
    = min(queue, cap × effective green), held back when the exit dir is
    full. On reaching the line a vehicle ends its trip (sink share of the
    dir) or takes a movement by the approach shares (with β: away from
    full exits)."""

    def __init__(self, topo: Topology, params: MiniParams):
        self.topo, self.p = topo, params
        t = topo
        self.v = np.maximum(t.dir_vmax * params.speed_factor, 1.0)
        self.room = np.where(t.dir_lanes > 0, t.dir_storage / np.maximum(t.dir_lanes, 1), 0.0)
        self.mv_has_dir = t.mv_to >= 0

    def run(self, st: MiniState, horizon_s: int, report_every: int = 180,
            plans_at: dict | None = None, beta: float | None = None) -> dict:
        t, p = self.topo, self.p
        beta = p.beta if beta is None else beta
        nd, nm = t.n_dirs, t.n_mv
        g = movement_green(t, st.signal_state, st.signal_plans, horizon_s, plans_at)
        fp_s = np.where(st.n_stop > 0, st.occ_stop / np.maximum(st.n_stop, 1), p.fp_stopped)
        fp_m = np.where(st.n_move > 0, st.occ_move / np.maximum(st.n_move, 1), p.fp_moving)
        q = st.q0.copy()
        arr_mv = np.zeros((horizon_s + 1, nm))
        k = min(horizon_s, st.arr0.shape[0])
        arr_mv[:k] = st.arr0[:k]
        buf = np.zeros((horizon_s + 1, nd))    # vehicles reaching the line of dir d at second s
        moving = np.bincount(t.mv_from, st.arr0.sum(axis=0), minlength=nd)
        # beyond the horizon the initial movers are still driving
        loose = st.loose0.copy()
        loose_rate = loose / np.maximum(t.dir_len / (2 * self.v), 1.0)
        src = p.src
        tau_src = np.maximum(t.dir_len / (2 * self.v), 1.0)
        share = st.share
        no_mv = np.bincount(t.mv_from, minlength=nd) == 0
        sink = np.where(no_mv, 1.0, np.clip(p.sink, 0.0, 1.0))
        exits = 0.0
        delay_q = 0.0
        delay_m = 0.0
        reports = []
        spill_max = np.zeros(nd)
        lanes = np.maximum(t.dir_lanes, 1)
        for s in range(horizon_s):
            # arrivals at the lines
            a_dir = buf[s]
            exits += float((a_dir * sink).sum())
            go = a_dir * (1 - sink)
            if beta:
                qd = np.bincount(t.mv_from, q, minlength=nd)
                fill = np.clip(fp_s * (qd + moving) / np.maximum(t.dir_storage, 1.0), 0, 2.0)
                x = fill[t.mv_to]
                w = share * np.exp(-beta * x)
                z = np.bincount(t.mv_from, w, minlength=nd)[t.mv_from]
                sh = (1 - p.reactive) * share + p.reactive * np.where(z > 0, w / np.where(z > 0, z, 1), 0)
            else:
                sh = share
            arrivals = go[t.mv_from] * sh + arr_mv[s]
            moving -= np.bincount(t.mv_from, arrivals, minlength=nd) + a_dir * sink
            moving = np.maximum(moving, 0.0)
            q += arrivals
            # vehicles with no movement leave
            out_loose = np.minimum(loose, loose_rate)
            loose -= out_loose
            exits += float(out_loose.sum())
            # discharge
            want = np.minimum(q, p.cap * g[s])
            qd = np.bincount(t.mv_from, q, minlength=nd)
            free = t.dir_storage - fp_s * (qd + moving + loose)
            allow = np.maximum(free, 0.0) / np.maximum(fp_s, 1.0)
            req = np.bincount(t.mv_to, want, minlength=nd)
            scale = np.where(req > allow, allow / np.where(req > 0, req, 1), 1.0)
            d = want * scale[t.mv_to]
            q -= d
            inflow = np.bincount(t.mv_to, d, minlength=nd) + src
            qd = np.bincount(t.mv_from, q, minlength=nd)
            tau = np.maximum(t.dir_len - fp_s * qd / lanes, 0.0) / self.v
            # schedule (split between floor and ceil)
            for part, tt in ((np.bincount(t.mv_to, d, minlength=nd), tau), (src, tau_src)):
                tf = np.floor(tt)
                frac = tt - tf
                i0 = np.clip(s + 1 + tf.astype(int), 0, horizon_s)
                i1 = np.clip(i0 + 1, 0, horizon_s)
                np.add.at(buf, (i0, np.arange(nd)), part * (1 - frac))
                np.add.at(buf, (i1, np.arange(nd)), part * frac)
            moving += inflow
            delay_q += float(q.sum())
            delay_m += float(moving.sum())
            spill_max = np.maximum(spill_max, fp_s * qd / lanes / np.maximum(self.room, 1.0))
            if (s + 1) % report_every == 0:
                qd = np.bincount(t.mv_from, q, minlength=nd)
                reports.append({
                    "t": s + 1,
                    "occ_m": fp_s * qd + fp_m * (moving + loose),
                    "queued": q.copy(),
                    "queued_dir": qd,
                    "moving_dir": moving + loose,
                    "spill": spill_max >= p.spill_theta,
                    "spill_ratio": spill_max.copy(),
                    "exits": exits,
                    "delay_q": delay_q,
                    "delay_m": delay_m,
                })
                spill_max = np.zeros(nd)
                exits = 0.0
                delay_q = delay_m = 0.0
        return {"reports": reports}
