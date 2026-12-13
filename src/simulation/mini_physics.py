"""
Grey-box physics of the predictor (docs/arquitectura-red.md, piece 2;
measured in docs/investigacion/06-matriz-virajes-mini-simulador.md,
«Predictora mejorada»). Successor of turning.MiniSim:

- **Capacity of every movement, with or without a signal.** Saturation flow
  per lane allowing the movement (× a factor per turn), times
    exp(−q_p (t_c − t_f/2))     gap acceptance (Siegloch / HCM): q_p = flow
                                of the conflicting movements with priority
                                over it (the core's RightOfWay rules:
                                priority streets, left yields, right-hand
                                rule), t_c the core's critical gap by turn
    exp(−t_box q_c)             box occupancy: a conflicting vehicle inside
                                the box blocks it (Poisson, t_box s each)
  Flows are an EMA of the movements' own discharges. At a signal only the
  movements with green move, so the same rule gives permissive lefts.
- **Queues take space (link transmission model, Yperman).** A dir receives
  at most its jam storage minus the vehicles on it, where the space freed at
  its downstream end reaches the entry after L / w s (backward wave).
  Movements into a full dir are held at their line, so a queue blocks the
  movements upstream of it, one node at a time.
- **Travel time per dir** calibrated from history (Little: mean moving
  vehicles / inflow), shrunk to the free-flow time; the queue shortens it.
- Sub-pulse steps of `dt` s; the same code runs a sub-network with boundary
  inflows and receiving capacities taken from a base run, so the one-step
  look-ahead of every green × option runs as one disjoint union
  (`Lookahead`).

Inputs are what Core exposes (see turning.py); nothing reads a vehicle's real
next movement except `oracle=True`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import os
import numpy as np

from src.simulation.turning import BIN_MID, SAT_FLOW_LANE, Topology, estimate_stock

TURN_GAP_S = np.array([5.0, 4.5, 5.5, 6.0])   # core sim.rs critical_gap base, by turn code
GAP_ACCEPT_FACTOR = 0.75 + 0.5 * 0.6          # × base at the mean gap_acceptance


def signed_turn(a, b):
    return (np.asarray(b) - np.asarray(a) + 180.0) % 360.0 - 180.0


_RUST_OK: bool | None = None


def _rust_available() -> bool:
    """The installed semaforos_core has the mini-physics kernel (older builds do not)."""
    global _RUST_OK
    if _RUST_OK is None:
        try:
            import semaforos_core
            _RUST_OK = hasattr(semaforos_core, "phys_run") and hasattr(semaforos_core, "green_timeline")
        except ImportError:
            _RUST_OK = False
    return _RUST_OK


def _backend() -> str:
    """`SEMAFOROS_MINIPHYS` = rust | numba | numpy. Default: rust when the installed core has
    it (bit-identical to numpy on the validated episodes, docs/nucleo-rust.md stage 3), else
    numpy. The old `SEMAFOROS_NUMBA=1` still selects numba. Read per call: tests may switch it."""
    v = os.environ.get("SEMAFOROS_MINIPHYS", "").strip().lower()
    if not v and os.environ.get("SEMAFOROS_NUMBA") == "1":
        v = "numba"
    if not v:
        return "rust" if _rust_available() else "numpy"
    return v


def _seg_sum(values: np.ndarray, index: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(index, values, minlength=n) if len(index) else np.zeros(n)


# --------------------------------------------------------------------------
# static network
# --------------------------------------------------------------------------

@dataclass
class PhysParams:
    dt: float = 1.0                    # step (s)
    sat_lane: float = SAT_FLOW_LANE    # veh/s per lane (measured with the vehicle mix)
    turn_sat: tuple = (1.0, 0.85, 0.85, 0.5)   # × sat by turn (through, right, left, u)
    unsig_sat: float = 1.0             # × sat at nodes without signal
    gap_scale: float = 1.0             # × the core's critical gap
    tf_s: float = 1.0 / SAT_FLOW_LANE  # follow-up time
    t_box: float = 1.5                 # s a conflicting vehicle keeps the box busy
    flow_tau: float = 15.0             # EMA of the conflicting flows (s)
    wave_ms: float = 5.0               # backward wave speed (m/s)
    fp_jam: float = 7.0                # m per vehicle at jam (storage / fp_jam = jam vehicles)
    fp_stopped: float = 6.5            # m per stopped vehicle when the dir has none
    fp_moving: float = 12.0
    speed_factor: float = 0.9          # free-flow time = L / (speed_factor × vmax)
    tt_shrink: float = 0.5             # prior weight of the free-flow time (veh/s units)
    loose_tau_frac: float = 0.5        # vehicles ending their trip leave in frac × travel time
    spill_theta: float = 0.6           # queue ≥ theta × room of a lane: spillback


@dataclass
class Net:
    """Arrays the physics needs; `take` / `concat` build sub-networks and
    disjoint unions (indices remapped, -1 = outside)."""
    mv_from: np.ndarray
    mv_to: np.ndarray
    mv_ctrl: np.ndarray
    mv_grant: np.ndarray
    mv_sat: np.ndarray       # veh/s with green and no conflicts
    mv_tc: np.ndarray        # critical gap (s)
    pr_m: np.ndarray         # priority pairs: pr_o has priority over pr_m
    pr_o: np.ndarray
    bx_m: np.ndarray         # box pairs: bx_o in the box blocks bx_m
    bx_o: np.ndarray
    dir_len: np.ndarray
    dir_lanes: np.ndarray
    dir_storage: np.ndarray
    dir_tt: np.ndarray       # travel time to the line with no queue (s)
    dir_sat: np.ndarray      # veh/s the dir can send / receive
    dir_room: np.ndarray     # storage per lane (m)

    @property
    def n_mv(self) -> int:
        return len(self.mv_from)

    @property
    def n_dirs(self) -> int:
        return len(self.dir_len)

    def take(self, mv: np.ndarray, dirs: np.ndarray) -> Net:
        dmap = np.full(self.n_dirs, -1)
        dmap[dirs] = np.arange(len(dirs))
        mmap = np.full(self.n_mv, -1)
        mmap[mv] = np.arange(len(mv))

        def pairs(a, b):
            ok = (mmap[a] >= 0) & (mmap[b] >= 0)
            return mmap[a[ok]], mmap[b[ok]]
        pm, po = pairs(self.pr_m, self.pr_o)
        bm, bo = pairs(self.bx_m, self.bx_o)
        return Net(mv_from=dmap[self.mv_from[mv]], mv_to=dmap[self.mv_to[mv]],
                   mv_ctrl=self.mv_ctrl[mv], mv_grant=self.mv_grant[mv], mv_sat=self.mv_sat[mv],
                   mv_tc=self.mv_tc[mv], pr_m=pm, pr_o=po, bx_m=bm, bx_o=bo,
                   dir_len=self.dir_len[dirs], dir_lanes=self.dir_lanes[dirs],
                   dir_storage=self.dir_storage[dirs], dir_tt=self.dir_tt[dirs],
                   dir_sat=self.dir_sat[dirs], dir_room=self.dir_room[dirs])

    @staticmethod
    def concat(nets: list[Net]) -> Net:
        mo = np.cumsum([0] + [n.n_mv for n in nets])
        do = np.cumsum([0] + [n.n_dirs for n in nets])

        def sh(arrs, offs):
            return np.concatenate([np.where(a >= 0, a + o, a) for a, o in zip(arrs, offs)])
        cat = lambda k: np.concatenate([getattr(n, k) for n in nets])  # noqa: E731
        return Net(mv_from=sh([n.mv_from for n in nets], do), mv_to=sh([n.mv_to for n in nets], do),
                   mv_ctrl=cat("mv_ctrl"), mv_grant=cat("mv_grant"), mv_sat=cat("mv_sat"),
                   mv_tc=cat("mv_tc"),
                   pr_m=sh([n.pr_m for n in nets], mo), pr_o=sh([n.pr_o for n in nets], mo),
                   bx_m=sh([n.bx_m for n in nets], mo), bx_o=sh([n.bx_o for n in nets], mo),
                   dir_len=cat("dir_len"), dir_lanes=cat("dir_lanes"), dir_storage=cat("dir_storage"),
                   dir_tt=cat("dir_tt"), dir_sat=cat("dir_sat"), dir_room=cat("dir_room"))


def priority_pairs(e: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(m, o) pairs from the export: o has right of way over m (core
    RightOfWay._other_has_priority over the precomputed conflicts), and o
    inside the box blocks m (crossing paths, or merging into a one-lane exit)."""
    M, N, D = e["movements"], e["nodes"], e["dirs"]
    node = np.asarray(M["node"])
    fs = np.asarray(M["from_street"])
    ts = np.asarray(M["to_street"])
    turn = np.asarray(M["turn"])
    head = np.asarray(M["in_heading"], float)
    ctrl = np.asarray(M["ctrl"])
    to_dir = np.asarray(M["to_dir"])
    lanes = np.asarray(D["lanes"])
    cp, ci = np.asarray(M["conflict_ptr"]), np.asarray(M["conflict_idx"])
    pp, pi = np.asarray(N["priority_ptr"]), np.asarray(N["priority_idx"])
    pr_m, pr_o, bx_m, bx_o = [], [], [], []
    for m in range(len(node)):
        n = node[m]
        prio = set(pi[pp[n]:pp[n + 1]].tolist())
        sig = ctrl[m] >= 0
        for o in ci[cp[m]:cp[m + 1]]:
            o = int(o)
            if ts[o] != ts[m] or lanes[to_dir[m]] < 2:
                bx_m.append(m)
                bx_o.append(o)
            has = None
            if not sig and prio:
                mine, theirs = fs[m] in prio, fs[o] in prio
                if mine != theirs:
                    has = theirs
            if has is None:
                my_left, their_left = turn[m] >= 2, turn[o] >= 2
                d = float(signed_turn(head[m], head[o]))
                if (abs(d) > 135.0 or sig) and my_left != their_left:
                    has = bool(my_left)
                else:
                    has = 45.0 <= d <= 135.0
            if has:
                pr_m.append(m)
                pr_o.append(o)
    a = lambda x: np.asarray(x, dtype=np.int64)  # noqa: E731
    return a(pr_m), a(pr_o), a(bx_m), a(bx_o)


def build_net(topo: Topology, e: dict, p: PhysParams, dir_tt: np.ndarray | None = None) -> Net:
    t = topo
    lanes_ok = np.zeros(t.n_mv)
    for la in range(t.n_lanes):
        d = t.lane_dir[la]
        for m in np.nonzero(t.mv_from == d)[0]:
            if (t.lane_mask[la] >> t.mv_turn[m]) & 1:
                lanes_ok[m] += 1
    lanes_ok = np.maximum(lanes_ok, 1.0)
    turn_f = np.asarray(p.turn_sat)[t.mv_turn]
    sig = t.mv_ctrl >= 0
    sat = p.sat_lane * lanes_ok * turn_f * np.where(sig, 1.0, p.unsig_sat)
    tc = TURN_GAP_S[t.mv_turn] * GAP_ACCEPT_FACTOR * p.gap_scale
    pr_m, pr_o, bx_m, bx_o = priority_pairs(e)
    tt0 = t.dir_len / np.maximum(t.dir_vmax * p.speed_factor, 1.0)
    tt = tt0 if dir_tt is None else dir_tt
    lanes = np.maximum(t.dir_lanes, 1)
    return Net(mv_from=t.mv_from.astype(np.int64), mv_to=t.mv_to.astype(np.int64),
               mv_ctrl=t.mv_ctrl.astype(np.int64), mv_grant=t.mv_grant.astype(np.int64),
               mv_sat=sat, mv_tc=tc, pr_m=pr_m, pr_o=pr_o, bx_m=bx_m, bx_o=bx_o,
               dir_len=t.dir_len.astype(float), dir_lanes=t.dir_lanes.astype(float),
               dir_storage=t.dir_storage.astype(float), dir_tt=np.maximum(tt, 1.0),
               dir_sat=p.sat_lane * lanes, dir_room=t.dir_storage / lanes)


def calibrate_travel_time(topo: Topology, episodes: list[dict], p: PhysParams) -> np.ndarray:
    """Per dir, time vehicles spend moving on it (Little's law over training
    snapshots: Σ moving / Σ inflow rate), shrunk to the free-flow time with
    weight p.tt_shrink, within [1, 4] × free flow."""
    tt0 = np.maximum(topo.dir_len / np.maximum(topo.dir_vmax * p.speed_factor, 1.0), 1.0)
    sn = np.zeros(topo.n_dirs)
    sl = np.zeros(topo.n_dirs)
    for ep in episodes:
        sn_ = ep["snaps"]
        for a, b in zip(sn_[:-1], sn_[1:]):
            secs = b["time"] - a["time"]
            inflow = (np.asarray(b["counters"]["entered"], float) - np.asarray(a["counters"]["entered"], float)
                      + np.asarray(b["counters"]["spawned"], float) - np.asarray(a["counters"]["spawned"], float))
            sl += inflow / secs
            sn += 0.5 * (np.asarray(a["ds"]["n_moving"], float) + np.asarray(b["ds"]["n_moving"], float))
    k = p.tt_shrink * len(episodes) * 20
    tt = (sn + k * tt0 * 0.1) / (sl + k * 0.1)
    return np.clip(tt, tt0, 4.0 * tt0)


# --------------------------------------------------------------------------
# signal timeline, fast (intervals rasterised per step)
# --------------------------------------------------------------------------

def green_timeline_fast(stage: int, interval: int, t_in: float, greens, pending, yellow: float,
                        all_red: float, horizon_s: float, plans_at: dict | None = None,
                        lost_s: float = 2.0, yellow_used_s: float = 2.0, dt: float = 1.0) -> np.ndarray:
    """Same as turning.green_timeline (fixed mode) from the cycle's intervals:
    [steps, n_stages] effective green fraction of each step of dt s."""
    n = len(greens)
    steps = int(round(horizon_s / dt))
    if _backend() == "rust":
        from src.simulation.mini_physics_rs import green_timeline_rs
        return green_timeline_rs(stage, interval, t_in, greens, pending, yellow, all_red, horizon_s,
                                 plans_at, lost_s, yellow_used_s, dt)
    out = np.zeros((steps, max(n, 1)))
    if n < 2:
        # one stage: always green after lost_s (the core never advances it)
        if interval == 0:
            a = max(lost_s - t_in, 0.0)
            edges = np.arange(steps + 1) * dt
            out[:, 0] = np.clip(np.minimum(edges[1:], 1e18) - np.maximum(edges[:-1], a), 0, dt) / dt
        return out
    greens = list(greens)
    pending = None if pending is None else list(pending)
    sets = sorted((plans_at or {}).items())
    iv = []                     # (stage, a, b) effective green
    t = -t_in                   # start of the current interval
    st, it = stage, interval
    guard = 0
    first = True
    while t < horizon_s and guard < 10000:
        guard += 1
        if it == 0:
            g = greens[st]
            iv.append((st, t + lost_s, t + g + yellow_used_s))
            t += g
            it = 1
            first = False
            continue
        if it == 1:
            if first:
                iv.append((st, t, t + yellow_used_s))
            t += yellow
            it = 2
            first = False
        else:
            first = False
            t += all_red
            st = (st + 1) % n
            if st == 0:
                for s_at, pl in sets:   # plans set before this stage-0 start
                    if s_at < t - 1e-9:
                        pending = list(pl)
                sets = [(s_at, pl) for s_at, pl in sets if s_at >= t - 1e-9]
                if pending is not None:
                    greens, pending = pending, None
            it = 0
    if not iv:
        return out
    edges = np.arange(steps + 1) * dt
    for st_, a, b in iv:
        a, b = max(a, 0.0), min(b, horizon_s)
        if b <= a:
            continue
        ov = np.clip(np.minimum(edges[1:], b) - np.maximum(edges[:-1], a), 0, dt)
        out[:, st_] += ov / dt
    return out


def movement_green_fast(net_ctrl: np.ndarray, net_grant: np.ndarray, signal_state, signal_plans,
                        horizon_s: float, plans_at: dict | None = None, dt: float = 1.0,
                        timelines: dict | None = None) -> np.ndarray:
    """[steps, n_mv] effective green (1 without signal). `timelines`
    {controller: [steps, n_stages]} computed already (reused)."""
    steps = int(round(horizon_s / dt))
    g = np.ones((steps, len(net_ctrl)))
    tl = {} if timelines is None else timelines
    for c in np.unique(net_ctrl[net_ctrl >= 0]):
        c = int(c)
        if c not in tl:
            (stage, iv, tin, *_), (greens, pending, yel, ar) = signal_state[c], signal_plans[c]
            pa = {s: p[c] for s, p in (plans_at or {}).items() if c in p}
            tl[c] = green_timeline_fast(stage, iv, tin, greens, pending, yel, ar, horizon_s, pa, dt=dt)
        m = np.nonzero(net_ctrl == c)[0]
        bits = ((net_grant[m][None, :] >> np.arange(tl[c].shape[1])[:, None]) & 1).astype(float)
        g[:, m] = tl[c] @ bits
    return g


# --------------------------------------------------------------------------
# state
# --------------------------------------------------------------------------

@dataclass
class PhysState:
    q0: np.ndarray                # [n_mv] stopped vehicles toward each movement
    arr0: np.ndarray              # [steps, n_mv] moving vehicles reaching the line at each step
    moving0: np.ndarray           # [n_dirs] moving vehicles (assigned + loose)
    loose0: np.ndarray            # [n_dirs] vehicles with no movement
    fp_s: np.ndarray              # [n_dirs] m per stopped vehicle
    fp_m: np.ndarray              # [n_dirs] m per moving vehicle
    share: np.ndarray             # [n_mv] approach shares
    sink: np.ndarray              # [n_dirs] share of arrivals ending their trip on the dir
    src: np.ndarray               # [n_dirs] veh/s appearing on the dir
    flow0: np.ndarray             # [n_mv] recent discharge (veh/s), for the conflicts

    def take(self, mv, dirs, arr0: bool = True) -> PhysState:
        """arr0=False (Rust backend): no [steps, n_mv] gather, the kernel reads
        `arr0_src` = (full arr0, mv) itself."""
        out = PhysState(q0=self.q0[mv], arr0=self.arr0[:, mv] if arr0 else None,
                        moving0=self.moving0[dirs], loose0=self.loose0[dirs], fp_s=self.fp_s[dirs],
                        fp_m=self.fp_m[dirs], share=self.share[mv], sink=self.sink[dirs],
                        src=self.src[dirs], flow0=self.flow0[mv])
        if not arr0:
            out.arr0_src = (self.arr0, mv)
        return out


def phys_state(topo: Topology, net: Net, p: PhysParams, intent: dict, ds: dict, lane_share: np.ndarray,
               dir_share: np.ndarray, src: np.ndarray, sink: np.ndarray,
               crossed_rate: np.ndarray | None = None, horizon_s: float = 540.0,
               oracle: bool = False) -> PhysState:
    veh, _ = estimate_stock(topo, intent, lane_share, oracle=oracle)
    steps = int(round(horizon_s / p.dt))
    q0 = veh[:, :, 1].sum(axis=1)
    moving = veh[:, :, 0]
    L = np.maximum(net.dir_len[topo.mv_from], 1.0)
    t_arr = np.minimum(BIN_MID[None, :], L[:, None]) / L[:, None] * net.dir_tt[topo.mv_from][:, None]
    ti = np.clip((t_arr / p.dt).astype(int), 0, steps - 1)
    arr = np.zeros((steps, topo.n_mv))
    for b in range(len(BIN_MID)):
        np.add.at(arr, (ti[:, b], np.arange(topo.n_mv)), moving[:, b])
    n_stop = np.asarray(ds["n_stopped"], float)
    n_move = np.asarray(ds["n_moving"], float)
    assigned = np.bincount(topo.mv_from, veh.sum(axis=(1, 2)), minlength=topo.n_dirs)
    loose = np.maximum(n_stop + n_move - assigned, 0.0)
    occ_s = np.asarray(ds["occ_stopped_m"], float)
    occ_m = np.asarray(ds["occ_moving_m"], float)
    fp_s = np.where(n_stop > 0, occ_s / np.maximum(n_stop, 1), p.fp_stopped)
    fp_m = np.where(n_move > 0, occ_m / np.maximum(n_move, 1), p.fp_moving)
    moving0 = np.bincount(topo.mv_from, moving.sum(axis=1), minlength=topo.n_dirs)
    no_mv = np.bincount(topo.mv_from, minlength=topo.n_dirs) == 0
    return PhysState(q0=q0, arr0=arr, moving0=moving0, loose0=loose, fp_s=fp_s, fp_m=fp_m,
                     share=np.asarray(dir_share, float),
                     sink=np.where(no_mv, 1.0, np.clip(sink, 0, 1)), src=np.asarray(src, float),
                     flow0=np.zeros(topo.n_mv) if crossed_rate is None else np.asarray(crossed_rate, float))


# --------------------------------------------------------------------------
# simulation
# --------------------------------------------------------------------------

@dataclass
class Boundary:
    """For a sub-network: inflow injected per step on dirs whose upstream is
    outside (`ext_in` [steps, n_dirs], NaN = use the dir's own src), the
    receiving capacity of dirs whose downstream is outside (`allow`
    [steps, n_dirs], NaN = computed)."""
    ext_in: np.ndarray
    allow: np.ndarray
    # Optional compact form (Rust backend only): `ext_in` / `allow` are then the
    # arrays of the full network [steps, n_full] and column k of the sub-network
    # reads column ext_col[k] / allow_col[k] of them (-1 = NaN: use own src /
    # computed capacity). None = dense [steps, n_dirs] arrays.
    ext_col: np.ndarray | None = None
    allow_col: np.ndarray | None = None

    def dense(self) -> Boundary:
        if self.ext_col is None:
            return self

        def g(a, col):
            return np.where((col >= 0)[None, :], a[:, np.maximum(col, 0)], np.nan)
        return Boundary(g(self.ext_in, self.ext_col), g(self.allow, self.allow_col))


class PhysSim:
    def __init__(self, net: Net, params: PhysParams):
        self.net, self.p = net, params
        p = params
        self.lag = np.maximum(np.round(net.dir_len / p.wave_ms / p.dt).astype(int), 1)
        self.n_jam = net.dir_storage / p.fp_jam
        self.no_mv = np.bincount(net.mv_from[net.mv_from >= 0], minlength=net.n_dirs) == 0

    def run(self, st: PhysState, g: np.ndarray, report_every: int, boundary: Boundary | None = None,
            record: bool = False) -> dict:
        """g: [steps, n_mv] effective green. Reports every `report_every`
        steps: per dir stopped / moving metres and their sum, max queue ratio
        (spillback), exits, vehicle-seconds queued and moving."""
        be = _backend()
        if be == "rust":
            from src.simulation.mini_physics_rs import run_rs
            return run_rs(self, st, g, report_every, boundary, record, getattr(self, "blocks", None))
        if boundary is not None:
            boundary = boundary.dense()
        if be == "numba" and not record:
            from src.simulation.mini_physics_nb import run_nb
            return run_nb(self, st, g, report_every, boundary)
        n, p = self.net, self.p
        dt = p.dt
        nm, nd = n.n_mv, n.n_dirs
        T = g.shape[0]
        mf, mt = n.mv_from, n.mv_to
        mt_ok = mt >= 0
        mt_c = np.where(mt_ok, mt, 0)
        lanes = np.maximum(n.dir_lanes, 1.0)
        q = st.q0.astype(float).copy()
        arr0 = st.arr0
        buf = np.zeros((T + 2, nd))
        moving = st.moving0.astype(float).copy()
        loose = st.loose0.astype(float).copy()
        flow = st.flow0.astype(float).copy()
        sink = np.where(self.no_mv, 1.0, st.sink)
        share = st.share
        fp_s, fp_m = st.fp_s, st.fp_m
        n0 = np.bincount(mf, q, minlength=nd) + moving + loose
        cum_in = np.zeros(nd)
        hist = np.zeros((T + 1, nd))
        cum_out = np.zeros(nd)
        loose_rate = np.minimum(dt / np.maximum(p.loose_tau_frac * n.dir_tt, dt), 1.0)
        half = n.mv_tc - p.tf_s / 2
        src_dt = st.src * dt
        ext_in = None if boundary is None else boundary.ext_in
        ext_allow = None if boundary is None else boundary.allow
        cols = np.arange(nd)
        exits = dq = dm = 0.0
        spill_max = np.zeros(nd)
        reports = []
        rec_in = np.zeros((T, nd)) if record else None
        rec_allow = np.zeros((T, nd)) if record else None
        for s in range(T):
            # arrivals at the lines
            a_dir = buf[s]
            ex_sink = a_dir * sink
            arrivals = (a_dir - ex_sink)[mf] * share
            if s < arr0.shape[0]:
                arrivals = arrivals + arr0[s]
            moving -= np.bincount(mf, arrivals, minlength=nd) + ex_sink
            np.maximum(moving, 0.0, out=moving)
            q += arrivals
            out_loose = loose * loose_rate
            loose -= out_loose
            # capacity: saturation × green × gaps × box
            qp = _seg_sum(flow[n.pr_o], n.pr_m, nm)
            qc = _seg_sum(flow[n.bx_o], n.bx_m, nm)
            mult = np.exp(-qp * half - p.t_box * qc)
            want = np.minimum(q, n.mv_sat * g[s] * mult * dt)
            tot = np.bincount(mf, want, minlength=nd)
            lim = n.dir_sat * dt
            sc = np.where(tot > lim, lim / np.where(tot > 0, tot, 1.0), 1.0)
            want *= sc[mf]
            # receiving capacity: jam storage minus the vehicles on the dir,
            # the space freed downstream reaching the entry after L / w
            idx = s - self.lag
            lagged = np.where(idx >= 0, hist[np.maximum(idx, 0), cols], 0.0)
            allow = np.clip(self.n_jam - (n0 + cum_in - lagged), 0.0, lim)
            if ext_allow is not None:
                fa = ext_allow[s]
                allow = np.where(np.isnan(fa), allow, fa)
            req = np.bincount(mt_c, np.where(mt_ok, want, 0.0), minlength=nd)
            scale = np.where(req > allow, allow / np.where(req > 0, req, 1.0), 1.0)
            d = want * np.where(mt_ok, scale[mt_c], 1.0)
            q -= d
            flow += (d / dt - flow) * min(dt / p.flow_tau, 1.0)
            infl = np.bincount(mt_c, np.where(mt_ok, d, 0.0), minlength=nd)
            ext = src_dt
            if ext_in is not None:
                ei = ext_in[s]
                ext = np.where(np.isnan(ei), src_dt, ei)
            new = infl + ext
            cum_in += new
            out = np.bincount(mf, d, minlength=nd) + ex_sink + out_loose
            exits += float(ex_sink.sum() + out_loose.sum()) + float(d[~mt_ok].sum())
            cum_out += out
            hist[s + 1] = cum_out
            # schedule: travel time shortened by the queue
            qd = np.bincount(mf, q, minlength=nd)
            qlen = fp_s * qd / lanes
            tau = n.dir_tt * np.clip(1.0 - qlen / np.maximum(n.dir_len, 1.0), 0.0, 1.0) / dt
            tf = np.floor(tau)
            frac = tau - tf
            i0 = np.minimum(s + 1 + tf.astype(int), T + 1)
            i1 = np.minimum(i0 + 1, T + 1)
            np.add.at(buf, (i0, cols), new * (1 - frac))
            np.add.at(buf, (i1, cols), new * frac)
            moving += new
            if record:
                rec_in[s] = new
                rec_allow[s] = allow
            dq += float(q.sum()) * dt
            dm += float(moving.sum() + loose.sum()) * dt
            np.maximum(spill_max, qlen / np.maximum(n.dir_room, 1.0), out=spill_max)
            if (s + 1) % report_every == 0:
                reports.append({
                    "t": (s + 1) * dt,
                    "stopped_m": fp_s * qd,
                    "moving_m": fp_m * (moving + loose),
                    "occ_m": fp_s * qd + fp_m * (moving + loose),
                    "queued": q.copy(),
                    "moving_veh": moving + loose,
                    "spill_ratio": spill_max.copy(),
                    "spill": spill_max >= p.spill_theta,
                    "exits": exits, "delay_q": dq, "delay_m": dm,
                })
                spill_max = np.zeros(nd)
                exits = dq = dm = 0.0
        out = {"reports": reports}
        if record:
            out["inflow"] = rec_in
            out["allow"] = rec_allow
        return out


# --------------------------------------------------------------------------
# one-step look-ahead: every green × option as one disjoint union
# --------------------------------------------------------------------------

def node_regions(topo: Topology, hops: int) -> dict[int, np.ndarray]:
    """Nodes within `hops` street links of each signalised node."""
    adj: dict[int, set] = {}
    for a, b in zip(topo.dir_entry, topo.dir_exit):
        if a >= 0 and b >= 0:
            adj.setdefault(int(a), set()).add(int(b))
            adj.setdefault(int(b), set()).add(int(a))
    out = {}
    for c, n0 in enumerate(topo.ctrl_node):
        seen = {int(n0)}
        front = {int(n0)}
        for _ in range(hops):
            front = {m for v in front for m in adj.get(v, ())} - seen
            seen |= front
        out[c] = np.array(sorted(seen))
    return out


@dataclass
class Lookahead:
    """Sub-network copies for every (controller, stage, option): the nodes
    within `hops` of the controller's node, its movements and their dirs.
    Dirs whose upstream node is outside receive the base run's inflow; dirs
    whose downstream node is outside take the base run's receiving capacity
    and end the trips of whatever reaches their line."""
    topo: Topology
    net: Net
    params: PhysParams
    deltas: np.ndarray
    hops: int = 1
    copies: list = field(default_factory=list)   # (controller, stage, option)
    _built: bool = False

    def build(self, n_stages: list[int]) -> Lookahead:
        """`n_stages[c]`: stages of controller c (len of its greens)."""
        t = self.topo
        regions = node_regions(t, self.hops)
        nets, mv_idx, dir_idx, copy_of_mv, copy_of_dir, local = [], [], [], [], [], []
        self.copies = []
        self.green_of = []
        for c in range(t.n_ctrl):
            nodes = regions[c]
            mv = np.nonzero(np.isin(t.mv_node, nodes))[0]
            dirs = np.unique(np.r_[t.mv_from[mv], t.mv_to[mv]])
            sub = self.net.take(mv, dirs)
            inside_up = np.isin(t.dir_entry[dirs], nodes)
            inside_dn = np.isin(t.dir_exit[dirs], nodes)
            node = int(t.ctrl_node[c])
            loc = (t.dir_exit[dirs] == node) | (t.dir_entry[dirs] == node)
            for j in range(n_stages[c]):
                for o in range(len(self.deltas)):
                    k = len(self.copies)
                    self.copies.append((c, j, o))
                    nets.append(sub)
                    mv_idx.append(mv)
                    dir_idx.append(dirs)
                    copy_of_mv.append(np.full(len(mv), k))
                    copy_of_dir.append(np.full(len(dirs), k))
                    local.append((loc, inside_up, inside_dn))
        self.union = Net.concat(nets)
        self.u_mv = np.concatenate(mv_idx)
        self.u_dir = np.concatenate(dir_idx)
        self.u_copy_mv = np.concatenate(copy_of_mv)
        self.u_copy_dir = np.concatenate(copy_of_dir)
        self.u_local = np.concatenate([x[0] for x in local])
        self.u_ext_up = ~np.concatenate([x[1] for x in local])
        self.u_ext_dn = ~np.concatenate([x[2] for x in local])
        self.copy_ctrl = np.array([c for c, _, _ in self.copies])
        self.copy_stage = np.array([j for _, j, _ in self.copies])
        self.copy_opt = np.array([o for _, _, o in self.copies])
        # controller movements inside each copy (to overwrite their green)
        self.ctrl_cols = np.nonzero(self.union.mv_ctrl == self.copy_ctrl[self.u_copy_mv])[0]
        self.n_stages = n_stages
        self.sim = PhysSim(self.union, self.params)
        # disjoint copies: contiguous (movement, dir) blocks, simulated one by one in Rust
        self.sim.blocks = (np.cumsum([0] + [n.n_mv for n in nets]).astype(np.int64),
                           np.cumsum([0] + [n.n_dirs for n in nets]).astype(np.int64))
        self._built = True
        return self

    def run(self, st: PhysState, signal_state, signal_plans, base_g: np.ndarray, base_rec: dict,
            report_every: int, plans_at: dict | None = None, hold: dict | None = None) -> dict:
        """One run of every copy. `base_g` / `base_rec`: green and record
        (run(record=True)) of the full network's base run. Returns, per
        copy, the reports (union dirs) and index arrays to read them.
        `hold` {controller: greens}: the other stages of the option's controller
        stay at these greens (the option still adds its delta to the current
        green of its own stage); used by the second round of the MPC."""
        if not self._built:
            self.build([len(pl[0]) for pl in signal_plans])
        p = self.params
        steps = base_g.shape[0]
        rs = _backend() == "rust"
        ust = st.take(self.u_mv, self.u_dir, arr0=not rs)
        if rs:   # greens kept as [n_mv, steps] (what the kernel reads); `g` is its transposed view
            gt = np.ascontiguousarray(base_g.T)[self.u_mv]
            g = gt.T
        else:
            g = base_g[:, self.u_mv].copy()
        # option timelines of each copy's controller
        H = steps * p.dt
        tl = {}
        for k, (c, j, o) in enumerate(self.copies):
            (stage, iv, tin, *_), (greens, pending, yel, ar) = signal_state[c], signal_plans[c]
            cur = list(pending if pending is not None else greens)
            new = list(hold[c]) if hold and c in hold else list(cur)
            new[j] = float(np.clip(cur[j] + self.deltas[o], 5.0, 60.0))
            pa = {0: new}
            if plans_at:
                for s_at, pl in plans_at.items():
                    if s_at > 0 and c in pl:
                        pa[s_at] = pl[c]
            tl[k] = green_timeline_fast(stage, iv, tin, greens, pending, yel, ar, H, pa, dt=p.dt)
        cols = self.ctrl_cols
        ks = self.u_copy_mv[cols]
        grant = self.union.mv_grant[cols]
        for k in np.unique(ks):
            sel = cols[ks == k]
            T_ = tl[int(k)]
            bits = ((grant[ks == k][None, :] >> np.arange(T_.shape[1])[:, None]) & 1).astype(float)
            if rs:
                gt[sel] = (T_ @ bits).T
            else:
                g[:, sel] = T_ @ bits
        if rs:   # no [steps, n_union] gathers: the kernel reads the base columns
            bnd = Boundary(ext_in=base_rec["inflow"], allow=base_rec["allow"],
                           ext_col=np.where(self.u_ext_up, self.u_dir, -1).astype(np.int64),
                           allow_col=np.where(self.u_ext_dn, self.u_dir, -1).astype(np.int64))
            out = self.sim.run(ust, g, report_every, bnd)
            out["g"] = g
            out["share"] = ust.share
            return out
        ext_in = np.where(self.u_ext_up[None, :], base_rec["inflow"][:, self.u_dir], np.nan)
        allow = np.where(self.u_ext_dn[None, :], base_rec["allow"][:, self.u_dir], np.nan)
        # dirs leaving the region have no movements: PhysSim ends their trips at the line
        out = self.sim.run(ust, g, report_every, Boundary(ext_in=ext_in, allow=allow))
        out["g"] = g
        out["share"] = ust.share
        return out
