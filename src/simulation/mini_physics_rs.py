"""
Rust kernel of `PhysSim.run` (core/src/mini_physics.rs, docs/nucleo-rust.md
stage 3): same equations and order of accumulation as the numpy loop in
mini_physics.py; selected with `SEMAFOROS_MINIPHYS=rust`.

The inputs are derived here exactly as the numba kernel does; the kernel gets
C-contiguous float64 / int64 buffers and returns float64 bytes. For the
look-ahead union the dirs / movements are split in disjoint blocks (copies),
each run for the whole horizon (cache friendly). `SEMAFOROS_MINIPHYS_THREADS`
(default 1) runs blocks on threads; training parallelises by process, so keep 1.
"""
from __future__ import annotations

import os

import numpy as np


def _core():
    import semaforos_core
    if not hasattr(semaforos_core, "phys_run"):
        raise RuntimeError("semaforos_core without phys_run: rebuild the extension "
                           "(cd core && maturin develop --release)")
    return semaforos_core


def run_rs(sim, st, g, report_every, boundary, record, blocks=None):
    """Same return as PhysSim.run (numpy loop), record included."""
    n, p = sim.net, sim.p
    nm, nd = n.n_mv, n.n_dirs
    T = g.shape[0]
    f = lambda a: np.ascontiguousarray(a, dtype=np.float64)  # noqa: E731
    i = lambda a: np.ascontiguousarray(a, dtype=np.int64)    # noqa: E731
    mf = i(n.mv_from)
    sink = np.where(sim.no_mv, 1.0, st.sink)
    q0 = f(st.q0)
    n0 = np.bincount(mf, q0, minlength=nd) + st.moving0 + st.loose0
    loose_rate = np.minimum(p.dt / np.maximum(p.loose_tau_frac * n.dir_tt, p.dt), 1.0)
    if blocks is None:
        blocks = (np.array([0, nm], dtype=np.int64), np.array([0, nd], dtype=np.int64))
    z = np.zeros((1, 1))
    ei = boundary is not None
    if ei:
        ext_in, allow = f(boundary.ext_in), f(boundary.allow)
        ext_col = i(boundary.ext_col) if boundary.ext_col is not None else np.arange(nd, dtype=np.int64)
        allow_col = i(boundary.allow_col) if boundary.allow_col is not None else np.arange(nd, dtype=np.int64)
    else:
        ext_in = allow = z
        ext_col = allow_col = np.zeros(nd, dtype=np.int64)
    # arrivals as [rows, steps] (+ the row of each movement) and greens as [n_mv, T]: blocks read
    # contiguous memory. A caller holding them transposed already (Lookahead) passes views.
    if st.arr0 is None:
        arr_src, arr_row = st.arr0_src
    else:
        arr_src, arr_row = st.arr0, np.arange(nm)
    arr_t = f(arr_src.T)
    args = dict(
        T=T, nm=nm, nd=nd, has_ext_in=float(ei), has_ext_allow=float(ei),
        n_ext_cols=ext_in.shape[1], n_allow_cols=allow.shape[1],
        report_every=report_every, dt=p.dt, t_box=float(p.t_box), flow_tau=float(p.flow_tau),
        record=float(record), threads=float(int(os.environ.get("SEMAFOROS_MINIPHYS_THREADS", "1"))),
        mf=mf, mt=i(n.mv_to), lanes=f(np.maximum(n.dir_lanes, 1.0)), q0=q0, arr0=arr_t, arr0_row=i(arr_row), n_arr=arr_t.shape[1],
        moving0=f(st.moving0), loose0=f(st.loose0), flow0=f(st.flow0), sink=f(sink),
        share=f(st.share), fp_s=f(st.fp_s), fp_m=f(st.fp_m), src_dt=f(st.src * p.dt),
        half=f(n.mv_tc - p.tf_s / 2), mv_sat=f(n.mv_sat), dir_sat=f(n.dir_sat), lag=i(sim.lag),
        n_jam=f(sim.n_jam), n0=f(n0), dir_tt=f(n.dir_tt), dir_len=f(n.dir_len),
        dir_room=f(n.dir_room), loose_rate=f(loose_rate), pr_o=i(n.pr_o), pr_m=i(n.pr_m),
        bx_o=i(n.bx_o), bx_m=i(n.bx_m), ext_in=ext_in, ext_col=ext_col, ext_allow=allow,
        allow_col=allow_col, g=f(g.T), blk_mv=i(blocks[0]), blk_dir=i(blocks[1]))
    r = _core().phys_run(args)
    nrep = T // report_every
    a = lambda k, c: np.frombuffer(r[k], dtype=np.float64).reshape(-1, c)  # noqa: E731
    stopped, moving = a("stopped", nd), a("moving", nd)
    movveh, spill, queued, scal = a("moving_veh", nd), a("spill", nd), a("queued", nm), a("scal", 3)
    reports = []
    for k in range(nrep):
        reports.append({
            "t": (k + 1) * report_every * p.dt,
            "stopped_m": stopped[k], "moving_m": moving[k], "occ_m": stopped[k] + moving[k],
            "queued": queued[k], "moving_veh": movveh[k],
            "spill_ratio": spill[k], "spill": spill[k] >= p.spill_theta,
            "exits": scal[k, 0], "delay_q": scal[k, 1], "delay_m": scal[k, 2],
        })
    out = {"reports": reports}
    if record:
        out["inflow"] = np.frombuffer(r["inflow"], dtype=np.float64).reshape(T, nd)
        out["allow"] = np.frombuffer(r["allow"], dtype=np.float64).reshape(T, nd)
    return out


def green_timeline_rs(stage, interval, t_in, greens, pending, yellow, all_red, horizon_s, plans_at,
                      lost_s, yellow_used_s, dt) -> np.ndarray:
    """Rust `green_timeline` (same as the numpy loop of green_timeline_fast)."""
    n = len(greens)
    steps = int(round(horizon_s / dt))
    raw = _core().green_timeline(
        int(stage), int(interval), float(t_in), [float(x) for x in greens],
        None if pending is None else [float(x) for x in pending], float(yellow), float(all_red),
        float(horizon_s), [(float(k), [float(x) for x in v]) for k, v in (plans_at or {}).items()],
        float(lost_s), float(yellow_used_s), float(dt))
    return np.frombuffer(raw, dtype=np.float64).reshape(steps, max(n, 1)).copy()
