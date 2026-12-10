"""
Numba kernel of `PhysSim.run` (record=False): same equations and the same
order of accumulation as the numpy loop in mini_physics.py, fused in one pass
per step (no temporaries on the 17k-dir union of the look-ahead).

Opt-in: `SEMAFOROS_NUMBA=1` (PhysSim.run delegates here). Results equal the
numpy ones up to float rounding of the `.sum()` reductions (pairwise in numpy,
sequential here); see docs/investigacion/07-ahorro-computo.md.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True, fastmath=False)
def _kernel(T, report_every, dt, nd, nm, mf, mt, lanes, q0, arr0, buf, moving0, loose0, flow0,
            sink, share, fp_s, fp_m, src_dt, half, mv_sat, dir_sat, lag, n_jam, n0, dir_tt,
            dir_len, dir_room, loose_rate, pr_o, pr_m, bx_o, bx_m, t_box, flow_tau, tf_s_unused,
            use_ext_in, ext_in, use_ext_allow, ext_allow, g, nrep):
    q = q0.copy()
    moving = moving0.copy()
    loose = loose0.copy()
    flow = flow0.copy()
    cum_in = np.zeros(nd)
    cum_out = np.zeros(nd)
    hist = np.zeros((T + 1, nd))
    spill_max = np.zeros(nd)
    qp = np.zeros(nm)
    qc = np.zeros(nm)
    want = np.zeros(nm)
    tot = np.zeros(nd)
    req = np.zeros(nd)
    infl = np.zeros(nd)
    outv = np.zeros(nd)
    qd = np.zeros(nd)
    arrb = np.zeros(nd)
    ex_sink = np.zeros(nd)
    out_loose = np.zeros(nd)
    allow = np.zeros(nd)
    scale = np.zeros(nd)
    new = np.zeros(nd)
    d = np.zeros(nm)
    a_arr = np.zeros(nm)
    stopped = np.zeros((nrep, nd))
    movingr = np.zeros((nrep, nd))
    queued = np.zeros((nrep, nd))
    spillr = np.zeros((nrep, nd))
    scal = np.zeros((nrep, 4))   # exits, delay_q, delay_m, (unused)
    exits = 0.0
    dq = 0.0
    dm = 0.0
    fk = min(dt / flow_tau, 1.0)
    rep = 0
    nA = arr0.shape[0]
    for s in range(T):
        for k in range(nd):
            a = buf[s, k]
            ex_sink[k] = a * sink[k]
            arrb[k] = a - ex_sink[k]
            tot[k] = 0.0
            req[k] = 0.0
            infl[k] = 0.0
            outv[k] = 0.0
            qd[k] = 0.0
        for m in range(nm):
            a_arr[m] = arrb[mf[m]] * share[m]
            if s < nA:
                a_arr[m] = a_arr[m] + arr0[s, m]
            qp[m] = 0.0
            qc[m] = 0.0
        # moving -= bincount(mf, arrivals) + ex_sink
        for m in range(nm):
            arrb[mf[m]] = 0.0
        # (arrb reused as the bincount accumulator)
        for m in range(nm):
            arrb[mf[m]] += a_arr[m]
        for k in range(nd):
            moving[k] = max(moving[k] - (arrb[k] + ex_sink[k]), 0.0)
        for m in range(nm):
            q[m] += a_arr[m]
        for k in range(nd):
            o = loose[k] * loose_rate[k]
            out_loose[k] = o
            loose[k] -= o
        for i in range(pr_o.shape[0]):
            qp[pr_m[i]] += flow[pr_o[i]]
        for i in range(bx_o.shape[0]):
            qc[bx_m[i]] += flow[bx_o[i]]
        for m in range(nm):
            mult = np.exp(-qp[m] * half[m] - t_box * qc[m])
            w = min(q[m], mv_sat[m] * g[s, m] * mult * dt)
            want[m] = w
            tot[mf[m]] += w
        for m in range(nm):
            k = mf[m]
            lim = dir_sat[k] * dt
            sc = 1.0
            if tot[k] > lim:
                sc = lim / tot[k]
            want[m] = want[m] * sc
        for k in range(nd):
            lim = dir_sat[k] * dt
            idx = s - lag[k]
            lagged = hist[idx, k] if idx >= 0 else 0.0
            al = min(max(n_jam[k] - (n0[k] + cum_in[k] - lagged), 0.0), lim)
            if use_ext_allow:
                fa = ext_allow[s, k]
                if not np.isnan(fa):
                    al = fa
            allow[k] = al
        for m in range(nm):
            if mt[m] >= 0:
                req[mt[m]] += want[m]
        for k in range(nd):
            if req[k] > allow[k]:
                scale[k] = allow[k] / req[k] if req[k] > 0 else 1.0
            else:
                scale[k] = 1.0
        for m in range(nm):
            if mt[m] >= 0:
                d[m] = want[m] * scale[mt[m]]
            else:
                d[m] = want[m]
            q[m] -= d[m]
            flow[m] += (d[m] / dt - flow[m]) * fk
            if mt[m] >= 0:
                infl[mt[m]] += d[m]
            outv[mf[m]] += d[m]
        # exits: ex_sink + out_loose + d of movements without a downstream dir
        sx = 0.0
        for k in range(nd):
            sx += ex_sink[k] + out_loose[k]
        for m in range(nm):
            if mt[m] < 0:
                sx += d[m]
        exits += sx
        for k in range(nd):
            ext = src_dt[k]
            if use_ext_in:
                ei = ext_in[s, k]
                if not np.isnan(ei):
                    ext = ei
            new[k] = infl[k] + ext
            cum_in[k] += new[k]
            outv[k] += ex_sink[k] + out_loose[k]
            cum_out[k] += outv[k]
            hist[s + 1, k] = cum_out[k]
        for m in range(nm):
            qd[mf[m]] += q[m]
        sq = 0.0
        sm = 0.0
        for k in range(nd):
            qlen = fp_s[k] * qd[k] / lanes[k]
            tau = dir_tt[k] * min(max(1.0 - qlen / max(dir_len[k], 1.0), 0.0), 1.0) / dt
            tf = np.floor(tau)
            frac = tau - tf
            i0 = min(s + 1 + int(tf), T + 1)
            i1 = min(i0 + 1, T + 1)
            buf[i0, k] += new[k] * (1 - frac)
            buf[i1, k] += new[k] * frac
            moving[k] += new[k]
            spill_max[k] = max(spill_max[k], qlen / max(dir_room[k], 1.0))
        for m in range(nm):
            sq += q[m]
        for k in range(nd):
            sm += moving[k] + loose[k]
        dq += sq * dt
        dm += sm * dt
        if (s + 1) % report_every == 0:
            for k in range(nd):
                stopped[rep, k] = fp_s[k] * qd[k]
                movingr[rep, k] = fp_m[k] * (moving[k] + loose[k])
                spillr[rep, k] = spill_max[k]
            scal[rep, 0] = exits
            scal[rep, 1] = dq
            scal[rep, 2] = dm
            rep += 1
            for k in range(nd):
                spill_max[k] = 0.0
            exits = 0.0
            dq = 0.0
            dm = 0.0
    return stopped, movingr, spillr, scal, qd


def run_nb(sim, st, g, report_every, boundary):
    """Same return as PhysSim.run(record=False)."""
    n, p = sim.net, sim.p
    nm, nd = n.n_mv, n.n_dirs
    T = g.shape[0]
    mf = np.ascontiguousarray(n.mv_from, dtype=np.int64)
    mt = np.ascontiguousarray(n.mv_to, dtype=np.int64)
    sink = np.where(sim.no_mv, 1.0, st.sink)
    n0 = np.bincount(mf, st.q0.astype(float), minlength=nd) + st.moving0 + st.loose0
    loose_rate = np.minimum(p.dt / np.maximum(p.loose_tau_frac * n.dir_tt, p.dt), 1.0)
    half = n.mv_tc - p.tf_s / 2
    nrep = T // report_every
    ei = boundary is not None
    z = np.zeros((1, 1))
    f = lambda a: np.ascontiguousarray(a, dtype=np.float64)
    i = lambda a: np.ascontiguousarray(a, dtype=np.int64)
    # arr0 shape is [<=T, nm]; buf is the arrival schedule [T+2, nd]
    buf = np.zeros((T + 2, nd))
    stopped, movingr, spillr, scal, qd = _kernel(
        T, report_every, p.dt, nd, nm, mf, mt, f(np.maximum(n.dir_lanes, 1.0)), f(st.q0),
        f(st.arr0), buf, f(st.moving0), f(st.loose0), f(st.flow0), f(sink), f(st.share),
        f(st.fp_s), f(st.fp_m), f(st.src * p.dt), f(half), f(n.mv_sat), f(n.dir_sat),
        i(sim.lag), f(sim.n_jam), f(n0), f(n.dir_tt), f(n.dir_len), f(n.dir_room),
        f(loose_rate), i(n.pr_o), i(n.pr_m), i(n.bx_o), i(n.bx_m), float(p.t_box),
        float(p.flow_tau), 0.0, ei, f(boundary.ext_in) if ei else z, ei,
        f(boundary.allow) if ei else z, f(g), nrep)
    reports = []
    for r in range(nrep):
        reports.append({
            "t": (r + 1) * report_every * p.dt,
            "stopped_m": stopped[r], "moving_m": movingr[r], "occ_m": stopped[r] + movingr[r],
            "spill_ratio": spillr[r], "spill": spillr[r] >= p.spill_theta,
            "exits": scal[r, 0], "delay_q": scal[r, 1], "delay_m": scal[r, 2],
        })
    return {"reports": reports}
