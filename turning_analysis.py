#!/usr/bin/env python3
"""
Analysis of the turning-matrix study (turning_study.py collect first):

    PYTHONPATH=build/core-dev .venv/bin/python turning_analysis.py      # → results/turning-study-aguirre.json
    python3 turning_analysis.py plots                                  # → docs/investigacion/img/06-*.png

Sections: (a) matrix stability, crossed vs intention, congestion β;
(b) mini simulator accuracy at 1–3 pulses; (c) parallel scenarios:
predicted vs real effect, chaos floor, additivity.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

OUT = Path("build/turning")
RESULT = Path("results/turning-study-aguirre.json")
IMG = Path("docs/investigacion/img")
PULSE = 180


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def load(kind):
    eps = []
    for p in sorted(OUT.glob(f"{kind}-*.pkl")):
        with open(p, "rb") as f:
            eps.append(pickle.load(f))
    return eps


def topology():
    from src.simulation.fast_core import shell_sim
    from src.simulation.fast_export import export_network
    from src.simulation.turning import Topology
    from turning_study import spec_for
    return Topology.from_export(export_network(shell_sim(spec_for(1, 1.0))))


def r2(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - yhat) ** 2).sum() / ss) if ss > 0 else float("nan")


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return corr(ra, rb)


def stock_totals(topo, snap, lane_share, oracle):
    from src.simulation.turning import estimate_stock
    veh, _ = estimate_stock(topo, snap["intent"], lane_share, oracle=oracle)
    return veh.sum(axis=(1, 2))


def fill(topo, snap):
    ds = snap["ds"]
    occ = np.asarray(ds["occ_stopped_m"]) + np.asarray(ds["occ_moving_m"])
    return np.clip(occ / np.maximum(topo.dir_storage, 1.0), 0, 2.0)


class Rates:
    """Demand appearing on each dir and share of trips ending on it: fast
    memory (EMA, half-life) mixed with the slow one (training)."""

    def __init__(self, prior_src, prior_sink, half_life=600.0, t0=600.0, n0=30.0):
        self.ps, self.pk = prior_src, prior_sink
        self.hl, self.t0, self.n0 = half_life, t0, n0
        self.cnt = np.zeros_like(prior_src)
        self.T = 0.0
        self.left = np.zeros_like(prior_src)
        self.inn = np.zeros_like(prior_src)

    def update(self, d, secs):
        k = 0.5 ** (secs / self.hl)
        self.cnt = self.cnt * k + d["spawned"]
        self.T = self.T * k + secs
        self.left = self.left * k + d["left"]
        self.inn = self.inn * k + d["entered"] + d["spawned"]

    def src(self):
        return (self.cnt + self.ps * self.t0) / (self.T + self.t0)

    def sink(self):
        return np.clip((self.left + self.pk * self.n0) / (self.inn + self.n0), 0, 1)


# --------------------------------------------------------------------------
# (a) matrix
# --------------------------------------------------------------------------

def per_pulse_rows(topo, eps, prior=None):
    """Per episode and pulse: counter deltas, stocks (estimated with the
    online matrix, and oracle), fills, the matrix state before the pulse."""
    from src.simulation.turning import TurningMatrix, counter_delta
    out = []
    for ep in eps:
        tm = TurningMatrix(topo, prior=prior)
        snaps = ep["snaps"]
        rows = []
        stock_est = [None] * len(snaps)
        for k in range(len(snaps) - 1):
            d = counter_delta(snaps[k]["counters"], snaps[k + 1]["counters"])
            ls = tm.lane_share()
            se0 = stock_totals(topo, snaps[k], ls, False)
            se1 = stock_totals(topo, snaps[k + 1], ls, False)
            so0 = stock_totals(topo, snaps[k], ls, True)
            so1 = stock_totals(topo, snaps[k + 1], ls, True)
            lm = tm.lm_counts_from(d["crossed_lane"])
            arr_est = np.maximum(d["crossed"] + se1 - se0, 0)
            rows.append({"k": k, "d": d, "lm": lm, "se0": se0, "se1": se1, "so0": so0, "so1": so1,
                         "arr_est": arr_est, "fill0": fill(topo, snaps[k]),
                         "share_before": tm.dir_share(), "share_fast": tm.dir_share("fast"),
                         "share_slow": tm.dir_share("slow"), "lane_share_before": ls})
            tm.update(lm, arr_est, PULSE)
        out.append({"ep": ep, "rows": rows, "tm": tm})
    return out


def shares_in(topo, counts):
    tot = np.bincount(topo.mv_from, counts, minlength=topo.n_dirs)[topo.mv_from]
    return np.where(tot > 0, counts / np.where(tot > 0, tot, 1), np.nan), tot


def matrix_section(topo, data):
    multi = np.bincount(topo.mv_from, minlength=topo.n_dirs)[topo.mv_from] >= 2
    res = {}
    # crossed vs intention vs truth (chosen at entry), per approach-pulse
    errs = {"crossed": [], "intention_est": [], "intention_oracle": []}
    wts = []
    blocked = {"crossed": [], "intention_est": [], "intention_oracle": []}
    for e in data:
        for r in e["rows"]:
            truth = r["d"]["chosen"]
            ts, tot = shares_in(topo, truth)
            ok = multi & (tot >= 10)
            cands = {"crossed": r["d"]["crossed"], "intention_est": r["arr_est"],
                     "intention_oracle": np.maximum(r["d"]["crossed"] + r["so1"] - r["so0"], 0)}
            grow = (r["so1"] - r["so0"]) >= 3
            for name, c in cands.items():
                s, _ = shares_in(topo, c)
                good = ok & ~np.isnan(s)
                errs[name].append(np.abs(s - ts)[good])
                blocked[name].append((s - ts)[good & grow])
            wts.append(tot[ok & ~np.isnan(shares_in(topo, r["d"]["crossed"])[0])])
    res["share_mae_vs_entry_truth"] = {k: float(np.mean(np.concatenate(v))) for k, v in errs.items()}
    res["blocked_movements_bias"] = {
        k: {"mean_share_bias": float(np.mean(np.concatenate(v))), "n": int(len(np.concatenate(v)))}
        for k, v in blocked.items()}

    # stability between pulses: overdispersion of per-pulse counts around
    # the episode's own shares (truth = chosen); 1 = pure sampling noise
    def overdispersion(groups_counts):
        chi, df = 0.0, 0
        for C in groups_counts:  # C: [pulses, movements] for one approach
            C = C[C.sum(axis=1) > 0]
            if len(C) < 2:
                continue
            p = C.sum(axis=0) / C.sum()
            keep = p > 0
            if keep.sum() < 2:
                continue
            n = C.sum(axis=1, keepdims=True)
            E = n * p[keep]
            chi += float((((C[:, keep] - E) ** 2) / E).sum())
            df += (len(C) - 1) * (keep.sum() - 1)
        return chi / max(df, 1), df

    dirs_multi = [d for d in range(topo.n_dirs) if (topo.mv_from == d).sum() >= 2]
    mv_of = {d: np.nonzero(topo.mv_from == d)[0] for d in dirs_multi}
    for name in ("chosen", "crossed"):
        gc = []
        dev = []
        for e in data:
            M = np.array([r["d"][name] for r in e["rows"]])  # pulses × mv
            for d in dirs_multi:
                C = M[:, mv_of[d]]
                if C.sum() >= 50:
                    gc.append(C)
                    p = C.sum(axis=0) / C.sum()
                    n = C.sum(axis=1)
                    for row, nn in zip(C, n):
                        if nn >= 10:
                            dev.append(np.abs(row / nn - p).sum() / 2)
        phi, df = overdispersion(gc)
        res[f"pulse_stability_{name}"] = {"overdispersion": phi, "df": df,
                                          "mean_total_variation": float(np.mean(dev))}
    # between seeds (episode totals; demand scale differs per seed)
    gc = []
    tvs = []
    for d in dirs_multi:
        C = np.array([np.sum([r["d"]["chosen"][mv_of[d]] for r in e["rows"]], axis=0) for e in data])
        if C.sum() >= 200:
            gc.append(C)
            p = C.sum(axis=0) / C.sum()
            for row in C:
                if row.sum() >= 50:
                    tvs.append(np.abs(row / row.sum() - p).sum() / 2)
    phi, df = overdispersion(gc)
    res["seed_stability_chosen"] = {"overdispersion": phi, "df": df,
                                    "mean_total_variation": float(np.mean(tvs)),
                                    "n_approaches": len(gc)}
    # lane level (crossed by lane of origin), between pulses
    gc = []
    lanes_multi = [la for la in range(topo.n_lanes) if topo.lane_ncand[la] >= 2]
    lm_of = {la: np.nonzero(topo.lm_lane == la)[0] for la in lanes_multi}
    for e in data:
        M = np.array([r["lm"] for r in e["rows"]])
        for la in lanes_multi:
            C = M[:, lm_of[la]]
            if C.sum() >= 50:
                gc.append(C)
    phi, df = overdispersion(gc)
    res["lane_pulse_stability_crossed"] = {"overdispersion": phi, "df": df}

    # memory: predict next pulse's entry shares (log-loss per vehicle, TV)
    mem = {}
    for which in ("share_fast", "share_slow", "share_before"):
        ll, tv, n = 0.0, [], 0.0
        for e in data:
            for r in e["rows"]:
                if r["k"] < 1:
                    continue
                truth = r["d"]["chosen"]
                _, tot = shares_in(topo, truth)
                ok = multi & (tot >= 10)
                p = np.clip(r[which], 1e-3, 1)
                ll -= float((truth[ok] * np.log(p[ok])).sum())
                n += float(truth[ok].sum())
                ts, _ = shares_in(topo, truth)
                tv.append(np.abs(ts - r[which])[ok])
        mem[which.replace("share_", "")] = {"logloss_per_veh": ll / max(n, 1),
                                            "share_mae": float(np.mean(np.concatenate(tv)))}
    res["memory_next_pulse"] = mem
    return res


def fit_logit(topo, groups, beta_grid=None):
    """Conditional logit with a fixed effect per movement and one β on the
    exit fill: p(m | approach-pulse) ∝ exp(a_m − β x). `groups`: list of
    (movements, counts, x). Profile likelihood over β (a by iterative
    scaling). Returns β, se (curvature), LR stat vs β=0, n groups."""
    mv = np.concatenate([g[0] for g in groups])
    c = np.concatenate([g[1] for g in groups]).astype(float)
    x = np.concatenate([g[2] for g in groups])
    gid = np.concatenate([np.full(len(g[0]), i) for i, g in enumerate(groups)])
    ng = len(groups)
    n_g = np.bincount(gid, c, minlength=ng)
    uniq, mi = np.unique(mv, return_inverse=True)
    C_m = np.bincount(mi, c, minlength=len(uniq))
    live = C_m[mi] > 0
    mv, c, x, gid, mi = mv[live], c[live], x[live], gid[live], mi[live]

    starts = np.r_[0, np.nonzero(np.diff(gid))[0] + 1]
    reps = np.diff(np.r_[starts, len(gid)])

    def expw(u):
        return np.exp(u - np.repeat(np.maximum.reduceat(u, starts), reps))

    def profile(beta, a=None):
        a = np.zeros(len(uniq)) if a is None else a.copy()
        for _ in range(200):
            w = expw(a[mi] - beta * x)
            z = np.bincount(gid, w, minlength=ng)
            p = w / z[gid]
            E = np.bincount(mi, n_g[gid] * p, minlength=len(uniq))
            step = np.log(np.where(C_m > 0, C_m, 1) / np.where(E > 0, E, 1))
            step[C_m == 0] = 0
            a += step
            if np.abs(step).max() < 1e-7:
                break
        w = expw(a[mi] - beta * x)
        z = np.bincount(gid, w, minlength=ng)
        p = w / z[gid]
        return float((c * np.log(np.maximum(p, 1e-300))).sum()), a

    lo, hi = -5.0, 15.0
    gr = (np.sqrt(5) - 1) / 2
    a1, a2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
    f1, f2 = profile(a1)[0], profile(a2)[0]
    for _ in range(60):
        if f1 > f2:
            hi, a2, f2 = a2, a1, f1
            a1 = hi - gr * (hi - lo)
            f1 = profile(a1)[0]
        else:
            lo, a1, f1 = a1, a2, f2
            a2 = lo + gr * (hi - lo)
            f2 = profile(a2)[0]
        if hi - lo < 1e-4:
            break
    b = (lo + hi) / 2
    ll, a_hat = profile(b)
    h = 0.02
    llp, llm = profile(b + h, a_hat)[0], profile(b - h, a_hat)[0]
    curv = -(llp - 2 * ll + llm) / h ** 2
    se = float(1 / np.sqrt(curv)) if curv > 0 else float("nan")
    ll0 = profile(0.0, a_hat)[0]
    return {"beta": float(b), "se": se, "lr": float(2 * (ll - ll0)), "n_groups": ng,
            "n_veh": float(c.sum())}


def fit_mixture(groups_pref, f):
    """p = (1−f)π + f π e^{−βx}/Σ π e^{−βx}, π = slow-memory shares; 1-D in β."""
    def ll(beta):
        tot = 0.0
        for mv, cnt, x, pi in groups_pref:
            w = pi * np.exp(-beta * x)
            p = (1 - f) * pi + f * w / max(w.sum(), 1e-12)
            tot += float((cnt * np.log(np.maximum(p, 1e-12))).sum())
        return tot
    grid = np.linspace(-5, 20, 101)
    vals = [ll(b) for b in grid]
    i = int(np.argmax(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    for _ in range(40):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if ll(m1) > ll(m2):
            hi = m2
        else:
            lo = m1
    b = (lo + hi) / 2
    h = 0.05
    curv = -(ll(b + h) - 2 * ll(b) + ll(b - h)) / h ** 2
    return {"f": f, "beta": float(b), "se": float(1 / np.sqrt(curv)) if curv > 0 else float("nan"),
            "lr": float(2 * (ll(b) - ll(0.0)))}


def beta_section(topo, data, prior_share):
    res = {}
    multi_dirs = [d for d in range(topo.n_dirs) if (topo.mv_from == d).sum() >= 2]
    mv_of = {d: np.nonzero(topo.mv_from == d)[0] for d in multi_dirs}

    def groups_for(name, eps, dirs=None):
        g = []
        for e in eps:
            for r in e["rows"]:
                cnt = r["d"][name]
                x = r["fill0"][topo.mv_to]
                for d in (multi_dirs if dirs is None else dirs):
                    ms = mv_of[d]
                    if cnt[ms].sum() >= 1:
                        g.append((ms, cnt[ms], x[ms]))
        return g

    for name in ("chosen", "crossed"):
        res[f"global_{name}"] = fit_logit(topo, groups_for(name, data))
    # cluster bootstrap over episodes (chosen)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(30):
        idx = rng.integers(0, len(data), len(data))
        boots.append(fit_logit(topo, groups_for("chosen", [data[i] for i in idx]))["beta"])
    res["global_chosen"]["bootstrap_sd"] = float(np.std(boots))
    res["global_chosen"]["bootstrap_ci90"] = [float(np.percentile(boots, 5)), float(np.percentile(boots, 95))]
    # fill variation actually seen (is there signal to fit?)
    xs = np.concatenate([r["fill0"][topo.mv_to[np.concatenate([mv_of[d] for d in multi_dirs])]]
                         for e in data for r in e["rows"]])
    res["exit_fill_percentiles"] = [float(v) for v in np.percentile(xs, [10, 50, 90, 99])]
    # mixture with the slow memory as preference, reactive fraction f
    gp = []
    for e in data:
        for r in e["rows"]:
            cnt = r["d"]["chosen"]
            x = r["fill0"][topo.mv_to]
            for d in multi_dirs:
                ms = mv_of[d]
                if cnt[ms].sum() >= 1:
                    pi = np.clip(prior_share[ms], 1e-4, 1)
                    gp.append((ms, cnt[ms], x[ms], pi / pi.sum()))
    res["mixture"] = [fit_mixture(gp, f) for f in (0.2, 1.0)]
    # per node (signalised + busiest unsignalised), shrunk to the global β
    nodes = {}
    for d in multi_dirs:
        nodes.setdefault(int(topo.dir_exit[d]), []).append(d)
    per = []
    for n, ds in nodes.items():
        g = groups_for("chosen", data, ds)
        if len(g) < 40 or sum(x[1].sum() for x in g) < 300:
            continue
        f = fit_logit(topo, g)
        if np.isfinite(f["se"]) and f["se"] < 50:
            per.append((n, f["beta"], f["se"], f["n_veh"]))
    bg = res["global_chosen"]["beta"]
    if per:
        b = np.array([p[1] for p in per])
        se = np.array([p[2] for p in per])
        tau2 = max(0.0, float(np.var(b) - np.mean(se ** 2)))
        w = tau2 / (tau2 + se ** 2) if tau2 > 0 else np.zeros_like(se)
        shrunk = w * b + (1 - w) * bg
        res["per_node"] = {"n_nodes": len(per), "tau": float(np.sqrt(tau2)),
                           "raw_beta_sd": float(np.std(b)), "mean_se": float(np.mean(se)),
                           "shrunk_beta_range": [float(shrunk.min()), float(shrunk.max())],
                           "mean_weight_on_node": float(np.mean(w)),
                           "n_significant_raw": int(np.sum(np.abs(b - bg) > 2 * se))}
    return res


# --------------------------------------------------------------------------
# (b) mini simulator
# --------------------------------------------------------------------------

def capacities(topo, train, window=30.0, q=0.95):
    from src.simulation.turning import SAT_FLOW_LANE
    peak = np.zeros(topo.n_mv)
    for ep in train:
        log = np.array(ep["box_log"])
        if len(log) == 0:
            continue
        t, mv = log[:, 0], log[:, 2].astype(int)
        t0, t1 = t.min(), t.max()
        nb = int((t1 - t0) // 10)
        for off in (0.0, 10.0, 20.0):
            b = ((t - t0 - off) // window).astype(int)
            ok = b >= 0
            M = np.zeros((nb // 3 + 2, topo.n_mv))
            np.add.at(M, (b[ok], mv[ok]), 1)
            peak = np.maximum(peak, np.quantile(M, q, axis=0) / window)
    # never below a quarter lane of saturation flow on signalised movements
    floor = np.where(topo.mv_ctrl >= 0, 0.25 * SAT_FLOW_LANE, 0.05)
    return np.maximum(peak, floor)


def eval_mini(topo, params, data, horizons=(1, 2, 3), beta=0.0, oracle=False, delay_coef=None,
              collect_train=False, rates_prior=None):
    """Run the mini simulator from every pulse start and compare."""
    from src.simulation.turning import MiniSim, state_from_snapshot
    from dataclasses import replace
    H = max(horizons)
    rows = {h: [] for h in horizons}
    for e in data:
        snaps = e["ep"]["snaps"]
        rates = Rates(*rates_prior)
        for k, r in enumerate(e["rows"]):
            p = replace(params, src=rates.src(), sink=rates.sink(), beta=beta)
            mini = MiniSim(topo, p)

            class _TM:   # the online matrix as it was before pulse k
                def lane_share(self_inner):
                    return r["lane_share_before"]

                def dir_share(self_inner):
                    return r["share_before"]
            st = state_from_snapshot(topo, _TM(), p, snaps[k]["intent"], snaps[k]["ds"],
                                     snaps[k]["sig"], snaps[k]["plans"], oracle=oracle,
                                     horizon_s=H * PULSE)
            steps = min(H, len(snaps) - 1 - k)
            plans_at = {PULSE * j: {c: g for c, g in enumerate(snaps[k + j]["set_plan"])}
                        for j in range(steps)}
            out = mini.run(st, steps * PULSE, PULSE, plans_at)["reports"]
            occ0 = np.asarray(snaps[k]["ds"]["occ_stopped_m"]) + np.asarray(snaps[k]["ds"]["occ_moving_m"])
            for h in horizons:
                if h > steps:
                    continue
                s1, s0 = snaps[k + h], snaps[k + h - 1]
                occ = np.asarray(s1["ds"]["occ_stopped_m"]) + np.asarray(s1["ds"]["occ_moving_m"])
                spill_true = (s1["spill_s"] - s0["spill_s"]) > 0
                prev_spill = (snaps[k]["spill_s"] - snaps[k - 1]["spill_s"]) > 0 if k > 0 else None
                rep = out[h - 1]
                left_true = float(np.sum(s1["counters"]["left"]) - np.sum(s0["counters"]["left"]))
                rows[h].append({
                    "occ": occ, "occ_pred": rep["occ_m"], "occ0": occ0,
                    "spill": spill_true, "spill_pred": rep["spill"], "spill_ratio": rep["spill_ratio"],
                    "spill_prev": prev_spill,
                    "exits": left_true, "exits_pred": rep["exits"],
                    "delay": s1["total_delay_s"] - s0["total_delay_s"],
                    "dq": rep["delay_q"], "dm": rep["delay_m"],
                })
            rates.update(r["d"], PULSE)
    return rows


def summarise_mini(topo, rows, delay_coef, theta=None):
    res = {}
    sig = np.isin(topo.dir_exit, topo.ctrl_node)
    has = topo.dir_storage > 0
    for h, rs in rows.items():
        if not rs:
            continue
        occ = np.array([r["occ"] for r in rs])
        pred = np.array([r["occ_pred"] for r in rs])
        occ0 = np.array([r["occ0"] for r in rs])
        out = {}
        for name, mask in (("all_dirs", has), ("signalised_approaches", has & sig)):
            y, yp, y0 = occ[:, mask].ravel(), pred[:, mask].ravel(), occ0[:, mask].ravel()
            out[name] = {
                "mae_m": float(np.mean(np.abs(yp - y))), "r2": r2(y, yp),
                "persistence_mae_m": float(np.mean(np.abs(y0 - y))), "persistence_r2": r2(y, y0),
                "r2_change": r2(y - y0, yp - y0), "corr_change": corr(y - y0, yp - y0),
                "mean_occ_m": float(y.mean()),
            }
        # spillback on approaches ending at a node with storage
        m = has & (topo.dir_exit >= 0)
        st = np.array([r["spill"][m] for r in rs]).ravel()
        if theta is None:
            sp = np.array([r["spill_pred"][m] for r in rs]).ravel()
        else:
            sp = np.array([r["spill_ratio"][m] >= theta for r in rs]).ravel()
        tp, fp_, fn = np.sum(sp & st), np.sum(sp & ~st), np.sum(~sp & st)
        out["spillback"] = {"base_rate": float(st.mean()), "accuracy": float(np.mean(sp == st)),
                            "precision": float(tp / max(tp + fp_, 1)), "recall": float(tp / max(tp + fn, 1))}
        prev = [r for r in rs if r["spill_prev"] is not None]
        if prev:
            st2 = np.array([r["spill"][m] for r in prev]).ravel()
            pp = np.array([r["spill_prev"][m] for r in prev]).ravel()
            tp, fp_, fn = np.sum(pp & st2), np.sum(pp & ~st2), np.sum(~pp & st2)
            out["spillback_persistence"] = {"accuracy": float(np.mean(pp == st2)),
                                            "precision": float(tp / max(tp + fp_, 1)),
                                            "recall": float(tp / max(tp + fn, 1))}
        ex = np.array([r["exits"] for r in rs])
        exp_ = np.array([r["exits_pred"] for r in rs])
        out["exits"] = {"mean_true": float(ex.mean()), "mean_pred": float(exp_.mean()),
                        "mape": float(np.mean(np.abs(exp_ - ex) / ex)), "corr": corr(ex, exp_)}
        dl = np.array([r["delay"] for r in rs])
        dp = delay_coef[0] * np.array([r["dq"] for r in rs]) + delay_coef[1] * np.array([r["dm"] for r in rs])
        out["delay"] = {"mean_true_veh_h": float(dl.mean() / 3600), "mape": float(np.mean(np.abs(dp - dl) / dl)),
                        "r2": r2(dl, dp), "corr": corr(dl, dp)}
        res[f"h{h}"] = out
    return res


def fit_delay(rows):
    rs = rows[1]
    A = np.array([[r["dq"], r["dm"]] for r in rs])
    y = np.array([r["delay"] for r in rs])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return [float(coef[0]), float(coef[1])]


def fit_theta(topo, rows):
    m = (topo.dir_storage > 0) & (topo.dir_exit >= 0)
    st = np.array([r["spill"][m] for r in rows[1]]).ravel()
    ratio = np.array([r["spill_ratio"][m] for r in rows[1]]).ravel()
    best = (0, 1.0)
    for th in np.linspace(0.2, 2.0, 37):
        sp = ratio >= th
        tp, fp_, fn = np.sum(sp & st), np.sum(sp & ~st), np.sum(~sp & st)
        f1 = 2 * tp / max(2 * tp + fp_ + fn, 1)
        if f1 > best[0]:
            best = (f1, float(th))
    return best[1]


# --------------------------------------------------------------------------
# (c) parallel scenarios
# --------------------------------------------------------------------------

def scenario_section(topo, test_data, params, rates_prior, delay_coef):
    from dataclasses import replace
    from src.simulation.turning import MiniSim, state_from_snapshot
    H = 3
    in_dirs = {n: np.nonzero(topo.dir_exit == n)[0] for n in np.unique(topo.dir_exit)}
    out_dirs = {n: np.nonzero(topo.dir_entry == n)[0] for n in np.unique(topo.dir_entry)}
    rec = []          # per (state, node)
    states = []       # per state
    det_ok = True
    same_rng_diffs = []
    for e in test_data:
        ep = e["ep"]
        snaps = ep["snaps"]
        rates = Rates(*rates_prior)
        by_k = {s["k"]: s for s in ep["scen"]}
        for k, r in enumerate(e["rows"]):
            if k in by_k:
                sc = by_k[k]
                runs = sc["runs"]
                cur = [list(p[1]) if p[1] is not None else list(p[0]) for p in snaps[k]["plans"]]

                def G(outs, h, wait=False):
                    v = outs[h]["total_delay_s"] - outs[0]["total_delay_s"]
                    if wait:
                        v += outs[h]["entry_wait_s"] - outs[0]["entry_wait_s"]
                    return v
                a, b = runs["det_a"], runs["det_b"]
                det_ok &= all(x["total_delay_s"] == y["total_delay_s"] and np.array_equal(x["occ"], y["occ"])
                              for x, y in zip(a, b))
                R = len(sc["seeds"])
                # mini simulator from this state
                p = replace(params, src=rates.src(), sink=rates.sink())
                mini = MiniSim(topo, p)

                class _TM:
                    def lane_share(self_inner):
                        return r["lane_share_before"]

                    def dir_share(self_inner):
                        return r["share_before"]
                st = state_from_snapshot(topo, _TM(), p, snaps[k]["intent"], snaps[k]["ds"],
                                         snaps[k]["sig"], snaps[k]["plans"], horizon_s=H * PULSE)

                def mrun(chg):
                    rep = mini.run(st, H * PULSE, PULSE, {0: chg} if chg else None)["reports"]
                    dl = np.cumsum([delay_coef[0] * x["delay_q"] + delay_coef[1] * x["delay_m"] for x in rep])
                    return dl, [x["occ_m"] for x in rep]
                mb = mrun({})
                st_rec = {"k": k, "seed": ep["seed"], "chaos": {}, "add": {}}
                for h in range(1, H + 1):
                    base = np.array([G(runs[("base", rr)], h) for rr in range(R)])
                    st_rec["chaos"][h] = float(np.std(base, ddof=1))
                    allv = np.array([G(runs[("all", rr)], h) for rr in range(R)]) - base
                    singles = {c: np.array([G(runs[("single", c, rr)], h) for rr in range(R)]) - base
                               for c in sc["changes"]}
                    loo = {c: np.array([G(runs[("all", rr)], h) - G(runs[("loo", c, rr)], h) for rr in range(R)])
                           for c in sc["changes"]}
                    m_all = mrun({c: g for c, (_, _, g) in sc["changes"].items()})[0][h - 1] - mb[0][h - 1]
                    m_single = {c: mrun({c: g})[0][h - 1] - mb[0][h - 1] for c, (_, _, g) in sc["changes"].items()}
                    st_rec["add"][h] = {"all": float(allv.mean()), "all_se": float(allv.std(ddof=1) / np.sqrt(R)),
                                        "sum_single": float(sum(v.mean() for v in singles.values())),
                                        "sum_single_se": float(np.sqrt(sum(v.var(ddof=1) for v in singles.values()) / R)),
                                        "mini_all": float(m_all), "mini_sum": float(sum(m_single.values()))}
                    for c, (stage, delta, g) in sc["changes"].items():
                        node = int(topo.ctrl_node[c])
                        local = np.r_[in_dirs.get(node, []), out_dirs.get(node, [])].astype(int)
                        occ_real = np.mean([runs[("single", c, rr)][h]["occ"][local] - runs[("base", rr)][h]["occ"][local]
                                            for rr in range(R)], axis=0)
                        mo = mrun({c: g})
                        occ_pred = mo[1][h - 1][local] - mb[1][h - 1][local]
                        same = G(runs[("single_same", c)], h) - G(runs["det_a"], h)
                        if h == 1:
                            same_rng_diffs.append(same)
                        rec.append({"k": k, "seed": ep["seed"], "c": c, "h": h, "delta": delta, "stage": stage,
                                    "real": float(singles[c].mean()), "real_se": float(singles[c].std(ddof=1) / np.sqrt(R)),
                                    "real_same_rng": float(same),
                                    "loo": float(loo[c].mean()), "loo_se": float(loo[c].std(ddof=1) / np.sqrt(R)),
                                    "pred": float(m_single[c]),
                                    "occ_real": occ_real.tolist(), "occ_pred": occ_pred.tolist(),
                                    "chaos": st_rec["chaos"][h]})
                states.append(st_rec)
            rates.update(r["d"], PULSE)
    res = {"determinism_identical": bool(det_ok), "n_states": len(states), "n_changes": len(rec) // 3}
    for h in (1, 2, 3):
        rr = [x for x in rec if x["h"] == h]
        real = np.array([x["real"] for x in rr])
        se = np.array([x["real_se"] for x in rr])
        pred = np.array([x["pred"] for x in rr])
        chaos = np.array([x["chaos"] for x in rr])
        same = np.array([x["real_same_rng"] for x in rr])
        loo = np.array([x["loo"] for x in rr])
        detect = np.abs(real) > 2 * se
        occ_r = np.concatenate([x["occ_real"] for x in rr])
        occ_p = np.concatenate([x["occ_pred"] for x in rr])
        big = np.abs(occ_r) > 5
        add = [s["add"][h] for s in states]
        a_all = np.array([x["all"] for x in add])
        a_sum = np.array([x["sum_single"] for x in add])
        res[f"h{h}"] = {
            "chaos_sd_veh_s": float(np.mean(chaos)),
            "chaos_sd_rel_pulse_delay": None,
            "real_effect_abs_mean_veh_s": float(np.mean(np.abs(real))),
            "real_effect_se_mean": float(np.mean(se)),
            "snr_effect_over_chaos": float(np.mean(np.abs(real) / chaos)),
            "share_detectable_2se": float(np.mean(detect)),
            "same_rng_vs_crn_corr": corr(same, real),
            "same_rng_abs_mean": float(np.mean(np.abs(same))),
            "pred_corr": corr(pred, real), "pred_spearman": spearman(pred, real),
            "sign_agree_all": float(np.mean(np.sign(pred) == np.sign(real))),
            "sign_agree_detectable": float(np.mean(np.sign(pred[detect]) == np.sign(real[detect]))) if detect.any() else None,
            "n_detectable": int(detect.sum()),
            "pred_abs_mean": float(np.mean(np.abs(pred))),
            "occ_local_corr": corr(occ_p, occ_r), "occ_local_corr_big": corr(occ_p[big], occ_r[big]),
            "occ_local_sign_big": float(np.mean(np.sign(occ_p[big]) == np.sign(occ_r[big]))) if big.any() else None,
            "occ_local_n_big": int(big.sum()),
            "additivity_corr": corr(a_sum, a_all),
            "additivity_slope": float(np.polyfit(a_sum, a_all, 1)[0]) if len(add) > 2 else None,
            "additivity_mean_abs_gap": float(np.mean(np.abs(a_all - a_sum))),
            "additivity_mean_abs_all": float(np.mean(np.abs(a_all))),
            "additivity_gap_se": float(np.mean([np.hypot(x["all_se"], x["sum_single_se"]) for x in add])),
            "mini_additivity_corr": corr([x["mini_sum"] for x in add], [x["mini_all"] for x in add]),
            "loo_vs_single_corr": corr(loo, real),
        }
    res["records"] = [{k: v for k, v in x.items() if k not in ("occ_real", "occ_pred")} for x in rec]
    res["states"] = states
    return res


# --------------------------------------------------------------------------

def main():
    import time
    from src.simulation.turning import MiniParams, TurningMatrix
    t0 = time.time()
    topo = topology()
    train, test = load("train"), load("test")
    print(f"{len(train)} train, {len(test)} test episodes", flush=True)
    res = {"episodes": {"train": [(e["seed"], e["scale"]) for e in train],
                        "test": [(e["seed"], e["scale"]) for e in test]}}
    # slow memory (prior) from training
    tr = per_pulse_rows(topo, train)
    prior = TurningMatrix(topo)
    for e in tr:
        prior.slow_lm += e["tm"].slow_lm
        prior.slow_mv += e["tm"].slow_mv
    te = per_pulse_rows(topo, test, prior=prior)
    print("rows", time.time() - t0, flush=True)

    res["matrix"] = matrix_section(topo, tr + te)
    print("matrix", time.time() - t0, flush=True)
    res["beta"] = beta_section(topo, tr + te, prior.dir_share("slow"))
    print("beta", time.time() - t0, json.dumps(res["beta"]["global_chosen"]), flush=True)

    # mini simulator calibration on training
    T = sum(e["snaps"][-1]["time"] - e["snaps"][0]["time"] for e in train)
    tot = lambda key: sum(np.asarray(e["snaps"][-1]["counters"][key], float) - np.asarray(e["snaps"][0]["counters"][key], float) for e in train)
    prior_src = tot("spawned") / T
    prior_sink = np.clip(tot("left") / np.maximum(tot("entered") + tot("spawned"), 1), 0, 1)
    rates_prior = (prior_src, prior_sink)
    cap = capacities(topo, train)
    calib = {}
    best = None
    for sf in (0.5, 0.7, 0.9):
        p = MiniParams(cap=cap, src=prior_src, sink=prior_sink, speed_factor=sf)
        rows = eval_mini(topo, p, tr, horizons=(1,), rates_prior=rates_prior)
        occ = np.array([r["occ"] for r in rows[1]])
        pred = np.array([r["occ_pred"] for r in rows[1]])
        mae = float(np.mean(np.abs(occ - pred)))
        calib[f"speed_factor_{sf}"] = mae
        if best is None or mae < best[0]:
            best = (mae, sf, rows)
    sf, rows = best[1], best[2]
    delay_coef = fit_delay(rows)
    theta = fit_theta(topo, rows)
    params = MiniParams(cap=cap, src=prior_src, sink=prior_sink, speed_factor=sf, spill_theta=theta)
    res["mini_calibration"] = {"occ_mae_by_speed_factor": calib, "speed_factor": sf,
                               "delay_coef": delay_coef, "spill_theta": theta,
                               "cap_veh_h_signalised_median": float(np.median(cap[topo.mv_ctrl >= 0]) * 3600)}
    print("calib", time.time() - t0, res["mini_calibration"], flush=True)

    # timing of one pulse
    from src.simulation.turning import MiniSim, state_from_snapshot
    import time as _t
    e0 = te[0]
    r0 = e0["rows"][5]

    class _TM:
        def lane_share(self):
            return r0["lane_share_before"]

        def dir_share(self):
            return r0["share_before"]
    s5 = e0["ep"]["snaps"][5]
    t1 = _t.perf_counter()
    stt = state_from_snapshot(topo, _TM(), params, s5["intent"], s5["ds"], s5["sig"], s5["plans"], horizon_s=180)
    t2 = _t.perf_counter()
    MiniSim(topo, params).run(stt, 180, 180)
    t3 = _t.perf_counter()
    res["mini_timing_ms"] = {"state": (t2 - t1) * 1e3, "one_pulse": (t3 - t2) * 1e3}

    beta_hat = res["beta"]["global_chosen"]["beta"]
    variants = {"estimated": dict(beta=0.0, oracle=False), "oracle_intention": dict(beta=0.0, oracle=True),
                "with_congestion_beta": dict(beta=beta_hat, oracle=False)}
    res["mini"] = {}
    for name, kw in variants.items():
        rows = eval_mini(topo, params, te, rates_prior=rates_prior, **kw)
        res["mini"][name] = summarise_mini(topo, rows, delay_coef)
        print("mini", name, time.time() - t0, flush=True)

    res["scenarios"] = scenario_section(topo, te, params, rates_prior, delay_coef)
    pulse_delay = np.mean([s["total_delay_s"] for e in test for s in e["snaps"][1:]]) and \
        np.mean([e["snaps"][k + 1]["total_delay_s"] - e["snaps"][k]["total_delay_s"] for e in test for k in range(len(e["snaps"]) - 1)])
    res["pulse_delay_mean_veh_s"] = float(pulse_delay)
    for h in (1, 2, 3):
        res["scenarios"][f"h{h}"]["chaos_sd_rel_pulse_delay"] = res["scenarios"][f"h{h}"]["chaos_sd_veh_s"] / (h * pulse_delay)
    print("scenarios", time.time() - t0, flush=True)
    RESULT.write_text(json.dumps(res, indent=1, default=float))
    print("wrote", RESULT)


def plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = json.loads(RESULT.read_text())
    IMG.mkdir(parents=True, exist_ok=True)
    sc = res["scenarios"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for h, ax in zip((1, 2, 3), axes):
        rr = [x for x in sc["records"] if x["h"] == h]
        real = np.array([x["real"] for x in rr]) / 3600
        se = np.array([x["real_se"] for x in rr]) / 3600
        pred = np.array([x["pred"] for x in rr]) / 3600
        det = np.abs(real) > 2 * se
        ax.errorbar(pred[~det], real[~det], yerr=se[~det], fmt="o", ms=3, color="#9aa5b1", alpha=.6,
                    label="no distinguible del ruido")
        ax.errorbar(pred[det], real[det], yerr=se[det], fmt="o", ms=4, color="#1f5fa8", label="efecto > 2 e.e.")
        ax.axhline(0, color="#555", lw=.6)
        ax.axvline(0, color="#555", lw=.6)
        ax.set_title(f"{h} pulso{'s' if h > 1 else ''}: r = {sc[f'h{h}']['pred_corr']:.2f}")
        ax.set_xlabel("Δ demora predicha (veh·h)")
        if h == 1:
            ax.set_ylabel("Δ demora real, media de 4 futuros (veh·h)")
            ax.legend(fontsize=8)
    fig.suptitle("Escenarios paralelos: ±5 s en un verde de un nodo")
    fig.tight_layout()
    fig.savefig(IMG / "06-escenarios-predicho-vs-real.png", dpi=110)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for h, ax in zip((1, 2, 3), axes):
        add = [s["add"][str(h)] for s in sc["states"]]
        a = np.array([x["all"] for x in add]) / 3600
        s = np.array([x["sum_single"] for x in add]) / 3600
        ax.scatter(s, a, s=14, color="#1f5fa8")
        lim = max(np.abs(a).max(), np.abs(s).max()) * 1.1
        ax.plot([-lim, lim], [-lim, lim], color="#999", lw=.8)
        ax.set_title(f"{h} pulso{'s' if h > 1 else ''}: r = {sc[f'h{h}']['additivity_corr']:.2f}")
        ax.set_xlabel("suma de efectos individuales (veh·h)")
        if h == 1:
            ax.set_ylabel("efecto de los 6 cambios a la vez (veh·h)")
    fig.suptitle("Aditividad de los cambios por nodo")
    fig.tight_layout()
    fig.savefig(IMG / "06-aditividad.png", dpi=110)
    plt.close(fig)

    mini = res["mini"]["estimated"]
    fig, ax = plt.subplots(figsize=(6, 4))
    hs = [1, 2, 3]
    ax.plot(hs, [mini[f"h{h}"]["all_dirs"]["mae_m"] for h in hs], "o-", label="mini simulador")
    ax.plot(hs, [mini[f"h{h}"]["all_dirs"]["persistence_mae_m"] for h in hs], "s--", label="persistencia")
    ax.set_xticks(hs)
    ax.set_xlabel("pulsos adelante (180 s)")
    ax.set_ylabel("error medio de ocupación por calle (m)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMG / "06-mini-ocupacion.png", dpi=110)
    plt.close(fig)
    print("plots in", IMG)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "plots":
        plots()
    else:
        main()
