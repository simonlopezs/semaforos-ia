#!/usr/bin/env python3
"""
Improved predictor on Aguirre / Ruta 5: new mini physics (gap acceptance,
queues with space, link transmission) + learned residual (ensemble), against
persistence and the old mini simulator
(docs/investigacion/06-matriz-virajes-mini-simulador.md, «Predictora mejorada»).

    PYTHONPATH=build/core-dev .venv/bin/python predictor_study.py calibrate
    PYTHONPATH=build/core-dev .venv/bin/python predictor_study.py dataset
    PYTHONPATH=build/core-dev .venv/bin/python predictor_study.py train
    PYTHONPATH=build/core-dev .venv/bin/python predictor_study.py evaluate
    python3 predictor_study.py plots

Data: build/turning/{train,test}-*.pkl (turning_study.py collect) plus more
training episodes in build/turning-extra/ (same protocol, seeds 107+).
Training episodes only for calibration and the residual; test episodes
(201–206) and their parallel scenarios only for the evaluation.
Outputs: build/predictor/ (calibration, dataset, models),
results/predictor-study-aguirre.json.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import turning_analysis as ta
from src.simulation.mini_physics import (
    PhysParams,
    PhysSim,
    build_net,
    calibrate_travel_time,
    movement_green_fast,
    phys_state,
)

PULSE = 180
H = 3
OUT = Path("build/predictor")
EXTRA = Path("build/turning-extra")
RESULT = Path("results/predictor-study-aguirre.json")
IMG = Path("docs/investigacion/img")
PROCS = int(os.environ.get("PROCS", "6"))
THREADS = int(os.environ.get("TORCH_THREADS", "4"))

G: dict = {}   # globals inherited by the worker processes (fork)


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

def load_all(with_test=True):
    topo = ta.topology()
    with open(OUT / "export.pkl", "rb") as f:
        export = pickle.load(f)
    train = ta.load("train")
    for p in sorted(EXTRA.glob("train-*.pkl")):
        with open(p, "rb") as f:
            train.append(pickle.load(f))
    tr = ta.per_pulse_rows(topo, train)
    from src.simulation.turning import TurningMatrix
    prior = TurningMatrix(topo)
    for e in tr:
        prior.slow_lm += e["tm"].slow_lm
        prior.slow_mv += e["tm"].slow_mv
    T = sum(e["snaps"][-1]["time"] - e["snaps"][0]["time"] for e in train)
    tot = lambda key: sum(np.asarray(e["snaps"][-1]["counters"][key], float)  # noqa: E731
                          - np.asarray(e["snaps"][0]["counters"][key], float) for e in train)
    rates_prior = (tot("spawned") / T, np.clip(tot("left") / np.maximum(tot("entered") + tot("spawned"), 1), 0, 1))
    te = None
    if with_test:
        te = ta.per_pulse_rows(topo, ta.load("test"), prior=prior)
    G.update(topo=topo, export=export, tr=tr, te=te, rates_prior=rates_prior, train=train)
    return G


def ensure_export():
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "export.pkl").exists():
        from src.simulation.fast_core import shell_sim
        from src.simulation.fast_export import export_network
        from turning_study import spec_for
        with open(OUT / "export.pkl", "wb") as f:
            pickle.dump(export_network(shell_sim(spec_for(1, 1.0))), f)


def episode_states(e, k_list=None):
    """Yields (k, snaps, row, src, sink, prev) with the online rates."""
    snaps = e["ep"]["snaps"]
    rates = ta.Rates(*G["rates_prior"])
    for k, r in enumerate(e["rows"]):
        if k_list is None or k in k_list:
            yield k, snaps, r, rates.src(), rates.sink(), (snaps[k - 1] if k > 0 else None)
        rates.update(r["d"], PULSE)


def run_phys(net, p, snaps, k, r, src, sink, prev, steps, plans_at=None, record=False, oracle=False):
    topo = G["topo"]
    crossed = None
    if prev is not None:
        crossed = (np.asarray(snaps[k]["counters"]["crossed"], float)
                   - np.asarray(prev["counters"]["crossed"], float)) / PULSE
    Hs = steps * PULSE
    st = phys_state(topo, net, p, snaps[k]["intent"], snaps[k]["ds"], r["lane_share_before"],
                    r["share_before"], src, sink, crossed, horizon_s=Hs, oracle=oracle)
    if plans_at is None:
        plans_at = {PULSE * j: {c: g for c, g in enumerate(snaps[k + j]["set_plan"])} for j in range(steps)}
    g = movement_green_fast(net.mv_ctrl, net.mv_grant, snaps[k]["sig"], snaps[k]["plans"], Hs, plans_at, dt=p.dt)
    out = PhysSim(net, p).run(st, g, int(PULSE / p.dt), record=record)
    return st, g, out


def truth(snaps, k, h):
    s1, s0 = snaps[k + h], snaps[k + h - 1]
    ds = s1["ds"]
    return {"stopped": np.asarray(ds["occ_stopped_m"], float), "moving": np.asarray(ds["occ_moving_m"], float),
            "spill": (s1["spill_s"] - s0["spill_s"]) > 0,
            "delay": s1["total_delay_s"] - s0["total_delay_s"],
            "exits": float(np.sum(s1["counters"]["left"]) - np.sum(s0["counters"]["left"]))}


# --------------------------------------------------------------------------
# calibration (training episodes, 1–2 pulses)
# --------------------------------------------------------------------------

def _calib_worker(args):
    pdict, ep_idx, horizons = args
    p = PhysParams(**pdict)
    tt = calibrate_travel_time(G["topo"], G["train"], p) if p.tt_shrink < 1e6 else None
    net = build_net(G["topo"], G["export"], p, tt)
    has = G["topo"].dir_storage > 0
    err, n = np.zeros(max(horizons)), 0
    for i in ep_idx:
        e = G["tr"][i]
        for k, snaps, r, src, sink, prev in episode_states(e):
            steps = min(max(horizons), len(snaps) - 1 - k)
            if steps < max(horizons):
                continue
            _, _, out = run_phys(net, p, snaps, k, r, src, sink, prev, steps)
            for h in horizons:
                tr_ = truth(snaps, k, h)
                y = (tr_["stopped"] + tr_["moving"])[has]
                err[h - 1] += np.abs(out["reports"][h - 1]["occ_m"][has] - y).mean()
            n += 1
    return err, n


def calib_score(pool, p, ep_idx, horizons=(1, 2)):
    chunks = [(asdict(p), ep_idx[i::PROCS], horizons) for i in range(PROCS)]
    res = pool.map(_calib_worker, chunks)
    err = sum(r[0] for r in res)
    n = sum(r[1] for r in res)
    return float(err[: max(horizons)].sum() / max(n, 1) / len(horizons))


def calibrate():
    ensure_export()
    load_all(with_test=False)
    # calibrate on the original 6 training episodes + 6 extra (speed)
    ep_idx = list(range(min(12, len(G["tr"]))))
    grid = {
        "tt_shrink": [1e9, 2.0, 0.5, 0.1],
        "sat_lane": [0.8 * 1646 / 3600, 1646 / 3600, 1.2 * 1646 / 3600],
        "unsig_sat": [0.6, 0.8, 1.0, 1.2],
        "gap_scale": [0.4, 0.7, 1.0, 1.3],
        "t_box": [0.0, 0.8, 1.5, 3.0],
        "wave_ms": [3.0, 5.0, 8.0],
        "fp_jam": [6.0, 7.0, 8.5],
        "loose_tau_frac": [0.25, 0.5, 1.0],
        "flow_tau": [5.0, 15.0, 40.0],
        "turn_sat": [(1.0, 0.85, 0.85, 0.5), (1.0, 0.7, 0.7, 0.4), (1.0, 1.0, 1.0, 0.7)],
        "speed_factor": [0.7, 0.9, 1.0],
    }
    p = PhysParams()
    log = []
    rounds = 2
    if (OUT / "calibration.json").exists() and os.environ.get("CALIB_EXTEND"):
        # extend the grid around the edges of the previous calibration
        p = calibrated_params()
        log = json.loads((OUT / "calibration.json").read_text())["log"]
        s0 = 1646 / 3600
        grid = {"sat_lane": [0.6 * s0, 0.7 * s0], "unsig_sat": [0.4, 0.5, 0.7], "gap_scale": [1.6, 2.0],
                "wave_ms": [12.0, 20.0], "speed_factor": [1.1, 1.25], "flow_tau": [2.0, 3.0]}
        rounds = 1
    t0 = time.time()
    with get_context("fork").Pool(PROCS) as pool:
        best = calib_score(pool, p, ep_idx)
        log.append({"params": "start", "score": best})
        print("start", best, flush=True)
        for rnd in range(rounds):
            for k, vals in grid.items():
                for v in vals:
                    if getattr(p, k) == v:
                        continue
                    q = replace(p, **{k: v})
                    s = calib_score(pool, q, ep_idx)
                    log.append({"round": rnd, k: v, "score": s})
                    print(f"r{rnd} {k}={v}: {s:.3f} (best {best:.3f}) {time.time() - t0:.0f}s", flush=True)
                    if s < best - 1e-4:
                        best, p = s, q
    res = {"params": asdict(p), "score_mae_h12": best, "log": log}
    (OUT / "calibration.json").write_text(json.dumps(res, indent=1, default=float))
    print("calibrated", res["params"], best)


def calibrated_params() -> PhysParams:
    d = json.loads((OUT / "calibration.json").read_text())["params"]
    d["turn_sat"] = tuple(d["turn_sat"])
    return PhysParams(**d)


def calibrated_net(p):
    tt = calibrate_travel_time(G["topo"], G["train"], p) if p.tt_shrink < 1e6 else None
    return build_net(G["topo"], G["export"], p, tt)


# --------------------------------------------------------------------------
# dataset for the residual
# --------------------------------------------------------------------------

def _rows_for_episode(args):
    """Feature matrices and targets per (k, h) of one episode."""
    which, i = args
    from src.ai.predictor import DirFeatures, dir_kinds
    data = G["tr"] if which == "train" else G["te"]
    e = data[i]
    p = G["p"]
    net = G["net"]
    topo = G["topo"]
    feat = DirFeatures(topo, net, dir_kinds(topo, G["export"]))
    valid = feat.valid
    out = []
    n = int(PULSE / p.dt)
    for k, snaps, r, src, sink, prev in episode_states(e):
        steps = min(H, len(snaps) - 1 - k)
        st, g, run = run_phys(net, p, snaps, k, r, src, sink, prev, steps)
        sb = feat.state_block(snaps[k], prev, st.share, src, sink)
        ds = snaps[k]["ds"]
        occ0 = np.asarray(ds["occ_stopped_m"], float) + np.asarray(ds["occ_moving_m"], float)
        for h in range(1, steps + 1):
            rep = run["reports"][h - 1]
            gs = DirFeatures.green_share(net, g[(h - 1) * n: h * n], st.share, topo.n_dirs)
            x = np.concatenate([feat.static, sb, DirFeatures.phys_block(rep, occ0, gs)], axis=1)[valid]
            tr_ = truth(snaps, k, h)
            out.append({"k": k, "h": h, "x": x.astype(np.float32),
                        "phys_s": rep["stopped_m"][valid].astype(np.float32),
                        "phys_m": rep["moving_m"][valid].astype(np.float32),
                        "y_s": tr_["stopped"][valid].astype(np.float32),
                        "y_m": tr_["moving"][valid].astype(np.float32),
                        "spill": tr_["spill"][valid], "spill_ratio": rep["spill_ratio"][valid].astype(np.float32),
                        "occ0": occ0[valid].astype(np.float32),
                        "dq": rep["delay_q"], "dm": rep["delay_m"], "delay": tr_["delay"],
                        "exits": tr_["exits"], "exits_pred": rep["exits"]})
    return which, i, out


def dataset():
    load_all()
    p = calibrated_params()
    G["p"] = p
    G["net"] = calibrated_net(p)
    jobs = [("train", i) for i in range(len(G["tr"]))] + [("test", i) for i in range(len(G["te"]))]
    res = {"train": {}, "test": {}}
    t0 = time.time()
    with get_context("fork").Pool(PROCS) as pool:
        for which, i, rows in pool.imap_unordered(_rows_for_episode, jobs):
            res[which][i] = rows
            print(which, i, f"{time.time() - t0:.0f}s", flush=True)
    for which in res:
        with open(OUT / f"dataset-{which}.pkl", "wb") as f:
            pickle.dump([res[which][i] for i in sorted(res[which])], f)


# --------------------------------------------------------------------------
# residual training
# --------------------------------------------------------------------------

def stack(eps, h):
    rows = [r for ep in eps for r in ep if r["h"] == h]
    cat = lambda k: np.concatenate([r[k] for r in rows])  # noqa: E731
    return {k: cat(k) for k in ("x", "phys_s", "phys_m", "y_s", "y_m", "spill")}


def train_member(D, seed, ep_ids, epochs=25, hidden=128, layers=3, lr=2e-3):
    import torch
    from src.ai.predictor import RESID_SCALE_M, ResidualMLP
    torch.manual_seed(seed)
    x = torch.from_numpy(D["x"])
    t = torch.from_numpy(np.stack([(D["y_s"] - D["phys_s"]) / RESID_SCALE_M,
                                   (D["y_m"] - D["phys_m"]) / RESID_SCALE_M], 1))
    sp = torch.from_numpy(D["spill"].astype(np.float32))
    rng = np.random.default_rng(seed)
    # bagging over episodes
    uniq = np.unique(ep_ids)
    pick = rng.choice(uniq, size=len(uniq), replace=True)
    w = np.zeros(len(ep_ids), np.float32)
    for e in pick:
        w[ep_ids == e] += 1
    idx_all = np.repeat(np.arange(len(ep_ids)), w.astype(int))
    m = ResidualMLP(x.shape[1], hidden, layers)
    m.mu.copy_(x.mean(0))
    m.sd.copy_(x.std(0).clamp(min=1e-3))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    bs = 4096
    steps = epochs * (len(idx_all) // bs + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    bce = torch.nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        perm = torch.from_numpy(rng.permutation(idx_all))
        for b in range(0, len(perm), bs):
            ii = perm[b:b + bs]
            out = m(x[ii])
            loss = torch.nn.functional.huber_loss(out[:, :2], t[ii], delta=1.0) + 0.1 * bce(out[:, 2], sp[ii])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    m.eval()
    return m


def _train_h(h, n_members=5):
    import torch
    torch.set_num_threads(max(1, THREADS // 3))
    with open(OUT / "dataset-train.pkl", "rb") as f:
        tr = pickle.load(f)
    t0 = time.time()
    D = stack(tr, h)
    ep_ids = np.concatenate([np.full(len(r["x"]), i) for i, ep in enumerate(tr) for r in ep if r["h"] == h])
    del tr
    out = []
    for s in range(n_members):
        out.append(train_member(D, 1000 * h + s, ep_ids).state_dict())
        print(f"h{h} member {s} {time.time() - t0:.0f}s", flush=True)
    return h, D["x"].shape[1], out


def train(n_members=5):
    """One process per horizon (THREADS // 3 torch threads each)."""
    import torch
    models = {}
    with get_context("spawn").Pool(3) as pool:
        for h, n_in, sds in pool.starmap(_train_h, [(h, n_members) for h in (1, 2, 3)]):
            models[h] = sds
    torch.save({"n_in": n_in, "models": models}, OUT / "residual.pt")


def load_members():
    import torch
    from src.ai.predictor import ResidualMLP
    ck = torch.load(OUT / "residual.pt", weights_only=False)
    out = {}
    for h, sds in ck["models"].items():
        out[int(h)] = []
        for sd in sds:
            m = ResidualMLP(ck["n_in"])
            m.load_state_dict(sd)
            m.eval()
            out[int(h)].append(m)
    return out


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------

def metrics_occ(y, yp, y0):
    return {"mae_m": float(np.mean(np.abs(yp - y))), "r2": ta.r2(y, yp),
            "bias_m": float(np.mean(yp - y)), "corr_change": ta.corr(y - y0, yp - y0)}


def spill_metrics(st, sp):
    tp, fp_, fn = np.sum(sp & st), np.sum(sp & ~st), np.sum(~sp & st)
    return {"base_rate": float(st.mean()), "accuracy": float(np.mean(sp == st)),
            "precision": float(tp / max(tp + fp_, 1)), "recall": float(tp / max(tp + fn, 1)),
            "f1": float(2 * tp / max(2 * tp + fp_ + fn, 1))}


def best_theta(st, ratio):
    best = (0, 1.0)
    for th in np.linspace(0.1, 2.0, 39):
        f1 = spill_metrics(st, ratio >= th)["f1"]
        if f1 > best[0]:
            best = (f1, float(th))
    return best[1]


def best_p(st, prob):
    best = (0, 0.5)
    for th in np.linspace(0.05, 0.95, 19):
        f1 = spill_metrics(st, prob >= th)["f1"]
        if f1 > best[0]:
            best = (f1, float(th))
    return best[1]


def corrected(members, D):
    from src.ai.predictor import apply_residual
    out = apply_residual(members, D["x"], D["phys_s"], D["phys_m"])
    return out


def _old_worker(args):
    """Old mini simulator (turning.MiniSim, doc 06 calibration) on test episode i."""
    i, params, delay_coef = args
    rows = ta.eval_mini(G["topo"], params, [G["te"][i]], rates_prior=G["rates_prior6"])
    return i, rows


def evaluate():
    import torch
    torch.set_num_threads(THREADS)
    load_all()
    topo = G["topo"]
    from src.ai.predictor import DirFeatures, dir_kinds
    p = calibrated_params()
    G["p"] = p
    net = calibrated_net(p)
    G["net"] = net
    members = load_members()
    with open(OUT / "dataset-train.pkl", "rb") as f:
        dtr = pickle.load(f)
    with open(OUT / "dataset-test.pkl", "rb") as f:
        dte = pickle.load(f)
    feat = DirFeatures(topo, net, dir_kinds(topo, G["export"]))
    valid = feat.valid
    sig = np.isin(topo.dir_exit, topo.ctrl_node)[valid]
    spill_dirs = (topo.dir_exit >= 0)[valid]
    res = {"physics_params": asdict(p), "n_train_episodes": len(dtr), "n_test_episodes": len(dte)}

    # old mini simulator: doc 06 calibration (6 original training episodes)
    old_res = json.loads(ta.RESULT.read_text())
    oc = old_res["mini_calibration"]
    train6 = ta.load("train")
    T = sum(e["snaps"][-1]["time"] - e["snaps"][0]["time"] for e in train6)
    tot = lambda key: sum(np.asarray(e["snaps"][-1]["counters"][key], float)  # noqa: E731
                          - np.asarray(e["snaps"][0]["counters"][key], float) for e in train6)
    G["rates_prior6"] = (tot("spawned") / T, np.clip(tot("left") / np.maximum(tot("entered") + tot("spawned"), 1), 0, 1))
    from src.simulation.turning import MiniParams
    cap = ta.capacities(topo, train6)
    old_params = MiniParams(cap=cap, src=G["rates_prior6"][0], sink=G["rates_prior6"][1],
                            speed_factor=oc["speed_factor"], spill_theta=oc["spill_theta"])
    G["old_params"] = old_params
    G["old_delay"] = oc["delay_coef"]
    old_rows = {}
    with get_context("fork").Pool(PROCS) as pool:
        for i, rows in pool.imap_unordered(_old_worker, [(i, old_params, oc["delay_coef"]) for i in range(len(G["te"]))]):
            old_rows[i] = rows
    print("old mini done", flush=True)

    # thresholds and delay coefficients fitted on training (h = 1)
    D1 = stack(dtr, 1)
    th_phys = best_theta(D1["spill"][np.tile(spill_dirs, len(D1["x"]) // valid.sum())],
                         np.concatenate([r["spill_ratio"] for ep in dtr for r in ep if r["h"] == 1])[
                             np.tile(spill_dirs, len(D1["x"]) // valid.sum())])
    cor1 = corrected(members[1], D1)
    m_sp = np.tile(spill_dirs, len(D1["x"]) // valid.sum())
    th_corr = best_p(D1["spill"][m_sp], cor1["spill_p"][m_sp])
    A = np.array([[r["dq"], r["dm"]] for ep in dtr for r in ep if r["h"] == 1])
    yv = np.array([r["delay"] for ep in dtr for r in ep if r["h"] == 1])
    delay_coef = np.linalg.lstsq(A, yv, rcond=None)[0]
    res["fitted_on_train"] = {"spill_theta_physics": th_phys, "spill_p_corrected": th_corr,
                              "delay_coef": delay_coef.tolist()}
    # residual on training (in-sample) for reference
    res["train_in_sample_h1"] = {
        "physics_mae": float(np.mean(np.abs(D1["phys_s"] + D1["phys_m"] - D1["y_s"] - D1["y_m"]))),
        "corrected_mae": float(np.mean(np.abs(cor1["occ_m"] - D1["y_s"] - D1["y_m"])))}

    tab = {}
    for h in (1, 2, 3):
        rows = [r for ep in dte for r in ep if r["h"] == h]
        nrow = len(rows)
        y = np.concatenate([r["y_s"] + r["y_m"] for r in rows])
        y0 = np.concatenate([r["occ0"] for r in rows])
        phys = np.concatenate([r["phys_s"] + r["phys_m"] for r in rows])
        D = {k: np.concatenate([r[k] for r in rows]) for k in ("x", "phys_s", "phys_m")}
        cor = corrected(members[h], D)
        # old mini, same (episode, k) order
        old = []
        old_spill_ratio = []
        old_dl = []
        for i, ep in enumerate(dte):
            byk = {j: rr for j, rr in enumerate(old_rows[i][h])}
            for r in ep:
                if r["h"] != h:
                    continue
                o = byk[r["k"]]
                old.append(o["occ_pred"][valid])
                old_spill_ratio.append(o["spill_ratio"][valid])
                old_dl.append(G["old_delay"][0] * o["dq"] + G["old_delay"][1] * o["dm"])
        old = np.concatenate(old)
        old_sr = np.concatenate(old_spill_ratio)
        S = np.tile(sig, nrow)
        st = np.concatenate([r["spill"] for r in rows])
        SP = np.tile(spill_dirs, nrow)
        # dirs with spillback in the pulse, and their neighbours' «busy» flag
        out = {}
        preds = {"persistence": y0, "old_mini": old, "physics": phys, "physics_corrected": cor["occ_m"]}
        for name, yp in preds.items():
            out[name] = {"all": metrics_occ(y, yp, y0), "signalised": metrics_occ(y[S], yp[S], y0[S]),
                         "spillback": metrics_occ(y[st], yp[st], y0[st])}
        # spillback detection
        prev_sp = []
        for ep_i, ep in enumerate(dte):
            snaps = G["te"][ep_i]["ep"]["snaps"]
            for r in ep:
                if r["h"] != h:
                    continue
                k = r["k"]
                prev_sp.append(((snaps[k]["spill_s"] - snaps[k - 1]["spill_s"]) > 0)[valid] if k > 0
                               else np.zeros(valid.sum(), bool))
        prev_sp = np.concatenate(prev_sp)
        has_prev = np.repeat([r["k"] > 0 for r in rows], valid.sum())
        msk = SP & has_prev
        phys_sr = np.concatenate([r["spill_ratio"] for r in rows])
        out["spill"] = {
            "persistence": spill_metrics(st[msk], prev_sp[msk]),
            "old_mini": spill_metrics(st[msk], old_sr[msk] >= G["old_params"].spill_theta),
            "physics": spill_metrics(st[msk], phys_sr[msk] >= th_phys),
            "physics_corrected": spill_metrics(st[msk], cor["spill_p"][msk] >= th_corr),
        }
        dl = np.array([r["delay"] for r in rows])
        dp = np.array([delay_coef[0] * r["dq"] + delay_coef[1] * r["dm"] for r in rows])
        out["delay"] = {"physics": {"mape": float(np.mean(np.abs(dp - dl) / dl)), "r2": ta.r2(dl, dp),
                                    "corr": ta.corr(dl, dp)},
                        "old_mini": {"mape": float(np.mean(np.abs(np.array(old_dl) - dl) / dl)),
                                     "r2": ta.r2(dl, np.array(old_dl)), "corr": ta.corr(dl, np.array(old_dl))},
                        "persistence_prev_pulse": None}
        # uncertainty: does the ensemble spread track the error?
        err = np.abs(cor["occ_m"] - y)
        out["ensemble"] = {"spread_mean_m": float(cor["occ_std"].mean()),
                           "corr_spread_abs_error": ta.corr(cor["occ_std"], err),
                           "mae_top10pct_spread": float(err[cor["occ_std"] >= np.quantile(cor["occ_std"], 0.9)].mean()),
                           "mae_rest": float(err[cor["occ_std"] < np.quantile(cor["occ_std"], 0.9)].mean())}
        # by kind of downstream node
        kinds = np.tile(dir_kinds(topo, G["export"])[valid], nrow)
        from src.ai.predictor import DIR_KINDS
        out["by_kind_mae"] = {DIR_KINDS[kk]: {n_: float(np.mean(np.abs(yp[kinds == kk] - y[kinds == kk])))
                                              for n_, yp in preds.items()}
                              for kk in np.unique(kinds)}
        tab[f"h{h}"] = out
        print(f"h{h}", json.dumps({k: v["all"]["mae_m"] for k, v in out.items() if "all" in v}), flush=True)
    # previous pulse delay as a predictor of this pulse's delay
    for h in (1, 2, 3):
        dl, d0 = [], []
        for e in G["te"]:
            s = e["ep"]["snaps"]
            for k in range(1, len(s) - h):
                dl.append(s[k + h]["total_delay_s"] - s[k + h - 1]["total_delay_s"])
                d0.append(s[k]["total_delay_s"] - s[k - 1]["total_delay_s"])
        dl, d0 = np.array(dl), np.array(d0)
        tab[f"h{h}"]["delay"]["persistence_prev_pulse"] = {"mape": float(np.mean(np.abs(d0 - dl) / dl)),
                                                           "r2": ta.r2(dl, d0)}
    res["accuracy"] = tab
    res["scenarios"] = scenarios_eval(members, old_params)
    res["timing"] = timing(members)
    RESULT.write_text(json.dumps(res, indent=1, default=float))
    print("wrote", RESULT)


def _scen_worker(args):
    """Predicted local Δ occupancy for every change of the parallel scenarios of test episode i."""
    i, = args
    from dataclasses import replace as _r
    from src.ai.predictor import GreyBoxEnsemble, dir_kinds
    from src.simulation.turning import MiniSim, state_from_snapshot
    import torch
    torch.set_num_threads(1)
    topo, p, net = G["topo"], G["p"], G["net"]
    members = G["members"]
    gb = GreyBoxEnsemble(topo, net, p, dir_kinds(topo, G["export"]), members)
    e = G["te"][i]
    ep = e["ep"]
    by_k = {s["k"]: s for s in ep["scen"]}
    in_dirs = {n: np.nonzero(topo.dir_exit == n)[0] for n in np.unique(topo.dir_exit)}
    out_dirs = {n: np.nonzero(topo.dir_entry == n)[0] for n in np.unique(topo.dir_entry)}
    rec = []
    for k, snaps, r, src, sink, prev in episode_states(e, set(by_k)):
        sc = by_k[k]
        runs = sc["runs"]
        R = len(sc["seeds"])
        gb.bind(snaps[k], prev, r["lane_share_before"], r["share_before"], src, sink, horizon=H)
        base = {h: gb.predict_dirs(None, h) for h in (1, 2, 3)}
        # old mini
        op = _r(G["old_params"], src=src, sink=sink)
        mini = MiniSim(topo, op)

        class _TM:
            def lane_share(self_inner):
                return r["lane_share_before"]

            def dir_share(self_inner):
                return r["share_before"]
        ost = state_from_snapshot(topo, _TM(), op, snaps[k]["intent"], snaps[k]["ds"], snaps[k]["sig"],
                                  snaps[k]["plans"], horizon_s=H * PULSE)
        ob = mini.run(ost, H * PULSE, PULSE)["reports"]
        # look-ahead (sub-network union, 1 pulse): consequences of every green × option
        la = gb.consequence_tensor().numpy()
        offs = np.cumsum([0] + [len(pl[0]) for pl in snaps[k]["plans"]])
        for c, (stage, delta, g) in sc["changes"].items():
            node = int(topo.ctrl_node[c])
            local = np.r_[in_dirs.get(node, []), out_dirs.get(node, [])].astype(int)
            local = local[topo.dir_storage[local] > 0]
            om = mini.run(ost, H * PULSE, PULSE, {0: {c: g}})["reports"]
            for h in (1, 2, 3):
                real = np.mean([runs[("single", c, rr)][h]["occ"][local] - runs[("base", rr)][h]["occ"][local]
                                for rr in range(R)], axis=0)
                chaos = np.std([runs[("base", rr)][h]["occ"][local] for rr in range(R)], axis=0, ddof=1)
                pc = gb.predict_dirs({c: g}, h)
                rec.append({"seed": ep["seed"], "k": k, "c": c, "h": h, "delta": delta, "stage": stage,
                            "real": real.tolist(), "chaos": chaos.tolist(),
                            "old": (om[h - 1]["occ_m"][local] - ob[h - 1]["occ_m"][local]).tolist(),
                            "physics": (pc["physics"]["occ_m"][local] - base[h]["physics"]["occ_m"][local]).tolist(),
                            "corrected": (pc["occ_m"][local] - base[h]["occ_m"][local]).tolist(),
                            "node_stop_corrected": float((pc["stopped_m"][in_dirs[node]]
                                                          - base[h]["stopped_m"][in_dirs[node]]).sum()),
                            "lookahead_d_stop": float(la[offs[c] + stage, int(delta) + 5, 0] * 100.0),
                            "node_stop_real": float(np.mean([runs[("single", c, rr)][h]["occ"][in_dirs[node]].sum()
                                                             - runs[("base", rr)][h]["occ"][in_dirs[node]].sum()
                                                             for rr in range(R)]))})
    return i, rec


def scenarios_eval(members, old_params):
    G["members"] = members
    rec = []
    with get_context("fork").Pool(PROCS) as pool:
        for i, r in pool.imap_unordered(_scen_worker, [(i,) for i in range(len(G["te"]))]):
            rec += r
            print("scenarios ep", i, flush=True)
    res = {"n_changes": len(rec) // 3}
    for h in (1, 2, 3):
        rr = [x for x in rec if x["h"] == h]
        real = np.concatenate([x["real"] for x in rr])
        out = {"n_dirs": int(len(real)), "mean_abs_real_m": float(np.mean(np.abs(real)))}
        big = np.abs(real) > 5
        out["n_big"] = int(big.sum())
        for name in ("old", "physics", "corrected"):
            pr = np.concatenate([x[name] for x in rr])
            out[name] = {"corr": ta.corr(pr, real), "corr_big": ta.corr(pr[big], real[big]),
                         "sign_big": float(np.mean(np.sign(pr[big]) == np.sign(real[big]))),
                         "mean_abs_pred_m": float(np.mean(np.abs(pr))),
                         "slope": float(np.polyfit(pr, real, 1)[0]) if pr.std() > 0 else None}
        res[f"h{h}"] = out
    r1 = [x for x in rec if x["h"] == 1]
    la = np.array([x["lookahead_d_stop"] for x in r1])
    full = np.array([x["node_stop_corrected"] for x in r1])
    real = np.array([x["node_stop_real"] for x in r1])
    res["lookahead_vs_full_h1"] = {"corr": ta.corr(la, full), "mean_abs_diff_m": float(np.mean(np.abs(la - full))),
                                   "mean_abs_full_m": float(np.mean(np.abs(full))),
                                   "corr_lookahead_real_node_occ": ta.corr(la, real),
                                   "corr_full_real_node_occ": ta.corr(full, real)}
    res["records"] = rec
    return res


def timing(members, reps=3):
    """Time of the full prediction (physics 1 pulse + residual) and of the
    one-step look-ahead of every green × option, on one test state."""
    import torch
    from src.ai.predictor import GreyBoxEnsemble, dir_kinds
    torch.set_num_threads(THREADS)
    topo, p, net = G["topo"], G["p"], G["net"]
    gb = GreyBoxEnsemble(topo, net, p, dir_kinds(topo, G["export"]), members)
    e = G["te"][0]
    out = {}
    for k, snaps, r, src, sink, prev in episode_states(e, {5}):
        t0 = time.perf_counter()
        gb.bind(snaps[k], prev, r["lane_share_before"], r["share_before"], src, sink, horizon=1)
        t1 = time.perf_counter()
        gb.predict_dirs(None, 1)
        t2 = time.perf_counter()
        gb.consequence_tensor()   # first call builds the union
        t3 = time.perf_counter()
        ts = []
        for _ in range(reps):
            a = time.perf_counter()
            c = gb.consequence_tensor()
            ts.append(time.perf_counter() - a)
        la = gb._la
        out = {"bind_state_and_base_physics_s": t1 - t0, "residual_full_network_s": t2 - t1,
               "lookahead_build_s": t3 - t2 - min(ts), "lookahead_per_pulse_s": float(np.median(ts)),
               "n_greens": int(c.shape[0]), "n_options": int(c.shape[1]), "n_copies": len(la.copies),
               "union_movements": int(la.union.n_mv), "union_dirs": int(la.union.n_dirs),
               "torch_threads": THREADS}
    return out


# --------------------------------------------------------------------------
# plots (system python with matplotlib)
# --------------------------------------------------------------------------

def plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = json.loads(RESULT.read_text())
    IMG.mkdir(parents=True, exist_ok=True)
    acc = res["accuracy"]
    names = [("persistence", "persistencia", "#9aa5b1", "s--"), ("old_mini", "mini simulador viejo", "#c98a3a", "^-"),
             ("physics", "física nueva", "#1f5fa8", "o-"), ("physics_corrected", "física + corrección", "#2a8a4a", "D-")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    hs = [1, 2, 3]
    for ax, (grp, title) in zip(axes, [("all", "todas las calles"), ("signalised", "accesos semaforizados"),
                                       ("spillback", "calles con desborde")]):
        for key, lab, col, sty in names:
            ax.plot(hs, [acc[f"h{h}"][key][grp]["mae_m"] for h in hs], sty, color=col, label=lab)
        ax.set_xticks(hs)
        ax.set_title(title)
        ax.set_xlabel("pulsos adelante (180 s)")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("error medio de ocupación por calle (m)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Predictora: error de ocupación en episodios de prueba")
    fig.tight_layout()
    fig.savefig(IMG / "06-predictora-error.png", dpi=110)
    plt.close(fig)

    sc = res["scenarios"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    rr = [x for x in sc["records"] if x["h"] == 1]
    real = np.concatenate([x["real"] for x in rr])
    for ax, (key, lab) in zip(axes, [("old", "mini simulador viejo"), ("physics", "física nueva"),
                                     ("corrected", "física + corrección")]):
        pr = np.concatenate([x[key] for x in rr])
        ax.scatter(pr, real, s=6, alpha=.4, color="#1f5fa8")
        lim = np.percentile(np.abs(np.r_[pr, real]), 99.5)
        ax.plot([-lim, lim], [-lim, lim], color="#999", lw=.8)
        ax.axhline(0, color="#555", lw=.5)
        ax.axvline(0, color="#555", lw=.5)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title(f"{lab}: r = {sc['h1'][key]['corr']:.2f}, signo {100 * sc['h1'][key]['sign_big']:.0f} %")
        ax.set_xlabel("Δ ocupación predicho (m)")
    axes[0].set_ylabel("Δ ocupación real, media de 4 futuros (m)")
    fig.suptitle("Escenarios paralelos: efecto local de ±5 s en un verde (calles del nodo, 1 pulso)")
    fig.tight_layout()
    fig.savefig(IMG / "06-predictora-escenarios.png", dpi=110)
    plt.close(fig)
    print("plots in", IMG)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "evaluate"
    {"calibrate": calibrate, "dataset": dataset, "train": train, "evaluate": evaluate, "plots": plots}[cmd]()
