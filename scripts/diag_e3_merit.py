#!/usr/bin/env python3
"""
Diagnóstico del ruido del mérito local de E3 (run e3-a).

Recoge estados de decisión con la política de runs/e3-a (muestreada, como en
entrenamiento), mide el mérito de cada candidato con un pool grande de semillas
comunes para horizontes H = 1, 2, 3 pulsos y dos blancos (anillo 1 / anillo 1+2),
y a partir del pool estima, por submuestreo, qué K y H dan un mérito confiable.
Los horizontes salen de la MISMA simulación (se lee el retardo acumulado tras 1,
2 y 3 pulsos). El anillo «1+2» usa ring2 de e3.regions (anillo 1 del nodo y de
sus vecinos).

    systemd-run --user --scope -p CPUQuota=200% -p MemoryMax=6G -- \
        .venv/bin/python scripts/diag_e3_merit.py --states 40 --seeds 32 --processes 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

HS = (1, 2, 3)
TARGETS = ("ring1", "ring12")
KS = (2, 4, 8, 16)


def run_episode(job: dict) -> dict:
    import torch
    from src.ai.consequences import ConsequenceProvider
    from src.ai.e3 import _delays, _push, branch_candidates, make_groups, regions_for
    from src.ai.env import Setup, get_net, warm_world
    from src.ai.model import apply_options, select_options, set_flat
    from src.ai.params import AIParams

    torch.set_num_threads(1)
    cfg = json.loads((ROOT / "runs/e3-a/config.json").read_text())
    params = AIParams.from_dict(cfg["params"])
    setup = Setup.from_dict(cfg["setup"])
    env, e3 = params.env, params.e3
    theta = np.load(ROOT / "runs/e3-a/theta.npy")
    rng = np.random.default_rng(int(job["seed"]) * 7 + 1)
    w = warm_world(int(job["seed"]), float(job["c"]), setup, params)
    sim = w.sim.clone()
    b = w.builder
    b.restore_state(w.state)
    greens = [list(g) for g in w.greens]
    net = get_net(params)
    set_flat(net, theta)
    cons = ConsequenceProvider(b, params) if params.predictor.use else None
    n_pulses = int(round(env.episode_s / env.pulse_s))
    last = n_pulses - max(HS)  # t in [2, last]
    dec = set(int(x) for x in rng.choice(np.arange(2, last + 1), size=int(job["n_dec"]), replace=False))
    gen = torch.Generator().manual_seed(int(job["seed"]) + 99)
    reg = regions_for(b.topo)
    green_ctrl = np.asarray(b.green_ctrl)
    multi = np.array([n >= 2 for n in b.n_stages])
    memory = None
    states = []
    P = int(job["pool"])
    for t in range(n_pulses):
        obs = b.observe(sim, greens)
        c_t = cons.tensor(sim) if cons is not None else None
        mem_in = memory if memory is not None else net.initial_memory(obs)
        with torch.no_grad():
            out = net(obs, mem_in, c_t)
        memory = out.memory
        idx = select_options(out.logits.clone(), "sample", gen)
        cur = b.flat_greens(greens)
        eff_a = apply_options(torch.tensor(cur, dtype=torch.float32), idx, env).numpy().astype(float)
        if t in dec:
            tb = time.time()
            alt = torch.randint(0, env.n_options, idx.shape, generator=gen)   # alt_source = uniform (e3-a)
            eff_b = apply_options(torch.tensor(cur, dtype=torch.float32), alt, env).numpy().astype(float)
            cand = branch_candidates(eff_a, eff_b, green_ctrl, multi)
            groups = make_groups(cand, green_ctrl, reg, e3.groups_per_pulse, e3.group_min_hops, rng)
            seeds = [int(s) for s in rng.integers(1, 2**31 - 1, size=P)]
            base_g = b.split_greens(eff_a)

            def cum(greens_):
                """[P, H, n_dirs] delay accumulated after 1..max(HS) pulses."""
                res = []
                for s in seeds:
                    tw = sim.clone()
                    tw.reseed(s)
                    _push(tw.core, greens_, env)
                    d0 = _delays(tw)
                    row = []
                    for _ in HS:
                        tw.step(env.pulse_s)
                        row.append(_delays(tw) - d0)
                    res.append(np.stack(row))
                return np.stack(res)

            d_base = cum(base_g)
            nsim = P
            merits = {f"{h}|{tg}": [] for h in HS for tg in TARGETS}
            meta = []
            for grp in groups:
                a2 = eff_a.copy()
                a2[grp] = eff_b[grp]
                d_alt = cum(b.split_greens(a2))
                nsim += P
                for g in grp:
                    c = int(green_ctrl[g])
                    r1 = reg.ring1[c]
                    r2 = np.array(sorted(reg.ring2[c]), dtype=np.int64)
                    for hi, h in enumerate(HS):
                        for tg, dirs in (("ring1", r1), ("ring12", r2)):
                            m = d_alt[:, hi][:, dirs].sum(1) - d_base[:, hi][:, dirs].sum(1)
                            merits[f"{h}|{tg}"].append(m)
                    meta.append({"green": int(g), "ctrl": c, "dgreen": float(eff_b[g] - eff_a[g])})
            states.append({"t": t, "n_cand": int(cand.sum()), "n_groups": len(groups), "meta": meta,
                           "merits": {k: np.array(v) for k, v in merits.items()},
                           "sims": nsim, "pulses_simmed": nsim * max(HS), "wall_s": time.time() - tb})
        new = b.split_greens(eff_a)
        new = [g if len(g) >= 2 else old for g, old in zip(new, greens)]
        greens = new
        _push(sim.core, greens, env)
        sim.step(env.pulse_s)
        b.update_matrix(sim)
    return {"seed": job["seed"], "c": job["c"], "states": states}


def reliability(M: np.ndarray, K: int, rng: np.random.Generator, reps: int = 60) -> tuple[float, float, float]:
    """M [n_cand, P]. Mean over reps of: corr between the means of two disjoint K-seed
    sets (across candidates), sign agreement of those means, and the corr of the K-seed mean with the
    mean of the remaining seeds (when 2K < P)."""
    n, P = M.shape
    rs, sg = [], []
    for _ in range(reps):
        p = rng.permutation(P)
        A, B = M[:, p[:K]].mean(1), M[:, p[K:2 * K]].mean(1)
        if A.std() > 0 and B.std() > 0:
            rs.append(np.corrcoef(A, B)[0, 1])
        nz = (A != 0) & (B != 0)
        sg.append(float((np.sign(A[nz]) == np.sign(B[nz])).mean()) if nz.any() else np.nan)
    return float(np.nanmean(rs)), float(np.nanmean(sg)), float(np.nanstd(rs))


def analyse(eps: list[dict], pool: int) -> dict:
    rng = np.random.default_rng(0)
    res = {}
    for h in HS:
        for tg in TARGETS:
            key = f"{h}|{tg}"
            M = np.concatenate([s["merits"][key] for e in eps for s in e["states"] if len(s["merits"][key])])
            mu = M.mean(1)
            sw = M.var(1, ddof=1).mean()                 # within-candidate seed noise (single seed)
            sb = max(mu.var(ddof=1) - sw / pool, 0.0)    # between-candidate signal
            row = {"n_cand": int(len(M)), "var_between": float(sb), "var_within_1seed": float(sw),
                   "signal_share_K1": float(sb / (sb + sw)),
                   "rms_merit_mean": float(np.sqrt((mu ** 2).mean())), "K": {}}
            r1, _, _ = reliability(M, 1, rng, 200)
            row["r_K1"] = r1
            for K in KS:
                r, sgn, sd = reliability(M, K, rng)
                sbk = K * r1 / (1 + (K - 1) * r1) if r1 > -1 else float("nan")
                row["K"][str(K)] = {"r_split": r, "r_split_sd": sd, "spearman_brown_from_K1": float(sbk),
                                    "sign_agree": sgn, "r_model": float(sb / (sb + sw / K))}
            res[key] = row
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=32)
    ap.add_argument("--per-episode", type=int, default=2)
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--out", default="results/diag-e3-merit.json")
    a = ap.parse_args()
    n_ep = max(2, a.states // a.per_episode)
    jobs = [{"seed": 4001 + i // 2, "c": (0.0, 1.0)[i % 2], "n_dec": a.per_episode, "pool": a.seeds}
            for i in range(n_ep)]
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.time()
    with ProcessPoolExecutor(a.processes) as ex:
        eps = []
        for r in ex.map(run_episode, jobs):
            eps.append(r)
            print(time.strftime("%H:%M:%S"), "episodio", r["seed"], "c", r["c"],
                  [(s["t"], len(s["meta"]), round(s["wall_s"])) for s in r["states"]], flush=True)
    wall = time.time() - t0
    sts = [s for e in eps for s in e["states"]]
    res = analyse(eps, a.seeds)
    sims = np.mean([s["sims"] for s in sts])
    wall_state = np.mean([s["wall_s"] for s in sts])
    pulses_per_state = np.mean([s["pulses_simmed"] for s in sts])
    sec_per_pulse = wall_state / pulses_per_state          # one process, wall
    groups = np.mean([s["n_groups"] for s in sts])
    cost = {}
    for h in HS:
        for K in (2, 4, 8, 16):
            n_sims = (1 + groups) * K
            cost[f"H{h}_K{K}"] = {"branch_sims_per_state": n_sims, "sim_pulses_per_state": n_sims * h,
                                  "cpu_s_per_state": n_sims * h * sec_per_pulse}
    out = {"n_states": len(sts), "pool": a.seeds, "episodes": [(e["seed"], e["c"]) for e in eps],
           "mean_groups": float(groups), "mean_cand_measured": float(np.mean([len(s["meta"]) for s in sts])),
           "sims_per_state_pool": float(sims), "wall_s_per_state_pool_1proc": float(wall_state),
           "sec_per_sim_pulse": float(sec_per_pulse), "total_wall_s": wall, "results": res, "cost": cost}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"\nestados {len(sts)}, pool {a.seeds}, grupos/estado {groups:.2f}, s/pulso-sim {sec_per_pulse:.2f}")
    print(f"{'H|blanco':10s} {'sb/(sb+sw)':>10s} {'r K=1':>6s} " + " ".join(f"r K={k:<2d}(sign)" for k in KS))
    for k, r in res.items():
        print(f"{k:10s} {r['signal_share_K1']:10.3f} {r['r_K1']:6.2f} " +
              " ".join(f"{r['K'][str(K)]['r_split']:5.2f}({r['K'][str(K)]['sign_agree']:.2f})" for K in KS))


if __name__ == "__main__":
    main()
