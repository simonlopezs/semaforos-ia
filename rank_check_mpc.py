#!/usr/bin/env python3
"""Does the predictor limit the MPC? Option ranking of one green from physics, grey-box and the real
simulator (clone rollouts, K seeds, greens held), Spearman rank correlation per (state, green).

    systemd-run --user --scope -p CPUQuota=200% -p MemoryMax=8G -- .venv/bin/python rank_check_mpc.py --out results/rank-check-mpc.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.ai.e3 import regions_for, run_branch
from src.ai.env import Setup, warm_world
from src.ai.mpc import MPC
from src.ai.params import AIParams

WEBSTER_JSON = Path("results/controls-la-serena-aguirre-ruta5-rust-g5-60.json")


def spearmanr(x, y):
    rx, ry = np.argsort(np.argsort(x)).astype(float), np.argsort(np.argsort(y)).astype(float)
    return (np.corrcoef(rx, ry)[0, 1],)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="3101,3102")
    ap.add_argument("--pulses", default="3,8,13")
    ap.add_argument("--greens", type=int, default=4, help="greens per state")
    ap.add_argument("--k", type=int, default=4, help="simulator seeds per option")
    a = ap.parse_args()
    params = AIParams.from_dict({"mpc": {"max_delta_s": 15, "step_s": 5}})
    env = params.env
    plan = json.loads(WEBSTER_JSON.read_text())["webster_greens"]
    rng = np.random.default_rng(0)
    rows = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        w = warm_world(seed, 0.0, Setup(), params)
        sim = w.sim.clone()
        b = w.builder
        b.restore_state(w.state)
        core = sim.core
        greens = [list(g) for g in plan]
        for c, g in enumerate(greens):
            if len(g) >= 2:
                core.set_plan(c, [float(x) for x in g], env.min_green_s, env.max_green_s)
        mpc = MPC(b, params)
        reg = regions_for(b.topo)
        for pulse in range(max(int(x) for x in a.pulses.split(",")) + 1):
            if str(pulse) in a.pulses.split(","):
                gb = mpc.prov.bind(sim, 1)
                if mpc.la is None:
                    from src.simulation.mini_physics import Lookahead
                    mpc.la = Lookahead(gb.topo, gb.net, gb.p, mpc.deltas, params.mpc.hops).build(
                        [len(pl[0]) for pl in gb.ctx["plans"]])
                cost = {}
                for name in ("physics", "greybox"):
                    mpc.p.predictor = name
                    cost[name] = mpc._costs(gb, None)
                la = mpc.la
                cand = [(c, j) for c in range(len(greens)) if len(greens[c]) >= 2 for j in range(len(greens[c]))]
                for ci in rng.choice(len(cand), size=min(a.greens, len(cand)), replace=False):
                    c, j = cand[int(ci)]
                    ks = [k for k, (cc, jj, o) in enumerate(la.copies) if cc == c and jj == j]
                    ks.sort(key=lambda k: la.copies[k][2])
                    real = []
                    for k in ks:
                        o = la.copies[k][2]
                        g2 = [list(g) for g in greens]
                        g2[c][j] = float(np.clip(g2[c][j] + mpc.deltas[o], env.min_green_s, env.max_green_s))
                        d = [run_branch(sim, g2, 7000 + s, env.pulse_s, env)[reg.ring1[c]].sum() for s in range(a.k)]
                        real.append(float(np.mean(d)))
                    rec = {"seed": seed, "pulse": pulse, "ctrl": c, "stage": j, "real": real,
                           **{n: [float(cost[n][k]) for k in ks] for n in cost}}
                    for n in cost:
                        rec[f"rho_{n}"] = float(spearmanr(rec[n], real)[0]) if np.ptp(real) > 0 and np.ptp(rec[n]) > 0 else None
                    rows.append(rec)
                    print(seed, pulse, c, j, {n: rec[f"rho_{n}"] for n in cost}, flush=True)
            sim.step(env.pulse_s)
            b.update_matrix(sim)
    out = {"n": len(rows)}
    for n in ("physics", "greybox"):
        v = [r[f"rho_{n}"] for r in rows if r[f"rho_{n}"] is not None]
        out[n] = {"rho_mean": float(np.mean(v)), "rho_median": float(np.median(v)), "n": len(v)}
    # pooled: the best option by each predictor vs the real best
    for n in ("physics", "greybox"):
        out[n]["real_rank_of_pick_mean"] = float(np.mean([np.argsort(np.argsort(r["real"]))[int(np.argmin(r[n]))] for r in rows]))
    print(json.dumps(out, indent=1))
    Path(a.out).write_text(json.dumps({"summary": out, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
