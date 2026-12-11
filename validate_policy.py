#!/usr/bin/env python3
"""Held-out validation of learned policies against the classic controls.

    .venv/bin/python validate_policy.py --out results/validation-e2-head-long.json

Same warm-up/episode as train_es.py (900 s + 3600 s, 180 s pulses), new seeds,
curriculum c in {0, .5, 1} and demand x0.8/1.0/1.2 at c=0. Controls: fixed, webster,
cma (plans from results/), max_pressure, and nets (runs/<name>/theta.npy)."""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.ai.env import Setup, plan_from_json, run_episode, world_spec
from src.ai.params import AIParams
from src.simulation.control import advance
from src.simulation.parallel import build_sim

CMA_JSON = Path("results/cmaes-fixed-plan-aguirre-rust.json")
WEBSTER_JSON = Path("results/controls-la-serena-aguirre-ruta5-rust-g5-60.json")
SCENARIOS = {"c0": (0.0, 1.0), "c0.5": (0.5, 1.0), "c1": (1.0, 1.0),
             "x0.8": (0.0, 0.8), "x1.0": (0.0, 1.0), "x1.2": (0.0, 1.2)}
KEYS = ["tti_b_open", "tti_a_open", "spillback_s", "mean_abs_change_s", "virtual_backlog"]


def mp_episode(seed, c, setup, params):
    spec = world_spec(seed, c, setup, params.world)
    spec = replace(spec, control="max_pressure", control_options={"min_green": 5.0, "max_green": 60.0},
                   warmup_s=params.env.warmup_s)
    sim = build_sim(spec)
    advance(sim, params.env.episode_s)
    m = sim.metrics.window()
    return {"tti_b_open": m["tti_total_open"], "tti_a_open": m["tti_mean_open"],
            "spillback_s": m["spillback_s"], "virtual_backlog": m["virtual_backlog"],
            "mean_abs_change_s": None}


def job(j):
    torch.set_num_threads(1)
    kind, name, seed, sc = j["kind"], j["name"], j["seed"], j["sc"]
    c, tl = SCENARIOS[sc]
    setup = Setup(traffic_level=tl)
    if kind == "net":
        cfg = json.loads(Path(f"runs/{name}/config.json").read_text())
        params = AIParams.from_dict(cfg["params"])
        theta = np.load(f"runs/{name}/theta.npy")
        r = run_episode(theta, seed=seed, curriculum=c, params=params, setup=setup)
    else:
        params = AIParams()
        if kind == "max_pressure":
            r = mp_episode(seed, c, setup, params)
        else:
            plan = None
            if kind == "cma":
                plan = plan_from_json(json.loads(CMA_JSON.read_text()))
            elif kind == "webster":
                plan = json.loads(WEBSTER_JSON.read_text())["webster_greens"]
            r = run_episode(None, seed=seed, curriculum=c, params=params, setup=setup, plan=plan)
    return {"control": name, "seed": seed, "sc": sc, **{k: r[k] for k in KEYS}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--processes", type=int, default=14)
    ap.add_argument("--seeds", default=",".join(str(s) for s in range(3001, 3011)))
    ap.add_argument("--nets", default="imitation-webster,e2-d,e2-head-long")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    ctrls = [("fixed", "fixed"), ("webster", "webster"), ("cma", "cma"), ("max_pressure", "max_pressure")]
    ctrls += [("net", n) for n in a.nets.split(",")]
    jobs = [{"kind": k, "name": n, "seed": s, "sc": sc}
            for sc in SCENARIOS for s in seeds for k, n in ctrls]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(a.processes) as ex:
        for i, r in enumerate(ex.map(job, jobs, chunksize=1)):
            rows.append(r)
            if i % 20 == 0:
                print(f"{i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    by = {}
    for r in rows:
        by.setdefault(r["sc"], {}).setdefault(r["control"], {})[r["seed"]] = r
    summary = {}
    for sc, d in by.items():
        summary[sc] = {}
        for name, runs in d.items():
            s = {}
            for k in KEYS:
                v = [runs[x][k] for x in seeds]
                if v[0] is None:
                    continue
                s[k] = {"mean": float(np.mean(v)), "se": float(np.std(v, ddof=1) / np.sqrt(len(v)))}
            for ref in ("fixed", "webster"):
                pct = [100 * (runs[x]["tti_b_open"] / d[ref][x]["tti_b_open"] - 1) for x in seeds]
                s[f"pct_vs_{ref}"] = {"mean": float(np.mean(pct)), "se": float(np.std(pct, ddof=1) / np.sqrt(len(pct))),
                                      "wins": int(sum(p < 0 for p in pct)), "n": len(pct)}
            summary[sc][name] = s
    Path(a.out).write_text(json.dumps({"seeds": seeds, "scenarios": SCENARIOS, "summary": summary,
                                       "runs": rows, "wall_s": time.time() - t0}, indent=1))
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
