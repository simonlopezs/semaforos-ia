#!/usr/bin/env python3
"""Held-out validation of learned policies against the classic controls.

    .venv/bin/python validate_policy.py --out results/validation-e2-head-long.json

Same warm-up/episode as train_es.py (900 s + 3600 s, 180 s pulses), new seeds,
curriculum c in {0, .5, 1} and demand x0.8/1.0/1.2 at c=0. Controls: fixed, webster,
cma (plans from results/), max_pressure, nets (runs/<name>/theta.npy) and `mpc-<d>`
(model-predictive control, src/ai/mpc.py, options -d..+d s: mpc-5 steps of 1 s, mpc-15 steps of 5 s;
`mpcg-<d>`: same with the grey-box predictor, params.mpc.predictor).

    --scenarios c0,c0.5,c1,x0.8,x1.2     (x1.0 = c0, identical runs)
    --reuse results/validation-e3.json   rows of controls already there are not rerun

Besides TTI B open, the summary has the robust objective of the owner's strategy (A30):
J = mean + w (p90 - mean) of TTI B open over the seeds, w = params.mpc.robust_weight,
per controller and scenario, and J vs webster in %."""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.ai.env import Setup, plan_from_json, run_episode, step_with_events, world_spec
from src.ai.scenarios import DYNAMIC, events, setup_for, tod_schedule
from src.ai.params import AIParams
from src.simulation.control import advance
from src.simulation.parallel import build_sim

CMA_JSON = Path("results/cmaes-fixed-plan-aguirre-rust.json")
WEBSTER_JSON = Path("results/controls-la-serena-aguirre-ruta5-rust-g5-60.json")
WEBSTER_TOD_JSON = Path("results/webster-tod-aguirre.json")
SCENARIOS = {"c0": (0.0, 1.0), "c0.5": (0.5, 1.0), "c1": (1.0, 1.0),
             "x0.8": (0.0, 0.8), "x1.0": (0.0, 1.0), "x1.2": (0.0, 1.2)}
SCENARIOS.update({n: (0.0, 1.0) for n in DYNAMIC})   # dynamic-demand scenarios (src/ai/scenarios.py)
KEYS = ["tti_b_open", "tti_a_open", "spillback_s", "mean_abs_change_s", "virtual_backlog",
        # A1: trips that ended / were aborted, entry backlog, per request
        "tti_completed", "completed_trips", "aborted_trips", "completion_ratio", "entry_backlog",
        "entry_wait_veh_h", "delay_per_request_s"]
MPC_STEP = {5: 1, 15: 5}      # option step (s) of mpc-5 (11 options) and mpc-15 (7 options)


def robust_j(v, w: float) -> dict:
    """J = mean + w (p90 - mean), lower is better (A30)."""
    v = np.asarray(v, float)
    m, p90 = float(v.mean()), float(np.percentile(v, 90))
    return {"mean": m, "p90": p90, "J": m + w * (p90 - m)}


def mp_episode(seed, c, setup, params):
    spec = world_spec(seed, c, setup, params.world)
    spec = replace(spec, control="max_pressure", control_options={"min_green": 5.0, "max_green": 60.0},
                   warmup_s=params.env.warmup_s)
    sim = build_sim(spec)
    ev = events(setup, sim) if setup.scenario else []
    st = {"t0": sim.time, "i": 0}
    req0 = sim.core.snapshot()["requests"]
    step_with_events(sim, params.env.episode_s, ev, st, lambda s_, n: advance(s_, n))
    m = sim.metrics.window()
    req = m["requests"] - req0
    return {"tti_b_open": m["tti_total_open"], "tti_a_open": m["tti_mean_open"],
            "spillback_s": m["spillback_s"], "virtual_backlog": m["virtual_backlog"],
            "mean_abs_change_s": None, "tti_completed": m["tti_completed"],
            "completed_trips": m["completed_trips"], "aborted_trips": m["aborted_trips"],
            "completion_ratio": m["completed_trips"] / req if req else 0.0,
            "entry_backlog": m["entry_backlog"], "entry_wait_veh_h": m["entry_wait_s"] / 3600.0,
            "delay_per_request_s": (m["total_delay_s"] + m["entry_wait_s"]) / req if req else 0.0,
            "abort_top": []}


def job(j):
    torch.set_num_threads(1)
    kind, name, seed, sc = j["kind"], j["name"], j["seed"], j["sc"]
    c, tl = SCENARIOS[sc]
    setup = setup_for(sc, tl)
    # options travel in the job (workers are spawned: module globals set in main() are not inherited)
    if j.get("city"):
        setup = replace(setup, city=j["city"])
    if j.get("static_hour") is not None and setup.static_demand and setup.static_hour is None:
        setup = replace(setup, static_hour=j["static_hour"])
    webster_json, webster_tod_json = Path(j["webster"]), Path(j["webster_tod"])
    if kind == "mpc":
        d = int(name.split("-")[1])
        pred = "greybox" if name.startswith("mpcg-") else "physics"
        params = AIParams.from_dict({"mpc": {"max_delta_s": d, "step_s": MPC_STEP.get(d, 1), "predictor": pred}})
        r = run_episode(None, seed=seed, curriculum=c, params=params, setup=setup, mpc=True)
        return {"control": name, "seed": seed, "sc": sc, **{k: r[k] for k in KEYS},
                "abort_top": r["abort_top"], "mpc_decide_s": r["mpc"]["decide_s_mean"], "mpc": r["mpc"]}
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
                plan = json.loads(webster_json.read_text())["webster_greens"]
            sched = None
            if kind == "webster-tod":    # plans per clock hour, switched at the hour (A38)
                sched = tod_schedule(sc, json.loads(webster_tod_json.read_text())["plans"])
            r = run_episode(None, seed=seed, curriculum=c, params=params, setup=setup, plan=plan,
                            plan_schedule=sched)
    return {"control": name, "seed": seed, "sc": sc, **{k: r[k] for k in KEYS}, "abort_top": r["abort_top"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--city", default=None, help="network JSON (default: Aguirre v1)")
    ap.add_argument("--static-hour", type=int, default=None,
                    help="static scenarios without their own hour (c0): this hour of the table")
    ap.add_argument("--webster", default=str(WEBSTER_JSON), help="compare_controls.py output with the plain Webster plan")
    ap.add_argument("--webster-tod", default=str(WEBSTER_TOD_JSON), help="webster_tod.py output (plans per hour)")
    ap.add_argument("--processes", type=int, default=14)
    ap.add_argument("--seeds", default=",".join(str(s) for s in range(3001, 3011)))
    ap.add_argument("--nets", default="imitation-webster,e2-d,e2-head-long")
    ap.add_argument("--controls", default="fixed,webster,cma,max_pressure",
                    help="comma list of fixed, webster, cma, max_pressure, mpc-<d>")
    ap.add_argument("--scenarios", default=",".join(SCENARIOS))
    ap.add_argument("--reuse", default="", help="earlier validation json: its rows are reused (same control, seed, scenario)")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    ctrls = [("mpc" if c.startswith(("mpc-", "mpcg-")) else c, c) for c in a.controls.split(",") if c]
    ctrls += [("net", n) for n in a.nets.split(",") if n]
    scs = a.scenarios.split(",")
    old = {}
    if a.reuse:
        for r in json.loads(Path(a.reuse).read_text())["runs"]:
            old[(r["control"], r["seed"], r["sc"])] = r
    rows = [old[(n, s, sc)] for sc in scs for s in seeds for k, n in ctrls if (n, s, sc) in old]
    jobs = [{"kind": k, "name": n, "seed": s, "sc": sc, "city": a.city, "static_hour": a.static_hour,
             "webster": a.webster, "webster_tod": a.webster_tod}
            for sc in scs for s in seeds for k, n in ctrls if (n, s, sc) not in old]
    # webster-tod with a single plan equal to the plain Webster plan (static scenarios, 7:00-8:00)
    # is the same run: copy the webster rows instead of running it again
    alias = set()
    if "webster" in [n for _, n in ctrls] and "webster-tod" in [n for _, n in ctrls]:
        tp = json.loads(Path(a.webster_tod).read_text())["plans"]
        wp = json.loads(Path(a.webster).read_text())["webster_greens"]
        for sc in scs:
            sch = tod_schedule(sc, tp)
            if len(sch) == 1 and max(abs(x - y) for p_, q_ in zip(sch[0][1], wp) for x, y in zip(p_, q_)) < 1e-6:
                alias.add(sc)
        jobs = [j for j in jobs if not (j["name"] == "webster-tod" and j["sc"] in alias)]
    print(f"{len(rows)} rows reused, {len(jobs)} to run; webster-tod = webster in {sorted(alias)}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.processes) as ex:
        for i, r in enumerate(ex.map(job, jobs, chunksize=1)):
            rows.append(r)
            if i % 5 == 0:
                print(f"{i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    rows += [{**r, "control": "webster-tod", "alias_of": "webster"}
             for r in rows if r["control"] == "webster" and r["sc"] in alias]
    by = {}
    for r in rows:
        by.setdefault(r["sc"], {}).setdefault(r["control"], {})[r["seed"]] = r
    summary = {}
    for sc, d in by.items():
        summary[sc] = {}
        for name, runs in d.items():
            s = {}
            for k in KEYS:
                if k not in runs[seeds[0]]:
                    continue      # rows reused from before these measures
                v = [runs[x][k] for x in seeds]
                if v[0] is None:
                    continue
                s[k] = {"mean": float(np.mean(v)), "se": float(np.std(v, ddof=1) / np.sqrt(len(v)))}
            w = AIParams().mpc.robust_weight
            s["robust"] = robust_j([runs[x]["tti_b_open"] for x in seeds], w)
            for ref in ("webster", "webster-tod"):
                if ref in d:
                    jw = robust_j([d[ref][x]["tti_b_open"] for x in seeds], w)["J"]
                    s["robust"][f"J_pct_vs_{ref}"] = 100 * (s["robust"]["J"] / jw - 1)
            # A2: where the trips are aborted (all seeds)
            where = {}
            for x in seeds:
                for t in runs[x].get("abort_top", []):
                    where[t["label"]] = where.get(t["label"], 0) + t["n"]
            if where:
                s["abort_top"] = sorted(where.items(), key=lambda kv: -kv[1])[:10]
            if "mpc_decide_s" in runs[seeds[0]]:
                s["mpc_decide_s"] = float(np.mean([runs[x]["mpc_decide_s"] for x in seeds]))
            for ref in [r_ for r_ in ("fixed", "webster", "webster-tod") if r_ in d]:
                pct = [100 * (runs[x]["tti_b_open"] / d[ref][x]["tti_b_open"] - 1) for x in seeds]
                s[f"pct_vs_{ref}"] = {"mean": float(np.mean(pct)), "se": float(np.std(pct, ddof=1) / np.sqrt(len(pct))),
                                      "wins": int(sum(p < 0 for p in pct)), "n": len(pct)}
            summary[sc][name] = s
    Path(a.out).write_text(json.dumps({"seeds": seeds, "scenarios": SCENARIOS, "summary": summary,
                                       "runs": rows, "wall_s": time.time() - t0}, indent=1))
    for sc, dd in summary.items():
        print(sc)
        for name, s in dd.items():
            rb, pw = s["robust"], s["pct_vs_webster-tod" if "pct_vs_webster-tod" in s else "pct_vs_webster"]
            print(f"  {name:14s} TTI {s['tti_b_open']['mean']:.3f}  p90 {rb['p90']:.3f}  J {rb['J']:.3f} "
                  f"({rb.get('J_pct_vs_webster-tod', rb.get('J_pct_vs_webster', float('nan'))):+.1f}% vs ref)  "
                  f"paired {pw['mean']:+.1f}±{pw['se']:.1f}% wins {pw['wins']}/{pw['n']}")
            if "completed_trips" in s:
                print(f"  {'':14s} terminados {s['completed_trips']['mean']:.0f} (TTI {s['tti_completed']['mean']:.2f}, "
                      f"{100 * s['completion_ratio']['mean']:.0f} % de las solicitudes)  abortados "
                      f"{s['aborted_trips']['mean']:.0f}  cola de entrada {s['entry_backlog']['mean']:.0f} veh, "
                      f"{s['entry_wait_veh_h']['mean']:.0f} veh·h  demora/solicitud {s['delay_per_request_s']['mean']:.0f} s")
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
