#!/usr/bin/env python3
"""
How much is coordination worth? (A52, docs/coordinacion-desfases.md)

Per sector, morning peak (static hour 7), seeds 1-5, 900 s warm-up + 3600 s, Webster greens
(results/controls-<sector>-c40.json: common cycle for all groups, A46):

  independent   Webster as the baselines run it (no offset steering)
  sync0         common cycle, phi = 0 for every controller (all start stage 0 together)
  random-k      common cycle, random phi (3 draws): the spread of "any" offsets
  wave-<axis><sign>   green-wave rule: phi from the travel time at 35 km/h along an axis
  optimised     (1+lambda) search over phi per unit starting from the best rule, on
                optimisation seeds 11-12 (not the evaluation ones), then measured on 1-5

    .venv/bin/python scripts/coordination_study.py --sector la-serena-centro-este
    .venv/bin/python scripts/coordination_study.py --sector la-serena-aguirre-ruta5 --plan results/...json

Writes results/coordination-<sector>.json. Two processes at most.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

WEBSTER = {"la-serena-centro-este": "results/controls-la-serena-centro-este-c40.json",
           "la-serena-aguirre-ruta5": "results/controls-la-serena-aguirre-ruta5-v2-rust-g5-60-c40.json"}
KEYS = ["tti_b_open", "tti_a_open", "total_stops", "delay_veh_h", "spillback_s", "completed_trips"]


def make_coord(spec):
    """Picklable description -> coord(co, greens) -> (cycle, phase)."""
    if spec is None:
        return None
    from src.ai.coordination import green_wave_phase

    def fn(co, greens):
        s = co.s
        n = len(s.ctrl_ids)
        kind = spec["kind"]
        if kind == "sync0":
            ph = np.where(s.group >= 0, 0.0, np.nan)
        elif kind == "random":
            r = np.random.default_rng(spec["seed"]).uniform(0, co.cycle.max(), s.unit.max() + 1)
            ph = np.where(s.group >= 0, r[s.unit], np.nan)
        elif kind == "wave":
            ph = green_wave_phase(s, greens, co.cycle, spec["axis"], spec["sign"], spec.get("kmh", 35.0))
        elif kind == "phase":
            ph = np.array(spec["phase"], float)
        else:
            raise ValueError(kind)
        return None, ph
    return fn


def run_job(job):
    import torch
    torch.set_num_threads(1)
    from src.ai.env import Setup, run_episode
    from src.ai.params import AIParams
    setup = Setup(city=f"data/cities/{job['sector']}.json", static_hour=7)
    r = run_episode(None, seed=job["seed"], curriculum=0.0, params=AIParams(), setup=setup,
                    plan=job["plan"], coord=make_coord(job["coord"]))
    return {"seed": job["seed"], **{k: float(r[k]) for k in KEYS}}


def evaluate(ex, sector, plan, spec, seeds):
    jobs = [{"sector": sector, "plan": plan, "coord": spec, "seed": s} for s in seeds]
    rows = list(ex.map(run_job, jobs))
    return {k: float(np.mean([r[k] for r in rows])) for k in KEYS} | {
        "tti_b_open_sd": float(np.std([r["tti_b_open"] for r in rows])), "rows": rows}


def structure(sector):
    from src.ai.env import Setup, world_spec
    from src.ai.params import AIParams
    from src.ai.coordination import build_structure
    from src.simulation.parallel import build_sim
    setup = Setup(city=f"data/cities/{sector}.json", static_hour=7)
    sim = build_sim(world_spec(1, 0.0, setup, AIParams().world))
    return build_structure(sim, 400.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sector", required=True)
    ap.add_argument("--plan", default=None)
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--opt-seeds", default="11,12")
    ap.add_argument("--gens", type=int, default=12)
    ap.add_argument("--lam", type=int, default=8)
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-random", type=int, default=3)
    ap.add_argument("--resume", action="store_true", help="keep the variants and optimisation already in --out")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    opt_seeds = [int(x) for x in a.opt_seeds.split(",")]
    plan = json.loads(Path(a.plan or WEBSTER[a.sector]).read_text())["webster_greens"]
    out = Path(a.out or f"results/coordination-{a.sector}.json")
    s = structure(a.sector)
    print(f"{a.sector}: {len(s.ctrl_ids)} controllers, {len(set(s.unit))} units, {s.n_groups} groups "
          f"{[int((s.group == g).sum()) for g in range(s.n_groups)]}", flush=True)
    res = {"sector": a.sector, "seeds": seeds, "opt_seeds": opt_seeds, "variants": {}}
    if a.resume and out.exists():
        res = json.loads(out.read_text())
    t0 = time.time()
    with ProcessPoolExecutor(a.processes) as ex:
        variants = {"independent": None, "sync0": {"kind": "sync0"}}
        for k in range(a.n_random):
            variants[f"random-{k}"] = {"kind": "random", "seed": 100 + k}
        for ax in (0, 1):
            for sg in (1, -1):
                variants[f"wave-axis{ax}{'+' if sg > 0 else '-'}"] = {"kind": "wave", "axis": ax, "sign": sg}
        for name, spec in variants.items():
            if name in res["variants"]:
                continue
            res["variants"][name] = {"spec": spec, **evaluate(ex, a.sector, plan, spec, seeds)}
            v = res["variants"][name]
            print(f"{name:18s} TTI B open {v['tti_b_open']:.3f} +-{v['tti_b_open_sd']:.3f}  stops {v['total_stops']:.0f}"
                  f"  [{time.time() - t0:.0f}s]", flush=True)
            out.write_text(json.dumps(res, indent=1))
        # optimisation of phi per unit from the best rule (selected on the optimisation seeds)
        waves = {k: v for k, v in variants.items() if k.startswith("wave")}
        if "opt" in res:
            best = res["opt"]["rule"]
        else:
            sel = {k: evaluate(ex, a.sector, plan, v, opt_seeds)["tti_b_open"] for k, v in waves.items()}
            best = min(sel, key=sel.get)
            print("rule selected on opt seeds:", best, sel, flush=True)
        from src.ai.env import Setup  # noqa: F401
        # phase vector of the rule: recompute here
        from src.ai.params import AIParams
        from src.ai.env import world_spec
        from src.simulation.parallel import build_sim
        from src.ai.coordination import Coordination
        setup = Setup(city=f"data/cities/{a.sector}.json", static_hour=7)
        sim = build_sim(world_spec(1, 0.0, setup, AIParams().world))
        co = Coordination(sim, AIParams().env)
        _, ph = make_coord(variants[best])(co, plan)
        cyc = float(co.cycle.max())
        hist = [tuple(h) for h in res["opt"]["history"]] if "opt" in res else []
        if hist:
            ph = np.array(res["opt"]["phase"], float)
            cur = hist[-1][1]
        else:
            cur = evaluate(ex, a.sector, plan, {"kind": "phase", "phase": ph.tolist()}, opt_seeds)["tti_b_open"]
            hist = [(0, cur)]
        rng = np.random.default_rng(7 + len(hist))
        units = np.unique(s.unit[s.group >= 0])
        for g in range(len(hist) - 1, a.gens):
            cands = []
            for _ in range(a.lam):
                k = int(rng.integers(1, 6))
                chosen = rng.choice(units, size=min(k, len(units)), replace=False)
                step = rng.choice([-15, -10, -5, 5, 10, 15], size=len(chosen))
                p = ph.copy()
                for u, d in zip(chosen, step):
                    p[s.unit == u] = (p[s.unit == u] + d) % cyc
                cands.append(p)
            scores = []
            for p in cands:
                scores.append(evaluate(ex, a.sector, plan, {"kind": "phase", "phase": p.tolist()}, opt_seeds)["tti_b_open"])
            j = int(np.argmin(scores))
            if scores[j] < cur:
                cur, ph = scores[j], cands[j]
            hist.append((g + 1, cur))
            print(f"gen {g + 1:2d}  best {cur:.4f}  [{time.time() - t0:.0f}s]", flush=True)
            res["opt"] = {"rule": best, "history": hist, "phase": ph.tolist()}
            out.write_text(json.dumps(res, indent=1))
        spec = {"kind": "phase", "phase": ph.tolist()}
        res["variants"]["optimised"] = {"spec": spec, **evaluate(ex, a.sector, plan, spec, seeds)}
        v = res["variants"]["optimised"]
        print(f"optimised          TTI B open {v['tti_b_open']:.3f} +-{v['tti_b_open_sd']:.3f}  stops {v['total_stops']:.0f}", flush=True)
        out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
