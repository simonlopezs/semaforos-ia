#!/usr/bin/env python3
"""
Seed noise and the ceiling of an optimised fixed plan (Aguirre / Ruta 5, Rust).

    nice -n 19 .venv/bin/python optimize_fixed_plan.py noise      [--seeds 20]
    nice -n 19 .venv/bin/python optimize_fixed_plan.py optimize   [--hours 3]
    nice -n 19 .venv/bin/python optimize_fixed_plan.py validate

noise     fixed plan on N seeds (warm-up 900 + 3600 s): mean, sd and CV of the
          measures, seeds needed to detect a 2 % / 5 % TTI B difference, and
          the sd of the paired difference fixed - webster on common seeds.
          -> results/seed-noise-aguirre-rust.json
optimize  CMA-ES over every green of every multi-stage node, in [0,1]
          (green = 5 + 55 x), fixed plan for the whole episode, objective =
          mean TTI B OPEN (tti_total_open: trips that ended + under way +
          requests waiting to enter, virtual backlog included; a plan cannot
          improve it by serving less) over common seeds, new seeds each
          generation, warm-up 900 + 1800 s. Starts at the current plan.
          Also logged per generation: TTI A open, PTI, trips, virtual
          backlog, spillback. Resumable (results/cmaes-state.pkl).
          -> results/cmaes-fixed-plan-aguirre-rust.json
          (runs with the previous metric: *-oldmetric.* files)
validate  best plan vs current fixed, webster and max_pressure, 10 fresh
          seeds, warm-up 900 + 3600 s, demand x0.8 / x1.0 / x1.2.
          Adds "validation" to the same JSON.

Everything uses engine="rust" and the same static peak demand as
compare_controls.py. Training seeds are >= 5000, noise seeds 1..N,
validation seeds 1001..1010: the three sets never overlap.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import statistics
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from compare_controls import AGUIRRE, cached_run_many
from src.simulation.fast_core import shell_sim
from src.simulation.parallel import EnvSpec, run_many

WARMUP = 900.0
REF = Path("results/controls-la-serena-aguirre-ruta5-rust-g5-60.json")
NOISE_OUT = Path("results/seed-noise-aguirre-rust.json")
CMA_OUT = Path("results/cmaes-fixed-plan-aguirre-rust.json")
STATE = Path("results/cmaes-state.pkl")
GMIN, GMAX = 5.0, 60.0
VAL_SEEDS = list(range(1001, 1011))

MEASURES = ["tti_total", "tti_mean", "pti", "avg_delay_per_trip_s", "total_delay_s",
            "spillback_s", "entry_wait_s", "completed_trips", "aborted_trips", "virtual_backlog", "tti_total_open", "tti_mean_open"]
Z = {0.95: 1.959964, 0.80: 0.841621, 0.90: 1.281552, 0.975: 1.959964}


def spec(seed: int, traffic: float = 1.0, **kw) -> EnvSpec:
    return EnvSpec(seed=seed, city=AGUIRRE, config={"traffic_level": traffic, "max_vehicles": 3000},
                   demand="eod", demand_options={"static": True}, start_hour=7.5,
                   randomize_signals=False, warmup_s=WARMUP, engine="rust", **kw)


def fixed_spec(seed: int, greens, traffic: float = 1.0) -> EnvSpec:
    return spec(seed, traffic, control="fixed", control_options={"greens": greens})


def current_plan() -> list[list[float]]:
    s = shell_sim(spec(1))
    return [list(s.city.signal_controllers[i].fixed_green) for i in s.signalised_ids]


def node_labels() -> list[str]:
    """Stable node names: ids are random per build, positions are not
    (signalised_ids is ordered by position). "k:x,y" in that order."""
    s = shell_sim(spec(1))
    return [f"{k}:{s.city.intersections[i].position.x:.0f},{s.city.intersections[i].position.y:.0f}"
            for k, i in enumerate(s.signalised_ids)]


def webster_plan() -> list[list[float]]:
    return json.loads(REF.read_text())["webster_greens"]


def mp_spec(seed: int, traffic: float = 1.0) -> EnvSpec:
    return spec(seed, traffic, control="max_pressure",
                control_options={"min_green": GMIN, "max_green": GMAX})


def stat(vals: list[float]) -> dict:
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": m, "sd": sd, "cv": sd / m if m else 0.0}


def n_needed(sd: float, delta: float, conf: float = 0.95, power: float = 0.80, paired: bool = False) -> int:
    """Seeds per plan to detect a mean difference `delta` (two-sided test).
    unpaired: sd of one run, 2 sd^2; paired: sd of the difference.
    Normal approximation with Guenther's +z^2/4 small-sample term."""
    za, zb = Z[1 - (1 - conf) / 2], Z[power]
    n = (1 if paired else 2) * (za + zb) ** 2 * sd ** 2 / delta ** 2 + za ** 2 / 4
    return math.ceil(n)


# --------------------------------------------------------------------- noise

def cmd_noise(a) -> None:
    t0 = time.time()
    seeds = list(range(1, a.seeds + 1))
    kw = {"processes": a.processes}
    cur, web = current_plan(), webster_plan()
    fixed = cached_run_many([fixed_spec(s, cur) for s in seeds], a.seconds, **kw)
    pair_seeds = seeds[:10]
    webster = cached_run_many([fixed_spec(s, web) for s in pair_seeds], a.seconds, **kw)

    stats = {k: stat([r[k] for r in fixed]) for k in MEASURES}
    stats["stops_per_trip"] = stat([r["total_stops"] / max(1, r["completed_trips"]) for r in fixed])
    stats["total_delay_veh_h"] = stat([r["total_delay_s"] / 3600 for r in fixed])
    stats["entry_wait_veh_h"] = stat([r["entry_wait_s"] / 3600 for r in fixed])

    sd_b = stats["tti_total"]["sd"]
    mean_b = stats["tti_total"]["mean"]
    paired = {}
    for k in MEASURES:
        d = [f[k] - w[k] for f, w in zip(fixed[:10], webster)]
        paired[k] = {"mean_diff": statistics.mean(d), "sd_diff": statistics.stdev(d),
                     "sd_unpaired_equiv": math.sqrt(statistics.variance([r[k] for r in fixed[:10]])
                                                    + statistics.variance([r[k] for r in webster])),
                     }
        paired[k]["corr"] = float(np.corrcoef([f[k] for f in fixed[:10]], [w[k] for w in webster])[0, 1])
    sd_pair = paired["tti_total"]["sd_diff"]
    sd_unp = paired["tti_total"]["sd_unpaired_equiv"]

    need = {}
    for rel in (0.02, 0.05):
        delta = rel * mean_b
        need[f"{int(rel * 100)}%"] = {
            "delta_tti_b": delta,
            "unpaired_per_plan_power80": n_needed(sd_b, delta),
            "unpaired_per_plan_power95": n_needed(sd_b, delta, power=0.95),
            "paired_power80": n_needed(sd_pair, delta, paired=True),
            "paired_power95": n_needed(sd_pair, delta, power=0.95, paired=True),
        }
    out = {"seeds": seeds, "seconds": a.seconds, "warmup": WARMUP, "traffic": 1.0,
           "plan": "current fixed (all stages 30 s)", "stats": stats,
           "paired_fixed_vs_webster": {"seeds": pair_seeds, "per_measure": paired,
                                       "tti_b_sd_ratio_paired_over_unpaired": sd_pair / sd_unp},
           "seeds_needed_tti_b": need, "confidence": 0.95,
           "runs": [{k: r[k] for k in r if k not in ("stage_lane_flows", "groups")} for r in fixed],
           "runs_webster": [{k: r[k] for k in r if k not in ("stage_lane_flows", "groups")} for r in webster],
           "wall_s": time.time() - t0}
    NOISE_OUT.write_text(json.dumps(out, indent=1))
    print(f"{'measure':24s}{'mean':>12s}{'sd':>10s}{'CV %':>8s}")
    for k, v in stats.items():
        print(f"{k:24s}{v['mean']:12.2f}{v['sd']:10.2f}{100 * v['cv']:8.2f}")
    print("paired sd TTI B", sd_pair, "unpaired equiv", sd_unp, "corr", paired["tti_total"]["corr"])
    print(json.dumps(need, indent=1))
    print(NOISE_OUT)


# ------------------------------------------------------------------ optimise

def to_greens(x, template: list[list[float]]) -> list[list[float]]:
    """x in [0,1]^n -> greens per node (single-stage nodes keep their plan)."""
    out, k = [], 0
    for g in template:
        if len(g) > 1:
            out.append([GMIN + (GMAX - GMIN) * float(min(1.0, max(0.0, v))) for v in x[k:k + len(g)]])
            k += len(g)
        else:
            out.append(list(g))
    return out


def to_x(greens: list[list[float]]) -> list[float]:
    return [(v - GMIN) / (GMAX - GMIN) for g in greens if len(g) > 1 for v in g]


OPEN_KEYS = {"tti_b": "tti_total_open", "tti_a": "tti_mean_open", "pti": "pti",
             "trips": "completed_trips", "vbacklog": "virtual_backlog", "spill": "spillback_s",
             "delay": "avg_delay_per_trip_s"}


def evaluate(plans: list[list[list[float]]], seeds: list[int], seconds: float, processes: int):
    """Mean of the measures of each plan over the common seeds. The objective
    is `tti_b` = TTI B open (tti_total_open)."""
    specs = [fixed_spec(s, p) for p in plans for s in seeds]
    runs = run_many(specs, seconds, processes=processes)
    n = len(seeds)
    return [{k: statistics.mean(r[v] for r in runs[i * n:(i + 1) * n]) for k, v in OPEN_KEYS.items()}
            for i in range(len(plans))]


def cmd_optimize(a) -> None:
    import cma
    template = current_plan()
    x0 = to_x(template)
    n = len(x0)
    deadline = time.time() + a.hours * 3600
    if a.resume and STATE.exists():
        st = pickle.loads(STATE.read_bytes())
        es, hist, elapsed0, rng = st["es"], st["hist"], st["elapsed"], st["rng"]
        print(f"resuming at generation {len(hist)}", flush=True)
    else:
        es = cma.CMAEvolutionStrategy(
            x0, a.sigma, {"bounds": [0, 1], "popsize": a.popsize, "seed": 1, "verbose": -9,
                          "tolfun": 0, "tolfunhist": 0, "tolflatfitness": 10 ** 6, "tolx": 1e-4})
        hist, elapsed0, rng = [], 0.0, random.Random(5000)
    t_start = time.time()
    print(f"n={n} popsize={es.popsize} sigma0={a.sigma}", flush=True)
    while True:
        elapsed = elapsed0 + time.time() - t_start
        if time.time() > deadline or len(hist) >= a.max_gen:
            break
        seeds = [5000 + rng.randrange(10 ** 6) for _ in range(a.eval_seeds)]
        xs = es.ask()
        mean_x = list(es.mean)
        plans = [to_greens(x, template) for x in xs] + [to_greens(mean_x, template), template]
        res = evaluate(plans, seeds, a.seconds, a.processes)
        fit = [r["tti_b"] for r in res[:len(xs)]]        # TTI B open: minimised
        es.tell(xs, fit)
        h = {"gen": len(hist) + 1, "seeds": seeds, "elapsed_s": time.time() - t_start + elapsed0,
             "pop_mean": statistics.mean(fit), "pop_best": min(fit),
             "mean_plan": res[-2], "current_plan": res[-1],
             "mean_plan_tti_b": res[-2]["tti_b"], "current_plan_tti_b": res[-1]["tti_b"],
             "sigma": float(es.sigma), "xmean": [float(v) for v in es.mean]}
        h["gain_pct"] = 100 * (h["mean_plan_tti_b"] / h["current_plan_tti_b"] - 1)
        hist.append(h)
        STATE.write_bytes(pickle.dumps({"es": es, "hist": hist, "rng": rng,
                                        "elapsed": time.time() - t_start + elapsed0}))
        mp, cp = h["mean_plan"], h["current_plan"]
        print(f"gen {h['gen']:3d} {h['elapsed_s'] / 60:6.1f} min  TTI B open: pop {h['pop_mean']:.3f} "
              f"best {h['pop_best']:.3f}  mean-plan {mp['tti_b']:.3f} vs current "
              f"{cp['tti_b']:.3f} ({h['gain_pct']:+.1f} %)  | mean-plan TTI A {mp['tti_a']:.3f} PTI {mp['pti']:.1f} "
              f"trips {mp['trips']:.0f} (cur {cp['trips']:.0f}) vbacklog {mp['vbacklog']:.0f} (cur {cp['vbacklog']:.0f}) "
              f"spill {mp['spill']:.0f}  sigma {h['sigma']:.3f}", flush=True)
        write_cma_json(template, hist, a, partial=True)
        if es.sigma < 0.01:
            print("converged (sigma < 0.01)")
            break
    write_cma_json(template, hist, a, partial=False)


def write_cma_json(template, hist, a, partial: bool) -> None:
    old = json.loads(CMA_OUT.read_text()) if CMA_OUT.exists() else {}
    best_x = hist[-1]["xmean"]
    greens = to_greens(best_x, template)
    ids = node_labels()
    out = {**old, "partial": partial, "args": {k: v for k, v in vars(a).items() if k != "fn"},
           "generations": len(hist), "wall_s": hist[-1]["elapsed_s"],
           "best_plan_xmean": best_x, "node_labels": ids, "greens": dict(zip(ids, greens)),
           "curve": [{k: v for k, v in h.items() if k not in ("xmean", "seeds")} for h in hist]}
    CMA_OUT.write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------ validate

def cmd_validate(a) -> None:
    t0 = time.time()
    import compare_controls
    data = json.loads(CMA_OUT.read_text())
    out_path = Path(a.out) if a.out else CMA_OUT
    if a.cache:
        compare_controls.CACHE = Path(a.cache)   # a changed metric must not reuse old runs
    opt = to_greens(data["best_plan_xmean"], current_plan())
    data["node_labels"] = node_labels()
    data["greens"] = dict(zip(data["node_labels"], opt))
    plans = {"current_fixed": current_plan(), "cmaes": opt, "webster": webster_plan()}
    kw = {"processes": a.processes}
    result: dict = {}
    for traffic in (a.traffic or (0.8, 1.0, 1.2)):
        by: dict[str, list[dict]] = {}
        for name, plan in plans.items():
            by[name] = cached_run_many([fixed_spec(s, plan, traffic) for s in VAL_SEEDS], a.seconds, **kw)
        by["max_pressure"] = cached_run_many([mp_spec(s, traffic) for s in VAL_SEEDS], a.seconds, **kw)
        summ = {}
        for name, rs in by.items():
            summ[name] = {k: stat([r[k] for r in rs]) for k in MEASURES}
            summ[name]["stops_per_trip"] = stat([r["total_stops"] / max(1, r["completed_trips"]) for r in rs])
            # paired difference vs the current plan (common seeds)
            summ[name]["paired_vs_current"] = {}
            for k in MEASURES:
                d = [r[k] / c[k] - 1 for r, c in zip(rs, by["current_fixed"]) if c[k]]
                summ[name]["paired_vs_current"][k] = {
                    "mean_pct": 100 * statistics.mean(d),
                    "sd_pct": 100 * (statistics.stdev(d) if len(d) > 1 else 0.0),
                    "se_pct": 100 * (statistics.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else 0.0)}
        result[str(traffic)] = summ
    data["validation"] = {"seeds": VAL_SEEDS, "seconds": a.seconds, "warmup": WARMUP, "by_traffic": result,
                          "wall_s": time.time() - t0}
    out_path.write_text(json.dumps(data, indent=1))
    for traffic, summ in result.items():
        print(f"\ntraffic x{traffic}")
        for name, m in summ.items():
            p = m["paired_vs_current"]
            print(f"{name:14s} TTI B abierto {m['tti_total_open']['mean']:.3f} ({p['tti_total_open']['mean_pct']:+.1f} %)  TTI B {m['tti_total']['mean']:.3f} ({p['tti_total']['mean_pct']:+.1f} %)  "
                  f"delay {m['avg_delay_per_trip_s']['mean']:.1f} ({p['avg_delay_per_trip_s']['mean_pct']:+.1f} %)  "
                  f"spill {m['spillback_s']['mean']:.0f} ({p['spillback_s']['mean_pct']:+.1f} %)  "
                  f"entry {m['entry_wait_s']['mean'] / 3600:.0f} h ({p['entry_wait_s']['mean_pct']:+.1f} %)")
    print(out_path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("noise")
    n.add_argument("--seeds", type=int, default=20)
    n.add_argument("--seconds", type=float, default=3600.0)
    n.add_argument("--processes", type=int, default=4)
    n.set_defaults(fn=cmd_noise)
    o = sub.add_parser("optimize")
    o.add_argument("--hours", type=float, default=3.0)
    o.add_argument("--max-gen", type=int, default=10 ** 6)
    o.add_argument("--sigma", type=float, default=0.15)
    o.add_argument("--popsize", type=int, default=None)
    o.add_argument("--eval-seeds", type=int, default=3)
    o.add_argument("--seconds", type=float, default=1800.0)
    o.add_argument("--processes", type=int, default=4)
    o.add_argument("--resume", action="store_true")
    o.set_defaults(fn=cmd_optimize)
    v = sub.add_parser("validate")
    v.add_argument("--seconds", type=float, default=3600.0)
    v.add_argument("--processes", type=int, default=4)
    v.add_argument("--traffic", type=float, nargs="*", default=None, help="levels (default 0.8 1.0 1.2)")
    v.add_argument("--out", default=None, help="output json (default: the CMA-ES json, rewritten)")
    v.add_argument("--cache", default=None, help="cache dir for the runs (default results/cache)")
    v.set_defaults(fn=cmd_validate)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
