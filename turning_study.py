#!/usr/bin/env python3
"""
Turning matrix, mini simulator and parallel scenarios on Aguirre / Ruta 5
(docs/investigacion/06-matriz-virajes-mini-simulador.md).

    .venv/bin/python turning_study.py collect      # episodes → build/turning/*.pkl
    .venv/bin/python turning_study.py analyse      # → results/turning-study-aguirre.json

Episodes: Rust engine, static EOD peak demand × U(0.8, 1.2) per episode,
15 min warm-up with the network's fixed plan, then 20 pulses of 180 s; at
each pulse every green moves by a random integer in [−5, +5] s (kept
within ±10 s of the base plan and [5, 60] s), set with Core.set_plan
(enters at the end of the running cycle). Training seeds fit the slow
memory, capacities and calibration; test seeds measure. On the test
seeds, at some pulses, parallel scenarios: clones of the core with and
without a ±5 s change on one green of one node, of several nodes at once,
and leave-one-out, each with R re-seeded futures (common random numbers).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.simulation.parallel import EnvSpec, build_sim
from src.simulation.turning import (
    BINS,
    MiniParams,
    MiniSim,
    Topology,
    TurningMatrix,
    counter_delta,
    estimate_stock,
    state_from_snapshot,
)

AGUIRRE = "data/cities/la-serena-aguirre-ruta5-v1.json"
OUT = Path("build/turning")
PULSE = 180
PULSES = 20
TRAIN_SEEDS = [101, 102, 103, 104, 105, 106]
TEST_SEEDS = [201, 202, 203, 204, 205, 206]
SCEN_PULSES = (3, 7, 11, 15)
K_NODES = 6
R_SEEDS = 4
HORIZON = 3


def spec_for(seed: int, scale: float) -> EnvSpec:
    return EnvSpec(seed=seed, city=AGUIRRE, config={"traffic_level": scale, "max_vehicles": 3000},
                   demand="eod", demand_options={"static": True}, start_hour=7.5,
                   randomize_signals=False, warmup_s=900.0, engine="rust")


def snapshot(sim) -> dict:
    c = sim.core
    a = c.approach_stats()
    ds = sim.dir_stats()
    return {
        "time": c.time,
        "counters": sim.probe_counters(),
        "intent": sim.lane_intent(BINS),
        "ds": ds,
        "sig": c.signal_state(),
        "plans": c.signal_plans(),
        "total_delay_s": c.total_delay_s,
        "entry_wait_s": c.entry_wait_s + c.entry_wait_pending_s,
        "completed": c.completed_trips,
        "spill_s": np.array(a["spillback_s"], float),
        "n_veh": c.n_vehicles,
    }


def outcome(sim) -> dict:
    """What a scenario run records at each pulse end."""
    c = sim.core
    ds = sim.dir_stats()
    return {
        "total_delay_s": c.total_delay_s,
        "entry_wait_s": c.entry_wait_s + c.entry_wait_pending_s,
        "completed": c.completed_trips,
        "left": float(np.sum(sim.probe_counters()["left"])),
        "occ": (np.array(ds["occ_stopped_m"]) + np.array(ds["occ_moving_m"])).astype(np.float32),
        "spill_s": np.array(c.approach_stats()["spillback_s"], np.float32),
    }


def walk(cur, base, rng):
    out = []
    for g, b in zip(cur, base):
        step = rng.integers(-5, 6, size=len(g))
        out.append([float(np.clip(x + s, max(5.0, bb - 10), min(60.0, bb + 10)))
                    for x, s, bb in zip(g, step, b)])
    return out


def run_future(sim, changes: dict, reseed: int | None, cur) -> list[dict]:
    """Clone, apply {controller: greens}, optionally re-seed, run HORIZON
    pulses holding the plans; outcomes at each pulse end (index 0 = start)."""
    twin = sim.clone()
    if reseed is not None:
        twin.reseed(reseed)
    for c, g in changes.items():
        twin.core.set_plan(c, g)
    outs = [outcome(twin)]
    for _ in range(HORIZON):
        twin.step(PULSE)
        outs.append(outcome(twin))
    return outs


def scenarios(sim, k: int, cur, rng) -> dict:
    n_ctrl = len(cur)
    nodes = rng.choice(n_ctrl, size=K_NODES, replace=False)
    chg = {}
    for c in nodes:
        stage = int(rng.integers(len(cur[c])))
        delta = float(rng.choice([-5.0, 5.0]))
        g = list(cur[c])
        g[stage] = float(np.clip(g[stage] + delta, 5.0, 60.0))
        chg[int(c)] = (stage, delta, g)
    seeds = [int(rng.integers(1, 2**31)) for _ in range(R_SEEDS)]
    runs = {}
    t0 = time.time()
    runs["det_a"] = run_future(sim, {}, None, cur)
    runs["det_b"] = run_future(sim, {}, None, cur)
    for c, (_, _, g) in chg.items():
        runs[("single_same", c)] = run_future(sim, {c: g}, None, cur)
    for r, s in enumerate(seeds):
        runs[("base", r)] = run_future(sim, {}, s, cur)
        runs[("all", r)] = run_future(sim, {c: g for c, (_, _, g) in chg.items()}, s, cur)
        for c, (_, _, g) in chg.items():
            runs[("single", c, r)] = run_future(sim, {c: g}, s, cur)
            runs[("loo", c, r)] = run_future(
                sim, {o: gg for o, (_, _, gg) in chg.items() if o != c}, s, cur)
    return {"k": k, "changes": chg, "seeds": seeds, "runs": runs, "secs": time.time() - t0}


def run_episode(args) -> str:
    seed, kind = args
    path = OUT / f"{kind}-{seed}.pkl"
    if path.exists():
        return str(path)
    rng = np.random.default_rng(seed)
    scale = float(rng.uniform(0.8, 1.2))
    sim = build_sim(spec_for(seed, scale))
    base = [list(g) for g in sim.core.fixed_greens()]
    cur = [list(g) for g in base]
    if kind == "train":
        sim.core.set_box_log(True)
    snaps, scen = [], []
    t0 = time.time()
    for k in range(PULSES):
        snap = snapshot(sim)
        if kind == "test" and k in SCEN_PULSES:
            scen.append(scenarios(sim, k, cur, np.random.default_rng(seed * 1000 + k)))
        cur = walk(cur, base, rng)
        for c, g in enumerate(cur):
            sim.core.set_plan(c, g)
        snap["set_plan"] = [list(g) for g in cur]
        snaps.append(snap)
        sim.step(PULSE)
    snaps.append(snapshot(sim))
    rec = {"seed": seed, "kind": kind, "scale": scale, "base": base, "snaps": snaps,
           "scen": scen, "secs": time.time() - t0}
    if kind == "train":
        rec["box_log"] = sim.core.take_box_log()
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(rec, f)
    tmp.rename(path)
    print(f"{kind} {seed} scale {scale:.2f} {time.time() - t0:.0f} s", flush=True)
    return str(path)


def collect(processes: int) -> None:
    jobs = [(s, "test") for s in TEST_SEEDS] + [(s, "train") for s in TRAIN_SEEDS]
    with Pool(processes) as pool:
        for p in pool.imap_unordered(run_episode, jobs):
            print("done", p, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["collect", "analyse"])
    ap.add_argument("--processes", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "collect":
        collect(a.processes)
    else:
        from turning_analysis import main as analyse_main
        analyse_main()
