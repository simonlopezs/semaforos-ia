#!/usr/bin/env python3
"""
Local merit of a green change (docs/investigacion/06-matriz-virajes-mini-simulador.md, section 6).

    PYTHONPATH=build/core-dev nice -n 19 .venv/bin/python merit_study.py collect --processes 2
    PYTHONPATH=build/core-dev .venv/bin/python merit_study.py analyse

Aguirre / Ruta 5, Rust engine, static EOD peak demand. From sampled states
(episode seed, pulse), for signalised nodes: a clone with +-5 s on one green
against a clone without it, both re-seeded with the SAME seed s_k (K_MAX pairs
per trial, common seeds across trials). Each run keeps the cumulative
delay of every dir (Core.approach_stats()["delay_s"]) and the network total at
the end of each of 3 pulses; the rings are cut afterwards from the topology.
Also joint runs (4 nearby nodes changed together, 4 far apart) for additivity,
and timings for the CPU cost.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

AGUIRRE = "data/cities/la-serena-aguirre-ruta5-v1.json"
OUT = Path("build/merit")
PULSE = 180.0
HORIZON = 3
K_MAX = 16
K_JOINT = 8
SEEDS = [301, 302, 303, 304]
PULSES = (3, 8, 13)
N_NEAR, N_FAR = 4, 4

_TOPO = None
REVERSE = False


def topo():
    global _TOPO
    if _TOPO is None:
        from src.simulation.fast_core import shell_sim
        from src.simulation.fast_export import export_network
        from src.simulation.turning import Topology
        from turning_study import spec_for
        _TOPO = Topology.from_export(export_network(shell_sim(spec_for(1, 1.0))))
    return _TOPO


def rings(t):
    """Per controller: dirs touching its node (ring 1: 1 block; in and out)
    and dirs touching the node or its neighbours (ring 2: 2 blocks)."""
    n_nodes = int(max(t.dir_exit.max(), t.dir_entry.max())) + 1
    inc = [[] for _ in range(n_nodes)]
    for d in range(t.n_dirs):
        for n in (t.dir_exit[d], t.dir_entry[d]):
            if n >= 0:
                inc[int(n)].append(d)
    nbrs = [set() for _ in range(n_nodes)]
    for d in range(t.n_dirs):
        a, b = int(t.dir_entry[d]), int(t.dir_exit[d])
        if a >= 0 and b >= 0:
            nbrs[a].add(b)
            nbrs[b].add(a)
    out = []
    for c in range(t.n_ctrl):
        n = int(t.ctrl_node[c])
        r1 = set(inc[n])
        r1_in = {d for d in r1 if t.dir_exit[d] == n}
        r2 = set(r1)
        for m in nbrs[n]:
            r2 |= set(inc[m])
        out.append({"in": sorted(r1_in), "r1": sorted(r1), "r2": sorted(r2), "nbrs": sorted(nbrs[n])})
    return out


def hop_dist(t, c0):
    """Graph hops between controller nodes (BFS over nodes)."""
    n_nodes = int(max(t.dir_exit.max(), t.dir_entry.max())) + 1
    adj = [set() for _ in range(n_nodes)]
    for d in range(t.n_dirs):
        a, b = int(t.dir_entry[d]), int(t.dir_exit[d])
        if a >= 0 and b >= 0:
            adj[a].add(b)
            adj[b].add(a)
    dist = {int(t.ctrl_node[c0]): 0}
    q = [int(t.ctrl_node[c0])]
    while q:
        u = q.pop(0)
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return [dist.get(int(t.ctrl_node[c]), 99) for c in range(t.n_ctrl)]


def read(sim):
    c = sim.core
    return (np.array(c.approach_stats()["delay_s"], np.float32), float(c.total_delay_s))


def run_future(sim, changes, seed):
    twin = sim.clone()
    t0 = time.process_time()
    twin.reseed(seed)
    for c, g in changes.items():
        twin.core.set_plan(c, g)
    ap, tot = [], []
    a, b = read(twin)
    ap.append(a); tot.append(b)
    for _ in range(HORIZON):
        twin.step(PULSE)
        a, b = read(twin)
        ap.append(a); tot.append(b)
    return {"ap": np.stack(ap), "tot": np.array(tot), "cpu": time.process_time() - t0}


def pick_nodes(t, R, rng):
    c0 = int(rng.integers(t.n_ctrl))
    hd = hop_dist(t, c0)
    near = [c0] + [c for c in np.argsort(hd, kind="stable") if c != c0][:N_NEAR - 1]
    near = [int(c) for c in near]
    # far: greedy, ring-2 disjoint from everything chosen and each other, >= 5 hops from the cluster
    far, used = [], set().union(*(R[c]["r2"] for c in near))
    for c in rng.permutation(t.n_ctrl):
        c = int(c)
        if c in near or min(hop_dist(t, c)[n] for n in near) < 5:
            continue
        if set(R[c]["r2"]) & used:
            continue
        far.append(c)
        used |= set(R[c]["r2"])
        if len(far) == N_FAR:
            break
    return near, far


def unit(args):
    seed, k = args
    path = OUT / f"state-{seed}-{k}.pkl"
    if path.exists():
        return str(path)
    from src.simulation.parallel import build_sim
    from turning_study import spec_for
    t = topo()
    R = rings(t)
    rng = np.random.default_rng(seed * 100 + k)
    scale = float(np.random.default_rng(seed).uniform(0.8, 1.2))
    sim = build_sim(spec_for(seed, scale))
    sim.step(PULSE * k)
    cur = [list(g) for g in sim.core.fixed_greens()]
    near, far = pick_nodes(t, R, rng)
    chg = {}
    for c in near + far:
        stage = int(rng.integers(len(cur[c])))
        delta = float(rng.choice([-5.0, 5.0]))
        g = list(cur[c])
        g[stage] = float(np.clip(g[stage] + delta, 5.0, 60.0))
        chg[c] = {"stage": stage, "delta": delta, "g": g}
    seeds = [int(rng.integers(1, 2**31)) for _ in range(K_MAX)]
    t0 = time.time()
    clone_t = []
    for _ in range(3):
        a = time.process_time(); sim.clone(); clone_t.append(time.process_time() - a)
    runs = {}
    for r, s in enumerate(seeds):
        runs[("base", r)] = run_future(sim, {}, s)
    for c, d in chg.items():
        for r, s in enumerate(seeds):
            runs[("one", c, r)] = run_future(sim, {c: d["g"]}, s)
    for name, nodes in (("near", near), ("far", far)):
        for r, s in enumerate(seeds[:K_JOINT]):
            runs[(name, r)] = run_future(sim, {c: chg[c]["g"] for c in nodes}, s)
    rec = {"seed": seed, "k": k, "scale": scale, "time": sim.core.time, "near": near, "far": far,
           "chg": chg, "seeds": seeds, "runs": runs, "clone_cpu": clone_t, "wall": time.time() - t0,
           "n_veh": sim.core.n_vehicles}
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(rec, f)
    tmp.rename(path)
    print(f"state {seed}/{k}: {len(runs)} runs, {rec['wall']:.0f} s", flush=True)
    return str(path)


def collect(processes):
    jobs = [(s, k) for s in SEEDS for k in PULSES]
    if REVERSE:
        jobs = jobs[::-1]
    with Pool(processes) as pool:
        for p in pool.imap_unordered(unit, jobs):
            print("done", p, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "analyse"])
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--reverse", action="store_true")
    a = ap.parse_args()
    REVERSE = a.reverse
    if a.cmd == "collect":
        collect(a.processes)
    else:
        from merit_analysis import main
        main()
