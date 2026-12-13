#!/usr/bin/env python3
"""Verify that every dynamic scenario does what it says: per 5 min of the
controlled window, the vehicles that entered (demand served), the entry
backlog, the clock hour and, for the incident, the stop-line arrivals and the
queue of the blocked approach, next to the same seed without incident.

    .venv/bin/python scripts/check_scenarios.py --out results/check-scenarios.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.ai.env import run_episode, step_with_events, warm_world
from src.ai.params import AIParams
from src.ai.scenarios import events, setup_for

WEBSTER_JSON = Path("results/controls-la-serena-aguirre-ruta5-rust-g5-60.json")


def trace(name: str, seed: int, watch=None) -> dict:
    p = AIParams()
    setup = setup_for(name)
    w = warm_world(seed, 0.0, setup, p)
    sim = w.sim.clone()
    core = sim.core
    plan = json.loads(WEBSTER_JSON.read_text())["webster_greens"]
    for c, g in enumerate(plan):
        core.set_plan(c, g, p.env.min_green_s, p.env.max_green_s)
    ev = events(setup, sim)
    st = {"t0": sim.time, "i": 0}
    d = getattr(sim, "incident", {}).get("dir", watch)
    rows, prev = [], None
    for k in range(int(p.env.episode_s // 300)):
        step_with_events(sim, 300.0, ev, st)
        cur = {"spawned": core.total_spawned, "backlog": core.entry_backlog, "exits": core.exits,
               "arr": int(core.approach_stats()["arrivals"][d]) if d is not None else 0}
        q = core.queues()
        r = {"t_min": (k + 1) * 5, "clock_hour": round(core.clock_hour, 3),
             "entered_per_5min": cur["spawned"] - (prev["spawned"] if prev else core.total_spawned if k == 0 and False else 0)
             if prev else None,
             "entry_backlog": cur["backlog"], "vehicles": core.n_vehicles}
        if prev:
            r["entered_per_5min"] = cur["spawned"] - prev["spawned"]
            r["exits_per_5min"] = cur["exits"] - prev["exits"]
            r["watched_arrivals_per_5min"] = cur["arr"] - prev["arr"]
        if d is not None:
            r["watched_queue_veh"] = int(q["vehicles"][d])
            r["watched_queue_m"] = round(float(q["length_m"][d]), 1)
        rows.append(r)
        prev = cur
    m = sim.metrics.window()
    return {"scenario": name, "seed": seed, "incident": getattr(sim, "incident", None), "watched_dir": d,
            "tti_b_open": m["tti_total_open"], "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3001)
    ap.add_argument("--out", default="results/check-scenarios.json")
    a = ap.parse_args()
    out = {}
    inc = trace("incidente", a.seed)
    d = inc["watched_dir"]
    out["incidente"] = inc
    out["static (sin incidente)"] = trace("", a.seed, watch=d)
    for n in ("pico", "punta-sube", "punta-baja"):
        out[n] = trace(n, a.seed)
    Path(a.out).write_text(json.dumps(out, indent=1))
    for n, t in out.items():
        print(f"\n{n}  (TTI B open {t['tti_b_open']:.3f}, incident {t['incident']})")
        keys = [k for k in t["rows"][1] if k != "t_min"]
        print("t_min " + " ".join(f"{k[:14]:>14s}" for k in keys))
        for r in t["rows"]:
            print(f"{r['t_min']:5d} " + " ".join(f"{str(r.get(k, '')):>14s}" for k in keys))


if __name__ == "__main__":
    main()
