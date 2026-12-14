#!/usr/bin/env python3
"""Time-of-day Webster plans (A35): the same method as the plain Webster plan
(compare_controls.py: calibration on the network's own fixed plan, 5 seeds,
900 s warm-up + 3600 s, Rust core, stop-line arrivals -> critical lane flow per
stage -> control.webster_greens with greens limited to 5-60 s), but with the
demand frozen at each hour of the EOD table in turn.

    .venv/bin/python scripts/webster_tod.py --hours 7,8,9 --out results/webster-tod-aguirre.json

Hour 7 is the busiest hour: its plan must equal `webster_greens` of
results/controls-la-serena-aguirre-ruta5-rust-g5-60.json (checked, printed)."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from src.simulation.control import webster_greens
from src.simulation.parallel import EnvSpec, run_many

AGUIRRE = "data/cities/la-serena-aguirre-ruta5-v1.json"
WEBSTER_JSON = Path("results/controls-la-serena-aguirre-ruta5-rust-g5-60.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", default="7,8,9")
    ap.add_argument("--city", default=AGUIRRE)
    ap.add_argument("--webster", default=str(WEBSTER_JSON), help="plain Webster plan to compare hour 7 with")
    ap.add_argument("--min-cycle", type=float, default=None, help="Webster cycle floor (default control.MIN_CYCLE_S)")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--processes", type=int, default=2)
    ap.add_argument("--out", default="results/webster-tod-aguirre.json")
    a = ap.parse_args()
    hours = [int(h) for h in a.hours.split(",")]
    seeds = list(range(1, a.seeds + 1))
    specs = [EnvSpec(seed=s, city=a.city, config={"traffic_level": 1.0, "max_vehicles": 3000},
                     demand="eod", demand_options={"static": True, "static_hour": h},
                     start_hour=7.5, randomize_signals=False, warmup_s=900.0, engine="rust")
             for h in hours for s in seeds]
    runs = run_many(specs, 3600.0, processes=a.processes)
    plans = {}
    for i, h in enumerate(hours):
        rs = runs[i * len(seeds):(i + 1) * len(seeds)]
        flows = [[statistics.mean(r["stage_lane_flows"][k][s] for r in rs)
                  for s in range(len(rs[0]["stage_lane_flows"][k]))]
                 for k in range(len(rs[0]["stage_lane_flows"]))]
        plans[str(h)] = webster_greens(flows, rs[0]["groups"], min_green=5.0, max_green=60.0,
                                       **({"min_cycle": a.min_cycle} if a.min_cycle is not None else {}))
    ref = json.loads(Path(a.webster).read_text())["webster_greens"]
    if "7" in plans:
        diff = max(abs(x - y) for p, q in zip(plans["7"], ref) for x, y in zip(p, q))
        print(f"hour 7 vs existing Webster plan: max |diff| = {diff:.6f} s")
    for h, p in plans.items():
        cyc = [round(sum(g)) for g in p]
        print(f"hour {h}: cycle(s) {sorted(set(cyc))}, mean green {statistics.mean(x for g in p for x in g):.1f}")
    used = {h: (ref if h == "7" else p) for h, p in plans.items()}   # hour 7: the stored plain Webster plan
    Path(a.out).write_text(json.dumps({"method": __doc__, "hours": hours, "seeds": seeds, "plans": used,
                                       "plans_recomputed": plans}, indent=1))


if __name__ == "__main__":
    main()
