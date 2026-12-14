#!/usr/bin/env python3
"""Capacity of a signalised approach on the Rust core (docs/capacidad-semaforos.md).

The saturated four-arm cross of capacity.py (400 m arms, `--lanes` per direction, two stages
of `--green` s, the controller's yellow and all-red), every arm fed far above capacity with a
turning mix (`--left`, `--right` shares; the rest goes straight). From the box log and the
signal state it measures, per approach and green:

  saturation flow     3600 / mean headway from the 5th vehicle on (through-only runs; veh/h/lane)
  start-up lost l1    first four vehicles' time over the saturation headway (HCM)
  extension e         time from the start of yellow to the last vehicle of the stage entering the box
  capacity            vehicles served per cycle per approach -> veh/h of green+yellow+red per lane
  effective lost      G + Y + AR - N h_sat / lanes: the stage time not turned into discharge

`--realism` takes a SimulationConfig.signal_realism dict (JSON) to compare the flags.

    systemd-run --user --scope -p CPUQuota=200% -p MemoryMax=8G -- \
        .venv/bin/python scripts/capacidad_semaforos.py --lanes 1 --seeds 1,2,3
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import semaforos_core  # noqa: E402

from src.simulation.capacity import _cross_network  # noqa: E402
from src.simulation.cities.osm_city import build_osm_city  # noqa: E402
from src.simulation.config import SimulationConfig  # noqa: E402
from src.simulation.fast_export import VEHICLE_TYPES, VTYPE_CODE, export_network, id_maps  # noqa: E402
from src.simulation.simulator import Simulator  # noqa: E402

CONFIG = {"traffic_level": 0.0, "stopper_prob_per_street": 0.0, "friction_prob_per_street": 0.0,
          "route_profile_shares": {"planned": 1.0}, "max_vehicles": 3000}
MIX = {"car": 0.70, "motorcycle": 0.15, "van": 0.08, "bus": 0.04, "truck": 0.03}
TURN = {0: "through", 1: "right", 2: "left", 3: "u_turn"}


def build(lanes: int, green: float, realism: dict, seed: int, config: dict):
    net = _cross_network(lanes=lanes)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "cross.json"
        p.write_text(json.dumps(net))
        city = build_osm_city(p, green=green, entry_rate={5: 40.0}, residential_share=0.0)
    cfg = {**CONFIG, **config, "signal_realism": realism}
    sim = Simulator(city, SimulationConfig(**cfg), seed=seed, randomize_signals=False)
    e = export_network(sim)
    return city, sim, e


def run(lanes=1, green=30.0, left=0.0, right=0.0, seconds=1800.0, warm=300.0, seed=1,
        mix=None, realism=None, config=None) -> dict:
    city, sim, e = build(lanes, green, realism or {}, seed, config or {})
    ids = id_maps(e)
    core = semaforos_core.Core(e, seed=seed)
    core.set_box_log(True)
    arm = {st.name.split()[-1]: st for st in city.streets.values()}
    sidx = {k: ids["streets"][arm[k].id] for k in arm}
    m = e["movements"]
    # turn code of every (from arm, to arm)
    turn_of = {}
    for k in range(len(m["turn"])):
        turn_of[(m["from_street"][k], m["to_street"][k])] = m["turn"][k]
    routes = {}
    for a in arm:
        routes[a] = {}
        for b in arm:
            if a != b:
                routes[a][TURN[turn_of[(sidx[a], sidx[b])]]] = [sidx[a], sidx[b]]
    shares = {"through": 1.0 - left - right, "left": left, "right": right}
    rng = random.Random(seed)
    classes = [VTYPE_CODE[t] for t in VEHICLE_TYPES]
    weights = [(mix or {"car": 1.0}).get(t.value, 0.0) for t in VEHICLE_TYPES]

    def draw():
        t = rng.choices(list(shares), list(shares.values()))[0]
        return t, rng.choices(classes, weights)[0]

    nxt = {k: draw() for k in arm}
    retry = dict.fromkeys(arm, 0.0)
    events = []   # (time, stage, interval)
    prev = tuple(core.signals()[0][:2])
    while core.time < warm + seconds:
        for k in arm:
            if core.time >= retry[k]:
                t, vc = nxt[k]
                if core.inject_route(routes[k][t], True, 0.01 * arm[k].length, vclass=vc,
                                     optimal_time=60.0) is not None:
                    nxt[k] = draw()
                retry[k] = core.time + 0.3
        core.step(0.1)
        now = tuple(core.signals()[0][:2])
        if now != prev:
            events.append((core.time, now[0], now[1]))
        prev = now
    log = core.take_box_log()
    plan = core.signal_plans()[0]
    greens_s, yellow, all_red = plan[0], plan[2], plan[3]
    cycle = sum(greens_s) + len(greens_s) * (yellow + all_red)

    starts = [(t, s) for t, s, iv in events if iv == 0 and t > warm]
    yell = {}
    for t, s, iv in events:
        if iv == 1:
            yell.setdefault(s, []).append(t)
    heads, l1s, exts, served = [], [], [], defaultdict(list)
    served_turn = defaultdict(lambda: defaultdict(list))
    for j, (t0, stage) in enumerate(starts[:-1]):
        t1 = starts[j + 1][0]
        ty = next((t for t in yell.get(stage, []) if t0 < t < t1), None)
        per_app = defaultdict(list)
        per_turn = defaultdict(lambda: defaultdict(int))
        for t, _, mv in log:
            if t0 <= t < t1 and m["grant"][mv] >> stage & 1:
                per_app[m["from_street"][mv]].append(t)
                per_turn[m["from_street"][mv]][TURN[m["turn"][mv]]] += 1
        for fs, times in per_app.items():
            served[fs].append(len(times))
            for tn in ("through", "left", "right"):
                served_turn[fs][tn].append(per_turn[fs][tn])
            if ty is not None:
                exts.append(max(times) - ty)
            if len(times) >= 8 and left == 0 and right == 0:
                h = [b - a for a, b in zip(times, times[1:])]
                sat = h[4:]
                heads.extend(sat)
                l1s.append(times[4] - t0 - 5 * statistics.mean(sat))
    per_cycle = statistics.mean(statistics.mean(v) for v in served.values()) if served else 0.0
    out = {"lanes": lanes, "green": green, "left": left, "right": right, "seed": seed,
           "yellow": yellow, "all_red": all_red, "cycle": cycle, "greens": len(starts),
           "served_per_cycle_approach": per_cycle,
           "capacity_veh_h_lane": per_cycle * 3600.0 / cycle / lanes,
           "served_by_turn": {tn: statistics.mean(statistics.mean(v[tn]) for v in served_turn.values())
                              for tn in ("through", "left", "right")} if served_turn else {},
           "extension_s": statistics.mean(exts) if exts else None,
           "box_conflicts": core.box_conflicts, "aborted": core.aborted}
    if heads:
        hs = statistics.mean(heads)
        out.update({"headway_s": hs, "saturation_flow_veh_h_lane": 3600.0 / hs / lanes,
                    "start_up_lost_s": statistics.mean(l1s),
                    "effective_lost_per_stage_s": greens_s[0] + yellow + all_red - per_cycle * hs})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=1)
    ap.add_argument("--green", type=float, default=30.0)
    ap.add_argument("--left", type=float, default=0.0)
    ap.add_argument("--right", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=1800.0)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--mix", action="store_true", help="the default vehicle mix (else cars only)")
    ap.add_argument("--realism", default="{}", help="SimulationConfig.signal_realism (JSON)")
    ap.add_argument("--config", default="{}", help="other SimulationConfig fields (JSON)")
    a = ap.parse_args()
    rows = [run(a.lanes, a.green, a.left, a.right, a.seconds, seed=int(s), mix=MIX if a.mix else None,
                realism=json.loads(a.realism), config=json.loads(a.config)) for s in a.seeds.split(",")]
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float)) and k not in ("seed",)]
    summ = {k: statistics.mean(r[k] for r in rows if r.get(k) is not None) for k in keys
            if any(r.get(k) is not None for r in rows)}
    summ["served_by_turn"] = {tn: statistics.mean(r["served_by_turn"][tn] for r in rows)
                              for tn in ("through", "left", "right")}
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summ.items()}))


if __name__ == "__main__":
    main()
