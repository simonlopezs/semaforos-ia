#!/usr/bin/env python3
"""
Compare signal control strategies on the same demand and seeds.

    .venv/bin/python compare_controls.py                       # Aguirre / Ruta 5, EOD 7:30
    .venv/bin/python compare_controls.py --seeds 5 --seconds 3600 --python pypy
    .venv/bin/python compare_controls.py --grid --traffic 1.0  # 4x4 test grid
    .venv/bin/python compare_controls.py --engine rust         # Rust core (…-rust.json)

Steps:
  1. Calibration: the network's own fixed plan, one run per seed; the
     stop-line arrivals give each stage's critical lane flow.
  2. Webster's plan from those flows (control.webster_greens).
  3. fixed, webster, actuated and max_pressure on every seed, in parallel.

Writes results/controls-<name>.json and prints a table (mean ± sd over seeds).
These are the references a learned controller has to beat.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from dataclasses import asdict, replace
from pathlib import Path

from src.simulation.control import webster_greens
from src.simulation.config import signal_realism_from_env
from src.simulation.signal_realism import webster_params_for_city
from src.simulation.parallel import EnvSpec, run_many

AGUIRRE = "data/cities/la-serena-aguirre-ruta5-v1.json"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--city", default=AGUIRRE)
    p.add_argument("--grid", action="store_true", help="4x4 test grid instead of a city")
    p.add_argument("--traffic", type=float, default=1.0)
    p.add_argument("--start-hour", type=float, default=7.5)
    p.add_argument("--dynamic", action="store_true",
                   help="demand follows the clock from --start-hour (default: static peak hour)")
    p.add_argument("--static-hour", type=int, default=None,
                   help="static demand: this hour of the table (default: the busiest)")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--warmup", type=float, default=900.0, help="s before measuring")
    p.add_argument("--seconds", type=float, default=3600.0, help="s measured")
    p.add_argument("--controls", default="fixed,webster,actuated,max_pressure")
    p.add_argument("--processes", type=int, default=None)
    p.add_argument("--python", default=None, help="worker interpreter, e.g. pypy")
    p.add_argument("--engine", choices=("python", "rust"), default="python",
                   help="simulator: the Python reference or the Rust core (CPython workers)")
    p.add_argument("--min-green", type=float, default=None,
                   help="green limits for webster/actuated/max_pressure/pulse (default: each one's own)")
    p.add_argument("--max-green", type=float, default=None)
    p.add_argument("--min-cycle", type=float, default=None,
                   help="floor of the Webster cycle in s (default: control.MIN_CYCLE_S = 40; 60 reproduces the v1 plans)")
    p.add_argument("--pulses", default="60,180,300,600",
                   help="pulse lengths (s) for the pulse_webster control")
    p.add_argument("--out", default=None)
    return p.parse_args()


def _growth_opt() -> dict:
    """SEMAFOROS_DEMAND (docs/escenario-2026.md): explicit, so the run cache tells the demands apart."""
    from src.simulation.eod_demand import demand_growth_from_env
    g = demand_growth_from_env()
    return {} if g is None else {"growth": g}


def base_spec(args: argparse.Namespace, seed: int) -> EnvSpec:
    config = {"traffic_level": args.traffic, "max_vehicles": 3000}
    realism = signal_realism_from_env()
    if realism:   # SEMAFOROS_SIGNAL_REALISM: explicit, so the run cache tells the variants apart
        config["signal_realism"] = realism
    if args.grid:
        return EnvSpec(seed=seed, config=config, profile="flat", start_hour=args.start_hour,
                       randomize_signals=False, warmup_s=args.warmup, engine=args.engine)
    return EnvSpec(seed=seed, city=args.city, config=config, demand="eod",
                   demand_options={**({} if args.dynamic else {
                       "static": True, **({"static_hour": args.static_hour} if args.static_hour is not None else {})}),
                       **_growth_opt()},
                   start_hour=args.start_hour, randomize_signals=False, warmup_s=args.warmup,
                   engine=args.engine)


MEASURES = [
    ("avg_delay_per_trip_s", "demora/viaje s", 1.0),
    ("total_delay_s", "demora total veh-h", 1 / 3600),
    ("tti_mean", "TTI A", 1.0),
    ("tti_total", "TTI B", 1.0),
    ("pti", "PTI", 1.0),
    ("completed_trips", "viajes", 1.0),
    ("stops_per_trip", "detenciones/viaje", 1.0),
    ("entry_wait_s", "espera entrada veh-h", 1 / 3600),
    ("spillback_s", "desborde s", 1.0),
    ("switches", "cambios de etapa", 1.0),
]


def summarise(runs: list[dict]) -> dict[str, tuple[float, float]]:
    out = {}
    for key, _, scale in MEASURES:
        vals = []
        for r in runs:
            if key == "stops_per_trip":
                v = r["total_stops"] / max(1.0, r["completed_trips"])
            else:
                v = r[key]
            vals.append(v * scale)
        out[key] = (statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0)
    return out


CACHE = Path("results/cache")


def cached_run_many(specs: list[EnvSpec], seconds: float, **kw) -> list[dict]:
    """run_many that saves every run as it finishes (results/cache/) and
    skips the ones already saved: an interrupted comparison resumes."""
    CACHE.mkdir(parents=True, exist_ok=True)

    def path(spec: EnvSpec) -> Path:
        d = asdict(spec)
        if d["engine"] == "python":
            del d["engine"]  # keys from before the engine field stay valid
        if d.get("world") is None:
            del d["world"]   # same for the world field (no randomization)
        # the files behind the spec, by content: a regenerated city or a new
        # demand calibration must not hit runs of the old one
        files = []
        if spec.city:
            stem = Path(spec.city).stem
            for f in (Path(spec.city), Path(f"data/demand/{stem}-cordon.json"),
                      Path(f"data/demand/{stem}-calibracion.json")):
                if f.exists():
                    files.append(hashlib.sha1(f.read_bytes()).hexdigest()[:12])
        key = json.dumps([d, seconds] + ([files] if files else []), sort_keys=True)
        return CACHE / (hashlib.sha1(key.encode()).hexdigest()[:16] + ".json")

    results: list = [None] * len(specs)
    todo = []
    for i, spec in enumerate(specs):
        p = path(spec)
        if p.exists():
            results[i] = json.loads(p.read_text())
        else:
            todo.append(i)
    if len(todo) < len(specs):
        print(f"  {len(specs) - len(todo)} already done (cache)", flush=True)
    if todo:
        def save(j: int, r: dict) -> None:
            path(specs[todo[j]]).write_text(json.dumps(r))
            print(f"  done {todo[j] + 1}/{len(specs)}", flush=True)
        for j, r in enumerate(run_many([specs[i] for i in todo], seconds, on_result=save, **kw)):
            results[todo[j]] = r
    return results


def main() -> None:
    args = parse_args()
    seeds = list(range(1, args.seeds + 1))
    controls = []
    for c in args.controls.split(","):
        if c == "pulse_webster":
            controls += [f"pulse_webster:{int(float(x))}" for x in args.pulses.split(",")]
        else:
            controls.append(c)
    kw = {"processes": args.processes, "python": args.python}
    t0 = time.time()

    # 1. Calibration on the network's own plan (it is also the "fixed" result)
    fixed_specs = [base_spec(args, s) for s in seeds]
    print(f"calibration: {len(seeds)} runs of {args.warmup + args.seconds:.0f} s …", flush=True)
    fixed_runs = cached_run_many(fixed_specs, args.seconds, **kw)
    n_flows = len(fixed_runs[0]["stage_lane_flows"])
    flows = [
        [statistics.mean(r["stage_lane_flows"][k][s] for r in fixed_runs)
         for s in range(len(fixed_runs[0]["stage_lane_flows"][k]))]
        for k in range(n_flows)
    ]
    greens = webster_greens(flows, fixed_runs[0]["groups"],
                            **({"min_green": args.min_green} if args.min_green is not None else {}),
                            **({"min_cycle": args.min_cycle} if args.min_cycle is not None else {}),
                            max_green=args.max_green,
                            **webster_params_for_city(args.city if not args.grid else None))

    # 2. The other strategies, all in one batch
    specs, labels = [], []
    for c in controls:
        if c == "fixed":
            continue
        for s in seeds:
            spec = base_spec(args, s)
            if c == "webster":
                spec = replace(spec, control_options={"greens": greens})
            elif c.startswith("pulse_webster"):
                # pulse_webster:60 -> pulse_s=60 ; bare name -> --pulses
                opts = {"min_green": args.min_green if args.min_green is not None else 5.0,
                        "max_green": args.max_green if args.max_green is not None else 60.0,
                        "pulse_s": float(c.split(":")[1])}
                spec = replace(spec, control="pulse_webster", control_options=opts)
            else:
                opts = {k: v for k, v in (("min_green", args.min_green), ("max_green", args.max_green))
                        if v is not None}
                spec = replace(spec, control=c, control_options=opts)
            specs.append(spec)
            labels.append(c)
    print(f"{len(specs)} runs: {', '.join(c for c in controls if c != 'fixed')} …", flush=True)
    runs = cached_run_many(specs, args.seconds, **kw) if specs else []

    by_control: dict[str, list[dict]] = {}
    if "fixed" in controls:
        by_control["fixed"] = fixed_runs
    for label, r in zip(labels, runs):
        by_control.setdefault(label, []).append(r)

    summary = {c: summarise(rs) for c, rs in by_control.items()}
    ref = summary.get("fixed", {}).get("avg_delay_per_trip_s", (0.0,))[0]

    header = f"{'control':14s}" + "".join(f"{label:>24s}" for _, label, _ in MEASURES)
    print()
    print(header)
    for c, m in summary.items():
        row = f"{c:14s}"
        for key, _, _ in MEASURES:
            mean, sd = m[key]
            row += f"{mean:>15.2f} ± {sd:<6.2f}" if key in ("tti_mean", "tti_total", "pti") \
                else f"{mean:>15.1f} ± {sd:<6.1f}"
        print(row)
    if ref:
        print()
        for c, m in summary.items():
            print(f"{c:14s} demora/viaje vs fixed: {100 * (m['avg_delay_per_trip_s'][0] / ref - 1):+.1f} %")
    print(f"\n{time.time() - t0:.0f} s")

    name = "grid" if args.grid else Path(args.city).stem
    if args.engine != "python":
        name += f"-{args.engine}"
    out = Path(args.out or f"results/controls-{name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "args": vars(args),
        "webster_greens": greens,
        "summary": {c: {k: {"mean": v[0], "sd": v[1]} for k, v in m.items()} for c, m in summary.items()},
        "runs": {c: [{k: v for k, v in r.items() if k not in ("stage_lane_flows", "groups")}
                     for r in rs] for c, rs in by_control.items()},
    }, indent=1))
    print(out)


if __name__ == "__main__":
    main()
