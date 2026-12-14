"""
Dynamic-demand scenarios (docs/arquitectura-red.md, «Escenarios con demanda
variable»; docs/supuestos-modelo.md A35–A38). All keep the structure of the
static ones: 15 min of warm-up on the network's own plan + 60 min controlled.

    punta-sube  EOD hourly demand following the clock, controlled window
                7:00-8:00 (warm-up from 6:45): demand rising into the peak.
    punta-tarde       static demand frozen at hour 18 (A47).
    punta-tarde-sube  same as punta-sube, window 17:30-18:30 (warm-up from 17:15).
    punta-baja  same, window 8:15-9:15 (warm-up from 8:00): demand falling.
    pico        static busiest-hour demand x1.0 with a surge x1.3 from minute
                20 to minute 40 of the controlled hour.
    incidente   static demand; the kerb lane of the busiest Aguirre approach
                is blocked from minute 15 to minute 35 (a stopped vehicle).

Times are relative to the start of the controlled window. The hooks: the
Rust core's `set_traffic_level` (surge) and `block_lane` (incident), both
called between simulation steps.
"""
from __future__ import annotations

import numpy as np

from src.ai.env import Setup

# name -> Setup fields. `static_demand` False = the demand follows the clock.
DYNAMIC = {
    "punta-sube": {"start_hour": 6.75, "static_demand": False},
    "punta-baja": {"start_hour": 8.0, "static_demand": False},
    "pico": {"start_hour": 7.5, "static_demand": True},
    "incidente": {"start_hour": 7.5, "static_demand": True},
    # A47: evening peak of the corrected corridor (busiest hour of the table is 18)
    "punta-tarde": {"start_hour": 17.5, "static_demand": True, "static_hour": 18},
    "punta-tarde-sube": {"start_hour": 17.25, "static_demand": False},
}
WARMUP_S = 900.0
SURGE = {"factor": 1.3, "start_s": 1200.0, "end_s": 2400.0}          # A36
INCIDENT = {"start_s": 900.0, "end_s": 2100.0, "street": "Avenida Francisco de Aguirre",
            "pos_frac": 0.55, "min_length_m": 80.0}                  # A37
PEAK_HOUR = 7                                                        # busiest hour of the EOD table


def setup_for(name: str, traffic_level: float = 1.0) -> Setup:
    return Setup(traffic_level=traffic_level, scenario=name if name in DYNAMIC else "",
                 **DYNAMIC.get(name, {}))


def incident_dir(sim) -> tuple[int, int, float]:
    """(dir, global kerb lane, street length) of the busiest approach of the
    main axis (most stop-line arrivals so far, streets of INCIDENT["street"]
    with at least two lanes and `min_length_m`)."""
    arr = np.asarray(sim.core.approach_stats()["arrivals"])
    best = None
    for d, (_, sid) in sim._dir_keys:
        st = sim.city.streets[sid]
        if st.name != INCIDENT["street"] or st.length < INCIDENT["min_length_m"] or len(st.lanes) < 2:
            continue
        if best is None or arr[d] > arr[best]:
            best = d
    sid = dict(sim._dir_keys)[best][1]
    return best, sim.kerb_lane[best], sim.city.streets[sid].length


def events(setup: Setup, sim) -> list:
    """[(t_rel_s, fn(sim))] of the scenario, sorted by time."""
    ev = []
    if setup.scenario == "pico":
        base = setup.traffic_level
        ev += [(SURGE["start_s"], lambda s, f=base * SURGE["factor"]: s.core.set_traffic_level(f)),
               (SURGE["end_s"], lambda s, f=base: s.core.set_traffic_level(f))]
    elif setup.scenario == "incidente":
        d, lane, length = incident_dir(sim)
        sim.incident = {"dir": d, "lane": lane}
        dur = INCIDENT["end_s"] - INCIDENT["start_s"]
        ev.append((INCIDENT["start_s"], lambda s: s.core.block_lane(lane, length * INCIDENT["pos_frac"], dur)))
    return sorted(ev, key=lambda e: e[0])


def tod_schedule(name: str, plans: dict, window_s: float = 3600.0, start_hour: float | None = None) -> list:
    """Time-of-day plans: [(t_rel_s, plan)] switching at every full hour of the
    clock inside the controlled window (the first entry at t = 0). Static
    scenarios use the busiest hour's plan all along."""
    s = setup_for(name)
    if s.static_demand:
        return [(0.0, plans[str(s.static_hour if s.static_hour is not None else PEAK_HOUR)])]
    t_start = (s.start_hour if start_hour is None else start_hour) + WARMUP_S / 3600.0
    out, last, t = [], None, 0.0
    while t < window_s:
        h = int((t_start + t / 3600.0) % 24)
        if h != last:
            out.append((t, plans[str(h)]))
            last = h
        t += 60.0
    return out
