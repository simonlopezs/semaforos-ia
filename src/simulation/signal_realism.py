"""
Signal capacity realism (docs/capacidad-semaforos.md, A53-A56): what
SimulationConfig.signal_realism switches on. Off ({}) nothing here runs and
the model is the one it was.

  intergreen       [yellow, all-red] of every controller.
  ped_min_green    Pedestrians walk with the parallel vehicle stage and cross
                   the streets that are not parallel to it. A stage's green is
                   at least ped_walk_s + widest street crossed / ped_speed_ms
                   (7 s + W / 1.2 m/s). Width W = lanes x lane_width_m
                   (+ ped_extra_m, e.g. a parking lane). The floor goes into
                   the controller (fixed greens, EXTERNAL minimum green and
                   Core.set_plan) and into Webster (webster_params).
  ped_conflict     Turning movements cross the crosswalk of their exit street
                   while the parallel walk runs: the core holds them at the line
                   while it is in use (sim.rs, View::crosswalk_busy). Here only
                   the crosswalk width of every movement is computed (export).
  webster_sat      saturation flow Webster and the x diagnostics use, veh/h/lane:
                   a number or "measured" (MEASURED_SAT, the vehicle mix).
  ped_turn_share   (with ped_conflict) turning share Webster discounts: sat x (1 - 0.55 x share), 0.25 (A57).
  webster_lost     lost time per stage for Webster: a number or "measured"
                   (yellow + all-red + MEASURED_EXTRA_LOST).
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.simulation.city import City

# scripts/capacidad_semaforos.py, saturated cross, default mix, 1 lane, 3 seeds (A53):
# saturation 1,640 veh/h/lane; start-up lost 2.7 s, yellow used 0.2-0.8 s ->
# effective lost = yellow + all-red + ~2-3.4 s per stage (9.4 s with 4 + 2).
MEASURED_SAT = 1646.0
MEASURED_EXTRA_LOST = 2.5

# Webster with the pedestrian conflict (A57): turning vehicles lose capacity while the crosswalk is busy.
# Measured in the saturated cross (scripts/capacidad_semaforos.py, 300 ped/h): 20 % right turns -> -11 %
# of the lane's capacity, i.e. a loss of 0.55 x turning share. Webster takes the network-wide turning
# share of a lane's flow (ped_turn_share, 0.25 assumed: left + right of the arrivals of a signalised
# approach in the one-way grid) and lowers the saturation flow by 0.55 x share.
PED_CONFLICT_LOSS = 0.55
PED_TURN_SHARE = 0.25

PED_WALK_S = 7.0
PED_SPEED_MS = 1.2
LANE_WIDTH_M = 3.5
PARALLEL_DEG = 30.0


def _axis_at(street, nid: str) -> float:
    """Heading (deg, mod 180) of the street's first/last segment at node `nid`."""
    pts = street.nodes
    a, b = (pts[0], pts[1]) if street.start_intersection_id == nid else (pts[-1], pts[-2])
    return math.degrees(math.atan2(b.y - a.y, b.x - a.x)) % 180.0


def _parallel(h1: float, h2: float) -> bool:
    d = abs(h1 - h2) % 180.0
    return min(d, 180.0 - d) <= PARALLEL_DEG


def crossing_width(street, opts: dict) -> float:
    lw = float(opts.get("lane_width_m", LANE_WIDTH_M))
    return street.total_lanes * lw + float(opts.get("ped_extra_m", 0.0))


def ped_min_greens(city: City, nid: str, opts: dict) -> list[float]:
    """Per stage of the controller at `nid`: walk + widest street crossed in parallel / speed
    (0 where pedestrians cross nothing)."""
    ctrl = city.signal_controllers[nid]
    it = city.intersections[nid]
    walk = float(opts.get("ped_walk_s", PED_WALK_S))
    speed = float(opts.get("ped_speed_ms", PED_SPEED_MS))
    out = []
    for stage in ctrl.stages:
        axes = [_axis_at(city.streets[s], nid) for s in stage.streets if s in city.streets]
        if not axes:
            out.append(0.0)
            continue
        crossed = [crossing_width(city.streets[s], opts) for s in it.street_ids
                   if s in city.streets and not any(_parallel(_axis_at(city.streets[s], nid), h) for h in axes)]
        out.append(walk + max(crossed) / speed if crossed else 0.0)
    return out


def apply_to_city(city: City, opts: dict) -> None:
    """Controller changes of `opts` (Simulator.__init__, before the offsets)."""
    if not opts:
        return
    ig = opts.get("intergreen")
    for nid, ctrl in city.signal_controllers.items():
        if ig:
            ctrl.yellow, ctrl.all_red = float(ig[0]), float(ig[1])
        if opts.get("ped_min_green"):
            floor = ped_min_greens(city, nid, opts)
            ctrl.ped_min_green = floor
            for st, f in zip(ctrl.stages, floor):
                st.min_green = max(st.min_green, f)
            if len(ctrl.fixed_green) == len(floor):
                ctrl.fixed_green = [max(g, f) for g, f in zip(ctrl.fixed_green, floor)]


def movement_crosswalk(city: City, nid: str, from_street, to_street, turn: str, opts: dict) -> float:
    """Width of the crosswalk a turning movement crosses on its exit street (0: none)."""
    if turn not in ("left", "right") or nid not in city.signal_controllers:
        return 0.0
    if _parallel(_axis_at(from_street, nid), _axis_at(to_street, nid)):
        return 0.0
    return crossing_width(to_street, opts)


def export_config(sim, ctrl_nodes: list[str], movement_rows: list[tuple]) -> dict:
    """Keys added to fast_export's config group (only those switched on).
    `movement_rows`: (node id, from Street, to Street, turn name) per movement."""
    opts = sim.config.signal_realism or {}
    out = {}
    if opts.get("ped_min_green"):
        out["ped_min_green"] = [list(getattr(sim.city.signal_controllers[n], "ped_min_green", []))
                                for n in ctrl_nodes]
    if opts.get("ped_conflict"):
        out["peds"] = {
            "flow": float(opts.get("ped_flow_h", 300.0)),
            "walk": float(opts.get("ped_walk_s", PED_WALK_S)),
            "speed": float(opts.get("ped_speed_ms", PED_SPEED_MS)),
            "xwalk": [movement_crosswalk(sim.city, n, a, b, t, opts) for n, a, b, t in movement_rows],
        }
    return out


def webster_params(sim=None, opts: dict | None = None) -> dict:
    """webster_greens keyword arguments of `opts` (default: the sim's config):
    sat_flow, lost_per_stage and, with ped_min_green, stage_min_greens per signalised
    index. {} when nothing applies (Webster as it was)."""
    if opts is None:
        opts = sim.config.signal_realism if sim is not None else {}
    opts = opts or {}
    out = {}
    if "webster_sat" in opts:
        out["sat_flow"] = MEASURED_SAT if opts["webster_sat"] == "measured" else float(opts["webster_sat"])
    if opts.get("ped_conflict") and "sat_flow" in out:
        share = float(opts.get("ped_turn_share", PED_TURN_SHARE))
        scale = float(opts.get("ped_flow_h", 300.0)) / 300.0
        # 300 ped/h -> 0.55; 600 -> 0.65 (measured -11 % / -13 % at 20 % turns): slow growth with the flow
        loss = PED_CONFLICT_LOSS * (1.0 + 0.18 * math.log2(max(scale, 0.25)))
        out["sat_flow"] = out["sat_flow"] * (1.0 - loss * share)
    ig = opts.get("intergreen")
    if "webster_lost" in opts:
        if opts["webster_lost"] == "measured":
            y, ar = (ig if ig else (4.0, 2.0))
            out["lost_per_stage"] = float(y) + float(ar) + MEASURED_EXTRA_LOST
        else:
            out["lost_per_stage"] = float(opts["webster_lost"])
    elif ig:
        out["lost_per_stage"] = float(ig[0]) + float(ig[1])
    if opts.get("ped_min_green") and sim is not None:
        out["stage_min_greens"] = [list(getattr(sim.city.signal_controllers[n], "ped_min_green", []))
                                   for n in sim.signalised_ids]
    return out


def webster_params_for_city(city_path: str | None, opts: dict | None = None) -> dict:
    """webster_params without a running sim (compare_controls.py, diag_demora.py): the
    pedestrian floors from the network file, in Simulator.signalised_ids order.
    `opts` None: SimulationConfig's default (SEMAFOROS_SIGNAL_REALISM)."""
    if opts is None:
        from src.simulation.config import signal_realism_from_env
        opts = signal_realism_from_env()
    out = webster_params(None, opts)
    if opts.get("ped_min_green") and city_path:
        from pathlib import Path

        from src.simulation.cities.osm_city import build_osm_city
        p = Path(city_path)
        if not p.is_absolute():
            p = Path(__file__).resolve().parents[2] / p
        city = build_osm_city(p)
        pos = city.intersections
        ids = sorted(city.signal_controllers,
                     key=lambda i: (round(pos[i].position.x, 3), round(pos[i].position.y, 3)))
        out["stage_min_greens"] = [ped_min_greens(city, n, opts) for n in ids]
    return out
