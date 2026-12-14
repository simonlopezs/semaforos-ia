"""
Export a built Simulator to flat arrays for the Rust core (docs/nucleo-rust.md).

`export_network(sim)` returns a dict of groups, each a dict of equal-length
plain lists (ints, floats, bools), indexed by integers instead of UUIDs.
Variable-length data uses CSR: `<name>_ptr` (len n+1) into `<name>_idx`.

Indexing conventions:
  street  s       0..n_streets, in City.streets order (deterministic: it
                  follows the network JSON).
  dir     d       directed street: d = 2*s + (0 forward, 1 backward). A
                  backward dir of a one-way street exists with 0 lanes.
  lane    l       global lane index; the lanes of dir d are
                  dirs.lane_first[d] .. + dirs.lanes[d], ordered centre → kerb
                  (Lane.index).
  node    n       intersections, in City.intersections order;
                  nodes.in_dir_*: dirs ending at n (Intersection.street_ids order).
  movement m      (node, from street, to street) for every pair of a dir
                  entering the node and a dir leaving it (U-turns included),
                  except Intersection.banned_movements (turn restrictions).
  controller c    one per signalised node, in Simulator.signalised_ids order
                  (by position: the same in every process).

Turns: 0 through, 1 right, 2 left, 3 u_turn; lane permission masks use bit
1<<turn (15 = any turn).

Signal grants are precomputed per stage as bitmasks (stage k → bit k):
  dirs.ctrl / dirs.grant   what a vehicle with no next movement sees at the
                           end of dir d (Simulator._signal_for with turn None)
  movements.ctrl / .grant  what a vehicle making movement m sees
The state is then RED if the current stage's bit is clear, otherwise
GREEN/YELLOW/RED by the controller's interval, exactly as
SignalController.state_for_approach. ctrl = -1: no signal head (unsignalised).

Nothing here changes the simulator: it only reads it.
"""
from __future__ import annotations

from src.simulation.config import DEFAULT_DRIVER_TYPES
from src.simulation.enums import VehicleType
from src.simulation.models.signal_controller import ControlMode, Interval
from src.simulation.models.spawn_point import SpawnKind
from src.simulation.models.vehicle import VEHICLE_SPECS, Vehicle
from src.simulation.movements import build_movement, movements_conflict
from src.simulation.physics import _PAVEMENT_FRICTION_MULT, _WEATHER_FRICTION
from src.simulation.simulator import Simulator

TURN_CODE = {"through": 0, "right": 1, "left": 2, "u_turn": 3}
ANY_TURN = 0b1111
VEHICLE_TYPES = [VehicleType.MOTORCYCLE, VehicleType.CAR, VehicleType.VAN,
                 VehicleType.BUS, VehicleType.TRUCK]
VTYPE_CODE = {t: i for i, t in enumerate(VEHICLE_TYPES)}
INTERVAL_CODE = {Interval.GREEN: 0, Interval.YELLOW: 1, Interval.ALL_RED: 2}
MODE_CODE = {ControlMode.FIXED: 0, ControlMode.EXTERNAL: 1}
SPAWN_KINDS = ["city_border", "residential", "parking_lot", "bus_terminal",
               "commercial", "school", "hospital"]


def turn_mask(turns) -> int:
    if not turns:
        return ANY_TURN
    m = 0
    for t in turns:
        m |= 1 << TURN_CODE[t]
    return m


def _csr(rows: list[list]) -> tuple[list[int], list]:
    ptr, idx = [0], []
    for r in rows:
        idx.extend(r)
        ptr.append(len(idx))
    return ptr, idx


def export_network(sim: Simulator, demand: bool = False) -> dict:
    """`demand`: include export_demand(sim) (the core then spawns on its own)."""
    city = sim.city
    street_ids = list(city.streets)
    node_ids = list(city.intersections)
    s_ix = {sid: i for i, sid in enumerate(street_ids)}
    n_ix = {nid: i for i, nid in enumerate(node_ids)}
    ctrl_nodes = list(sim.signalised_ids)
    c_ix = {nid: i for i, nid in enumerate(ctrl_nodes)}
    weather_mu = _WEATHER_FRICTION[sim.config.weather]

    # --- nodes -------------------------------------------------------
    nodes = {k: [] for k in ("x", "y", "stop_line", "ctrl", "roundabout", "stop_sign",
                             "border")}
    prio_rows = []
    in_dir_rows = []
    border_nodes = {dp.intersection_id for dp in city.despawn_points.values()
                    if dp.intersection_id}
    border_nodes |= {
        (city.streets[sp.street_id].start_intersection_id if sp.street_progress < 0.5
         else city.streets[sp.street_id].end_intersection_id)
        for sp in city.spawn_points.values() if sp.kind.value == "city_border"
        and sp.street_id in city.streets
    }
    for nid in node_ids:
        it = city.intersections[nid]
        nodes["x"].append(it.position.x)
        nodes["y"].append(it.position.y)
        nodes["stop_line"].append(it.stop_line_distance)
        nodes["ctrl"].append(c_ix.get(nid, -1))
        nodes["roundabout"].append(it.is_roundabout)
        nodes["stop_sign"].append(it.has_stop_sign)
        nodes["border"].append(nid in border_nodes)
        prio_rows.append([s_ix[s] for s in it.priority_street_ids if s in s_ix])
        # dirs ending here, in Intersection.street_ids order (the order of
        # RightOfWay._approaches and Simulator._incoming_too_close)
        row = []
        for sid in it.street_ids:
            st = city.streets.get(sid)
            fwd = st.direction_into(nid) if st is not None else None
            if fwd is not None:
                row.append(2 * s_ix[sid] + (0 if fwd else 1))
        in_dir_rows.append(row)
    nodes["priority_ptr"], nodes["priority_idx"] = _csr(prio_rows)
    nodes["in_dir_ptr"], nodes["in_dir_idx"] = _csr(in_dir_rows)

    # --- streets, dirs, lanes ----------------------------------------
    streets = {k: [] for k in ("length", "start", "end", "bidir", "lanes_per_dir", "vmax",
                               "posted_ms", "friction_mult", "width", "bearing", "name")}
    poly_rows_x, poly_rows_y = [], []
    dirs = {k: [] for k in ("street", "forward", "entry_node", "exit_node", "lanes",
                            "lane_first", "ctrl", "grant")}
    lanes = {k: [] for k in ("street", "dir", "forward", "index", "turn_mask", "width",
                             "offset")}
    for sid in street_ids:
        st = city.streets[sid]
        streets["length"].append(st.length)
        streets["start"].append(n_ix.get(st.start_intersection_id, -1))
        streets["end"].append(n_ix.get(st.end_intersection_id, -1))
        streets["bidir"].append(st.is_bidirectional)
        streets["lanes_per_dir"].append(st.lanes_per_direction)
        streets["vmax"].append(st.effective_max_speed_ms)
        streets["posted_ms"].append(st.max_speed_ms)
        streets["friction_mult"].append(_PAVEMENT_FRICTION_MULT[st.pavement_condition])
        streets["width"].append(st.width)
        streets["bearing"].append(st.bearing_deg)
        streets["name"].append(st.name)
        poly_rows_x.append([p.x for p in st.nodes])
        poly_rows_y.append([p.y for p in st.nodes])
        for fwd in (True, False):
            d = len(dirs["street"])
            n = st.lanes_in(fwd)
            exit_iid = st.exit_intersection(fwd)
            dirs["street"].append(s_ix[sid])
            dirs["forward"].append(fwd)
            dirs["entry_node"].append(n_ix.get(st.entry_intersection(fwd), -1))
            dirs["exit_node"].append(n_ix.get(exit_iid, -1))
            dirs["lanes"].append(n)
            dirs["lane_first"].append(len(lanes["street"]))
            ctrl, grant = _signal_masks(sim, exit_iid, sid, None) if n else (None, 0)
            dirs["ctrl"].append(c_ix[ctrl] if ctrl is not None else -1)
            dirs["grant"].append(grant)
            for i in range(n):
                ln = st.lane(fwd, i)
                lanes["street"].append(s_ix[sid])
                lanes["dir"].append(d)
                lanes["forward"].append(fwd)
                lanes["index"].append(i)
                lanes["turn_mask"].append(turn_mask(ln.turns))
                lanes["width"].append(ln.width)
                lanes["offset"].append(st.lane_center_offset(i))
    streets["poly_ptr"], streets["poly_x"] = _csr(poly_rows_x)
    _, streets["poly_y"] = _csr(poly_rows_y)

    # --- movements and conflicts --------------------------------------
    movements = {k: [] for k in ("node", "from_street", "to_street", "from_dir", "to_dir",
                                 "turn", "in_heading", "out_heading", "entry_x", "entry_y",
                                 "exit_x", "exit_y", "ctrl", "grant")}
    mov_keys: list[tuple[str, str, str]] = []
    mov_rows: list[tuple] = []   # (node, from Street, to Street, turn): signal_realism
    conflict_rows: list[list[int]] = []
    node_mov_rows: list[list[int]] = []
    for nid in node_ids:
        it = city.intersections[nid]
        ins, outs = [], []
        for sid in it.street_ids:
            st = city.streets.get(sid)
            if st is None:
                continue
            fi, fo = st.direction_into(nid), st.direction_from(nid)
            if fi is not None and st.lanes_in(fi):
                ins.append((st, fi))
            if fo is not None and st.lanes_in(fo):
                outs.append((st, fo))
        local: list[tuple[int, object]] = []
        banned = it.banned_movements
        for a, fa in ins:
            for b, fb in outs:
                if (a.id, b.id) in banned:
                    continue  # turn restriction: not in the network (the router avoids it)
                mv = build_movement(nid, it.position, it.stop_line_distance, a, b)
                m = len(mov_keys)
                mov_keys.append((nid, a.id, b.id))
                mov_rows.append((nid, a, b, mv.turn_name))
                movements["node"].append(n_ix[nid])
                movements["from_street"].append(s_ix[a.id])
                movements["to_street"].append(s_ix[b.id])
                movements["from_dir"].append(2 * s_ix[a.id] + (0 if fa else 1))
                movements["to_dir"].append(2 * s_ix[b.id] + (0 if fb else 1))
                movements["turn"].append(TURN_CODE[mv.turn_name])
                movements["in_heading"].append(mv.in_heading)
                movements["out_heading"].append(mv.out_heading)
                movements["entry_x"].append(mv.entry[0])
                movements["entry_y"].append(mv.entry[1])
                movements["exit_x"].append(mv.exit[0])
                movements["exit_y"].append(mv.exit[1])
                ctrl, grant = _signal_masks(sim, nid, a.id, mv.turn_name)
                movements["ctrl"].append(c_ix[ctrl] if ctrl is not None else -1)
                movements["grant"].append(grant)
                local.append((m, mv))
        node_mov_rows.append([m for m, _ in local])
        for m, mv in local:
            conflict_rows.append([o for o, ov in local if o != m and movements_conflict(mv, ov)])
    movements["conflict_ptr"], movements["conflict_idx"] = _csr(conflict_rows)
    nodes["mov_ptr"], nodes["mov_idx"] = _csr(node_mov_rows)

    # --- controllers ----------------------------------------------------
    controllers = {k: [] for k in ("node", "yellow", "all_red", "offset", "mode", "group",
                                   "current_stage", "interval", "time_in_interval",
                                   "target_stage", "requested_stage", "switches")}
    stage_rows_green, stage_rows_min, stage_rows_max = [], [], []
    groups: dict[str, int] = {}
    for nid in ctrl_nodes:
        c = city.signal_controllers[nid]
        if len(c.stages) > 64:
            raise ValueError("more than 64 stages: grant masks are u64")
        controllers["node"].append(n_ix[nid])
        controllers["yellow"].append(c.yellow)
        controllers["all_red"].append(c.all_red)
        controllers["offset"].append(c.offset)
        controllers["mode"].append(MODE_CODE[c.mode])
        controllers["group"].append(-1 if c.group is None else groups.setdefault(c.group, len(groups)))
        controllers["current_stage"].append(c.current_stage)
        controllers["interval"].append(INTERVAL_CODE[c.interval])
        controllers["time_in_interval"].append(c.time_in_interval)
        controllers["target_stage"].append(-1 if c.target_stage is None else c.target_stage)
        controllers["requested_stage"].append(
            -1 if c.requested_stage is None else c.requested_stage)
        controllers["switches"].append(c.switches)
        stage_rows_green.append(list(c.fixed_green))
        stage_rows_min.append([s.min_green for s in c.stages])
        stage_rows_max.append([s.max_green for s in c.stages])
    controllers["stage_ptr"], controllers["fixed_green"] = _csr(stage_rows_green)
    _, controllers["min_green"] = _csr(stage_rows_min)
    _, controllers["max_green"] = _csr(stage_rows_max)

    # --- entries and exits --------------------------------------------
    spawns = {k: [] for k in ("street", "node", "progress", "lane_index", "rate", "kind",
                              "active", "weights")}
    for sp in city.spawn_points.values():
        st = city.streets.get(sp.street_id)
        spawns["street"].append(s_ix.get(sp.street_id, -1))
        node = (st.start_intersection_id if sp.street_progress < 0.5 else st.end_intersection_id) \
            if st else ""
        spawns["node"].append(n_ix.get(node, -1) if sp.kind.value == "city_border" else -1)
        spawns["progress"].append(sp.street_progress)
        spawns["lane_index"].append(sp.lane_index)
        spawns["rate"].append(sp.spawn_rate)
        spawns["kind"].append(SPAWN_KINDS.index(sp.kind.value))
        spawns["active"].append(sp.is_active)
        spawns["weights"].extend(sp.vehicle_type_weights.get(t.value, 0.0) for t in VEHICLE_TYPES)
    despawns = {k: [] for k in ("street", "node", "progress", "capture_radius", "kind", "active")}
    for dp in city.despawn_points.values():
        despawns["street"].append(s_ix.get(dp.street_id, -1))
        despawns["node"].append(n_ix.get(dp.intersection_id, -1))
        despawns["progress"].append(dp.street_progress)
        despawns["capture_radius"].append(dp.capture_radius)
        despawns["kind"].append(SPAWN_KINDS.index(dp.kind.value))
        despawns["active"].append(dp.is_active)

    # --- vehicle classes and population (stages 3–4) --------------------
    cfg = sim.config
    vclasses = {k: [] for k in ("length", "width", "max_speed", "max_acceleration",
                                "max_deceleration", "emergency_deceleration", "mass")}
    for t in VEHICLE_TYPES:
        sp = VEHICLE_SPECS[t]
        for k in vclasses:
            vclasses[k].append(getattr(sp, k))
    driver_types = {k: [] for k in ("name", "share", "imp_lo", "imp_hi", "stopped_gap_m",
                                    "headway_s", "startup_s", "yellow_reaction_s")}
    for name, t in cfg.driver_types.items():
        driver_types["name"].append(name)
        driver_types["share"].append(t["share"])
        driver_types["imp_lo"].append(t["impulsivity"][0])
        driver_types["imp_hi"].append(t["impulsivity"][1])
        for p in ("stopped_gap_m", "headway_s", "startup_s", "yellow_reaction_s"):
            driver_types[p].extend(t[p])   # (mean, sd) pairs, flattened
    subclasses = {k: [] for k in ("vclass", "name", "share", "length_mean", "length_sd")}
    for t in VEHICLE_TYPES:
        for name, share, mean, sd in cfg.vehicle_subclasses.get(t.value, []):
            subclasses["vclass"].append(VTYPE_CODE[t])
            subclasses["name"].append(name)
            subclasses["share"].append(share)
            subclasses["length_mean"].append(mean)
            subclasses["length_sd"].append(sd)
    config = {
        "dt": cfg.physics_dt,
        "weather_mu": weather_mu,
        "max_vehicles": cfg.max_vehicles,
        "traffic_level": cfg.traffic_level,
        "distraction_prob": cfg.distraction_prob,
        "distraction_delay_s": list(cfg.distraction_delay_s),
        "stopper_share": [cfg.stopper_share.get(t.value, 0.0) for t in VEHICLE_TYPES],
        "stopper_prob_per_street": cfg.stopper_prob_per_street,
        "stopper_duration_s": list(cfg.stopper_duration_s),
        "friction_prob_per_street": cfg.friction_prob_per_street,
        "friction_duration_s": list(cfg.friction_duration_s),
        "stop_min_street_m": cfg.stop_min_street_m,
        "moto_filter_share": cfg.moto_filter_share,
        "moto_filter_speed_ms": cfg.moto_filter_speed_ms,
        "moto_filter_range_m": cfg.moto_filter_range_m,
        "route_profile_shares": dict(cfg.route_profile_shares),
        "route_info_window_s": cfg.route_info_window_s,
        "route_refresh_s": cfg.route_refresh_s,
        "route_min_gain_frac": cfg.route_min_gain_frac,
        "route_min_gain_s": cfg.route_min_gain_s,
        "route_erratic_sigma": cfg.route_erratic_sigma,
        "bounds": [city.bounds.min_x, city.bounds.min_y, city.bounds.max_x, city.bounds.max_y],
        "time": sim.time,
    }
    if cfg.signal_realism:
        from src.simulation.signal_realism import export_config
        config.update(export_config(sim, ctrl_nodes, mov_rows))

    return {
        "version": 1,
        "demand": export_demand(sim) if demand else None,
        "config": config,
        "nodes": nodes,
        "streets": streets,
        "dirs": dirs,
        "lanes": lanes,
        "movements": movements,
        "controllers": controllers,
        "spawns": spawns,
        "despawns": despawns,
        "vclasses": vclasses,
        "driver_types": driver_types,
        "subclasses": subclasses,
        "ids": {
            "streets": street_ids,
            "nodes": node_ids,
            "controllers": ctrl_nodes,
            "movements": mov_keys,
            "spawns": list(city.spawn_points),
            "despawns": list(city.despawn_points),
        },
    }


def export_demand(sim: Simulator) -> dict:
    """
    The demand model as the Rust core runs it every step (demand.rs):
    per spawn point (export order) its position, how a border entry is
    placed (Simulator._try_spawn: 0 forward from 1 % of the street, 1
    backward, -1 a random direction), exit share, hourly multipliers and
    explicit destinations / OD weights (despawn indices); per despawn point
    its position; the hourly OD table (veh/h) of the hours the run can
    reach (with frozen_hour, only the two it blends).
    """
    city, dm, cfg = sim.city, sim.demand, sim.config
    sp_ids = list(city.spawn_points)
    dp_ix = {d: i for i, d in enumerate(city.despawn_points)}
    out = {k: [] for k in ("sp_x", "sp_y", "sp_border_dir", "sp_exit_share", "sp_hourly",
                           "sp_target_idx", "sp_odw_idx", "sp_odw_w", "dp_x", "dp_y")}
    tgt_rows, odw_rows = [], []
    for sid in sp_ids:
        sp = city.spawn_points[sid]
        out["sp_x"].append(sp.position.x)
        out["sp_y"].append(sp.position.y)
        bd = -1
        st = city.streets.get(sp.street_id)
        if sp.kind == SpawnKind.CITY_BORDER and st is not None:
            a = city.intersections.get(st.start_intersection_id)
            b = city.intersections.get(st.end_intersection_id)
            if a and sp.position.distance_to(a.position) < 5:
                bd = 0
            elif b and sp.position.distance_to(b.position) < 5:
                bd = 1
        out["sp_border_dir"].append(bd)
        out["sp_exit_share"].append(dm.exit_share.get(sp.kind, 0.5))
        out["sp_hourly"].extend(float(sp.hourly_multipliers.get(h, 1.0)) for h in range(24))
        tgt_rows.append([dp_ix[d] for d in sp.target_despawn_ids if d in dp_ix])
        w = dm.od_weights.get(sid) or {}
        odw_rows.append([(dp_ix[d], x) for d, x in w.items() if d in dp_ix])
    out["sp_target_ptr"], out["sp_target_idx"] = _csr(tgt_rows)
    out["sp_odw_ptr"], pairs = _csr(odw_rows)
    out["sp_odw_idx"] = [d for d, _ in pairs]
    out["sp_odw_w"] = [x for _, x in pairs]
    for dp in city.despawn_points.values():
        out["dp_x"].append(dp.position.x)
        out["dp_y"].append(dp.position.y)
    if dm.od_by_hour and dm.frozen_hour is not None:
        h0, h1, _ = dm._hour_blend(0.0)
        hours = sorted({h0, h1} & set(dm.od_by_hour))
    else:
        hours = sorted(dm.od_by_hour)
    tables = []
    for h in hours:
        rows = dm.od_by_hour[h]
        ptr, idx, w = [0], [], []
        for sid in sp_ids:
            for d, x in (rows.get(sid) or {}).items():
                if d in dp_ix:
                    idx.append(dp_ix[d])
                    w.append(float(x))
            ptr.append(len(idx))
        tables.append({"hour": int(h), "ptr": ptr, "idx": idx, "w": w})
    pts = sorted(dm.profile.items())
    return {
        "table": bool(dm.od_by_hour),
        "tables": tables,
        "start_hour": float(dm.start_hour),
        "frozen_hour": None if dm.frozen_hour is None else float(dm.frozen_hour),
        "profile_h": [float(h) for h, _ in pts],
        "profile_m": [float(m) for _, m in pts],
        "traffic_level": float(cfg.traffic_level),
        "max_vehicles": int(cfg.max_vehicles),
        **out,
    }


def _signal_masks(sim: Simulator, iid: str, street_id: str, turn: str | None):
    """
    (controller node id or None, stage bitmask) for what a vehicle from
    `street_id` making `turn` sees at `iid`; mirrors Simulator._signal_for
    (signal-head overrides aside: they are a runtime fault mode).
    """
    heads = sim._heads.get((iid, street_id))
    if not heads:
        return None, 0
    head = heads.get(turn) or heads.get(None)
    if head is None:
        return None, 0
    ctrl = sim.city.signal_controllers.get(iid)
    if ctrl is None:
        return None, 0
    if head.controlled_turns:
        eff = min(head.controlled_turns)     # what _sync_heads shows on that head
    else:
        eff = turn
    mask = 0
    for k, st in enumerate(ctrl.stages):
        if st.grants(street_id, eff):
            mask |= 1 << k
    return iid, mask


def id_maps(export: dict) -> dict[str, dict]:
    """UUID (or movement key) → index, per group of `export["ids"]`."""
    return {g: {k if not isinstance(k, list) else tuple(k): i for i, k in enumerate(ids)}
            for g, ids in export["ids"].items()}


def lane_index(export: dict, street: int, forward: bool, index: int) -> int:
    """Global lane index of (street, direction, lane)."""
    d = 2 * street + (0 if forward else 1)
    n = export["dirs"]["lanes"][d]
    if not 0 <= index < n:
        raise IndexError(f"street {street} {'fwd' if forward else 'bwd'} has {n} lanes")
    return export["dirs"]["lane_first"][d] + index


def route_streets(sim: Simulator, route, street_id: str, ids: dict | None = None) -> list[int]:
    """
    A Python Route as the street list `Core.inject_route` takes: the street
    the vehicle is on (`street_id`), then the street between each pair of
    nodes still ahead (Router.street_between, as _transfer_vehicle does),
    then the destination street if the route has one (its destination
    point is passed separately as `dest_progress`).
    """
    s_ix = ids["streets"] if ids is not None else {s: i for i, s in enumerate(sim.city.streets)}
    nodes = route.intersection_ids[route.current_index:]
    out = [s_ix[street_id]]
    for a, b in zip(nodes, nodes[1:]):
        out.append(s_ix[sim.router.street_between(a, b)])
    if route.destination_street_id and not route.on_final_street:
        out.append(s_ix[route.destination_street_id])
    return out


def vehicle_params(v: Vehicle, driver_types: list[str] | None = None) -> dict:
    """Everything the Rust core needs to reproduce a Python vehicle and its
    driver (for `Core.inject(..., params=...)`): body, driver parameters,
    and what population.sample_vehicle drew (kerb stopper, filtering
    motorcycle, driver type: index in `driver_types`, the export's
    driver_types.name, default config order if None)."""
    d = v.driver
    names = driver_types if driver_types is not None else list(DEFAULT_DRIVER_TYPES)
    return {
        "stopper": float(v.stopper),
        "filters": float(v.filters),
        "driver_type": float(names.index(d.driver_type) if d.driver_type in names else 0),
        "vclass": VTYPE_CODE.get(v.vehicle_type, 1),
        "length": v.length,
        "max_speed": v.max_speed,
        "max_acceleration": v.max_acceleration,
        "emergency_deceleration": v.emergency_deceleration,
        "mass": v.mass,
        "desired_speed_factor": v.desired_speed_factor,
        "impulsivity": d.impulsivity,
        "acceleration_usage": d.acceleration_usage,
        "comfortable_deceleration": d.comfortable_deceleration,
        "time_headway": d.time_headway,
        "min_gap": d.min_gap,
        "startup_delay": d.startup_delay,
        "reaction_time": d.reaction_time,
        "yellow_reaction": d.reaction_time * 0.3 if d.yellow_reaction_s is None
        else d.yellow_reaction_s,
        "yellow_light_behavior": d.yellow_light_behavior,
        "traffic_light_compliance": d.traffic_light_compliance,
        "speed_compliance": d.speed_compliance,
        "speed_excess_factor": d.speed_excess_factor,
        "gap_acceptance": d.gap_acceptance,
        "aggression": d.aggression,
        "attention": d.attention,
    }
