"""Núcleo Rust (docs/nucleo-rust.md), comparado con el simulador Python.
Etapa 1: exportador, semáforos y seguimiento en una calle. Etapa 2: cruces
(semáforo, salida llena, ceda el paso, caja) con rutas fijas. Etapa 3:
cambios de pista, motos, detenciones, distracción. Etapa 4: el núcleo solo
(demanda, rutas, elección de ruta, métricas)."""
import json
import random
from pathlib import Path

import pytest

semaforos_core = pytest.importorskip("semaforos_core")

from src.simulation.capacity import _cross_network  # noqa: E402
from src.simulation.cities.osm_city import build_osm_city  # noqa: E402
from src.simulation.config import SimulationConfig  # noqa: E402
from src.simulation.fast_export import (  # noqa: E402
    TURN_CODE,
    export_network,
    id_maps,
    lane_index,
    route_streets,
    vehicle_params,
)
from src.simulation.models.driver import Driver  # noqa: E402
from src.simulation.models.vehicle import Vehicle  # noqa: E402
from src.simulation.movements import movements_conflict  # noqa: E402
from src.simulation.parallel import EnvSpec, build_sim  # noqa: E402
from src.simulation.simulator import Simulator  # noqa: E402

AGUIRRE = "data/cities/la-serena-aguirre-ruta5-v1.json"


def cross_sim(tmp_path, green=40.0, **cfg):
    path = tmp_path / "cross.json"
    path.write_text(json.dumps(_cross_network()))
    city = build_osm_city(path, green=green, residential_share=0.0)
    config = SimulationConfig(**{"traffic_level": 0.0, "distraction_prob": 0.0, **cfg})
    return Simulator(city, config, seed=1, randomize_signals=False)


def check_export(e):
    n_streets = len(e["streets"]["length"])
    assert len(e["dirs"]["street"]) == 2 * n_streets
    for g in ("nodes", "streets", "dirs", "lanes", "movements", "controllers", "spawns",
              "despawns"):
        cols = {k: len(v) for k, v in e[g].items()
                if isinstance(v, list) and not k.endswith(("_ptr", "_idx", "_x", "_y"))
                and k not in ("fixed_green", "min_green", "max_green", "weights")}
        assert len(set(cols.values())) <= 1, (g, cols)
    # every lane sits inside its dir's block
    for lane, d in enumerate(e["lanes"]["dir"]):
        first = e["dirs"]["lane_first"][d]
        assert first <= lane < first + e["dirs"]["lanes"][d]
    m = e["movements"]
    assert len(m["conflict_ptr"]) == len(m["node"]) + 1
    # conflicts are symmetric and local to the node
    pairs = set()
    for a in range(len(m["node"])):
        for b in m["conflict_idx"][m["conflict_ptr"][a]:m["conflict_ptr"][a + 1]]:
            assert m["node"][a] == m["node"][b]
            pairs.add((a, b))
    assert all((b, a) in pairs for a, b in pairs)
    # a controlled movement's grants fit the controller's stages
    c = e["controllers"]
    for k, g in zip(m["ctrl"], m["grant"]):
        if k >= 0:
            n_st = c["stage_ptr"][k + 1] - c["stage_ptr"][k]
            assert 0 < g < (1 << n_st)
    return e


def test_export_cross(tmp_path):
    sim = cross_sim(tmp_path)
    e = check_export(export_network(sim))
    assert len(e["streets"]["length"]) == 4
    assert len(e["controllers"]["node"]) == 1
    # centre node: 4 in × 4 out movements, U-turns included
    c_node = e["controllers"]["node"][0]
    m = e["movements"]
    at_c = [i for i, n in enumerate(m["node"]) if n == c_node]
    assert len(at_c) == 16
    # every arm's lanes into the centre are signalised, two stages
    ids = id_maps(e)
    for st in sim.city.streets.values():
        s = ids["streets"][st.id]
        fwd = st.direction_into(sim.city.signal_controllers[e["ids"]["controllers"][0]]
                                .intersection_id)
        d = 2 * s + (0 if fwd else 1)
        assert e["dirs"]["ctrl"][d] == 0
        assert e["dirs"]["grant"][d] in (0b01, 0b10)
    # through from N conflicts with through from E, not with through from S
    keys = {tuple(k): i for i, k in enumerate(e["ids"]["movements"])}
    name = {st.name.split()[-1]: st.id for st in sim.city.streets.values()}
    cid = e["ids"]["controllers"][0]
    n_s = keys[(cid, name["N"], name["S"])]
    e_w = keys[(cid, name["E"], name["W"])]
    s_n = keys[(cid, name["S"], name["N"])]
    assert m["turn"][n_s] == TURN_CODE["through"]
    row = m["conflict_idx"][m["conflict_ptr"][n_s]:m["conflict_ptr"][n_s + 1]]
    assert e_w in row and s_n not in row
    semaforos_core.Core(e, seed=1)


def test_export_aguirre_matches_python_conflicts():
    sim = build_sim(EnvSpec(city=AGUIRRE, config={"traffic_level": 0.0}))
    e = check_export(export_network(sim))
    assert len(e["controllers"]["node"]) == len(sim.city.signal_controllers)
    assert len(e["lanes"]["street"]) == sum(
        st.lanes_in(True) + st.lanes_in(False) for st in sim.city.streets.values())
    # spot-check conflicts against the simulator's own movements
    rng = random.Random(0)
    m = e["movements"]
    keys = e["ids"]["movements"]
    for a in rng.sample(range(len(keys)), 200):
        row = set(m["conflict_idx"][m["conflict_ptr"][a]:m["conflict_ptr"][a + 1]])
        iid, fa, ta = keys[a]
        ma = sim._movement(iid, sim.city.streets[fa], sim.city.streets[ta])
        for b in range(len(keys)):
            if keys[b][0] != iid or b == a:
                continue
            mb = sim._movement(iid, sim.city.streets[keys[b][1]], sim.city.streets[keys[b][2]])
            assert (b in row) == movements_conflict(ma, mb)
    core = semaforos_core.Core(e, seed=3)
    assert core.n_lanes == len(e["lanes"]["street"])


def test_signal_timing_matches_python(tmp_path):
    """The Rust controllers follow the Python ones step by step."""
    sim = build_sim(EnvSpec(city=AGUIRRE, config={"traffic_level": 0.0}, seed=4))
    e = export_network(sim)
    core = semaforos_core.Core(e, seed=4)
    ctrls = [sim.city.signal_controllers[i] for i in e["ids"]["controllers"]]
    code = {"green": 0, "yellow": 1, "all_red": 2}
    for _ in range(3000):   # 300 s
        sim.step()
        core.step(0.1)
        for c, (stage, interval, t_in) in zip(ctrls, core.signals()):
            assert (c.current_stage, code[c.interval.value]) == (stage, interval)
            assert abs(c.time_in_interval - t_in) < 1e-6


DRIVER = dict(impulsivity=0.4, headway_s=1.2, stopped_gap_m=1.0, startup_s=0.8,
              yellow_reaction_s=0.9)


def _py_vehicle(street, lane_pos, speed):
    return Vehicle(length=4.5, max_acceleration=3.0, mass=1400.0, emergency_deceleration=9.0,
                   max_speed=38.9, driver=Driver(**DRIVER), current_street_id=street.id,
                   forward=True, current_lane_index=0, lane_pos=lane_pos, speed=speed)


def test_platoon_matches_python(tmp_path):
    """
    Eight identical cars on the east arm of the cross: they arrive at red,
    queue, and discharge when their stage gets green. Same leader, same
    dynamics: Rust and Python trajectories must coincide.
    """
    sim = cross_sim(tmp_path)
    e = export_network(sim)
    core = semaforos_core.Core(e, seed=1)
    ids = id_maps(e)
    arm = next(st for st in sim.city.streets.values() if st.name == "arm E")
    assert arm.end_intersection_id in sim.city.signal_controllers
    lane = lane_index(e, ids["streets"][arm.id], True, 0)

    pairs = []
    for k in range(8):
        v = _py_vehicle(arm, 150.0 - 25.0 * k, 11.0)
        sim.city.add_vehicle(v)
        pairs.append((v, core.inject(lane, v.lane_pos, v.speed, params=vehicle_params(v))))

    max_dv = max_dx = 0.0
    seen_stop = seen_exit = False
    min_gap = float("inf")
    while sim.time < 80.0:
        sim.step()
        core.step(0.1)
        for v, serial in pairs:
            r = core.vehicle(serial)
            alive = v.id in sim.city.vehicles
            assert alive == (r is not None), f"t={sim.time:.1f}: only one engine has it"
            if not alive:
                seen_exit = True
                continue
            _, pos, speed, _ = r
            max_dv = max(max_dv, abs(speed - v.speed))
            max_dx = max(max_dx, abs(pos - v.lane_pos))
            seen_stop |= speed < 0.1 and pos > 300.0
        min_gap = min(min_gap, core.min_gap())
    assert seen_stop, "never queued at the red"
    assert seen_exit, "nobody left"
    print(f"platoon: max |dv| {max_dv:.2e} m/s, max |dx| {max_dx:.2e} m, min gap {min_gap:.2f} m")
    assert max_dv < 0.05, max_dv
    assert max_dx < 0.1, max_dx
    assert min_gap > 0.2
    assert core.overlap_corrections == 0 == sim.overlap_corrections


def test_no_overlaps_with_sampled_population():
    """Dense sampled traffic on every Aguirre lane, signals running: no
    vehicle ever overlaps the one ahead, and the safety net stays idle."""
    sim = build_sim(EnvSpec(city=AGUIRRE, config={"traffic_level": 0.0}, seed=2))
    e = export_network(sim)
    core = semaforos_core.Core(e, seed=2)
    rng = random.Random(2)
    length = e["streets"]["length"]
    for lane, s in enumerate(e["lanes"]["street"]):
        pos = length[s] - 3.0
        while pos > 5.0:
            speed = rng.uniform(0.0, 8.0)
            # motorcycles not filtering: a filtering one that rejoins its
            # lane overlapping a car is pushed back by design (stage 3, see
            # test_filtering_motorcycles_vs_python)
            core.inject(lane, pos, speed, vclass=rng.choice([0, 1, 1, 1, 2, 3]),
                        params={"filters": 0.0})
            pos -= 15.0 + speed + rng.uniform(0.0, 20.0)   # bus ≤ 13.2 m long
    n0 = core.n_vehicles
    assert n0 > 1000
    for _ in range(120):
        core.step(1.0)
        assert core.min_gap() > 0.0
    assert core.exits > 0 and core.n_vehicles == n0 - core.exits
    assert core.overlap_corrections == 0


# ---------------------------------------------------------------------------
# Stage 2: intersections, fixed routes
# ---------------------------------------------------------------------------

def _tmp_city(net: dict, **kw):
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "net.json"
        path.write_text(json.dumps(net))
        return build_osm_city(path, residential_share=0.0, **kw)


def _arms(city) -> dict:
    return {st.name.split()[-1]: st for st in city.streets.values()}


def test_platoon_through_signal_matches_python():
    """Twelve identical cars on the east arm of the cross, routed through
    the signal to the west arm: they queue at red, discharge across the
    box onto the exit street and leave. Python and Rust coincide."""
    city = _tmp_city(_cross_network(), green=40.0)
    sim = Simulator(city, SimulationConfig(traffic_level=0.0, distraction_prob=0.0), seed=1,
                    randomize_signals=False)
    e = export_network(sim)
    ids = id_maps(e)
    core = semaforos_core.Core(e, seed=1)
    arm = _arms(city)
    centre, west = arm["E"].end_intersection_id, arm["W"].start_intersection_id
    pairs = []
    for k in range(12):
        route = sim.router.find_route(centre, west)
        route.current_index = 0
        v = Vehicle(length=4.5, max_acceleration=3.0, mass=1400.0, emergency_deceleration=9.0,
                    max_speed=38.9, driver=Driver(**DRIVER), current_street_id=arm["E"].id,
                    forward=True, lane_pos=300.0 - 25.0 * k, planned_route=route)
        sim.city.add_vehicle(v)
        serial = core.inject_route(route_streets(sim, route, arm["E"].id, ids), True, v.lane_pos,
                                   params=vehicle_params(v))
        assert serial is not None
        pairs.append((v, serial))
    max_dx = 0.0
    while sim.time < 150.0:
        sim.step()
        core.step(0.1)
        for v, serial in pairs:
            info = core.vehicle_info(serial)
            assert (v.id in sim.city.vehicles) == (info is not None), f"t={sim.time:.1f}"
            if info is None:
                continue
            assert info["street"] == ids["streets"][v.current_street_id]
            max_dx = max(max_dx, abs(info["pos"] - v.lane_pos))
    assert core.arrivals == 12 == sim.total_despawned
    assert max_dx < 0.1, max_dx


def _green_stats(greens, crossings, grant, from_street):
    """capacity.measure's statistics from (green start, stage) and box
    entries (time, node, movement)."""
    import statistics
    from collections import defaultdict
    headways, first, lost = [], [], []
    for k, (t0, stage) in enumerate(greens[:-1]):
        t1 = greens[k + 1][0]
        per_app = defaultdict(list)
        for t, _, m in crossings:
            if t0 <= t < t1 and grant[m] >> stage & 1:
                per_app[from_street[m]].append(t)
        for times in per_app.values():
            if len(times) < 8:
                continue
            h = [b - a for a, b in zip(times, times[1:])]
            sat = h[4:]
            headways.extend(sat)
            first.append(times[0] - t0)
            lost.append(times[4] - t0 - 5 * statistics.mean(sat))
    return headways, first, lost


# capacity.measure's config (no kerb stops, habitual routes)
CAPACITY_CONFIG = {"traffic_level": 0.0, "stopper_prob_per_street": 0.0,
                   "friction_prob_per_street": 0.0, "route_profile_shares": {"planned": 1.0}}
# capacity.measure(mix=None): SpawnPoint's default class weights
DEFAULT_MIX = {"car": 0.70, "motorcycle": 0.15, "van": 0.08, "bus": 0.04, "truck": 0.03}


def rust_capacity(seed: int, seconds: float, green: float = 40.0, warm: float = 300.0,
                  config: dict | None = None, mix: dict | None = None, each_step=None):
    """capacity.measure on the Rust core: the same saturated all-through
    cross, entries retried every 0.5 s like Python's spawn points. `mix`:
    class weights (vehicles, drivers, stoppers and filtering motorcycles
    sampled in Rust); None = cars only. `config` over the default
    SimulationConfig (distraction off unless given)."""
    from src.simulation.capacity import OPPOSITE
    from src.simulation.fast_export import VEHICLE_TYPES, VTYPE_CODE
    city = _tmp_city(_cross_network(), green=green, entry_rate={5: 40.0})
    cfg = {**CAPACITY_CONFIG, "distraction_prob": 0.0, **(config or {})}
    sim = Simulator(city, SimulationConfig(**cfg), seed=seed, randomize_signals=False)
    e = export_network(sim)
    ids = id_maps(e)
    core = semaforos_core.Core(e, seed=seed)
    core.set_box_log(True)
    arm = _arms(city)
    routes = {k: [ids["streets"][arm[k].id], ids["streets"][arm[OPPOSITE[k]].id]] for k in arm}
    retry = dict.fromkeys(arm, 0.0)
    greens = []
    prev = core.signals()[0][:2]
    rng = random.Random(seed)
    classes = [VTYPE_CODE[t] for t in VEHICLE_TYPES]
    weights = [(mix or {"car": 1.0}).get(t.value, 0.0) for t in VEHICLE_TYPES]
    nxt = {k: rng.choices(classes, weights)[0] for k in arm}
    while core.time < warm + seconds:
        for k, r in routes.items():
            if core.time >= retry[k]:
                if core.inject_route(r, True, 0.01 * arm[k].length, vclass=nxt[k],
                                     optimal_time=60.0) is not None:
                    nxt[k] = rng.choices(classes, weights)[0]
                retry[k] = core.time + 0.5
        core.step(0.1)
        now = core.signals()[0][:2]
        if now != prev and now[1] == 0 and core.time > warm:
            greens.append((core.time, now[0]))
        prev = now
        if each_step is not None:
            each_step(core)
    m = e["movements"]
    return core, _green_stats(greens, core.take_box_log(), m["grant"], m["from_street"])


def test_capacity_matches_python():
    """
    Saturation flow and start-up lost time (capacity.py) on the Rust core
    vs capacity.measure in Python, cars only, no distraction (stage 3).
    Lost time is noisy per run (±5 % between seeds): Python one seed,
    Rust the mean of six.
    """
    import statistics
    from src.simulation.capacity import measure
    seconds = 900.0
    py = measure({"distraction_prob": 0.0}, seconds=seconds, seed=1, mix={"car": 1.0})
    heads, lost = [], []
    for seed in range(1, 7):
        core, (h, _, l) = rust_capacity(seed, seconds)
        heads += h
        lost += l
        assert core.box_conflicts == 0 and core.aborted == 0
    sat = 3600.0 / statistics.mean(heads)
    lost_s = statistics.mean(lost)
    print(f"saturation flow: python {py['saturation_flow_veh_h_lane']} rust {sat:.0f} veh/h/lane; "
          f"start-up lost: python {py['start_up_lost_s']} rust {lost_s:.2f} s")
    assert abs(sat / py["saturation_flow_veh_h_lane"] - 1.0) < 0.05
    assert abs(lost_s / py["start_up_lost_s"] - 1.0) < 0.05


def _unsignalised_cross(priority: list[str]):
    net = _cross_network()
    net["signals"] = []
    for n in net["intersections"]:
        n["signal"] = False
        if n["key"] == "C":
            n["priority"] = priority
    return _tmp_city(net)


@pytest.mark.parametrize("priority,rate_h", [(["sN", "sS"], 200.0), ([], 100.0)])
def test_unsignalised_cross_never_conflicts(priority, rate_h):
    """
    No signal, mixed turns from every arm (main road N–S, or the
    right-hand rule): nobody ever enters the box while a vehicle on a
    crossing path is inside it.
    """
    city = _unsignalised_cross(priority)
    sim = Simulator(city, SimulationConfig(traffic_level=0.0, distraction_prob=0.0), seed=3,
                    randomize_signals=False)
    e = export_network(sim)
    ids = id_maps(e)
    core = semaforos_core.Core(e, seed=3)
    arm = _arms(city)
    rng = random.Random(3)
    nxt = {k: rng.expovariate(rate_h / 3600) for k in arm}
    queue = {k: [] for k in arm}
    turns = set()
    m = e["movements"]
    while core.time < 1200.0:
        for k in arm:
            while nxt[k] <= core.time:
                queue[k].append(rng.choice([o for o in arm if o != k]))
                nxt[k] += rng.expovariate(rate_h / 3600)
            if queue[k]:
                r = [ids["streets"][arm[k].id], ids["streets"][arm[queue[k][0]].id]]
                if core.inject_route(r, True, 4.0, optimal_time=60.0) is not None:
                    queue[k].pop(0)
        core.step(0.1)
        assert core.box_conflicts_now() == 0, f"t={core.time:.1f}"
        st = core.state()
        turns |= {m["turn"][b] for b in st["box_movement"] if b >= 0}
    assert core.box_conflicts == 0
    assert turns >= {0, 1, 2}           # through, right and left all crossed
    assert core.arrivals > 0.8 * 4 * rate_h * 1200 / 3600 - 50
    if priority:
        assert core.aborted == 0
    # Right-hand rule on all four arms: the deadlock breaker does not always
    # untie it and vehicles time out. A property of the model, not of the
    # port: the Python simulator on this cross (100 veh/h per arm, 1200 s)
    # gridlocks in 5 of 8 seeds, Rust in 2 of 8 (stage 2: 3 of 8).
    assert core.min_gap() > 0.0


AGUIRRE_CONFIG = {"traffic_level": 1.7, "max_vehicles": 3000}


def test_aguirre_routes_vs_python():
    """
    Aguirre at the static peak: Python runs 300 s with its own demand and
    records each vehicle entering; Rust replays the same entries, routes
    and drivers. No vehicle overlaps another beyond what Python's own
    wait-at-the-end does, crossing paths share a box no more than in
    Python, and arrivals match Python's order of magnitude.
    """
    from src.simulation.fast_replay import recording_sim, replay, run_python
    sim = recording_sim(AGUIRRE, AGUIRRE_CONFIG, seed=1)
    e = export_network(sim)
    core = semaforos_core.Core(e, seed=1)
    py = run_python(sim, 300.0)
    worst = {"gap": float("inf"), "now": 0}

    def check(c):
        worst["gap"] = min(worst["gap"], c.min_gap())
        worst["now"] = max(worst["now"], c.box_conflicts_now())

    rs = replay(core, sim.entries, 300.0, each_step=check)
    print(f"python {py}\nrust {rs}\nworst gap {worst['gap']:.2f} m, "
          f"most conflicting pairs at once {worst['now']}")
    assert py["entered"] > 1500 and rs["entered"] > 0.95 * py["entered"]
    # _transfer_vehicle's wait_at_end puts a blocked vehicle 0.5 m back:
    # the one behind may overlap it until the next safety-net pass
    assert worst["gap"] > -0.5
    assert rs["overlap_corrections"] <= 2 * py["overlap_corrections"] + 10
    assert rs["box_conflicts"] <= 2 * py["box_conflicts"] + 3
    assert 0.5 < rs["arrivals"] / py["arrivals"] < 2.0
    assert rs["aborted"] == 0


# ---------------------------------------------------------------------------
# Stage 3: lane changes, motorcycles, kerb stops, distraction, driver types
# ---------------------------------------------------------------------------

# capacity.measure in Python, 1800 s, seed 1 (docs/supuestos-modelo.md,
# punto 5): too slow to rerun here (~2.5 min each). Regenerate with
#   measure(seconds=1800, mix={"car": 1.0})   # cars, distraction on
#   measure(seconds=1800)                     # SpawnPoint's default mix
PY_SAT_CARS_DISTRACTED = 1834
PY_SAT_MIX = 1646


@pytest.mark.parametrize("mix,py_sat", [(None, PY_SAT_CARS_DISTRACTED),
                                        (DEFAULT_MIX, PY_SAT_MIX)])
def test_capacity_full_population_matches_python(mix, py_sat):
    """
    Saturation flow with the whole population sampled in Rust: driver
    types, distraction at red (default probability and lognormal delay),
    and for the mix also motorcycles (filtering), vans, buses and trucks.
    Within ±5 % of Python's measure; the box never holds crossing paths.
    """
    import statistics
    heads, lost = [], []
    for seed in range(1, 7):
        core, (h, _, l) = rust_capacity(seed, 900.0, config={"distraction_prob": 0.15}, mix=mix)
        heads += h
        lost += l
        assert core.box_conflicts == 0 and core.aborted == 0
    sat = 3600.0 / statistics.mean(heads)
    print(f"saturation flow: python {py_sat} rust {sat:.0f} veh/h/lane; "
          f"start-up lost rust {statistics.mean(lost):.2f} s")
    assert abs(sat / py_sat - 1.0) < 0.05


def _cross_replay(lanes: int, mix: dict, rate_per_min: float, seconds: float, seed: int = 1,
                  **cfg):
    """Python on the all-through cross (capacity.measure's demand, `lanes`
    per direction, `mix` at the entries), recording its entries; Rust
    replays them with the same vehicles and drivers. Returns both runs'
    measures and the worst state Rust went through."""
    from src.simulation.capacity import OPPOSITE
    from src.simulation.demand import DemandModel
    from src.simulation.fast_replay import RecordingSimulator, replay, run_python
    from src.simulation.models.spawn_point import SpawnKind
    city = _tmp_city(_cross_network(lanes=lanes), green=40.0, entry_rate={5: rate_per_min})
    exit_of = {dp.name.split("arm ")[-1]: dp.id for dp in city.despawn_points.values()}
    od = {sp.id: {exit_of[OPPOSITE[sp.name.split("arm ")[-1]]]: 1.0}
          for sp in city.spawn_points.values()}
    for sp in city.spawn_points.values():
        sp.vehicle_type_weights = dict(mix)
    demand = DemandModel(od_weights=od, exit_share={SpawnKind.CITY_BORDER: 1.0})
    config = SimulationConfig(**{"traffic_level": 1.0, "max_vehicles": 3000,
                                 "route_profile_shares": {"planned": 1.0}, **cfg})
    sim = RecordingSimulator(city, config, seed=seed, randomize_signals=False, demand=demand)
    core = semaforos_core.Core(export_network(sim), seed=seed)
    py = run_python(sim, seconds)
    worst = {"gap": float("inf"), "now": 0, "filtering": 0, "kerb": 0}

    def check(c):
        worst["gap"] = min(worst["gap"], c.min_gap())
        worst["now"] = max(worst["now"], c.box_conflicts_now())
        st = c.state()
        worst["filtering"] = max(worst["filtering"], sum(st["filtering"]))
        worst["kerb"] = max(worst["kerb"], sum(st["kerb_stopped"]))

    rs = replay(core, sim.entries, seconds, each_step=check)
    print(f"python {py}\nrust {rs}\nworst {worst}")
    return py, rs, worst


def test_filtering_motorcycles_vs_python():
    """
    Many motorcycles on the cross, queueing at red: they filter between the
    lanes to the front. Filtering ones overlap cars by design; when they
    rejoin the lane the safety net may push them back, as in Python, and
    no more than there. Nobody else ever overlaps.
    """
    py, rs, worst = _cross_replay(1, {"car": 0.6, "motorcycle": 0.4}, 12.0, 600.0)
    assert worst["filtering"] > 0, "no motorcycle ever filtered"
    assert worst["gap"] > 0.0
    assert worst["now"] == 0 and rs["box_conflicts"] == 0
    assert rs["overlap_corrections"] <= 1.5 * py["overlap_corrections"] + 20
    assert rs["entered"] > 0.95 * py["entered"]
    assert abs(rs["arrivals"] / py["arrivals"] - 1.0) < 0.15


def test_lane_changes_leave_no_overlaps():
    """
    Two lanes per direction, frequent kerb stops (parking, deliveries) and
    a mixed fleet: vehicles change lanes around the stopped ones. No change
    ever leaves two vehicles overlapping, and Rust changes lanes about as
    often as Python with the same vehicles.
    """
    py, rs, worst = _cross_replay(2, {"car": 0.8, "motorcycle": 0.1, "bus": 0.1}, 20.0, 600.0,
                                  friction_prob_per_street=0.3)
    assert worst["kerb"] > 0, "nobody ever stopped at the kerb"
    assert rs["lane_changes"] > 100
    assert worst["gap"] > 0.0
    assert worst["now"] == 0
    assert abs(rs["lane_changes"] / py["lane_changes"] - 1.0) < 0.3
    assert rs["overlap_corrections"] <= 1.5 * py["overlap_corrections"] + 20


def test_aguirre_full_config_vs_python():
    """
    Aguirre at the static peak with everything on (kerb stops, distraction,
    filtering motorcycles, driver types, route choice in Python): Rust
    replays Python's entries with the same vehicles and drivers (stopper,
    filtering, type as Python drew them; kerb stops and distraction rolled
    in Rust). Entries, arrivals, aborts, box conflicts, overlap corrections
    and lane changes within ±15 % (or a small absolute margin).
    """
    from src.simulation.fast_replay import FULL_CONFIG, recording_sim, replay, run_python
    sim = recording_sim(AGUIRRE, AGUIRRE_CONFIG, seed=1, base=FULL_CONFIG)
    core = semaforos_core.Core(export_network(sim), seed=1)
    py = run_python(sim, 300.0)
    worst = {"gap": float("inf"), "now": 0}

    def check(c):
        worst["gap"] = min(worst["gap"], c.min_gap())
        worst["now"] = max(worst["now"], c.box_conflicts_now())

    rs = replay(core, sim.entries, 300.0, each_step=check)
    print(f"python {py}\nrust {rs}\nworst {worst}")

    def close(key, slack):
        a, b = rs[key], py[key]
        assert abs(a - b) <= max(0.15 * b, slack), (key, a, b)

    assert py["entered"] > 1400
    close("entered", 0)
    close("arrivals", 0)
    close("lane_changes", 0)
    close("overlap_corrections", 20)
    close("box_conflicts", 5)
    assert rs["aborted"] <= py["aborted"] + 5
    assert worst["gap"] > -0.5   # wait_at_end, see test_aguirre_routes_vs_python
    # Python re-plans vehicles stuck in a lane (_reroute_for_lane); Rust
    # counts them until the router arrives (stage 4): as rare in both
    assert rs["lane_give_ups"] <= 3 * py["lane_reroutes"] + 10


# ---------------------------------------------------------------------------
# Stage 4: the core on its own (demand, routes, route choice, metrics)
# ---------------------------------------------------------------------------

# Python on compare_controls.py's EnvSpec for Aguirre (EOD demand of the
# static peak hour, traffic 1.0, max 3000 vehicles, fixed plan), 300 s of
# warm-up + 600 s measured, seeds 1–3 (core/autonomous.py python SEED):
# ~6 min each, too slow to rerun here. Regenerate with
#   nice -n 19 .venv/bin/python core/autonomous.py python SEED 300 600
PY_AUTONOMOUS = [
    {"seed": 1, "created": 1847, "completed_trips": 1144, "delay_per_trip": 137.0783,
     "avg_delay_per_trip_s": 113.9055, "total_delay_s": 476908.4931, "total_stops": 5908,
     "tti_mean": 8.2153, "tti_total": 4.3713, "w_tti_mean": 3.5046, "w_tti_total": 3.096,
     "pti": 7.8046, "spillback_s": 9292.8, "entry_wait_s": 72127.8, "aborted_trips": 38,
     "rejected_demand": 449, "vehicles_end": 1366},
    {"seed": 2, "created": 1914, "completed_trips": 1167, "delay_per_trip": 142.8831,
     "avg_delay_per_trip_s": 116.0477, "total_delay_s": 474647.484, "total_stops": 6877,
     "tti_mean": 5.3883, "tti_total": 3.9503, "w_tti_mean": 3.1724, "w_tti_total": 3.0084,
     "pti": 7.0932, "spillback_s": 8462.3, "entry_wait_s": 38780.1, "aborted_trips": 52,
     "rejected_demand": 350, "vehicles_end": 1388},
    {"seed": 3, "created": 1948, "completed_trips": 1179, "delay_per_trip": 130.1017,
     "avg_delay_per_trip_s": 110.234, "total_delay_s": 475005.1441, "total_stops": 6368,
     "tti_mean": 5.5244, "tti_total": 3.9563, "w_tti_mean": 3.0232, "w_tti_total": 2.9057, "pti":
     7.2307, "spillback_s": 7360.1, "entry_wait_s": 33834.2, "aborted_trips": 69,
     "rejected_demand": 317, "vehicles_end": 1410},
]
AUTONOMOUS_KEYS = [
    ("created", "vehículos creados"),
    ("completed_trips", "viajes completados"),
    ("delay_per_trip", "demora por viaje s"),
    ("tti_mean", "TTI A (tti_mean, con en curso)"),
    ("tti_total", "TTI B (tti_total, con en curso)"),
    ("w_tti_mean", "TTI A ventana"),
    ("w_tti_total", "TTI B ventana"),
    ("pti", "PTI (p95 ventana)"),
    ("spillback_s", "desborde s"),
    # entry_wait_s no longer compared: Python drops demand past 50 queued, Rust keeps its wait
    ("total_stops", "detenciones"),
    ("aborted_trips", "abortos"),
]


def test_aguirre_autonomous_vs_python():
    """
    The Rust core alone (its own arrivals, destinations, routes, route
    choice and metrics) on Aguirre at the static peak, 3 seeds, against
    Python's 3 seeds of the same EnvSpec: every measure's Rust mean lies
    within Python's spread between seeds or ±20 % of its mean.
    """
    import statistics
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
    from autonomous import rust_run
    rs = [rust_run(seed, 300.0, 600.0) for seed in (1, 2, 3)]
    rows, bad = [], []
    for key, label in AUTONOMOUS_KEYS:
        py = [r[key] for r in PY_AUTONOMOUS]
        ru = [r[key] for r in rs]
        pm, rm = statistics.mean(py), statistics.mean(ru)
        ok = min(py) <= rm <= max(py) or abs(rm - pm) <= 0.2 * abs(pm)
        rows.append(f"{label:34s} {pm:10.2f} [{min(py):9.2f} – {max(py):9.2f}]   "
                    f"{rm:10.2f} [{min(ru):9.2f} – {max(ru):9.2f}] {'ok' if ok else 'FUERA'}")
        if not ok:
            bad.append(key)
    print(f"{'medida':34s} {'Python media [min – max]':>36s}   {'Rust media [min – max]':>34s}")
    print("\n".join(rows))
    print("Rust wall s per run:", [round(r["wall_s"], 2) for r in rs])
    assert not bad, bad


def _detour_network() -> dict:
    """W → J → A → D → E straight on (600 m between J and D), or the
    detour J → P → Q → D (1,100 m); one-way streets, a signal at A."""
    pts = {"W": (-300.0, 0.0), "J": (0.0, 0.0), "A": (300.0, 0.0), "D": (600.0, 0.0),
           "E": (900.0, 0.0), "P": (0.0, 250.0), "Q": (600.0, 250.0)}
    nodes = [{"key": k, "x": x, "y": y, "border": k in "WE", "signal": k == "A",
              "roundabout": False, "priority": []} for k, (x, y) in pts.items()]
    streets = [{"key": f"s{a}{b}", "from": a, "to": b, "points": [list(pts[a]), list(pts[b])],
                "oneway": True, "lanes": 1, "speed_kmh": 50, "class": "primary", "rank": 5,
                "name": f"s{a}{b}", "roundabout": False, "osm_way": i}
               for i, (a, b) in enumerate(["WJ", "JA", "AD", "DE", "JP", "PQ", "QD"])]
    return {"name": "detour", "origin_latlon": [0.0, 0.0], "bbox": [0, 0, 0, 0],
            "intersections": nodes, "streets": streets,
            "signals": [{"node": "A", "stages": [["sJA"], ["sAD"]], "complex": "A",
                         "headings": {"sJA": 0.0, "sAD": 180.0}}],
            "entries": [{"node": "W", "street": "sWJ", "rank": 5}],
            "exits": [{"node": "E", "street": "sDE"}]}


def _detour_run(shares: dict, seed: int, seconds: float = 400.0):
    from src.simulation.demand import DemandModel
    from src.simulation.fast_core import _ShellSimulator, core_from_sim
    from src.simulation.models.spawn_point import SpawnKind
    cfg = SimulationConfig(traffic_level=1.0, max_vehicles=500, route_profile_shares=shares,
                           stopper_prob_per_street=0.0, friction_prob_per_street=0.0)

    def engine(cls):
        city = _tmp_city(_detour_network(), entry_rate={5: 8.0})
        exit_id = next(iter(city.despawn_points))
        demand = DemandModel(od_weights={sp: {exit_id: 1.0} for sp in city.spawn_points},
                             exit_share={SpawnKind.CITY_BORDER: 1.0})
        # J → A blocked: red at A from t = 5 s on
        next(iter(city.signal_controllers.values())).fixed_green = [5.0, 3000.0]
        return cls(city, cfg, seed=seed, randomize_signals=False, demand=demand)

    py = engine(Simulator)
    shell = engine(_ShellSimulator)
    core = core_from_sim(shell, seed=seed)
    city = shell.city
    py.step(seconds)
    core.step(seconds)
    e = export_network(shell)
    s_ix = id_maps(e)["streets"]
    name = {s_ix[st.id]: st.name for st in city.streets.values()}
    lane_street = e["lanes"]["street"]
    on_rs = {n: 0 for n in name.values()}
    for lane in core.state()["lane"]:
        on_rs[name[lane_street[lane]]] += 1
    on_py = {n: 0 for n in name.values()}
    for v in py.city.vehicles.values():
        on_py[py.city.streets[v.current_street_id].name] += 1
    return py, core, on_py, on_rs


def test_navigators_avoid_a_blocked_street():
    """
    The straight way to the exit is blocked (a red that never ends): the
    queue on it raises the navigators' live estimate, and once the detour
    saves more than route_min_gain_s / _frac they take it; vehicles reach
    the exit. Drivers who keep their planned route all wait in the queue.
    Same in Python and Rust.
    """
    detour = ("sJP", "sPQ", "sQD")
    for seed in (1, 2):
        py, core, on_py, on_rs = _detour_run({"navigator": 1.0}, seed)
        print("navigators", seed, "python", py.route_choice.reroutes, py.completed_trips, on_py,
              "| rust", core.reroutes, core.completed_trips, on_rs)
        assert core.reroutes > 10 and py.route_choice.reroutes > 10
        assert core.completed_trips > 5 and py.completed_trips > 5
        assert sum(on_rs[s] for s in detour) > 0
        assert 0.5 < core.completed_trips / py.completed_trips < 2.0
        assert on_rs["sAD"] == 0   # nobody got through the red
        py, core, on_py, on_rs = _detour_run({"planned": 1.0}, seed)
        print("planned   ", seed, "python", py.completed_trips, on_py, "| rust",
              core.completed_trips, on_rs)
        assert core.reroutes == 0 and core.completed_trips == 0 and py.completed_trips == 0
        assert sum(on_rs[s] for s in detour) == 0
        assert on_rs["sJA"] > 30


def test_autonomous_is_deterministic():
    """Same spec and seed → the very same window; another seed → another.
    The window has the keys of Python's TrafficMetrics.window()."""
    from src.simulation.fast_core import build_core
    base = EnvSpec(seed=5, city=AGUIRRE, config={"traffic_level": 1.0, "max_vehicles": 3000},
                   demand="eod", demand_options={"static": True}, start_hour=7.5,
                   randomize_signals=False, warmup_s=60.0)
    runs = []
    for seed in (5, 5, 6):
        spec = EnvSpec(**{**base.__dict__, "seed": seed})
        core = build_core(spec)
        core.step(240.0)
        runs.append((core.window(), core.tti(True), core.census(), core.reroutes))
    assert runs[0] == runs[1]
    assert runs[0][0] != runs[2][0]
    w = runs[0][0]
    assert w["completed_trips"] > 100 and w["tti_total"] > 1.0 and w["trips_n"] > 0
    py = cross_sim_metrics_keys()
    # Rust-only keys: demand is never dropped (docs/nucleo-rust.md)
    extra = {"tti_total_open", "tti_mean_open", "virtual_backlog", "requests", "requests_served",
             "requests_unroutable"}
    assert set(w) - extra == py, (set(w) ^ py)


def cross_sim_metrics_keys() -> set:
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        sim = cross_sim(Path(d))
    sim.step(1.0)
    return set(sim.metrics.window())


def test_routes_never_use_banned_turns():
    """Aguirre v2 bans movements (OSM turn restrictions, right-in/right-out):
    they are left out of the export and no route uses them. v1 has none, so
    the node router is used as before."""
    from src.simulation.parallel import EnvSpec, build_sim
    spec = dict(seed=3, config={"traffic_level": 1.0, "max_vehicles": 3000}, demand="eod",
                demand_options={"static": True, "static_hour": 7}, start_hour=7.5,
                randomize_signals=False, warmup_s=0.0, engine="rust")
    old = build_sim(EnvSpec(city=AGUIRRE, **spec))
    assert old.core.banned_turns == 0
    sim = build_sim(EnvSpec(city="data/cities/la-serena-aguirre-ruta5.json", **spec))
    net = json.loads(Path("data/cities/la-serena-aguirre-ruta5.json").read_text())
    assert sim.core.banned_turns == sum(len(i.get("banned", [])) for i in net["intersections"]) > 0
    for _ in range(4):
        sim.step(60.0)
        assert sim.core.route_pairs_without_movement() == 0
    w = sim.metrics.window()
    assert w["completed_trips"] > 100
    assert w["aborted_trips"] == sum(sim.core.aborted_by_dir()) + w["aborted_offmap"]
