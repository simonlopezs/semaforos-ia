"""Núcleo Rust (docs/nucleo-rust.md), comparado con el simulador Python.
Etapa 1: exportador, semáforos y seguimiento en una calle. Etapa 2: cruces
(semáforo, salida llena, ceda el paso, caja) con rutas fijas."""
import json
import random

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

AGUIRRE = "data/cities/la-serena-aguirre-ruta5.json"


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
            core.inject(lane, pos, speed, vclass=rng.choice([0, 1, 1, 1, 2, 3]))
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


def rust_capacity(seed: int, seconds: float, green: float = 40.0, warm: float = 300.0):
    """capacity.measure on the Rust core: the same saturated all-through
    cross, entries retried every 0.5 s like Python's spawn points."""
    from src.simulation.capacity import OPPOSITE
    city = _tmp_city(_cross_network(), green=green, entry_rate={5: 40.0})
    sim = Simulator(city, SimulationConfig(traffic_level=0.0, distraction_prob=0.0), seed=seed,
                    randomize_signals=False)
    e = export_network(sim)
    ids = id_maps(e)
    core = semaforos_core.Core(e, seed=seed)
    core.set_box_log(True)
    arm = _arms(city)
    routes = {k: [ids["streets"][arm[k].id], ids["streets"][arm[OPPOSITE[k]].id]] for k in arm}
    retry = dict.fromkeys(arm, 0.0)
    greens = []
    prev = core.signals()[0][:2]
    while core.time < warm + seconds:
        for k, r in routes.items():
            if core.time >= retry[k]:
                core.inject_route(r, True, 0.01 * arm[k].length, optimal_time=60.0)
                retry[k] = core.time + 0.5
        core.step(0.1)
        now = core.signals()[0][:2]
        if now != prev and now[1] == 0 and core.time > warm:
            greens.append((core.time, now[0]))
        prev = now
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
    assert core.aborted == 0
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
