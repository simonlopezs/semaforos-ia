"""Núcleo Rust, etapa 1 (docs/nucleo-rust.md): exportador, semáforos y
seguimiento en una calle, comparados con el simulador Python."""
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
