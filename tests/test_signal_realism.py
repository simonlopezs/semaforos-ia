"""signal_realism (docs/capacidad-semaforos.md, A53-A56): off changes nothing; pedestrian
floors in Webster, in the controllers and in the core."""
import json
import tempfile
from pathlib import Path

import pytest

from src.simulation.capacity import _cross_network
from src.simulation.cities.osm_city import build_osm_city
from src.simulation.config import SimulationConfig
from src.simulation.control import webster_greens
from src.simulation.fast_export import export_network
from src.simulation.signal_realism import ped_min_greens, webster_params
from src.simulation.simulator import Simulator


def _cross(lanes=2, green=10.0):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "cross.json"
        p.write_text(json.dumps(_cross_network(lanes=lanes)))
        return build_osm_city(p, green=green, residential_share=0.0)


def _sim(realism, lanes=2, green=10.0):
    city = _cross(lanes, green)
    return Simulator(city, SimulationConfig(traffic_level=0.0, signal_realism=realism), seed=1,
                     randomize_signals=False)


def test_off_exports_nothing_new():
    e = export_network(_sim({}))
    assert "peds" not in e["config"] and "ped_min_green" not in e["config"]
    assert e["controllers"]["yellow"] == [4.0] and e["controllers"]["all_red"] == [2.0]
    assert webster_params(None, {}) == {}


def test_pedestrian_minimum_green_of_the_cross():
    # two-way arms, 2 lanes each way: 14 m to cross -> 7 + 14 / 1.2 = 18.7 s per stage
    sim = _sim({"ped_min_green": True, "ped_conflict": True, "intergreen": [3.0, 2.0]})
    ctrl = next(iter(sim.city.signal_controllers.values()))
    assert ctrl.ped_min_green == pytest.approx([7 + 14 / 1.2] * 2)
    assert ctrl.fixed_green == pytest.approx([7 + 14 / 1.2] * 2)   # 10 s raised to the floor
    assert (ctrl.yellow, ctrl.all_red) == (3.0, 2.0)
    e = export_network(sim)
    assert e["config"]["ped_min_green"] == [pytest.approx([7 + 14 / 1.2] * 2)]
    xw = e["config"]["peds"]["xwalk"]
    turns = e["movements"]["turn"]
    assert all((w > 0) == (t in (1, 2)) for w, t in zip(xw, turns))   # right and left turns only
    assert ped_min_greens(sim.city, ctrl.intersection_id, {"ped_walk_s": 5.0}) == pytest.approx([5 + 14 / 1.2] * 2)


def test_webster_respects_stage_floors():
    flows = [[600.0, 60.0]]
    plain = webster_greens(flows, [[0]], min_green=5.0)
    floored = webster_greens(flows, [[0]], min_green=5.0, stage_min_greens=[[5.0, 20.0]])
    assert plain[0][1] < 20.0
    assert floored[0][1] == pytest.approx(20.0)
    assert floored[0][0] >= plain[0][0] - 1e-9          # the cycle grew instead of cutting stage 0
    # without stage_min_greens, Webster as before (min greens rescaled with the cycle)
    assert plain[0] == pytest.approx([23.402985, 4.597015])


def test_core_set_plan_keeps_the_pedestrian_floor():
    import semaforos_core
    sim = _sim({"ped_min_green": True})
    core = semaforos_core.Core(export_network(sim), seed=1)
    if not hasattr(core, "set_plan"):
        pytest.skip("core without set_plan")
    core.set_plan(0, [5.0, 5.0], 5.0, 60.0)
    core.step(200.0)
    assert core.fixed_greens()[0] == pytest.approx([7 + 14 / 1.2] * 2)


def test_webster_discounts_the_pedestrian_conflict():
    """A57: with ped_conflict the saturation flow Webster uses drops by 0.55 x turning share (0.25)."""
    from src.simulation.signal_realism import webster_params
    ab = webster_params(None, {"webster_sat": "measured"})["sat_flow"]
    abc = webster_params(None, {"webster_sat": "measured", "ped_conflict": True})["sat_flow"]
    assert abc == pytest.approx(ab * (1 - 0.55 * 0.25))
    more = webster_params(None, {"webster_sat": "measured", "ped_conflict": True, "ped_flow_h": 600.0})["sat_flow"]
    assert more < abc
