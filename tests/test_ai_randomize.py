"""World randomization with curriculum (A11–A14, A16)."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.ai.params import RandomizationParams
from src.ai.randomize import (
    TOUCHED, apply_to_demand, curriculum_at, perturb_od, sample_world, scale_vehicle_mix,
)
from src.simulation.config import SimulationConfig
from src.simulation.demand import DemandModel

BASE = {"traffic_level": 1.0, "max_vehicles": 3000}
P = RandomizationParams()


def test_c0_reproduces_base_config():
    base = SimulationConfig(**BASE)
    for seed in range(5):
        w = sample_world(seed, 0.0, BASE)
        cfg = w.apply_to_config(BASE)
        for f in TOUCHED + ["max_vehicles"]:
            assert getattr(cfg, f) == getattr(base, f), f
        assert w.od_sigma == 0.0 and w.moto_factor == 1.0
        assert not w.needs_demand_hook


def test_c1_covers_ranges():
    ws = [sample_world(s, 1.0, BASE) for s in range(400)]
    base = SimulationConfig(**BASE)

    def covers(vals, lo, hi):
        vals = np.array(vals)
        w = hi - lo
        assert vals.min() >= lo - 1e-9 and vals.max() <= hi + 1e-9
        assert vals.min() < lo + 0.05 * w and vals.max() > hi - 0.05 * w

    covers([w.config["traffic_level"] for w in ws], *P.demand_factor)
    covers([w.config["distraction_prob"] for w in ws], *P.distraction_prob)
    covers([w.config["route_profile_shares"]["navigator"] for w in ws], *P.navigator_share)
    imp = base.driver_types["impulsive"]["share"]
    covers([w.config["driver_types"]["impulsive"]["share"] for w in ws],
           imp * P.impulsive_factor[0], imp * P.impulsive_factor[1])
    gap = base.driver_types["normal"]["stopped_gap_m"][0]
    covers([w.config["driver_types"]["normal"]["stopped_gap_m"][0] for w in ws],
           gap * P.gap_factor[0], gap * P.gap_factor[1])
    covers([w.moto_factor for w in ws], *P.moto_factor)
    sp = base.stopper_prob_per_street
    covers([w.config["stopper_prob_per_street"] for w in ws],
           sp * P.stopper_prob_factor[0], sp * P.stopper_prob_factor[1])
    assert all(w.od_sigma == P.od_sigma for w in ws)
    for w in ws:
        assert sum(t["share"] for t in w.config["driver_types"].values()) == pytest.approx(1.0)
        assert sum(w.config["route_profile_shares"].values()) == pytest.approx(1.0)
        rps = w.config["route_profile_shares"]
        assert rps["planned"] / rps["erratic"] == pytest.approx(7.0)


def test_curriculum_scales_width():
    full = np.array([sample_world(s, 1.0, BASE).draws["demand_factor"] for s in range(50)])
    half = np.array([sample_world(s, 0.5, BASE).draws["demand_factor"] for s in range(50)])
    np.testing.assert_allclose(half - 1.0, 0.5 * (full - 1.0))
    assert curriculum_at(0, P) == 0.0
    assert curriculum_at(P.curriculum_generations // 2, P) == pytest.approx(0.5)
    assert curriculum_at(10 * P.curriculum_generations, P) == 1.0


def test_deterministic_by_seed():
    a, b, c = sample_world(3, 0.7, BASE), sample_world(3, 0.7, BASE), sample_world(4, 0.7, BASE)
    assert a == b
    assert a.draws != c.draws


def test_apply_to_spec():
    from src.simulation.parallel import EnvSpec
    spec = EnvSpec(seed=1, config=dict(BASE))
    w = sample_world(9, 1.0, spec.config)
    out = w.apply_to_spec(spec)
    assert out.config["max_vehicles"] == 3000
    assert out.config["traffic_level"] == w.config["traffic_level"]
    assert spec.config == BASE           # original untouched
    SimulationConfig(**out.config)       # valid fields


def test_perturb_od_keeps_totals():
    table = {7: {"a": {"x": 10.0, "y": 30.0}, "b": {"x": 60.0}},
             8: {"a": {"x": 5.0, "y": 15.0}, "b": {"x": 30.0}}}
    assert perturb_od(table, 0.0, 1) == table
    out = perturb_od(table, 0.2, 1)
    for h in table:
        assert sum(v for r in out[h].values() for v in r.values()) == pytest.approx(
            sum(v for r in table[h].values() for v in r.values()))
    # same factor for a cell in every hour (hour 8 = half of hour 7)
    assert out[8]["a"]["y"] == pytest.approx(out[7]["a"]["y"] / 2)
    assert out != table
    assert perturb_od(table, 0.2, 1) == out


def test_scale_vehicle_mix():
    mix = {"car": 0.82, "motorcycle": 0.10, "van": 0.05, "truck": 0.03}
    out = scale_vehicle_mix(mix, 1.5)
    assert sum(out.values()) == pytest.approx(1.0)
    assert out["motorcycle"] == pytest.approx(0.15)
    assert out["car"] / out["van"] == pytest.approx(0.82 / 0.05)


def test_apply_to_demand():
    pt = lambda n, x: SimpleNamespace(name=n, position=SimpleNamespace(x=x, y=0.0),  # noqa: E731
                                      vehicle_type_weights={"car": 0.9, "motorcycle": 0.1})
    city = SimpleNamespace(spawn_points={"s1": pt("A", 0), "s2": pt("B", 1)},
                           despawn_points={"d1": pt("C", 2), "d2": pt("D", 3)})
    dm = DemandModel(od_by_hour={7: {"s1": {"d1": 10.0, "d2": 20.0}, "s2": {"d1": 30.0}}})
    w = sample_world(2, 1.0, BASE)
    apply_to_demand(dm, city, w)
    assert sum(dm._row_rate[7].values()) == pytest.approx(60.0)
    assert dm.od_by_hour[7]["s1"]["d1"] != 10.0
    assert city.spawn_points["s1"].vehicle_type_weights["motorcycle"] == pytest.approx(0.1 * w.moto_factor)
