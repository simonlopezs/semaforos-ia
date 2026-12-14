"""Route choice per intersection (supuesto 1) and the Travel Time Index."""
from collections import Counter

from src.simulation.parallel import EnvSpec, build_sim

AGUIRRE = dict(city="data/cities/la-serena-aguirre-ruta5-v1.json", demand="eod", start_hour=7.5,
               randomize_signals=False)


def _sim(shares=None, seed=4):
    cfg = {"traffic_level": 1.0, "max_vehicles": 3000}
    if shares is not None:
        cfg["route_profile_shares"] = shares
    return build_sim(EnvSpec(seed=seed, config=cfg, **AGUIRRE))


def test_profiles_follow_the_shares():
    sim = _sim({"navigator": 0.5, "planned": 0.5, "erratic": 0.0})
    sim.step(120)
    c = Counter(v.route_profile for v in sim.city.vehicles.values())
    assert c["erratic"] == 0
    assert 0.35 < c["navigator"] / (c["navigator"] + c["planned"]) < 0.65


def test_planned_drivers_never_reroute_and_others_do():
    sim = _sim({"planned": 1.0})
    sim.step(180)
    assert sim.route_choice.reroutes == 0
    sim = _sim({"navigator": 0.5, "erratic": 0.5})
    sim.step(180)
    assert sim.route_choice.reroutes > 0


def test_rerouted_routes_stay_connected():
    sim = _sim({"erratic": 1.0})
    sim.step(180)
    for v in sim.city.vehicles.values():
        ids = v.planned_route.intersection_ids
        for a, b in zip(ids, ids[1:]):
            assert sim.router.street_between(a, b) is not None


def test_tti_is_measured():
    sim = _sim()
    sim.step(300)
    w = sim.metrics.window()
    assert w["trips_n"] > 50
    assert w["tti_total"] > 1.0 and w["tti_mean"] > 1.0
    assert w["pti"] >= w["tti_mean"] * 0.9
    full = sim.metrics.tti()
    assert full["tti_total"] >= w["tti_total"] * 0.9  # unfinished trips weigh in
