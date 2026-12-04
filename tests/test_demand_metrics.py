"""Demand model (time of day, Poisson arrivals, OD choice) and traffic measures."""
import random

import pytest

from src.simulation.cities.grid_city import build_grid_city
from src.simulation.config import SimulationConfig
from src.simulation.demand import WEEKDAY_PROFILE, DemandModel
from src.simulation.models.spawn_point import SpawnKind, SpawnPoint
from src.simulation.simulator import Simulator


def test_profile_interpolates_and_wraps():
    d = DemandModel(profile=WEEKDAY_PROFILE, start_hour=7.0)
    assert d.multiplier(0) == pytest.approx(0.80)
    assert d.multiplier(3600) == pytest.approx(1.00)        # 08:00
    assert d.multiplier(1800) == pytest.approx(0.90)        # 07:30
    assert d.hour_at(20 * 3600) == pytest.approx(3.0)       # wraps past midnight
    assert d.multiplier(20 * 3600) == pytest.approx(0.10)


def test_poisson_arrivals_match_rate():
    d = DemandModel()
    sp = SpawnPoint(spawn_rate=6.0)  # 6 veh/min = 0.1 veh/s
    rng = random.Random(0)
    n = sum(d.arrivals(sp, 0.0, 0.1, 1.0, rng) for _ in range(36_000))  # 1 h
    assert 360 * 0.9 < n < 360 * 1.1


def test_border_origin_never_exits_through_itself():
    city = build_grid_city(cols=3, rows=3)
    d = DemandModel(exit_share={SpawnKind.CITY_BORDER: 1.0})
    rng = random.Random(1)
    despawns = list(city.despawn_points.values())
    for sp in city.spawn_points.values():
        if sp.kind != SpawnKind.CITY_BORDER:
            continue
        node = next(i for i in city.intersections.values()
                    if i.position.distance_to(sp.position) < 1.0)
        for _ in range(20):
            dp = d.choose_destination(sp, despawns, rng, origin_iid=node.id)
            assert dp.kind == SpawnKind.CITY_BORDER
            assert dp.intersection_id != node.id


def test_exit_share_is_respected():
    city = build_grid_city(cols=3, rows=3)
    d = DemandModel(exit_share={SpawnKind.CITY_BORDER: 0.3})
    rng = random.Random(2)
    sp = next(s for s in city.spawn_points.values() if s.kind == SpawnKind.CITY_BORDER)
    despawns = list(city.despawn_points.values())
    exits = sum(
        d.choose_destination(sp, despawns, rng).kind == SpawnKind.CITY_BORDER
        for _ in range(2000)
    )
    assert 0.25 < exits / 2000 < 0.35


def _sim(level: float, seed: int = 1) -> Simulator:
    city = build_grid_city(cols=4, rows=4, block_size=120)
    return Simulator(city, SimulationConfig(traffic_level=level), seed=seed)


def test_metrics_are_consistent():
    sim = _sim(0.8)
    sim.step(120)
    w1 = sim.metrics.window()
    sim.step(120)
    w2 = sim.metrics.window()
    snap = sim.metrics.snapshot()
    for k in ("total_delay_s", "total_stops", "completed_trips"):
        assert w1[k] + w2[k] == pytest.approx(snap[k])
    assert snap["total_delay_s"] > 0
    assert snap["total_stops"] > 0
    # Per-approach delay adds up to the network delay
    per_approach = sum(a.delay_s for a in sim.metrics.approaches.values())
    assert per_approach == pytest.approx(snap["total_delay_s"])
    # Vehicles never stop more often than they are counted
    assert all(v.stops >= 0 and v.delay_s >= 0 for v in sim.city.vehicles.values())


def test_more_demand_means_more_delay():
    low, high = _sim(0.3), _sim(1.3)
    low.step(400)
    high.step(400)
    d = lambda s: s.metrics.completed_delay_s / max(1, s.completed_trips)  # noqa: E731
    assert d(high) > d(low) * 1.3


def test_border_exits_complete_trips():
    sim = _sim(0.5)
    exits = {dp.intersection_id for dp in sim.city.despawn_points.values()
             if dp.kind == SpawnKind.CITY_BORDER}
    sim.step(300)
    assert sim.completed_trips > 100
    assert exits


def test_observation_lists_every_approach():
    sim = _sim(0.8)
    sim.step(60)
    iid = next(iter(sim.city.signal_controllers))
    obs = sim.observe(iid)
    assert obs["n_stages"] == 2
    assert len(obs["approaches"]) == 4
    headings = [a["heading"] for a in obs["approaches"]]
    assert headings == sorted(headings)
    for a in obs["approaches"]:
        assert a["queue_vehicles"] >= 0 and a["queue_m"] >= 0


def test_empty_network_has_no_queue():
    city = build_grid_city(cols=3, rows=3)
    for sp in city.spawn_points.values():
        sp.is_active = False
    sim = Simulator(city, SimulationConfig(traffic_level=0.0), seed=1)
    for v in list(city.vehicles.values()):
        city.remove_vehicle(v.id)
    sim.step(10)
    assert sim.metrics.snapshot()["queued_vehicles"] == 0
