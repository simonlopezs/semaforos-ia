"""Saturation flow of the default population, against the usual reference."""
from src.simulation.capacity import measure


def test_saturation_flow_of_cars_is_realistic():
    r = measure(mix={"car": 1.0}, seconds=600)
    assert r["samples"] > 200
    assert 1700 <= r["saturation_flow_veh_h_lane"] <= 2100
    assert 1.0 <= r["start_up_lost_s"] <= 4.5
