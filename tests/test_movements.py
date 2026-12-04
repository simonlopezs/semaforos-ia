"""Conflictos entre movimientos y reglas de preferencia en un cruce de 4 brazos."""
import pytest

from src.simulation.cities.grid_city import build_grid_city
from src.simulation.config import SimulationConfig
from src.simulation.enums import TrafficLightState as S
from src.simulation.movements import (
    TurnType,
    build_movement,
    comes_from_right,
    movements_conflict,
)
from src.simulation.simulator import Simulator


@pytest.fixture(scope="module")
def cross():
    """Interior node I(1,1) of a 2x2 grid and its streets by side N/S/E/W."""
    city = build_grid_city(2, 2, 120)
    node = next(i for i in city.intersections.values() if i.name == "I(1,1)")
    sides = {}
    for sid in node.street_ids:
        st = city.streets[sid]
        other = st.end_intersection_id if st.start_intersection_id == node.id else st.start_intersection_id
        p, c = city.intersections[other].position, node.position
        side = "N" if p.y > c.y else "S" if p.y < c.y else "E" if p.x > c.x else "W"
        sides[side] = st

    def m(a, b):
        return build_movement(node.id, node.position, node.stop_line_distance, sides[a], sides[b])

    return city, node, m


def test_turn_classification(cross):
    _, _, m = cross
    assert m("S", "N").turn is TurnType.THROUGH
    assert m("S", "E").turn is TurnType.RIGHT
    assert m("S", "W").turn is TurnType.LEFT


@pytest.mark.parametrize(
    "a,b,expected",
    [
        (("N", "E"), ("S", "N"), True),   # left vs opposing through
        (("N", "E"), ("S", "E"), True),   # left vs opposing right: same exit
        (("S", "N"), ("E", "W"), True),   # crossing throughs
        (("S", "E"), ("W", "E"), True),   # right turn merges with through
        (("S", "N"), ("N", "S"), False),  # opposing throughs
        (("S", "E"), ("N", "W"), False),  # opposing rights
        (("S", "E"), ("E", "W"), False),  # right turn vs through on the far side
        (("N", "E"), ("S", "W"), False),  # opposing lefts pass each other
        (("S", "N"), ("S", "E"), False),  # same approach never conflicts
    ],
)
def test_conflict_matrix(cross, a, b, expected):
    _, _, m = cross
    assert movements_conflict(m(*a), m(*b)) is expected
    assert movements_conflict(m(*b), m(*a)) is expected


def test_right_hand_side(cross):
    _, _, m = cross
    assert comes_from_right(m("S", "N"), m("E", "W"))      # going north, east is right
    assert not comes_from_right(m("S", "N"), m("W", "E"))


def test_priority_rules(cross):
    city, node, m = cross
    sim = Simulator(city, SimulationConfig(traffic_level=0.0))
    # At a signal, both on green: the left turner yields to opposing through
    assert sim._other_has_priority(m("N", "E"), S.GREEN, m("S", "N"), S.GREEN)
    assert not sim._other_has_priority(m("S", "N"), S.GREEN, m("N", "E"), S.GREEN)
    # Unsignalised, no main road: yield to the one on the right
    assert sim._other_has_priority(m("S", "N"), None, m("E", "W"), None)
    assert not sim._other_has_priority(m("E", "W"), None, m("S", "N"), None)


def test_box_conflicts_are_rare_and_traffic_flows():
    city = build_grid_city(4, 4, 120)
    sim = Simulator(city, SimulationConfig(traffic_level=0.5))
    sim.step(300)
    assert sim.completed_trips > 150
    assert sim.aborted_trips == 0
    # Crossing paths inside one box: only the odd committed-too-late case
    assert sim.box_conflicts <= 3
