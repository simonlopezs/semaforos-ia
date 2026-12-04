"""Multi-lane streets, turn lanes, lane changes and protected left arrows."""
from src.simulation.cities.grid_city import _lane_turns, build_grid_city
from src.simulation.config import SimulationConfig
from src.simulation.enums import TrafficLightState
from src.simulation.models.signal_controller import Interval
from src.simulation.simulator import Simulator

DT = 0.1


def test_lane_turn_layouts():
    assert _lane_turns(1, False) == [frozenset()]
    two = _lane_turns(2, False)
    assert "left" in two[0] and "right" not in two[0]
    assert "right" in two[1] and "left" not in two[1]
    with_left = _lane_turns(1, True)
    assert with_left[0] == frozenset({"left", "u_turn"})
    assert with_left[1] == frozenset({"through", "right"})


def test_street_lane_queries():
    city = build_grid_city(cols=3, rows=3, lanes_per_direction=2, left_turn_lanes=True)
    st = next(iter(city.streets.values()))
    assert st.lanes_in(True) == st.lanes_in(False) == 3
    assert st.width == 3 * 2 * 3.5
    assert st.lanes_for_turn(True, "left") == [0]
    assert st.lanes_for_turn(True, "right") == [2]
    assert st.lanes_for_turn(True, "through") == [1, 2]
    assert st.lanes_for_turn(True, None) == [0, 1, 2]


def test_protected_left_stage_grants_only_arrows():
    city = build_grid_city(cols=3, rows=3, left_turn_lanes=True, protected_left=True)
    ctrl = next(iter(city.signal_controllers.values()))
    assert [s.name for s in ctrl.stages] == ["NS-left", "NS", "EW-left", "EW"]
    sid = next(iter(ctrl.stages[0].movements))[0]
    ctrl.current_stage, ctrl.interval = 0, Interval.GREEN
    assert ctrl.state_for_approach(sid, "left") == TrafficLightState.GREEN
    assert ctrl.state_for_approach(sid, "through") == TrafficLightState.RED
    ctrl.current_stage = 1
    assert ctrl.state_for_approach(sid, "left") == TrafficLightState.RED
    assert ctrl.state_for_approach(sid, "through") == TrafficLightState.GREEN


def _run_checked(sim: Simulator, seconds: float) -> dict[str, int]:
    """Step and check every vehicle entering a box does so from a lane
    that allows its movement, and not against a red."""
    bad_lane = red = 0
    entered: set[str] = set()
    for _ in range(int(seconds / DT)):
        before = {
            v.id: (v.box_intersection_id, v.current_street_id, v.current_lane_index,
                   v.forward, v.yellow_decision)
            for v in sim.city.vehicles.values()
        }
        sim.tick(DT)
        for v in sim.city.vehicles.values():
            b = before.get(v.id)
            if b is None or b[0] is not None or v.box_intersection_id is None:
                continue
            if (v.id, v.box_intersection_id) in entered:
                continue
            entered.add((v.id, v.box_intersection_id))
            st = sim.city.streets[b[1]]
            mv = v.box_movement
            if not st.lane(b[3], b[2]).allows(mv.turn.value):
                bad_lane += 1
            sig = sim._signal_for(mv.intersection_id, st.id, mv.turn.value)
            if sig == TrafficLightState.RED and b[4] is not True:
                red += 1
    return {"bad_lane": bad_lane, "red": red, "entered": len(entered)}


def test_multilane_simulation_is_sound():
    city = build_grid_city(
        cols=4, rows=4, block_size=120,
        lanes_per_direction=2, left_turn_lanes=True, protected_left=True,
    )
    sim = Simulator(city, SimulationConfig(traffic_level=1.0), seed=3)
    checks = _run_checked(sim, 300)
    assert checks["entered"] > 500
    assert checks["bad_lane"] == 0
    assert checks["red"] == 0
    assert sim.lane_changes > 0
    assert sim.completed_trips > 150
    assert sim.aborted_trips <= 5
    assert sim.box_conflicts <= 3


def test_extra_lanes_add_capacity():
    done = {}
    for name, kw in {"1": {}, "2": {"lanes_per_direction": 2}}.items():
        city = build_grid_city(cols=4, rows=4, block_size=120, **kw)
        # Level 1.0: saturated for one lane, not yet pinned to the vehicle cap
        sim = Simulator(city, SimulationConfig(traffic_level=1.0), seed=7)
        sim.step(400)
        done[name] = sim.completed_trips
    assert done["2"] > done["1"] * 1.25


def test_demand_is_queued_not_dropped():
    city = build_grid_city(cols=4, rows=4, block_size=120)
    sim = Simulator(city, SimulationConfig(traffic_level=0.5), seed=1)
    start = sim.total_spawned
    due = sum(sp.spawn_rate for sp in city.spawn_points.values()) * 0.5 * 300 / 60
    sim.step(300)
    entered = sim.total_spawned - start
    # Everything due either entered or is waiting at its entry
    assert entered + sim.entry_backlog >= 0.9 * due
    assert sim.rejected_demand == 0
