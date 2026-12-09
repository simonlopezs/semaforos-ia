"""Baseline controllers, Webster plan and group observations."""
from src.simulation.control import (
    FEATURES, advance, group_observations, signal_groups, stage_lane_flows, webster_greens,
)
from src.simulation.models.signal_controller import ControlMode
from src.simulation.parallel import EnvSpec, build_sim, run_many

BASE = dict(seed=2, config={"traffic_level": 0.8}, randomize_signals=False)


def test_webster_splits_by_flow():
    flows = [[900.0, 300.0], [600.0, 600.0]]
    g = webster_greens(flows, [[0], [1]])
    assert g[0][0] > g[0][1]          # busier stage, longer green
    assert abs(g[1][0] - g[1][1]) < 1e-9
    # A group runs as one: both members get the plan of the busier
    g = webster_greens(flows, [[0, 1]])
    assert g[0] == g[1]


def test_policies_drive_signals_and_trips_flow():
    for control in ("actuated", "max_pressure"):
        sim = build_sim(EnvSpec(**BASE, control=control))
        assert all(c.mode is ControlMode.EXTERNAL for c in sim.city.signal_controllers.values())
        advance(sim, 300)
        m = sim.metrics.window()
        assert m["completed_trips"] > 50, control
        assert sum(c.switches for c in sim.city.signal_controllers.values()) > 0, control


def test_policy_runs_are_deterministic_in_workers():
    spec = EnvSpec(**BASE, control="max_pressure")
    sim = build_sim(spec)
    advance(sim, 120)
    local = sim.metrics.window()
    remote = run_many([spec], 120, processes=1)[0]
    for k in ("completed_trips", "total_delay_s", "total_stops"):
        assert remote[k] == local[k]
    assert len(remote["stage_lane_flows"]) == len(sim.signalised_ids)


def test_stage_flows_and_fixed_greens():
    sim = build_sim(EnvSpec(**BASE))
    advance(sim, 300)
    flows = stage_lane_flows(sim)
    assert any(f > 0 for row in flows for f in row)
    greens = webster_greens(flows, signal_groups(sim))
    sim2 = build_sim(EnvSpec(**BASE, control_options={"greens": greens}))
    ctrl = sim2.city.signal_controllers[sim2.signalised_ids[0]]
    assert ctrl.fixed_green == greens[0]


def test_group_observations_shape_and_delay():
    sim = build_sim(EnvSpec(**BASE, external_control=True, obs="groups"))
    advance(sim, 60)
    obs = group_observations(sim)
    assert len(obs) == len(signal_groups(sim))
    assert all(len(o["features"]) == FEATURES for o in obs)
    assert sum(o["delay_s"] for o in obs) > 0
