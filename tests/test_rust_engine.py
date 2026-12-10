"""EnvSpec(engine="rust") (docs/nucleo-rust.md, etapa 5): el núcleo Rust
detrás de build_sim, worker.py y los controles de control.py."""
import sys
from dataclasses import replace

import pytest

pytest.importorskip("semaforos_core")

from src.simulation import parallel  # noqa: E402
from src.simulation.control import (  # noqa: E402
    FEATURES,
    advance,
    signal_groups,
    stage_lane_flows,
    webster_greens,
)
from src.simulation.parallel import EnvSpec, VecSim, build_sim, run_many  # noqa: E402

AGUIRRE = "data/cities/la-serena-aguirre-ruta5.json"
BASE = EnvSpec(seed=3, city=AGUIRRE, config={"traffic_level": 1.0, "max_vehicles": 3000},
               demand="eod", demand_options={"static": True}, start_hour=7.5,
               randomize_signals=False, warmup_s=60.0, engine="rust")


@pytest.fixture(scope="module")
def python_window_keys():
    sim = build_sim(EnvSpec(city=AGUIRRE, config={"traffic_level": 0.0}))
    sim.step(1.0)
    return set(sim.metrics.window())


def _run(spec: EnvSpec, seconds: float = 120.0):
    sim = build_sim(spec)
    advance(sim, seconds)
    return sim, sim.metrics.window()


@pytest.mark.parametrize("control", ["fixed", "webster", "actuated", "max_pressure"])
def test_each_control_runs(control, python_window_keys):
    spec = BASE
    if control == "webster":
        cal, _ = _run(BASE)
        greens = webster_greens(stage_lane_flows(cal), signal_groups(cal))
        spec = replace(BASE, control_options={"greens": greens})
    elif control != "fixed":
        spec = replace(BASE, control=control)
    sim, w = _run(spec)
    assert sim.time == pytest.approx(180.0, abs=0.05)
    assert set(w) == python_window_keys
    assert w["completed_trips"] > 50
    assert w["tti_total"] >= 1.0
    switches = sum(c.switches for c in sim.city.signal_controllers.values())
    assert switches == sim.core.switches > 0
    if control == "webster":
        k = 0
        iid = sim.signalised_ids[k]
        assert sim.city.signal_controllers[iid].fixed_green == pytest.approx(greens[k])
    if control in ("actuated", "max_pressure"):
        # the policy keeps the core in external mode with its green limits
        assert sim.policy.period > 0
        assert all(c.mode.name == "EXTERNAL" for c in sim.city.signal_controllers.values())


def test_policies_change_the_outcome():
    fixed = _run(BASE)[1]
    act = _run(replace(BASE, control="actuated"))[1]
    mp = _run(replace(BASE, control="max_pressure"))[1]
    assert fixed != act and fixed != mp and act != mp


@pytest.mark.parametrize("control", ["fixed", "actuated", "max_pressure"])
def test_deterministic(control):
    spec = replace(BASE, control=control)
    assert _run(spec)[1] == _run(spec)[1]


def test_movement_demand_shape():
    sim, _ = _run(replace(BASE, control="max_pressure"), 60.0)
    from src.simulation.control import movement_demand, stage_pressures
    demand, leaving = movement_demand(sim, 150.0)
    ids = set(sim.signalised_ids)
    assert demand and set(demand) <= ids
    for iid, moves in demand.items():
        for (sid, turn, to), (q, m, nearest) in moves.items():
            assert sid in sim.city.streets and to in sim.city.streets
            assert turn in ("through", "right", "left", "u_turn")
            assert q + m > 0 and 0.0 <= nearest <= 150.0
        assert len(stage_pressures(sim, iid, demand, leaving)) == \
            len(sim.city.signal_controllers[iid].stages)
    assert all(iid in ids and n > 0 for (iid, _), n in leaving.items())


def test_external_groups_vecsim():
    spec = replace(BASE, external_control=True, obs="groups", warmup_s=30.0)
    with VecSim([spec, replace(spec, seed=4)], processes=2) as vec:
        obs = vec.observe()
        groups, snap = obs[0]
        assert len(groups[0]["features"]) == FEATURES
        assert "completed_trips" in snap
        acts = [[1 % g["n_stages"] for g in groups] for groups, _ in obs]
        out = vec.step(20.0, acts)
        groups2, window = out[0]
        assert len(groups2) == len(groups)
        assert window["completed_trips"] >= 0
        assert any(g["stage"] != 0 for g in groups2)


def test_approach_observation():
    spec = replace(BASE, external_control=True)
    sim, _ = _run(spec, 30.0)
    q = sim.metrics.queues()
    o = sim.observe(sim.signalised_ids[0], q)
    assert o["n_stages"] >= 2 and o["approaches"]
    assert {"queue_vehicles", "approaching", "arrivals", "heading"} <= set(o["approaches"][0])


def test_run_many_rust_two_processes():
    specs = [replace(BASE, control="actuated", seed=s) for s in (1, 2)]
    out = run_many(specs, 60.0, processes=2)
    assert [r["seed"] for r in out] == [1, 2]
    local = _run(specs[0], 60.0)[1]
    assert {k: out[0][k] for k in local} == local
    assert out[0]["switches"] > 0 and out[0]["groups"]
    assert len(out[0]["stage_lane_flows"]) == sum(len(g) for g in out[0]["groups"])


def test_rust_workers_are_cpython(monkeypatch):
    monkeypatch.setattr(parallel, "resolve_python", lambda python=None: "/opt/pypy/bin/pypy3.11")
    with pytest.warns(UserWarning, match="CPython"):
        assert parallel.worker_python([BASE], "pypy") == sys.executable
    assert parallel.worker_python([replace(BASE, engine="python")], "pypy") == "/opt/pypy/bin/pypy3.11"


def test_default_engine_is_python():
    assert EnvSpec().engine == "python"
    with pytest.raises(ValueError, match="engine"):
        build_sim(replace(BASE, engine="cobol"))


def _watch(sim, k, seconds):
    """Intervals of controller k as (stage, interval code, duration) while
    stepping the core in dt steps."""
    out, cur, dur = [], None, 0.0
    for _ in range(round(seconds / sim.dt)):
        sim.core.step(sim.dt)
        stage, iv, _t, *_ = sim.core.signal_state()[k]
        if (stage, iv) != cur:
            if cur is not None:
                out.append((*cur, dur))
            cur, dur = (stage, iv), 0.0
        dur += sim.dt
    return out


def test_set_plan_enters_at_end_of_cycle_and_respects_limits():
    sim = build_sim(BASE)
    k = next(i for i, iid in enumerate(sim.signalised_ids)
             if len(sim.city.signal_controllers[iid].stages) >= 2)
    iid = sim.signalised_ids[k]
    ctrl = sim.city.signal_controllers[iid]
    n = len(ctrl.stages)
    old = list(sim.core.fixed_greens()[k])
    new = [3.0, 90.0] + [20.0] * (n - 2)           # outside 5-60: clamped
    sim.core.step(1.0)
    sim.set_plan(iid, new)
    assert sim.core.fixed_greens()[k] == old       # not yet: the cycle goes on
    sim._sync()
    seq = _watch(sim, k, 2 * (sum(old) + sum(new)) + 4 * n * (ctrl.yellow + ctrl.all_red))
    want = [5.0, 60.0] + [20.0] * (n - 2)
    greens = [(s, d) for s, iv, d in seq if iv == 0]
    # Every green before the first stage-0 green that follows the call is old
    first_new = next(i for i, (s, d) in enumerate(greens) if s == 0 and d == pytest.approx(want[0], abs=0.2))
    assert all(d == pytest.approx(old[s], abs=0.2) for s, d in greens[1:first_new])
    for s, d in greens[first_new:first_new + n]:
        assert d == pytest.approx(want[s], abs=0.2)
    assert sim.core.fixed_greens()[k] == pytest.approx(want)
    # the plan changed only on stage 0, and no interval was skipped or cut
    # (full intervals are seen except the first and last of the window)
    for s, iv, d in seq[1:-1]:
        if iv == 1:
            assert d == pytest.approx(ctrl.yellow, abs=0.2)
        if iv == 2:
            assert d == pytest.approx(ctrl.all_red, abs=0.2)
    order = [(s, iv) for s, iv, _ in seq]
    for (s1, i1), (s2, i2) in zip(order, order[1:]):
        assert (i1, i2) in ((0, 1), (1, 2), (2, 0))
        assert (s2 == s1) if i1 in (0, 1) else (s2 == (s1 + 1) % n)


def test_set_plan_validates_length():
    sim = build_sim(BASE)
    with pytest.raises(ValueError):
        sim.set_plan(sim.signalised_ids[0], [10.0])


def test_pulse_webster_runs_and_changes_plan():
    spec = replace(BASE, control="pulse_webster",
                   control_options={"pulse_s": 60.0, "min_green": 5.0, "max_green": 60.0})
    sim = build_sim(spec)
    advance(sim, 240.0)
    assert len(sim.policy.plans) >= 3
    g = sim.core.fixed_greens()
    assert all(5.0 <= x <= 60.0 for row in g for x in row)
    assert all(c.mode.name == "FIXED" for c in sim.city.signal_controllers.values())
    assert sim.metrics.window()["completed_trips"] > 0
