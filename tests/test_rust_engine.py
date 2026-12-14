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

AGUIRRE = "data/cities/la-serena-aguirre-ruta5-v1.json"
BASE = EnvSpec(seed=3, city=AGUIRRE, config={"traffic_level": 1.0, "max_vehicles": 3000},
               demand="eod", demand_options={"static": True}, start_hour=7.5,
               randomize_signals=False, warmup_s=60.0, engine="rust")


# window() keys only the Rust core has (demand is never dropped)
RUST_ONLY_KEYS = {"tti_total_open", "tti_mean_open", "virtual_backlog", "requests", "requests_served", "requests_unroutable",
                  "aborted_offmap", "aborted_real_s", "aborted_opt_s", "tti_completed"}   # abort bookkeeping (A1)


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
    assert set(w) - python_window_keys <= RUST_ONLY_KEYS   # demand bookkeeping
    assert python_window_keys <= set(w)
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


# --- turning matrix and parallel scenarios (core/src/probe.rs) -------------

def _snapshot(sim):
    st = sim.core.state()
    return (sim.core.time, sim.core.snapshot(), st["serial"], st["pos"], st["speed"],
            sim.probe_counters(), sim.dir_stats())


def test_clone_is_deterministic_and_independent():
    sim = build_sim(BASE)
    t0, n0 = sim.time, sim.core.n_vehicles
    a, b = sim.clone(), sim.clone()
    assert a.core is not sim.core and a.city is sim.city
    a.core.set_plan(0, [35.0, 25.0])
    b.core.set_plan(0, [35.0, 25.0])
    advance(a, 120.0)
    advance(b, 120.0)
    assert _snapshot(a) == _snapshot(b)
    # the original did not move
    assert sim.time == t0 and sim.core.n_vehicles == n0
    # stepping the original reproduces the clones (same RNG state copied)
    sim.core.set_plan(0, [35.0, 25.0])
    advance(sim, 120.0)
    assert _snapshot(sim) == _snapshot(a)


def test_reseed_changes_only_the_future():
    sim = build_sim(BASE)
    a, b = sim.clone(), sim.clone()
    b.reseed(12345)
    assert b.core.state() == a.core.state()
    advance(a, 120.0)
    advance(b, 120.0)
    assert a.core.total_delay_s != b.core.total_delay_s


def test_measurements_are_read_only():
    sim = build_sim(BASE)
    quiet, busy = sim.clone(), sim.clone()
    advance(quiet, 60.0)
    for _ in range(12):
        busy.lane_intent()
        busy.dir_stats()
        busy.probe_counters()
        busy.core.signal_plans()
        advance(busy, 5.0)
    assert _snapshot(quiet) == _snapshot(busy)


def test_probe_counts_are_consistent():
    import numpy as np
    from src.simulation.fast_export import export_network
    sim = build_sim(BASE)
    advance(sim, 120.0)
    p = sim.probe_counters()
    e = export_network(sim._shell)
    mv_from = np.array(e["movements"]["from_dir"])
    crossed = np.array(p["crossed"])
    # every box entry counted once per movement and once per lane of origin
    assert crossed.sum() == sum(p["crossed_lane_n"]) > 0
    by_mv = np.zeros_like(crossed)
    np.add.at(by_mv, np.array(p["crossed_lane_mv"]), np.array(p["crossed_lane_n"]))
    assert (by_mv == crossed).all()
    lane_dir = np.array(e["lanes"]["dir"])
    assert (lane_dir[np.array(p["crossed_lane_lane"])] == mv_from[np.array(p["crossed_lane_mv"])]).all()
    # per approach it is metrics' arrivals count
    arrivals = np.array(sim.core.approach_stats()["arrivals"])
    assert (np.bincount(mv_from, crossed, minlength=len(arrivals)) == arrivals).all()
    # chosen at entry ≤ entered + spawned, per approach
    chosen = np.bincount(mv_from, np.array(p["chosen"]), minlength=len(arrivals))
    assert (chosen <= np.array(p["entered"]) + np.array(p["spawned"])).all()
    # the queue snapshot and the dir totals see the same vehicles
    li, ds = sim.lane_intent(), sim.dir_stats()
    n_dirs = np.array(ds["n_stopped"]) + np.array(ds["n_moving"])
    assert sum(li["vehicles"]) == n_dirs.sum() <= sim.core.n_vehicles
    occ = np.array(ds["occ_stopped_m"]) + np.array(ds["occ_moving_m"])
    assert abs(sum(li["metres"]) - occ.sum()) < 1e-6 * max(1.0, occ.sum())
    assert (np.array(ds["queue_m"]) <= np.array(ds["length"]) + 1e-9).all()
    assert all(m >= -1 for m in li["movement"])


# --- demand is never dropped (docs/nucleo-rust.md) ---------------------------

def _plan_spec(seed, greens, traffic):
    return replace(BASE, seed=seed, warmup_s=300.0, config={"traffic_level": traffic, "max_vehicles": 3000},
                   control="fixed", control_options={"greens": greens})


def test_blocking_entries_does_not_look_good():
    """Starving the access of three busy entries (minimum green for their
    stage) used to improve TTI B by serving less demand; the waiting of the
    requests that never got in now counts, so it gets worse."""
    base = [[30.0, 30.0]] * 52
    plug = [list(g) for g in base]
    plug[49], plug[46], plug[2] = [57.0, 3.0], [3.0, 57.0], [3.0, 57.0]
    specs = [_plan_spec(s, p, 1.0) for s in (1, 2) for p in (base, plug)]
    r = run_many(specs, 600.0, processes=4)
    for k in (0, 2):
        ok, blocked = r[k], r[k + 1]
        assert blocked["tti_total_open"] > ok["tti_total_open"]
        assert blocked["completed_trips"] < ok["completed_trips"]
        assert blocked["virtual_backlog"] > 0


def test_demand_is_conserved_and_never_rejected():
    sim = build_sim(_plan_spec(1, [[30.0, 30.0]] * 52, 1.5))
    advance(sim, 600.0)
    m = sim.core.snapshot()
    assert sim.core.rejected_demand == 0
    assert m["virtual_backlog"] > 0                       # the cap of 50 was exceeded
    # requests = served + unroutable + waiting (physical + virtual)
    assert m["requests"] == m["requests_served"] + m["requests_unroutable"] + m["entry_backlog"]
    # vehicles that entered = trips done + aborted + in the network
    # (the pre-spawned ones did not come through a request)
    prespawned = sim.core.total_spawned - m["requests_served"]
    assert prespawned + m["requests_served"] == m["completed_trips"] + m["aborted_trips"] + m["vehicles"]
    # the pending wait of the virtual requests is in the unfinished TTI
    assert sim.core.entry_wait_pending_s > 0


def test_no_overflow_is_unchanged():
    """Below the cap nothing differs: virtual backlog 0, wait unchanged."""
    sim = build_sim(_plan_spec(1, [[30.0, 30.0]] * 52, 0.3))
    advance(sim, 300.0)
    m = sim.core.snapshot()
    assert m["virtual_backlog"] == 0 and sim.core.rejected_demand == 0
