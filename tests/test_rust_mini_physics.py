"""core/src/mini_physics.rs vs the numpy loop of mini_physics.PhysSim.run
(docs/nucleo-rust.md stage 3): same reports on random and real (Aguirre) inputs."""
import dataclasses

import numpy as np
import pytest

pytest.importorskip("semaforos_core")
import semaforos_core  # noqa: E402

if not hasattr(semaforos_core, "phys_run"):
    pytest.skip("semaforos_core built without phys_run", allow_module_level=True)

from src.simulation.mini_physics import (  # noqa: E402
    Boundary,
    Lookahead,
    PhysParams,
    PhysSim,
    build_net,
    movement_green_fast,
    phys_state,
)
from src.simulation.parallel import EnvSpec, build_sim  # noqa: E402
from src.simulation.turning import BINS, Topology, TurningMatrix  # noqa: E402

AGUIRRE = "data/cities/la-serena-aguirre-ruta5-v1.json"
SPEC = EnvSpec(seed=5, city=AGUIRRE, config={"traffic_level": 1.0, "max_vehicles": 3000},
               demand="eod", demand_options={"static": True}, start_hour=7.5,
               randomize_signals=False, warmup_s=300.0, engine="rust")
RTOL, ATOL = 1e-9, 1e-9
KEYS = ("stopped_m", "moving_m", "occ_m", "spill_ratio", "queued", "moving_veh")
SCAL = ("exits", "delay_q", "delay_m")


@pytest.fixture(scope="module")
def world():
    from src.simulation.fast_export import export_network
    sim = build_sim(SPEC)
    prev = {"time": sim.core.time, "counters": sim.probe_counters()}
    sim.step(180)
    c = sim.core
    snap = {"time": c.time, "counters": sim.probe_counters(), "intent": sim.lane_intent(BINS),
            "ds": sim.dir_stats(), "sig": c.signal_state(), "plans": c.signal_plans()}
    topo = Topology.from_sim(sim)
    e = export_network(sim._shell)
    p = PhysParams()
    net = build_net(topo, e, p)
    tm = TurningMatrix(topo)
    crossed = (np.asarray(snap["counters"]["crossed"], float)
               - np.asarray(prev["counters"]["crossed"], float)) / 180.0
    st = phys_state(topo, net, p, snap["intent"], snap["ds"], tm.lane_share(), tm.dir_share(),
                    np.full(topo.n_dirs, 0.001), np.full(topo.n_dirs, 0.1), crossed, horizon_s=360.0)
    g = movement_green_fast(net.mv_ctrl, net.mv_grant, snap["sig"], snap["plans"], 360.0, dt=p.dt)
    return topo, net, p, snap, st, g


def _cmp(a, b):
    assert len(a["reports"]) == len(b["reports"])
    for ra, rb in zip(a["reports"], b["reports"]):
        for k in KEYS:
            np.testing.assert_allclose(rb[k], ra[k], rtol=RTOL, atol=ATOL, err_msg=k)
        np.testing.assert_array_equal(rb["spill"], ra["spill"])
        for k in SCAL:
            np.testing.assert_allclose(rb[k], ra[k], rtol=RTOL, atol=ATOL, err_msg=k)
    for k in ("inflow", "allow"):
        if k in a:
            np.testing.assert_allclose(b[k], a[k], rtol=RTOL, atol=ATOL, err_msg=k)


def _run(monkeypatch, backend, sim, st, g, n, **kw):
    monkeypatch.setenv("SEMAFOROS_MINIPHYS", backend)
    return sim.run(st, g, n, **kw)


def test_base_run_real(world, monkeypatch):
    topo, net, p, snap, st, g = world
    sim = PhysSim(net, p)
    a = _run(monkeypatch, "numpy", sim, st, g, 180, record=True)
    b = _run(monkeypatch, "rust", sim, st, g, 180, record=True)
    _cmp(a, b)
    assert np.isfinite(b["reports"][-1]["occ_m"]).all() and b["reports"][-1]["occ_m"].sum() > 0


def test_base_run_random(world, monkeypatch):
    """Random queues, arrivals, flows, greens and sinks on the real network."""
    topo, net, p, snap, st0, g0 = world
    rng = np.random.default_rng(3)
    sim = PhysSim(net, p)
    for _ in range(2):
        st = dataclasses.replace(
            st0, q0=rng.uniform(0, 12, net.n_mv), arr0=rng.uniform(0, 0.5, st0.arr0.shape),
            moving0=rng.uniform(0, 6, net.n_dirs), loose0=rng.uniform(0, 2, net.n_dirs),
            flow0=rng.uniform(0, 0.4, net.n_mv), sink=rng.uniform(0, 0.5, net.n_dirs),
            src=rng.uniform(0, 0.05, net.n_dirs))
        g = rng.uniform(0, 1, g0.shape)
        _cmp(_run(monkeypatch, "numpy", sim, st, g, 90, record=True),
             _run(monkeypatch, "rust", sim, st, g, 90, record=True))


def test_boundary_dense_vs_compact(world, monkeypatch):
    topo, net, p, snap, st, g = world
    sim = PhysSim(net, p)
    rng = np.random.default_rng(4)
    ei = rng.uniform(0, 0.3, (g.shape[0], net.n_dirs))
    al = rng.uniform(0, 1.5, (g.shape[0], net.n_dirs))
    ei[:, ::3] = np.nan
    al[:, ::4] = np.nan
    bnd = Boundary(ei, al)
    a = _run(monkeypatch, "numpy", sim, st, g, 180, boundary=bnd)
    b = _run(monkeypatch, "rust", sim, st, g, 180, boundary=bnd)
    _cmp(a, b)


def test_lookahead_union_real(world, monkeypatch):
    topo, net, p, snap, st, g = world
    sim = PhysSim(net, p)
    monkeypatch.setenv("SEMAFOROS_MINIPHYS", "numpy")
    base = sim.run(st, g, 180, record=True)
    rec = {k: base[k] for k in ("inflow", "allow")}
    deltas = np.arange(5, dtype=float) - 2
    outs = {}
    for be in ("numpy", "rust"):
        monkeypatch.setenv("SEMAFOROS_MINIPHYS", be)
        la = Lookahead(topo, net, p, deltas, 1).build([len(pl[0]) for pl in snap["plans"]])
        outs[be] = la.run(st, snap["sig"], snap["plans"], g, rec, 180)
    _cmp(outs["numpy"], outs["rust"])
    np.testing.assert_array_equal(outs["numpy"]["g"], outs["rust"]["g"])


def test_green_timeline_random(monkeypatch):
    """Rust green_timeline == the numpy loop, with plan changes, pending plans and one-stage nodes."""
    from src.simulation.mini_physics import green_timeline_fast
    rng = np.random.default_rng(7)
    for _ in range(300):
        n = int(rng.integers(1, 6))
        greens = list(rng.uniform(5, 60, n))
        pending = list(rng.uniform(5, 60, n)) if rng.random() < 0.4 else None
        plans = {float(s): list(rng.uniform(5, 60, n)) for s in rng.uniform(0, 500, int(rng.integers(0, 3)))}
        args = (int(rng.integers(0, n)), int(rng.integers(0, 3)), float(rng.uniform(0, 30)), greens, pending,
                float(rng.uniform(2, 4)), float(rng.uniform(0, 3)), float(rng.choice([180.0, 360.0, 540.0])),
                plans or None)
        monkeypatch.setenv("SEMAFOROS_MINIPHYS", "numpy")
        a = green_timeline_fast(*args)
        monkeypatch.setenv("SEMAFOROS_MINIPHYS", "rust")
        b = green_timeline_fast(*args)
        np.testing.assert_allclose(b, a, rtol=1e-12, atol=1e-12)
