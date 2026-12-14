"""src/simulation/turning.py: signal timeline, intention split, mini simulator."""
import numpy as np
import pytest

pytest.importorskip("semaforos_core")

from src.simulation.parallel import EnvSpec, build_sim  # noqa: E402
from src.simulation.turning import (  # noqa: E402
    BINS,
    MiniParams,
    MiniSim,
    Topology,
    TurningMatrix,
    estimate_stock,
    green_timeline,
    state_from_sim,
)

AGUIRRE = "data/cities/la-serena-aguirre-ruta5-v1.json"
SPEC = EnvSpec(seed=3, city=AGUIRRE, config={"traffic_level": 1.0, "max_vehicles": 3000},
               demand="eod", demand_options={"static": True}, start_hour=7.5,
               randomize_signals=False, warmup_s=137.3, engine="rust")


@pytest.fixture(scope="module")
def sim():
    return build_sim(SPEC)


def test_green_timeline_matches_core(sim):
    s = sim.clone()
    st, pl = s.core.signal_state(), s.core.signal_plans()
    H = 240
    plans = {30: {0: [38.0, 22.0], 5: [25.0, 35.0]}}
    tl = [green_timeline(a[0], a[1], a[2], p[0], p[1], p[2], p[3], H,
                         {t: q[c] for t, q in plans.items() if c in q}, lost_s=0, yellow_used_s=0)
          for c, (a, p) in enumerate(zip(st, pl))]
    for t in range(H):
        for c, g in plans.get(t, {}).items():
            s.core.set_plan(c, g)
        s.core.step(0.5)
        for c, (stage, iv, *_) in enumerate(s.core.signal_state()):
            assert (tl[c][t, stage] > 0.5) == (iv == 0)
        s.core.step(0.5)


def test_intention_split(sim):
    topo = Topology.from_sim(sim)
    tm = TurningMatrix(topo)
    intent = sim.lane_intent(BINS)
    est, _ = estimate_stock(topo, intent, tm.lane_share())
    orc, _ = estimate_stock(topo, intent, tm.lane_share(), oracle=True)
    # a lane allowing one movement is certain: estimate == oracle there
    single = {int(topo.lm_mv[k]) for k in range(len(topo.lm_lane))
              if topo.lane_ncand[topo.lm_lane[k]] == 1}
    lanes_of = {}
    for la, m in zip(topo.lm_lane, topo.lm_mv):
        lanes_of.setdefault(int(m), set()).add(int(la))
    certain = [m for m in single if all(topo.lane_ncand[la] == 1 for la in lanes_of[m])]
    # vehicles that are in a lane not allowing their movement (to change lanes) differ
    diff = np.abs(est.sum(axis=(1, 2))[certain] - orc.sum(axis=(1, 2))[certain])
    assert np.median(diff) == 0
    # the split keeps the vehicles of lanes that have movements
    assert est.sum() <= sum(intent["vehicles"])


def test_mini_sim_runs_fast_and_conserves(sim):
    import time
    topo = Topology.from_sim(sim)
    tm = TurningMatrix(topo)
    p = MiniParams(cap=np.full(topo.n_mv, 0.4), src=np.zeros(topo.n_dirs),
                   sink=np.zeros(topo.n_dirs))
    st = state_from_sim(sim, topo, tm, p, horizon_s=180)
    t = time.perf_counter()
    rep = MiniSim(topo, p).run(st, 180, 180)["reports"][0]
    assert time.perf_counter() - t < 2.0
    # no demand, no trips ending: the vehicles stay in the network
    n0 = st.q0.sum() + st.arr0.sum() + st.loose0.sum()
    n1 = rep["queued"].sum() + rep["moving_dir"].sum() + rep["exits"]
    assert n1 == pytest.approx(n0, rel=1e-6)
    assert (rep["occ_m"] >= 0).all()


# --- new physics (src/simulation/mini_physics.py) --------------------------

@pytest.fixture(scope="module")
def phys(sim):
    from src.simulation.fast_export import export_network
    from src.simulation.mini_physics import PhysParams, build_net, phys_state
    topo = Topology.from_sim(sim)
    e = export_network(sim._shell)
    p = PhysParams()
    net = build_net(topo, e, p)
    tm = TurningMatrix(topo)
    st = phys_state(topo, net, p, sim.lane_intent(BINS), sim.dir_stats(), tm.lane_share(), tm.dir_share(),
                    np.full(topo.n_dirs, 0.002), np.full(topo.n_dirs, 0.1), horizon_s=180)
    return topo, e, p, net, st


def test_green_timeline_fast_equals_slow(sim):
    from src.simulation.mini_physics import green_timeline_fast
    rng = np.random.default_rng(1)
    for c, (a, pl) in enumerate(zip(sim.core.signal_state(), sim.core.signal_plans())):
        pa = {int(rng.integers(0, 150)): [float(rng.integers(5, 60)) for _ in pl[0]]}
        slow = green_timeline(a[0], a[1], a[2], pl[0], pl[1], pl[2], pl[3], 300, pa)
        fast = green_timeline_fast(a[0], a[1], a[2], pl[0], pl[1], pl[2], pl[3], 300, pa)
        # the slow one counts in 0.2 s sub-steps; the fast one is continuous
        assert np.abs(slow - fast).max() <= 0.2 + 1e-9
        assert np.abs(slow.sum(0) - fast.sum(0)).max() <= 0.4


def test_priority_pairs_follow_the_core(phys):
    from src.simulation.mini_physics import priority_pairs
    topo, e, *_ = phys
    pr_m, pr_o, bx_m, bx_o = priority_pairs(e)
    pairs = set(zip(pr_m.tolist(), pr_o.tolist()))
    # every priority pair is a conflict at the same node
    assert all(topo.mv_node[m] == topo.mv_node[o] for m, o in list(pairs)[:500])
    # unsignalised nodes with priority streets: the minor street yields to the major one
    M, N = e["movements"], e["nodes"]
    fs = np.asarray(M["from_street"])
    pp, pi = np.asarray(N["priority_ptr"]), np.asarray(N["priority_idx"])
    checked = 0
    for m, o in pairs:
        n = topo.mv_node[m]
        prio = set(pi[pp[n]:pp[n + 1]].tolist())
        if topo.mv_ctrl[m] < 0 and prio and (fs[m] in prio) != (fs[o] in prio):
            assert fs[o] in prio and fs[m] not in prio
            checked += 1
    assert checked > 50


def test_phys_conserves_and_gap_acceptance_slows(phys):
    from dataclasses import replace
    from src.simulation.mini_physics import PhysSim, build_net
    topo, e, p, net, st = phys
    st0 = replace(st, src=np.zeros(topo.n_dirs), sink=np.zeros(topo.n_dirs))
    g = np.ones((180, topo.n_mv))
    rep = PhysSim(net, p).run(st0, g, 180)["reports"][0]
    n0 = st0.q0.sum() + st0.moving0.sum() + st0.loose0.sum()
    n1 = rep["queued"].sum() + rep["moving_veh"].sum() + rep["exits"]
    assert n1 == pytest.approx(n0, rel=1e-6)
    # stronger gap acceptance -> fewer exits, more queued
    strict = build_net(topo, e, replace(p, gap_scale=3.0))
    rep2 = PhysSim(strict, p).run(st0, g, 180)["reports"][0]
    assert rep2["queued"].sum() > rep["queued"].sum()


def test_full_dir_blocks_upstream(phys):
    """A dir at jam storage receives nothing: its upstream movements keep their queue."""
    from dataclasses import replace
    from src.simulation.mini_physics import PhysSim
    topo, e, p, net, st = phys
    d = int(np.argmax(topo.dir_storage * (np.bincount(topo.mv_to, minlength=topo.n_dirs) > 0)))
    ups = np.nonzero(topo.mv_to == d)[0]
    q0 = st.q0.copy()
    q0[ups] = 5.0
    loose = st.loose0.copy()
    loose[d] = topo.dir_storage[d] / p.fp_jam + 50
    s2 = replace(st, q0=q0, loose0=loose, src=np.zeros(topo.n_dirs))
    g = np.ones((20, topo.n_mv))
    p2 = replace(p, loose_tau_frac=1e6)      # the jam does not leave
    out = PhysSim(net, p2).run(s2, g, 20, record=True)
    assert out["inflow"][:, d].sum() == 0.0
    assert out["reports"][0]["queued"][ups].sum() >= 5.0 * len(ups) - 1e-9


def test_lookahead_zero_option_reproduces_base(sim, phys):
    """With boundary inflow / receiving capacity from the base run, the copy
    with delta 0 reproduces the full run on every dir whose downstream node
    is inside the region."""
    from src.simulation.mini_physics import Lookahead, PhysSim, movement_green_fast
    topo, e, p, net, st = phys
    sig, plans = sim.core.signal_state(), sim.core.signal_plans()
    g = movement_green_fast(net.mv_ctrl, net.mv_grant, sig, plans, 180)
    base = PhysSim(net, p).run(st, g, 180, record=True)
    la = Lookahead(topo, net, p, np.array([-5.0, 0.0, 5.0]), hops=1).build([len(x[0]) for x in plans])
    out = la.run(st, sig, plans, g, base, 180)
    rep, b = out["reports"][0], base["reports"][0]["occ_m"]
    zero = (la.copy_opt[la.u_copy_dir] == 1) & ~la.u_ext_dn
    assert np.abs(rep["occ_m"][zero] - b[la.u_dir[zero]]).max() < 1e-6
    # and a longer green changes something somewhere
    plus = la.copy_opt[la.u_copy_dir] == 2
    assert np.abs(rep["occ_m"][plus] - b[la.u_dir[plus]]).max() > 0.1
