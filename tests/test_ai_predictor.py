"""src/ai/predictor.py: GreyBoxEnsemble (mini physics + residual copies)."""
import numpy as np
import pytest
import torch

pytest.importorskip("semaforos_core")

from src.ai.params import AIParams  # noqa: E402
from src.ai.predictor import (  # noqa: E402
    PHYS_FEATURES,
    STATE_FEATURES,
    STATIC_FEATURES,
    DirFeatures,
    GreyBoxEnsemble,
    ResidualMLP,
    consequence_features,
    dir_kinds,
)
from src.simulation.parallel import EnvSpec, build_sim  # noqa: E402
from src.simulation.turning import BINS, Topology, TurningMatrix  # noqa: E402

AGUIRRE = "data/cities/la-serena-aguirre-ruta5-v1.json"
SPEC = EnvSpec(seed=5, city=AGUIRRE, config={"traffic_level": 1.0, "max_vehicles": 3000},
               demand="eod", demand_options={"static": True}, start_hour=7.5,
               randomize_signals=False, warmup_s=300.0, engine="rust")
N_IN = len(STATIC_FEATURES) + len(STATE_FEATURES) + len(PHYS_FEATURES)


def snapshot(sim):
    c = sim.core
    return {"time": c.time, "counters": sim.probe_counters(), "intent": sim.lane_intent(BINS),
            "ds": sim.dir_stats(), "sig": c.signal_state(), "plans": c.signal_plans()}


@pytest.fixture(scope="module")
def setup():
    from src.simulation.fast_export import export_network
    from src.simulation.mini_physics import PhysParams, build_net
    torch.manual_seed(0)
    sim = build_sim(SPEC)
    prev = snapshot(sim)
    sim.step(180)
    snap = snapshot(sim)
    topo = Topology.from_sim(sim)
    e = export_network(sim._shell)
    p = PhysParams()
    net = build_net(topo, e, p)
    members = {h: [ResidualMLP(N_IN, 16, 2) for _ in range(3)] for h in (1, 2)}
    gb = GreyBoxEnsemble(topo, net, p, dir_kinds(topo, e), members)
    tm = TurningMatrix(topo)
    gb.bind(snap, prev, tm.lane_share(), tm.dir_share(), np.full(topo.n_dirs, 0.001),
            np.full(topo.n_dirs, 0.1), horizon=2)
    return topo, e, gb, snap


def obs_for(topo, e, snap):
    """GraphObs in the order GreyBoxEnsemble.predict assumes (edges = dirs,
    greens = controller stages)."""
    from src.ai.graph import GraphObs, empty_features
    ob = AIParams().obs
    n_nodes = len(e["nodes"]["x"])
    plans = snap["plans"]
    gn, gx, sg, sm = [], [], [], []
    for c, pl in enumerate(plans):
        for j, g in enumerate(pl[0]):
            gi = len(gn)
            gn.append(int(topo.ctrl_node[c]))
            gx.append([g, j / max(1, len(pl[0]) - 1), pl[2] + pl[3], g / sum(pl[0])])
            for m in np.nonzero((topo.mv_ctrl == c) & ((topo.mv_grant >> j) & 1 == 1))[0]:
                sg.append(gi)
                sm.append(int(m))
    mov_x = torch.rand(topo.n_mv, len(ob.movement)) * 50
    L = torch.long
    return GraphObs(mov_x=mov_x, mov_node=torch.tensor(topo.mv_node, dtype=L),
                    mov_in_edge=torch.tensor(topo.mv_from, dtype=L),
                    mov_out_edge=torch.tensor(topo.mv_to, dtype=L),
                    mov_turn=torch.full((topo.n_mv,), 0.5), node_x=torch.zeros(n_nodes, len(ob.node)),
                    edge_src=torch.tensor(topo.dir_entry, dtype=L), edge_dst=torch.tensor(topo.dir_exit, dtype=L),
                    edge_x=torch.zeros(topo.n_dirs, len(ob.edge)),
                    green_node=torch.tensor(gn, dtype=L), green_x=torch.tensor(gx, dtype=torch.float32),
                    serve_green=torch.tensor(sg, dtype=L), serve_mov=torch.tensor(sm, dtype=L),
                    feature_names=empty_features(ob))


def test_dir_kinds_cover_signals(setup):
    topo, e, gb, _ = setup
    k = dir_kinds(topo, e)
    assert k.shape == (topo.n_dirs,)
    sig = np.isin(topo.dir_exit, topo.ctrl_node)
    assert (k[sig] == 0).all() and (k[~sig] != 0).all()


def test_features_shape_and_finite(setup):
    topo, e, gb, _ = setup
    assert gb.ctx["state_feat"].shape[0] == topo.n_dirs
    assert gb.feat.static.shape[1] + gb.ctx["state_feat"].shape[1] + len(PHYS_FEATURES) == N_IN
    assert np.isfinite(gb.ctx["state_feat"]).all()


def test_predict_dirs_and_spread(setup):
    topo, e, gb, _ = setup
    a = gb.predict_dirs(None, 1)
    b = gb.predict_dirs(None, 2)
    for out in (a, b):
        assert out["occ_m"].shape == (topo.n_dirs,)
        assert (out["occ_m"] >= 0).all() and np.isfinite(out["occ_m"]).all()
    # untrained random copies disagree: positive spread on dirs with storage
    assert a["occ_std"][gb.feat.valid].mean() > 0
    # no storage: physics passes through untouched
    inv = ~gb.feat.valid
    assert np.allclose(a["occ_m"][inv], a["physics"]["occ_m"][inv])


def test_consequence_tensor_matches_interface(setup):
    topo, e, gb, snap = setup
    p = AIParams()
    c = consequence_features(gb, None, p)
    G = sum(len(pl[0]) for pl in snap["plans"])
    assert c.shape == (G, p.env.n_options, p.arch.consequence_k)
    assert torch.isfinite(c).all()
    mid = p.env.max_delta_s
    # delta 0 is the reference: no change in stopped metres or occupancy
    assert torch.allclose(c[:, mid, :2], torch.zeros(G, 2), atol=1e-5)
    # some green's ±5 s moves something
    assert c[:, :, 0].abs().max() > 0


def test_predict_interface(setup):
    topo, e, gb, snap = setup
    obs = obs_for(topo, e, snap)
    G = obs.n_greens
    a = torch.zeros(G)
    a[0] = 5.0
    nxt = gb.predict(obs, a)
    names = list(AIParams().obs.movement)
    assert nxt.mov_x.shape == obs.mov_x.shape
    assert torch.isfinite(nxt.mov_x).all()
    assert nxt.green_x[0, 0] == pytest.approx(min(obs.green_x[0, 0].item() + 5.0, 60.0))
    # metres per dir are those of predict_dirs, split over its movements
    i = names.index("stopped_m")
    pred = gb.predict_dirs(gb._green_changes(a), 1)
    per_dir = np.bincount(topo.mv_from, nxt.mov_x[:, i].numpy(), minlength=topo.n_dirs)
    has_mv = np.bincount(topo.mv_from, minlength=topo.n_dirs) > 0
    assert np.allclose(per_dir[has_mv], pred["stopped_m"][has_mv], rtol=1e-4, atol=1e-3)
