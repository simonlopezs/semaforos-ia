"""Stage E3 (src/ai/e3.py): local merit, advantages, masking, groups and the
learner update. The last test runs a tiny episode with branches on Aguirre."""
import numpy as np
import pytest
import torch

from src.ai import e3 as E3
from src.ai.graph import synthetic_graph
from src.ai.model import TrafficNet, get_flat
from src.ai.params import AIParams

torch.set_num_threads(2)


# --- merit and advantage -------------------------------------------------------

def test_local_merit_is_alt_minus_base_on_region():
    d_base = np.array([[1.0, 10.0, 100.0], [2.0, 20.0, 200.0]])
    d_alt = np.array([[3.0, 10.0, 999.0], [2.0, 25.0, 999.0]])
    m = E3.local_merit(d_base, d_alt, np.array([0, 1]))
    assert np.allclose(m, [2.0, 5.0])            # dir 2 is outside the region


def test_pair_advantages_sign_scale_clip():
    a, b = E3.pair_advantages(np.array([200.0, -100.0, 0.0, 5000.0]), scale=100.0, clip=3.0)
    # Delta = D(b) - D(a) > 0: b gave more local delay, so a was better -> positive advantage for a
    assert np.allclose(a, [1.0, -0.5, 0.0, 3.0])
    assert np.allclose(b, -a)


def test_b_weights_policy_is_one_uniform_is_importance_ratio():
    lp = torch.log(torch.tensor([0.5, 0.01, 0.2]))
    assert torch.equal(E3.b_weights(lp, "policy", 11, 3.0), torch.ones(3))
    assert torch.allclose(E3.b_weights(lp, "uniform", 11, 3.0), torch.tensor([3.0, 0.11, 2.2]))


def test_branch_candidates_masks_same_effective_and_single_stage():
    green_ctrl = np.array([0, 1, 2, 3, 3])
    multi = np.array([True, False, True, True])
    eff_a = np.array([30.0, 20.0, 40.0, 60.0, 10.0])
    eff_b = np.array([35.0, 25.0, 40.0, 60.0, 15.0])   # g1 single-stage; g2 same option; g3 clipped at 60
    m = E3.branch_candidates(eff_a, eff_b, green_ctrl, multi)
    assert m.tolist() == [True, False, False, False, True]


def _line_regions(n: int) -> E3.Regions:
    """n controllers on a line, 1 hop apart; ring 2 of c = {c-1, c, c+1} as dir ids."""
    hops = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    r2 = [set(range(max(0, c - 1), min(n, c + 2))) for c in range(n)]
    r1 = [np.array([c]) for c in range(n)]
    return E3.Regions(r1, r1, r2, hops)


def test_groups_far_apart_one_green_per_node():
    n = 30
    reg = _line_regions(n)
    green_ctrl = np.repeat(np.arange(n), 2)            # 2 greens per node
    cand = np.ones(2 * n, bool)
    cand[[10, 11]] = False                              # node 5 has nothing to branch
    groups = E3.make_groups(cand, green_ctrl, reg, n_groups=4, min_hops=5, rng=np.random.default_rng(0))
    assert len(groups) == 4
    seen = []
    for grp in groups:
        nodes = [int(green_ctrl[g]) for g in grp]
        assert len(set(nodes)) == len(nodes)           # one green per node
        for i in nodes:
            for j in nodes:
                if i != j:
                    assert reg.hops[i, j] >= 5 and not (reg.ring2[i] & reg.ring2[j])
        assert all(cand[g] for g in grp)
        seen += nodes
    assert len(seen) == len(set(seen))                 # a node at most once per pulse
    assert 5 not in seen


# --- learner -------------------------------------------------------------------

def _small_params(**e3) -> AIParams:
    p = AIParams()
    p.arch.hidden, p.arch.green_hidden, p.arch.rounds = 16, 8, 1
    p.e3.critic_hidden, p.e3.epochs, p.e3.critic_epochs = 8, 3, 2
    for k, v in e3.items():
        setattr(p.e3, k, v)
    return p


def _fake_episode(p: AIParams, net: TrafficNet, seed: int = 0, delta: float = 300.0) -> dict:
    obs = synthetic_graph([4, 4, 3], [2, 3, 2], p.obs, seed=seed)
    mem = net.initial_memory(obs)
    cons = torch.randn(obs.n_greens, p.env.n_options, p.arch.consequence_k, generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        logp = torch.log_softmax(net(obs, mem, cons).logits, -1)
    G = obs.n_greens
    a = torch.full((G,), 7, dtype=torch.long)
    b = torch.full((G,), 3, dtype=torch.long)
    st = {"t": 0, "obs": obs, "memory": mem, "cons": cons, "a": a, "b": b, "logp_old": logp,
          "same_eff": torch.zeros(G, dtype=torch.bool), "green": [0, 2, 5], "delta": [delta] * 3,
          "half1": [delta, delta + 10, delta - 5], "half2": [delta - 3, delta + 8, delta], "n_cand": 3,
          "n_groups": 1, "sims": 0}
    ctrl = [0, 0, 1, 1, 1, 2, 2]
    return {"states": [st], "multi_stage": [True, True, True], "green_ctrl": ctrl}


def test_zero_lr_update_leaves_theta_unchanged():
    p = _small_params(lr=0.0)
    torch.manual_seed(0)
    th0 = get_flat(TrafficNet(p)).numpy().astype(np.float64)
    L = E3.E3Learner(p, th0)
    info = L.update([_fake_episode(p, L.net)])
    assert info["n_pairs"] == 3 and np.isfinite(info["pg"])
    assert np.array_equal(L.theta(), th0)


def test_update_moves_only_the_head_toward_the_better_option():
    p = _small_params(lr=1e-2, kl_coef=0.0, entropy_coef=0.0)
    torch.manual_seed(0)
    th0 = get_flat(TrafficNet(p)).numpy().astype(np.float64)
    L = E3.E3Learner(p, th0)
    ep = _fake_episode(p, L.net, delta=300.0)         # a (option 7) better than b (option 3)
    st = ep["states"][0]
    before = st["logp_old"][[0, 2, 5]]
    L.update([ep])
    with torch.no_grad():
        after = torch.log_softmax(L.net(st["obs"], st["memory"], st["cons"]).logits, -1)[[0, 2, 5]]
    assert (after[:, 7] - before[:, 7]).mean() > 0
    assert (after[:, 3] - before[:, 3]).mean() < 0
    # frozen parts did not move
    off = 0
    th1 = L.theta()
    for n, prm in L.net.named_parameters():
        k = prm.numel()
        if not n.startswith(("ctx.", "scorer.", "option_emb.", "option_bias")):
            assert np.array_equal(th1[off:off + k], th0[off:off + k]), n
        off += k


# --- tiny real episode -----------------------------------------------------------

def test_collect_episode_with_branches_on_aguirre():
    core = pytest.importorskip("semaforos_core")
    if not hasattr(core.Core, "approach_stats"):
        pytest.skip("core without approach_stats")
    p = AIParams()
    p.arch.share_round_weights = True
    p.env.warmup_s, p.env.episode_s = 360.0, 540.0
    p.e3.horizon_pulses, p.e3.merit_seeds, p.e3.decision_pulses, p.e3.groups_per_pulse = 1, 2, 1, 1
    torch.manual_seed(0)
    th = get_flat(TrafficNet(p)).numpy()
    job = {"theta": th, "seed": 2001, "c": 0.0, "params": p.to_dict(), "setup": None,
           "rng_seed": 1, "policy_seed": 2}
    r = E3.collect_episode(job)
    assert len(r["states"]) == 1 and np.isfinite(r["tti_b_open"])
    s = r["states"][0]
    assert s["n_groups"] == 1 and len(s["green"]) >= 1
    assert all(np.isfinite(s["delta"]))
    assert r["branch_sims"] == 2 * 2
    # a branch with the same greens and seed is exactly reproducible (common seeds)
    from src.ai.env import Setup, warm_world
    w = warm_world(2001, 0.0, Setup(), p)
    d1 = E3.run_branch(w.sim, w.greens, 7, 180.0, p.env)
    d2 = E3.run_branch(w.sim, w.greens, 7, 180.0, p.env)
    assert np.array_equal(d1, d2) and d1.sum() > 0


# --- worker results cross the process pool without file descriptors ---------------

def _many_tensors(n: int) -> bytes:
    return E3.pack_episode({"states": [{"x": torch.full((3,), float(i))} for i in range(n)]})


def test_packed_episodes_do_not_exhaust_file_descriptors():
    """Regression (e3-a, 11-12-2026): tensors returned by pool workers travel as one
    fd each; ~1.000 per update broke the pool at the 1024 soft limit. Packed records
    are bytes: 8 results × 300 tensors under a 256-fd limit must arrive intact."""
    import multiprocessing as mp
    import resource
    from concurrent.futures import ProcessPoolExecutor
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, hard))
    try:
        with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as pool:
            res = [E3.unpack_episode(b) for b in pool.map(_many_tensors, [300] * 8)]
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert len(res) == 8 and all(len(r["states"]) == 300 for r in res)
    assert float(res[0]["states"][299]["x"][0]) == 299.0
