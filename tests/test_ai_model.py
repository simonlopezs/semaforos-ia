"""TrafficNet on synthetic graphs of different shapes (docs/arquitectura-red.md)."""
import pytest
import torch

from src.ai.graph import batch_graphs, permute_graph, synthetic_graph
from src.ai.model import (
    TrafficNet, apply_options, count_parameters, get_flat, select_options, set_flat,
)
from src.ai.params import AIParams, refs
from src.ai.predictor import PersistencePredictor, PredictorEnsemble, consequence_features

torch.set_num_threads(2)

SHAPES = [
    ([4], [2]),                          # one 4-arm node, 2 stages
    ([3, 4, 5], [2, 3, 4]),              # 3, 4 and 5 arms
    ([4, 3, 4, 5, 4, 3], [2, 2, 3, 4, 0, 2]),   # with an unsignalised node
]


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    return TrafficNet(AIParams()).eval()


def test_parameter_count_reported(net):
    n = count_parameters(net)
    print(f"\nTrafficNet parameters (initial config): {n}")
    assert 10_000 < n < 2_000_000
    assert get_flat(net).numel() == n


@pytest.mark.parametrize("arms,stages", SHAPES)
def test_output_shapes(net, arms, stages):
    p = net.params
    g = synthetic_graph(arms, stages, p.obs, seed=1)
    g.validate(p.obs)
    out = net(g)
    assert out.logits.shape == (sum(stages), p.env.n_options)
    assert out.value.shape == (1,)
    assert out.memory.shape == (len(arms), p.arch.hidden)
    assert torch.isfinite(out.logits).all() and torch.isfinite(out.value).all()


def test_same_model_any_size(net):
    """The same weights run on graphs of 1 to 12 nodes."""
    for n in (1, 2, 5, 12):
        arms = [3 + (i % 3) for i in range(n)]
        stages = [2 + (i % 3) for i in range(n)]
        out = net(synthetic_graph(arms, stages, net.params.obs, seed=n))
        assert out.logits.shape[0] == sum(stages)


def test_renumbering_equivariance(net):
    g = synthetic_graph([3, 4, 5, 4], [2, 3, 4, 2], net.params.obs, seed=3,
                        links=[(0, 1), (1, 2), (2, 3), (3, 1)])
    gen = torch.Generator().manual_seed(5)
    pn = torch.randperm(g.n_nodes, generator=gen)
    pe = torch.randperm(g.edge_x.shape[0], generator=gen)
    pm = torch.randperm(g.mov_x.shape[0], generator=gen)
    pg = torch.randperm(g.n_greens, generator=gen)
    gp = permute_graph(g, pn, pe, pm, pg)
    gp.validate(net.params.obs)
    mem0 = torch.randn(g.n_nodes, net.params.arch.hidden, generator=gen)
    a = net(g, memory=mem0)
    b = net(gp, memory=mem0[pn])
    torch.testing.assert_close(b.logits, a.logits[pg], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(b.memory, a.memory[pn], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(b.value, a.value, atol=1e-5, rtol=1e-4)


def test_messages_reach_neighbours(net):
    """A queue at node 0 changes the decision at node 2 (two hops) with 3 rounds."""
    g = synthetic_graph([4, 4, 4], [2, 2, 2], net.params.obs, seed=2)
    h = synthetic_graph([4, 4, 4], [2, 2, 2], net.params.obs, seed=2)
    h.mov_x[h.mov_node == 0, 0] += 300.0   # stopped_m at node 0
    a, b = net(g), net(h)
    far = g.green_node == 2
    assert not torch.allclose(a.logits[far], b.logits[far])


def test_batch_equals_separate(net):
    g1 = synthetic_graph([3, 4], [2, 3], net.params.obs, seed=1)
    g2 = synthetic_graph([5, 4, 3], [4, 2, 2], net.params.obs, seed=2)
    b = net(batch_graphs([g1, g2]))
    o1, o2 = net(g1), net(g2)
    assert b.value.shape == (2,)
    torch.testing.assert_close(b.logits, torch.cat([o1.logits, o2.logits]), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(b.value, torch.cat([o1.value, o2.value]), atol=1e-5, rtol=1e-4)


def test_memory_carries_between_pulses(net):
    g = synthetic_graph([4, 4], [2, 2], net.params.obs, seed=4)
    o1 = net(g)
    o2 = net(g, memory=o1.memory)
    assert not torch.allclose(o1.logits, o2.logits)


def test_consequences_input(net):
    p = net.params
    g = synthetic_graph([3, 4, 5], [2, 3, 4], p.obs, seed=1)
    pred = PredictorEnsemble([PersistencePredictor(p, 1.0), PersistencePredictor(p, 1.5)])
    c = consequence_features(pred, g, p)
    assert c.shape == (g.n_greens, p.env.n_options, p.arch.consequence_k)
    # more green -> fewer stopped metres; the copies disagree -> uncertainty > 0
    assert (c[:, -1, 0] <= c[:, 0, 0]).all()
    assert (c[:, -1, 2] > 0).any()
    assert not torch.allclose(net(g).logits, net(g, consequences=c).logits)
    with pytest.raises(ValueError):
        net(g, consequences=torch.zeros(g.n_greens, 3, 1))


def test_predictor_respects_green_limits():
    p = AIParams()
    g = synthetic_graph([4], [2], p.obs, seed=0)
    nxt = PersistencePredictor(p).predict(g, torch.tensor([100.0, -100.0]))
    col = list(p.obs.green).index("green_s")
    assert nxt.green_x[:, col].tolist() == [p.env.max_green_s, p.env.min_green_s]


def test_actions_and_limits():
    env = AIParams().env
    logits = torch.zeros(4, env.n_options)
    logits[:, -1] = 5.0          # +A2 everywhere
    idx = select_options(logits, "argmax")
    greens = torch.tensor([5.0, 30.0, 58.0, 60.0])
    assert apply_options(greens, idx, env).tolist() == [10.0, 35.0, 60.0, 60.0]
    logits[:, :] = 0.0
    logits[:, 0] = 5.0           # -A2 everywhere
    assert apply_options(greens, select_options(logits), env).tolist() == [5.0, 25.0, 53.0, 55.0]
    g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    z = torch.randn(4, env.n_options)
    assert torch.equal(select_options(z, "sample", g1), select_options(z, "sample", g2))


def test_option_range_is_configurable():
    p = AIParams.from_dict({"env": {"max_delta_s": 3}, "arch": {"hidden": 16}})
    net = TrafficNet(p)
    out = net(synthetic_graph([4, 3], [2, 2], p.obs))
    assert out.logits.shape[1] == 7


def test_flat_roundtrip(net):
    v = get_flat(net)
    other = TrafficNet(net.params)
    set_flat(other, v)
    g = synthetic_graph([4, 3], [2, 3], net.params.obs)
    torch.testing.assert_close(other(g).logits, net(g).logits)


def test_params_cover_living_list():
    r = refs()
    for a in ("A1", "A2", "A3", "A6", "A8", "A9", "A10", "A11", "A12", "A13", "A14", "A16", "A20"):
        assert a in r, a
    p = AIParams.from_dict(AIParams().to_dict())
    assert p == AIParams()
    with pytest.raises(KeyError):
        AIParams.from_dict({"arch": {"nope": 1}})
