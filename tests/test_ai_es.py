"""OpenAI-ES trainer (src/ai/es.py) on toy problems."""
import numpy as np
import torch

from src.ai.es import ESTrainer, EpisodeSpec, centered_ranks, summary
from src.ai.params import AIParams
from src.ai.toy import green_toy, green_toy_init, quadratic, quadratic_target, toy_params

torch.set_num_threads(2)


def es_params(**kw) -> AIParams:
    p = AIParams()
    p.es.population, p.es.sigma, p.es.lr, p.es.processes = 20, 0.1, 0.1, 1
    p.es.weight_decay, p.es.checkpoint_every = 0.0, 2
    for k, v in kw.items():
        setattr(p.es, k, v)
    return p


def test_centered_ranks():
    r = centered_ranks(np.array([3.0, -1.0, 10.0, 0.0]))
    np.testing.assert_allclose(r, [1 / 6, -0.5, 0.5, -1 / 6])


def test_centered_ranks_ties_share_average_rank():
    r = centered_ranks(np.array([1.0, 5.0, 1.0, 1.0, 9.0]))
    assert r[0] == r[2] == r[3]
    np.testing.assert_allclose(r, [-0.25, 0.25, -0.25, -0.25, 0.5])
    assert abs(r.sum()) < 1e-12


def test_quadratic_improves_monotonically_on_average():
    dim = 10
    tr = ESTrainer(quadratic, np.zeros(dim), es_params())
    log = tr.train(60)
    blocks = summary(log, 10)
    assert all(b2 > b1 for b1, b2 in zip(blocks, blocks[1:])), blocks
    start = quadratic(np.zeros(dim), None)
    end = quadratic(tr.theta, None)
    assert end > 0.2 * start   # loss at least 5x smaller
    assert np.linalg.norm(tr.theta - quadratic_target(dim)) < 0.5 * np.linalg.norm(quadratic_target(dim))


def test_common_seeds_per_generation():
    tr = ESTrainer(quadratic, np.zeros(4), es_params(episodes_per_eval=3, policy_mode="sample"))
    a, b = tr.episodes(5, 0), tr.episodes(5, 7)
    assert [s.seed for s in a] == [s.seed for s in b]
    assert [s.seed for s in a] != [s.seed for s in tr.episodes(6, 0)]
    assert a[0].policy_seed != b[0].policy_seed
    assert a[0].policy_mode == "sample"
    tr2 = ESTrainer(quadratic, np.zeros(4), es_params(common_seeds=False))
    assert tr2.episodes(5, 0)[0].seed != tr2.episodes(5, 1)[0].seed


def test_curriculum_in_episode_spec():
    p = es_params()
    p.world.curriculum_generations = 10
    tr = ESTrainer(quadratic, np.zeros(2), p)
    assert tr.episodes(0)[0].curriculum == 0.0
    assert tr.episodes(5)[0].curriculum == 0.5
    assert tr.episodes(20)[0].curriculum == 1.0


def test_parallel_processes_give_same_result():
    p1, p2 = es_params(population=8), es_params(population=8, processes=2)
    a = ESTrainer(quadratic, np.zeros(6), p1)
    a.train(2)
    b = ESTrainer(quadratic, np.zeros(6), p2)
    b.train(2)
    np.testing.assert_allclose(a.theta, b.theta)


def test_checkpoint_and_resume(tmp_path):
    full = ESTrainer(quadratic, np.zeros(5), es_params(population=8))
    full.train(6)
    part = ESTrainer(quadratic, np.zeros(5), es_params(population=8), out_dir=tmp_path)
    part.train(4)
    res = ESTrainer.resume(tmp_path, quadratic)
    assert res.generation == 4
    res.train(2)
    np.testing.assert_allclose(res.theta, full.theta)
    assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 6
    assert (tmp_path / "theta.npy").exists()


def test_green_toy_with_traffic_net_improves():
    """The whole loop: TrafficNet -> greens -> fitness, trained by ES."""
    p = toy_params()
    p.es.population, p.es.sigma, p.es.lr = 16, 0.1, 0.05
    p.es.processes, p.es.episodes_per_eval, p.es.weight_decay = 1, 2, 0.0
    theta0 = green_toy_init()
    tr = ESTrainer(green_toy, theta0, p)
    tr.train(30)

    def score(theta):
        return np.mean([green_toy(theta, EpisodeSpec(seed=s, generation=0, curriculum=0.0))
                        for s in range(1000, 1006)])
    before, after = score(theta0), score(tr.theta)
    assert after > before + 0.3 * abs(before), (before, after)


def test_masked_es_moves_only_active_parameters():
    dim = 10
    mask = np.zeros(dim, bool)
    mask[3:7] = True
    theta0 = np.arange(dim, dtype=float)
    tr = ESTrainer(quadratic, theta0, es_params(weight_decay=0.01), mask=mask)
    tr.train(5)
    np.testing.assert_array_equal(tr.theta[~mask], theta0[~mask])
    assert np.any(tr.theta[mask] != theta0[mask])
    assert tr.opt.m.size == 4


def test_trainable_mask_head_excludes_encoder_and_critic():
    from src.ai.model import TrafficNet, trainable_mask
    net = TrafficNet(AIParams())
    assert trainable_mask(net, "all") is None
    m = trainable_mask(net, "head")
    sizes = {n: p.numel() for n, p in net.named_parameters()}
    want = sum(v for n, v in sizes.items() if n.startswith(("ctx.", "scorer.", "option_emb.", "option_bias")))
    assert m.sum() == want and 0 < want < sum(sizes.values())
    off = 0
    for n, k in sizes.items():
        if n.startswith(("critic.", "mov_enc.", "node_enc.", "rounds.", "memory.", "green_enc.")):
            assert not m[off:off + k].any(), n
        off += k
