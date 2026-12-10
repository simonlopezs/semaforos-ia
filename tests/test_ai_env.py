"""Pulse environment of stage E2 (src/ai/env.py, src/ai/obs.py) on the Aguirre
network with the Rust core. Short episodes (a warm-up and two pulses)."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("semaforos_core")
from src.ai import env as E  # noqa: E402
from src.ai.es import EpisodeSpec  # noqa: E402
from src.ai.model import TrafficNet, get_flat  # noqa: E402
from src.ai.params import AIParams  # noqa: E402
from src.simulation.parallel import build_sim  # noqa: E402

torch.set_num_threads(2)
if not hasattr(__import__("semaforos_core").Core, "dir_stats"):
    pytest.skip("core without dir_stats/lane_intent/clone (use PYTHONPATH=build/core-dev)",
                allow_module_level=True)

SEED = 2001


def short_params() -> AIParams:
    p = AIParams()
    p.env.warmup_s, p.env.episode_s = 360.0, 360.0
    return p


@pytest.fixture(scope="module")
def params():
    return short_params()


def test_observation_matches_schema(params):
    w = E.warm_world(SEED, 0.0, E.Setup(), params)
    obs = w.builder.observe(w.sim, w.greens)
    obs.validate(params.obs)
    assert obs.n_greens == 104 and obs.n_nodes > 52
    assert obs.mov_x.isfinite().all() and obs.edge_x.isfinite().all()
    names = list(params.obs.movement)
    assert obs.mov_x[:, names.index("stopped_m")].sum() > 0          # there is a queue after 360 s
    assert (obs.mov_x[:, names.index("green_s")] > 0).any()
    # every movement's turning share is a share: shares of an approach add up to 1
    inc = torch.zeros(obs.edge_x.shape[0]).index_add_(0, obs.mov_in_edge, obs.mov_turn)
    used = torch.zeros(obs.edge_x.shape[0]).index_add_(0, obs.mov_in_edge, torch.ones_like(obs.mov_turn)) > 0
    assert torch.allclose(inc[used], torch.ones_like(inc[used]), atol=1e-4)
    # each green serves some movement, and the plan of the sim is what the observation says
    assert obs.serve_green.unique().numel() == obs.n_greens
    flat = w.builder.flat_greens([list(g) for g in w.sim.core.fixed_greens()])
    gcol = list(params.obs.green).index("green_s")
    assert np.allclose(obs.green_x[:, gcol].numpy(), flat)


def test_episode_runs_end_to_end(params):
    th = get_flat(TrafficNet(params)).numpy()
    r = E.run_episode(th, seed=SEED, params=params)
    assert np.isfinite(r["fitness"]) and r["fitness"] < 0
    for k in ("tti_b", "tti_a", "pti", "spillback_s", "delay_veh_h", "entry_wait_veh_h"):
        assert k in r
    # as the trainer calls it
    spec = EpisodeSpec(seed=SEED, generation=0, curriculum=0.0,
                       payload={"params": params.to_dict(), "setup": E.Setup().__dict__})
    assert E.evaluate(th, spec) == pytest.approx(r["fitness"])


def test_zero_weights_reproduce_the_fixed_plan(params):
    fixed = E.run_episode(None, seed=SEED, params=params)
    net = TrafficNet(params)
    th0 = np.zeros(get_flat(net).numel())
    # all weights zero except the learnable "0 s" bias (A21): the soft prior alone is the fixed plan
    off = 0
    for n_, p_ in net.named_parameters():
        if n_ == "option_bias":
            break
        off += p_.numel()
    off += params.env.max_delta_s
    th0[off] = 1.0
    assert get_flat(net)[off] == pytest.approx(params.arch.center_bias_init)
    zero = E.run_episode(th0, seed=SEED, params=params)
    keep = E.run_episode(None, seed=SEED, params=params, options=params.env.max_delta_s)
    assert zero["fitness"] == fixed["fitness"] == keep["fitness"]
    assert zero["mean_abs_change_s"] == 0.0
    # a change of greens does change the result (the loop really acts)
    moved = E.run_episode(None, seed=SEED, params=params, options=0)   # -5 s everywhere
    assert moved["fitness"] != fixed["fitness"] and moved["mean_abs_change_s"] > 0


def test_deterministic_and_clone_equals_fresh_build(params):
    th = np.random.default_rng(0).normal(0, 0.05, get_flat(TrafficNet(params)).numel())
    a = E.run_episode(th, seed=SEED, params=params)
    b = E.run_episode(th, seed=SEED, params=params)           # on a clone of the cached warm world
    E._WARM.clear()
    c = E.run_episode(th, seed=SEED, params=params)           # rebuilt from scratch
    assert a["fitness"] == b["fitness"] == c["fitness"]
    s1 = E.run_episode(th, seed=SEED, params=params, policy_mode="sample", policy_seed=3)
    s2 = E.run_episode(th, seed=SEED, params=params, policy_mode="sample", policy_seed=3)
    assert s1["fitness"] == s2["fitness"]


def test_world_none_does_not_change_the_simulator():
    base = E.base_spec(SEED)
    assert base.world is None
    assert E.world_spec(SEED, 0.0).world is None and E.world_spec(SEED, 0.0) == base

    def run(spec):
        sim = build_sim(spec)
        sim.step(120.0)
        return sim.metrics.snapshot()

    ref = run(base)
    assert run(replace(base, world=None)) == ref
    # a world that changes nothing (sigma 0, no motorcycle change) is the same as none
    assert run(replace(base, world={"seed": 1, "od_sigma": 0.0, "moto_factor": 1.0})) == ref
    # a real one changes the demand
    assert run(replace(base, world={"seed": 1, "od_sigma": 0.2, "moto_factor": 1.4})) != ref


def test_randomized_world_reaches_the_simulator(params):
    s0, s1 = E.world_spec(7, 0.0), E.world_spec(7, 1.0)
    assert s1.config != s0.config and s1.world is not None
    a = E.run_episode(None, seed=7, curriculum=0.0, params=params)
    b = E.run_episode(None, seed=7, curriculum=1.0, params=params)
    assert a["fitness"] != b["fitness"]


def test_cma_plan_file_matches_the_network():
    p = Path("results/cmaes-fixed-plan-aguirre-rust.json")
    if not p.exists():
        pytest.skip("no CMA-ES plan yet")
    d = json.loads(p.read_text())
    sim = build_sim(E.base_spec(1))
    # node ids are random per process; the order (by position) is what matches
    plan = E.plan_from_json(d)
    assert [len(g) for g in plan] == [len(c) for c in sim.core.fixed_greens()]


def test_objective_is_tti_b_open_and_reports_the_rest(params):
    r = E.run_episode(None, seed=SEED, curriculum=0.0, params=params)
    assert r["fitness"] == pytest.approx(-r["tti_b_open"])
    for k in ("tti_a_open", "pti", "completed_trips", "virtual_backlog", "entry_backlog", "spillback_s"):
        assert k in r
    p2 = AIParams.from_dict({"env": {"objective": "delay", "warmup_s": 360.0, "episode_s": 360.0}})
    r2 = E.run_episode(None, seed=SEED, curriculum=0.0, params=p2)
    assert r2["fitness"] == pytest.approx(-r2["delay_veh_h"])


def test_predictor_hooked_to_the_decider():
    """predictor.use feeds consequences (2 pulses ahead) to the network; off = zeros."""
    kw = {"env": {"warmup_s": 360.0, "episode_s": 360.0}, "arch": {"share_round_weights": True}}
    off = AIParams.from_dict(kw)
    on = AIParams.from_dict({**kw, "predictor": {"use": True, "horizon_pulses": 2}})
    torch.manual_seed(1)
    theta = get_flat(TrafficNet(off)).numpy().astype(np.float64)
    a = E.run_episode(theta, seed=SEED, curriculum=0.0, params=off)
    b = E.run_episode(theta, seed=SEED, curriculum=0.0, params=on)
    assert a["cons_s"] == 0.0 and b["cons_s"] > 0.0
    assert np.isfinite(b["fitness"])


def test_predictor_every_pulses_default_identical_and_k2_runs():
    """every_pulses=1 is the old behaviour (bit-identical); k=2 runs and reuses the last consequences."""
    kw = {"env": {"warmup_s": 360.0, "episode_s": 360.0}, "arch": {"share_round_weights": True}}
    pr = {"use": True, "horizon_pulses": 2}
    base = AIParams.from_dict({**kw, "predictor": pr})
    k1 = AIParams.from_dict({**kw, "predictor": {**pr, "every_pulses": 1}})
    k2 = AIParams.from_dict({**kw, "predictor": {**pr, "every_pulses": 2}})
    assert base.predictor.every_pulses == 1
    torch.manual_seed(1)
    theta = get_flat(TrafficNet(base)).numpy().astype(np.float64)
    a = E.run_episode(theta, seed=SEED, curriculum=0.0, params=base)
    b = E.run_episode(theta, seed=SEED, curriculum=0.0, params=k1)
    c = E.run_episode(theta, seed=SEED, curriculum=0.0, params=k2)
    assert a["fitness"] == b["fitness"] and a["opt_hist"] == b["opt_hist"]
    assert np.isfinite(c["fitness"]) and 0.0 < c["cons_s"] < a["cons_s"]
