"""Coordination of signals (A52): cycle and offsets (src/ai/coordination.py,
Core.set_sync in core/src/signal.rs, heads of TrafficNet, run_episode)."""
import math

import numpy as np
import pytest
import torch

pytest.importorskip("semaforos_core")
from semaforos_core import Core  # noqa: E402

if not hasattr(Core, "set_sync"):
    pytest.skip("core without set_sync (rebuild: cd core && maturin develop --release)",
                allow_module_level=True)

from src.ai import env as E  # noqa: E402
from src.ai.coordination import Coordination, build_structure, fit_greens  # noqa: E402
from src.ai.model import TrafficNet, count_parameters, get_flat  # noqa: E402
from src.ai.params import AIParams  # noqa: E402
from src.simulation.parallel import build_sim  # noqa: E402

SEED = 2001


def params(**env) -> AIParams:
    p = AIParams()
    p.env.warmup_s, p.env.episode_s = 180.0, 360.0
    for k, v in env.items():
        setattr(p.env, k, v)
    return p


@pytest.fixture(scope="module")
def sim():
    p = params()
    return build_sim(E.world_spec(SEED, 0.0, E.Setup(), p.world))


def stage0_starts(sim, k, seconds):
    """Clock times at which controller k started stage 0 during `seconds`."""
    seen, last = [], None
    t_end = sim.time + seconds
    while sim.time < t_end:
        sim.step(1.0)
        st = sim.core.sync_state()[k][0]
        if st != last and not math.isnan(st):
            seen.append(st)
            last = st
    return seen


def test_fit_greens_respects_total_and_bounds():
    g = fit_greens([30, 20, 10], 90.0, 5.0, 60.0)
    assert sum(g) == pytest.approx(90.0) and all(5 <= x <= 60 for x in g)
    g = fit_greens([55, 5, 5], 90.0, 5.0, 60.0)
    assert sum(g) == pytest.approx(90.0) and max(g) <= 60 + 1e-9 and min(g) >= 5 - 1e-9
    assert fit_greens([10, 10], 100.0, 5.0, 30.0) == [30.0, 30.0]        # infeasible: the bound


def test_fit_greens_per_stage_floors():
    """Pedestrian minimum greens (A57): a floor per stage, the cycle never below their sum."""
    g = fit_greens([30, 30], 60.0, np.array([12.0, 25.0]), 60.0)
    assert sum(g) == pytest.approx(60.0) and g[0] >= 12 - 1e-9 and g[1] >= 25 - 1e-9
    assert fit_greens([30, 30], 20.0, np.array([12.0, 25.0]), 60.0) == [12.0, 25.0]   # infeasible: the floors


def test_group_limits_hold_the_pedestrian_floors():
    """With ped_min_green the common cycle C cannot go below lost time + sum of floors."""
    p = params()
    spec = E.world_spec(SEED, 0.0, E.Setup(), p.world)
    spec.config = {**spec.config, "signal_realism": {"ped_min_green": True}}
    sim = build_sim(spec)
    co = Coordination(sim, p.env)
    for g in range(co.s.n_groups):
        lo, _ = co.group_limits(g)
        for k in np.nonzero(co.s.group == g)[0]:
            assert lo >= co.s.lost[k] + co.floor[k].sum() - 1e-9
    assert any(f.max() > p.env.min_green_s for f in co.floor)
    for g in range(co.s.n_groups):               # the lowest cycle fits every member's floors
        new = co.step([list(x) for x in [pend or fixed for fixed, pend, *_ in sim.core.signal_plans()]],
                      d_cycle=np.full(co.s.n_groups, -200.0))
        for k in np.nonzero(co.s.group == g)[0]:
            assert all(a >= b - 1e-6 for a, b in zip(new[k], co.floor[k]))


def test_groups_cover_the_signals(sim):
    s = build_structure(sim, 400.0)
    assert len(s.ctrl_ids) == len(sim.signalised_ids)
    assert s.n_groups >= 1 and (s.group >= 0).sum() > 0
    # members of a Webster unit are never split between groups
    for u in np.unique(s.unit):
        assert len(set(s.group[s.unit == u])) == 1


def test_offset_loop_locks_the_phase(sim):
    sim = sim.clone()
    co = Coordination(sim, params().env)
    k = int(np.nonzero(co.s.group >= 0)[0][0])
    C = co.cycle_of(k)
    target = (co.phase[k] + 12.0) % C
    greens = [list(g) for g in sim.core.fixed_greens()]
    co.apply_targets(greens, None, np.where(np.arange(len(co.phase)) == k, target, np.nan))
    starts = stage0_starts(sim, k, 6 * C)
    assert len(starts) >= 4
    err = [((t - target + C / 2) % C) - C / 2 for t in starts[-2:]]
    assert max(abs(e) for e in err) < 1.5                  # locked (clock ticks are 1 s here)
    # the greens of the cycle never leave the bounds
    assert min(sim.core.fixed_greens()[k]) >= co.min_green - 1e-9


def test_no_sync_is_the_old_core(sim):
    a, b = sim.clone(), sim.clone()
    b.core.set_sync(0, 0.0, 0.0, 5.0, 60.0)               # period 0 = off
    a.step(300.0)
    b.step(300.0)
    assert a.core.signal_state() == b.core.signal_state()
    assert a.core.time == b.core.time


def test_zero_action_reproduces_the_plan():
    p = params()
    base = E.run_episode(None, seed=SEED, params=p)
    zero = E.run_episode(None, seed=SEED, params=p, options=p.env.half_options, coord_policy="zero")
    for key in ("tti_b_open", "tti_a_open", "delay_veh_h", "total_stops", "completed_trips"):
        assert zero[key] == base[key]
    assert zero["coord_groups"] >= 1
    assert zero["coord_hist"][0][2] > 0 and zero["coord_hist"][0][0] == 0   # only the centre option


def test_random_action_changes_cycle_and_greens():
    p = params()
    r = E.run_episode(None, seed=SEED, params=p, options=p.env.half_options, coord_policy="random")
    assert r["coord_cycles"] != []
    assert sum(r["coord_hist"][0]) > 0 and sum(r["coord_hist"][1]) > 0
    assert math.isfinite(r["tti_b_open"])


def test_heads_are_optional_and_extend_the_vector():
    off = TrafficNet(params())
    on = TrafficNet(params(coordination=True))
    assert off.coordination is False and count_parameters(on) > count_parameters(off)
    # parameter vector of the net without heads is a prefix of the one with them
    a, b = get_flat(off), get_flat(on)
    assert len(b) > len(a)
    names_off = [n for n, _ in off.named_parameters()]
    assert [n for n, _ in on.named_parameters()][:len(names_off)] == names_off
    w = E.warm_world(SEED, 0.0, E.Setup(), params(coordination=True))
    obs = w.builder.observe(w.sim, w.greens)
    assert off(obs).offset_logits is None
    s = build_structure(w.sim)
    ng = torch.full((obs.n_nodes,), -1, dtype=torch.long)
    ng[torch.as_tensor(w.builder.ctrl_node, dtype=torch.long)] = torch.as_tensor(s.group, dtype=torch.long)
    out = on(obs, coord_groups=ng)
    assert out.offset_logits.shape == (obs.n_nodes, 5)
    assert out.cycle_logits.shape == (s.n_groups, 5)


def test_episode_with_coordination_net_runs():
    p = params(coordination=True)
    net = TrafficNet(p)
    r = E.run_episode(get_flat(net).numpy(), seed=SEED, params=p)
    assert math.isfinite(r["tti_b_open"]) and r["coord_groups"] >= 1
    assert sum(r["coord_hist"][1]) > 0
