"""MPC option selection (src/ai/mpc.py) without a simulator: costs -> greens."""
from types import SimpleNamespace

import numpy as np

from src.ai.mpc import MPC
from src.ai.params import AIParams, MPCParams


def _mpc(max_delta, step):
    params = AIParams.from_dict({"mpc": {"max_delta_s": max_delta, "step_s": step}})
    m = object.__new__(MPC)
    m.params, m.p, m.env = params, params.mpc, params.env
    m.deltas = np.asarray(params.mpc.deltas, float)
    m.chosen_idx = []
    return m


def _la(n_stages, n_opt):
    return SimpleNamespace(copies=[(c, j, o) for c, n in enumerate(n_stages) for j in range(n) for o in range(n_opt)])


def test_option_sets():
    assert MPCParams().deltas == [-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0]
    assert len(AIParams.from_dict({"mpc": {"max_delta_s": 5, "step_s": 1}}).mpc.deltas) == 11


def test_argmin_per_green_and_clamp():
    m = _mpc(15, 5)
    m.la = _la([2, 2], 7)
    cost = np.full(len(m.la.copies), 10.0)
    cost[0 * 7 + 6] = 1.0        # ctrl 0, stage 0: +15
    cost[1 * 7 + 0] = 1.0        # ctrl 0, stage 1: -15
    cost[2 * 7 + 3] = 5.0        # ctrl 1, stage 0: keep (0)
    cost[3 * 7 + 5] = 1.0        # ctrl 1, stage 1: +10
    new = m._argmin(cost, [[50.0, 20.0], [30.0, 58.0]])
    assert new == [[60.0, 5.0], [30.0, 60.0]]           # clamped to 5..60
    assert list(m.chosen_idx[0]) == [6, 0, 3, 5]


def test_tie_prefers_smaller_change():
    m = _mpc(15, 5)
    m.la = _la([2], 7)
    cost = np.zeros(14)
    assert m._argmin(cost, [[30.0, 30.0]]) == [[30.0, 30.0]]


def test_predictor_switch():
    assert MPCParams().predictor == "physics"
    assert AIParams.from_dict({"mpc": {"predictor": "greybox"}}).mpc.predictor == "greybox"
