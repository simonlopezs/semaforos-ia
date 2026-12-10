"""
Predictor interface (docs/arquitectura-red.md, piece 2): given the state of a
pulse and a change of greens, the state of the next pulse. The real one will
be the mini physical simulator (queues in metres + turning matrix + greens)
plus a learned residual, as measured in
docs/investigacion/06-matriz-virajes-mini-simulador.md. Until then:

    PersistencePredictor   placeholder: queues stay as they are, except that
                           each extra second of green serves
                           `discharge_m_per_green_s` metres of the movements
                           of that green (0 = pure persistence). Greens are
                           updated with the A3 limits.
    PredictorEnsemble      3–5 copies; mean prediction and spread (uncertainty).
    consequence_features   one-step look-ahead per green and option: the
                           [G, n_options, k] tensor the decider takes.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import replace

import torch
from torch import Tensor

from src.ai.graph import GraphObs
from src.ai.model import scatter_max, scatter_sum
from src.ai.params import AIParams, EnvParams, PredictorParams


class Predictor(ABC):
    @abstractmethod
    def predict(self, obs: GraphObs, action: Tensor) -> GraphObs:
        """`action`: change of each green in seconds [G] (already within A2).
        Returns the predicted observation one pulse later."""

    def predict_many(self, obs: GraphObs, actions: Tensor) -> list[GraphObs]:
        """[B, G] actions -> B predictions. Override to batch."""
        return [self.predict(obs, a) for a in actions]


def _col(names: list[str], name: str) -> int | None:
    return names.index(name) if name in names else None


class PersistencePredictor(Predictor):
    def __init__(self, params: AIParams | None = None, discharge_m_per_green_s: float | None = None):
        self.params = params or AIParams()
        pp = self.params.predictor
        self.discharge = pp.discharge_m_per_green_s if discharge_m_per_green_s is None \
            else discharge_m_per_green_s

    def predict(self, obs: GraphObs, action: Tensor) -> GraphObs:
        env, ob = self.params.env, self.params.obs
        mv, gr = list(ob.movement), list(ob.green)
        g_col = _col(gr, "green_s")
        green_x = obs.green_x.clone()
        if g_col is not None:
            old = green_x[:, g_col].clone()
            new = (old + action.to(old.dtype)).clamp(env.min_green_s, env.max_green_s)
            green_x[:, g_col] = new
            applied = new - old
        else:
            applied = action.to(obs.green_x.dtype)
        mov_x = obs.mov_x.clone()
        d_mov = scatter_sum(applied[obs.serve_green], obs.serve_mov, mov_x.shape[0])
        if (c := _col(mv, "stopped_m")) is not None:
            mov_x[:, c] = (mov_x[:, c] - self.discharge * d_mov).clamp(min=0.0)
        if (c := _col(mv, "green_s")) is not None:
            mov_x[:, c] = mov_x[:, c] + d_mov
        return replace(obs, mov_x=mov_x, green_x=green_x)


class PredictorEnsemble(Predictor):
    def __init__(self, members: list[Predictor]):
        self.members = members

    @classmethod
    def placeholder(cls, params: AIParams | None = None, seed: int = 0) -> PredictorEnsemble:
        """`params.predictor.ensemble` persistence copies whose discharge
        differs by `noise` (relative), so their spread is not zero."""
        params = params or AIParams()
        pp: PredictorParams = params.predictor
        gen = torch.Generator().manual_seed(seed)
        out = []
        for _ in range(pp.ensemble):
            f = 1.0 + pp.noise * torch.randn(1, generator=gen).item()
            out.append(PersistencePredictor(params, pp.discharge_m_per_green_s * f))
        return cls(out)

    def predict(self, obs: GraphObs, action: Tensor) -> GraphObs:
        preds = self.predict_all(obs, action)
        return replace(preds[0], mov_x=torch.stack([p.mov_x for p in preds]).mean(0),
                       green_x=torch.stack([p.green_x for p in preds]).mean(0))

    def predict_all(self, obs: GraphObs, action: Tensor) -> list[GraphObs]:
        return [m.predict(obs, action) for m in self.members]


def consequence_features(predictor: Predictor, obs: GraphObs, params: AIParams | None = None) -> Tensor:
    """For each green g and option o: change only g by delta_o, predict, and
    summarize the effect at g's node -> [G, n_options, k], features named in
    params.predictor.consequence_features (k must equal arch.consequence_k):

      d_stopped_m_node   change in stopped metres of the node's movements (÷ scale)
      d_occupancy_max    change in the node's maximum occupancy ratio
      uncertainty        spread between ensemble copies of the node's stopped metres (÷ scale)
    """
    params = params or AIParams()
    env: EnvParams = params.env
    names = params.predictor.consequence_features
    if len(names) != params.arch.consequence_k:
        raise ValueError("predictor.consequence_features must have arch.consequence_k names")
    mv = list(params.obs.movement)
    c_stop, c_occ = _col(mv, "stopped_m"), _col(mv, "occupancy_ratio")
    s_stop = params.obs.movement.get("stopped_m", 1.0)
    G, N, O = obs.n_greens, obs.n_nodes, env.n_options
    deltas = torch.arange(O, dtype=torch.float32) - env.max_delta_s
    members = predictor.members if isinstance(predictor, PredictorEnsemble) else [predictor]

    def node_stop(x):
        return scatter_sum(x.mov_x[:, c_stop], obs.mov_node, N) if c_stop is not None else x.mov_x.new_zeros(N)

    def node_occ(x):
        if c_occ is None:
            return x.mov_x.new_zeros(N)
        return scatter_max(x.mov_x[:, c_occ:c_occ + 1], obs.mov_node, N).squeeze(-1)

    base_stop, base_occ = node_stop(obs), node_occ(obs)
    out = torch.zeros(G, O, len(names))
    for g in range(G):
        n = obs.green_node[g]
        for o in range(O):
            a = torch.zeros(G)
            a[g] = deltas[o]
            preds = [m.predict(obs, a) for m in members]
            stops = torch.stack([node_stop(p)[n] for p in preds])
            feats = {
                "d_stopped_m_node": (stops.mean() - base_stop[n]) / s_stop,
                "d_occupancy_max": torch.stack([node_occ(p)[n] for p in preds]).mean() - base_occ[n],
                "uncertainty": (stops.std(unbiased=False) if len(preds) > 1 else stops.new_zeros(())) / s_stop,
            }
            for j, name in enumerate(names):
                out[g, o, j] = feats[name]
    return out
