"""
The base network of docs/arquitectura-red.md, in plain PyTorch (no PyTorch
Geometric: index_add / scatter_reduce over the index tensors of GraphObs).

    net = TrafficNet(AIParams())
    out = net(obs)                          # first pulse: memory starts at zero
    out = net(obs2, memory=out.memory)      # next pulse
    out = net(obs, consequences=c)          # c: [G, n_options, k] from the predictor
    idx = select_options(out.logits, "argmax")
    greens = apply_options(current_greens, idx, AIParams().env)   # A2, A3

Pieces (all weights shared, so one network serves any city, A18):

1. Perception
   - Movement encoder: MLP over [movement features, its incoming street's
     features, turning share].
   - Node aggregation: pool of its movements (mean / sum / max / meanmax) +
     node features -> node embedding. Works for intersections of any shape.
   - K rounds of messages between nodes along the streets, weighted by the
     turning matrix: downstream (the movement at u carries its share of
     traffic to the node v at the end of its outgoing street) and, if
     enabled, upstream (v tells u how its exit is doing: spillback), with
     the same turning weight. Residual update with LayerNorm.
   - Memory: a GRUCell per node between pulses.
2. Decider: one head per green, shared. Context = [node memory, green
   embedding, pool of the movements the green serves]. Each option
   (delta -A2..+A2) is scored by the same MLP from [context, option
   embedding, predicted consequences of that option]; consequences default
   to zeros when the predictor is not used.
3. Critic: value of the whole network, pooling over the nodes of each graph.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from src.ai.graph import GraphObs
from src.ai.params import AIParams, EnvParams

_ACT = {"silu": nn.SiLU, "relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}


def mlp(n_in: int, hidden: int, n_out: int, layers: int, act: str = "silu",
        layer_norm: bool = False) -> nn.Sequential:
    """`layers` linear layers (>= 1); activation between them."""
    mods: list[nn.Module] = []
    d = n_in
    for _ in range(max(0, layers - 1)):
        mods += [nn.Linear(d, hidden), _ACT[act]()]
        d = hidden
    mods.append(nn.Linear(d, n_out))
    if layer_norm:
        mods.append(nn.LayerNorm(n_out))
    return nn.Sequential(*mods)


# --- scatter helpers -------------------------------------------------------

def scatter_sum(x: Tensor, index: Tensor, n: int) -> Tensor:
    out = x.new_zeros((n,) + x.shape[1:])
    return out.index_add_(0, index, x)


def scatter_mean(x: Tensor, index: Tensor, n: int) -> Tensor:
    s = scatter_sum(x, index, n)
    cnt = x.new_zeros(n).index_add_(0, index, x.new_ones(index.shape[0]))
    return s / cnt.clamp(min=1.0).unsqueeze(-1)


def scatter_max(x: Tensor, index: Tensor, n: int) -> Tensor:
    """Max per group; empty groups give 0."""
    out = x.new_zeros((n,) + x.shape[1:])
    if index.numel() == 0:
        return out
    idx = index.unsqueeze(-1).expand_as(x)
    return out.scatter_reduce(0, idx, x, reduce="amax", include_self=False)


def pool(x: Tensor, index: Tensor, n: int, mode: str) -> Tensor:
    if mode == "mean":
        return scatter_mean(x, index, n)
    if mode == "sum":
        return scatter_sum(x, index, n)
    if mode == "max":
        return scatter_max(x, index, n)
    if mode == "meanmax":
        return torch.cat([scatter_mean(x, index, n), scatter_max(x, index, n)], dim=-1)
    raise ValueError(f"unknown pool {mode!r}")


def pool_width(mode: str) -> int:
    return 2 if mode == "meanmax" else 1


COORD_FEATURES = 3   # sin and cos of 2 pi phi / C of the node, C / 120 s


def coord_features(phase, cycle) -> Tensor:
    """[n, COORD_FEATURES] from phi and the C of each node (nan phase -> zeros)."""
    ph = torch.as_tensor(np.asarray(phase, float), dtype=torch.float32)
    c = torch.as_tensor(np.asarray(cycle, float), dtype=torch.float32).clamp(min=1.0)
    ang = 2 * np.pi * ph / c
    f = torch.stack([torch.sin(ang), torch.cos(ang), c / 120.0], dim=-1)
    return torch.nan_to_num(f)


# --- network ---------------------------------------------------------------

@dataclass
class NetOutput:
    logits: Tensor        # [G, n_options]
    value: Tensor         # [n_graphs]
    memory: Tensor        # [N, H] memory to feed the next pulse
    node_emb: Tensor      # [N, H] node embedding used by the heads
    # coordination heads (A52, only when env.coordination): options -10..+10 s
    offset_logits: Tensor | None = None   # [N, n_coord_options] offset change of each node
    cycle_logits: Tensor | None = None    # [K, n_coord_options] cycle change of each group


class _Round(nn.Module):
    def __init__(self, H: int, F_edge: int, upstream: bool, a: dict):
        super().__init__()
        self.down = mlp(2 * H + F_edge, H, H, 2, **a)
        self.up = mlp(H + F_edge, H, H, 2, **a) if upstream else None
        self.update = mlp((3 if upstream else 2) * H, H, H, 2, **a)
        self.norm = nn.LayerNorm(H)


class TrafficNet(nn.Module):
    def __init__(self, params: AIParams | None = None):
        super().__init__()
        self.params = params = params or AIParams()
        ar, ob = params.arch, params.obs
        H = ar.hidden
        a = {"act": ar.activation}
        self.F_mov, self.F_edge = len(ob.movement), len(ob.edge)
        self.F_node, self.F_green = len(ob.node), len(ob.green)
        self.n_options = params.env.n_options
        self.k = ar.consequence_k

        self.mov_enc = mlp(self.F_mov + self.F_edge + 1, H, H, ar.movement_layers,
                           layer_norm=ar.layer_norm, **a)
        self.node_enc = mlp(pool_width(ar.node_pool) * H + self.F_node, H, H, 2,
                            layer_norm=ar.layer_norm, **a)
        n_rounds_w = 1 if ar.share_round_weights else ar.rounds
        self.rounds = nn.ModuleList(_Round(H, self.F_edge, ar.use_upstream, a)
                                    for _ in range(n_rounds_w))
        self.memory = nn.GRUCell(H, H) if ar.memory else None

        self.green_enc = mlp(self.F_green, ar.green_hidden, ar.green_hidden, 2, **a)
        self.ctx = mlp(H + ar.green_hidden + pool_width(ar.node_pool) * H, H, H,
                       ar.decider_layers, layer_norm=ar.layer_norm, **a)
        self.option_emb = nn.Embedding(self.n_options, ar.option_emb)
        self.scorer = mlp(H + ar.option_emb + self.k, H, 1, ar.decider_layers, **a)
        # learnable per-option logit bias, a soft prior on the "0 s" option (A21)
        ob_init = torch.zeros(self.n_options)
        ob_init[self.n_options // 2] = ar.center_bias_init
        self.option_bias = nn.Parameter(ob_init)

        self.critic = mlp(pool_width(ar.critic_pool) * H, H, 1, ar.critic_layers, **a)

        # A52: coordination heads, registered last so the parameter vector of a
        # network without them is a prefix of the one with them.
        self.coordination = params.env.coordination
        if self.coordination:
            Oc = params.env.n_coord_options
            self.n_coord_options = Oc
            self.offset_head = mlp(2 * H + COORD_FEATURES, H, Oc, 2, **a)
            self.cycle_head = mlp(H + COORD_FEATURES, H, Oc, 2, **a)
            bias = torch.zeros(2, Oc)
            bias[:, Oc // 2] = ar.center_bias_init
            self.coord_bias = nn.ParameterList([nn.Parameter(bias)])   # a list: registered after the critic

    # ---------------------------------------------------------------
    def initial_memory(self, obs: GraphObs) -> Tensor:
        return torch.zeros(obs.n_nodes, self.params.arch.hidden)

    def forward(self, obs: GraphObs, memory: Tensor | None = None,
                consequences: Tensor | None = None, normalize: bool = True,
                coord_groups: Tensor | None = None, coord_x: Tensor | None = None) -> NetOutput:
        """`coord_groups` [N] long (group of each node, -1 none) and `coord_x` [N, COORD_FEATURES]
        (see `coord_features`) are read only with env.coordination."""
        ar = self.params.arch
        x = obs.normalized(self.params.obs) if normalize else obs
        N, G = x.n_nodes, x.n_greens
        H = ar.hidden

        # 1. movements -> nodes
        e_in = x.edge_x[x.mov_in_edge] if self.F_edge else x.edge_x.new_zeros(x.mov_x.shape[0], 0)
        m = self.mov_enc(torch.cat([x.mov_x, e_in, x.mov_turn.unsqueeze(-1)], dim=-1))
        h = self.node_enc(torch.cat([pool(m, x.mov_node, N, ar.node_pool), x.node_x], dim=-1))

        # 2. messages along streets, weighted by the turning matrix
        u = x.mov_node                              # node of the movement
        v = x.edge_dst[x.mov_out_edge]              # node its exit street leads to (-1: off map)
        inside = v >= 0
        u_in, v_in, m_in = u[inside], v[inside], m[inside]
        w = x.mov_turn[inside].unsqueeze(-1)
        e_out = x.edge_x[x.mov_out_edge[inside]]
        for r in range(ar.rounds):
            rd = self.rounds[0 if ar.share_round_weights else r]
            parts = [h]
            down = rd.down(torch.cat([h[u_in], m_in, e_out], dim=-1)) * w
            parts.append(scatter_sum(down, v_in, N))
            if rd.up is not None:
                up = rd.up(torch.cat([h[v_in], e_out], dim=-1)) * w
                parts.append(scatter_sum(up, u_in, N))
            h = rd.norm(h + rd.update(torch.cat(parts, dim=-1)))

        # 3. memory between pulses
        if self.memory is not None:
            mem = self.memory(h, memory if memory is not None else torch.zeros(N, H))
            z = mem
        else:
            mem = h.new_zeros(N, H)
            z = h

        # 4. decider: one head per green
        served = pool(m[x.serve_mov], x.serve_green, G, ar.node_pool)
        ctx = self.ctx(torch.cat([z[x.green_node], self.green_enc(x.green_x), served], dim=-1))
        O = self.n_options
        opt = self.option_emb.weight.unsqueeze(0).expand(G, O, -1)
        if self.k:
            if consequences is None:
                consequences = ctx.new_zeros(G, O, self.k)
            elif consequences.shape != (G, O, self.k):
                raise ValueError(f"consequences {tuple(consequences.shape)}, expected {(G, O, self.k)}")
            cons = [consequences]
        else:
            cons = []
        logits = self.scorer(torch.cat([ctx.unsqueeze(1).expand(G, O, H), opt, *cons], dim=-1))
        logits = logits.squeeze(-1) + self.option_bias

        # 5. critic
        gi = x.graph_index()
        value = self.critic(pool(z, gi, x.n_graphs, ar.critic_pool)).squeeze(-1)
        off = cyc = None
        if self.coordination:
            if coord_x is None:
                coord_x = z.new_zeros(N, COORD_FEATURES)
            if coord_groups is None:
                coord_groups = torch.full((N,), -1, dtype=torch.long)
            K = int(coord_groups.max().item()) + 1 if coord_groups.numel() else 0
            inside = coord_groups >= 0
            gi = coord_groups.clamp(min=0)
            zin = z * inside.unsqueeze(-1)
            xin = coord_x * inside.unsqueeze(-1)
            cnt = z.new_zeros(max(K, 1)).index_add_(0, gi, inside.to(z.dtype)).clamp(min=1.0).unsqueeze(-1)
            gz = scatter_sum(zin, gi, max(K, 1)) / cnt
            gx = scatter_sum(xin, gi, max(K, 1)) / cnt
            off = self.offset_head(torch.cat([z, gz[gi], coord_x], dim=-1)) + self.coord_bias[0][0]
            cyc = self.cycle_head(torch.cat([gz, gx], dim=-1))[:K] + self.coord_bias[0][1]
        return NetOutput(logits=logits, value=value, memory=mem, node_emb=z,
                         offset_logits=off, cycle_logits=cyc)


# --- actions ---------------------------------------------------------------

def select_options(logits: Tensor, mode: str = "argmax",
                   generator: torch.Generator | None = None) -> Tensor:
    """Option index per green [G]: argmax (deterministic) or sampled."""
    if mode == "argmax":
        return logits.argmax(dim=-1)
    if mode == "sample":
        p = torch.softmax(logits, dim=-1)
        return torch.multinomial(p, 1, generator=generator).squeeze(-1)
    raise ValueError(f"unknown policy mode {mode!r}")


def options_to_deltas(idx: Tensor, env: EnvParams) -> Tensor:
    """Option index 0..2*A2 -> change in seconds -A2..+A2 (A2)."""
    return (idx - env.half_options) * env.step_s


def apply_options(greens: Tensor, idx: Tensor, env: EnvParams) -> Tensor:
    """New greens: current + delta, clipped to [A3 min, A3 max]."""
    return (greens + options_to_deltas(idx, env).to(greens.dtype)).clamp(env.min_green_s,
                                                                          env.max_green_s)


def coord_options_to_deltas(idx: Tensor, env: EnvParams) -> Tensor:
    """Coordination option index 0..2*half -> change in seconds (A52)."""
    return (idx - env.coord_half_options) * env.coord_step_s


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


HEAD_PREFIXES = ("ctx.", "scorer.", "option_emb.", "option_bias", "offset_head.", "cycle_head.", "coord_bias")


def trainable_mask(module: nn.Module, subset: str = "all") -> np.ndarray | None:
    """Boolean mask over the flat parameter vector (None = all trainable). `head`: only the decider
    head (ctx, scorer, option embedding and bias); perception, GRU and critic stay frozen."""
    if subset == "all":
        return None
    if subset != "head":
        raise ValueError(f"unknown train subset {subset!r}")
    parts = [np.full(p.numel(), n.startswith(HEAD_PREFIXES)) for n, p in module.named_parameters()]
    return np.concatenate(parts)


def get_flat(module: nn.Module) -> Tensor:
    return torch.nn.utils.parameters_to_vector(module.parameters()).detach().clone()


def set_flat(module: nn.Module, vec) -> None:
    v = torch.as_tensor(vec, dtype=torch.float32)
    torch.nn.utils.vector_to_parameters(v, module.parameters())
