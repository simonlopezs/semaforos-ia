"""
GraphObs: what the network sees in one pulse, for any city (A8, A18).

The road network is a graph: nodes = intersections, directed edges = streets.
The unit of observation is the *movement* (incoming street/lane -> outgoing
street at a node), with physical features (queue metres, occupancy, turn
intention, …). The turning matrix (A19) enters as `mov_turn`: the share of
the incoming street's traffic that takes this movement. Greens are the stages
of signalised nodes: the decision acts on them (one head per green).

Index tensors refer to rows of the other tensors, so a graph of any size and
any intersection shape (3, 4, 5 arms; 2–4 stages) has the same schema.
Feature columns follow the order of the names in params.ObsParams; raw
values are physical units and `normalized()` divides them by the scales.

Several graphs (e.g. a batch of episodes, or several cut-outs) are combined
with `batch_graphs`, a disjoint union with `node_graph` telling which graph
each node belongs to.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace

import torch
from torch import Tensor

from src.ai.params import ObsParams


@dataclass
class GraphObs:
    # movements [M]
    mov_x: Tensor                 # [M, F_mov] float
    mov_node: Tensor              # [M] long: node where the movement happens
    mov_in_edge: Tensor           # [M] long: incoming street
    mov_out_edge: Tensor          # [M] long: outgoing street
    mov_turn: Tensor              # [M] float: turning-matrix share (A19), 0..1
    # nodes [N]
    node_x: Tensor                # [N, F_node]
    # directed streets [E]; src/dst = -1 for streets entering/leaving the map
    edge_src: Tensor              # [E] long
    edge_dst: Tensor              # [E] long
    edge_x: Tensor                # [E, F_edge]
    # greens (stages of signalised nodes) [G]
    green_node: Tensor            # [G] long
    green_x: Tensor               # [G, F_green]
    # which movements each green serves: pairs (green, movement) [P]
    serve_green: Tensor           # [P] long
    serve_mov: Tensor             # [P] long
    # graph of each node (batch of graphs); zeros for a single graph
    node_graph: Tensor | None = None
    feature_names: dict = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return self.node_x.shape[0]

    @property
    def n_greens(self) -> int:
        return self.green_x.shape[0]

    @property
    def n_graphs(self) -> int:
        g = self.graph_index()
        return int(g.max().item()) + 1 if g.numel() else 1

    def graph_index(self) -> Tensor:
        if self.node_graph is None:
            return torch.zeros(self.n_nodes, dtype=torch.long)
        return self.node_graph

    def validate(self, obs_params: ObsParams | None = None) -> None:
        M, N, E, G = self.mov_x.shape[0], self.n_nodes, self.edge_x.shape[0], self.n_greens
        for name, t, n in [("mov_node", self.mov_node, M), ("mov_in_edge", self.mov_in_edge, M),
                           ("mov_out_edge", self.mov_out_edge, M), ("mov_turn", self.mov_turn, M),
                           ("edge_src", self.edge_src, E), ("edge_dst", self.edge_dst, E),
                           ("green_node", self.green_node, G),
                           ("serve_mov", self.serve_mov, self.serve_green.shape[0])]:
            if t.shape[0] != n:
                raise ValueError(f"{name}: {t.shape[0]} rows, expected {n}")
        if M and (self.mov_node.max() >= N or self.mov_node.min() < 0):
            raise ValueError("mov_node out of range")
        if M and (self.mov_in_edge.max() >= E or self.mov_out_edge.max() >= E):
            raise ValueError("movement edge out of range")
        if G and self.green_node.max() >= N:
            raise ValueError("green_node out of range")
        if obs_params is not None:
            for key, t in [("movement", self.mov_x), ("edge", self.edge_x),
                           ("node", self.node_x), ("green", self.green_x)]:
                want = len(getattr(obs_params, key))
                if t.shape[1] != want:
                    raise ValueError(f"{key} features: {t.shape[1]} columns, params list {want}")

    def normalized(self, obs_params: ObsParams) -> GraphObs:
        """Divide every feature column by its scale in params (physical -> ~1)."""
        def scale(t, d):
            s = torch.tensor(list(d.values()), dtype=t.dtype)
            return t / s if t.shape[1] else t
        return replace(self, mov_x=scale(self.mov_x, obs_params.movement),
                       edge_x=scale(self.edge_x, obs_params.edge),
                       node_x=scale(self.node_x, obs_params.node),
                       green_x=scale(self.green_x, obs_params.green))

    def green_column(self, name: str = "green_s") -> int:
        names = self.feature_names.get("green") or []
        return names.index(name) if name in names else 0


def empty_features(obs_params: ObsParams) -> dict:
    return {k: list(getattr(obs_params, k)) for k in ("movement", "edge", "node", "green")}


def batch_graphs(graphs: list[GraphObs]) -> GraphObs:
    """Disjoint union: indices shifted, node_graph marks each graph."""
    n_off = e_off = m_off = g_off = 0
    parts = {f.name: [] for f in fields(GraphObs) if f.name not in ("node_graph", "feature_names")}
    node_graph = []
    for i, g in enumerate(graphs):
        def sh(t, off):
            return torch.where(t >= 0, t + off, t)
        parts["mov_x"].append(g.mov_x)
        parts["mov_node"].append(g.mov_node + n_off)
        parts["mov_in_edge"].append(g.mov_in_edge + e_off)
        parts["mov_out_edge"].append(g.mov_out_edge + e_off)
        parts["mov_turn"].append(g.mov_turn)
        parts["node_x"].append(g.node_x)
        parts["edge_src"].append(sh(g.edge_src, n_off))
        parts["edge_dst"].append(sh(g.edge_dst, n_off))
        parts["edge_x"].append(g.edge_x)
        parts["green_node"].append(g.green_node + n_off)
        parts["green_x"].append(g.green_x)
        parts["serve_green"].append(g.serve_green + g_off)
        parts["serve_mov"].append(g.serve_mov + m_off)
        node_graph.append(torch.full((g.n_nodes,), i, dtype=torch.long))
        n_off += g.n_nodes
        e_off += g.edge_x.shape[0]
        m_off += g.mov_x.shape[0]
        g_off += g.n_greens
    return GraphObs(**{k: torch.cat(v) for k, v in parts.items()},
                    node_graph=torch.cat(node_graph), feature_names=graphs[0].feature_names)


def permute_graph(g: GraphObs, node_perm: Tensor, edge_perm: Tensor | None = None,
                  mov_perm: Tensor | None = None, green_perm: Tensor | None = None) -> GraphObs:
    """Renumber: new index i holds old element perm[i]. Used to test that the
    network does not depend on how intersections are numbered."""
    def inv(p):
        out = torch.empty_like(p)
        out[p] = torch.arange(p.numel())
        return out

    E, M, G = g.edge_x.shape[0], g.mov_x.shape[0], g.n_greens
    edge_perm = torch.arange(E) if edge_perm is None else edge_perm
    mov_perm = torch.arange(M) if mov_perm is None else mov_perm
    green_perm = torch.arange(G) if green_perm is None else green_perm
    ni, ei, mi, gi = inv(node_perm), inv(edge_perm), inv(mov_perm), inv(green_perm)

    def remap_node(t):
        return torch.where(t >= 0, ni[t.clamp(min=0)], t)

    return GraphObs(
        mov_x=g.mov_x[mov_perm], mov_node=ni[g.mov_node[mov_perm]],
        mov_in_edge=ei[g.mov_in_edge[mov_perm]], mov_out_edge=ei[g.mov_out_edge[mov_perm]],
        mov_turn=g.mov_turn[mov_perm],
        node_x=g.node_x[node_perm],
        edge_src=remap_node(g.edge_src[edge_perm]), edge_dst=remap_node(g.edge_dst[edge_perm]),
        edge_x=g.edge_x[edge_perm],
        green_node=ni[g.green_node[green_perm]], green_x=g.green_x[green_perm],
        serve_green=gi[g.serve_green], serve_mov=mi[g.serve_mov],
        node_graph=None if g.node_graph is None else g.node_graph[node_perm],
        feature_names=g.feature_names,
    )


# ---------------------------------------------------------------------------
# Synthetic graphs (tests, toy environments)
# ---------------------------------------------------------------------------

def synthetic_graph(arms: list[int], stages: list[int], obs_params: ObsParams | None = None,
                    seed: int = 0, links: list[tuple[int, int]] | None = None) -> GraphObs:
    """A network of len(arms) nodes; node i has arms[i] approaches and
    stages[i] stages (0 = unsignalised). `links` (default: a chain) are
    two-way streets between nodes, each using one arm of both ends; the
    other arms are border streets (in and out of the map). Every incoming
    arm has a movement to every other arm's outgoing street, its turning
    shares summing to 1; movements are dealt to stages round-robin.
    Features are random but physically plausible."""
    obs_params = obs_params or ObsParams()
    gen = torch.Generator().manual_seed(seed)
    n = len(arms)
    links = [(i, i + 1) for i in range(n - 1)] if links is None else links
    used = [0] * n
    src, dst = [], []
    # arm slots: (node, arm) -> (incoming edge, outgoing edge)
    slot: dict[tuple[int, int], tuple[int, int]] = {}
    for a, b in links:
        if used[a] >= arms[a] or used[b] >= arms[b]:
            raise ValueError("not enough arms for the links")
        e_ab, e_ba = len(src), len(src) + 1
        src += [a, b]
        dst += [b, a]
        slot[(a, used[a])] = (e_ba, e_ab)
        slot[(b, used[b])] = (e_ab, e_ba)
        used[a] += 1
        used[b] += 1
    for v in range(n):
        for k in range(used[v], arms[v]):
            e_in, e_out = len(src), len(src) + 1
            src += [-1, v]
            dst += [v, -1]
            slot[(v, k)] = (e_in, e_out)
    E = len(src)

    def rnd(*shape):
        return torch.rand(*shape, generator=gen)

    mov_node, mov_in, mov_out, mov_turn, serve_g, serve_m = [], [], [], [], [], []
    green_node, green_x = [], []
    node_x = []
    F_g = len(obs_params.green)
    for v in range(n):
        g0 = len(green_node)
        greens = [float(5 + 55 * rnd(1).item()) for _ in range(stages[v])]
        cycle = sum(greens) + 4.0 * stages[v]
        for s, gs in enumerate(greens):
            green_node.append(v)
            row = torch.zeros(F_g)
            vals = {"green_s": gs, "stage_pos": s / max(1, stages[v] - 1), "lost_s": 4.0,
                    "green_share": gs / cycle if cycle else 0.0}
            for j, name in enumerate(obs_params.green):
                row[j] = vals.get(name, rnd(1).item())
            green_x.append(row)
        nvals = {"n_stages": float(stages[v]), "cycle_s": cycle, "signalised": float(stages[v] > 0)}
        node_x.append(torch.tensor([nvals.get(k, 0.0) for k in obs_params.node]))
        k_mov = 0
        for a in range(arms[v]):
            e_in = slot[(v, a)][0]
            outs = [slot[(v, b)][1] for b in range(arms[v]) if b != a]
            share = rnd(len(outs)) + 0.1
            share = share / share.sum()
            for e_out, w in zip(outs, share):
                m = len(mov_node)
                mov_node.append(v)
                mov_in.append(e_in)
                mov_out.append(e_out)
                mov_turn.append(float(w))
                if stages[v]:
                    serve_g.append(g0 + k_mov % stages[v])
                    serve_m.append(m)
                k_mov += 1
    M = len(mov_node)
    scales_m = torch.tensor(list(obs_params.movement.values()))
    mov_x = rnd(M, len(scales_m)) * scales_m
    green_col = list(obs_params.movement).index("green_s") if "green_s" in obs_params.movement else None
    if green_col is not None:
        mov_x[:, green_col] = 0.0
        for gi, mi in zip(serve_g, serve_m):
            mov_x[mi, green_col] = green_x[gi][list(obs_params.green).index("green_s")] \
                if "green_s" in obs_params.green else 0.0
    scales_e = torch.tensor(list(obs_params.edge.values()))
    F_n = len(obs_params.node)
    return GraphObs(
        mov_x=mov_x, mov_node=torch.tensor(mov_node, dtype=torch.long),
        mov_in_edge=torch.tensor(mov_in, dtype=torch.long),
        mov_out_edge=torch.tensor(mov_out, dtype=torch.long),
        mov_turn=torch.tensor(mov_turn),
        node_x=torch.stack(node_x) if node_x else torch.zeros(0, F_n),
        edge_src=torch.tensor(src, dtype=torch.long), edge_dst=torch.tensor(dst, dtype=torch.long),
        edge_x=rnd(E, len(scales_e)) * scales_e,
        green_node=torch.tensor(green_node, dtype=torch.long),
        green_x=torch.stack(green_x) if green_x else torch.zeros(0, F_g),
        serve_green=torch.tensor(serve_g, dtype=torch.long),
        serve_mov=torch.tensor(serve_m, dtype=torch.long),
        feature_names=empty_features(obs_params),
    )
