"""
Predictor interface (docs/arquitectura-red.md, piece 2): given the state of a
pulse and a change of greens, the state of the next pulse. The real one will
be the mini physical simulator (queues in metres + turning matrix + greens)
plus a learned residual, as measured in
docs/investigacion/06-matriz-virajes-mini-simulador.md («Predictora mejorada»):

    GreyBoxEnsemble        mini_physics (capacity of every movement by gap
                           acceptance, queues that take space, link
                           transmission) + residual MLP copies per horizon;
                           `consequence_tensor` is the vectorised look-ahead.
    DirFeatures, ResidualMLP, apply_residual: the residual's features / net.

Placeholders (tests, toy environments):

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
    if hasattr(predictor, "consequence_tensor"):     # vectorised (GreyBoxEnsemble)
        return predictor.consequence_tensor(params)
    mv = list(params.obs.movement)
    c_stop, c_occ = _col(mv, "stopped_m"), _col(mv, "occupancy_ratio")
    s_stop = params.obs.movement.get("stopped_m", 1.0)
    G, N, O = obs.n_greens, obs.n_nodes, env.n_options
    deltas = (torch.arange(O, dtype=torch.float32) - env.half_options) * env.step_s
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


# ===========================================================================
# Grey box: mini physics (src/simulation/mini_physics.py) + learned residual
# (docs/investigacion/06-matriz-virajes-mini-simulador.md, «Predictora mejorada»)
# ===========================================================================
#
# The physics predicts, per directed street (dir), stopped and moving metres
# 1–3 pulses ahead. A small MLP per horizon (an ensemble of copies) predicts
# the residual (real − physics) of both and a spillback logit, from features
# of the dir's state, its neighbours' state and the physics prediction. Only
# the dir's own physics prediction depends on the option being evaluated, so
# the one-step look-ahead of every green × option costs one union run of the
# physics (mini_physics.Lookahead) plus one MLP pass over the affected dirs.

import numpy as np  # noqa: E402
from torch import nn  # noqa: E402

DIR_KINDS = ["signal", "prio_major", "prio_minor", "uncontrolled", "roundabout", "stop_sign",
             "border", "map_exit"]
STATIC_FEATURES = ["log_len", "lanes", "storage", "vmax", "tt", *[f"kind_{k}" for k in DIR_KINDS],
                   "n_movements"]
STATE_FEATURES = ["occ_stopped", "occ_moving", "n_stopped", "n_moving", "queue", "tail_to_up",
                  "entry_free", "fill", "trend", "inflow", "left", "out", "src", "sink",
                  "up_occ", "down_fill", "down_fill_max"]
PHYS_FEATURES = ["phys_stopped", "phys_moving", "phys_change", "phys_spill", "green_share"]
RESID_SCALE_M = 20.0


def dir_kinds(topo, export: dict) -> np.ndarray:
    """[n_dirs] index into DIR_KINDS of the node at the dir's downstream end."""
    N = export["nodes"]
    ctrl, rb, ss, bd = (np.asarray(N[k]) for k in ("ctrl", "roundabout", "stop_sign", "border"))
    pp, pi = np.asarray(N["priority_ptr"]), np.asarray(N["priority_idx"])
    street = np.asarray(export["dirs"]["street"])
    out = np.zeros(topo.n_dirs, dtype=np.int64)
    for d in range(topo.n_dirs):
        n = int(topo.dir_exit[d])
        if n < 0:
            k = "map_exit"
        elif ctrl[n] >= 0:
            k = "signal"
        elif rb[n]:
            k = "roundabout"
        elif ss[n]:
            k = "stop_sign"
        elif pp[n + 1] > pp[n]:
            k = "prio_major" if street[d] in set(pi[pp[n]:pp[n + 1]].tolist()) else "prio_minor"
        elif bd[n]:
            k = "border"
        else:
            k = "uncontrolled"
        out[d] = DIR_KINDS.index(k)
    return out


class DirFeatures:
    """Feature rows per dir for the residual MLP (columns: STATIC + STATE +
    PHYS). `state_block` depends only on the observed pulse; `phys_block` on
    the physics prediction of one horizon (and changes with the option)."""

    def __init__(self, topo, net, kinds: np.ndarray):
        self.topo, self.net = topo, net
        t = topo
        nmv = np.bincount(t.mv_from, minlength=t.n_dirs)
        onehot = np.eye(len(DIR_KINDS))[kinds]
        self.static = np.column_stack([
            np.log1p(t.dir_len) / 5, t.dir_lanes / 3, t.dir_storage / 500, t.dir_vmax / 15,
            net.dir_tt / 60, onehot, nmv / 5]).astype(np.float32)
        self.valid = t.dir_storage > 0

    def state_block(self, snap: dict, prev: dict | None, share: np.ndarray, src: np.ndarray,
                    sink: np.ndarray) -> np.ndarray:
        t = self.topo
        ds = snap["ds"]
        a = lambda k: np.asarray(ds[k], float)  # noqa: E731
        occ = a("occ_stopped_m") + a("occ_moving_m")
        fill = np.clip(occ / np.maximum(t.dir_storage, 1.0), 0, 2)
        if prev is not None:
            pds = prev["ds"]
            occ_p = np.asarray(pds["occ_stopped_m"], float) + np.asarray(pds["occ_moving_m"], float)
            secs = max(snap["time"] - prev["time"], 1.0)
            dc = lambda k: (np.asarray(snap["counters"][k], float)  # noqa: E731
                            - np.asarray(prev["counters"][k], float)) / secs
            inflow = dc("entered") + dc("spawned")
            left = dc("left")
            out = np.bincount(t.mv_from, dc("crossed"), minlength=t.n_dirs)
        else:
            occ_p = occ
            inflow = left = out = np.zeros(t.n_dirs)
        up = np.bincount(t.mv_to, share * occ[t.mv_from], minlength=t.n_dirs)
        dn = np.bincount(t.mv_from, share * fill[t.mv_to], minlength=t.n_dirs)
        dn_max = np.zeros(t.n_dirs)
        np.maximum.at(dn_max, t.mv_from, fill[t.mv_to])
        return np.column_stack([
            a("occ_stopped_m") / 100, a("occ_moving_m") / 100, a("n_stopped") / 10, a("n_moving") / 10,
            a("queue_m") / 100, np.minimum(a("tail_to_upstream_m"), 500) / 100,
            np.minimum(a("entry_free_m"), 500) / 100, fill, (occ - occ_p) / 100,
            inflow * 10, left * 10, out * 10, np.asarray(src) * 10, np.asarray(sink),
            up / 100, dn, dn_max]).astype(np.float32)

    @staticmethod
    def green_share(net, g: np.ndarray, share: np.ndarray, n_dirs: int) -> np.ndarray:
        """Mean effective green over `g` [steps, n_mv] of each dir's movements,
        weighted by the turning shares."""
        mg = g.mean(axis=0)
        w = np.bincount(net.mv_from, share, minlength=n_dirs)
        return np.bincount(net.mv_from, share * mg, minlength=n_dirs) / np.maximum(w, 1e-9)

    @staticmethod
    def phys_block(rep: dict, occ_now: np.ndarray, gshare: np.ndarray) -> np.ndarray:
        return np.column_stack([
            rep["stopped_m"] / 100, rep["moving_m"] / 100, (rep["occ_m"] - occ_now) / 100,
            np.clip(rep["spill_ratio"], 0, 3), gshare]).astype(np.float32)


class ResidualMLP(nn.Module):
    """Features -> [residual stopped, residual moving] (÷ RESID_SCALE_M) and
    a spillback logit. Input standardisation is part of the module."""

    def __init__(self, n_in: int, hidden: int = 128, layers: int = 3):
        super().__init__()
        mods, d = [], n_in
        for _ in range(layers - 1):
            mods += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        mods.append(nn.Linear(d, 3))
        self.body = nn.Sequential(*mods)
        self.register_buffer("mu", torch.zeros(n_in))
        self.register_buffer("sd", torch.ones(n_in))

    def forward(self, x: Tensor) -> Tensor:
        return self.body((x - self.mu) / self.sd)


def apply_residual(members: list[ResidualMLP], feats: np.ndarray, stopped: np.ndarray,
                   moving: np.ndarray) -> dict:
    """Corrected stopped / moving / occupancy (mean over copies) and the
    spread between copies (std of the occupancy), spillback probability."""
    x = torch.from_numpy(np.ascontiguousarray(feats, dtype=np.float32))
    with torch.no_grad():
        out = torch.stack([m(x) for m in members]).numpy()      # [K, n, 3]
    s = np.maximum(stopped[None] + RESID_SCALE_M * out[..., 0], 0.0)
    mv = np.maximum(moving[None] + RESID_SCALE_M * out[..., 1], 0.0)
    occ = s + mv
    return {"stopped_m": s.mean(0), "moving_m": mv.mean(0), "occ_m": occ.mean(0),
            "occ_std": occ.std(0), "stopped_std": s.std(0),
            "spill_p": (1 / (1 + np.exp(-out[..., 2]))).mean(0)}


class GreyBoxEnsemble(PredictorEnsemble):
    """Physics + residual copies (one list of copies per horizon).

        gb = GreyBoxEnsemble(topo, net, phys_params, kinds, members_by_h)
        gb.bind(snap, prev, lane_share, dir_share, src, sink)   # each pulse
        gb.predict_dirs({controller: greens}, horizon=1)        # per dir
        gb.consequence_tensor(params)                           # [G, 11, k]
        gb.predict(obs, action)                                 # Predictor interface

    The Predictor interface assumes the GraphObs was built from the same
    network with greens = (controller, stage) flattened in controller order
    and edges = dirs, either in Topology order or mapped by `edge_dir`
    (pass ObsBuilder.edge_dir for src/ai/obs.py). Movements take their
    incoming dir's prediction split in proportion to their current values."""

    def __init__(self, topo, net, phys_params, kinds: np.ndarray, members: dict[int, list[ResidualMLP]],
                 lookahead_hops: int = 1, edge_dir: np.ndarray | None = None):
        from src.simulation.mini_physics import Lookahead, PhysSim
        self.topo, self.net, self.p = topo, net, phys_params
        self.members = members[1]
        self.by_h = members
        self.feat = DirFeatures(topo, net, kinds)
        self.sim = PhysSim(net, phys_params)
        self.deltas = None
        self._la = None
        self._la_cls = Lookahead
        self.hops = lookahead_hops
        self.ctx = None
        # GraphObs edge -> dir (src/ai/obs.py ObsBuilder.edge_dir); None = identity
        self.edge_dir = None if edge_dir is None else np.asarray(edge_dir)

    # -- per pulse ---------------------------------------------------------
    def bind(self, snap: dict, prev: dict | None, lane_share, dir_share, src, sink,
             horizon: int = 1) -> GreyBoxEnsemble:
        from src.simulation.mini_physics import movement_green_fast, phys_state
        crossed = None
        if prev is not None:
            secs = max(snap["time"] - prev["time"], 1.0)
            crossed = (np.asarray(snap["counters"]["crossed"], float)
                       - np.asarray(prev["counters"]["crossed"], float)) / secs
        H = 180.0 * horizon
        st = phys_state(self.topo, self.net, self.p, snap["intent"], snap["ds"], lane_share, dir_share,
                        src, sink, crossed, horizon_s=H)
        ds = snap["ds"]
        occ = np.asarray(ds["occ_stopped_m"], float) + np.asarray(ds["occ_moving_m"], float)
        self.ctx = {"snap": snap, "state": st, "occ": occ, "H": H, "horizon": horizon,
                    "state_feat": self.feat.state_block(snap, prev, st.share, src, sink),
                    "sig": snap["sig"], "plans": snap["plans"]}
        g = movement_green_fast(self.net.mv_ctrl, self.net.mv_grant, snap["sig"], snap["plans"], H,
                                dt=self.p.dt)
        base = self.sim.run(st, g, int(180 / self.p.dt), record=True)
        self.ctx.update(base_g=g, base=base)
        return self

    def rebase(self, changes: dict) -> None:
        """Redo the base run of the bound pulse with `changes` {controller: greens}
        set now (A5) for the other controllers: the second round of the MPC
        evaluates every option holding the others at the first round's choice."""
        from src.simulation.mini_physics import movement_green_fast
        g = movement_green_fast(self.net.mv_ctrl, self.net.mv_grant, self.ctx["sig"], self.ctx["plans"],
                                self.ctx["H"], {0: changes} if changes else None, dt=self.p.dt)
        self.ctx.update(base_g=g, base=self.sim.run(self.ctx["state"], g, int(180 / self.p.dt), record=True))

    def _correct(self, rep: dict, g: np.ndarray, h: int, rows=None) -> dict:
        st = self.ctx["state"]
        gs = DirFeatures.green_share(self.net, g, st.share, self.topo.n_dirs)
        rows = np.arange(self.topo.n_dirs) if rows is None else rows
        x = np.concatenate([self.feat.static[rows], self.ctx["state_feat"][rows],
                            DirFeatures.phys_block({k: rep[k][rows] for k in
                                                    ("stopped_m", "moving_m", "occ_m", "spill_ratio")},
                                                   self.ctx["occ"][rows], gs[rows])], axis=1)
        out = apply_residual(self.by_h[h], x, rep["stopped_m"][rows], rep["moving_m"][rows])
        inv = ~self.feat.valid[rows]
        for k in ("stopped_m", "moving_m", "occ_m"):
            out[k] = np.where(inv, rep[k][rows], out[k])
        return out

    def predict_dirs(self, changes: dict | None = None, horizon: int = 1) -> dict:
        """Corrected prediction per dir `horizon` pulses ahead with the
        greens `changes` {controller: greens} set now (A5: they enter when
        the running cycle ends)."""
        from src.simulation.mini_physics import movement_green_fast
        if horizon > self.ctx["horizon"]:
            raise ValueError("bind with a longer horizon")
        if changes:
            g = movement_green_fast(self.net.mv_ctrl, self.net.mv_grant, self.ctx["sig"],
                                    self.ctx["plans"], self.ctx["H"], {0: changes}, dt=self.p.dt)
            run = self.sim.run(self.ctx["state"], g, int(180 / self.p.dt))
        else:
            g, run = self.ctx["base_g"], self.ctx["base"]
        n = int(180 / self.p.dt)
        rep = run["reports"][horizon - 1]
        out = self._correct(rep, g[(horizon - 1) * n: horizon * n], horizon)
        out["physics"] = rep
        return out

    def consequence_tensor(self, params: AIParams | None = None, hops: int | None = None) -> Tensor:
        """[G, n_options, k] of params.predictor.consequence_features for
        every green and option at once: Lookahead union run (params.predictor.horizon_pulses
        pulses, bind with at least that horizon) plus
        the residual copies on the dirs entering and leaving each node.
        Node features: change of the stopped metres of its incoming dirs
        (÷ scale), change of the maximum occupancy ratio of its incoming
        dirs, spread between copies of its incoming stopped metres (÷ scale)."""
        params = params or AIParams()
        env = params.env
        names = params.predictor.consequence_features
        s_stop = params.obs.movement.get("stopped_m", 1.0)
        deltas = (np.arange(env.n_options, dtype=float) - env.half_options) * env.step_s
        if self._la is None or not np.array_equal(self.deltas, deltas):
            self.deltas = deltas
            self._la = self._la_cls(self.topo, self.net, self.p, deltas, hops or self.hops)
            self._la.build([len(pl[0]) for pl in self.ctx["plans"]])
        la = self._la
        n = int(180 / self.p.dt)
        h = int(params.predictor.horizon_pulses)      # the option held for h pulses (A20)
        if not 1 <= h <= self.ctx["horizon"]:
            raise ValueError(f"horizon_pulses {h}: bind with horizon >= {h}")
        st = self.ctx["state"]
        base_g = self.ctx["base_g"][:h * n]
        base_rec = {k: self.ctx["base"][k][:h * n] for k in ("inflow", "allow")}
        out = la.run(st, self.ctx["sig"], self.ctx["plans"], base_g, base_rec, n)
        rep = out["reports"][h - 1]
        # local dirs of each copy: incoming to the controller's node
        t = self.topo
        node_of_copy = t.ctrl_node[la.copy_ctrl]
        cpy = la.u_copy_dir
        incoming = t.dir_exit[la.u_dir] == node_of_copy[cpy]
        rows = np.nonzero(incoming & self.feat.valid[la.u_dir])[0]
        d = la.u_dir[rows]
        gs = DirFeatures.green_share(la.union, out["g"][(h - 1) * n: h * n], out["share"], len(la.u_dir))[rows]
        x = np.concatenate([self.feat.static[d], self.ctx["state_feat"][d],
                            DirFeatures.phys_block({k: rep[k][rows] for k in
                                                    ("stopped_m", "moving_m", "occ_m", "spill_ratio")},
                                                   self.ctx["occ"][d], gs)], axis=1)
        x_t = torch.from_numpy(x)
        with torch.no_grad():
            res = torch.stack([m(x_t) for m in self.by_h[h]]).numpy()
        stop_k = np.maximum(rep["stopped_m"][rows][None] + RESID_SCALE_M * res[..., 0], 0)
        occ_k = stop_k + np.maximum(rep["moving_m"][rows][None] + RESID_SCALE_M * res[..., 1], 0)
        ratio_k = occ_k / np.maximum(t.dir_storage[d], 1.0)[None]
        C = len(la.copies)
        K = stop_k.shape[0]
        node_stop = np.zeros((K, C))
        for k in range(K):
            node_stop[k] = np.bincount(cpy[rows], stop_k[k], minlength=C)
        node_ratio = np.zeros(C)
        np.maximum.at(node_ratio, cpy[rows], ratio_k.mean(0))
        # base: the option with delta 0 of the same copy family
        o0 = int(np.nonzero(deltas == 0)[0][0])
        key = {(c, j, o): i for i, (c, j, o) in enumerate(la.copies)}
        base_idx = np.array([key[(c, j, o0)] for c, j, _ in la.copies])
        feats = {
            "d_stopped_m_node": (node_stop.mean(0) - node_stop.mean(0)[base_idx]) / s_stop,
            "d_occupancy_max": node_ratio - node_ratio[base_idx],
            "uncertainty": node_stop.std(0) / s_stop,
        }
        # greens in (controller, stage) order
        G = sum(len(pl[0]) for pl in self.ctx["plans"])
        offs = np.cumsum([0] + [len(pl[0]) for pl in self.ctx["plans"]])
        res_t = torch.zeros(G, env.n_options, len(names))
        gi = offs[la.copy_ctrl] + la.copy_stage
        for j, name in enumerate(names):
            res_t[gi, la.copy_opt, j] = torch.from_numpy(feats[name].astype(np.float32))
        return res_t

    # -- Predictor interface ----------------------------------------------
    def _green_changes(self, action: Tensor) -> dict:
        plans = self.ctx["plans"]
        out, k = {}, 0
        a = action.detach().cpu().numpy()
        for c, pl in enumerate(plans):
            cur = list(pl[1] if pl[1] is not None else pl[0])
            n = len(pl[0])
            dlt = a[k:k + n]
            k += n
            if np.any(dlt != 0):
                out[c] = [float(np.clip(x + y, 5.0, 60.0)) for x, y in zip(cur, dlt)]
        return out

    def predict_all(self, obs: GraphObs, action: Tensor) -> list[GraphObs]:
        return [self.predict(obs, action)]

    def predict(self, obs: GraphObs, action: Tensor) -> GraphObs:
        pred = self.predict_dirs(self._green_changes(action), 1)
        names = list(obs.feature_names.get("movement") or AIParams().obs.movement)
        mov_x = obs.mov_x.clone()
        d = obs.mov_in_edge.numpy()
        if self.edge_dir is not None:
            d = self.edge_dir[d]
        stor = np.maximum(self.topo.dir_storage[d], 1.0)
        for col, key, cur_key in (("stopped_m", "stopped_m", "occ_stopped_m"),
                                  ("moving_m", "moving_m", "occ_moving_m")):
            if col in names:
                c = names.index(col)
                cur = mov_x[:, c].numpy().astype(float)
                tot = np.bincount(d, cur, minlength=self.topo.n_dirs)[d]
                cnt = np.bincount(d, minlength=self.topo.n_dirs)[d]
                frac = np.where(tot > 0, cur / np.where(tot > 0, tot, 1), 1.0 / np.maximum(cnt, 1))
                mov_x[:, c] = torch.from_numpy((pred[key][d] * frac).astype(np.float32))
        if "occupancy_ratio" in names:
            mov_x[:, names.index("occupancy_ratio")] = torch.from_numpy(
                (pred["occ_m"][d] / stor).astype(np.float32))
        green_x = obs.green_x.clone()
        gnames = list(obs.feature_names.get("green") or AIParams().obs.green)
        if "green_s" in gnames:
            c = gnames.index("green_s")
            green_x[:, c] = (green_x[:, c] + action.to(green_x.dtype)).clamp(5.0, 60.0)
        return replace(obs, mov_x=mov_x, green_x=green_x)
