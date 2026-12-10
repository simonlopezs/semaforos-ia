"""
From the Rust core to the `GraphObs` of one pulse (docs/arquitectura-red.md,
«Qué falta para conectarlo al simulador», point 1).

    b = ObsBuilder(sim, AIParams().obs)       # sim: RustSim; static part, once
    b.update_matrix(sim)                      # every pulse (and while warming up)
    obs = b.observe(sim, greens)              # greens[c] = current greens of controller c

The static graph is built from the network export (fast_export):
  nodes      every intersection (signalised or not);
  streets    directed streets with lanes (dir d with lanes > 0), -1 at the map border;
  movements  every (dir in, dir out) pair of the export, with its turning share;
  greens     the stages of the controllers, in Simulator.signalised_ids order
             (controller c, stage k -> green `green_offset[c] + k`), and the
             movements each one serves (grant bit k of the movement).

Dynamic features (names of params.obs, A8), all physical units; `GraphObs.normalized`
divides them by the scales:

  movement  stopped_m, moving_m        lane_intent (queue by lane, by distance bin) split
                                       over the movements with `turning.estimate_stock`
                                       (a shared lane by its lane share: nothing a camera
                                       could not see; the vehicle's real next movement is
                                       not read)
            occupancy_ratio            (stopped + moving m) / storage m of the lanes that
                                       allow the movement
            occupancy_trend            change of occupancy_ratio per minute since the
                                       previous pulse (0 at the first one)
            turn_intent_share          share of the approach's queue (metres) that is
                                       heading to this exit; the turning matrix when the
                                       approach is empty
            tail_to_upstream_m         dir_stats: distance from the longest queue's tail to
                                       the upstream box
            green_s                    greens of the stages that serve it (0 if unsignalised)
            lanes, storage_m           lanes allowing it; their storage (metres)
  edge      length_m, lanes, storage_m, occupied_frac, tail_to_upstream_m   (dir_stats)
  node      n_stages, cycle_s, signalised
  green     green_s, stage_pos, lost_s (yellow + all-red), green_share

Unknown feature names (a params list changed without this module) stay in 0.
`mov_turn` is the turning matrix by approach (`turning.TurningMatrix`, mixed
fast + slow memory; A19), fed with the probe counters each pulse.
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from src.ai.graph import GraphObs, empty_features
from src.ai.params import ObsParams
from src.simulation.fast_export import export_network
from src.simulation.turning import BINS, Topology, TurningMatrix, counter_delta, estimate_stock


def _t(a, dtype=torch.float32):
    return torch.as_tensor(np.asarray(a), dtype=dtype)


class ObsBuilder:
    def __init__(self, sim, obs_params: ObsParams | None = None, export: dict | None = None,
                 half_life_s: float = 600.0):
        self.obs_params = obs_params or ObsParams()
        e = export if export is not None else export_network(sim._shell)
        self.export = e
        topo = self.topo = Topology.from_export(e)
        self.half_life_s = half_life_s
        c = e["controllers"]
        self.n_ctrl = topo.n_ctrl
        ptr = c["stage_ptr"]
        self.n_stages = [ptr[i + 1] - ptr[i] for i in range(self.n_ctrl)]
        self.green_offset = [ptr[i] for i in range(self.n_ctrl)]
        self.n_greens = ptr[-1]
        self.min_green = np.array(c["min_green"], float)
        self.max_green = np.array(c["max_green"], float)

        # directed streets with lanes
        has = topo.dir_lanes > 0
        self.dir_edge = np.full(topo.n_dirs, -1, int)
        self.edge_dir = np.nonzero(has)[0]
        self.dir_edge[self.edge_dir] = np.arange(len(self.edge_dir))
        # movements: keep those whose two dirs have lanes (all, by construction)
        self.mv_keep = np.nonzero(has[topo.mv_from] & has[topo.mv_to])[0]
        self.mv_row = np.full(topo.n_mv, -1, int)
        self.mv_row[self.mv_keep] = np.arange(len(self.mv_keep))

        n_nodes = len(e["nodes"]["x"])
        self.n_nodes = n_nodes
        self.ctrl_node = topo.ctrl_node
        self.node_ctrl = np.full(n_nodes, -1, int)
        self.node_ctrl[topo.ctrl_node] = np.arange(self.n_ctrl)

        # lanes allowing each movement
        self.mv_lanes = np.bincount(topo.lm_mv, minlength=topo.n_mv).astype(float)
        frac = np.where(topo.dir_lanes[topo.mv_from] > 0,
                        self.mv_lanes / np.maximum(topo.dir_lanes[topo.mv_from], 1), 0.0)
        self.mv_storage = topo.dir_storage[topo.mv_from] * frac

        # greens: which movements each serves, grant bit k of the movement
        sg, sm = [], []
        for m in self.mv_keep:
            ctrl = int(topo.mv_ctrl[m])
            if ctrl < 0:
                continue
            for k in range(self.n_stages[ctrl]):
                if (int(topo.mv_grant[m]) >> k) & 1:
                    sg.append(self.green_offset[ctrl] + k)
                    sm.append(int(self.mv_row[m]))
        self.serve_green = np.array(sg, int)
        self.serve_mov = np.array(sm, int)
        self.serve_mov_full = self.mv_keep[self.serve_mov] if len(sm) else np.zeros(0, int)

        self.green_ctrl = np.repeat(np.arange(self.n_ctrl), self.n_stages)
        self.green_stage = np.concatenate([np.arange(n) for n in self.n_stages]) \
            if self.n_ctrl else np.zeros(0, int)
        self.lost = np.array(topo.ctrl_yellow, float) + np.array(topo.ctrl_all_red, float)

        self.tm = TurningMatrix(topo, half_life_s=half_life_s)
        self._prev_counters = None
        self._prev_occ = None
        self._prev_t = None
        self.feature_names = empty_features(self.obs_params)
        self._static = self._build_static(e)

    # ------------------------------------------------------------------
    def _build_static(self, e: dict) -> dict:
        topo = self.topo
        mk = self.mv_keep
        return dict(
            mov_node=_t(topo.mv_node[mk], torch.long),
            mov_in_edge=_t(self.dir_edge[topo.mv_from[mk]], torch.long),
            mov_out_edge=_t(self.dir_edge[topo.mv_to[mk]], torch.long),
            edge_src=_t(topo.dir_entry[self.edge_dir], torch.long),
            edge_dst=_t(topo.dir_exit[self.edge_dir], torch.long),
            green_node=_t(topo.ctrl_node[self.green_ctrl], torch.long) if self.n_ctrl
            else torch.zeros(0, dtype=torch.long),
            serve_green=_t(self.serve_green, torch.long),
            serve_mov=_t(self.serve_mov, torch.long),
        )

    # --- turning matrix ------------------------------------------------
    def reset_matrix(self, sim) -> None:
        self.tm = TurningMatrix(self.topo, half_life_s=self.half_life_s)
        self._prev_counters = sim.probe_counters()
        self._prev_matrix_t = sim.time
        self._prev_occ, self._prev_t = None, None

    def update_matrix(self, sim) -> None:
        """Feed the matrix with the crossings since the last call."""
        now = sim.probe_counters()
        t = sim.time
        if self._prev_counters is not None:
            delta = counter_delta(self._prev_counters, now)
            dt = t - getattr(self, "_prev_matrix_t", t)
            self.tm.update(self.tm.lm_counts_from(delta["crossed_lane"]), delta["crossed"], dt)
        self._prev_counters = now
        self._prev_matrix_t = t

    def snapshot_state(self) -> dict:
        """Dynamic state worth copying with a cloned simulator."""
        return {"tm": copy.deepcopy(self.tm), "counters": self._prev_counters,
                "t": getattr(self, "_prev_matrix_t", None),
                "occ": None if self._prev_occ is None else self._prev_occ.copy(),
                "occ_t": self._prev_t}

    def restore_state(self, st: dict) -> None:
        self.tm = copy.deepcopy(st["tm"])
        self._prev_counters = st["counters"]
        self._prev_matrix_t = st["t"]
        self._prev_occ = None if st["occ"] is None else st["occ"].copy()
        self._prev_t = st["occ_t"]

    # --- greens ----------------------------------------------------------
    def flat_greens(self, greens: list[list[float]]) -> np.ndarray:
        return np.array([g for row in greens for g in row], float)

    def split_greens(self, flat) -> list[list[float]]:
        flat = [float(x) for x in flat]
        return [flat[o:o + n] for o, n in zip(self.green_offset, self.n_stages)]

    # --- observation -------------------------------------------------------
    def observe(self, sim, greens: list[list[float]]) -> GraphObs:
        topo, op = self.topo, self.obs_params
        mk = self.mv_keep
        ds = sim.dir_stats()
        intent = sim.lane_intent(BINS)
        veh, met = estimate_stock(topo, intent, self.tm.lane_share())
        stopped = met[:, :, 1].sum(1)
        moving = met[:, :, 0].sum(1)
        occ_m = stopped + moving
        occ = np.where(self.mv_storage > 0, occ_m / np.maximum(self.mv_storage, 1e-9), 0.0)
        now = sim.time
        trend = np.zeros(topo.n_mv)
        if self._prev_occ is not None and now > self._prev_t:
            trend = (occ - self._prev_occ) / ((now - self._prev_t) / 60.0)
        self._prev_occ, self._prev_t = occ.copy(), now

        # share of the approach's queue heading to each exit
        tot_dir = np.bincount(topo.mv_from, occ_m, minlength=topo.n_dirs)
        share_q = np.where(tot_dir[topo.mv_from] > 0, occ_m / np.maximum(tot_dir[topo.mv_from], 1e-9),
                           0.0)
        mat = self.tm.dir_share("mixed")
        intent_share = np.where(tot_dir[topo.mv_from] > 0, share_q, mat)

        flat = self.flat_greens(greens)
        mv_green = np.zeros(topo.n_mv)
        if len(self.serve_green):
            np.add.at(mv_green, self.serve_mov_full, flat[self.serve_green])
        tail = np.asarray(ds["tail_to_upstream_m"], float)
        storage = np.asarray(ds["storage_m"], float)
        occupied = np.asarray(ds["occ_stopped_m"], float) + np.asarray(ds["occ_moving_m"], float)

        mov_vals = {
            "stopped_m": stopped, "moving_m": moving, "occupancy_ratio": occ,
            "occupancy_trend": trend, "turn_intent_share": intent_share,
            "tail_to_upstream_m": tail[topo.mv_from], "green_s": mv_green,
            "lanes": self.mv_lanes, "storage_m": self.mv_storage,
        }
        mov_x = self._columns(op.movement, mov_vals, len(mk), idx=mk)

        ed = self.edge_dir
        edge_vals = {
            "length_m": np.asarray(ds["length"], float), "lanes": np.asarray(ds["lanes"], float),
            "storage_m": storage,
            "occupied_frac": np.where(storage > 0, occupied / np.maximum(storage, 1e-9), 0.0),
            "tail_to_upstream_m": tail,
        }
        edge_x = self._columns(op.edge, edge_vals, len(ed), idx=ed)

        n_st = np.zeros(self.n_nodes)
        cycle = np.zeros(self.n_nodes)
        sig = np.zeros(self.n_nodes)
        gx_cycle = np.zeros(self.n_ctrl)
        for c in range(self.n_ctrl):
            n = self.n_stages[c]
            cyc = float(sum(greens[c])) + n * self.lost[c]
            gx_cycle[c] = cyc
            node = int(self.ctrl_node[c])
            n_st[node], cycle[node], sig[node] = n, cyc, 1.0
        node_x = self._columns(op.node, {"n_stages": n_st, "cycle_s": cycle, "signalised": sig},
                               self.n_nodes)

        G = self.n_greens
        gc, gs = self.green_ctrl, self.green_stage
        denom = np.maximum(np.array(self.n_stages)[gc] - 1, 1) if G else np.zeros(0)
        green_vals = {
            "green_s": flat, "stage_pos": gs / denom if G else np.zeros(0),
            "lost_s": self.lost[gc] if G else np.zeros(0),
            "green_share": flat / np.maximum(gx_cycle[gc], 1e-9) if G else np.zeros(0),
        }
        green_x = self._columns(op.green, green_vals, G)

        obs = GraphObs(mov_x=mov_x, node_x=node_x, edge_x=edge_x, green_x=green_x,
                       mov_turn=_t(mat[mk]), feature_names=self.feature_names, **self._static)
        return obs

    @staticmethod
    def _columns(names: dict, vals: dict, n: int, idx=None) -> torch.Tensor:
        out = np.zeros((n, len(names)), np.float32)
        for j, name in enumerate(names):
            v = vals.get(name)
            if v is None:
                continue          # feature not provided: stays 0
            v = np.asarray(v, float)
            out[:, j] = v[idx] if idx is not None else v
        return torch.from_numpy(out)


# Features of params.obs this module does not fill (documented, left at 0): none
# today. If A8 gains one, add it to the dicts above or it stays 0.
