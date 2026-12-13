"""
Model-predictive control with the mini-physics predictor (docs/arquitectura-red.md,
«Control predictivo (MPC)»). No training: every pulse, for each green of each
controller, the `Lookahead` (sub-network of `hops` around the controller's node, one
copy per option) predicts the local cost of every option holding the other greens
fixed, and the cheapest option is chosen.

    cost(option) = predicted delay (veh·s, queued vehicles integrated over the pulse,
                   sampled every `report_s`) in the region
                 + lambda_sb_s × Σ_dirs ramp(queue ratio) × (queued vehicles of the dir)

`ramp` goes from 0 at `PhysParams.spill_theta` to 1 at a full queue: a spillback costs
like `lambda_sb_s` s of delay of every vehicle of the affected queue (A31).

Coordinate descent (A32): round 1 holds the other greens at their current values; round
2 re-predicts with the first-round choice of every other green (the base run of the
network is redone with them, `GreyBoxEnsemble.rebase`, and the other stages of the same
controller are held at it, `Lookahead.run(hold=...)`).

Predictor (`params.mpc.predictor`, A34): "physics" (default) = the cost above; "greybox" =
the residual copies of the grey-box ensemble correct the state at the end of the horizon
on the dirs entering the controller's node, and the cost is built from that end state:
cost = stopped vehicles in the region x horizon_s (delay proxy) + lambda_sb x P(spillback)
x stopped vehicles (`_costs_greybox`). The residuals are the weights of build/predictor/.

    ctl = MPC(builder, params);  new_greens = ctl.decide(sim, greens);  ctl.after_step(sim)
"""
from __future__ import annotations

import time

import numpy as np

from src.ai.consequences import ConsequenceProvider
from src.ai.params import AIParams


class MPC:
    def __init__(self, builder, params: AIParams):
        self.params = params
        self.p = params.mpc
        self.env = params.env
        self.prov = ConsequenceProvider(builder, params)
        self.deltas = np.asarray(self.p.deltas, float)
        self.la = None
        self.times: list[float] = []
        self._pending = None            # diagnostic: predictions waiting for the realized state
        self.diag = {"now": [], "real": [], "phys": [], "corr": []}
        self.chosen_idx: list[np.ndarray] = []   # option index per green, per pulse

    # -- cost of every copy ----------------------------------------------
    def _costs(self, gb, hold: dict | None) -> np.ndarray:
        if self.p.predictor == "greybox":
            return self._costs_greybox(gb, hold)
        p, la = self.p, self.la
        dt = gb.p.dt
        n = int(round(180 / dt))
        h = int(p.horizon_pulses)
        every = max(1, int(round(p.report_s / dt)))
        ctx = gb.ctx
        base_rec = {k: ctx["base"][k][:h * n] for k in ("inflow", "allow")}
        out = la.run(ctx["state"], ctx["sig"], ctx["plans"], ctx["base_g"][:h * n], base_rec, every, hold=hold)
        reps = out["reports"][:h * n // every]
        C = len(la.copies)
        nd = la.union.n_dirs
        delay = np.zeros(C)
        qdir = np.zeros(nd)
        ratio = np.zeros(nd)
        for r in reps:
            delay += np.bincount(la.u_copy_mv, r["queued"], minlength=C) * (every * dt)
            qdir += np.bincount(la.union.mv_from, r["queued"], minlength=nd) / len(reps)
            ratio = np.maximum(ratio, r["spill_ratio"])
        th = gb.p.spill_theta
        ramp = np.clip((ratio - th) / max(1.0 - th, 1e-6), 0.0, 1.0)
        spill = np.bincount(la.u_copy_dir, ramp * qdir, minlength=C) * self.p.lambda_sb_s
        return delay + spill

    def _costs_greybox(self, gb, hold: dict | None) -> np.ndarray:
        """Cost from the end-of-horizon state corrected by the residual ensemble (A34).

        The residuals correct the stopped metres / spillback of a dir at the END of the
        horizon (not an integral), so the delay is proxied by the queue at the end held
        over the horizon: stopped vehicles x horizon seconds, summed over the dirs of the
        region (stopped metres / `fp_stopped`). On the dirs entering the controller's node
        the stopped metres are the mean of the residual copies and the spillback term is
        lambda_sb x P(spillback) x stopped vehicles; on the other dirs of the region (the
        residuals were not trained there) the physics value and the A31 ramp are used."""
        import torch
        from src.ai.predictor import RESID_SCALE_M, DirFeatures
        p, la, gp = self.p, self.la, gb.p
        n = int(round(180 / gp.dt))
        h = int(p.horizon_pulses)
        base_rec = {k: gb.ctx["base"][k][:h * n] for k in ("inflow", "allow")}
        out = la.run(gb.ctx["state"], gb.ctx["sig"], gb.ctx["plans"], gb.ctx["base_g"][:h * n], base_rec, n,
                     hold=hold)
        rep = out["reports"][h - 1]
        t = gb.topo
        C = len(la.copies)
        stop = np.asarray(rep["stopped_m"], float).copy()
        ratio = np.asarray(rep["spill_ratio"], float)
        th = gp.spill_theta
        pspill = np.clip((ratio - th) / max(1.0 - th, 1e-6), 0.0, 1.0)      # physics ramp (A31)
        incoming = t.dir_exit[la.u_dir] == t.ctrl_node[la.copy_ctrl][la.u_copy_dir]
        rows = np.nonzero(incoming & gb.feat.valid[la.u_dir])[0]
        d = la.u_dir[rows]
        gs = DirFeatures.green_share(la.union, out["g"][(h - 1) * n: h * n], out["share"], len(la.u_dir))[rows]
        x = np.concatenate([gb.feat.static[d], gb.ctx["state_feat"][d],
                            DirFeatures.phys_block({k: rep[k][rows] for k in
                                                    ("stopped_m", "moving_m", "occ_m", "spill_ratio")},
                                                   gb.ctx["occ"][d], gs)], axis=1)
        xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        with torch.no_grad():
            res = torch.stack([m(xt) for m in gb.by_h[h]]).numpy()
        stop[rows] = np.maximum(rep["stopped_m"][rows][None] + RESID_SCALE_M * res[..., 0], 0.0).mean(0)
        pspill[rows] = (1.0 / (1.0 + np.exp(-res[..., 2]))).mean(0)
        veh = stop / gp.fp_stopped
        cost = np.bincount(la.u_copy_dir, veh, minlength=C) * (h * 180.0)
        return cost + np.bincount(la.u_copy_dir, pspill * veh, minlength=C) * p.lambda_sb_s

    def _argmin(self, cost: np.ndarray, cur: list) -> list:
        la = self.la
        by: dict = {}
        for k, (c, j, o) in enumerate(la.copies):
            by.setdefault((c, j), []).append((k, o))
        out = [list(g) for g in cur]
        idx = [np.full(len(g), len(self.deltas) // 2) for g in cur]
        for (c, j), lst in by.items():
            ks = np.array([k for k, _ in lst])
            os_ = np.array([o for _, o in lst])
            key = cost[ks] + 1e-6 * np.abs(self.deltas[os_])      # ties: the smaller change
            o = int(os_[int(np.argmin(key))])
            out[c][j] = float(np.clip(cur[c][j] + self.deltas[o], self.env.min_green_s, self.env.max_green_s))
            idx[c][j] = o
        self.chosen_idx.append(np.concatenate(idx))
        return out

    def decide(self, sim, greens: list) -> list:
        """New greens per controller (same order as `greens`)."""
        t0 = time.time()
        p = self.p
        gb = self.prov.bind(sim, int(p.horizon_pulses))
        if self.la is None:
            from src.simulation.mini_physics import Lookahead
            self.la = Lookahead(gb.topo, gb.net, gb.p, self.deltas, p.hops).build(
                [len(pl[0]) for pl in gb.ctx["plans"]])
        cur = [list(g) for g in greens]
        multi = {c for c, g in enumerate(cur) if len(g) >= 2}
        new = cur
        for rnd in range(int(p.rounds)):
            if rnd > 0:
                gb.rebase({c: new[c] for c in multi if new[c] != cur[c]})
            cost = self._costs(gb, None if rnd == 0 else {c: new[c] for c in multi})
            new = self._argmin(cost, cur)
            new = [g if c in multi else cur[c] for c, g in enumerate(new)]
        if p.diagnose:
            ch = {c: new[c] for c in multi if new[c] != cur[c]}
            pred = gb.predict_dirs(ch, 1)
            ds = gb.ctx["snap"]["ds"]
            self._pending = (np.asarray(ds["occ_stopped_m"], float), pred["physics"]["stopped_m"].copy(),
                             pred["stopped_m"].copy())
        self.times.append(time.time() - t0)
        return new

    def after_step(self, sim) -> None:
        """Call after the pulse has been simulated: pairs the prediction with the realized state."""
        if self._pending is None:
            return
        now, phys, corr = self._pending
        self._pending = None
        real = np.asarray(sim.dir_stats()["occ_stopped_m"], float)
        for k, v in zip(("now", "real", "phys", "corr"), (now, real, phys, corr)):
            self.diag[k].append(v)

    def summary(self) -> dict:
        """Timing and the error of the predicted stopped metres per dir (of the chosen plan)."""
        out = {"decide_s_mean": float(np.mean(self.times)) if self.times else 0.0,
               "decide_s_max": float(np.max(self.times)) if self.times else 0.0,
               "n_decisions": len(self.times)}
        if self.diag["real"]:
            d = {k: np.concatenate(v) for k, v in self.diag.items()}
            dy = d["real"] - d["now"]
            for name in ("now", "phys", "corr"):
                e = d[name] - d["real"]
                out[f"mae_{name}"] = float(np.abs(e).mean())
                out[f"bias_{name}"] = float(e.mean())
                if name != "now":
                    dp = d[name] - d["now"]
                    out[f"r_change_{name}"] = float(np.corrcoef(dp, dy)[0, 1]) if dp.std() > 0 and dy.std() > 0 else 0.0
            out["real_change_abs"] = float(np.abs(dy).mean())
        return out
