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

Predictor: the physics only. The residual copies of the grey-box ensemble correct the
state at the end of the horizon on the incoming dirs (not a delay integral) and
`params.predictor.use` is False by default, so they do not enter the cost; they are
used only for the diagnostic (predicted vs realized stopped metres).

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
