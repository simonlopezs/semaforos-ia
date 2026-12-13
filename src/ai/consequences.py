"""
The predictor hooked to the decider (docs/arquitectura-red.md, «Entrenamiento E2»).

Each pulse, before the decision, `ConsequenceProvider.tensor(sim, b)` returns
the consequences of every option of every green, [G, n_options, k], from
`GreyBoxEnsemble` (mini physics + residual copies in build/predictor/),
`params.predictor.horizon_pulses` pulses ahead (the option held for all of
them) and with the spread between the copies as uncertainty
(`consequence_features`). The tensor goes to `TrafficNet(obs, memory, consequences=...)`.

Switch: `params.predictor.use` (False = zeros, as in run e2-a).

What the predictor needs besides the simulator state (all from the same
information the network gets, nothing from the future):
  - the physics parameters, the residual copies and the training-time priors
    (source rate, sink share, travel time per street) of build/predictor/:
    calibration.json, residual.pt, online-prior.npz (built once from the
    training episodes of the study: `python -m src.ai.consequences`);
  - source/sink rates: EMA of the counters of the run (`Rates`), starting
    at the prior; turning shares from the ObsBuilder's matrix.

The ensemble (physics net, look-ahead copies) is built once per process.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch

from src.ai.params import AIParams
from src.ai.predictor import GreyBoxEnsemble, ResidualMLP, consequence_features, dir_kinds
from src.simulation.mini_physics import PhysParams, build_net
from src.simulation.turning import BINS, counter_delta

DIR = Path("build/predictor")
PRIOR = DIR / "online-prior.npz"
PULSE = 180.0


def _phys_params() -> PhysParams:
    d = json.loads((DIR / "calibration.json").read_text())["params"]
    d["turn_sat"] = tuple(d["turn_sat"])
    return PhysParams(**d)


def _members() -> dict:
    ck = torch.load(DIR / "residual.pt", weights_only=False)
    out = {}
    for h, sds in ck["models"].items():
        out[int(h)] = []
        for sd in sds:
            m = ResidualMLP(ck["n_in"])
            m.load_state_dict(sd)
            m.eval()
            out[int(h)].append(m)
    return out


def build_prior() -> None:
    """Priors of the study's training episodes (rates and travel times)."""
    import turning_analysis as ta
    from src.simulation.mini_physics import calibrate_travel_time
    topo = ta.topology()
    train = ta.load("train")
    for p in sorted(Path("build/turning-extra").glob("train-*.pkl")):
        with open(p, "rb") as f:
            train.append(pickle.load(f))
    T = sum(e["snaps"][-1]["time"] - e["snaps"][0]["time"] for e in train)

    def tot(key):
        return sum(np.asarray(e["snaps"][-1]["counters"][key], float)
                   - np.asarray(e["snaps"][0]["counters"][key], float) for e in train)

    src = tot("spawned") / T
    sink = np.clip(tot("left") / np.maximum(tot("entered") + tot("spawned"), 1), 0, 1)
    tt = calibrate_travel_time(topo, train, _phys_params())
    np.savez(PRIOR, src=src, sink=sink, tt=tt)
    print("wrote", PRIOR, len(train), "episodes")


class Rates:
    """Demand appearing on each dir and share of trips ending on it: EMA of
    the counters mixed with the prior (turning_analysis.Rates, same rule)."""

    def __init__(self, prior_src, prior_sink, half_life=600.0, t0=600.0, n0=30.0):
        self.ps, self.pk = prior_src, prior_sink
        self.hl, self.t0, self.n0 = half_life, t0, n0
        self.cnt = np.zeros_like(prior_src)
        self.T = 0.0
        self.left = np.zeros_like(prior_src)
        self.inn = np.zeros_like(prior_src)

    def update(self, d: dict, secs: float) -> None:
        k = 0.5 ** (secs / self.hl)
        self.cnt = self.cnt * k + d["spawned"]
        self.T = self.T * k + secs
        self.left = self.left * k + d["left"]
        self.inn = self.inn * k + d["entered"] + d["spawned"]

    def src(self):
        return (self.cnt + self.ps * self.t0) / (self.T + self.t0)

    def sink(self):
        return np.clip((self.left + self.pk * self.n0) / (self.inn + self.n0), 0, 1)


_STATIC: dict = {}      # per process: ensemble + prior


def _static(b) -> dict:
    """GreyBoxEnsemble of this network, once per process."""
    key = (b.topo.n_dirs, b.topo.n_mv)
    if _STATIC.get("key") != key:
        if not PRIOR.exists():
            build_prior()
        pr = np.load(PRIOR)
        p = _phys_params()
        net = build_net(b.topo, b.export, p, pr["tt"])
        gb = GreyBoxEnsemble(b.topo, net, p, dir_kinds(b.topo, b.export), _members(),
                             edge_dir=b.edge_dir)
        _STATIC.clear()
        _STATIC.update(key=key, gb=gb, src=pr["src"], sink=pr["sink"])
    return _STATIC


def snapshot(sim) -> dict:
    c = sim.core
    return {"time": c.time, "counters": sim.probe_counters(), "intent": sim.lane_intent(BINS),
            "ds": sim.dir_stats(), "sig": c.signal_state(), "plans": c.signal_plans()}


class ConsequenceProvider:
    """One per episode: rates and the previous snapshot are episode state."""

    def __init__(self, builder, params: AIParams):
        st = _static(builder)
        self.gb: GreyBoxEnsemble = st["gb"]
        self.rates = Rates(st["src"], st["sink"])
        self.params = params
        self.builder = builder
        self.prev: dict | None = None
        self._pulse = 0                    # pulses seen in this episode
        self._last: torch.Tensor | None = None
        torch.set_num_threads(1)

    def tensor(self, sim) -> torch.Tensor:
        """[G, n_options, k]; call once per pulse, before the decision."""
        pp = self.params.predictor
        k = max(1, int(getattr(pp, "every_pulses", 1)))
        n, self._pulse = self._pulse, self._pulse + 1
        if k > 1 and n % k and self._last is not None:
            return self._last              # skipped pulse (A22): reuse the last consequences
        self.bind(sim, int(pp.horizon_pulses))
        self._last = consequence_features(self.gb, None, self.params)
        return self._last

    def bind(self, sim, horizon: int) -> GreyBoxEnsemble:
        """Update the rates and bind the ensemble to the current state (once per
        pulse); `tensor` and the MPC both start here."""
        snap = snapshot(sim)
        if self.prev is not None:
            self.rates.update(counter_delta(self.prev["counters"], snap["counters"]),
                              snap["time"] - self.prev["time"])
        tm = self.builder.tm
        self.gb.bind(snap, self.prev, tm.lane_share(), tm.dir_share(), self.rates.src(),
                     self.rates.sink(), horizon=horizon)
        self.prev = snap
        return self.gb


if __name__ == "__main__":
    build_prior()
