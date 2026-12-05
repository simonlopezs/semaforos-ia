"""
Worker process for parallel.py: holds some simulations and answers commands.

    <python> -m src.simulation.worker

Runs under any interpreter that can import the engine, CPython or PyPy:
the engine is pure Python and PyPy's JIT runs it 1.5–3× faster. The parent
(which may be CPython with torch/numpy) talks to it over stdin/stdout with
pickled (command, payload) tuples of plain data.

Commands:
  init    [spec dicts]               build the simulations      → [(obs, snapshot)]
  reset   [spec dicts]               same, replacing them       → [(obs, snapshot)]
  step    (seconds, [actions|None])  advance each one           → [(obs, window)]
  observe None                                                  → [(obs, snapshot)]
  run     (spec dict, seconds)       one batch run, kept apart  → window measures
  close   None                       exit
"""
from __future__ import annotations

import os
import pickle
import sys
import traceback

PROTOCOL = 4  # understood by every supported interpreter


def _observe_all(sim) -> list[dict]:
    queues = sim.metrics.queues()
    return [sim.observe(iid, queues) for iid in sim.signalised_ids]


def handle(sims: list, cmd: str, payload):
    from src.simulation.parallel import EnvSpec, build_sim

    if cmd in ("init", "reset"):
        sims[:] = [build_sim(EnvSpec(**s)) for s in payload]
        return [(_observe_all(s), s.metrics.snapshot()) for s in sims]
    if cmd == "step":
        seconds, actions = payload
        out = []
        for sim, acts in zip(sims, actions):
            if acts is not None:
                ids = sim.signalised_ids
                for k, stage in enumerate(acts):
                    if stage is not None:
                        sim.request_stage(ids[k], int(stage))
            sim.step(seconds)
            out.append((_observe_all(sim), sim.metrics.window()))
        return out
    if cmd == "observe":
        return [(_observe_all(s), s.metrics.snapshot()) for s in sims]
    if cmd == "run":
        spec, seconds = payload
        sim = build_sim(EnvSpec(**spec))
        sim.step(seconds)
        out = sim.metrics.window()
        out["seed"] = spec.get("seed")
        return out
    raise ValueError(f"unknown command {cmd!r}")


def main() -> None:
    inp = sys.stdin.buffer
    out = sys.stdout.buffer
    sys.stdout = sys.stderr  # stray prints must not corrupt the protocol
    sims: list = []
    while True:
        try:
            cmd, payload = pickle.load(inp)
        except EOFError:
            return
        if cmd == "close":
            return
        try:
            reply = ("ok", handle(sims, cmd, payload))
        except Exception:
            reply = ("error", traceback.format_exc())
        pickle.dump(reply, out, protocol=PROTOCOL)
        out.flush()


if __name__ == "__main__":
    # Run from the repo root so `src.` imports resolve
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    main()
