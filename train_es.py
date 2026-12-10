#!/usr/bin/env python3
"""
Stage E2: OpenAI-ES on the TrafficNet in the Rust simulator (Aguirre / Ruta 5).

    nice -n 19 .venv/bin/python train_es.py --name e2-a --population 32 --processes 12
    nice -n 19 .venv/bin/python train_es.py --name e2-a --resume          # continue
    ... --set arch.share_round_weights=true --set world.curriculum_generations=150

Everything numeric comes from src/ai/params.py (AIParams); the flags below and
`--set section.field=value` (JSON value) override it. Output in runs/<name>/:

  config.json     AIParams + scenario of this run (the checkpoint keeps its own)
  log.jsonl       one line per generation (fitness of the population, center, c, seconds)
  checkpoint.pkl  full state, every generation; theta.npy = current parameters
  eval.jsonl      every --eval-every generations (and at the start): the mean policy
                  (argmax) on fixed seeds never used in training, against the current
                  fixed plan and the CMA-ES fixed plan (same seeds), at c = 0 and c = 1
  baselines.json  cache of the fixed-plan runs (do not depend on the network)
  (console output: the journal of the unit, `journalctl --user -u semaforos-es`)

Fitness = -(total delay + entry wait of the 60-min episode, vehicle-hours), the
same objective as TTI B (A10). Eval seeds 2001..2005 (CMA-ES trained on >= 5000,
noise 1..N, validation 1001..1010; ES seeds are random in 0..2^31).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from src.ai.env import Setup, evaluate, run_episode
from src.ai.es import ESTrainer, _init_worker
from src.ai.model import TrafficNet, get_flat
from src.ai.params import AIParams

CMA_JSON = Path("results/cmaes-fixed-plan-aguirre-rust.json")
EVAL_SEEDS = [2001, 2002, 2003, 2004, 2005]
EVAL_C = [0.0, 1.0]
KEYS = ["fitness", "tti_b", "tti_a", "pti", "spillback_s", "completed_trips", "mean_abs_change_s"]


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--resume", action="store_true", help="continue runs/<name> (config from its checkpoint)")
    p.add_argument("--generations", type=int, default=None)
    p.add_argument("--population", type=int, default=None)
    p.add_argument("--sigma", type=float, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--processes", type=int, default=None)
    p.add_argument("--episodes-per-eval", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--hidden", type=int, default=None)
    p.add_argument("--share-round-weights", action="store_true")
    p.add_argument("--keep-bonus", type=float, default=None)
    p.add_argument("--curriculum-start", type=float, default=None)
    p.add_argument("--curriculum-generations", type=int, default=None)
    p.add_argument("--curriculum-mode", choices=("linear", "fixed"), default=None)
    p.add_argument("--eval-every", type=int, default=10, help="generations between evaluations (0 = never)")
    p.add_argument("--set", action="append", default=[], metavar="SECTION.FIELD=JSON")
    p.add_argument("--out-root", default="runs")
    return p.parse_args()


def build_params(a: argparse.Namespace) -> AIParams:
    o: dict = {}

    def put(sec, k, v):
        if v is not None:
            o.setdefault(sec, {})[k] = v

    put("es", "generations", a.generations)
    put("es", "population", a.population)
    put("es", "sigma", a.sigma)
    put("es", "lr", a.lr)
    put("es", "processes", a.processes)
    put("es", "episodes_per_eval", a.episodes_per_eval)
    put("es", "seed", a.seed)
    put("arch", "hidden", a.hidden)
    if a.share_round_weights:
        put("arch", "share_round_weights", True)
    put("env", "keep_bonus", a.keep_bonus)
    put("world", "curriculum_start", a.curriculum_start)
    put("world", "curriculum_generations", a.curriculum_generations)
    put("world", "curriculum_mode", a.curriculum_mode)
    for s in a.set:
        key, val = s.split("=", 1)
        sec, k = key.split(".", 1)
        o.setdefault(sec, {})[k] = json.loads(val)
    return AIParams.from_dict(o)


# ---------------------------------------------------------------------------
# evaluation of the mean policy
# ---------------------------------------------------------------------------

def load_cma_plan() -> tuple[list | None, str]:
    if not CMA_JSON.exists():
        return None, ""
    d = json.loads(CMA_JSON.read_text())
    plan = [list(map(float, d["greens"][i])) for i in d["node_ids"]]
    return plan, hashlib.md5(json.dumps(plan).encode()).hexdigest()[:8]


def eval_job(job: dict) -> dict:
    """Module level for the process pool. kind: net | fixed | cma | cma_warm."""
    torch.set_num_threads(1)
    params = AIParams.from_dict(job["params"])
    setup = Setup.from_dict(job["setup"])
    kind, plan = job["kind"], job.get("plan")
    kw = dict(seed=job["seed"], curriculum=job["c"], params=params, setup=setup)
    if kind == "net":
        r = run_episode(np.asarray(job["theta"]), **kw)
    elif kind == "fixed":
        r = run_episode(None, **kw)
    elif kind == "cma":              # fixed plan set after the warm-up (same start as the net)
        r = run_episode(None, plan=plan, **kw)
    elif kind == "cma_warm":         # as the CMA-ES optimizer ran it: plan also during warm-up
        r = run_episode(None, plan=plan, warm_plan=plan, **kw)
    else:
        raise ValueError(kind)
    return {"job": {k: job[k] for k in ("kind", "seed", "c")}, **r}


def _mean(rows: list[dict]) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in KEYS}


class Evaluator:
    def __init__(self, out_dir: Path, params: AIParams, setup: Setup, processes: int, trainer=None):
        self.dir, self.params, self.setup, self.processes = out_dir, params, setup, processes
        self.trainer = trainer
        self.cma, self.cma_id = load_cma_plan()
        self.cache_path = out_dir / "baselines.json"
        self.cache = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}

    def _jobs(self, kind: str, theta=None) -> list[dict]:
        return [{"kind": kind, "seed": s, "c": c, "theta": theta, "plan": self.cma,
                 "params": self.params.to_dict(), "setup": self.setup.__dict__}
                for c in EVAL_C for s in EVAL_SEEDS]

    def _run(self, jobs: list[dict]) -> list[dict]:
        pool = self.trainer._pool if self.trainer is not None else None
        own = pool is None
        if own:
            pool = ProcessPoolExecutor(max_workers=min(self.processes, len(jobs)),
                                       mp_context=mp.get_context("spawn"),
                                       initializer=_init_worker, initargs=(1,))
        try:
            return list(pool.map(eval_job, jobs))
        finally:
            if own:
                pool.shutdown()

    def baselines(self) -> dict:
        kinds = ["fixed"] + (["cma", "cma_warm"] if self.cma else [])
        todo = [j for k in kinds for j in self._jobs(k)
                if f"{k}:{self.cma_id if k.startswith('cma') else ''}:{j['seed']}:{j['c']}" not in self.cache]
        if todo:
            log(f"eval: baselines, {len(todo)} episodes")
            for j, r in zip(todo, self._run(todo)):
                k = j["kind"]
                self.cache[f"{k}:{self.cma_id if k.startswith('cma') else ''}:{j['seed']}:{j['c']}"] = r
            self.cache_path.write_text(json.dumps(self.cache))
        return self.cache

    def evaluate(self, theta: np.ndarray, generation: int) -> dict:
        t0 = time.time()
        cache = self.baselines()
        net = self._run(self._jobs("net", theta.tolist()))
        rec: dict = {"generation": generation, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "seeds": EVAL_SEEDS, "cma_gen_plan": self.cma_id}
        for c in EVAL_C:
            rows = {"net": [r for r in net if r["job"]["c"] == c]}
            for k in ("fixed", "cma", "cma_warm"):
                rr = [cache.get(f"{k}:{self.cma_id if k.startswith('cma') else ''}:{s}:{c}")
                      for s in EVAL_SEEDS]
                if all(x is not None for x in rr):
                    rows[k] = rr
            out = {k: _mean(v) for k, v in rows.items()}
            fit = {k: np.array([r["fitness"] for r in sorted(v, key=lambda r: r["seed"])])
                   for k, v in rows.items()}
            for ref in ("fixed", "cma", "cma_warm"):
                if ref in fit:       # delay change in %, paired by seed (negative = the net is better)
                    d = (-fit["net"] / -fit[ref] - 1.0) * 100.0
                    out[f"net_vs_{ref}_pct"] = {"mean": float(d.mean()),
                                                "se": float(d.std(ddof=1) / np.sqrt(len(d))),
                                                "wins": int((d < 0).sum())}
            rec[f"c{c:g}"] = out
        rec["seconds"] = round(time.time() - t0, 1)
        with open(self.dir / "eval.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec


def summary_line(rec: dict) -> str:
    parts = []
    for c in EVAL_C:
        r = rec[f"c{c:g}"]
        s = f"c={c:g}: net delay {-r['net']['fitness']:.1f} veh-h, TTI B {r['net']['tti_b']:.3f}"
        for ref in ("fixed", "cma"):
            if f"net_vs_{ref}_pct" in r:
                d = r[f"net_vs_{ref}_pct"]
                s += f" | vs {ref} {d['mean']:+.1f}% (se {d['se']:.1f}, wins {d['wins']}/{len(EVAL_SEEDS)})"
        parts.append(s)
    return " ;; ".join(parts)


# ---------------------------------------------------------------------------

def main() -> None:
    a = parse_args()
    out = Path(a.out_root) / a.name
    out.mkdir(parents=True, exist_ok=True)
    setup = Setup()
    payload_params: dict = {}

    def payload(gen: int, k: int) -> dict:
        return {"params": payload_params, "setup": setup.__dict__}

    if a.resume or (out / "checkpoint.pkl").exists():
        tr = ESTrainer.resume(out, evaluate, payload=payload)
        params = tr.params
        if a.generations is not None:
            params.es.generations = a.generations
        if a.processes is not None:
            params.es.processes = a.processes
        tr.es = params.es
        log(f"resumed {out} at generation {tr.generation}")
    else:
        params = build_params(a)
        torch.manual_seed(params.es.seed)
        theta0 = get_flat(TrafficNet(params)).numpy().astype(np.float64)
        params.es.checkpoint_every = 1
        tr = ESTrainer(evaluate, theta0, params, out_dir=out, payload=payload)
        (out / "config.json").write_text(json.dumps({"params": params.to_dict(), "setup": setup.__dict__,
                                                     "argv": sys.argv[1:], "n_params": int(theta0.size)},
                                                    indent=1))
        log(f"new run {out}: {theta0.size} parameters")
    params.es.checkpoint_every = 1
    payload_params.update(params.to_dict())
    log("config:", json.dumps({"es": params.es.__dict__, "arch": params.arch.__dict__,
                               "world": {k: getattr(params.world, k) for k in
                                         ("curriculum_start", "curriculum_mode", "curriculum_generations")},
                               "keep_bonus": params.env.keep_bonus}, default=str))

    ev = Evaluator(out, params, setup, params.es.processes, tr)
    every = a.eval_every
    if every and tr.generation == 0:
        rec = ev.evaluate(tr.theta, 0)
        log("EVAL gen 0 (initial net):", summary_line(rec))

    def cb(rec: dict) -> None:
        g = rec["generation"] + 1
        log(f"gen {rec['generation']:4d} c={rec['curriculum']:.2f} fit mean {rec['fitness_mean']:.1f} "
            f"max {rec['fitness_max']:.1f} center {rec['center_fitness']:.1f} "
            f"|g| {rec['grad_norm']:.3f} |theta| {rec['theta_norm']:.1f} {rec['seconds']:.0f}s")
        if every and g % every == 0:
            r = ev.evaluate(tr.theta, g)
            log(f"EVAL gen {g}:", summary_line(r))

    n = params.es.generations
    todo = max(0, n - tr.generation)
    log(f"training {todo} generations (to {n})")
    tr.train(todo, callback=cb)
    if every and tr.generation % every:
        r = ev.evaluate(tr.theta, tr.generation)
        log(f"EVAL final gen {tr.generation}:", summary_line(r))
    log("done")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
