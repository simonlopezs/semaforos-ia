#!/usr/bin/env python3
"""
Stage E2: OpenAI-ES on the TrafficNet in the Rust simulator (Aguirre / Ruta 5).

    nice -n 19 .venv/bin/python train_es.py --name e2-b --population 46 --processes 10 \
        --set predictor.use=true --set predictor.horizon_pulses=2
    nice -n 19 .venv/bin/python train_es.py --name e2-b --resume          # continue
    ... --set arch.share_round_weights=true --set world.curriculum_generations=150

Everything numeric comes from src/ai/params.py (AIParams); the flags below and
`--set section.field=value` (JSON value) override it. Output in runs/<name>/:

  config.json     AIParams + scenario of this run (the checkpoint keeps its own)
  log.jsonl       one line per generation (fitness of the population, center, c, seconds)
  checkpoint.pkl  full state, every generation; theta.npy = current parameters
  eval.jsonl      every --eval-every generations (and at the start): the mean policy
                  (argmax) on fixed seeds never used in training, against the current
                  fixed plan, Webster and the best CMA-ES fixed plan available (same
                  seeds), at c = 0 and c = 1; TTI B open (the objective), TTI A open,
                  PTI, trips, virtual backlog, spillback, delay
  baselines.json  cache of the fixed-plan runs (do not depend on the network)
  (console output: the journal of the unit, `journalctl --user -u semaforos-es`)

Fitness = -TTI B open of the 60-min episode (`tti_total_open` of the Rust core: finished
trips + trips under way + requests waiting to enter, virtual backlog included; A10, see
src/ai/env.py). Eval seeds 2001..2005 (CMA-ES trained on >= 5000,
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

from src.ai.env import Setup, evaluate_info as evaluate, plan_from_json, run_episode
from src.ai.es import ESTrainer, _init_worker
from src.ai.model import TrafficNet, get_flat, trainable_mask
from src.ai.params import AIParams

CMA_JSON = Path("results/cmaes-fixed-plan-aguirre-rust.json")
WEBSTER_JSON = Path("results/controls-la-serena-aguirre-ruta5-rust-g5-60.json")
EVAL_SEEDS = [2001, 2002, 2003, 2004, 2005]
EVAL_C = [0.0, 1.0]
KEYS = ["fitness", "tti_b_open", "tti_a_open", "tti_b", "tti_a", "pti", "spillback_s", "completed_trips",
        "virtual_backlog", "entry_backlog", "delay_veh_h", "mean_abs_change_s"]
PLAN_KINDS = ("cma", "webster")      # fixed plans set right after the warm-up (same start as the net)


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
    p.add_argument("--train-subset", choices=("all", "head"), default=None,
                   help="head: ES only on the decider head (ctx, scorer, option emb/bias); the rest stays frozen")
    p.add_argument("--max-delta", type=int, default=None, help="option range per green and pulse, s (A29: 15)")
    p.add_argument("--step", type=int, default=None, help="option step, s (A29: 5)")
    p.add_argument("--eval-every", type=int, default=10, help="generations between evaluations (0 = never)")
    p.add_argument("--init-weights", default=None, metavar="PATH",
                   help="theta.npy (or its directory) of pretrain_imitation.py: ES starts from there")
    p.add_argument("--set", action="append", default=[], metavar="SECTION.FIELD=JSON")
    p.add_argument("--out-root", default="runs")
    p.add_argument("--city", default=None, help="network JSON (default: Aguirre v1, the E2 scenario)")
    p.add_argument("--static-hour", type=int, default=None, help="hour of the static demand (default: the busiest)")
    p.add_argument("--webster", default=None, metavar="JSON",
                   help="compare_controls.py output with the Webster plan of the city (default: Aguirre)")
    p.add_argument("--cma", default=None, metavar="JSON",
                   help="CMA-ES fixed plan of the city; '' = none (default: Aguirre's)")
    return p.parse_args()


def setup_from_args(a: argparse.Namespace) -> Setup:
    kw = {}
    if a.city:
        kw["city"] = a.city
    if a.static_hour is not None:
        kw["static_hour"] = a.static_hour
    return Setup(**kw)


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
    put("es", "train_subset", a.train_subset)
    put("arch", "hidden", a.hidden)
    if a.share_round_weights:
        put("arch", "share_round_weights", True)
    put("env", "keep_bonus", a.keep_bonus)
    put("env", "max_delta_s", getattr(a, "max_delta", None))
    put("env", "step_s", getattr(a, "step", None))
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

def _plan_id(plan) -> str:
    return hashlib.md5(json.dumps(plan).encode()).hexdigest()[:8]


def load_cma_plan() -> tuple[list | None, str]:
    """Best plan of the running (or finished) CMA-ES: its current mean."""
    if not CMA_JSON.exists():
        return None, ""
    try:
        d = json.loads(CMA_JSON.read_text())
        plan = plan_from_json(d)
    except (ValueError, KeyError):       # being rewritten
        return None, ""
    return plan, _plan_id(plan)


def load_webster_plan() -> tuple[list, str]:
    plan = json.loads(WEBSTER_JSON.read_text())["webster_greens"]
    return plan, _plan_id(plan)


def eval_job(job: dict) -> dict:
    """Module level for the process pool. kind: net | fixed | cma | webster."""
    torch.set_num_threads(1)
    params = AIParams.from_dict(job["params"])
    setup = Setup.from_dict(job["setup"])
    kind, plan = job["kind"], job.get("plan")
    kw = dict(seed=job["seed"], curriculum=job["c"], params=params, setup=setup)
    if kind == "net":
        r = run_episode(np.asarray(job["theta"]), **kw)
    elif kind == "fixed":
        r = run_episode(None, **kw)
    elif kind in PLAN_KINDS:         # fixed plan set after the warm-up (same start as the net)
        r = run_episode(None, plan=plan, **kw)
    else:
        raise ValueError(kind)
    return {"job": {k: job[k] for k in ("kind", "seed", "c")}, **r}


def _mean(rows: list[dict]) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in KEYS}


class Evaluator:
    def __init__(self, out_dir: Path, params: AIParams, setup: Setup, processes: int, trainer=None):
        self.dir, self.params, self.setup, self.processes = out_dir, params, setup, processes
        self.trainer = trainer
        self.reload_plans()
        self.cache_path = out_dir / "baselines.json"
        self.cache = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}

    def reload_plans(self) -> None:
        """The CMA-ES plan changes while it runs: take the current one at each evaluation."""
        self.cma, self.cma_id = load_cma_plan()
        self.web, self.web_id = load_webster_plan()

    def plan_id(self, kind: str) -> str:
        return {"cma": self.cma_id, "webster": self.web_id}.get(kind, "")

    def _jobs(self, kind: str, theta=None) -> list[dict]:
        plan = {"cma": self.cma, "webster": self.web}.get(kind)
        return [{"kind": kind, "seed": s, "c": c, "theta": theta, "plan": plan,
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
        kinds = ["fixed", "webster"] + (["cma"] if self.cma else [])
        todo = [j for k in kinds for j in self._jobs(k)
                if f"{k}:{self.plan_id(k)}:{j['seed']}:{j['c']}" not in self.cache]
        if todo:
            log(f"eval: baselines, {len(todo)} episodes")
            for j, r in zip(todo, self._run(todo)):
                k = j["kind"]
                self.cache[f"{k}:{self.plan_id(k)}:{j['seed']}:{j['c']}"] = r
            self.cache_path.write_text(json.dumps(self.cache))
        return self.cache

    def evaluate(self, theta: np.ndarray, generation: int) -> dict:
        t0 = time.time()
        self.reload_plans()
        w_rob = self.params.mpc.robust_weight
        cache = self.baselines()
        net = self._run(self._jobs("net", theta.tolist()))
        rec: dict = {"generation": generation, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "seeds": EVAL_SEEDS, "cma_gen_plan": self.cma_id, "webster_plan": self.web_id}
        for c in EVAL_C:
            rows = {"net": [r for r in net if r["job"]["c"] == c]}
            for k in ("fixed", "webster", "cma"):
                rr = [cache.get(f"{k}:{self.plan_id(k)}:{s}:{c}") for s in EVAL_SEEDS]
                if all(x is not None for x in rr):
                    rows[k] = rr
            out = {k: _mean(v) for k, v in rows.items()}
            for k, v in rows.items():      # A30: J = mean + w (p90 - mean) of TTI B open over the eval seeds
                t = np.array([r["tti_b_open"] for r in v])
                out[k]["J"] = float(t.mean() + w_rob * (np.percentile(t, 90) - t.mean()))
            fit = {k: np.array([r["fitness"] for r in sorted(v, key=lambda r: r["seed"])])
                   for k, v in rows.items()}
            for ref in ("fixed", "webster", "cma"):
                if ref in fit:       # TTI B open change in %, paired by seed (negative = the net is better)
                    d = (-fit["net"] / -fit[ref] - 1.0) * 100.0
                    out[f"net_vs_{ref}_pct"] = {"mean": float(d.mean()),
                                                "se": float(d.std(ddof=1) / np.sqrt(len(d))),
                                                "wins": int((d < 0).sum()),
                                                "J_pct": float((out["net"]["J"] / out[ref]["J"] - 1.0) * 100.0)}
            rec[f"c{c:g}"] = out
        rec["seconds"] = round(time.time() - t0, 1)
        with open(self.dir / "eval.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec


def summary_line(rec: dict) -> str:
    parts = []
    for c in EVAL_C:
        r = rec[f"c{c:g}"]
        n = r["net"]
        s = (f"c={c:g}: net TTI B open {n['tti_b_open']:.3f} (A {n['tti_a_open']:.3f}, PTI {n['pti']:.1f}, "
             f"trips {n['completed_trips']:.0f}, vbacklog {n['virtual_backlog']:.0f}, spill {n['spillback_s']:.0f})")
        for ref in ("fixed", "webster", "cma"):
            if f"net_vs_{ref}_pct" in r:
                d = r[f"net_vs_{ref}_pct"]
                s += (f" | vs {ref} {d['mean']:+.1f}% (se {d['se']:.1f}, wins {d['wins']}/{len(EVAL_SEEDS)}, "
                      f"J {n['J']:.3f} vs {d['J_pct']:+.1f}%)")
        parts.append(s)
    return " ;; ".join(parts)


# ---------------------------------------------------------------------------

def main() -> None:
    a = parse_args()
    out = Path(a.out_root) / a.name
    out.mkdir(parents=True, exist_ok=True)
    global CMA_JSON, WEBSTER_JSON
    if a.webster:
        WEBSTER_JSON = Path(a.webster)
    if a.cma is not None:
        CMA_JSON = Path(a.cma) if a.cma else Path("/nonexistent-cma.json")
    setup = setup_from_args(a)
    cfg_path = out / "config.json"
    if a.resume and cfg_path.exists():        # a resumed run keeps its scenario and reference plans
        c0 = json.loads(cfg_path.read_text())
        setup = Setup.from_dict(c0["setup"])
        if c0.get("webster"):
            WEBSTER_JSON = Path(c0["webster"])
        CMA_JSON = Path(c0["cma"]) if c0.get("cma") else Path("/nonexistent-cma.json")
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
        if a.init_weights:
            wp = Path(a.init_weights)
            w0 = np.load(wp / "theta.npy" if wp.is_dir() else wp).astype(np.float64)
            if w0.shape != theta0.shape:
                raise SystemExit(f"--init-weights has {w0.size} parameters, the net {theta0.size}: "
                                 "use the same architecture flags as the pretraining")
            theta0 = w0
            log(f"initial weights from {wp}")
        params.es.checkpoint_every = 1
        mask = trainable_mask(TrafficNet(params), params.es.train_subset)
        n_train = theta0.size if mask is None else int(mask.sum())
        tr = ESTrainer(evaluate, theta0, params, out_dir=out, payload=payload, mask=mask)
        (out / "config.json").write_text(json.dumps({"params": params.to_dict(), "setup": setup.__dict__,
                                                     "argv": sys.argv[1:], "n_params": int(theta0.size),
                                                     "webster": str(WEBSTER_JSON),
                                                     "cma": str(CMA_JSON) if CMA_JSON.exists() else "",
                                                     "n_trainable": n_train, "train_subset": params.es.train_subset},
                                                    indent=1))
        log(f"new run {out}: {theta0.size} parameters, {n_train} trainable ({params.es.train_subset})")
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
        log(f"gen {rec['generation']:4d} c={rec['curriculum']:.2f} fit mean {rec['fitness_mean']:.3f} "
            f"max {rec['fitness_max']:.3f} center {rec['center_fitness']:.3f} "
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
