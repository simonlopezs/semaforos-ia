#!/usr/bin/env python3
"""
Stage E3: actor-critic with local merit (docs/arquitectura-red.md, «Entrenamiento E3»;
parameters A24–A28, `AIParams.e3`).

    nice -n 19 .venv/bin/python train_e3.py --name e3-a --processes 14
    nice -n 19 .venv/bin/python train_e3.py --name e3-a --resume
    ... --set e3.decision_pulses=2 --set e3.train_subset='"all"'

Starts from runs/e2-head-long (its config.json gives the architecture and the
predictor; theta.npy the weights and the reference policy of the KL term).
Output in runs/<name>/:

  config.json     AIParams + scenario + argv
  log.jsonl       one line per update: merit stats (RMS, split-half r, r vs the
                  predictor), critic r, losses, KL to E2, entropy, episode TTI B
                  of the sampled policy, seconds
  checkpoint.pt   learner state (policy, Adam, critic, scale), update count, rng
  theta.npy       current policy parameters (same layout as E2)
  eval.jsonl      every --eval-every updates (and at the start): the argmax policy on
                  seeds 2001–2005, c = 0 and 1, vs fixed / Webster / CMA-ES (the
                  Evaluator of train_es.py, same format)
  baselines.json  cache of the fixed-plan runs (copied from the start run if present)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import torch

from src.ai.e3 import E3Learner, collect_episode_packed, unpack_episode
from src.ai.env import Setup
from src.ai.es import _init_worker
from src.ai.params import AIParams
from train_es import Evaluator, summary_line


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--start", default="runs/e2-head-long", help="run dir with config.json and theta.npy")
    p.add_argument("--updates", type=int, default=None)
    p.add_argument("--processes", type=int, default=None)
    p.add_argument("--episodes", type=int, default=None, help="episodes per update")
    p.add_argument("--eval-every", type=int, default=5, help="updates between evaluations (0 = never)")
    p.add_argument("--no-initial-eval", action="store_true")
    p.add_argument("--set", action="append", default=[], metavar="SECTION.FIELD=JSON")
    p.add_argument("--out-root", default="runs")
    return p.parse_args()


def build_params(a, start: Path) -> AIParams:
    base = json.loads((start / "config.json").read_text())["params"]
    base.pop("e3", None)
    o = {k: dict(v) for k, v in base.items()}
    o["e3"] = {}
    if a.updates is not None:
        o["e3"]["updates"] = a.updates
    if a.processes is not None:
        o["e3"]["processes"] = a.processes
    if a.episodes is not None:
        o["e3"]["episodes_per_update"] = a.episodes
    for s in a.set:
        key, val = s.split("=", 1)
        sec, k = key.split(".", 1)
        o.setdefault(sec, {})[k] = json.loads(val)
    return AIParams.from_dict(o)


class _PoolHolder:
    """Lets train_es.Evaluator reuse our process pool."""

    def __init__(self, pool):
        self._pool = pool


def main() -> None:
    a = parse_args()
    out = Path(a.out_root) / a.name
    out.mkdir(parents=True, exist_ok=True)
    start = Path(a.start)
    setup = Setup()
    ck_path = out / "checkpoint.pt"
    if a.resume or ck_path.exists():
        ck = torch.load(ck_path, weights_only=False)
        params = AIParams.from_dict(ck["params"])
        if a.updates is not None:
            params.e3.updates = a.updates
        if a.processes is not None:
            params.e3.processes = a.processes
        theta_ref = np.load(ck["ref_path"]).astype(np.float64)
        learner = E3Learner(params, theta_ref, theta_ref)
        learner.load_state_dict(ck["learner"])
        update0 = ck["update"]
        rng = np.random.default_rng()
        rng.bit_generator.state = ck["rng"]
        ref_path = ck["ref_path"]
        log(f"resumed {out} at update {update0}")
    else:
        params = build_params(a, start)
        ref_path = str(start / "theta.npy")
        theta0 = np.load(ref_path).astype(np.float64)
        learner = E3Learner(params, theta0, theta0)
        update0 = 0
        rng = np.random.default_rng(params.e3.seed)
        n_train = sum(p.numel() for p in learner.net.parameters() if p.requires_grad)
        (out / "config.json").write_text(json.dumps({
            "params": params.to_dict(), "setup": setup.__dict__, "argv": sys.argv[1:], "start": str(start),
            "n_params": int(theta0.size), "n_trainable": int(n_train)}, indent=1, default=str))
        if (start / "baselines.json").exists() and not (out / "baselines.json").exists():
            shutil.copy(start / "baselines.json", out / "baselines.json")
        log(f"new run {out}: {theta0.size} parameters, {n_train} trainable ({params.e3.train_subset})")
    e3 = params.e3
    log("e3:", json.dumps(e3.__dict__, default=str))
    torch.set_num_threads(2)

    def new_pool():
        return ProcessPoolExecutor(max_workers=e3.processes, mp_context=mp.get_context("spawn"),
                                   initializer=_init_worker, initargs=(1,))

    holder = _PoolHolder(new_pool())
    ev = Evaluator(out, params, setup, e3.processes, holder)

    def collect(jobs: list[dict], u: int) -> list[dict]:
        """Episodes of one update. A worker that dies (a Rust panic aborts the process
        without a Python traceback) breaks the pool: rebuild it and retry each job that
        did not finish, once; a job that dies twice is dropped and logged."""
        done: dict[int, dict] = {}
        tries = {i: 0 for i in range(len(jobs))}
        while True:
            todo = [i for i in range(len(jobs)) if i not in done and tries[i] < 2]
            if not todo:
                break
            futs = {i: holder._pool.submit(collect_episode_packed, jobs[i]) for i in todo}
            broken = False
            for i, f in futs.items():
                try:
                    done[i] = unpack_episode(f.result())
                except BrokenProcessPool:
                    broken = True
                    tries[i] += 1
                    j = jobs[i]
                    log(f"upd {u} job {i} lost (worker died): seed {j['seed']} c {j['c']:.3f} "
                        f"rng_seed {j['rng_seed']} policy_seed {j['policy_seed']} try {tries[i]}")
                    with open(out / "failed_jobs.jsonl", "a") as fh:
                        fh.write(json.dumps({"update": u, "job": i, "try": tries[i],
                                             **{k: j[k] for k in ("seed", "c", "rng_seed", "policy_seed")}}) + "\n")
            if broken:
                holder._pool.shutdown(wait=False, cancel_futures=True)
                holder._pool = new_pool()
        lost = len(jobs) - len(done)
        if lost:
            log(f"upd {u}: {lost} job(s) dropped after 2 tries")
        return [done[i] for i in sorted(done)]
    if a.eval_every and update0 == 0 and not a.no_initial_eval:
        rec = ev.evaluate(learner.theta(), 0)
        log("EVAL update 0 (start):", summary_line(rec))

    def save(u: int) -> None:
        np.save(out / "theta.tmp.npy", learner.theta())
        os.replace(out / "theta.tmp.npy", out / "theta.npy")
        torch.save({"params": params.to_dict(), "learner": learner.state_dict(), "update": u,
                    "rng": rng.bit_generator.state, "ref_path": ref_path}, out / "checkpoint.tmp.pt")
        os.replace(out / "checkpoint.tmp.pt", ck_path)

    pd = params.to_dict()
    try:
        for u in range(update0, e3.updates):
            t0 = time.time()
            theta = learner.theta().tolist()
            jobs = [{"theta": theta, "seed": int(rng.integers(0, 2**31 - 1)),
                     "c": float(rng.uniform(*e3.curriculum)), "params": pd, "setup": setup.__dict__,
                     "rng_seed": int(rng.integers(0, 2**31 - 1)),
                     "policy_seed": int(rng.integers(0, 2**31 - 1))}
                    for _ in range(e3.episodes_per_update)]
            eps = collect(jobs, u)
            if not eps:
                raise RuntimeError(f"update {u}: every episode failed")
            t_col = time.time() - t0
            info = learner.update(eps)
            rec = {"update": u, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "tti_b_sampled": float(np.mean([e["tti_b_open"] for e in eps])),
                   "mean_abs_change_s": float(np.mean([e["mean_abs_change_s"] for e in eps])),
                   "branch_sims": int(sum(e["branch_sims"] for e in eps)),
                   "episode_wall_s": float(np.mean([e["wall_s"] for e in eps])),
                   "branch_s": float(np.mean([e["branch_s"] for e in eps])),
                   "collect_s": round(t_col, 1), "seconds": round(time.time() - t0, 1),
                   **{k: v for k, v in info.items()}}
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(rec, default=float) + "\n")
            del eps                       # free the batch before the next collection
            save(u + 1)
            log(f"upd {u:4d} pairs {info.get('n_pairs', 0):4d} merit rms {info.get('merit_rms', float('nan')):.0f} "
                f"split-half r {info.get('split_half_r', float('nan')):+.2f} r(pred) "
                f"{info.get('r_merit_vs_predictor', float('nan')):+.2f} critic r {info.get('critic_r_oos', float('nan')):+.2f}"
                f"{'*' if info.get('critic_used') else ''} pg {info.get('pg', 0):+.4f} kl {info.get('kl_last', 0):.4f} "
                f"ent {info.get('ent', 0):.3f} TTI B {rec['tti_b_sampled']:.3f} |dg| {rec['mean_abs_change_s']:.2f} "
                f"{rec['seconds']:.0f}s")
            if a.eval_every and (u + 1) % a.eval_every == 0:
                r = ev.evaluate(learner.theta(), u + 1)
                log(f"EVAL update {u + 1}:", summary_line(r))
    finally:
        holder._pool.shutdown()
    log("done")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
