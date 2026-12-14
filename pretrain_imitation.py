#!/usr/bin/env python3
"""
Warm start of the TrafficNet by imitation of the Webster plan (DAgger-light), see
src/ai/imitation.py. Same architecture flags as train_es.py (they must match the run
that will load the weights):

    nice -n 19 .venv/bin/python pretrain_imitation.py --processes 14 --share-round-weights \
        --set predictor.use=true --set predictor.horizon_pulses=2 --set arch.center_bias_init=0.0

Output in runs/imitation-webster/: theta.npy (flat parameters for train_es.py
--init-weights), config.json, imitation.json (accuracy per iteration), eval.jsonl
(open TTI B of the cloned net on the 5 eval seeds vs fixed / Webster / CMA-ES).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from src.ai.env import Setup
from src.ai.es import _init_worker
from src.ai.imitation import accuracy, rollout_bytes, train_epochs
from src.ai.model import TrafficNet, get_flat, set_flat
from src.ai.params import AIParams
from train_es import Evaluator, build_params, log, summary_line

# initial values (docs/supuestos-modelo.md, "Imitación")
BETAS = [1.0, 0.75, 0.5]       # DAgger-light: beta of each iteration (iterations = len)
EPISODES_PER_ITER = 42
EPOCHS_FIRST, EPOCHS_NEXT = 60, 40
LR, BATCH = 2e-3, 7
SEED_BASE = 100_000            # training seeds; eval 2001..2005, CMA-ES >= 5000


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="imitation-webster")
    p.add_argument("--processes", type=int, default=14)
    p.add_argument("--share-round-weights", action="store_true")
    p.add_argument("--episodes", type=int, default=EPISODES_PER_ITER)
    p.add_argument("--epochs", type=int, default=EPOCHS_FIRST)
    p.add_argument("--epochs-next", type=int, default=EPOCHS_NEXT)
    p.add_argument("--betas", default=",".join(map(str, BETAS)))
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--set", action="append", default=[], metavar="SECTION.FIELD=JSON")
    p.add_argument("--out-root", default="runs")
    p.add_argument("--city", default=None)
    p.add_argument("--static-hour", type=int, default=None)
    p.add_argument("--webster", default=None, metavar="JSON", help="Webster plan of the city (compare_controls.py output)")
    p.add_argument("--cma", default=None, metavar="JSON", help="CMA-ES plan; '' = none")
    p.add_argument("--max-delta", type=int, default=None)
    p.add_argument("--step", type=int, default=None)
    a = p.parse_args()
    import train_es
    if a.webster:
        train_es.WEBSTER_JSON = Path(a.webster)
    if a.cma is not None:
        train_es.CMA_JSON = Path(a.cma) if a.cma else Path("/nonexistent-cma.json")
    ns = argparse.Namespace(**{k: None for k in (
        "generations", "population", "sigma", "lr", "processes", "episodes_per_eval", "seed", "hidden",
        "keep_bonus", "train_subset", "curriculum_start", "curriculum_generations", "curriculum_mode")},
        share_round_weights=a.share_round_weights, set=a.set, max_delta=a.max_delta, step=a.step)
    params = build_params(ns)
    setup = train_es.setup_from_args(a)
    betas = [float(x) for x in a.betas.split(",")]
    out = Path(a.out_root) / a.name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    net = TrafficNet(params)
    n_params = int(get_flat(net).numel())
    (out / "config.json").write_text(json.dumps({
        "params": params.to_dict(), "setup": setup.__dict__, "argv": sys.argv[1:], "n_params": n_params,
        "imitation": {"betas": betas, "episodes_per_iter": a.episodes, "epochs_first": a.epochs,
                      "epochs_next": a.epochs_next, "lr": a.lr, "batch": BATCH}}, indent=1))
    log(f"imitation: {n_params} parameters, betas {betas}, {a.episodes} episodes/iter")
    pool = ProcessPoolExecutor(max_workers=a.processes, mp_context=mp.get_context("spawn"),
                               initializer=_init_worker, initargs=(1,))
    rng = np.random.default_rng(12345)
    data: list[list[dict]] = []
    history = []
    pdict = params.to_dict()
    seed_i = 0
    for it, beta in enumerate(betas):
        theta = None if it == 0 else get_flat(net).numpy().astype(np.float64).tolist()
        jobs = []
        for _ in range(a.episodes):
            jobs.append({"seed": SEED_BASE + seed_i, "c": float(rng.uniform(0.0, 1.0)), "beta": beta,
                         "theta": theta, "policy_seed": int(rng.integers(1 << 30)),
                         "params": pdict, "setup": setup.__dict__})
            seed_i += 1
        t0 = time.time()
        res = [pickle.loads(x) for x in pool.map(rollout_bytes, jobs)]
        data += [r["samples"] for r in res]
        torch.save(data, out / "dataset.pt")
        log(f"iter {it} beta {beta}: {len(res)} episodes in {time.time() - t0:.0f}s, "
            f"TTI B open of the rollouts {np.mean([r['tti_b_open'] for r in res]):.3f}, "
            f"mean |plan - Webster| at the end {np.mean([r['gap_s'] for r in res]):.2f} s, "
            f"dataset {len(data)} episodes")
        torch.set_num_threads(a.processes)
        st = train_epochs(net, data, a.epochs if it == 0 else a.epochs_next, a.lr, BATCH, seed=it, log=log)
        acc = accuracy(net, data)
        history.append({"iter": it, "beta": beta, "episodes": len(data), "rollout_tti_b_open":
                        float(np.mean([r["tti_b_open"] for r in res])), **acc, "last_epoch": st})
        log(f"iter {it}: accuracy {acc['acc']:.4f}, where the teacher changes something "
            f"{acc['acc_teacher_changes']:.4f} (share {acc['share_teacher_changes']:.3f})")
        np.save(out / "theta.npy", get_flat(net).numpy().astype(np.float64))
        (out / "imitation.json").write_text(json.dumps(history, indent=1))
    pool.shutdown()

    # evaluation: 5 common seeds, same Evaluator as train_es.py
    theta = get_flat(net).numpy().astype(np.float64)
    base = Path(a.out_root) / "e2-c" / "baselines.json"
    if base.exists() and not (out / "baselines.json").exists() and a.city is None:
        shutil.copy(base, out / "baselines.json")
    ev = Evaluator(out, params, setup, a.processes)
    rec = ev.evaluate(theta, 0)
    log("EVAL cloned policy:", summary_line(rec))
    log("done")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
