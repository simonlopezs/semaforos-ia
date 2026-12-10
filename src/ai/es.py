"""
OpenAI-ES (Salimans et al. 2017) for stage E2 of docs/arquitectura-red.md.

Each generation:
  1. eps_1..eps_n ~ N(0, I) from a generator seeded by (seed, generation),
     so a run is reproducible and resumes without storing noise;
  2. 2n candidates theta ± sigma·eps_i (antithetic sampling);
  3. every candidate is evaluated on the *same* episodes of that generation
     (common seeds: differences between candidates are the policy's, not the
     traffic's), through the injected `evaluate(params_vector, episode_spec)
     -> fitness` (higher is better), in up to `processes` processes;
  4. fitness -> centered ranks (fitness shaping), gradient estimate
     g = Σ (w+_i − w−_i)·eps_i / (2n·sigma), minus weight decay;
  5. Adam (or SGD) ascent step of size lr.

The episode spec carries the episode seed, the curriculum value (A16), the
policy mode (argmax / sample) and a per-candidate policy seed; `evaluate`
builds the world and runs the policy with them. The real environment (Rust
simulator in pulses) plugs in as one such function.

    tr = ESTrainer(evaluate, theta0, AIParams(), out_dir="results/es-run")
    tr.train(200)                       # checkpoints + log.jsonl in out_dir
    tr = ESTrainer.resume("results/es-run", evaluate)   # continue
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import pickle
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.ai.params import AIParams
from src.ai.randomize import curriculum_at


@dataclass
class EpisodeSpec:
    seed: int                    # world / traffic seed (common to the generation)
    generation: int
    curriculum: float            # A16: width of the world randomization, 0..1
    policy_mode: str = "argmax"  # argmax | sample
    policy_seed: int = 0         # for sampled policies
    payload: dict = field(default_factory=dict)   # whatever the environment needs


Evaluate = Callable[[np.ndarray, EpisodeSpec], float]


def centered_ranks(x: np.ndarray) -> np.ndarray:
    """Ranks scaled to [-0.5, 0.5]; equal values share their average rank."""
    x = np.asarray(x)
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x), dtype=np.float64)
    r[order] = np.arange(len(x))
    xs = x[order]
    start = 0
    for i in range(1, len(x) + 1):
        if i == len(x) or xs[i] != xs[start]:
            if i - start > 1:
                r[order[start:i]] = (start + i - 1) / 2.0
            start = i
    return r / max(1, len(x) - 1) - 0.5


class Adam:
    def __init__(self, dim: int, lr: float, betas=(0.9, 0.999), eps: float = 1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, betas[0], betas[1], eps
        self.m = np.zeros(dim)
        self.v = np.zeros(dim)
        self.t = 0

    def step(self, g: np.ndarray) -> np.ndarray:
        """Ascent step for gradient g."""
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        a = self.lr * np.sqrt(1 - self.b2 ** self.t) / (1 - self.b1 ** self.t)
        return a * self.m / (np.sqrt(self.v) + self.eps)


class SGD:
    def __init__(self, dim: int, lr: float, momentum: float = 0.9):
        self.lr, self.mom = lr, momentum
        self.v = np.zeros(dim)
        self.t = 0

    def step(self, g: np.ndarray) -> np.ndarray:
        self.t += 1
        self.v = self.mom * self.v + (1 - self.mom) * g
        return self.lr * self.v


# --- evaluation in processes ------------------------------------------------

def _init_worker(threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    try:
        import torch
        torch.set_num_threads(threads)
    except ImportError:
        pass


def _run(job):
    """float fitness, or (fitness, info) if the evaluator returns a dict."""
    evaluate, theta, spec = job
    v = evaluate(theta, spec)
    if isinstance(v, dict):
        return float(v["fitness"]), v
    return float(v)


def _mean_fitness(evaluate: Evaluate, theta: np.ndarray, specs: list[EpisodeSpec]) -> float:
    return float(np.mean([evaluate(theta, s) for s in specs]))


class ESTrainer:
    def __init__(self, evaluate: Evaluate, theta0, params: AIParams | None = None,
                 out_dir: str | Path | None = None,
                 curriculum: Callable[[int], float] | None = None,
                 payload: Callable[[int, int], dict] | None = None,
                 mask: np.ndarray | None = None):
        """`evaluate` must be picklable (a module-level function) when
        processes > 1. `curriculum(generation) -> c`: default from
        params.world (A16). `payload(generation, episode) -> dict` goes into
        every EpisodeSpec (e.g. which city cut-out). `mask` (bool over theta): only those parameters
        are perturbed and updated, the rest stay as in theta0 (noise, gradient and Adam have the
        size of the active part)."""
        self.params = params or AIParams()
        self.es = self.params.es
        if self.es.population % 2:
            raise ValueError("population must be even (antithetic pairs)")
        self.evaluate = evaluate
        self.theta = np.asarray(theta0, dtype=np.float64).copy()
        self.dim = self.theta.size
        self.idx = None if mask is None else np.flatnonzero(mask)
        self.n_active = self.dim if self.idx is None else int(self.idx.size)
        self.out_dir = Path(out_dir) if out_dir else None
        self.curriculum = curriculum or (lambda g: curriculum_at(g, self.params.world))
        self.payload = payload
        self.opt = (Adam(self.n_active, self.es.lr, self.es.adam_betas) if self.es.optimizer == "adam"
                    else SGD(self.n_active, self.es.lr))
        self.generation = 0
        self.log: list[dict] = []
        self._pool: ProcessPoolExecutor | None = None
        self._infos: list = []

    # --- episodes ---------------------------------------------------------
    def episodes(self, gen: int, candidate: int = 0) -> list[EpisodeSpec]:
        es = self.es
        rng = np.random.default_rng([es.seed, gen, 1])
        seeds = rng.integers(0, 2**31 - 1, size=es.episodes_per_eval)
        if not es.common_seeds:   # every candidate its own episodes
            seeds = np.random.default_rng([es.seed, gen, 2, candidate]).integers(
                0, 2**31 - 1, size=es.episodes_per_eval)
        c = float(self.curriculum(gen))
        return [EpisodeSpec(seed=int(s), generation=gen, curriculum=c, policy_mode=es.policy_mode,
                            policy_seed=int(np.random.default_rng([es.seed, gen, 3, candidate, k])
                                            .integers(0, 2**31 - 1)),
                            payload=self.payload(gen, k) if self.payload else {})
                for k, s in enumerate(seeds)]

    def noise(self, gen: int) -> np.ndarray:
        rng = np.random.default_rng([self.es.seed, gen, 0])
        return rng.standard_normal((self.es.population // 2, self.n_active))

    def _perturb(self, eps_i: np.ndarray, sign: float) -> np.ndarray:
        th = self.theta.copy()
        if self.idx is None:
            th += sign * self.es.sigma * eps_i
        else:
            th[self.idx] += sign * self.es.sigma * eps_i
        return th

    # --- evaluation -------------------------------------------------------
    def _evaluate_all(self, thetas: list[np.ndarray], specs: list[list[EpisodeSpec]]) -> np.ndarray:
        jobs = [(self.evaluate, th, s) for th, ss in zip(thetas, specs) for s in ss]
        if self.es.processes <= 1:
            vals = [_run(j) for j in jobs]
        else:
            if self._pool is None:
                self._pool = ProcessPoolExecutor(
                    max_workers=self.es.processes, mp_context=mp.get_context("spawn"),
                    initializer=_init_worker, initargs=(self.es.threads_per_process,))
            vals = list(self._pool.map(_run, jobs))
        k = self.es.episodes_per_eval
        self._infos = [v[1] if isinstance(v, tuple) else None for v in vals]
        vals = [v[0] if isinstance(v, tuple) else v for v in vals]
        return np.asarray(vals, dtype=np.float64).reshape(len(thetas), k).mean(axis=1)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    # --- one generation ---------------------------------------------------
    def step(self) -> dict:
        es, gen = self.es, self.generation
        t0 = time.time()
        eps = self.noise(gen)
        n = eps.shape[0]
        thetas, specs = [], []
        for i in range(n):
            for sign in (1.0, -1.0):
                thetas.append(self._perturb(eps[i], sign))
                specs.append(self.episodes(gen, len(specs)))
        center = es.eval_center_every and gen % es.eval_center_every == 0
        if center:
            thetas.append(self.theta.copy())
            specs.append(self.episodes(gen, len(specs)))
        fit = self._evaluate_all(thetas, specs)
        center_fit = float(fit[-1]) if center else None
        # diagnostics: options chosen by the centre policy (fraction per option)
        # and how many candidates are indistinguishable from the centre
        opt_hist = tie_frac = mac = None
        if center:
            k = es.episodes_per_eval
            hs = [i["opt_hist"] for i in self._infos[-k:] if i and "opt_hist" in i]
            if hs:
                h = np.sum(hs, axis=0)
                opt_hist = [round(float(x), 4) for x in h / max(1.0, h.sum())]
                mac = float(np.mean([i["mean_abs_change_s"] for i in self._infos[-k:] if i]))
            tie_frac = float(np.mean(fit[: 2 * n] == center_fit))
        fit = fit[: 2 * n]
        if es.rank_shaping:
            w = centered_ranks(fit)
        else:
            sd = fit.std()
            w = (fit - fit.mean()) / (sd if sd > 0 else 1.0)
        w_pos, w_neg = w[0::2], w[1::2]
        grad = (w_pos - w_neg) @ eps / (2 * n * es.sigma)
        th_act = self.theta if self.idx is None else self.theta[self.idx]
        grad = grad - es.weight_decay * th_act
        if self.idx is None:
            self.theta = self.theta + self.opt.step(grad)
        else:
            self.theta[self.idx] += self.opt.step(grad)
        rec = {
            "generation": gen, "curriculum": specs[0][0].curriculum,
            "fitness_mean": float(fit.mean()), "fitness_max": float(fit.max()),
            "fitness_min": float(fit.min()), "center_fitness": center_fit,
            "center_option_hist": opt_hist, "center_mean_abs_change_s": mac, "frac_tied_with_center": tie_frac,
            "grad_norm": float(np.linalg.norm(grad)), "theta_norm": float(np.linalg.norm(self.theta)),
            "seconds": round(time.time() - t0, 3),
        }
        self.log.append(rec)
        self.generation += 1
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with open(self.out_dir / "log.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            if es.checkpoint_every and self.generation % es.checkpoint_every == 0:
                self.save()
        return rec

    def train(self, generations: int | None = None, callback: Callable[[dict], Any] | None = None) -> list[dict]:
        end = self.generation + (generations if generations is not None else self.es.generations)
        try:
            while self.generation < end:
                rec = self.step()
                if callback is not None and callback(rec) is False:
                    break
        finally:
            self.close()
        if self.out_dir:
            self.save()
        return self.log

    # --- checkpoints ------------------------------------------------------
    def state(self) -> dict:
        return {"theta": self.theta, "generation": self.generation, "log": self.log,
                "opt": self.opt.__dict__.copy(), "opt_kind": self.es.optimizer,
                "params": self.params.to_dict()}

    def save(self, path: str | Path | None = None) -> Path:
        path = Path(path) if path else self.out_dir / "checkpoint.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(self.state(), f)
        os.replace(tmp, path)
        np.save(path.with_name("theta.npy"), self.theta)
        return path

    @classmethod
    def resume(cls, out_dir: str | Path, evaluate: Evaluate, **kw) -> ESTrainer:
        out_dir = Path(out_dir)
        with open(out_dir / "checkpoint.pkl", "rb") as f:
            st = pickle.load(f)
        params = AIParams.from_dict(st["params"])
        if "mask" not in kw and params.es.train_subset != "all":
            from src.ai.model import TrafficNet, trainable_mask
            kw["mask"] = trainable_mask(TrafficNet(params), params.es.train_subset)
        tr = cls(evaluate, st["theta"], params, out_dir=out_dir, **kw)
        tr.generation = st["generation"]
        tr.log = st["log"]
        tr.opt.__dict__.update(st["opt"])
        # the log file may hold generations after the checkpoint: trim it
        log_path = out_dir / "log.jsonl"
        if log_path.exists():
            log_path.write_text("".join(json.dumps(r) + "\n" for r in tr.log))
        return tr


def summary(log: list[dict], block: int = 10) -> list[float]:
    """Mean center fitness (or mean fitness) per block of generations."""
    key = "center_fitness" if log and log[0].get("center_fitness") is not None else "fitness_mean"
    vals = [r[key] for r in log if r.get(key) is not None]
    return [float(np.mean(vals[i:i + block])) for i in range(0, len(vals), block)]

