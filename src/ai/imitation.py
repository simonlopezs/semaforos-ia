"""
Warm start of the TrafficNet by imitation (DAgger-light), stage E2.

Why: from the no-op start (every green keeps its value) ES could not leave it:
random perturbations of a no-op policy mostly hurt (e2-c, docs/arquitectura-red.md
«Entrenamiento E2»). The teacher is the Webster plan of each world:

    target  = webster_greens(stage_lane_flows(warm world), ...)   one per world
    teacher = clip(round(target_green - current_green), -A2, +A2) per green and pulse

Episodes run on randomized worlds (randomize.sample_world) through the same
path as env.run_episode (EnvSpec, ObsBuilder, ConsequenceProvider, set_plan,
rust engine). Each iteration the rollout of every green is driven by the
teacher with probability beta and by the student's argmax otherwise
(beta 1.0 -> 0.5); (obs, consequences, teacher option) are aggregated over
iterations and the net is trained with cross-entropy on its decider logits,
unrolled over the 20 pulses of an episode (GRU memory included).
"""
from __future__ import annotations

import pickle
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.ai.consequences import ConsequenceProvider
from src.ai.env import Setup, get_net, warm_world
from src.ai.graph import batch_graphs
from src.ai.model import TrafficNet, apply_options, set_flat
from src.ai.params import AIParams, EnvParams
from src.simulation.control import signal_groups, stage_lane_flows, webster_greens

_TARGET: dict = {}


def teacher_options(target, current, env: EnvParams) -> np.ndarray:
    """Option index (0..2*A2) per green: clip(round(target - current), -A2, +A2) + A2."""
    d = np.clip(np.rint(np.asarray(target, float) - np.asarray(current, float)),
                -env.max_delta_s, env.max_delta_s)
    return (d + env.max_delta_s).astype(np.int64)


def webster_target(w, params: AIParams) -> list[list[float]]:
    """Webster plan of the warm world, from the stop-line flows of its warm-up
    (same function and limits as compare_controls.py: min green 10 s default)."""
    flows = stage_lane_flows(w.sim)
    return webster_greens(flows, signal_groups(w.sim), min_green=10.0,
                          max_green=params.env.max_green_s)


def rollout(job: dict) -> dict:
    """One episode of data. job: seed, c, beta, theta (None = teacher only),
    policy_seed, params, setup. Returns the per-pulse samples and stats."""
    torch.set_num_threads(1)
    params = AIParams.from_dict(job["params"])
    setup = Setup.from_dict(job["setup"])
    env = params.env
    seed, c, beta = int(job["seed"]), float(job["c"]), float(job["beta"])
    rng = np.random.default_rng(int(job["policy_seed"]))
    w = warm_world(seed, c, setup, params)
    key = (seed, round(c, 6))
    if key not in _TARGET:
        _TARGET.clear()
        _TARGET[key] = webster_target(w, params)
    target = _TARGET[key]
    sim = w.sim.clone()
    b = w.builder
    b.restore_state(w.state)
    greens = [list(g) for g in w.greens]
    core = sim.core
    theta = job.get("theta")
    net = None
    if theta is not None:
        net = get_net(params)
        set_flat(net, np.asarray(theta))
    cons = ConsequenceProvider(b, params) if params.predictor.use else None
    tgt_flat = b.flat_greens(target)
    mask = np.array([len(g) >= 2 for g in greens for _ in g])      # single-stage nodes: no plan
    memory = None
    samples = []
    for _ in range(int(round(env.episode_s / env.pulse_s))):
        obs = b.observe(sim, greens)
        cflat = b.flat_greens(greens)
        t_idx = teacher_options(tgt_flat, cflat, env)
        ct = cons.tensor(sim) if cons is not None else None
        if net is not None:
            with torch.no_grad():
                out = net(obs, memory, ct)
            memory = out.memory
            s_idx = out.logits.argmax(-1).numpy()
        else:
            s_idx = t_idx
        use_t = rng.random(len(t_idx)) < beta
        idx = np.where(use_t, t_idx, s_idx)
        samples.append({"obs": obs, "cons": ct, "teacher": torch.from_numpy(t_idx),
                        "mask": torch.from_numpy(mask), "student": torch.from_numpy(s_idx.astype(np.int64))})
        cur = torch.tensor(cflat, dtype=torch.float32)
        new = b.split_greens(apply_options(cur, torch.from_numpy(idx.astype(np.int64)), env).numpy())
        greens = [g if len(g) >= 2 else old for g, old in zip(new, greens)]
        for k, g in enumerate(greens):
            if len(g) >= 2:
                core.set_plan(k, [float(x) for x in g], env.min_green_s, env.max_green_s)
        sim.step(env.pulse_s)
        b.update_matrix(sim)
    m = sim.metrics.window()
    return {"samples": samples, "seed": seed, "c": c, "beta": beta,
            "tti_b_open": m["tti_total_open"],
            "gap_s": float(np.abs(b.flat_greens(greens) - tgt_flat)[mask].mean())}


def rollout_bytes(job: dict) -> bytes:
    """`rollout` pickled by value: tensors returned through the process pool would
    travel as shared-memory file descriptors (thousands of them: ancdata error)."""
    return pickle.dumps(rollout(job), protocol=pickle.HIGHEST_PROTOCOL)


def _stack(episodes: list[list[dict]], t: int):
    return batch_graphs([e[t]["obs"] for e in episodes])


def train_epochs(net: TrafficNet, data: list[list[dict]], epochs: int, lr: float, batch: int,
                 seed: int = 0, log=print) -> dict:
    """Cross-entropy of the decider logits against the teacher option, episodes
    unrolled over their pulses (memory carried, gradient through it). `data`:
    one list of per-pulse samples per episode. Returns the last epoch's stats."""
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    net.train()
    stats: dict = {}
    for ep in range(epochs):
        order = rng.permutation(len(data))
        tot = n = hit = 0.0
        t0 = time.time()
        for s in range(0, len(order), batch):
            eps = [data[i] for i in order[s:s + batch]]
            loss, memory = 0.0, None
            ncount = 0
            for t in range(len(eps[0])):
                obs = _stack(eps, t)
                cons = torch.cat([e[t]["cons"] for e in eps]) if eps[0][t]["cons"] is not None else None
                out = net(obs, memory, cons)
                memory = out.memory
                y = torch.cat([e[t]["teacher"] for e in eps])
                mk = torch.cat([e[t]["mask"] for e in eps])
                ce = F.cross_entropy(out.logits, y, reduction="none")[mk]
                loss = loss + ce.sum()
                ncount += int(mk.sum())
                tot += float(ce.detach().sum())
                hit += float((out.logits.detach().argmax(-1) == y)[mk].sum())
                n += int(mk.sum())
            opt.zero_grad()
            (loss / max(1, ncount)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            if s == 0 and ep == 0:
                log(f"  first batch {time.time() - t0:.0f}s")
        stats = {"epoch": ep, "ce": tot / max(1, n), "acc": hit / max(1, n), "s": round(time.time() - t0, 1)}
        log(f"  epoch {ep:3d} ce {stats['ce']:.4f} acc {stats['acc']:.4f} ({stats['s']}s)")
    net.eval()
    return stats


def accuracy(net: TrafficNet, data: list[list[dict]], batch: int = 14) -> dict:
    """Accuracy of argmax vs teacher (all greens, and those where the teacher changes something)."""
    net.eval()
    hit = n = hit_nz = n_nz = 0
    center = net.n_options // 2
    with torch.no_grad():
        for s in range(0, len(data), batch):
            eps = data[s:s + batch]
            memory = None
            for t in range(len(eps[0])):
                cons = torch.cat([e[t]["cons"] for e in eps]) if eps[0][t]["cons"] is not None else None
                out = net(_stack(eps, t), memory, cons)
                memory = out.memory
                y = torch.cat([e[t]["teacher"] for e in eps])
                mk = torch.cat([e[t]["mask"] for e in eps])
                ok = out.logits.argmax(-1) == y
                nz = (y != center) & mk
                hit += int(ok[mk].sum()); n += int(mk.sum())
                hit_nz += int(ok[nz].sum()); n_nz += int(nz.sum())
    return {"acc": hit / max(1, n), "acc_teacher_changes": hit_nz / max(1, n_nz),
            "share_teacher_changes": n_nz / max(1, n), "n": n}
