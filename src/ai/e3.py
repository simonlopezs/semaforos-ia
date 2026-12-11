"""
Stage E3: actor-critic with LOCAL MERIT (docs/arquitectura-red.md, «Entrenamiento E3»;
parameters A24–A28 in docs/supuestos-modelo.md, `AIParams.e3`).

Collection (one episode per process, `collect_episode(job)`): the E2 episode loop
with a *sampled* policy. At `decision_pulses` random pulses, an independent second
option b ~ pi is drawn for every green; the simulator is cloned right before the
change and run `horizon_pulses` pulses with the greens held, re-seeded with
`merit_seeds` common seeds:
  - base branch: the chosen greens everywhere;
  - `groups_per_pulse` alternative branches: in each, far-apart nodes (ring 2
    disjoint, >= group_min_hops hops) switch ONE green from a to b.
Merit of green g at node n: Delta_g = mean_k [ring-1 delay of n with b] - [with a]
(veh·s; > 0: a was better). Two independent samples of pi -> unbiased RLOO:
advantage +Delta/2 for a, -Delta/2 for b.

Learning (main process, `E3Learner`): PPO-clipped policy gradient on the decider
head (or everything) + KL(pi || pi_E2) + entropy, on the stored decision states;
a local-merit critic q(green, option) trained on the measured pairs gives the
advantage of the non-branched greens once its out-of-sample r passes a gate.
"""
from __future__ import annotations

import copy
import pickle
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from src.ai.consequences import ConsequenceProvider
from src.ai.env import Setup, get_net, warm_world
from src.ai.model import HEAD_PREFIXES, TrafficNet, apply_options, mlp, select_options, set_flat
from src.ai.params import AIParams

# ---------------------------------------------------------------------------
# topology: regions and groups of far-apart nodes
# ---------------------------------------------------------------------------


@dataclass
class Regions:
    ring1: list            # per controller: dirs in + out of its node
    incoming: list         # per controller: dirs entering its node
    ring2: list            # per controller: set of dirs of ring 1 of it and its neighbours
    hops: np.ndarray       # [n_ctrl, n_ctrl] graph hops between controller nodes


def node_regions(topo) -> Regions:
    n_nodes = int(max(topo.dir_exit.max(), topo.dir_entry.max())) + 1
    inc = [[] for _ in range(n_nodes)]
    adj = [set() for _ in range(n_nodes)]
    for d in range(topo.n_dirs):
        a, b = int(topo.dir_entry[d]), int(topo.dir_exit[d])
        for n in (a, b):
            if n >= 0:
                inc[n].append(d)
        if a >= 0 and b >= 0:
            adj[a].add(b)
            adj[b].add(a)
    r1, rin, r2 = [], [], []
    for c in range(topo.n_ctrl):
        n = int(topo.ctrl_node[c])
        r1.append(np.array(sorted(set(inc[n])), dtype=np.int64))
        rin.append(np.array(sorted(d for d in inc[n] if topo.dir_exit[d] == n), dtype=np.int64))
        s = set(inc[n])
        for m in adj[n]:
            s |= set(inc[m])
        r2.append(s)
    nc = topo.n_ctrl
    hops = np.full((nc, nc), 99, dtype=np.int64)
    pos = {int(topo.ctrl_node[c]): c for c in range(nc)}
    for c in range(nc):
        src = int(topo.ctrl_node[c])
        dist = {src: 0}
        q = [src]
        while q:
            u = q.pop(0)
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        for n, k in pos.items():
            if n in dist:
                hops[c, k] = dist[n]
    return Regions(r1, rin, r2, hops)


_REG: dict = {}


def regions_for(topo) -> Regions:
    key = (topo.n_dirs, topo.n_ctrl)
    if key not in _REG:
        _REG.clear()
        _REG[key] = node_regions(topo)
    return _REG[key]


def branch_candidates(eff_a: np.ndarray, eff_b: np.ndarray, green_ctrl: np.ndarray,
                      multi_stage: np.ndarray) -> np.ndarray:
    """Mask over greens worth a branch: a and b give a different effective green
    (after the 5–60 s clip) on a node with >= 2 stages (single-stage nodes have
    no plan to change). Elsewhere the merit is exactly 0 and needs no simulation."""
    return (np.abs(eff_a - eff_b) > 1e-9) & multi_stage[green_ctrl]


def make_groups(cand: np.ndarray, green_ctrl: np.ndarray, reg: Regions, n_groups: int,
                min_hops: int, rng: np.random.Generator) -> list[list[int]]:
    """Up to `n_groups` groups of greens, one green per node, nodes of a group with
    disjoint ring 2 and >= min_hops apart (additive, doc 06 section 6); every node
    at most once per pulse. Greedy over a random order."""
    by_ctrl: dict[int, list[int]] = {}
    for g in np.nonzero(cand)[0]:
        by_ctrl.setdefault(int(green_ctrl[g]), []).append(int(g))
    left = [int(c) for c in rng.permutation(sorted(by_ctrl))]
    groups = []
    for _ in range(n_groups):
        members, used, rest = [], set(), []
        for c in left:
            if all(reg.hops[c, m] >= min_hops for m in members) and not (reg.ring2[c] & used):
                members.append(c)
                used |= reg.ring2[c]
            else:
                rest.append(c)
        if not members:
            break
        groups.append([int(rng.choice(by_ctrl[c])) for c in members])
        left = rest
    return groups


# ---------------------------------------------------------------------------
# merit and advantage (pure functions, unit-tested)
# ---------------------------------------------------------------------------

def local_merit(d_base: np.ndarray, d_alt: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """Per seed k: delay on `dirs` with the alternative minus with the chosen option.
    d_base, d_alt: [K, n_dirs] delay accumulated over the horizon (veh·s)."""
    return d_alt[:, dirs].sum(axis=1) - d_base[:, dirs].sum(axis=1)


def pair_advantages(delta: np.ndarray, scale: float, clip: float) -> tuple[np.ndarray, np.ndarray]:
    """a ~ pi and b ~ q drawn independently; Q = -local delay, Delta = D(b) - D(a).
    Two-sample estimator: advantage of a = (Q(a) - Q(b)) / 2 = Delta / 2, of b = -Delta / 2
    (b's term is then weighted by pi(b) / q(b): `b_weights`). With q = pi it is the
    2-sample RLOO. In units of `scale` (running RMS of Delta), clipped to +-clip."""
    a = np.clip(np.asarray(delta, float) / (2.0 * max(scale, 1e-9)), -clip, clip)
    return a, -a


def b_weights(logp_old_b: torch.Tensor, alt_source: str, n_options: int, is_clip: float) -> torch.Tensor:
    """Importance weight pi_old(b) / q(b) of the alternative's term: 1 when q = pi
    (alt_source "policy"); 11 pi(b) for the uniform proposal, clipped at `is_clip`.
    Either way b is independent of a, so Q(b) is a valid baseline for a's term."""
    if alt_source == "policy":
        return torch.ones_like(logp_old_b)
    return (logp_old_b.exp() * n_options).clamp(max=is_clip)


# ---------------------------------------------------------------------------
# collection (worker processes)
# ---------------------------------------------------------------------------

def _push(core, greens, env) -> None:
    for c, g in enumerate(greens):
        if len(g) >= 2:
            core.set_plan(c, [float(x) for x in g], env.min_green_s, env.max_green_s)


def _delays(sim) -> np.ndarray:
    return np.asarray(sim.core.approach_stats()["delay_s"], dtype=np.float64)


def run_branch(sim, greens, seed: int, horizon_s: float, env) -> np.ndarray:
    """Delay per dir accumulated over the horizon in a clone re-seeded with `seed`,
    the greens held."""
    twin = sim.clone()
    twin.reseed(int(seed))
    _push(twin.core, greens, env)
    d0 = _delays(twin)
    twin.step(horizon_s)
    return _delays(twin) - d0


def measure_pulse(sim, b, eff_a: np.ndarray, eff_b: np.ndarray, e3, env,
                  rng: np.random.Generator) -> dict:
    """Branches of one decision pulse -> per measured green: merit (mean and the two
    halves of the seeds, for the split-half reliability)."""
    reg = regions_for(b.topo)
    green_ctrl = np.asarray(b.green_ctrl)
    multi = np.array([n >= 2 for n in b.n_stages])
    cand = branch_candidates(eff_a, eff_b, green_ctrl, multi)
    groups = make_groups(cand, green_ctrl, reg, e3.groups_per_pulse, e3.group_min_hops, rng)
    out = {"green": [], "delta": [], "half1": [], "half2": [], "dgreen": [], "n_cand": int(cand.sum()),
           "n_groups": len(groups), "sims": 0}
    if not groups:
        return out
    K = int(e3.merit_seeds)
    seeds = [int(s) for s in rng.integers(1, 2**31 - 1, size=K)]
    hs = float(e3.horizon_pulses) * env.pulse_s
    base_g = b.split_greens(eff_a)
    d_base = np.stack([run_branch(sim, base_g, s, hs, env) for s in seeds])
    out["sims"] += K
    region = reg.ring1 if e3.region == "ring1" else reg.incoming
    for grp in groups:
        alt = eff_a.copy()
        alt[grp] = eff_b[grp]
        d_alt = np.stack([run_branch(sim, b.split_greens(alt), s, hs, env) for s in seeds])
        out["sims"] += K
        for g in grp:
            m = local_merit(d_base, d_alt, region[int(green_ctrl[g])])
            h = max(1, K // 2)
            out["green"].append(int(g))
            out["delta"].append(float(m.mean()))
            out["dgreen"].append(float(eff_b[g] - eff_a[g]))
            out["half1"].append(float(m[:h].mean()))
            out["half2"].append(float(m[h:].mean()) if K > 1 else float(m.mean()))
    return out


def collect_episode(job: dict) -> dict:
    """One training episode with branches. job: theta, seed, c, params, setup,
    rng_seed, policy_seed. Returns the episode record and the decision states."""
    torch.set_num_threads(1)
    params = AIParams.from_dict(job["params"])
    setup = Setup.from_dict(job["setup"])
    env, e3 = params.env, params.e3
    rng = np.random.default_rng(int(job["rng_seed"]))
    t0 = time.time()
    w = warm_world(int(job["seed"]), float(job["c"]), setup, params)
    sim = w.sim.clone()
    b = w.builder
    b.restore_state(w.state)
    greens = [list(g) for g in w.greens]
    net = get_net(params)
    set_flat(net, np.asarray(job["theta"]))
    cons = ConsequenceProvider(b, params) if params.predictor.use else None
    n_pulses = int(round(env.episode_s / env.pulse_s))
    h = int(e3.horizon_pulses)
    last = max(1, n_pulses - h + 1)
    n_dec = min(int(e3.decision_pulses), last)
    decision = set(int(x) for x in rng.choice(last, size=n_dec, replace=False))
    gen = torch.Generator().manual_seed(int(job["policy_seed"]))
    memory = None
    states, mods, t_branch, sims = [], 0.0, 0.0, 0
    for t in range(n_pulses):
        obs = b.observe(sim, greens)
        c_t = cons.tensor(sim) if cons is not None else None
        mem_in = memory if memory is not None else net.initial_memory(obs)
        with torch.no_grad():
            out = net(obs, mem_in, c_t)
        memory = out.memory
        logits = out.logits.clone()
        idx = select_options(logits, "sample", gen)
        cur = b.flat_greens(greens)
        eff_a = apply_options(torch.tensor(cur, dtype=torch.float32), idx, env).numpy().astype(float)
        if t in decision:
            tb = time.time()
            if e3.alt_source == "policy":
                alt = select_options(logits, "sample", gen)
            else:
                alt = torch.randint(0, env.n_options, idx.shape, generator=gen)
            eff_b = apply_options(torch.tensor(cur, dtype=torch.float32), alt, env).numpy().astype(float)
            meas = measure_pulse(sim, b, eff_a, eff_b, e3, env, rng)
            sims += meas["sims"]
            t_branch += time.time() - tb
            states.append({"t": t, "obs": obs, "memory": mem_in.clone(),
                           "cons": None if c_t is None else c_t.clone(),
                           "a": idx.clone(), "b": alt.clone(),
                           "logp_old": torch.log_softmax(logits, -1).clone(),
                           "same_eff": torch.tensor(np.abs(eff_a - eff_b) < 1e-9), **meas})
        new = b.split_greens(eff_a)
        new = [g if len(g) >= 2 else old for g, old in zip(new, greens)]
        mods += float(np.abs(b.flat_greens(new) - cur).mean())
        greens = new
        _push(sim.core, greens, env)
        sim.step(env.pulse_s)
        b.update_matrix(sim)
    m = sim.metrics.window()
    return {"seed": int(job["seed"]), "c": float(job["c"]), "tti_b_open": m["tti_total_open"],
            "tti_a_open": m["tti_mean_open"], "mean_abs_change_s": mods / max(1, n_pulses),
            "states": states, "branch_s": round(t_branch, 1), "branch_sims": sims,
            "wall_s": round(time.time() - t0, 1),
            "multi_stage": [n >= 2 for n in b.n_stages], "green_ctrl": list(map(int, b.green_ctrl))}


def pack_episode(rec: dict) -> bytes:
    """Plain pickle of an episode record (tensors in-band). Returning tensors from a
    worker of a process pool goes through torch's multiprocessing reducer, which
    passes each tensor storage as a file descriptor: ~70 per episode, ~1.000 per
    update, past the soft limit of 1024 open files -> «received 0 items of ancdata»
    and BrokenProcessPool (run e3-a, 11-12-2026). Bytes carry no descriptors."""
    return pickle.dumps(rec, protocol=pickle.HIGHEST_PROTOCOL)


def unpack_episode(blob: bytes) -> dict:
    return pickle.loads(blob)


def collect_episode_packed(job: dict) -> bytes:
    """`collect_episode` for process pools: the record as bytes (see pack_episode)."""
    return pack_episode(collect_episode(job))


# ---------------------------------------------------------------------------
# learning (main process)
# ---------------------------------------------------------------------------

class LocalCritic(nn.Module):
    """q(green, option) -> local delay (units of the merit scale), from the decider's
    green context (detached), the option (one-hot) and the predictor's consequences."""

    def __init__(self, params: AIParams):
        super().__init__()
        self.n_opt = params.env.n_options
        self.k = params.arch.consequence_k
        self.net = mlp(params.arch.hidden + self.n_opt + self.k, params.e3.critic_hidden, 1, 3,
                       act=params.arch.activation)

    def forward(self, ctx: torch.Tensor, cons: torch.Tensor | None) -> torch.Tensor:
        G, O = ctx.shape[0], self.n_opt
        oh = torch.eye(O).unsqueeze(0).expand(G, O, O)
        parts = [ctx.unsqueeze(1).expand(G, O, ctx.shape[1]), oh]
        if self.k:
            parts.append(cons if cons is not None else ctx.new_zeros(G, O, self.k))
        return self.net(torch.cat(parts, -1)).squeeze(-1)       # [G, O]


def _f(x) -> float:
    return float(torch.as_tensor(x).detach())


def _corr(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() < 1e-12 or y.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


class E3Learner:
    """Policy (TrafficNet), frozen reference policy (E2), local critic, optimizers."""

    def __init__(self, params: AIParams, theta0: np.ndarray, theta_ref: np.ndarray | None = None):
        self.params = params
        e3 = params.e3
        self.net = TrafficNet(params)
        set_flat(self.net, theta0)
        self.ref = TrafficNet(params).eval()
        set_flat(self.ref, theta0 if theta_ref is None else theta_ref)
        for p in self.ref.parameters():
            p.requires_grad_(False)
        self.train_names = []
        for n, p in self.net.named_parameters():
            on = e3.train_subset == "all" or n.startswith(HEAD_PREFIXES)
            p.requires_grad_(on)
            if on:
                self.train_names.append(n)
        self.opt = torch.optim.Adam([p for p in self.net.parameters() if p.requires_grad], lr=e3.lr)
        torch.manual_seed(e3.seed)
        self.critic = LocalCritic(params)
        self.copt = torch.optim.Adam(self.critic.parameters(), lr=e3.critic_lr)
        self.scale = None          # running RMS of the measured merit (veh·s)
        self.critic_r = float("nan")
        self._ctx = None
        self.net.ctx.register_forward_hook(self._grab)

    def _grab(self, mod, inp, out):
        self._ctx = out

    def theta(self) -> np.ndarray:
        return torch.nn.utils.parameters_to_vector(self.net.parameters()).detach().numpy().astype(np.float64)

    # --- critic ------------------------------------------------------------
    def _pairs(self, s):
        g = torch.tensor(s["green"], dtype=torch.long)
        return g, s["a"][g], s["b"][g], torch.tensor(s["delta"], dtype=torch.float32)

    def _ctx_of(self, s) -> torch.Tensor:
        with torch.no_grad():
            self.net(s["obs"], s["memory"], s["cons"])
        return self._ctx.detach()

    def critic_eval(self, states, ctxs) -> tuple[list, list]:
        pred, meas = [], []
        with torch.no_grad():
            for s, ctx in zip(states, ctxs):
                if not s["green"]:
                    continue
                q = self.critic(ctx, s["cons"])
                g, a, b, d = self._pairs(s)
                pred += (q[g, b] - q[g, a]).tolist()
                meas += (d / self.scale).tolist()
        return pred, meas

    def critic_fit(self, states, ctxs) -> float:
        e3 = self.params.e3
        loss_v = float("nan")
        data = [(s, c) for s, c in zip(states, ctxs) if s["green"]]
        if not data:
            return loss_v
        for _ in range(e3.critic_epochs):
            self.copt.zero_grad()
            tot, n = 0.0, 0
            for s, ctx in data:
                q = self.critic(ctx, s["cons"])
                g, a, b, d = self._pairs(s)
                err = (q[g, b] - q[g, a]) - (d / self.scale).clamp(-e3.adv_clip * 2, e3.adv_clip * 2)
                tot = tot + (err ** 2).sum()
                n += len(g)
            loss = tot / max(1, n)
            loss.backward()
            self.copt.step()
            loss_v = _f(loss)
        return loss_v

    # --- update ------------------------------------------------------------
    def update(self, episodes: list[dict]) -> dict:
        """One update from a batch of collected episodes. Returns diagnostics."""
        e3 = self.params.e3
        states = [s for ep in episodes for s in ep["states"]]
        multi = torch.tensor(episodes[0]["multi_stage"])[torch.tensor(episodes[0]["green_ctrl"])] \
            if episodes else None
        deltas = np.array([d for s in states for d in s["delta"]], float)
        info: dict = {"n_states": len(states), "n_pairs": int(len(deltas)),
                      "n_cand": int(sum(s["n_cand"] for s in states))}
        if len(deltas):
            rms = float(np.sqrt(np.mean(deltas ** 2)))
            self.scale = rms if self.scale is None else e3.scale_ema * self.scale + (1 - e3.scale_ema) * rms
            h1 = [x for s in states for x in s["half1"]]
            h2 = [x for s in states for x in s["half2"]]
            info.update(merit_rms=rms, merit_mean=float(deltas.mean()), split_half_r=_corr(h1, h2),
                        frac_a_better=float((deltas > 0).mean()))
            dg = np.array([x for s in states for x in s.get("dgreen", [])], float)
            if len(dg) == len(deltas):
                info["mean_abs_dgreen"] = float(np.abs(dg).mean())
                info["r_merit_vs_dgreen"] = _corr(np.abs(dg), np.abs(deltas))
            # sanity: the predictor's consequence (stopped metres of the node) of b minus a
            if states and states[0]["cons"] is not None:
                pc = [float(s["cons"][g, s["b"][g], 0] - s["cons"][g, s["a"][g], 0])
                      for s in states for g in s["green"]]
                info["r_merit_vs_predictor"] = _corr(pc, deltas)
        if self.scale is None:
            info["skipped"] = True
            return info
        info["scale"] = self.scale

        # critic: out-of-sample r on this batch first (gate), then fit on it
        ctxs = [self._ctx_of(s) for s in states]
        pred, meas = self.critic_eval(states, ctxs)
        r_new = _corr(pred, meas)
        info["critic_r_oos"] = r_new
        if np.isfinite(r_new):
            self.critic_r = r_new if not np.isfinite(self.critic_r) else 0.5 * self.critic_r + 0.5 * r_new
        info["critic_r_ema"] = self.critic_r
        use_critic = np.isfinite(self.critic_r) and self.critic_r >= e3.critic_min_r and e3.critic_weight > 0
        info["critic_used"] = bool(use_critic)

        # targets per state: (greens, options, advantages, weights) and the critic advantages
        targets = []
        with torch.no_grad():
            for s, ctx in zip(states, ctxs):
                g = torch.tensor(s["green"], dtype=torch.long)
                aa, ab = pair_advantages(np.array(s["delta"]), self.scale, e3.adv_clip)
                bo = s["b"][g]
                gi, oi = [g, g], [s["a"][g], bo]
                ai = [torch.tensor(aa, dtype=torch.float32), torch.tensor(ab, dtype=torch.float32)]
                wi = [torch.ones(len(g)),
                      b_weights(s["logp_old"][g, bo], e3.alt_source, self.params.env.n_options, e3.is_clip)]
                if use_critic:
                    q = self.critic(ctx, s["cons"])
                    pi = s["logp_old"].exp()
                    qbar = (pi * q).sum(-1)
                    mask = multi.clone()
                    mask[g] = False      # measured greens use the measurement; the rest the critic
                    gc = torch.nonzero(mask).squeeze(-1)
                    a_c = -(q[gc, s["a"][gc]] - qbar[gc]).clamp(-e3.adv_clip, e3.adv_clip)
                    gi.append(gc)
                    oi.append(s["a"][gc])
                    ai.append(a_c)
                    wi.append(torch.full((len(gc),), float(e3.critic_weight)))
                targets.append((torch.cat(gi), torch.cat(oi), torch.cat(ai), torch.cat(wi)))
        n_terms = sum(float(t[3].sum()) for t in targets)
        stats = {"pg": 0.0, "kl": 0.0, "ent": 0.0, "clipfrac": 0.0}
        ref_logp = []
        with torch.no_grad():
            for s in states:
                ref_logp.append(torch.log_softmax(self.ref(s["obs"], s["memory"], s["cons"]).logits, -1))
        for ep in range(e3.epochs):
            self.opt.zero_grad()
            pg_tot = 0.0
            kl_tot = 0.0
            ent_tot = 0.0
            clipped, nt = 0.0, 0.0
            for s, (g, o, adv, wt), lref in zip(states, targets, ref_logp):
                out = self.net(s["obs"], s["memory"], s["cons"])
                logp = torch.log_softmax(out.logits, -1)
                if len(g):
                    ratio = torch.exp(logp[g, o] - s["logp_old"][g, o])
                    r_c = ratio.clamp(1 - e3.ppo_clip, 1 + e3.ppo_clip)
                    term = -torch.min(ratio * adv, r_c * adv) * wt
                    pg_tot = pg_tot + term.sum() / max(n_terms, 1e-9)
                    clipped += float(((ratio - 1).abs() > e3.ppo_clip).float().mul(wt).sum())
                    nt += float(wt.sum())
                p = logp.exp()
                kl = (p * (logp - lref)).sum(-1)[multi].mean()
                ent = -(p * logp).sum(-1)[multi].mean()
                kl_tot = kl_tot + kl / len(states)
                ent_tot = ent_tot + ent / len(states)
            loss = pg_tot + e3.kl_coef * kl_tot - e3.entropy_coef * ent_tot
            loss.backward()
            self.opt.step()
            if ep == 0:
                stats.update(pg=_f(pg_tot), kl=_f(kl_tot), ent=_f(ent_tot))
            stats["clipfrac"] = clipped / max(nt, 1e-9)
        stats["kl_last"] = _f(kl_tot)
        info.update(stats)
        info["critic_loss"] = self.critic_fit(states, ctxs)
        return info

    # --- checkpoint ---------------------------------------------------------
    def state_dict(self) -> dict:
        return {"net": copy.deepcopy(self.net.state_dict()), "opt": copy.deepcopy(self.opt.state_dict()),
                "critic": copy.deepcopy(self.critic.state_dict()), "copt": copy.deepcopy(self.copt.state_dict()),
                "scale": self.scale, "critic_r": self.critic_r}

    def load_state_dict(self, d: dict) -> None:
        self.net.load_state_dict(d["net"])
        self.opt.load_state_dict(d["opt"])
        self.critic.load_state_dict(d["critic"])
        self.copt.load_state_dict(d["copt"])
        self.scale, self.critic_r = d["scale"], d["critic_r"]
