"""
Toy problems to check the trainer and the whole loop (network -> greens ->
fitness) without the simulator. Module-level functions so they can be
evaluated in worker processes.

    quadratic(theta, spec)     -> -mean((theta - target)^2), optional noise per episode seed
    GreenToy / green_toy(theta, spec)
        a small synthetic network (graph.synthetic_graph) where each green
        has a queue that grows with its demand and shrinks with its green;
        the TrafficNet decides -A2..+A2 per green each pulse. Fitness =
        -mean queue (hundreds of metres). Optimum: greens proportional to
        demand, which the network must learn from the queues it sees.
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np
import torch

from src.ai.graph import synthetic_graph
from src.ai.model import TrafficNet, apply_options, scatter_sum, select_options, set_flat
from src.ai.params import AIParams


def quadratic_target(dim: int) -> np.ndarray:
    return np.sin(np.arange(dim) * 0.7) * 2.0


def quadratic(theta: np.ndarray, spec) -> float:
    target = quadratic_target(theta.size)
    noise = spec.payload.get("noise", 0.0) if spec is not None else 0.0
    shift = np.random.default_rng(spec.seed).normal(0, noise, theta.size) if noise else 0.0
    return -float(np.mean((theta - target - shift) ** 2))


# ---------------------------------------------------------------------------

def toy_params() -> AIParams:
    """A small network for the toy (fast ES); same code, other numbers."""
    return AIParams.from_dict({
        "arch": {"hidden": 8, "green_hidden": 4, "option_emb": 4, "rounds": 2,
                 "consequence_k": 0, "decider_layers": 2, "critic_layers": 1},
        "env": {"pulse_s": 180.0},
    })


class GreenToy:
    def __init__(self, params: AIParams | None = None, arms=(4, 3, 4), stages=(2, 3, 2),
                 pulses: int = 6, saturation_m_s: float = 2.0, lost_s: float = 4.0, seed: int = 0):
        self.params = params or toy_params()
        self.base = synthetic_graph(list(arms), list(stages), self.params.obs, seed=seed)
        self.pulses = pulses
        self.sat = saturation_m_s
        self.lost = lost_s
        G = self.base.n_greens
        rng = np.random.default_rng(seed)
        # demand (m of queue per s), between 0.1 and 0.5 m/s per green
        self.demand = rng.uniform(0.1, 0.5, G)
        self.g_col = list(self.params.obs.green).index("green_s")
        self.m_stop = list(self.params.obs.movement).index("stopped_m")
        self.m_green = list(self.params.obs.movement).index("green_s")
        served = scatter_sum(torch.ones(self.base.serve_green.shape[0]), self.base.serve_green, G)
        self.served = served.clamp(min=1.0)

    def observe(self, greens: torch.Tensor, queues: torch.Tensor):
        b = self.base
        mov_x = b.mov_x.clone()
        mov_x[:, self.m_stop] = 0.0
        per = (queues / self.served)[b.serve_green]
        mov_x[b.serve_mov, self.m_stop] = per
        mov_x[b.serve_mov, self.m_green] = greens[b.serve_green]
        green_x = b.green_x.clone()
        green_x[:, self.g_col] = greens
        return replace(b, mov_x=mov_x, green_x=green_x)

    def run(self, net: TrafficNet, seed: int, mode: str = "argmax", policy_seed: int = 0) -> float:
        env = self.params.env
        b = self.base
        rng = np.random.default_rng(seed)
        demand = torch.tensor(self.demand * rng.uniform(0.9, 1.1, self.demand.size), dtype=torch.float32)
        greens = b.green_x[:, self.g_col].clone()
        queues = torch.tensor(rng.uniform(0, 100, b.n_greens), dtype=torch.float32)
        gen = torch.Generator().manual_seed(policy_seed)
        stages = scatter_sum(torch.ones(b.n_greens), b.green_node, b.n_nodes)
        memory, total = None, 0.0
        with torch.no_grad():
            for _ in range(self.pulses):
                out = net(self.observe(greens, queues), memory=memory)
                memory = out.memory
                greens = apply_options(greens, select_options(out.logits, mode, gen), env)
                cycle = (scatter_sum(greens, b.green_node, b.n_nodes) + self.lost * stages)[b.green_node]
                n_cycles = env.pulse_s / cycle
                queues = (queues + env.pulse_s * demand - n_cycles * greens * self.sat).clamp(min=0.0)
                total += float(queues.mean())
        return -total / self.pulses / 100.0


@lru_cache(maxsize=4)
def _toy_and_net(key):
    torch.set_num_threads(1)
    toy = GreenToy()
    net = TrafficNet(toy.params)
    return toy, net


def green_toy(theta: np.ndarray, spec) -> float:
    toy, net = _toy_and_net("default")
    set_flat(net, theta)
    return toy.run(net, spec.seed, spec.policy_mode, spec.policy_seed)


def green_toy_init(seed: int = 0) -> np.ndarray:
    torch.manual_seed(seed)
    from src.ai.model import get_flat
    return get_flat(TrafficNet(toy_params())).numpy().astype(np.float64)
