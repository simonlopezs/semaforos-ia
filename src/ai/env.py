"""
Pulse environment for stage E2 (docs/arquitectura-red.md): the TrafficNet
decides the greens of every node each pulse in the Rust simulator.

Episode (A1, A9, A10):
  1. world of the episode: `randomize.sample_world(seed, c)` (A11–A14), applied
     to the EnvSpec (config + `EnvSpec.world` for A12 / motorcycles);
  2. simulator (`RustSim`), warm-up 900 s with the fixed plan (A9);
  3. 60 min of pulses of 180 s: observe (`ObsBuilder`) -> consequences of every
     option (`ConsequenceProvider`, GreyBoxEnsemble, `params.predictor.use`;
     zeros when off) -> `TrafficNet` (memory between pulses) -> options
     -5..+5 s per green (`apply_options`, 5–60 s) -> `Core.set_plan` of
     every node (enters when its cycle ends, A5);
  4. fitness = -TTI B open (`params.env.objective = "tti_total_open"`): the
     window's `tti_total_open` of the Rust core = (travel time of the trips that
     ended + of those under way + the wait of every request not yet in, the
     virtual backlog included) / (their optimal time). It is exactly the
     objective, not a proxy. It is NOT proportional to
     -(delay + entry wait): the denominator (optimal time of the trips counted)
     changes with what has finished, so the delay form would reward a plan for
     leaving long trips unfinished. A plan cannot improve it by serving less.
     Other objectives: "tti_mean_open" (TTI A open) and "delay"
     (-(total delay + entry wait incl. backlog), vehicle-hours).
     Reported with it: TTI A open, TTI A / B and PTI of the finished trips,
     completed trips, virtual backlog and entry backlog, spillback, delay.

Speed: all candidates of a generation share the world (common seeds), so the
simulator after the warm-up is built once per process and (seed, c) and every
candidate runs on `RustSim.clone()` of it (exact copy: same results as
building it again).

    evaluate(theta, EpisodeSpec) -> fitness        # for ESTrainer (module level)
    run_episode(...) -> dict                        # full record
    run_episode(plan=None, ...) -> the fixed plan, through the same loop

`EpisodeSpec.payload` may carry {"params": AIParams.to_dict(), "setup": {...}};
without it, the initial AIParams and the Aguirre setup are used.
"""
from __future__ import annotations

import json
import time
from collections import OrderedDict
from dataclasses import dataclass, replace

import numpy as np
import torch

from src.ai.model import (TrafficNet, apply_options, coord_features, coord_options_to_deltas,
                          select_options, set_flat)
from src.ai.obs import ObsBuilder
from src.ai.consequences import ConsequenceProvider
from src.ai.params import AIParams
from src.ai.randomize import sample_world
from src.simulation.control import apply_fixed_greens  # noqa: F401  (re-exported for callers)
from src.simulation.parallel import EnvSpec, build_sim

AGUIRRE = "data/cities/la-serena-aguirre-ruta5-v1.json"


def plan_from_json(d: dict) -> list[list[float]]:
    """Greens per controller (signalised_ids order = order by position) from
    the CMA-ES JSON. Keys of `greens`: "k:x,y" (`node_labels`, k = the order)
    or, in older files, the ids listed in `node_ids` (random per process: only
    their order matters)."""
    g = d["greens"]
    keys = d.get("node_labels") or d.get("node_ids")
    if keys is None:
        keys = sorted(g, key=lambda k: int(str(k).split(":", 1)[0]))
    return [[float(x) for x in g[k]] for k in keys]


@dataclass
class Setup:
    """The scenario (what the optimized fixed plan was tuned on)."""
    city: str = AGUIRRE
    traffic_level: float = 1.0
    max_vehicles: int = 3000
    start_hour: float = 7.5
    static_demand: bool = True
    chunk_s: float = 180.0       # warm-up in pulse-length chunks (turning matrix memory)
    scenario: str = ""           # dynamic scenario (src/ai/scenarios.py): surge, incident; "" = none
    static_hour: int | None = None  # static demand: this hour of the table (None = the busiest)

    @classmethod
    def from_dict(cls, d: dict | None) -> Setup:
        return cls(**(d or {}))


def base_spec(seed: int, setup: Setup | None = None, warm_plan=None) -> EnvSpec:
    """The calibrated scenario, no warm-up (the environment does it)."""
    s = setup or Setup()
    kw = {}
    if warm_plan is not None:
        kw = {"control": "fixed", "control_options": {"greens": [list(g) for g in warm_plan]}}
    dopts = {}
    if s.static_demand:
        dopts = {"static": True, **({"static_hour": s.static_hour} if s.static_hour is not None else {})}
    from src.simulation.eod_demand import demand_growth_from_env   # SEMAFOROS_DEMAND (A57)
    g = demand_growth_from_env()
    if g is not None:
        dopts["growth"] = g
    return EnvSpec(seed=int(seed), city=s.city,
                   config={"traffic_level": s.traffic_level, "max_vehicles": s.max_vehicles},
                   demand="eod", demand_options=dopts,
                   start_hour=s.start_hour, randomize_signals=False, warmup_s=0.0,
                   engine="rust", **kw)


def world_spec(seed: int, curriculum: float, setup: Setup | None = None, params=None,
               warm_plan=None) -> EnvSpec:
    """EnvSpec of the episode's world. c = 0: the calibrated scenario, no hook
    (identical to `base_spec`)."""
    spec = base_spec(seed, setup, warm_plan)
    if curriculum <= 0:
        return spec
    w = sample_world(seed, curriculum, spec.config, params)
    spec = w.apply_to_spec(spec)
    return replace(spec, world=w.demand_hook() if w.needs_demand_hook else None)


# ---------------------------------------------------------------------------
# warm worlds (one per process, seed, curriculum, warm plan)
# ---------------------------------------------------------------------------

@dataclass
class Warm:
    sim: object
    builder: ObsBuilder
    state: dict
    greens: list
    build_s: float


_WARM: OrderedDict = OrderedDict()
_WARM_MAX = 2


def warm_world(seed: int, curriculum: float, setup: Setup, params: AIParams,
               warm_plan=None) -> Warm:
    key = (int(seed), round(float(curriculum), 6), json.dumps(setup.__dict__, sort_keys=True),
           None if warm_plan is None else json.dumps(warm_plan))
    if key in _WARM:
        _WARM.move_to_end(key)
        return _WARM[key]
    t0 = time.time()
    sim = build_sim(world_spec(seed, curriculum, setup, params.world, warm_plan))
    builder = ObsBuilder(sim, params.obs)
    builder.reset_matrix(sim)
    left = params.env.warmup_s
    while left > 1e-9:
        n = min(setup.chunk_s, left)
        sim.step(n)
        builder.update_matrix(sim)
        left -= n
    sim.metrics.window()          # measures start after the warm-up
    greens = [list(g) for g in sim.core.fixed_greens()]
    w = Warm(sim, builder, builder.snapshot_state(), greens, time.time() - t0)
    _WARM[key] = w
    while len(_WARM) > _WARM_MAX:
        _WARM.popitem(last=False)
    return w


# ---------------------------------------------------------------------------
# the episode
# ---------------------------------------------------------------------------

_NETS: dict = {}


def get_net(params: AIParams) -> TrafficNet:
    key = json.dumps({"arch": params.arch.__dict__, "obs": params.obs.__dict__,
                      "env": params.env.__dict__}, sort_keys=True, default=str)
    if key not in _NETS:
        if len(_NETS) > 2:
            _NETS.clear()
        _NETS[key] = TrafficNet(params).eval()
    return _NETS[key]


def step_with_events(sim, seconds: float, events: list, state: dict, stepper=None) -> None:
    """sim.step(seconds), firing the scenario events (t_rel, fn(sim)) at their
    time (relative to state["t0"]) between steps; state["i"] = the next one."""
    end = sim.time + seconds
    half = sim.dt / 2.0
    while True:
        i = state["i"]
        nxt = state["t0"] + events[i][0] if i < len(events) else float("inf")
        if nxt <= sim.time + half:
            events[i][1](sim)
            state["i"] = i + 1
            continue
        seg = min(end, nxt) - sim.time
        if seg < half:
            return
        n = round(seg / sim.dt) * sim.dt
        (stepper or (lambda s_, k: s_.step(k)))(sim, n)


def run_episode(theta=None, seed: int = 0, curriculum: float = 0.0, params: AIParams | None = None,
                setup: Setup | None = None, policy_mode: str = "argmax", policy_seed: int = 0,
                plan=None, warm_plan=None, options=None, mpc=False, plan_schedule=None,
                coord=None, coord_policy: str | None = None) -> dict:
    """One episode. `theta`: parameter vector of the TrafficNet; None = no
    network: the greens stay as they are, or become `plan` (list of greens per
    controller, set right after the warm-up; `warm_plan`: the plan is also
    the one of the warm-up). `options`: a fixed option index for every green
    instead of the network (tests). `mpc`: no network, the greens come from the
    model-predictive controller (src/ai/mpc.py, params.mpc: option set, lambda, rounds).
    `plan_schedule`: [(t_rel_s, plan)], plans pushed at those times of the window
    (time-of-day Webster; replaces `plan`). Scenario events: `setup.scenario`.
    Coordination (A52, docs/coordinacion-desfases.md): `coord(co, greens) -> (cycle, phase)` sets
    the cycle of each group and the offset of each controller right after the warm-up
    (green wave, optimised offsets); `coord_policy` "zero" | "random": no network, those
    coordination actions every pulse (smoke tests); with `env.coordination` the network's own
    heads decide them. Off by default."""
    params = params or AIParams()
    setup = setup or Setup()
    env = params.env
    t0 = time.time()
    w = warm_world(seed, curriculum, setup, params, warm_plan)
    t_warm = time.time() - t0
    t1 = time.time()
    sim = w.sim.clone()
    req0 = sim.core.snapshot()["requests"]
    ab0 = np.asarray(sim.core.aborted_by_dir())
    b = w.builder
    b.restore_state(w.state)
    greens = [list(g) for g in w.greens]
    core = sim.core
    n_pulses = int(round(env.episode_s / env.pulse_s))
    net = None
    if theta is not None:
        net = get_net(params)
        set_flat(net, theta)
    cons = ConsequenceProvider(b, params) if (net is not None and params.predictor.use) else None
    t_cons = 0.0
    ctl = None
    if mpc:
        from src.ai.mpc import MPC
        ctl = MPC(b, params)
    gen = torch.Generator().manual_seed(int(policy_seed))
    memory = None
    mods = 0.0
    t_net = 0.0

    def push(new_greens):
        for c, g in enumerate(new_greens):
            if len(g) >= 2:
                core.set_plan(c, [float(x) for x in g], env.min_green_s, env.max_green_s)

    if plan is not None:
        greens = [list(g) for g in plan]
        push(greens)
    co = None
    if coord is not None or coord_policy or (net is not None and env.coordination):
        from src.ai.coordination import Coordination
        co = Coordination(sim, env)
        node_group = torch.full((b.n_nodes,), -1, dtype=torch.long)
        node_group[torch.as_tensor(b.ctrl_node, dtype=torch.long)] = torch.as_tensor(co.s.group, dtype=torch.long)
        cgen = np.random.default_rng(int(policy_seed))
        coord_hist = np.zeros((2, env.n_coord_options), dtype=np.int64)
    if coord is not None:
        cyc, ph = coord(co, greens)
        greens = co.apply_targets(greens, cyc, ph)
    ev = []
    if setup.scenario:
        from src.ai.scenarios import events as scenario_events
        ev = scenario_events(setup, sim)
    for t_rel, pl in (plan_schedule or []):
        ev.append((float(t_rel), lambda s_, pl=pl: push([list(g) for g in pl])))
    ev.sort(key=lambda e: e[0])
    ev_state = {"t0": sim.time, "i": 0}
    center = env.half_options
    opt_counts = np.zeros(env.n_options, dtype=np.int64)
    for _ in range(n_pulses):
        if ctl is not None:
            ta = time.time()
            new = ctl.decide(sim, greens)
            mods += float(np.abs(b.flat_greens(new) - b.flat_greens(greens)).mean())
            greens = new
            push(greens)
            t_net += time.time() - ta
        elif net is not None or options is not None:
            ta = time.time()
            obs = b.observe(sim, greens)
            if net is not None:
                c = None
                if cons is not None:
                    tc = time.time()
                    c = cons.tensor(sim)
                    t_cons += time.time() - tc
                with torch.no_grad():
                    if net.coordination:
                        nph = np.full(b.n_nodes, np.nan)
                        ncy = np.full(b.n_nodes, 1.0)
                        for k in range(b.n_ctrl):
                            if co.s.group[k] >= 0:
                                nph[b.ctrl_node[k]] = co.phase[k]
                                ncy[b.ctrl_node[k]] = co.cycle_of(k)
                        out = net(obs, memory, c, coord_groups=node_group,
                                  coord_x=coord_features(nph, ncy))
                    else:
                        out = net(obs, memory, c)
                memory = out.memory
                logits = out.logits.clone()
                logits[:, center] += env.keep_bonus
                idx = select_options(logits, policy_mode, gen)
                opt_counts += torch.bincount(idx, minlength=env.n_options).numpy()
            else:
                idx = torch.full((obs.n_greens,), int(options), dtype=torch.long)
            cur = torch.tensor(b.flat_greens(greens), dtype=torch.float32)
            new = apply_options(cur, idx, env).numpy()
            new = b.split_greens(new)
            # nodes with a single stage have no plan to change
            new = [g if len(g) >= 2 else old for g, old in zip(new, greens)]
            if co is not None and (net is not None and net.coordination or coord_policy):
                K, Oc = co.s.n_groups, env.n_coord_options
                if net is not None and net.coordination:
                    ic = select_options(out.cycle_logits, policy_mode, gen) if K else torch.zeros(0, dtype=torch.long)
                    io = select_options(out.offset_logits[torch.as_tensor(b.ctrl_node, dtype=torch.long)],
                                        policy_mode, gen)
                elif coord_policy == "random":
                    ic = torch.as_tensor(cgen.integers(0, Oc, K), dtype=torch.long)
                    io = torch.as_tensor(cgen.integers(0, Oc, b.n_ctrl), dtype=torch.long)
                else:       # zero
                    ic = torch.full((K,), env.coord_half_options, dtype=torch.long)
                    io = torch.full((b.n_ctrl,), env.coord_half_options, dtype=torch.long)
                coord_hist[0] += np.bincount(ic.numpy(), minlength=Oc)
                coord_hist[1] += np.bincount(io.numpy(), minlength=Oc)
                new = co.step(new, coord_options_to_deltas(ic, env).numpy(),
                              coord_options_to_deltas(io, env).numpy())
            mods += float(np.abs(b.flat_greens(new) - b.flat_greens(greens)).mean())
            greens = new
            push(greens)
            t_net += time.time() - ta
        step_with_events(sim, env.pulse_s, ev, ev_state)
        b.update_matrix(sim)
        if ctl is not None:
            ctl.after_step(sim)
    m = sim.metrics.window()
    tti = sim.metrics.tti(True)
    delay_s = m["total_delay_s"] + m["entry_wait_s"]
    # A1 / A2 (docs/revision-realismo-2026-12.md): trips that ended, aborted
    # ones and where, entry backlog, per request of the window
    requests = m["requests"] - req0
    ab = np.asarray(sim.core.aborted_by_dir()) - ab0
    abort_top = [{"dir": int(d), "n": int(ab[d]), "label": dir_label(sim, int(d))}
                 for d in np.argsort(-ab)[:10] if ab[d] > 0]
    fitness = {"tti_total_open": -m["tti_total_open"], "tti_mean_open": -m["tti_mean_open"],
               "delay": -delay_s / 3600.0}[env.objective]
    return {
        "fitness": fitness,
        "tti_b_open": m["tti_total_open"], "tti_a_open": m["tti_mean_open"],
        "delay_veh_h": delay_s / 3600.0, "entry_wait_veh_h": m["entry_wait_s"] / 3600.0,
        "virtual_backlog": m["virtual_backlog"], "entry_backlog": m["entry_backlog"],
        "tti_b": m["tti_total"], "tti_a": m["tti_mean"], "pti": m["pti"],
        "tti_b_unfinished": tti["tti_total"], "tti_a_unfinished": tti["tti_mean"],
        "spillback_s": m["spillback_s"], "total_stops": m["total_stops"], "completed_trips": m["completed_trips"],
        "tti_completed": m["tti_completed"], "aborted_trips": m["aborted_trips"],
        "aborted_offmap": m["aborted_offmap"], "requests": requests,
        "completion_ratio": m["completed_trips"] / requests if requests else 0.0,
        "delay_per_request_s": delay_s / requests if requests else 0.0,
        "abort_top": abort_top,
        "mean_abs_change_s": mods / max(1, n_pulses),
        "opt_hist": [int(x) for x in opt_counts],
        "seed": int(seed), "curriculum": float(curriculum),
        **({"incident": sim.incident} if hasattr(sim, "incident") else {}),
        "wall_s": round(time.time() - t0, 2), "warm_s": round(t_warm, 2),
        "run_s": round(time.time() - t1, 2), "net_s": round(t_net, 2), "cons_s": round(t_cons, 2),
        **({"mpc": ctl.summary()} if ctl is not None else {}),
        **({"coord_hist": coord_hist.tolist(), "coord_groups": co.s.n_groups,
            "coord_cycles": [round(float(x), 1) for x in co.cycle]} if co is not None else {}),
    }


def dir_label(sim, d: int) -> str:
    """'street → junction (its streets)' of dir d of the core's export
    (d = 2 * street + backward, streets in City.streets order)."""
    city = sim.city
    st = list(city.streets.values())[d // 2]
    node = st.end_intersection_id if d % 2 == 0 else st.start_intersection_id
    names = sorted({city.streets[k].name for k in city.intersections[node].street_ids
                    if k in city.streets} - {""})
    return f"{st.name} → {' / '.join(names[:3])}"


# ---------------------------------------------------------------------------
# for ESTrainer
# ---------------------------------------------------------------------------

def _from_spec(spec) -> tuple[AIParams, Setup]:
    p = spec.payload or {}
    return (AIParams.from_dict(p["params"]) if p.get("params") else AIParams(),
            Setup.from_dict(p.get("setup")))


def evaluate_record(theta, spec) -> dict:
    params, setup = _from_spec(spec)
    return run_episode(theta, seed=spec.seed, curriculum=spec.curriculum, params=params,
                       setup=setup, policy_mode=spec.policy_mode, policy_seed=spec.policy_seed)


def evaluate(theta, spec) -> float:
    """evaluate(vector, EpisodeSpec) -> fitness (higher is better), picklable."""
    torch.set_num_threads(1)
    return float(evaluate_record(theta, spec)["fitness"])


def evaluate_info(theta, spec) -> dict:
    """Like evaluate, plus the option histogram (ESTrainer logs it for the centre policy)."""
    torch.set_num_threads(1)
    r = evaluate_record(theta, spec)
    return {"fitness": float(r["fitness"]), "opt_hist": r["opt_hist"],
            "mean_abs_change_s": r["mean_abs_change_s"]}
