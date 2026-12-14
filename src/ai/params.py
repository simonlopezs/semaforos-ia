"""
Every number of the network, its training and the world randomization, with
its initial value: the code counterpart of the living list in
docs/supuestos-modelo.md («Parámetros de arquitectura», A1–A20) and
docs/arquitectura-red.md. Nothing in src/ai/ hard-codes one of these.

Each field carries `metadata={"ref": "A#"}` when it comes from the living list
(`refs()` lists them). When a value changes, change it there and here.

    p = AIParams()                       # initial values
    p = AIParams.from_dict({"arch": {"hidden": 32}})   # partial override
    p.to_dict()                          # JSON-able, saved with checkpoints
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass


def _f(default, ref: str = "", **kw):
    """Field with an A# reference; mutable defaults are deep-copied."""
    meta = {"ref": ref} if ref else {}
    if isinstance(default, (dict, list)):
        return field(default_factory=lambda: copy.deepcopy(default), metadata=meta, **kw)
    return field(default=default, metadata=meta, **kw)


# ---------------------------------------------------------------------------
# Observation schema (A8): feature names and scales
# ---------------------------------------------------------------------------

# Per movement (incoming lane/street -> outgoing street). Physical magnitudes,
# the same in any city (A8, A18). Scales divide the raw value (metres, s, …)
# so the encoder sees numbers of order 1.
MOVEMENT_FEATURES = {
    "stopped_m": 100.0,          # metres of stopped queue (real lengths + gaps)
    "moving_m": 100.0,           # metres occupied by vehicles still moving
    "occupancy_ratio": 1.0,      # occupied metres / storage metres of the lanes
    "occupancy_trend": 0.1,      # change of occupancy_ratio per minute
    "turn_intent_share": 1.0,    # share of the lane(s) heading to this exit (A19)
    "tail_to_upstream_m": 100.0, # distance from the queue's tail to the previous node
    "green_s": 60.0,             # current green serving this movement (0 if none)
    "lanes": 3.0,                # lanes allowed for this movement
    "storage_m": 200.0,          # storage capacity of those lanes, metres
}
# Per directed street (edge of the graph)
EDGE_FEATURES = {
    "length_m": 200.0,
    "lanes": 3.0,
    "storage_m": 500.0,
    "occupied_frac": 1.0,
    "tail_to_upstream_m": 200.0,
}
# Per node (intersection); unsignalised nodes have n_stages = 0
NODE_FEATURES = {
    "n_stages": 4.0,
    "cycle_s": 120.0,
    "signalised": 1.0,
}
# Per green (stage of a signalised node): what the decision acts on
GREEN_FEATURES = {
    "green_s": 60.0,             # current green (A6: starts at the fixed plan)
    "stage_pos": 1.0,            # position in the stage order, 0..1
    "lost_s": 10.0,              # yellow + all-red after this stage (A4)
    "green_share": 1.0,          # green_s / cycle
}


@dataclass
class ObsParams:
    """A8: what the network sees. Order of the dicts = column order."""
    movement: dict = _f(MOVEMENT_FEATURES, "A8")
    edge: dict = _f(EDGE_FEATURES, "A8")
    node: dict = _f(NODE_FEATURES, "A8")
    green: dict = _f(GREEN_FEATURES, "A8")


# ---------------------------------------------------------------------------
# Environment contract (docs/supuestos-modelo.md, «Contrato del entorno»)
# ---------------------------------------------------------------------------

@dataclass
class EnvParams:
    pulse_s: float = _f(180.0, "A1")          # length of a pulse
    max_delta_s: int = _f(5, "A2")            # change per green and pulse: -A2..+A2 s
    # A29 for the network (A50): option step in s (1 = the 11 options -5..+5; 5 with max_delta_s 15 = the 7 options of the MPC)
    step_s: int = 1
    min_green_s: float = _f(5.0, "A3")
    max_green_s: float = _f(60.0, "A3")
    # A4 (yellow / all-red: the current plan's), A5 (apply at the end of the
    # running cycle: Core.set_plan) and A6 (start from the fixed plan) are
    # rules of the simulator, not numbers; recorded here for the list.
    start_plan: str = _f("fixed", "A6")       # "fixed" | "webster"
    warmup_s: float = _f(900.0, "A9")
    episode_s: float = _f(3600.0, "A9")
    objective: str = _f("tti_total_open", "A10")  # tti_total_open (TTI B open) | tti_mean_open | delay
    # Fixed (non-learnable) logit bonus on the "no change" option. Off since e2-c:
    # with near-tied logits it won the argmax everywhere and the policy collapsed
    # to "0 s" (see "Entrenamiento E2"). The soft, learnable version is
    # ArchParams.center_bias_init (A21).
    keep_bonus: float = 0.0
    # A52 (docs/coordinacion-desfases.md): coordination levers. Off: the network only
    # moves the greens (E2); on: heads for the cycle of each group and the offset of each node.
    coordination: bool = _f(False, "A52")
    coord_max_delta_s: int = _f(10, "A52")    # change per pulse of C and of phi: -10..+10 s
    coord_step_s: int = _f(5, "A52")          # in steps of 5 s: 5 options {-10, -5, 0, +5, +10}
    cycle_min_s: float = _f(40.0, "A52")      # bounds of the group cycle (A46 floor)
    cycle_max_s: float = _f(120.0, "A52")
    coord_max_dist_m: float = _f(400.0, "A52")  # signals within this path distance share a group

    @property
    def coord_half_options(self) -> int:
        return int(self.coord_max_delta_s // self.coord_step_s)

    @property
    def n_coord_options(self) -> int:
        return 2 * self.coord_half_options + 1

    @property
    def half_options(self) -> int:
        """Options on each side of "no change" (the centre index)."""
        return int(self.max_delta_s // self.step_s)

    @property
    def n_options(self) -> int:
        return 2 * self.half_options + 1


# ---------------------------------------------------------------------------
# Network architecture (docs/arquitectura-red.md)
# ---------------------------------------------------------------------------

@dataclass
class ArchParams:
    hidden: int = 64                  # width of node / movement embeddings
    movement_layers: int = 2          # MLP depth of the movement encoder
    node_pool: str = "meanmax"        # movement -> node aggregation: mean | sum | max | meanmax
    rounds: int = 3                   # message rounds between nodes (doc: 3–4)
    share_round_weights: bool = False # same message weights in every round
    use_upstream: bool = True         # also send messages against the flow (spillback)
    memory: bool = True               # GRUCell memory per node between pulses
    green_hidden: int = 32            # width of the green (stage) embedding
    option_emb: int = 8               # embedding of each option (delta)
    consequence_k: int = 3            # features per option from the predictor (0 = none)
    decider_layers: int = 2
    critic_pool: str = "meanmax"      # node -> network pooling for the value
    critic_layers: int = 2
    activation: str = "silu"
    layer_norm: bool = True
    # A21: initial value (learnable) of the per-option logit bias on the "0 s"
    # option (centre). A soft prior toward the fixed plan; the other 10 start at 0.
    center_bias_init: float = _f(0.5, "A21")


@dataclass
class PredictorParams:
    """Placeholder until the measurement in
    docs/investigacion/06-matriz-virajes-mini-simulador.md defines the physics."""
    use: bool = False                 # hook GreyBoxEnsemble to the decider (False: consequences = 0)
    ensemble: int = 3                 # doc: 3–5 copies; spread = uncertainty
    horizon_pulses: int = _f(1, "A20")  # doc: 1–3
    every_pulses: int = _f(1, "A23")    # run the look-ahead every k pulses (1 = every pulse); in between the decider reuses the last consequences
    discharge_m_per_green_s: float = 0.0  # placeholder physics: metres of queue served per extra green s
    noise: float = 0.0                # spread between placeholder copies (relative)
    consequence_features: list = _f(["d_stopped_m_node", "d_occupancy_max", "uncertainty"])


# ---------------------------------------------------------------------------
# Training: evolution strategies (stage E2)
# ---------------------------------------------------------------------------

@dataclass
class ESParams:
    population: int = 32              # candidates per generation (even: antithetic pairs)
    sigma: float = 0.05               # perturbation std
    lr: float = 0.01
    optimizer: str = "adam"           # adam | sgd
    adam_betas: tuple = (0.9, 0.999)
    weight_decay: float = 0.005       # L2 on the parameters (OpenAI-ES)
    rank_shaping: bool = True         # centered ranks instead of raw fitness
    episodes_per_eval: int = 1        # episodes (common seeds) per candidate
    common_seeds: bool = True         # every candidate of a generation sees the same episodes
    policy_mode: str = "argmax"       # argmax | sample
    train_subset: str = "all"         # all | head: ES only on the decider head (ctx, scorer, option emb/bias)
    processes: int = 2                # max parallel evaluation processes (shared machine)
    threads_per_process: int = 1      # torch threads inside each evaluation process
    eval_center_every: int = 1        # evaluate the mean parameters every N generations (0 = never)
    checkpoint_every: int = 10
    seed: int = 0
    generations: int = 200


# ---------------------------------------------------------------------------
# Training: actor-critic with local merit (stage E3, docs/arquitectura-red.md)
# ---------------------------------------------------------------------------

@dataclass
class E3Params:
    # A24: local merit = delay (veh·s) on the ring 1 of the node (dirs in + out), over
    # `horizon_pulses` pulses with the greens held, alternative branch - chosen branch,
    # mean over `merit_seeds` common seeds (doc 06, section 6)
    horizon_pulses: int = _f(2, "A24")
    merit_seeds: int = _f(4, "A24")
    region: str = _f("ring1", "A24")          # ring1 | in (incoming dirs only)
    # A25: branch budget per episode
    decision_pulses: int = _f(3, "A25")       # pulses with branches per episode
    groups_per_pulse: int = _f(3, "A25")      # alternative branches per decision pulse
    group_min_hops: int = _f(5, "A25")        # nodes of one group: ring 2 disjoint and >= this many hops
    # A26: advantage estimator
    alt_source: str = _f("uniform", "A26")    # b independent of a: uniform over the options (pi(b)/q(b) weight) | policy (2-sample RLOO)
    is_clip: float = _f(3.0, "A26")           # cap of the importance weight pi(b)/q(b) of the alternative's term
    adv_clip: float = _f(3.0, "A26")          # advantages / running RMS of the merit, clipped
    scale_ema: float = _f(0.9, "A26")
    # A27: policy update
    episodes_per_update: int = _f(14, "A27")
    lr: float = _f(2e-4, "A27")
    epochs: int = _f(4, "A27")                # passes over each batch
    ppo_clip: float = _f(0.2, "A27")
    kl_coef: float = _f(0.1, "A27")           # KL(pi || pi_E2) toward the starting policy
    entropy_coef: float = _f(0.003, "A27")
    train_subset: str = _f("head", "A27")     # head | all
    curriculum: tuple = _f((0.0, 1.0), "A27") # c ~ U(lo, hi) per episode
    # A28: local-merit critic q(green, option) -> local delay
    critic_hidden: int = _f(64, "A28")
    critic_lr: float = _f(1e-3, "A28")
    critic_epochs: int = _f(20, "A28")
    critic_weight: float = _f(0.5, "A28")     # weight of the critic advantage on non-branched greens
    critic_min_r: float = _f(0.3, "A28")      # gate: out-of-sample r of q(b)-q(a) vs the measured merit
    processes: int = 14
    updates: int = 300
    seed: int = 0


# ---------------------------------------------------------------------------
# Model-predictive control (docs/arquitectura-red.md, «Control predictivo (MPC)»)
# ---------------------------------------------------------------------------

@dataclass
class MPCParams:
    # A29: option set: change per green and pulse -max_delta_s..+max_delta_s in steps of step_s
    # (±15 step 5 = 7 options; ±5 step 1 = the 11 options of the network)
    max_delta_s: int = _f(15, "A29")
    step_s: int = _f(5, "A29")
    # A30: objective J = mean(TTI B open) + robust_weight * (p90 - mean) over the held-out seeds
    # (a validation metric, not used inside the controller)
    robust_weight: float = _f(0.5, "A30")
    # A31: spillback penalty = lambda_sb_s x (vehicles queued on a dir) x (0..1 ramp of its queue
    # ratio from spill_theta to full): a full spillback costs like lambda_sb_s s of delay of every
    # vehicle of the affected queue
    lambda_sb_s: float = _f(60.0, "A31")
    # A32: coordinate-descent rounds (round k+1 holds the other greens at round k's choice)
    rounds: int = _f(2, "A32")
    # A33: region (hops around the controller's node) and horizon (pulses) of the prediction;
    # report_s = sampling of the queue for the delay integral (s)
    hops: int = _f(1, "A33")
    horizon_pulses: int = _f(1, "A33")
    report_s: float = _f(30.0, "A33")
    # A34: predictor of the cost: "physics" (queue integrated over the pulse) or "greybox" (end-of-horizon
    # state corrected by the residual ensemble: stopped vehicles x horizon + lambda_sb x P(spillback))
    predictor: str = "physics"
    diagnose: bool = True             # also record predicted vs realized stopped metres per dir

    @property
    def deltas(self) -> list:
        n = int(self.max_delta_s // self.step_s)
        return [float(self.step_s * k) for k in range(-n, n + 1)]


# ---------------------------------------------------------------------------
# World randomization per episode (A11–A14, A16)
# ---------------------------------------------------------------------------

@dataclass
class RandomizationParams:
    # (lo, hi) of the full range (c = 1). Multiplicative factors are around 1;
    # absolute ranges are around the calibrated value.
    demand_factor: tuple = _f((0.8, 1.2), "A11")          # × traffic_level
    od_sigma: float = _f(0.2, "A12")                      # lognormal per OD cell, renormalized
    distraction_prob: tuple = _f((0.10, 0.20), "A13")     # absolute
    impulsive_factor: tuple = _f((0.5, 1.5), "A13")       # × share of impulsive drivers
    cautious_factor: tuple = _f((0.5, 1.5), "A13")        # × share of cautious drivers
    moto_factor: tuple = _f((0.5, 1.5), "A13")           # × motorcycle weight in the vehicle mix
    navigator_share: tuple = _f((0.10, 0.30), "A13")      # absolute
    gap_factor: tuple = _f((0.85, 1.15), "A13")           # × following distances
    gap_keys: list = _f(["stopped_gap_m", "headway_s"], "A13")  # what "distances" scales
    stopper_prob_factor: tuple = _f((0.5, 1.5), "A14")    # × stopper_prob_per_street
    stopper_share_factor: tuple = _f((0.5, 1.5), "A14")   # × stopper_share of every class
    friction_prob_factor: tuple = _f((0.5, 1.5), "A14")   # × friction_prob_per_street
    # A16: curriculum c in [0, 1] scales the width of every range.
    curriculum_start: float = _f(0.0, "A16")
    curriculum_mode: str = _f("linear", "A16")   # linear (by generation) | fixed
    curriculum_generations: int = _f(100, "A16") # generations to reach c = 1 (linear)


# ---------------------------------------------------------------------------

@dataclass
class AIParams:
    obs: ObsParams = field(default_factory=ObsParams)
    env: EnvParams = field(default_factory=EnvParams)
    arch: ArchParams = field(default_factory=ArchParams)
    predictor: PredictorParams = field(default_factory=PredictorParams)
    es: ESParams = field(default_factory=ESParams)
    world: RandomizationParams = field(default_factory=RandomizationParams)
    e3: E3Params = field(default_factory=E3Params)
    mpc: MPCParams = field(default_factory=MPCParams)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> AIParams:
        """Partial override: unspecified fields keep their initial value."""
        out = cls()
        for name, sub in (d or {}).items():
            target = getattr(out, name)
            for k, v in sub.items():
                if not hasattr(target, k):
                    raise KeyError(f"unknown parameter {name}.{k}")
                cur = getattr(target, k)
                setattr(target, k, tuple(v) if isinstance(cur, tuple) else v)
        return out


def refs(params: AIParams | None = None) -> dict[str, list[str]]:
    """A# of the living list -> fields of the code that implement it."""
    params = params or AIParams()
    out: dict[str, list[str]] = {}
    for group in fields(params):
        sub = getattr(params, group.name)
        if not is_dataclass(sub):
            continue
        for f in fields(sub):
            ref = f.metadata.get("ref")
            if ref:
                out.setdefault(ref, []).append(f"{group.name}.{f.name}")
    return out
