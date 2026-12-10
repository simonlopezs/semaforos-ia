"""
World randomization per episode with a curriculum (A11–A14, A16 of
docs/supuestos-modelo.md): every knob of demand, population and kerb stops
is drawn *together* each episode, from a seeded RNG.

The curriculum c in [0, 1] scales the width of every range around the
calibrated value: c = 0 gives exactly the base scenario, c = 1 the full
ranges of params.RandomizationParams. The same seed draws the same uniform
numbers at any c, so a world at c = 0.5 is "halfway" to the one at c = 1.

    w = sample_world(seed=7, curriculum=0.3)
    spec = w.apply_to_spec(base_spec)        # SimulationConfig fields (A11, A13, A14)
    # A12 (OD cells) and the motorcycle share live in the demand / city, not
    # in SimulationConfig: apply_to_demand(demand, city, w) does it on the
    # objects that apply_eod_demand returns (see «Hook pendiente» below).

What maps where (SimulationConfig fields, src/simulation/config.py):

  A11 demand ×U(0.8, 1.2)                -> traffic_level (scales every EOD rate)
  A12 OD cells × lognormal(σ), renorm.   -> DemandModel.od_by_hour        [hook]
  A13 distracted 10–20 %                 -> distraction_prob
      impulsive / cautious ±50 % share   -> driver_types[*]["share"] (normal absorbs the rest)
      motorcycles ±50 %                  -> SpawnPoint.vehicle_type_weights   [hook]
      navigators 10–30 %                 -> route_profile_shares (planned / erratic keep their ratio)
      distances ±15 %                    -> driver_types[*][gap_keys] (mean and sd)
  A14 kerb stops ×U(0.5, 1.5)            -> stopper_prob_per_street, stopper_share[*],
                                            friction_prob_per_street

Hook pendiente (no simulator logic touched here): EnvSpec has no field for
the OD noise or the vehicle mix. Proposal: an `EnvSpec.world: dict` (the
`WorldSample.demand_hook()` dict) that parallel.build_sim and
fast_core.shell_sim pass to `randomize.apply_to_demand(demand, city, world)`
right after apply_eod_demand, before the export to Rust (the core reads the
OD tables and vehicle weights from the export, so nothing changes in Rust).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields, replace

import numpy as np

from src.ai.params import RandomizationParams
from src.simulation.config import SimulationConfig


def curriculum_at(generation: int, world: RandomizationParams) -> float:
    """A16 schedule: c for a generation. `linear` grows from
    curriculum_start to 1 in curriculum_generations; `fixed` stays."""
    if world.curriculum_mode == "fixed":
        return float(world.curriculum_start)
    if world.curriculum_mode == "linear":
        n = max(1, world.curriculum_generations)
        return float(min(1.0, world.curriculum_start + (1.0 - world.curriculum_start) * generation / n))
    raise ValueError(f"unknown curriculum mode {world.curriculum_mode!r}")


def _scaled(lo: float, hi: float, base: float, c: float, u: float) -> float:
    """Value for uniform u in [0, 1) on the range shrunk toward base by c."""
    a = base + c * (lo - base)
    b = base + c * (hi - base)
    return a + u * (b - a)


def _base_config(base) -> dict:
    """SimulationConfig field dict: defaults overridden by `base` (dict or config)."""
    if isinstance(base, SimulationConfig):
        return {f.name: copy.deepcopy(getattr(base, f.name)) for f in fields(SimulationConfig)}
    cfg = SimulationConfig(**copy.deepcopy(base or {}))
    return {f.name: copy.deepcopy(getattr(cfg, f.name)) for f in fields(SimulationConfig)}


# Fields this module may change, for apply_to_spec
TOUCHED = ["traffic_level", "distraction_prob", "driver_types", "route_profile_shares",
           "stopper_prob_per_street", "stopper_share", "friction_prob_per_street"]


@dataclass
class WorldSample:
    seed: int
    curriculum: float
    draws: dict                      # the drawn factor / value of each knob
    config: dict                     # SimulationConfig overrides (TOUCHED fields)
    od_sigma: float = 0.0            # A12 at this curriculum
    moto_factor: float = 1.0         # A13 motorcycles
    extra: dict = field(default_factory=dict)

    def apply_to_config(self, base=None) -> SimulationConfig:
        cfg = _base_config(base)
        cfg.update(copy.deepcopy(self.config))
        return SimulationConfig(**cfg)

    def apply_to_spec(self, spec):
        """EnvSpec with the SimulationConfig fields of this world (A11, A13
        except motorcycles, A14). The demand hook (A12, motorcycles) is not
        applied: see the module docstring."""
        cfg = dict(spec.config)
        cfg.update(copy.deepcopy(self.config))
        return replace(spec, config=cfg)

    def demand_hook(self) -> dict:
        """What apply_to_demand needs (picklable, for a future EnvSpec.world)."""
        return {"seed": self.seed, "od_sigma": self.od_sigma, "moto_factor": self.moto_factor}

    @property
    def needs_demand_hook(self) -> bool:
        return self.od_sigma > 0 or self.moto_factor != 1.0


def sample_world(seed: int, curriculum: float, base_config=None,
                 params: RandomizationParams | None = None) -> WorldSample:
    """Draw every knob at once. `base_config`: EnvSpec.config dict or a
    SimulationConfig (the calibrated scenario); missing fields = defaults."""
    p = params or RandomizationParams()
    c = float(min(1.0, max(0.0, curriculum)))
    base = _base_config(base_config)
    rng = np.random.default_rng([int(seed), 0xA11])
    keys = ["demand", "distraction", "impulsive", "cautious", "moto", "navigator", "gap",
            "stopper_prob", "stopper_share", "friction"]
    u = dict(zip(keys, rng.random(len(keys))))   # always the same draws, any c

    d = {
        "demand_factor": _scaled(*p.demand_factor, 1.0, c, u["demand"]),
        "distraction_prob": _scaled(*p.distraction_prob, base["distraction_prob"], c, u["distraction"]),
        "impulsive_factor": _scaled(*p.impulsive_factor, 1.0, c, u["impulsive"]),
        "cautious_factor": _scaled(*p.cautious_factor, 1.0, c, u["cautious"]),
        "moto_factor": _scaled(*p.moto_factor, 1.0, c, u["moto"]),
        "navigator_share": _scaled(*p.navigator_share,
                                   base["route_profile_shares"].get("navigator", 0.0), c, u["navigator"]),
        "gap_factor": _scaled(*p.gap_factor, 1.0, c, u["gap"]),
        "stopper_prob_factor": _scaled(*p.stopper_prob_factor, 1.0, c, u["stopper_prob"]),
        "stopper_share_factor": _scaled(*p.stopper_share_factor, 1.0, c, u["stopper_share"]),
        "friction_prob_factor": _scaled(*p.friction_prob_factor, 1.0, c, u["friction"]),
    }

    cfg: dict = {}
    cfg["traffic_level"] = base["traffic_level"] * d["demand_factor"]
    cfg["distraction_prob"] = d["distraction_prob"]

    types = copy.deepcopy(base["driver_types"])
    if c > 0:
        if "impulsive" in types:
            types["impulsive"]["share"] *= d["impulsive_factor"]
        if "cautious" in types:
            types["cautious"]["share"] *= d["cautious_factor"]
        if "normal" in types:
            others = sum(t["share"] for k, t in types.items() if k != "normal")
            types["normal"]["share"] = max(0.0, 1.0 - others)
        tot = sum(t["share"] for t in types.values())
        for t in types.values():
            t["share"] /= tot
            for k in p.gap_keys:
                mean, sd = t[k]
                t[k] = (mean * d["gap_factor"], sd * d["gap_factor"])
    cfg["driver_types"] = types

    shares = dict(base["route_profile_shares"])
    if c > 0 and "navigator" in shares:
        rest = {k: v for k, v in shares.items() if k != "navigator"}
        rest_tot = sum(rest.values())
        nav = d["navigator_share"]
        shares = {"navigator": nav, **{k: (1.0 - nav) * v / rest_tot if rest_tot else 0.0
                                       for k, v in rest.items()}}
    cfg["route_profile_shares"] = shares

    cfg["stopper_prob_per_street"] = min(1.0, base["stopper_prob_per_street"] * d["stopper_prob_factor"])
    cfg["stopper_share"] = {k: min(1.0, v * d["stopper_share_factor"])
                            for k, v in base["stopper_share"].items()}
    cfg["friction_prob_per_street"] = min(1.0, base["friction_prob_per_street"] * d["friction_prob_factor"])

    return WorldSample(seed=int(seed), curriculum=c, draws=d, config=cfg,
                       od_sigma=c * p.od_sigma, moto_factor=d["moto_factor"])


# ---------------------------------------------------------------------------
# A12 and motorcycles: on the demand objects
# ---------------------------------------------------------------------------

def perturb_od(table: dict, sigma: float, seed: int, key_of=None) -> dict:
    """od_by_hour {hour: {origin: {dest: veh/h}}} with every cell × lognormal(σ)
    and each hour renormalized to its total. The factor of a cell is the same
    in every hour. `key_of(origin, dest) -> str` must be stable across
    processes (spawn ids are random UUIDs: use names / positions)."""
    if sigma <= 0:
        return copy.deepcopy(table)
    key_of = key_of or (lambda o, d: f"{o}|{d}")
    keys = sorted({key_of(o, dd) for rows in table.values() for o, row in rows.items() for dd in row})
    z = np.random.default_rng([int(seed), 0xA12]).standard_normal(len(keys))
    factor = dict(zip(keys, np.exp(sigma * z)))
    out = {}
    for h, rows in table.items():
        tot = sum(v for row in rows.values() for v in row.values())
        new = {o: {dd: v * factor[key_of(o, dd)] for dd, v in row.items()} for o, row in rows.items()}
        new_tot = sum(v for row in new.values() for v in row.values())
        k = tot / new_tot if new_tot > 0 else 1.0
        out[h] = {o: {dd: v * k for dd, v in row.items()} for o, row in new.items()}
    return out


def scale_vehicle_mix(weights: dict, moto_factor: float, moto_key: str = "motorcycle") -> dict:
    """Motorcycle share × factor; the other classes share the rest in their
    proportions (same total)."""
    if moto_key not in weights or moto_factor == 1.0:
        return dict(weights)
    tot = sum(weights.values())
    moto = weights[moto_key] / tot
    new_moto = min(1.0, moto * moto_factor)
    rest = tot - weights[moto_key]
    k = (1.0 - new_moto) / (rest / tot) if rest > 0 else 0.0
    return {name: (new_moto * tot if name == moto_key else w * k) for name, w in weights.items()}


def _point_key(p) -> str:
    return f"{p.name}@{round(p.position.x, 1)},{round(p.position.y, 1)}"


def apply_to_demand(demand, city, world: WorldSample | dict) -> None:
    """In place, on what apply_eod_demand returns: OD cells (A12) and the
    motorcycle share of every spawn point (A13). Then DemandModel's cached
    row rates are rebuilt. Call before the export to Rust."""
    w = world.demand_hook() if isinstance(world, WorldSample) else world
    if demand.od_by_hour and w["od_sigma"] > 0:
        sp, dp = city.spawn_points, city.despawn_points
        demand.od_by_hour = perturb_od(
            demand.od_by_hour, w["od_sigma"], w["seed"],
            key_of=lambda o, d: _point_key(sp[o]) + "|" + _point_key(dp[d]))
        demand.__post_init__()
    if w["moto_factor"] != 1.0:
        for s in city.spawn_points.values():
            s.vehicle_type_weights = scale_vehicle_mix(s.vehicle_type_weights, w["moto_factor"])

