"""
Who drives what: vehicles and drivers drawn from configurable distributions
(docs/supuestos-modelo.md: principio general, supuestos 2, 2b y 3).

Vehicles. The demand model picks a class (car, motorcycle, van, bus,
truck). Within it a *subclass* is drawn by share, and the length from a
normal distribution of that subclass, truncated at ±2.5 sd. Mass scales
with length. All in SimulationConfig.vehicle_subclasses.

Drivers. A *type* (normal, impulsive, cautious) is drawn by share. Each
type gives the range of the old impulsivity score (which still drives
speed compliance, red-light compliance, lane-change aggressiveness, …) and
its own normal distributions for the parameters that make congestion:

  stopped_gap_m       bumper-to-bumper gap kept when stopped in a queue
  headway_s           time gap kept to the vehicle ahead while moving
  startup_s           delay before moving off when the way clears
  yellow_reaction_s   delay between seeing yellow and starting to brake

Drawn together per driver, so they stay consistent within a type (an
impulsive driver is close, quick and late on yellow). All in
SimulationConfig.driver_types.

Distraction is a state, not a trait: each time a driver stops at a red
light there is a chance (distraction_prob) they look at the phone and move
off later by a lognormal extra delay (distraction_delay_s: median, sigma).
"""
from __future__ import annotations

import random

from src.simulation.models.driver import Driver, DriverProfile
from src.simulation.models.vehicle import VEHICLE_SPECS, Vehicle, VehicleType

from src.simulation.config import DEFAULT_DRIVER_TYPES, DEFAULT_SUBCLASSES  # noqa: F401

LIMITS = {"stopped_gap_m": (0.3, 4.0), "headway_s": (0.5, 3.0),
          "startup_s": (0.2, 3.0), "yellow_reaction_s": (0.3, 2.5)}

_PROFILE_OF = {"normal": DriverProfile.NORMAL, "impulsive": DriverProfile.AGGRESSIVE,
               "cautious": DriverProfile.CAUTIOUS}


def _pick(rng: random.Random, items, weight):
    total = sum(weight(x) for x in items)
    r = rng.random() * total
    for x in items:
        r -= weight(x)
        if r < 0:
            return x
    return items[-1]


def _truncnorm(rng: random.Random, mean: float, sd: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, rng.gauss(mean, sd)))


def sample_driver(rng: random.Random, types: dict[str, dict]) -> Driver:
    name = _pick(rng, list(types), lambda k: types[k]["share"])
    t = types[name]
    lo, hi = t["impulsivity"]
    d = Driver._from_impulsivity(rng.uniform(lo, hi), _PROFILE_OF.get(name, DriverProfile.NORMAL), rng)
    d.driver_type = name
    for p, (a, b) in LIMITS.items():
        mean, sd = t[p]
        setattr(d, p, _truncnorm(rng, mean, sd, a, b))
    return d


def sample_vehicle(rng: random.Random, vtype: VehicleType, config) -> Vehicle:
    spec = VEHICLE_SPECS.get(vtype, VEHICLE_SPECS[VehicleType.CAR])
    driver = sample_driver(rng, config.driver_types)
    v = Vehicle.from_spec(spec, driver=driver, seed=rng.randint(0, 2**31))
    subs = config.vehicle_subclasses.get(vtype.value)
    if subs:
        name, _, mean, sd = _pick(rng, subs, lambda s: s[1])
        length = _truncnorm(rng, mean, sd, mean - 2.5 * sd, mean + 2.5 * sd)
        v.mass *= length / spec.length
        v.length = length
        v.subclass = name
    v.stopper = rng.random() < config.stopper_share.get(vtype.value, 0.0)
    if vtype is VehicleType.MOTORCYCLE:
        v.filters = rng.random() < config.moto_filter_share
    return v
