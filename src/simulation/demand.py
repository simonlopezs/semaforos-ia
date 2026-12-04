"""
Travel demand: how many vehicles enter, when, and where they go.

  * Rates. Each SpawnPoint has a base rate (`spawn_rate`, veh/min) for the
    reference hour. The global `traffic_level` scales every rate, and a
    time-of-day profile scales it by the simulated clock (piecewise linear
    between the given hours, wrapping at midnight). A SpawnPoint's own
    `hourly_multipliers` apply on top, for local patterns (a school at
    08:00).
  * Arrivals are a Poisson process: in a step of dt seconds, each spawn
    point produces a vehicle with probability rate·dt (dt is small, so this
    is the Bernoulli approximation of Poisson).
  * Destinations follow an origin-destination choice over DespawnPoints:
    with probability `exit_share[origin kind]` the trip leaves the map
    through a border exit, otherwise it ends at an internal point (a house,
    a parking lot). Within each group, explicit OD weights
    (`od_weights[origin][despawn]`) if given, otherwise uniform. A border
    origin never exits through its own border node.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from src.simulation.models.spawn_point import DespawnPoint, SpawnKind, SpawnPoint

# Weekday profile, roughly what Chilean urban counts show: morning peak
# around 08:00, softer midday, evening peak around 18:30, quiet night.
# 1.0 = the peak hour.
WEEKDAY_PROFILE: dict[float, float] = {
    0: 0.10, 5: 0.10, 6: 0.35, 7: 0.80, 8: 1.00, 9: 0.80, 10: 0.60,
    13: 0.70, 15: 0.60, 17: 0.85, 18.5: 1.00, 20: 0.60, 22: 0.30, 24: 0.10,
}
FLAT_PROFILE: dict[float, float] = {0: 1.0, 24: 1.0}


@dataclass
class DemandModel:
    profile: dict[float, float] = field(default_factory=lambda: dict(FLAT_PROFILE))
    # Simulated clock at t = 0 (hours, 0–24)
    start_hour: float = 8.0
    # Share of trips from each origin kind that leave the map
    exit_share: dict[SpawnKind, float] = field(default_factory=lambda: {
        SpawnKind.CITY_BORDER: 0.6,
        SpawnKind.RESIDENTIAL: 0.7,
    })
    # Optional explicit OD weights: origin spawn id → {despawn id: weight}
    od_weights: dict[str, dict[str, float]] = field(default_factory=dict)

    # ------------------------------------------------------------------

    def hour_at(self, t_s: float) -> float:
        return (self.start_hour + t_s / 3600.0) % 24.0

    def multiplier(self, t_s: float) -> float:
        """Time-of-day multiplier at simulated second `t_s`."""
        h = self.hour_at(t_s)
        pts = sorted(self.profile.items())
        if h <= pts[0][0]:
            return pts[0][1]
        for (h0, m0), (h1, m1) in zip(pts, pts[1:]):
            if h0 <= h <= h1:
                return m0 if h1 == h0 else m0 + (m1 - m0) * (h - h0) / (h1 - h0)
        return pts[-1][1]

    def rate_per_s(self, sp: SpawnPoint, t_s: float, traffic_level: float) -> float:
        """Vehicles per second this spawn point produces at `t_s`."""
        local = sp.hourly_multipliers.get(int(self.hour_at(t_s)), 1.0)
        return sp.spawn_rate / 60.0 * traffic_level * self.multiplier(t_s) * local

    def arrivals(self, sp: SpawnPoint, t_s: float, dt: float,
                 traffic_level: float, rng: random.Random) -> int:
        p = self.rate_per_s(sp, t_s, traffic_level) * dt
        if p <= 0.0:
            return 0
        n = int(p)  # whole vehicles (only for very large rates)
        if rng.random() < p - n:
            n += 1
        return n

    def choose_destination(
        self,
        sp: SpawnPoint,
        despawns: list[DespawnPoint],
        rng: random.Random,
        origin_iid: str | None = None,
    ) -> DespawnPoint | None:
        exits = [
            d for d in despawns
            if d.is_active and d.kind == SpawnKind.CITY_BORDER
            and d.intersection_id and d.intersection_id != origin_iid
        ]
        internal = [
            d for d in despawns
            if d.is_active and d.kind != SpawnKind.CITY_BORDER
            and (d.position.distance_to(sp.position) > 1.0)
        ]
        if sp.target_despawn_ids:
            allowed = set(sp.target_despawn_ids)
            exits = [d for d in exits if d.id in allowed]
            internal = [d for d in internal if d.id in allowed]
        share = self.exit_share.get(sp.kind, 0.5)
        group = exits if (rng.random() < share and exits) or not internal else internal
        if not group:
            return None
        w = self.od_weights.get(sp.id)
        if w:
            weights = [w.get(d.id, 0.0) for d in group]
            if sum(weights) > 0:
                return rng.choices(group, weights=weights, k=1)[0]
        return rng.choice(group)
