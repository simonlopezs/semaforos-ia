"""
Longitudinal driver model: how hard a vehicle accelerates or brakes.

ACC model (Kesting, Treiber & Helbing 2010): the Intelligent Driver Model
blended with the Constant-Acceleration Heuristic, which removes IDM's
over-braking when a gap closes but the situation is not actually critical.

    IDM:  a = a_max · [1 − (v/v0)^δ − (s*/s)²]
          s* = s0 + max(0, v·T + v·Δv / (2·√(a_max·b)))
    CAH:  what is needed assuming the leader keeps its acceleration
    ACC:  a_IDM if a_IDM ≥ a_CAH, else
          (1−c)·a_IDM + c·[a_CAH + b·tanh((a_IDM − a_CAH)/b)]

Driver parameters (T, s0, a_max share, b) come from Driver; the maximum
acceleration from the vehicle itself, so a bus pulls away slowly.
"""
from __future__ import annotations

import math

from src.simulation.models.street import Street
from src.simulation.models.vehicle import Vehicle

# IDM acceleration exponent (standard value)
IDM_DELTA = 4.0
# ACC 'coolness' c: 0 = pure IDM, 1 = pure CAH. 0.99 is the published value.
ACC_COOLNESS = 0.99

# An obstacle ahead: (gap to its rear in m, its speed m/s, its acceleration m/s²)
Obstacle = tuple[float, float, float]


def acc_acceleration(v: Vehicle, v0: float, obstacles: list[Obstacle]) -> float:
    """Acceleration for `v` given its desired speed and everything ahead of it."""
    d = v.driver
    a_max = max(0.1, v.max_acceleration * d.acceleration_usage)
    b = d.comfortable_deceleration
    s0, T = d.min_gap, d.time_headway
    speed = v.speed
    free = 1.0 - (speed / v0) ** IDM_DELTA if v0 > 0.1 else -1.0
    # Above the desired speed (new, slower street), plain IDM brakes far
    # too hard; like IIDM, cap that "too fast" braking at comfortable b.
    result = max(a_max * free, -b)
    sqrt_ab = 2.0 * math.sqrt(a_max * b)
    for gap, lead_speed, lead_acc in obstacles:
        s = max(gap, 0.1)
        dv = speed - lead_speed
        s_star = s0 + max(0.0, speed * T + speed * dv / sqrt_ab)
        a_idm = a_max * (free - (s_star / s) ** 2)

        a_l = min(lead_acc, a_max)
        if lead_speed * dv <= -2.0 * s * a_l:
            denom = lead_speed ** 2 - 2.0 * s * a_l
            a_cah = speed ** 2 * a_l / denom if denom > 1e-6 else a_l
        else:
            a_cah = a_l - (max(dv, 0.0) ** 2) / (2.0 * s)

        if a_idm >= a_cah:
            acc = a_idm
        else:
            acc = (1 - ACC_COOLNESS) * a_idm + ACC_COOLNESS * (
                a_cah + b * math.tanh((a_idm - a_cah) / b)
            )
        if acc < result:
            result = acc
    return result


def safe_gap_behind(follower: Vehicle) -> float:
    """
    Gap (m) a vehicle needs ahead of `follower` so that, if something
    stopped there, it could still brake comfortably: IDM desired gap plus
    comfortable braking distance. Used when inserting a vehicle in a lane.
    """
    d = follower.driver
    return d.min_gap + follower.speed * d.time_headway + (
        follower.speed ** 2 / (2.0 * d.comfortable_deceleration)
    )


# ---------------------------------------------------------------------------
# Turning
# ---------------------------------------------------------------------------

def heading_change(from_deg: float, to_deg: float) -> float:
    """Absolute heading change in degrees, 0–180."""
    return abs(((to_deg - from_deg + 180) % 360) - 180)


def turn_speed(from_deg: float, to_deg: float) -> float:
    """
    Comfortable speed (m/s) to take a turn of the given heading change.
    Straight on: no limit. Right angle ≈ 5.5 m/s (20 km/h), U-turn 3 m/s.
    Roughly v = √(a_lat·R) with a_lat ≈ 2 m/s² and urban corner radii.
    """
    angle = heading_change(from_deg, to_deg)
    if angle < 20.0:
        return float("inf")
    return max(3.0, 8.0 - 5.0 * angle / 180.0)


def street_heading_from(street: Street, intersection_id: str) -> float:
    """Heading of travel on `street` when leaving `intersection_id`."""
    if street.start_intersection_id == intersection_id:
        return street.bearing_deg
    return (street.bearing_deg + 180.0) % 360.0
