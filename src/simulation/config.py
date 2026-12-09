"""
Global simulation configuration.

traffic_level  → multiplier on all spawn rates. 1.0 = a peak hour close to
                 (≈90 % of) the default grid's capacity; >1.15 oversaturates.
                 The demand model's time-of-day profile multiplies it again.
weather        → placeholder for future: rain reduces friction, fog reduces visibility
stress_level   → placeholder for future: rush-hour aggressiveness modifier
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum


# Class → [(subclass, share, length mean m, length sd m)]
DEFAULT_SUBCLASSES: dict[str, list[tuple[str, float, float, float]]] = {
    "motorcycle": [("moto", 1.0, 2.1, 0.15)],
    "car": [("citycar", 0.30, 3.7, 0.20), ("sedan", 0.35, 4.5, 0.20),
            ("suv_pickup", 0.35, 5.2, 0.25)],
    "van": [("van", 1.0, 5.4, 0.30)],
    "bus": [("bus", 1.0, 12.5, 0.6)],
    "truck": [("rigid", 0.55, 10.0, 1.5), ("semitrailer", 0.45, 17.5, 0.8)],
}

# Type → share, impulsivity range, then (mean, sd) of each parameter
DEFAULT_DRIVER_TYPES: dict[str, dict] = {
    "normal": {"share": 0.60, "impulsivity": (0.25, 0.55),
               "stopped_gap_m": (1.0, 0.3), "headway_s": (1.2, 0.2),
               "startup_s": (0.9, 0.25), "yellow_reaction_s": (0.9, 0.2)},
    "impulsive": {"share": 0.25, "impulsivity": (0.55, 0.90),
                  "stopped_gap_m": (0.6, 0.2), "headway_s": (0.9, 0.15),
                  "startup_s": (0.6, 0.15), "yellow_reaction_s": (0.7, 0.15)},
    "cautious": {"share": 0.15, "impulsivity": (0.00, 0.25),
                 "stopped_gap_m": (1.6, 0.4), "headway_s": (1.6, 0.25),
                 "startup_s": (1.2, 0.3), "yellow_reaction_s": (1.1, 0.25)},
}


class Weather(Enum):
    CLEAR = "clear"
    CLOUDY = "cloudy"
    RAIN = "rain"
    HEAVY_RAIN = "heavy_rain"
    FOG = "fog"


@dataclass
class SimulationConfig:
    # --- World knobs ---
    traffic_level: float = 0.5       # multiplier on spawn rates, 1.0 = peak near capacity
    weather: Weather = Weather.CLEAR  # no effect yet
    stress_level: float = 0.3        # no effect yet

    # --- Simulation ---
    time_scale: float = 1.0          # >1 = fast-forward
    # Fixed physics step (s). Measured on the 4x4 grid: 0.1 s keeps queue
    # discharge within ~6 % of a 1/60 s step; 0.25 s → −12 %, 0.5 s → −15 %
    # (vehicles react late and bunch up). Keep 0.1 unless re-validated.
    physics_dt: float = 0.1
    fps: int = 60

    # --- Geometry fallback ---
    # Acceleration, braking and following gaps now come from each vehicle's
    # spec and its driver (IDM); see Driver.time_headway / min_gap.
    stop_margin: float = 1.5             # meters before intersection center (stop line)

    # --- Rendering ---
    window_width: int = 1100
    window_height: int = 900
    bg_color: tuple[int, int, int] = (22, 22, 38)
    street_color: tuple[int, int, int] = (60, 60, 75)
    intersection_color: tuple[int, int, int] = (45, 45, 58)
    street_width_px: int = 8

    # --- Vehicle spawning ---
    max_vehicles: int = 200

    # --- Route choice (route_choice.py, docs/supuestos-modelo.md supuesto 1) ---
    route_profile_shares: dict = field(default_factory=lambda: {
        "navigator": 0.2, "planned": 0.7, "erratic": 0.1})
    route_info_window_s: float = 180.0   # navigators' travel-time averaging
    route_refresh_s: float = 30.0        # how often navigators' view updates
    route_min_gain_frac: float = 0.10    # reroute only if it saves more than this share…
    route_min_gain_s: float = 30.0       # …and more than these seconds
    route_erratic_sigma: float = 0.3     # erratic drivers' judgement error (lognormal)

    # --- Population (population.py, docs/supuestos-modelo.md) ---
    vehicle_subclasses: dict = field(default_factory=lambda: copy.deepcopy(DEFAULT_SUBCLASSES))
    driver_types: dict = field(default_factory=lambda: copy.deepcopy(DEFAULT_DRIVER_TYPES))
    distraction_prob: float = 0.15       # chance per stop at a red light
    distraction_delay_s: tuple = (2.5, 0.5)  # extra start-up delay: lognormal (median s, sigma)

    # --- Kerb-lane stops (supuestos 3 y 4: colectivos, buses, delivery, parking) ---
    # Share of each class that makes stops (colectivos, urban buses, delivery)
    stopper_share: dict = field(default_factory=lambda: {
        "car": 0.05, "bus": 0.5, "van": 0.2, "truck": 0.05, "motorcycle": 0.0})
    stopper_prob_per_street: float = 0.3     # chance a stopper stops on each street
    stopper_duration_s: tuple = (20.0, 0.6)  # lognormal (median s, sigma)
    friction_prob_per_street: float = 0.01   # anyone: parking, double parking
    friction_duration_s: tuple = (30.0, 0.7)
    stop_min_street_m: float = 40.0          # no stops on shorter streets

    # --- Motorcycles filtering between lanes (supuesto 2b) ---
    moto_filter_share: float = 0.6           # share of motorcycles that filter
    moto_filter_speed_ms: float = 4.0        # speed while filtering
    moto_filter_range_m: float = 25.0        # starts when a slow vehicle is this close
