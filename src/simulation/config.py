"""
Global simulation configuration.

traffic_level  → multiplier on all spawn rates. 1.0 = a peak hour close to
                 (≈90 % of) the default grid's capacity; >1.15 oversaturates.
                 The demand model's time-of-day profile multiplies it again.
weather        → placeholder for future: rain reduces friction, fog reduces visibility
stress_level   → placeholder for future: rush-hour aggressiveness modifier
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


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
