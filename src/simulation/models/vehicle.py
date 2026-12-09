"""
Vehicle model.

Units used throughout:
  - Distances:     meters (m)
  - Speeds:        meters/second (m/s)  — helper properties convert to km/h
  - Accelerations: meters/second² (m/s²)
  - Angles:        degrees (0° = East, CCW positive)
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from src.simulation.enums import VehicleState, VehicleType
from src.simulation.models.geometry import Point2D, Vector2D
from src.simulation.models.driver import Driver

if TYPE_CHECKING:
    pass


# ---------------------------------------------------------------------------
# Physical specs per vehicle type (realistic defaults)
# ---------------------------------------------------------------------------

@dataclass
class VehicleSpec:
    """
    Static physical specification of a vehicle category.
    Actual instances may vary ±10 % around these values.
    """
    vehicle_type: VehicleType

    # Dimensions (meters)
    length: float          # bumper-to-bumper
    width: float

    # Dynamics (m/s, m/s²)
    max_speed: float       # governed / design top speed
    max_acceleration: float
    max_deceleration: float   # absolute value; comfortable braking
    emergency_deceleration: float  # absolute value; hard braking

    # Mass (kg) — influences braking distance on poor pavement
    mass: float


VEHICLE_SPECS: dict[VehicleType, VehicleSpec] = {
    VehicleType.MOTORCYCLE: VehicleSpec(
        vehicle_type=VehicleType.MOTORCYCLE,
        length=2.2,   width=0.8,
        max_speed=33.3,          # 120 km/h
        max_acceleration=4.0,
        max_deceleration=7.0,
        emergency_deceleration=10.0,
        mass=200,
    ),
    VehicleType.CAR: VehicleSpec(
        vehicle_type=VehicleType.CAR,
        length=4.5,   width=1.9,
        max_speed=38.9,          # 140 km/h
        max_acceleration=3.0,
        max_deceleration=6.5,
        emergency_deceleration=9.0,
        mass=1400,
    ),
    VehicleType.VAN: VehicleSpec(
        vehicle_type=VehicleType.VAN,
        length=5.5,   width=2.1,
        max_speed=33.3,          # 120 km/h
        max_acceleration=2.2,
        max_deceleration=5.5,
        emergency_deceleration=8.0,
        mass=2500,
    ),
    VehicleType.BUS: VehicleSpec(
        vehicle_type=VehicleType.BUS,
        length=12.0,  width=2.5,
        max_speed=25.0,          # 90 km/h
        max_acceleration=1.2,
        max_deceleration=4.0,
        emergency_deceleration=6.5,
        mass=12000,
    ),
    VehicleType.TRUCK: VehicleSpec(
        vehicle_type=VehicleType.TRUCK,
        length=16.5,  width=2.55,
        max_speed=22.2,          # 80 km/h
        max_acceleration=0.8,
        max_deceleration=3.5,
        emergency_deceleration=5.5,
        mass=25000,
    ),
}


# ---------------------------------------------------------------------------
# Vehicle instance
# ---------------------------------------------------------------------------

@dataclass
class Vehicle:
    """
    A single vehicle moving through the simulation.

    Position and heading describe the **front center** of the vehicle.
    Route is an ordered list of intersection IDs the vehicle will visit.
    """

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    # Spawn order: a deterministic identity for tie-breaks (ids are random)
    serial: int = 0
    vehicle_type: VehicleType = VehicleType.CAR

    # Physical characteristics (may differ slightly from spec defaults)
    length: float = 4.5          # meters
    width: float = 1.9           # meters
    mass: float = 1400.0         # kg

    # Dynamics limits (m/s, m/s²)
    max_speed: float = 38.9
    max_acceleration: float = 3.0
    max_deceleration: float = 6.5
    emergency_deceleration: float = 9.0

    # Current kinematic state
    position: Point2D = field(default_factory=lambda: Point2D(0.0, 0.0))
    heading: float = 0.0         # degrees; direction the front faces
    speed: float = 0.0           # m/s, always >= 0
    acceleration: float = 0.0   # m/s², signed (+ = speeding up, - = braking)

    # Behavioral state
    state: VehicleState = VehicleState.STOPPED
    driver: Driver = field(default_factory=Driver)

    # Navigation. A lane is (street, direction, index): `forward` = driving
    # from the street's start to its end; `current_lane_index` counts lanes
    # in that direction from the centre line (0) to the kerb.
    current_street_id: str | None = None
    forward: bool = True
    current_lane_index: int = 0
    # Meters from the lane entry to the vehicle's FRONT bumper
    lane_pos: float = 0.0
    # Planned route (set by Router — typed as Any to avoid circular import)
    planned_route: object | None = None
    # Destination despawn point ID
    destination_id: str | None = None

    # Per-street behaviour, sampled when entering a street
    desired_speed_factor: float = 1.0   # × posted limit (driver compliance)
    # Yellow-light decision, taken once per approach: None = undecided
    yellow_decision: bool | None = None  # True = will go through
    # Seconds left before reacting to a cleared way (start-up lost time)
    startup_timer: float = 0.0

    # Intersection box occupancy: set when the front passes the stop line,
    # cleared when the rear leaves the box on the exit street.
    box_intersection_id: str | None = None
    box_movement: object | None = None   # movements.Movement
    # Lane changing: seconds before another change is considered; lateral
    # offset (m) still to cover after a change, for smooth drawing only
    lane_change_cooldown: float = 0.0
    lane_shift: float = 0.0
    lane_changes: int = 0
    # Seconds stopped at the line in a lane that does not allow its turn
    lane_stuck_s: float = 0.0
    # Seconds spent stopped while yielding (first-come-first-served tiebreak)
    yield_wait: float = 0.0
    # What holds the vehicle at its stop line this tick, if anything:
    # "light", "congestion" (exit full), "yield", "lane" (stuck in a lane
    # that does not allow its turn) or None
    stop_cause: str | None = None

    # Measures (see metrics.py): time lost against the speed limit, stops
    delay_s: float = 0.0
    stops: int = 0
    stop_armed: bool = False   # True once moving again: next standstill is a stop

    # Simulator caches (navigation and braking capacity for the current
    # street); rebuilt by the simulator when stale
    nav_cache: object | None = field(default=None, repr=False, compare=False)
    decel_cache: tuple | None = field(default=None, repr=False, compare=False)

    # Simulation bookkeeping
    distance_traveled: float = 0.0   # meters since spawn
    time_alive: float = 0.0          # seconds since spawn
    # Trip timing (TTI, metrics.py): when the trip was due to start (it may
    # have waited to enter the network), and when it entered its street
    requested_at: float = 0.0
    street_entered_at: float = 0.0
    street_partial: bool = True       # spawned mid-street: no full traversal to report
    # Route choice profile (route_choice.py): navigator, planned or erratic
    route_profile: str = "planned"
    subclass: str = ""               # population.py: citycar, sedan, rigid, …
    # Distraction (population.py): rolled once per stop at a red light
    distract_rolled: bool = False
    distract_extra: float = 0.0
    yellow_react_until: float = -1.0  # braking for yellow starts after this time
    # Kerb-lane stops (colectivos, delivery, parking): lane_pos to stop at
    stopper: bool = False
    stop_at: float | None = None
    stop_duration: float = 0.0
    stop_until: float | None = None
    # Motorcycle filtering between lanes: able to, and doing it now
    filters: bool = False
    filtering: bool = False
    time_waiting: float = 0.0        # seconds spent stopped/waiting

    # ---------------------------------------------------------------------------
    # Convenience properties
    # ---------------------------------------------------------------------------

    @property
    def speed_kmh(self) -> float:
        return self.speed * 3.6

    @property
    def velocity_vector(self) -> Vector2D:
        return Vector2D.from_angle(self.heading, self.speed)

    @property
    def is_stopped(self) -> bool:
        return self.speed < 0.01

    @property
    def rear_position(self) -> Point2D:
        """Center of the rear bumper."""
        import math
        rad = math.radians(self.heading)
        return Point2D(
            self.position.x - math.cos(rad) * self.length,
            self.position.y - math.sin(rad) * self.length,
        )

    @property
    def center_position(self) -> Point2D:
        import math
        rad = math.radians(self.heading)
        return Point2D(
            self.position.x - math.cos(rad) * self.length / 2,
            self.position.y - math.sin(rad) * self.length / 2,
        )

    # ---------------------------------------------------------------------------
    # Factory
    # ---------------------------------------------------------------------------

    @classmethod
    def from_spec(
        cls,
        spec: VehicleSpec,
        driver: Driver | None = None,
        position: Point2D | None = None,
        heading: float = 0.0,
        length_jitter: float = 0.05,
        seed: int | None = None,
    ) -> Vehicle:
        """
        Instantiate a vehicle from a VehicleSpec with optional randomisation.
        `length_jitter` adds ± jitter*length variation to dimensions/mass.
        """
        import random
        rng = random.Random(seed)

        def vary(base: float) -> float:
            return base * (1 + rng.uniform(-length_jitter, length_jitter))

        return cls(
            vehicle_type=spec.vehicle_type,
            length=vary(spec.length),
            width=vary(spec.width),
            mass=vary(spec.mass),
            max_speed=vary(spec.max_speed),
            max_acceleration=vary(spec.max_acceleration),
            max_deceleration=vary(spec.max_deceleration),
            emergency_deceleration=vary(spec.emergency_deceleration),
            position=position or Point2D(0.0, 0.0),
            heading=heading,
            driver=driver or Driver.random(seed=rng.randint(0, 2**31)),
        )

    def __repr__(self) -> str:
        return (
            f"Vehicle(type={self.vehicle_type.value}, "
            f"speed={self.speed_kmh:.1f}km/h, "
            f"state={self.state.value}, "
            f"pos={self.position})"
        )
