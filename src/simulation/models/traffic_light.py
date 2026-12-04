"""
Traffic light (signal head).

A TrafficLight is the physical lamp facing one approach of an intersection.
It holds no timing of its own: the intersection's SignalController decides
the state and the simulator copies it here every tick. Keeping timing in
one place is what guarantees that two conflicting approaches can never be
green at the same time.

`state` can still be overridden for special situations (fault → flashing,
lamp off) by setting `override_state`.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from src.simulation.enums import TrafficLightState
from src.simulation.models.geometry import Point2D


@dataclass
class TrafficLight:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))

    # Location
    position: Point2D = field(default_factory=lambda: Point2D(0.0, 0.0))

    # Bearing of the traffic this head faces (degrees, 0°=East, CCW):
    # 90° = vehicles heading north, i.e. arriving from the south.
    orientation_deg: float = 0.0

    intersection_id: str = ""

    # The incoming street this head governs. The controller is queried with it.
    controlled_street_id: str = ""

    # Turns this head governs (movements.TurnType values), e.g. {"left"}
    # for a left-arrow head. Empty = a general head: every turn without a
    # head of its own; it displays the through movement's state.
    controlled_turns: frozenset[str] = frozenset()

    # Displayed state, written by the simulator from the controller
    state: TrafficLightState = TrafficLightState.RED
    override_state: TrafficLightState | None = None

    @property
    def current_state(self) -> TrafficLightState:
        return self.override_state if self.override_state is not None else self.state

    def is_green(self) -> bool:
        return self.current_state == TrafficLightState.GREEN

    def is_red(self) -> bool:
        return self.current_state in (
            TrafficLightState.RED, TrafficLightState.FLASHING_RED
        )

    def is_yellow(self) -> bool:
        return self.current_state in (
            TrafficLightState.YELLOW, TrafficLightState.FLASHING_YELLOW
        )

    def set_flashing(self, flashing_yellow: bool = True) -> None:
        """Fault / night mode. Clear with `override_state = None`."""
        self.override_state = (
            TrafficLightState.FLASHING_YELLOW if flashing_yellow
            else TrafficLightState.FLASHING_RED
        )

    def __repr__(self) -> str:
        return (
            f"TrafficLight(state={self.current_state.value}, "
            f"orientation={self.orientation_deg:.0f}°)"
        )
