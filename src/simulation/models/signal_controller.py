"""
Signal controller — one per signalised intersection.

The controller, not the individual signal heads, owns the timing. It
cycles through *stages*: a stage is the set of approaches, or of single
movements of an approach, that have green at the same time (e.g.
"north-south", or "north-south left arrows"). Conflicting movements must
never share a stage. A left turn that is green together with the opposing
through traffic is *permitted* (it yields, see right_of_way.py); one that
is green alone is *protected*.

Between two stages the controller always runs the safety intervals:

    GREEN(stage k) → YELLOW(stage k) → ALL_RED → GREEN(stage k+1)

so a stage change can never skip the yellow or the clearance.

Two modes:
  FIXED     — classic fixed-time plan: each stage gets `fixed_green[k]`
              seconds, in order. `offset` shifts the cycle start, which is
              what coordinates neighbouring intersections ("green wave").
  EXTERNAL  — an outside agent picks the stage with `request_stage(k)`.
              The controller enforces min_green/max_green and the safety
              intervals; requests during a transition are queued.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from src.simulation.enums import TrafficLightState


class ControlMode(Enum):
    FIXED = "fixed"
    EXTERNAL = "external"


class Interval(Enum):
    GREEN = "green"
    YELLOW = "yellow"
    ALL_RED = "all_red"


@dataclass
class Stage:
    """
    What moves together. `approach_street_ids`: every movement from those
    incoming streets. `movements`: single (incoming street ID, turn)
    pairs, e.g. a green left arrow; turn is a movements.TurnType value.
    """
    name: str
    approach_street_ids: frozenset[str] = frozenset()
    min_green: float = 7.0      # s — never cut a green shorter than this
    max_green: float = 90.0     # s — in EXTERNAL mode, force a change after this
    movements: frozenset[tuple[str, str]] = frozenset()

    def grants(self, street_id: str, turn: str | None) -> bool:
        """Green for `turn` from `street_id`? turn None = the through movement."""
        if street_id in self.approach_street_ids:
            return True
        return (street_id, turn or "through") in self.movements

    @property
    def streets(self) -> frozenset[str]:
        return self.approach_street_ids | {sid for sid, _ in self.movements}


@dataclass
class SignalController:
    intersection_id: str
    stages: list[Stage]
    fixed_green: list[float] = field(default_factory=list)  # s per stage (FIXED)
    yellow: float = 4.0         # s
    all_red: float = 2.0        # s — clearance, every approach red
    offset: float = 0.0         # s into the cycle at t=0 (FIXED)
    mode: ControlMode = ControlMode.FIXED
    # Signals that must run as one (both carriageways of a boulevard): same
    # key, same stage order. None = a group of its own.
    group: str | None = None

    # Runtime state
    current_stage: int = 0
    interval: Interval = Interval.GREEN
    time_in_interval: float = 0.0
    target_stage: int | None = None    # stage we are transitioning to
    requested_stage: int | None = None  # pending EXTERNAL request
    switches: int = 0                   # completed stage changes (for metrics)

    def __post_init__(self) -> None:
        if not self.stages:
            raise ValueError("a controller needs at least one stage")
        if not self.fixed_green:
            self.fixed_green = [30.0] * len(self.stages)
        if len(self.fixed_green) != len(self.stages):
            raise ValueError("fixed_green must have one duration per stage")
        seen: set[str] = set()
        for st in self.stages:
            if seen & st.approach_street_ids:
                raise ValueError("an approach cannot belong to two stages")
            seen |= st.approach_street_ids

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    @property
    def cycle_length(self) -> float:
        """Duration of one full FIXED cycle, safety intervals included."""
        return sum(self.fixed_green) + len(self.stages) * (self.yellow + self.all_red)

    @property
    def in_transition(self) -> bool:
        return self.interval is not Interval.GREEN

    def state_for_approach(self, street_id: str, turn: str | None = None) -> TrafficLightState:
        """What a vehicle arriving from `street_id` to make `turn` sees."""
        if not self.stages[self.current_stage].grants(street_id, turn):
            return TrafficLightState.RED
        if self.interval is Interval.GREEN:
            return TrafficLightState.GREEN
        if self.interval is Interval.YELLOW:
            return TrafficLightState.YELLOW
        return TrafficLightState.RED

    def controls(self, street_id: str) -> bool:
        return street_id in self._controlled

    @property
    def _controlled(self) -> frozenset[str]:
        cache = self.__dict__.get("_controlled_cache")
        if cache is None:
            cache = self.__dict__["_controlled_cache"] = frozenset().union(
                *(st.streets for st in self.stages)
            )
        return cache

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------

    def request_stage(self, stage: int) -> None:
        """EXTERNAL mode: ask for `stage` to get green as soon as allowed."""
        if not 0 <= stage < len(self.stages):
            raise IndexError(f"stage {stage} out of range")
        self.requested_stage = stage

    def apply_offset(self) -> None:
        """FIXED mode: fast-forward to `offset` seconds into the cycle."""
        if self.mode is ControlMode.FIXED and self.cycle_length > 0:
            self.step(self.offset % self.cycle_length)

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def step(self, dt: float) -> None:
        self.time_in_interval += dt
        # Loop: a large dt may cross several intervals.
        while True:
            if self.interval is Interval.GREEN:
                decision = self._green_decision()
                if decision is None:
                    return
                nxt, green_end = decision
                self.time_in_interval -= green_end
                self.target_stage = nxt
                self.interval = Interval.YELLOW
            elif self.interval is Interval.YELLOW:
                if self.time_in_interval < self.yellow:
                    return
                self.time_in_interval -= self.yellow
                self.interval = Interval.ALL_RED
            else:  # ALL_RED
                if self.time_in_interval < self.all_red:
                    return
                self.time_in_interval -= self.all_red
                assert self.target_stage is not None
                self.current_stage = self.target_stage
                self.target_stage = None
                self.interval = Interval.GREEN
                self.switches += 1

    def _green_decision(self) -> tuple[int, float] | None:
        """
        If the current green must end, return (next stage, second at which
        the green ended); otherwise None.
        """
        n = len(self.stages)
        if n < 2:
            return None
        stage = self.stages[self.current_stage]
        t = self.time_in_interval
        following = (self.current_stage + 1) % n

        if self.mode is ControlMode.FIXED:
            limit = self.fixed_green[self.current_stage]
            return (following, limit) if t >= limit else None

        # EXTERNAL
        req = self.requested_stage
        if req == self.current_stage:
            self.requested_stage = req = None  # already green: nothing to do
        if req is not None and t >= stage.min_green:
            self.requested_stage = None
            return req, t
        if t >= stage.max_green:
            self.requested_stage = None
            return (req if req is not None else following), stage.max_green
        return None
