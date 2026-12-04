"""
Street and Lane models.

A Street is a directed polyline of Point2D nodes that connects two intersections.
If `is_bidirectional` is True, the street supports travel in both directions
and has lanes split between them.

Geometry:
  - `nodes` define the shape of the street's centerline.
  - Lane offsets are computed perpendicular to each segment.
  - All distances in meters, speeds in m/s (stored) / km/h (display).

Pavement condition affects:
  - `speed_factor`: multiplier on the effective speed limit (0.6–1.0)
  - `friction_factor`: affects braking distance (0.5–1.0)
"""
from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field

from src.simulation.enums import PavementCondition
from src.simulation.models.geometry import Point2D, Segment2D


# ---------------------------------------------------------------------------
# Pavement lookup tables
# ---------------------------------------------------------------------------

_PAVEMENT_SPEED_FACTOR: dict[PavementCondition, float] = {
    PavementCondition.EXCELLENT: 1.00,
    PavementCondition.GOOD:      0.95,
    PavementCondition.FAIR:      0.85,
    PavementCondition.POOR:      0.70,
    PavementCondition.DAMAGED:   0.55,
}

_PAVEMENT_FRICTION_FACTOR: dict[PavementCondition, float] = {
    PavementCondition.EXCELLENT: 1.00,
    PavementCondition.GOOD:      0.95,
    PavementCondition.FAIR:      0.85,
    PavementCondition.POOR:      0.70,
    PavementCondition.DAMAGED:   0.50,
}


# ---------------------------------------------------------------------------
# Lane
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Lane:
    """
    One directed lane of a street.

    `forward` = it runs from the street's start to its end. `index` counts
    lanes in that direction from the centre line (0, the left-most in
    right-hand traffic) to the kerb. `turns` are the movements allowed from
    this lane at the intersection where it ends (movements.TurnType
    values); empty = any.
    """
    forward: bool
    index: int
    width: float = 3.5   # meters; standard urban lane ~3.0–3.75 m
    turns: frozenset[str] = frozenset()

    def allows(self, turn: str | None) -> bool:
        return turn is None or not self.turns or turn in self.turns

    @property
    def label(self) -> str:
        return f"L{'F' if self.forward else 'B'}{self.index}"


# ---------------------------------------------------------------------------
# Street
# ---------------------------------------------------------------------------

@dataclass
class Street:
    """
    A road segment connecting two intersections, described by a polyline.

    The street's canonical direction is from `start_intersection_id` toward
    `end_intersection_id` following `nodes` in order.

    For bidirectional streets, forward lanes run start→end and backward
    lanes run end→start.
    """

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""

    # Geometry: ordered list of points defining the centerline
    nodes: list[Point2D] = field(default_factory=list)

    # Connectivity
    start_intersection_id: str = ""
    end_intersection_id: str = ""

    # Traffic rules
    is_bidirectional: bool = True
    lanes_per_direction: int = 1     # number of lanes in each direction
    max_speed_kmh: float = 50.0      # posted speed limit in km/h
    width: float = 7.0               # total road width in meters (both directions)
    # Turns allowed per lane at the far end, per direction (True = forward):
    # lane_turns[True][0] is the centre lane of the forward direction.
    # Missing direction or lane = any turn. Values are TurnType values
    # ("through", "left", "right", "u_turn").
    lane_turns: dict[bool, list[frozenset[str]]] = field(default_factory=dict)
    has_bike_lane: bool = False
    has_bus_lane: bool = False

    # Physical condition
    pavement_condition: PavementCondition = PavementCondition.GOOD

    # Optional metadata
    zone: str = ""    # e.g. "residential", "downtown", "highway", "school"

    # ---------------------------------------------------------------------------
    # Derived / computed properties
    # ---------------------------------------------------------------------------

    @property
    def max_speed_ms(self) -> float:
        """Posted limit converted to m/s."""
        return self.max_speed_kmh / 3.6

    @property
    def speed_factor(self) -> float:
        """Multiplier on max speed due to pavement quality."""
        return _PAVEMENT_SPEED_FACTOR[self.pavement_condition]

    @property
    def friction_factor(self) -> float:
        """Multiplier on deceleration capacity due to pavement quality."""
        return _PAVEMENT_FRICTION_FACTOR[self.pavement_condition]

    @property
    def effective_max_speed_ms(self) -> float:
        """Actual achievable top speed considering pavement (cached: hot path)."""
        key = (self.max_speed_kmh, self.pavement_condition)
        cached = self.__dict__.get("_vmax")
        if cached is None or cached[0] != key:
            cached = self.__dict__["_vmax"] = (key, self.max_speed_ms * self.speed_factor)
        return cached[1]

    @property
    def effective_max_speed_kmh(self) -> float:
        return self.effective_max_speed_ms * 3.6

    # Geometry is read millions of times per simulated minute, so it is
    # computed once and cached. The cache rebuilds itself if `nodes` is
    # replaced or grows/shrinks; after editing a node's coordinates in
    # place, call `invalidate_geometry()`.

    def invalidate_geometry(self) -> None:
        """Call after changing `nodes`, lanes or `lane_turns` in place."""
        self.__dict__.pop("_geom", None)
        self.__dict__.pop("_lane_cache", None)

    def _geometry(self) -> tuple[list[Segment2D], list[float], list[float], list[float], float]:
        """(segments, segment lengths, cumulative start distances, bearings, total)."""
        cached = self.__dict__.get("_geom")
        if cached is not None and cached[0] is self.nodes and cached[1] == len(self.nodes):
            return cached[2]
        segs = [Segment2D(self.nodes[i], self.nodes[i + 1]) for i in range(len(self.nodes) - 1)]
        lengths = [sg.length for sg in segs]
        starts: list[float] = []
        acc = 0.0
        for ln in lengths:
            starts.append(acc)
            acc += ln
        bearings = [sg.bearing_deg for sg in segs]
        geom = (segs, lengths, starts, bearings, acc)
        self.__dict__["_geom"] = (self.nodes, len(self.nodes), geom)
        return geom

    @property
    def segments(self) -> list[Segment2D]:
        """The polyline broken into directed segments."""
        return self._geometry()[0]

    @property
    def length(self) -> float:
        """Total arc length of the street in meters."""
        return self._geometry()[4]

    @property
    def total_lanes(self) -> int:
        factor = 2 if self.is_bidirectional else 1
        return self.lanes_per_direction * factor

    @property
    def lanes(self) -> list[Lane]:
        """All lanes, forward first, each direction ordered centre → kerb."""
        return [
            self.lane(fwd, i)
            for fwd in (True, False)
            for i in range(self.lanes_in(fwd))
        ]

    def _lanes_cache(self) -> dict:
        cache = self.__dict__.get("_lane_cache")
        if cache is None:
            cache = self.__dict__["_lane_cache"] = {}
        return cache

    def lane(self, forward: bool, index: int) -> Lane:
        cache = self._lanes_cache()
        key = (forward, index)
        lane = cache.get(key)
        if lane is None:
            per_lane = self.lane_turns.get(forward, [])
            turns = per_lane[index] if index < len(per_lane) else frozenset()
            lane = cache[key] = Lane(
                forward=forward, index=index, width=self.lane_width, turns=turns
            )
        return lane

    def lanes_for_turn(self, forward: bool, turn: str | None) -> list[int]:
        """Lane indices in that direction from which `turn` is allowed."""
        cache = self._lanes_cache()
        key = ("turn", forward, turn)
        res = cache.get(key)
        if res is None:
            res = cache[key] = [
                i for i in range(self.lanes_in(forward))
                if self.lane(forward, i).allows(turn)
            ]
        return res

    def lane_center_offset(self, index: int) -> float:
        """Distance (m) from the centre line to the middle of lane `index`."""
        if not self.is_bidirectional:
            # One-way: lanes span the whole width, centred on the centre line
            return (index + 0.5 - self.lanes_per_direction / 2.0) * self.lane_width
        return (index + 0.5) * self.lane_width

    @property
    def bearing_deg(self) -> float:
        """Approximate overall bearing of the street (first→last node)."""
        if len(self.nodes) < 2:
            return 0.0
        return self.nodes[0].bearing_to(self.nodes[-1])

    # ---------------------------------------------------------------------------
    # Directed lanes
    # ---------------------------------------------------------------------------

    def lanes_in(self, forward: bool) -> int:
        """Number of lanes travelling in this direction."""
        return self.lanes_per_direction if (forward or self.is_bidirectional) else 0

    @property
    def lane_width(self) -> float:
        return self.width / max(1, self.total_lanes)

    def entry_intersection(self, forward: bool) -> str:
        return self.start_intersection_id if forward else self.end_intersection_id

    def exit_intersection(self, forward: bool) -> str:
        return self.end_intersection_id if forward else self.start_intersection_id

    def direction_from(self, intersection_id: str) -> bool | None:
        """Direction of the lanes that START at `intersection_id` (None: none do)."""
        if self.start_intersection_id == intersection_id:
            return True
        if self.end_intersection_id == intersection_id and self.is_bidirectional:
            return False
        return None

    def direction_into(self, intersection_id: str) -> bool | None:
        """Direction of the lanes that END at `intersection_id` (None: none do)."""
        if self.end_intersection_id == intersection_id:
            return True
        if self.start_intersection_id == intersection_id and self.is_bidirectional:
            return False
        return None

    def pose(self, forward: bool, lane_pos: float) -> tuple[Point2D, float]:
        """Centre-line point and travel heading at `lane_pos` m from the lane entry."""
        segs, lengths, starts, bearings, L = self._geometry()
        d = lane_pos if forward else L - lane_pos
        if d < 0.0:
            d = 0.0
        elif d > L:
            d = L
        if not segs:
            return self.nodes[-1], 0.0
        i = len(segs) - 1
        while i > 0 and d < starts[i]:
            i -= 1
        seg_len = lengths[i]
        t = (d - starts[i]) / seg_len if seg_len > 0 else 0.0
        if t > 1.0:
            t = 1.0
        heading = bearings[i]
        return segs[i].point_at(t), (heading if forward else (heading + 180.0) % 360.0)

    # ---------------------------------------------------------------------------
    # Geometry helpers
    # ---------------------------------------------------------------------------

    def point_at_distance(self, distance: float) -> tuple[Point2D, float]:
        """
        Return the position and heading at `distance` meters from the start.
        Returns (point, heading_deg).
        """
        segs, lengths, starts, bearings, _ = self._geometry()
        if not segs:
            return self.nodes[-1], 0.0
        # Streets have few segments: a reverse linear scan beats bisect here.
        i = len(segs) - 1
        while i > 0 and distance < starts[i]:
            i -= 1
        seg_len = lengths[i]
        if distance >= starts[i] + seg_len:
            if i == len(segs) - 1:
                return segs[i].end, bearings[i]  # past end → clamp to last point
        t = (distance - starts[i]) / seg_len if seg_len > 0 else 0.0
        return segs[i].point_at(t), bearings[i]

    def closest_segment(self, point: Point2D) -> tuple[Segment2D, float]:
        """
        Find the segment closest to `point` and the distance to it.
        Returns (segment, distance).
        """
        best_seg = None
        best_dist = float("inf")
        for seg in self.segments:
            closest = seg.closest_point(point)
            dist = point.distance_to(closest)
            if dist < best_dist:
                best_dist = dist
                best_seg = seg
        return best_seg, best_dist  # type: ignore[return-value]

    def __repr__(self) -> str:
        bidir = "↔" if self.is_bidirectional else "→"
        return (
            f"Street(name='{self.name}', {bidir}, "
            f"len={self.length:.0f}m, "
            f"limit={self.max_speed_kmh:.0f}km/h, "
            f"pavement={self.pavement_condition.value})"
        )
