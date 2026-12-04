"""
Movements through an intersection and the conflicts between them.

A *movement* is a (from_street, to_street) pair at an intersection. Its
path through the intersection box is approximated by a chord from its
entry point (at the box edge, on the lane it is made from) to its exit
point (box edge, on the lane it lands in). Left turns use the centre-most
lanes, right turns the kerb-most, through movements the middle.

Two movements conflict when:
  - their chords cross (e.g. a left turn and the opposing through), or
  - they share the exit street (they merge into the same lane).
Movements from the same approach never conflict: they already queue in
the same lane.

This is purely geometric, so it works for any intersection shape, not
only the 4-way grid. Right-hand traffic is assumed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from src.simulation.models.geometry import Point2D
from src.simulation.models.street import Street



class TurnType(Enum):
    THROUGH = "through"
    RIGHT = "right"
    LEFT = "left"
    U_TURN = "u_turn"


@dataclass(frozen=True)
class Movement:
    intersection_id: str
    from_street_id: str
    to_street_id: str
    turn: TurnType
    entry: tuple[float, float]
    exit: tuple[float, float]
    in_heading: float   # travel heading when entering (deg, CCW from East)
    out_heading: float  # travel heading when leaving
    turn_name: str = ""  # turn.value, kept as a plain string (hot path)


def _outward_heading(street: Street, intersection_id: str) -> float:
    """Direction from the intersection centre along `street` (deg)."""
    if street.start_intersection_id == intersection_id:
        return street.bearing_deg
    return (street.bearing_deg + 180.0) % 360.0


def _right_of(heading_deg: float) -> tuple[float, float]:
    """Unit vector pointing to the right of travel direction `heading_deg`."""
    r = math.radians(heading_deg)
    return math.sin(r), -math.cos(r)


def signed_turn(in_heading: float, out_heading: float) -> float:
    """Signed heading change in degrees: + = left (CCW), − = right."""
    return ((out_heading - in_heading + 180.0) % 360.0) - 180.0


def classify_turn(in_heading: float, out_heading: float) -> TurnType:
    d = signed_turn(in_heading, out_heading)
    if abs(d) >= 150.0:
        return TurnType.U_TURN
    if d > 30.0:
        return TurnType.LEFT
    if d < -30.0:
        return TurnType.RIGHT
    return TurnType.THROUGH


def _lane_offset(street: Street, forward: bool | None, turn: TurnType) -> float:
    """Distance from the centre line of the lane a `turn` uses on `street`."""
    n = street.lanes_in(forward) if forward is not None else 1
    if n <= 0:
        n = 1
    if turn in (TurnType.LEFT, TurnType.U_TURN):
        idx = 0.0
    elif turn is TurnType.RIGHT:
        idx = n - 1.0
    else:
        idx = (n - 1) / 2.0
    lanes = [i for i in range(n) if street.lane(bool(forward), i).allows(turn.value)]
    if lanes:
        # Nearest lane that actually allows the turn
        idx = min(lanes, key=lambda i: abs(i - idx))
    return street.lane_center_offset(int(idx)) if forward is not None else 0.0


def build_movement(
    intersection_id: str,
    center: Point2D,
    box_half: float,
    from_street: Street,
    to_street: Street,
) -> Movement:
    approach_dir = _outward_heading(from_street, intersection_id)
    in_heading = (approach_dir + 180.0) % 360.0  # driving toward the centre
    out_heading = _outward_heading(to_street, intersection_id)
    turn = classify_turn(in_heading, out_heading)
    in_off = _lane_offset(from_street, from_street.direction_into(intersection_id), turn)
    out_off = _lane_offset(to_street, to_street.direction_from(intersection_id), turn)

    ua = math.radians(approach_dir)
    rx, ry = _right_of(in_heading)
    entry = (
        center.x + box_half * math.cos(ua) + in_off * rx,
        center.y + box_half * math.sin(ua) + in_off * ry,
    )
    uo = math.radians(out_heading)
    ox, oy = _right_of(out_heading)
    exit_ = (
        center.x + box_half * math.cos(uo) + out_off * ox,
        center.y + box_half * math.sin(uo) + out_off * oy,
    )
    return Movement(
        intersection_id=intersection_id,
        from_street_id=from_street.id,
        to_street_id=to_street.id,
        turn=turn,
        entry=entry,
        exit=exit_,
        in_heading=in_heading,
        out_heading=out_heading,
        turn_name=turn.value,
    )


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _segments_cross(p1, p2, q1, q2) -> bool:
    """Proper intersection of segments p1p2 and q1q2 (touching ends excluded)."""
    d1 = _cross(q1, q2, p1)
    d2 = _cross(q1, q2, p2)
    d3 = _cross(p1, p2, q1)
    d4 = _cross(p1, p2, q2)
    eps = 1e-9
    return (d1 * d2 < -eps) and (d3 * d4 < -eps)


def movements_conflict(a: Movement, b: Movement) -> bool:
    if a.from_street_id == b.from_street_id:
        return False
    if a.to_street_id == b.to_street_id:
        return True  # merge into the same lane
    return _segments_cross(a.entry, a.exit, b.entry, b.exit)


def comes_from_right(me: Movement, other: Movement) -> bool:
    """True if `other` approaches from my right (its heading ≈ mine + 90°)."""
    d = signed_turn(me.in_heading, other.in_heading)
    return 45.0 <= d <= 135.0
