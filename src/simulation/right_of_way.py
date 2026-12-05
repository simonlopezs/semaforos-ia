"""
Intersection box: who is inside, and who must wait for whom.

Rules (see movements.py for the conflict geometry):
  1. A vehicle never enters the box while another vehicle inside it is on
     a crossing path (merging into the same exit is fine: it follows).
  2. Approaching vehicles with right of way that would arrive within the
     driver's critical gap make it wait. Right of way:
       - at signals, the left turner yields to opposing traffic;
       - unsignalised, the main road (Intersection.priority_street_ids),
         otherwise the vehicle coming from the right.
  3. Vehicles held at their own line (red, full exit) are no threat.
  4. Deadlock breaker: after YIELD_DEADLOCK_S waiting on other drivers,
     only the longest-waiting one goes.
  5. Impatience: a driver waiting for a gap accepts a shorter one.

Used as a mixin by Simulator: it relies on `self.city`, `self._next_street`,
`self._signal_for` and the lane index built each tick.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.simulation.enums import TrafficLightState
from src.simulation.models.street import Street
from src.simulation.models.vehicle import Vehicle
from src.simulation.movements import (
    Movement,
    TurnType,
    build_movement,
    comes_from_right,
    movements_conflict,
    signed_turn,
)

if TYPE_CHECKING:
    from src.simulation.models.city import City

# Lane key: (street_id, forward, lane index)
LaneKey = tuple[str, bool, int]
Lanes = dict[LaneKey, list[Vehicle]]
Occupancy = dict[str, list[tuple[Vehicle, Movement]]]

# Distance (m) from the stop line at which right-of-way is evaluated
YIELD_LOOKAHEAD_M = 50.0
# Priority vehicles farther than this from their stop line are ignored
PRIORITY_HORIZON_M = 80.0
# A driver waiting this long on other drivers goes anyway (breaks the
# "everyone yields to the right" deadlock)
YIELD_DEADLOCK_S = 8.0
# Gap acceptance shrinks with waiting: × max(IMPATIENCE_MIN, 1 − wait/IMPATIENCE_S)
IMPATIENCE_S = 60.0
IMPATIENCE_MIN = 0.6


class RightOfWay:
    city: City
    box_conflicts: int

    def _init_right_of_way(self) -> None:
        self._movements: dict[tuple[str, str, str], Movement] = {}
        self._conflicts: dict[tuple[Movement, Movement], bool] = {}
        # Lanes entering each intersection: (street, forward, lane)
        self._approaches: dict[str, list[tuple[Street, bool, int]]] = {}
        for iid, inter in self.city.intersections.items():
            entering: list[tuple[Street, bool, int]] = []
            for sid in inter.street_ids:
                st = self.city.streets.get(sid)
                if not st:
                    continue
                fwd = st.direction_into(iid)
                if fwd is None:
                    continue
                for lane in range(st.lanes_in(fwd)):
                    entering.append((st, fwd, lane))
            self._approaches[iid] = entering
        # Validation metric: pairs of vehicles inside the same box on
        # conflicting paths. Should stay ~0.
        self.box_conflicts = 0
        self._conflict_pairs_seen: set[tuple[str, str]] = set()

    # --- provided by Simulator ---
    def _next_street(self, v: Vehicle, target_iid: str) -> Street | None: ...
    def _signal_for(
        self, iid: str, street_id: str, turn: str | None = None
    ) -> TrafficLightState | None: ...

    # ------------------------------------------------------------------

    def _movement(self, iid: str, from_street: Street, to_street: Street) -> Movement:
        key = (iid, from_street.id, to_street.id)
        m = self._movements.get(key)
        if m is None:
            inter = self.city.intersections[iid]
            m = self._movements[key] = build_movement(
                iid, inter.position, inter.stop_line_distance, from_street, to_street
            )
        return m

    def _exit_lanes(self, mv: Movement) -> int:
        st = self.city.streets[mv.to_street_id]
        fwd = st.direction_from(mv.intersection_id)
        return st.lanes_in(fwd) if fwd is not None else 0

    def _conflict(self, a: Movement, b: Movement) -> bool:
        key = (a, b)
        c = self._conflicts.get(key)
        if c is None:
            c = self._conflicts[key] = self._conflicts[(b, a)] = movements_conflict(a, b)
        return c

    def _box_occupancy(self) -> Occupancy:
        """Vehicles currently inside each intersection box; clears those that left."""
        occ: Occupancy = {}
        for v in self.city.vehicles.values():
            iid = v.box_intersection_id
            if iid is None:
                continue
            m: Movement = v.box_movement  # type: ignore[assignment]
            if v.current_street_id == m.to_street_id:
                # On the exit street: out once the rear clears the box edge
                if v.lane_pos - v.length > self.city.intersections[iid].stop_line_distance:
                    v.box_intersection_id = None
                    v.box_movement = None
                    continue
            elif v.current_street_id != m.from_street_id:
                v.box_intersection_id = None
                v.box_movement = None
                continue
            occ.setdefault(iid, []).append((v, m))

        # Validation: two vehicles in the same box on crossing paths
        for items in occ.values():
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    (va, ma), (vb, mb) = items[i], items[j]
                    if ma.to_street_id != mb.to_street_id and self._conflict(ma, mb):
                        pair = (min(va.id, vb.id), max(va.id, vb.id))
                        if pair not in self._conflict_pairs_seen:
                            self._conflict_pairs_seen.add(pair)
                            self.box_conflicts += 1
        if len(self._conflict_pairs_seen) > 10_000:
            self._conflict_pairs_seen.clear()
        return occ

    def _other_has_priority(
        self,
        me: Movement,
        my_signal: TrafficLightState | None,
        other: Movement,
        other_signal: TrafficLightState | None,
    ) -> bool:
        """Does `other` have right of way over `me` (both about to enter)?"""
        inter = self.city.intersections[me.intersection_id]
        signalised = my_signal is not None and my_signal not in (
            TrafficLightState.FLASHING_YELLOW, TrafficLightState.OFF
        )
        if not signalised and inter.priority_street_ids:
            mine = me.from_street_id in inter.priority_street_ids
            theirs = other.from_street_id in inter.priority_street_ids
            if mine != theirs:
                return theirs
        # Opposing traffic (and, at signals, both on green): the left
        # turner yields to the one going straight or right.
        my_left = me.turn in (TurnType.LEFT, TurnType.U_TURN)
        their_left = other.turn in (TurnType.LEFT, TurnType.U_TURN)
        if abs(signed_turn(me.in_heading, other.in_heading)) > 135.0 or signalised:
            if my_left != their_left:
                return my_left
        # Otherwise: yield to the one coming from the right
        return comes_from_right(me, other)

    def _must_yield(
        self,
        v: Vehicle,
        mv: Movement,
        my_signal: TrafficLightState | None,
        occupancy: Occupancy,
        lanes: Lanes,
    ) -> tuple[str, Vehicle | None] | None:
        """
        Why `v` must wait at its stop line: ("box", None), ("priority", the
        vehicle it yields to) or None.
        """
        iid = mv.intersection_id
        # 1. Someone inside the box on a crossing path, or merging into our
        #    single-lane exit from another approach: wait for them to clear.
        #    (Several exit lanes: each lands in its own lane.)
        single_exit = self._exit_lanes(mv) < 2
        for o, om in occupancy.get(iid, ()):
            if o is v or not self._conflict(mv, om):
                continue
            if om.to_street_id != mv.to_street_id or single_exit:
                return "box", None
        # After a long wait (e.g. four drivers each yielding to the one on
        # their right) stop deferring to *stopped* vehicles; moving
        # traffic is still respected.
        deadlock = v.yield_wait > YIELD_DEADLOCK_S

        # 2. Approaching vehicles with right of way, arriving within our gap
        # Impatience: the longer a driver has waited for a gap, the shorter
        # the gap it accepts (Mahmassani & Sheffi 1981), down to 60 %.
        t_c = v.driver.critical_gap(mv.turn_name) * max(
            IMPATIENCE_MIN, 1.0 - v.yield_wait / IMPATIENCE_S
        )
        box_half = self.city.intersections[iid].stop_line_distance
        for ap_street, fwd, lane in self._approaches.get(iid, ()):
            if ap_street.id == mv.from_street_id:
                continue
            # First vehicle of that lane not yet inside the box (those
            # inside are already handled by rule 1).
            f = next(
                (x for x in lanes.get((ap_street.id, fwd, lane), ())
                 if x.box_intersection_id != iid),
                None,
            )
            if f is None:
                continue
            f_dist = ap_street.length - f.lane_pos - box_half
            if f_dist > PRIORITY_HORIZON_M:
                continue
            f_next = self._next_street(f, iid)
            if f_next is None:
                continue
            fm = self._movement(iid, ap_street, f_next)
            if not self._conflict(mv, fm):
                continue
            f_signal = self._signal_for(iid, ap_street.id, fm.turn_name)
            if f_signal in (TrafficLightState.RED, TrafficLightState.FLASHING_RED) and (
                f.yellow_decision is not True
            ):
                continue  # they have to stop: no threat
            if f_signal == TrafficLightState.YELLOW and f.yellow_decision is False:
                continue
            if f.speed < 0.5:
                if f.stop_cause in ("light", "congestion", "lane"):
                    continue  # held at its line: no threat
                if deadlock and not (
                    f.yield_wait > YIELD_DEADLOCK_S
                    and (f.yield_wait, v.serial) > (v.yield_wait, f.serial)
                ):
                    # Breaking a deadlock: ignore stopped vehicles, except
                    # another deadlocked one that has waited longer (so only
                    # one of them goes).
                    continue
            # A stopped vehicle that is itself yielding still goes before us
            # if it has priority over us; if we have priority, it waits.
            if not self._other_has_priority(mv, my_signal, fm, f_signal):
                continue
            if f.speed >= 1.0:
                t_arrive = max(f_dist, 0.0) / f.speed
            else:
                # Stopped or creeping but free to go (start-up, queue moving)
                a = max(0.5, f.max_acceleration * f.driver.acceleration_usage)
                t_arrive = f.startup_timer + (2.0 * max(f_dist, 0.5) / a) ** 0.5
            if t_arrive < t_c:
                return "priority", f
        return None
