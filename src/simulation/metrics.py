"""
Traffic measures: what an optimiser observes and is rewarded on.

Definitions (standard in signal-timing practice, HCM-style):

  delay      Time lost against driving at the street's speed limit:
             each step adds dt · max(0, 1 − v / v_limit). Summed per
             vehicle, per approach (the street and the intersection it
             leads to) and over the network.
  stop       A vehicle that had reached 2 m/s and drops below 0.1 m/s.
             The next stop counts only after it gets back above 2 m/s, so
             creeping in a queue is one stop, not many.
  queue      Per entering lane, from the stop line backwards: vehicles
             slower than QUEUE_SPEED, each within QUEUE_JOIN_M of the line
             or of the queue's tail; ends at the first one that is not. Length
             in metres from the stop line to the rear of the last queued.
  spillback  An approach whose queue reaches the upstream intersection's
             box: it blocks the previous junction. Counted as seconds.
  arrivals   Vehicles entering the intersection box from each approach
             (a stop-line detector), by turn.
  entry wait Vehicle-seconds spent waiting to enter the network
             (Simulator.entry_wait_s).

`snapshot()` gives cumulative totals; `window()` the change since its
previous call, for per-decision rewards.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.simulation.models.street import Street
    from src.simulation.models.vehicle import Vehicle
    from src.simulation.simulator import Simulator

QUEUE_SPEED = 1.5      # m/s: slower than this counts as queued
QUEUE_JOIN_M = 12.0    # max gap (m) from the line / the queue's tail to join it
STOP_SPEED = 0.1       # m/s
MOVING_SPEED = 2.0     # m/s: re-arms the stop counter
APPROACH_RANGE_M = 150.0  # moving vehicles this close to the line count as "approaching"

ApproachKey = tuple[str, str]  # (intersection id, incoming street id)


@dataclass
class ApproachStats:
    delay_s: float = 0.0
    stops: int = 0
    arrivals: int = 0
    arrivals_by_turn: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    spillback_s: float = 0.0


class TrafficMetrics:
    def __init__(self, sim: Simulator):
        self.sim = sim
        self.approaches: dict[ApproachKey, ApproachStats] = defaultdict(ApproachStats)
        self.total_delay_s = 0.0
        self.total_stops = 0
        self.completed_delay_s = 0.0   # delay of the trips that ended
        self._last_window: dict[str, float] = {}
        self._since_sample = 0.0

    # ------------------------------------------------------------------
    # Hooks called by the simulator
    # ------------------------------------------------------------------

    def on_vehicle(self, v: Vehicle, street: Street, target_iid: str, dt: float) -> None:
        limit = street.effective_max_speed_ms
        lost = dt * max(0.0, 1.0 - v.speed / limit) if limit > 0 else 0.0
        v.delay_s += lost
        self.total_delay_s += lost
        st = self.approaches[(target_iid, street.id)]
        st.delay_s += lost
        if v.speed < STOP_SPEED:
            if v.stop_armed:
                v.stop_armed = False
                v.stops += 1
                self.total_stops += 1
                st.stops += 1
        elif v.speed > MOVING_SPEED:
            v.stop_armed = True

    def on_enter_box(self, iid: str, street_id: str, turn: str) -> None:
        st = self.approaches[(iid, street_id)]
        st.arrivals += 1
        st.arrivals_by_turn[turn] += 1

    def on_trip_end(self, v: Vehicle) -> None:
        self.completed_delay_s += v.delay_s

    def on_step(self, dt: float) -> None:
        """Once per step, after vehicles moved: spillback time (sampled each second)."""
        self._since_sample += dt
        if self._since_sample < 1.0:
            return
        for key, q in self.queues().items():
            if q["spillback"]:
                self.approaches[key].spillback_s += self._since_sample
        self._since_sample = 0.0

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def queues(self) -> dict[ApproachKey, dict]:
        """Queue per approach: vehicles, metres, and whether it spills back."""
        sim = self.sim
        lanes = sim._lanes()
        out: dict[ApproachKey, dict] = {}
        for iid, entering in sim._approaches.items():
            inter = sim.city.intersections[iid]
            for street, fwd, lane in entering:
                key = (iid, street.id)
                q = out.setdefault(key, {"vehicles": 0, "length_m": 0.0,
                                         "approaching": 0, "spillback": False})
                line = street.length - inter.stop_line_distance
                upstream = sim.city.intersections.get(street.entry_intersection(fwd))
                up_box = upstream.stop_line_distance if upstream else 0.0
                n, length = 0, 0.0
                queued = True
                tail = line  # where the queue currently ends (m from lane entry)
                for v in lanes.get((street.id, fwd, lane), ()):
                    if v.box_intersection_id == iid:
                        continue  # already crossing
                    # Queued: slow and joined to the queue (or to the line)
                    if queued and v.speed < QUEUE_SPEED and tail - v.lane_pos <= QUEUE_JOIN_M:
                        n += 1
                        tail = v.lane_pos - v.length
                        length = line - tail
                        continue
                    queued = False
                    if line - v.lane_pos < APPROACH_RANGE_M:
                        q["approaching"] += 1
                q["vehicles"] += n
                q["length_m"] = max(q["length_m"], length)
                if n and length >= line - up_box - 1.0:
                    q["spillback"] = True
        return out

    def snapshot(self) -> dict[str, float]:
        sim = self.sim
        alive = list(sim.city.vehicles.values())
        trips = sim.completed_trips
        return {
            "time_s": sim.time,
            "vehicles": len(alive),
            "completed_trips": trips,
            "aborted_trips": sim.aborted_trips,
            "total_delay_s": self.total_delay_s,
            "total_stops": self.total_stops,
            "avg_delay_per_trip_s": self.completed_delay_s / trips if trips else 0.0,
            "entry_wait_s": sim.entry_wait_s,
            "entry_backlog": sim.entry_backlog,
            "spillback_s": sum(a.spillback_s for a in self.approaches.values()),
            "queued_vehicles": sum(q["vehicles"] for q in self.queues().values()),
        }

    def window(self) -> dict[str, float]:
        """Change of the cumulative measures since the previous call."""
        snap = self.snapshot()
        cumulative = ("time_s", "completed_trips", "aborted_trips", "total_delay_s",
                      "total_stops", "entry_wait_s", "spillback_s")
        out = {}
        for k, val in snap.items():
            if k in cumulative:
                out[k] = val - self._last_window.get(k, 0.0)
            else:
                out[k] = val
        self._last_window = {k: snap[k] for k in cumulative}
        return out

    def intersection_report(self, iid: str) -> dict[str, dict]:
        """Cumulative stats and current queue of every approach of `iid`."""
        queues = self.queues()
        out = {}
        for (i, sid), st in self.approaches.items():
            if i != iid:
                continue
            out[sid] = {
                "delay_s": st.delay_s,
                "stops": st.stops,
                "arrivals": st.arrivals,
                "arrivals_by_turn": dict(st.arrivals_by_turn),
                "spillback_s": st.spillback_s,
                **queues.get((i, sid), {}),
            }
        return out
