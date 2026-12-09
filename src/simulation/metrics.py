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
  TTI        Travel Time Index (docs/supuestos-modelo.md, punto 10): real
             trip time ÷ optimal trip time. Real time runs from when the
             trip was due (so waiting to enter counts) to arrival; optimal
             is the free-flow fastest route at the speed limit. Two
             averages, both always reported:
               tti_total  Σ real ÷ Σ optimal (each trip weighted by its
                          optimal time; same as minimising total delay)
               tti_mean   mean of real ÷ optimal (every trip weighs the same)
             plus pti: the 95th percentile of real ÷ optimal. Trips removed
             for taking too long count too. tti(unfinished=True) also counts
             the vehicles still driving (time so far against the optimal
             time of the distance they covered) and, in tti_total, the time
             of those still waiting to enter.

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
        # Trips (TTI): sums since t=0 and the ratios since the last window
        self.trips_real_s = 0.0
        self.trips_opt_s = 0.0
        self.trips_ratio_sum = 0.0
        self.trips_n = 0
        self._window_ratios: list[float] = []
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
        self.on_trip_timed(v)

    def on_trip_timed(self, v: Vehicle) -> None:
        """A trip ended (arrived, or removed for taking too long): its TTI."""
        route = v.planned_route
        opt = getattr(route, "optimal_time", 0.0) if route is not None else 0.0
        if opt <= 0.0:
            return
        real = self.sim.time - v.requested_at
        self.trips_real_s += real
        self.trips_opt_s += opt
        self.trips_ratio_sum += real / opt
        self.trips_n += 1
        self._window_ratios.append(real / opt)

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

    def tti(self, unfinished: bool = True) -> dict[str, float]:
        """TTI of every trip so far; with `unfinished`, also the ones under way."""
        real, opt, rsum, n = self.trips_real_s, self.trips_opt_s, self.trips_ratio_sum, self.trips_n
        if unfinished:
            now = self.sim.time
            for v in self.sim.city.vehicles.values():
                route = v.planned_route
                total = getattr(route, "total_distance", 0.0) if route is not None else 0.0
                full = getattr(route, "optimal_time", 0.0) if route is not None else 0.0
                if total <= 0 or full <= 0:
                    continue
                o = full * min(1.0, v.distance_traveled / total)
                r = now - v.requested_at
                real += r
                opt += o
                if o > 1.0:
                    rsum += r / o
                    n += 1
            real += self.sim.entry_wait_pending_s()
        return {
            "tti_total": real / opt if opt > 0 else 0.0,
            "tti_mean": rsum / n if n else 0.0,
        }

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
            "trips_real_s": self.trips_real_s,
            "trips_opt_s": self.trips_opt_s,
            "trips_ratio_sum": self.trips_ratio_sum,
            "trips_n": self.trips_n,
        }

    def window(self) -> dict[str, float]:
        """Change of the cumulative measures since the previous call."""
        snap = self.snapshot()
        cumulative = ("time_s", "completed_trips", "aborted_trips", "total_delay_s",
                      "total_stops", "entry_wait_s", "spillback_s", "trips_real_s",
                      "trips_opt_s", "trips_ratio_sum", "trips_n")
        out = {}
        for k, val in snap.items():
            if k in cumulative:
                out[k] = val - self._last_window.get(k, 0.0)
            else:
                out[k] = val
        self._last_window = {k: snap[k] for k in cumulative}
        # TTI of the trips that ended in this window
        out["tti_total"] = out["trips_real_s"] / out["trips_opt_s"] if out["trips_opt_s"] > 0 else 0.0
        out["tti_mean"] = out["trips_ratio_sum"] / out["trips_n"] if out["trips_n"] else 0.0
        ratios = sorted(self._window_ratios)
        out["pti"] = ratios[min(len(ratios) - 1, int(0.95 * len(ratios)))] if ratios else 0.0
        self._window_ratios = []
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
