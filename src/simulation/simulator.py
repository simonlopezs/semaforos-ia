"""
Core simulation engine.

Responsibilities:
  1. Step each intersection's SignalController and mirror its state onto
     the signal heads (TrafficLight).
  2. Spawn vehicles at SpawnPoints with a route to a random point.
  3. Move vehicles along directed lanes with the ACC car-following model
     (car_following.py): each vehicle reacts to the most restrictive of
     its leader, a red/yellow stop line, a blocked exit, the right of way
     in the intersection box (right_of_way.py) and its destination.
  4. Follow the planned route at each intersection.
  5. Despawn vehicles when they reach their destination.

Positions: a vehicle is on a lane (street, direction, index) at `lane_pos`
meters from the lane entry, measured to its front bumper. Every lane is
handled the same way whatever its direction.
"""
from __future__ import annotations

from collections import deque

import random
from typing import NamedTuple

from src.simulation.car_following import (
    Obstacle,
    acc_acceleration,
    safe_gap_behind,
    street_heading_from,
    turn_speed,
)
from src.simulation.config import SimulationConfig
from src.simulation.demand import DemandModel
from src.simulation.metrics import TrafficMetrics
from src.simulation.enums import TrafficLightState, VehicleState, VehicleType
from src.simulation.models.city import City
from src.simulation.models.signal_controller import ControlMode, Interval
from src.simulation.models.spawn_point import SpawnKind, SpawnPoint
from src.simulation.models.street import Street
from src.simulation.models.traffic_light import TrafficLight
from src.simulation.models.vehicle import Vehicle
from src.simulation.movements import Movement, TurnType
from src.simulation.physics import G, compute_effective_friction
from src.simulation.right_of_way import (
    YIELD_LOOKAHEAD_M,
    LaneKey,
    Lanes,
    RightOfWay,
)
from src.simulation.population import sample_vehicle
from src.simulation.route_choice import RouteChoice
from src.simulation.router import Route, Router

# How far ahead (m) a vehicle looks into the next street for a leader
LOOKAHEAD_M = 80.0
# A driver who would need more than this × their comfortable deceleration
# to stop at the line no longer stops for a hold that just appeared
# (approaching priority vehicle, filling exit): they are committed.
COMMIT_FACTOR = 1.3
# A blocked entry retries after this many seconds
SPAWN_RETRY_S = 0.5
# Vehicles that can wait to enter at one spawn point before demand is dropped
MAX_ENTRY_QUEUE = 50
# Speed (m/s) at which a vehicle turns off into its destination (driveway)
DRIVEWAY_SPEED = 4.0
# Vehicles alive longer than max(MAX_TRIP_S, TRIP_TIMEOUT_FACTOR × the
# route's free-flow time + MAX_TRIP_S / 2.5) are removed and counted as
# aborted trips: a safety net against gridlock, scaled to the trip.
MAX_TRIP_S = 300.0
TRIP_TIMEOUT_FACTOR = 6.0

# Lane changing (MOBIL, Kesting/Treiber/Helbing 2007)
# Strongest braking a lane change may impose on the new follower (m/s²)
LC_SAFE_DECEL = 3.0
LC_SAFE_DECEL_MANDATORY = 4.0
# Acceleration gain needed for a voluntary change (m/s²), against dithering
LC_THRESHOLD = 0.3
# No voluntary changes this close to the stop line (solid line)
LC_NO_VOLUNTARY_M = 20.0
# Seconds between two changes of the same vehicle
LC_COOLDOWN_S = 3.0
# Drivers less aggressive than this open a gap for a vehicle that must merge
COURTESY_MAX_AGGRESSION = 0.8
# Seconds stuck at the line in a lane that doesn't allow the turn before
# the driver takes another turn and re-plans
LANE_GIVE_UP_S = 15.0
# Slower than this counts as queued (same as metrics.QUEUE_SPEED)
QUEUE_SPEED_MS = 1.5

# Above this speed a stopped driver is moving again (distraction re-arms)
MOVING_AGAIN_MS = 2.0

# Lateral speed for drawing the change (m/s)
LC_LATERAL_SPEED = 1.5


# ---------------------------------------------------------------------------
# Signal timing randomisation helper
# ---------------------------------------------------------------------------

def _arrow_only(stage) -> bool:
    return not stage.approach_street_ids and bool(stage.movements) and all(
        t in (TurnType.LEFT.value, TurnType.U_TURN.value) for _, t in stage.movements
    )


def randomize_signal_timings(city: City, seed: int = 0) -> None:
    """
    Give every fixed-time controller random greens and yellow (3–5 s):
    15–45 s per stage, 6–15 s for left-arrow-only stages.
    """
    rng = random.Random(seed)
    for ctrl in city.signal_controllers.values():
        ctrl.fixed_green = [
            rng.uniform(6, 15) if _arrow_only(st) else rng.uniform(15, 45)
            for st in ctrl.stages
        ]
        ctrl.yellow = rng.uniform(3, 5)
        ctrl.all_red = 2.0
        ctrl.current_stage = 0
        ctrl.interval = Interval.GREEN
        ctrl.time_in_interval = 0.0
        ctrl.target_stage = None


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

class Decision(NamedTuple):
    """Outcome of Simulator._decide for one vehicle this step."""
    next_street: Street | None
    mv: Movement | None
    light: bool          # held by the signal
    congestion: bool     # exit street full
    yield_: bool         # right of way
    wrong_lane: bool     # lane doesn't allow its turn
    follow: tuple[float, float, float] | None  # exit's last vehicle, as an obstacle

    @property
    def hold(self) -> bool:
        return self.light or self.congestion or self.yield_ or self.wrong_lane


class Simulator(RightOfWay):
    def __init__(
        self,
        city: City,
        config: SimulationConfig,
        seed: int = 42,
        randomize_signals: bool = True,
        demand: DemandModel | None = None,
    ):
        self.city = city
        self.config = config
        self.demand = demand or DemandModel()
        self.rng = random.Random(seed)
        self.time: float = 0.0
        self.total_spawned: int = 0
        self.total_despawned: int = 0

        # Optimality tracking: ratio of optimal_time / actual_time for completed trips
        self.completed_trips: int = 0
        self.optimality_sum: float = 0.0  # sum of (optimal / actual) per trip
        # Trips removed before arriving (MAX_TRIP_S exceeded / left the map)
        self.aborted_trips: int = 0
        # Times the overlap safety net had to push a vehicle back. With a
        # correct car-following model this should stay ~0.
        self.overlap_corrections: int = 0

        self._init_right_of_way()
        self.metrics = TrafficMetrics(self)
        # (street, direction, lane) → vehicles waiting to merge into it
        self._merge_requests: dict[LaneKey, list[Vehicle]] = {}
        # Entry queues: vehicles due but not yet able to enter, the
        # vehicle-seconds they have waited, and demand dropped because a
        # queue overflowed MAX_ENTRY_QUEUE.
        self.entry_backlog: int = 0
        self.entry_wait_s: float = 0.0
        self.rejected_demand: int = 0
        self._spawn_retry_at: dict[str, float] = {}
        self._spawn_accum: dict[str, float] = {
            sp_id: 0.0 for sp_id in city.spawn_points
        }

        # (intersection_id, approach street_id) → {turn or None: head}.
        # None = the general head, used by turns without a head of their own.
        self._heads: dict[tuple[str, str], dict[str | None, TrafficLight]] = {}
        for light in city.traffic_lights.values():
            if not light.controlled_street_id:
                continue
            heads = self._heads.setdefault(
                (light.intersection_id, light.controlled_street_id), {}
            )
            for turn in (light.controlled_turns or (None,)):
                heads[turn] = light
        self.lane_changes: int = 0
        self.reroutes: int = 0

        if randomize_signals:
            randomize_signal_timings(city, seed=seed)
        if config.signal_realism:
            from src.simulation.signal_realism import apply_to_city
            apply_to_city(city, config.signal_realism)
        for ctrl in city.signal_controllers.values():
            ctrl.apply_offset()
        self._sync_heads()
        self.router = Router(city)
        self.route_choice = RouteChoice(self)
        self._ff_cost = self.route_choice.departure_cost(Vehicle())  # free-flow time
        # Per spawn point, when each vehicle still waiting to enter was due
        self._due: dict[str, deque] = {sp_id: deque() for sp_id in city.spawn_points}
        self._last_spawned: Vehicle | None = None

        # Pre-spawn vehicles so the city isn't empty at start
        self._pre_spawn()

    def entry_wait_pending_s(self) -> float:
        """Seconds already waited by the vehicles still waiting to enter."""
        return sum(self.time - t for q in self._due.values() for t in q)

    @property
    def avg_optimality(self) -> float:
        """Average ratio of optimal_time / actual_time across all completed trips."""
        if self.completed_trips == 0:
            return 0.0
        return self.optimality_sum / self.completed_trips

    def _record_trip(self, vehicle: Vehicle) -> None:
        """Record optimality metric when a vehicle completes its trip."""
        route: Route | None = vehicle.planned_route  # type: ignore[assignment]
        if route and route.optimal_time > 0 and vehicle.time_alive > 0.1:
            optimality = route.optimal_time / vehicle.time_alive
            self.optimality_sum += min(optimality, 1.0)
            self.completed_trips += 1
            self.metrics.on_trip_end(vehicle)

    def _pre_spawn(self) -> None:
        """Spawn an initial batch of vehicles so the city isn't empty."""
        target = int(self.config.max_vehicles * self.config.traffic_level * 0.3)
        spawn_list = [sp for sp in self.city.spawn_points.values() if sp.is_active]
        if not spawn_list:
            return
        attempts = 0
        while self.total_spawned < target and attempts < target * 3:
            sp = self.rng.choice(spawn_list)
            self._try_spawn(sp)
            attempts += 1

    # ------------------------------------------------------------------
    # External control (for an optimising agent)
    # ------------------------------------------------------------------

    def set_control_mode(self, mode: ControlMode) -> None:
        for ctrl in self.city.signal_controllers.values():
            ctrl.mode = mode

    def request_stage(self, intersection_id: str, stage: int) -> None:
        """Ask an intersection to give green to `stage` as soon as it safely can."""
        self.city.signal_controllers[intersection_id].request_stage(stage)

    def observe(self, intersection_id: str, queues: dict | None = None) -> dict:
        """
        What an agent controlling `intersection_id` sees now: the signal
        state and, per incoming approach (ordered by heading, so the order
        is stable), queue, vehicles approaching, arrivals so far. Pass
        `queues` (metrics.queues()) when observing several intersections.
        """
        ctrl = self.city.signal_controllers.get(intersection_id)
        if queues is None:
            queues = self.metrics.queues()
        approaches = []
        for street, fwd, lane in self._approaches.get(intersection_id, ()):
            if lane:
                continue  # one entry per approach street
            q = queues.get((intersection_id, street.id), {})
            st = self.metrics.approaches.get((intersection_id, street.id))
            approaches.append({
                "street_id": street.id,
                "heading": street_heading_from(street, street.entry_intersection(fwd)),
                "lanes": street.lanes_in(fwd),
                "queue_vehicles": q.get("vehicles", 0),
                "queue_m": q.get("length_m", 0.0),
                "approaching": q.get("approaching", 0),
                "spillback": q.get("spillback", False),
                "arrivals": st.arrivals if st else 0,
            })
        approaches.sort(key=lambda a: a["heading"])
        return {
            "intersection_id": intersection_id,
            "stage": ctrl.current_stage if ctrl else None,
            "n_stages": len(ctrl.stages) if ctrl else 0,
            "interval": ctrl.interval.value if ctrl else None,
            "time_in_interval": ctrl.time_in_interval if ctrl else 0.0,
            "approaches": approaches,
        }

    @property
    def signalised_ids(self) -> list[str]:
        """Signalised intersections in a fixed order (by position), the same
        in every process: ids are random, positions are not."""
        cached = self.__dict__.get("_signalised_ids")
        if cached is None:
            pos = self.city.intersections
            cached = self.__dict__["_signalised_ids"] = sorted(
                self.city.signal_controllers,
                key=lambda i: (round(pos[i].position.x, 3), round(pos[i].position.y, 3)),
            )
        return cached

    @property
    def clock_hour(self) -> float:
        """Simulated time of day (hours)."""
        return self.demand.hour_at(self.time)

    # ------------------------------------------------------------------
    # Main tick
    # ------------------------------------------------------------------

    def step(self, seconds: float | None = None) -> None:
        """
        Advance by `seconds` (default: one physics step) using fixed
        `config.physics_dt` steps. Use this, not tick(), from training code.
        """
        dt = self.config.physics_dt
        n = 1 if seconds is None else max(1, round(seconds / dt))
        for _ in range(n):
            self.tick(dt)

    def tick(self, dt: float) -> None:
        self.time += dt
        self._street_index = None  # rebuilt on first use this tick
        self._advance_lights(dt)
        self._spawn_vehicles(dt)
        self._update_vehicles(dt)
        self._despawn_vehicles()
        self.metrics.on_step(dt)

    # ------------------------------------------------------------------
    # 1. Traffic lights
    # ------------------------------------------------------------------

    def _advance_lights(self, dt: float) -> None:
        for ctrl in self.city.signal_controllers.values():
            ctrl.step(dt)
        self._sync_heads()

    def _sync_heads(self) -> None:
        """Copy each controller's decision onto the lamps vehicles look at."""
        for light in self.city.traffic_lights.values():
            ctrl = self.city.signal_controllers.get(light.intersection_id)
            if ctrl and light.controlled_street_id:
                turn = min(light.controlled_turns) if light.controlled_turns else None
                light.state = ctrl.state_for_approach(light.controlled_street_id, turn)

    def _signal_for(
        self, intersection_id: str, street_id: str, turn: str | None = None
    ) -> TrafficLightState | None:
        """What a vehicle from `street_id` making `turn` sees at `intersection_id`."""
        heads = self._heads.get((intersection_id, street_id))
        if not heads:
            return None
        head = heads.get(turn) or heads.get(None)
        if head is None:
            return None
        if head.override_state is not None or head.controlled_turns or turn is None:
            return head.current_state
        # General head, but the movement may have its own state (e.g. a
        # right turn green during a left-arrow stage): ask the controller.
        ctrl = self.city.signal_controllers.get(intersection_id)
        return ctrl.state_for_approach(street_id, turn) if ctrl else head.current_state

    # ------------------------------------------------------------------
    # 2. Spawn
    # ------------------------------------------------------------------

    def _spawn_vehicles(self, dt: float) -> None:
        """
        Demand is never dropped: each spawn point accumulates the vehicles
        due, and those that cannot enter (no room, or the vehicle cap) wait
        in an entry queue and retry, like cars waiting to pull out. That
        waiting is measured (entry_wait_s), so blocking the entrances is
        never a way to look good.
        """
        backlog = 0
        for sp in self.city.spawn_points.values():
            if not sp.is_active:
                continue
            before = self._spawn_accum[sp.id]
            acc = before + self.demand.arrivals(
                sp, self.time, dt, self.config.traffic_level, self.rng
            )
            due = self._due[sp.id]
            for _ in range(int(acc) - int(before)):
                due.append(self.time)
            while acc >= 1.0 and self.time >= self._spawn_retry_at.get(sp.id, 0.0):
                if len(self.city.vehicles) >= self.config.max_vehicles:
                    break
                result = self._try_spawn(sp)
                if result == "blocked":
                    # The spot frees up over seconds, not steps: retry later
                    self._spawn_retry_at[sp.id] = self.time + SPAWN_RETRY_S
                    break
                acc -= 1.0  # spawned, or unroutable (dropped, it can't exist)
                t_due = due.popleft() if due else self.time
                if result == "ok" and self._last_spawned is not None:
                    self._last_spawned.requested_at = t_due
            if acc > MAX_ENTRY_QUEUE + 1.0:
                n = int(acc - MAX_ENTRY_QUEUE - 1.0)
                self.rejected_demand += n
                acc -= n
                for _ in range(min(n, len(due))):
                    due.pop()
            self._spawn_accum[sp.id] = acc
            backlog += int(acc)
        self.entry_backlog = backlog
        self.entry_wait_s += backlog * dt

    def _try_spawn(self, sp: SpawnPoint) -> str:
        """Returns "ok", "blocked" (no room now: retry later) or "skip"."""
        street = self.city.get_street(sp.street_id)
        if not street:
            return "skip"
        L = street.length

        # Pick vehicle type
        types = list(sp.vehicle_type_weights.keys())
        weights = list(sp.vehicle_type_weights.values())
        vtype = VehicleType(self.rng.choices(types, weights=weights, k=1)[0])
        vehicle = sample_vehicle(self.rng, vtype, self.config)

        # Direction on the street and position (m from the lane entry)
        forward: bool
        at_m: float
        if sp.kind == SpawnKind.CITY_BORDER:
            start_inter = self.city.get_intersection(street.start_intersection_id)
            end_inter = self.city.get_intersection(street.end_intersection_id)
            if start_inter and sp.position.distance_to(start_inter.position) < 5:
                forward, at_m = True, 0.01 * L
            elif end_inter and sp.position.distance_to(end_inter.position) < 5:
                forward, at_m = False, 0.01 * L
            else:
                forward = self.rng.choice([True, False])
                at_m = (sp.street_progress if forward else 1.0 - sp.street_progress) * L
        else:
            forward = self.rng.choice([True, False])
            at_m = (sp.street_progress if forward else 1.0 - sp.street_progress) * L
        if street.lanes_in(forward) == 0:
            forward = not forward
            at_m = L - at_m

        # The route starts at the intersection the vehicle is driving TOWARD,
        # not the one behind it: the vehicle is already committed to this
        # street, so the first node it can choose a turn at is the one ahead.
        origin_intersection_id = street.exit_intersection(forward)

        # Destination from the demand model's origin-destination choice
        spawn_iid = street.entry_intersection(forward)
        dp = self.demand.choose_destination(
            sp, list(self.city.despawn_points.values()), self.rng,
            origin_iid=spawn_iid if sp.kind == SpawnKind.CITY_BORDER else None,
            t_s=self.time,
        )
        if dp is not None and dp.kind == SpawnKind.CITY_BORDER:
            # Leave the map through a border node: removed on reaching it
            route = self.router.find_route(origin_intersection_id, dp.intersection_id,
                                           cost=self._ff_cost)
            if not route:
                return "skip"
            route.current_index = 0
            self.router.compute_route_metrics(route)
            first_leg = L - at_m
            route.total_distance += first_leg
            if street.effective_max_speed_ms > 0:
                route.optimal_time += first_leg / street.effective_max_speed_ms
            return self._finish_spawn(vehicle, street, forward, at_m, route, dp.id)

        if dp is not None:
            dest_street = self.city.get_street(dp.street_id)
            dest_progress = dp.street_progress
        else:
            dest_street = None
        if dest_street is None:
            # No internal destinations defined: any point of any street
            all_streets = list(self.city.streets.values())
            if not all_streets:
                return "skip"
            dest_street = self.rng.choice(all_streets)
            dest_progress = self.rng.uniform(0.15, 0.85)

        # Route to either end of the destination street; keep the faster one,
        # avoiding routes that arrive along the destination street itself
        # (that would end in a U-turn) when the other end is reachable.
        route: Route | None = None
        route_u_turn = False
        for dest_iid in (dest_street.start_intersection_id, dest_street.end_intersection_id):
            if dest_iid == origin_intersection_id and dest_street.id == street.id:
                continue  # skip routing to ourselves
            if dest_street.direction_from(dest_iid) is None:
                continue  # one-way: it can't be entered from this end
            candidate = self.router.find_route(origin_intersection_id, dest_iid,
                                               cost=self._ff_cost)
            if not candidate:
                continue
            # The origin is the node ahead, not yet reached: it is the first
            # target, so the pointer starts at 0 (find_route assumes 1).
            candidate.current_index = 0
            candidate.destination_street_id = dest_street.id
            candidate.destination_progress = dest_progress
            # Optimal travel time (all green, speed limit), plus the leg
            # still to drive on the spawn street up to the origin node.
            self.router.compute_route_metrics(candidate)
            first_leg = L - at_m
            candidate.total_distance += first_leg
            if street.effective_max_speed_ms > 0:
                candidate.optimal_time += first_leg / street.effective_max_speed_ms
            ids = candidate.intersection_ids
            last_street = (
                self.router.street_between(ids[-2], ids[-1]) if len(ids) >= 2 else street.id
            )
            u_turn = last_street == dest_street.id
            if (
                route is None
                or (route_u_turn and not u_turn)
                or (u_turn == route_u_turn and candidate.optimal_time < route.optimal_time)
            ):
                route, route_u_turn = candidate, u_turn

        if not route:
            return "skip"  # can't route
        return self._finish_spawn(
            vehicle, street, forward, at_m, route, dp.id if dp else dest_street.id
        )

    def _finish_spawn(
        self, vehicle: Vehicle, street: Street, forward: bool, at_m: float,
        route: Route, destination_id: str,
    ) -> str:
        vehicle.planned_route = route
        vehicle.destination_id = destination_id

        # Spawn at the spawn point itself (border or mid-block); skip if occupied
        entry = street.entry_intersection(forward)
        if self._incoming_too_close(street, entry, at_m, vehicle.length):
            return "blocked"  # someone is about to turn into this spot
        if not self._place_on_street(vehicle, street, entry, at_m=at_m):
            return "blocked"  # no room here right now

        vehicle.state = VehicleState.ACCELERATING
        self.total_spawned += 1
        vehicle.serial = self.total_spawned
        vehicle.requested_at = self.time
        vehicle.street_entered_at = self.time
        vehicle.street_partial = True
        self.city.add_vehicle(vehicle)
        self._last_spawned = vehicle
        # Leaves with its habitual (free-flow fastest) route; navigators and
        # erratic drivers may already change it for the node ahead.
        self.route_choice.assign_profile(vehicle)
        self.route_choice.on_enter_street(vehicle, street)
        return "ok"

    # ------------------------------------------------------------------
    # 3. Vehicle update
    # ------------------------------------------------------------------

    def _lanes(self) -> Lanes:
        """Lane → its vehicles, the one closest to the lane's end first."""
        lanes: Lanes = {}
        for v in self.city.vehicles.values():
            if v.current_street_id:
                key = (v.current_street_id, v.forward, v.current_lane_index)
                lanes.setdefault(key, []).append(v)
        for vehs in lanes.values():
            vehs.sort(key=lambda x: -x.lane_pos)
        return lanes

    def _max_physical_decel(self, v: Vehicle, street: Street) -> float:
        # Asked several times per tick: cached on the vehicle per
        # (pavement, weather), which only change between streets.
        key = (street.pavement_condition, self.config.weather)
        c = v.decel_cache
        if c is not None and c[0] == key:
            return c[1]
        mu = compute_effective_friction(self.config.weather, street.pavement_condition, v.mass)
        val = min(mu * G, v.emergency_deceleration)
        v.decel_cache = (key, val)
        return val

    def _nav(self, v: Vehicle, street: Street) -> tuple:
        """
        Route-derived facts for `v` on `street`, which only change when it
        changes street or route: (exit intersection, next street, movement,
        lanes allowed on the next street, lanes allowed on this one).
        """
        route: Route | None = v.planned_route  # type: ignore[assignment]
        key = (
            street.id, v.forward,
            (route.current_index, id(route.intersection_ids), route.on_final_street)
            if route else None,
        )
        c = v.nav_cache
        if c is not None and c[0] == key:
            return c[1]
        target_iid = street.exit_intersection(v.forward)
        next_street = (
            self._next_street(v, target_iid) if route and not route.on_final_street else None
        )
        mv = self._movement(target_iid, street, next_street) if next_street is not None else None
        exit_lanes = None
        if next_street is not None:
            exit_fwd = next_street.direction_from(target_iid)
            if exit_fwd is not None:
                exit_lanes = (exit_fwd, self._lane_candidates(v, next_street, exit_fwd))
        nav = (target_iid, next_street, mv, exit_lanes, self._lane_candidates(v, street, v.forward))
        v.nav_cache = (key, nav)
        return nav

    def _next_street(self, v: Vehicle, iid: str) -> Street | None:
        """The street the vehicle will take after intersection `iid`, per its route."""
        route: Route | None = v.planned_route  # type: ignore[assignment]
        if not route or route.on_final_street:
            return None
        ids = route.intersection_ids
        try:
            k = ids.index(iid, route.current_index)
        except ValueError:
            return None
        if k + 1 < len(ids):
            sid = self.router.street_between(iid, ids[k + 1])
            return self.city.get_street(sid) if sid else None
        if route.destination_street_id:
            return self.city.get_street(route.destination_street_id)
        return None

    def _turn_on(self, v: Vehicle, street: Street, forward: bool) -> str | None:
        """Turn `v` will make at the end of `street` (None: it stops before)."""
        iid = street.exit_intersection(forward)
        nxt = self._next_street(v, iid)
        if nxt is None:
            return None
        return self._movement(iid, street, nxt).turn_name

    def _lane_candidates(self, v: Vehicle, street: Street, forward: bool) -> list[int]:
        """Lanes allowed for the vehicle's next turn on `street` (all if none fits)."""
        allowed = street.lanes_for_turn(forward, self._turn_on(v, street, forward))
        return allowed or list(range(street.lanes_in(forward)))

    def _incoming_too_close(
        self, street: Street, entry_iid: str, at_m: float, length: float
    ) -> bool:
        """
        Would a vehicle placed at `at_m` on `street` (lanes starting at
        `entry_iid`) appear right in front of one about to enter that street
        through `entry_iid`? Same insertion rule as within a lane.
        """
        inter = self.city.intersections.get(entry_iid)
        if inter is None:
            return False
        for sid in inter.street_ids:
            st = self.city.streets.get(sid)
            if st is None:
                continue
            fwd = st.direction_into(entry_iid)
            if fwd is None:
                continue
            for o in self.city.vehicles.values():
                if o.current_street_id != sid or o.forward != fwd:
                    continue
                to_node = st.length - o.lane_pos
                if to_node > LOOKAHEAD_M:
                    continue
                if self._next_street(o, entry_iid) is not street:
                    continue
                if to_node + at_m - length < max(1.0, safe_gap_behind(o)):
                    return True
        return False

    def _rearmost_on_entry(
        self, street: Street, exit_lanes: tuple[bool, list[int]] | None, lanes: Lanes
    ) -> tuple[float, float, float] | None:
        """
        Of the lanes of `street` the vehicle could enter (`exit_lanes` =
        direction and candidate lanes, from _nav), the one with most room:
        position of the rear of its last vehicle (m from the entry), its
        speed and acceleration. None if one of them is empty.
        """
        if exit_lanes is None:
            return None
        forward, cands = exit_lanes
        best: tuple[float, float, float] | None = None
        for lane in cands:
            vehs = lanes.get((street.id, forward, lane))
            if not vehs:
                return None
            last = vehs[-1]
            cand = (last.lane_pos - last.length, last.speed, last.acceleration)
            if best is None or cand[0] > best[0]:
                best = cand
        return best

    def _decide_yellow(self, v: Vehicle, street: Street, dist_to_line: float) -> bool:
        """
        Taken once, when the vehicle first sees yellow. True = go through.
        Stop if the driver can do it comfortably; go if it is physically
        impossible; in between (the "dilemma zone") the driver's temperament
        decides.
        """
        if dist_to_line <= 0.0:
            return True
        if v.speed < 0.5:
            return False
        # Distance covered while reacting, before braking starts
        usable = dist_to_line - v.speed * self._yellow_reaction(v)
        if usable <= 0.0:
            return True
        needed = v.speed ** 2 / (2.0 * usable)
        if needed <= v.driver.comfortable_deceleration:
            return False
        if needed > self._max_physical_decel(v, street):
            return True
        return v.driver.will_run_yellow(self.rng)

    @staticmethod
    def _yellow_reaction(v: Vehicle) -> float:
        r = v.driver.yellow_reaction_s
        return v.driver.reaction_time * 0.3 if r is None else r

    def _can_stop_comfortably(self, f: Vehicle | None, iid: str) -> bool:
        """Can `f` still stop at its stop line at `iid` with comfortable braking?"""
        if f is None:
            return False
        st = self.city.streets[f.current_street_id]
        dist = st.length - f.lane_pos - self.city.intersections[iid].stop_line_distance
        if dist <= 0.5:
            return False
        reaction = f.speed * f.driver.reaction_time * 0.5
        usable = dist - reaction
        return usable > 0 and f.speed ** 2 / (2.0 * usable) <= f.driver.comfortable_deceleration

    @staticmethod
    def _idm_acceleration(v: Vehicle, v0: float, obstacles: list[Obstacle]) -> float:
        return acc_acceleration(v, v0, obstacles)

    def _decide(
        self,
        v: Vehicle,
        street: Street,
        target_iid: str,
        dist_to_end: float,
        dist_to_line: float,
        lanes: Lanes,
        occupancy,
        dt: float,
    ) -> Decision:
        """
        What holds `v` at its stop line, if anything: the signal, a full
        exit street, the right of way, a lane that doesn't allow its turn.
        Also the exit street's last vehicle to follow across the box.
        """
        s0 = v.driver.min_gap
        follow: Obstacle | None = None
        # Where the route goes after this street, and with which turn
        _, next_street, mv, exit_lanes, _ = self._nav(v, street)

        # --- 2. Signal at the stop line ---
        must_stop_for_light = False
        signal = self._signal_for(target_iid, street.id, mv.turn_name if mv else None)
        if signal in (TrafficLightState.RED, TrafficLightState.FLASHING_RED):
            # A vehicle that committed on yellow clears on early red
            # (that is what the all-red interval is for).
            if v.yellow_decision is not True and dist_to_line > -0.1:
                must_stop_for_light = True
        elif signal == TrafficLightState.YELLOW:
            if v.yellow_decision is None:
                v.yellow_decision = self._decide_yellow(v, street, dist_to_line)
                if not v.yellow_decision and v.speed > 0.5:
                    v.yellow_react_until = self.time + self._yellow_reaction(v)
            # Deciding to stop, the driver starts braking only after reacting
            must_stop_for_light = (not v.yellow_decision and dist_to_line > -0.1
                                   and self.time >= v.yellow_react_until)
        else:
            v.yellow_decision = None

        # --- 3. Exit street blocked: don't enter the intersection ---
        must_stop_congestion = False
        if next_street is not None and not must_stop_for_light and dist_to_line > -0.1:
            rear = self._rearmost_on_entry(next_street, exit_lanes, lanes)
            if rear is not None:
                room, rear_speed, rear_acc = rear
                if dist_to_end + room < LOOKAHEAD_M:
                    # Room the exit will have once its last car stops
                    # (braking at least 2 m/s², or harder if it already
                    # is). We must fit entirely past the box edge, or our
                    # rear would stay in the box and block cross traffic.
                    final_room = room + rear_speed ** 2 / (2.0 * max(2.0, -rear_acc))
                    exit_box = self.city.intersections[target_iid].stop_line_distance
                    needed = v.speed ** 2 / (2.0 * max(dist_to_line, 0.1))
                    if final_room < v.length + s0 + exit_box and not (
                        # Too late to stop comfortably and we still fit
                        # on the exit (rear perhaps in the box): go on.
                        needed > COMMIT_FACTOR * v.driver.comfortable_deceleration
                        and final_room >= v.length + s0
                    ):
                        must_stop_congestion = True
                    else:
                        # Follow the last car of the exit street across
                        # the intersection, even with a leader in our
                        # lane: after the turn it becomes our leader.
                        follow = (dist_to_end + room, rear_speed, rear_acc)

        # --- 3b. Right of way in the intersection box ---
        must_yield = False
        if mv is not None and v.box_intersection_id != target_iid:
            yield_reason = None
            threat: Vehicle | None = None
            if not must_stop_for_light and -0.1 < dist_to_line < YIELD_LOOKAHEAD_M:
                yielded = self._must_yield(v, mv, signal, occupancy, lanes)
                if yielded is not None:
                    yield_reason, threat = yielded
            if yield_reason is not None:
                needed = v.speed ** 2 / (2.0 * max(dist_to_line, 0.1))
                if yield_reason == "box":
                    # Crossing traffic already inside: stop if at all
                    # possible (at walking pace anyone can).
                    must_yield = (
                        v.speed < 6.0 or needed <= self._max_physical_decel(v, street)
                    )
                else:
                    # A priority vehicle still approaching: a driver who
                    # can no longer stop comfortably goes on, but only if
                    # the other one can still stop comfortably for us
                    # (it will find the box busy and wait).
                    must_yield = (
                        v.speed < 1.0
                        or needed <= COMMIT_FACTOR * v.driver.comfortable_deceleration
                        or not self._can_stop_comfortably(threat, target_iid)
                    )
            # Deadlock timer: only time spent waiting for other drivers,
            # not for an occupied box (that one always clears).
            if must_yield and yield_reason == "priority" and v.speed < 0.5:
                v.yield_wait += dt
            elif not must_yield:
                v.yield_wait = 0.0
        # --- 3c. In a lane that does not allow our turn: stop at the line
        #         until a lane change succeeds ---
        wrong_lane = (
            mv is not None
            and v.box_intersection_id != target_iid
            and dist_to_line > -0.1
            and not street.lane(v.forward, v.current_lane_index).allows(mv.turn_name)
        )
        if wrong_lane and v.speed < 0.5 and dist_to_line < 5.0:
            v.lane_stuck_s += dt
            if v.lane_stuck_s > LANE_GIVE_UP_S and self._reroute_for_lane(
                v, street, target_iid
            ):
                v.lane_stuck_s = 0.0
                v.nav_cache = None
                _, next_street, mv, exit_lanes, _ = self._nav(v, street)
                wrong_lane = False
        else:
            v.lane_stuck_s = 0.0
        v.stop_cause = (
            "light" if must_stop_for_light
            else "congestion" if must_stop_congestion
            else "yield" if must_yield
            else "lane" if wrong_lane
            else None
        )
        hold_at_line = (
            must_stop_for_light or must_stop_congestion or must_yield or wrong_lane
        )
        return Decision(
            next_street, mv, must_stop_for_light, must_stop_congestion,
            must_yield, wrong_lane, follow,
        )

    def _update_vehicles(self, dt: float) -> None:
        lanes = self._lanes()
        occupancy = self._box_occupancy()
        self._change_lanes(lanes, dt)
        to_transfer: list[Vehicle] = []

        for v in list(self.city.vehicles.values()):
            street = self.city.get_street(v.current_street_id) if v.current_street_id else None
            if not street:
                continue
            L = street.length
            if L <= 0:
                continue

            dist_to_end = L - v.lane_pos
            target_iid = street.exit_intersection(v.forward)
            target_inter = self.city.get_intersection(target_iid)
            stop_margin = (
                target_inter.stop_line_distance if target_inter else self.config.stop_margin
            )
            dist_to_line = dist_to_end - stop_margin
            s0 = v.driver.min_gap
            v0 = min(street.effective_max_speed_ms * v.desired_speed_factor, v.max_speed)
            route: Route | None = v.planned_route  # type: ignore[assignment]

            obstacles: list[Obstacle] = []

            # --- 1. Leader in the same lane ---
            vehs = lanes.get((street.id, v.forward, v.current_lane_index), [])
            idx = vehs.index(v)
            if v.filters:
                v.filtering = self._moto_filtering(v, vehs, idx)
                if v.filtering:
                    v0 = min(v0, self.config.moto_filter_speed_ms)
            j = idx - 1
            while j >= 0:
                ahead = vehs[j]
                j -= 1
                # A filtering motorcycle rides between the lanes: nobody
                # follows it, and it does not follow the queue it passes.
                if ahead.filtering and not v.filtering:
                    continue
                if v.filtering and not ahead.filters and ahead.speed < QUEUE_SPEED_MS:
                    continue
                gap = ahead.lane_pos - ahead.length - v.lane_pos
                obstacles.append((gap, ahead.speed, ahead.acceleration))
                break
            # Kerb-lane stop (colectivo, delivery, parking) ahead on this street
            if v.stop_at is not None:
                if v.stop_until is None:
                    left = v.stop_at - v.lane_pos
                    if left < -0.5 or v.current_lane_index != street.lanes_in(v.forward) - 1:
                        v.stop_at = None   # overshot it, or left the kerb lane
                    else:
                        if left <= 0.5 and v.speed < 0.1:
                            v.stop_until = self.time + v.stop_duration
                        obstacles.append((max(left, 0.0) + s0, 0.0, 0.0))
                elif self.time < v.stop_until:
                    obstacles.append((s0, 0.0, 0.0))
                else:
                    v.stop_at = v.stop_until = None
            # Courtesy: let in a vehicle from the next lane that must merge
            # into ours, if it is already ahead of us
            for r in self._merge_requests.get((street.id, v.forward, v.current_lane_index), ()):
                gap = r.lane_pos - r.length - v.lane_pos
                if 0.5 < gap < 40.0 and v.driver.aggression < COURTESY_MAX_AGGRESSION:
                    obstacles.append((gap, r.speed, r.acceleration))

            # Signal, full exit, right of way, lane: what holds us at the line
            d = self._decide(v, street, target_iid, dist_to_end, dist_to_line,
                             lanes, occupancy, dt)
            next_street, mv = d.next_street, d.mv
            must_stop_for_light, must_yield = d.light, d.yield_
            hold_at_line = d.hold
            if d.follow is not None:
                obstacles.append(d.follow)
            if hold_at_line:
                # Virtual stopped vehicle placed so that IDM's rest gap s0
                # ends exactly at the stop line.
                obstacles.append((dist_to_line + s0, 0.0, 0.0))

            # --- 4. Destination point on the final street: a driveway or
            #        parking spot, entered at DRIVEWAY_SPEED (see below) ---
            dest_pos: float | None = None
            if route and route.on_final_street:
                p = route.destination_progress
                dest_pos = (p if v.forward else 1.0 - p) * L

            # --- Acceleration ---
            acc = acc_acceleration(v, v0, obstacles)

            # Slow down before a turn so the corner is taken at turn speed.
            # The driver starts braking once the needed deceleration reaches
            # half of what they find comfortable, then tracks it.
            if next_street is not None:
                v_turn = turn_speed(v.heading, street_heading_from(next_street, target_iid))
                if v.speed > v_turn and dist_to_end > 0.1:
                    needed = (v_turn ** 2 - v.speed ** 2) / (2.0 * dist_to_end)
                    if needed <= -0.5 * v.driver.comfortable_deceleration:
                        acc = min(acc, needed)
            # Held at the line: ACC's constant-acceleration part aims at the
            # virtual obstacle itself (s0 past the line), so it can arrive
            # at the line still rolling. Track the deceleration that stops
            # exactly at the line instead.
            if hold_at_line and dist_to_line > 0.05 and v.speed > 0.1:
                needed = v.speed ** 2 / (2.0 * dist_to_line)
                if needed >= 0.5 * v.driver.comfortable_deceleration:
                    acc = min(acc, -needed)
            # Same for turning off into the destination driveway
            if dest_pos is not None:
                dist = dest_pos - v.lane_pos
                if v.speed > DRIVEWAY_SPEED and dist > 0.1:
                    needed = (DRIVEWAY_SPEED ** 2 - v.speed ** 2) / (2.0 * dist)
                    b = v.driver.comfortable_deceleration
                    if needed <= -0.5 * b:
                        # A destination right after the corner is simply
                        # entered a bit faster: never brake harder than b.
                        acc = min(acc, max(needed, -b))

            acc = max(-self._max_physical_decel(v, street), acc)

            # Start-up lost time: a stopped driver reacts late when the way clears
            if v.speed < 0.1:
                if acc <= 0.0:
                    # Stopped at a red light: maybe looking at the phone
                    if must_stop_for_light and not v.distract_rolled:
                        v.distract_rolled = True
                        if self.rng.random() < self.config.distraction_prob:
                            med, sig = self.config.distraction_delay_s
                            v.distract_extra = med * self.rng.lognormvariate(0.0, sig)
                    v.startup_timer = v.driver.startup_delay + v.distract_extra  # arm while blocked
                elif v.startup_timer > 0.0:
                    v.startup_timer -= dt
                    acc = 0.0
            elif v.distract_rolled and v.speed > MOVING_AGAIN_MS:
                v.distract_rolled = False
                v.distract_extra = 0.0

            # --- Integrate (ballistic, never reversing) ---
            if v.speed + acc * dt < 0.0:
                travel = v.speed ** 2 / (-2.0 * acc) if acc < 0 else 0.0
                v.speed = 0.0
            else:
                travel = v.speed * dt + 0.5 * acc * dt * dt
                v.speed += acc * dt
            v.acceleration = acc
            v.lane_pos += travel

            # --- Hard clamps (safety net; the model should already respect them) ---
            if hold_at_line and v.lane_pos > L - stop_margin:
                v.lane_pos = L - stop_margin
                v.speed = 0.0

            # --- Enter the box when the front passes the stop line ---
            if mv is not None and v.box_intersection_id != target_iid:
                if L - v.lane_pos < stop_margin:
                    v.box_intersection_id = target_iid
                    v.box_movement = mv
                    self.metrics.on_enter_box(target_iid, street.id, mv.turn_name)

            # --- State label ---
            if v.speed < 0.1:
                v.state = (
                    VehicleState.WAITING_LIGHT if must_stop_for_light
                    else VehicleState.YIELDING if must_yield
                    else VehicleState.STOPPED
                )
            elif acc > 0.1:
                v.state = VehicleState.ACCELERATING
            elif acc < -0.1:
                v.state = VehicleState.DECELERATING
            else:
                v.state = VehicleState.CRUISING

            v.position, v.heading = street.pose(v.forward, v.lane_pos)
            if v.lane_shift:
                step = LC_LATERAL_SPEED * dt
                v.lane_shift = 0.0 if abs(v.lane_shift) <= step else (
                    v.lane_shift - step if v.lane_shift > 0 else v.lane_shift + step
                )
            v.distance_traveled += travel
            v.time_alive += dt
            self.metrics.on_vehicle(v, street, target_iid, dt)
            if v.speed < 0.1:
                v.time_waiting += dt

            # --- Reached destination on final street ---
            if dest_pos is not None and v.lane_pos >= dest_pos:
                self._record_trip(v)
                self.city.remove_vehicle(v.id)
                self.total_despawned += 1
                continue

            # --- Reached end of street ---
            if v.lane_pos >= L:
                to_transfer.append(v)

        # --- Enforce no-overlap: push vehicles apart post-integration ---
        self._resolve_overlaps(lanes)

        for v in to_transfer:
            self._transfer_vehicle(v)

    # ------------------------------------------------------------------
    # Lane changes (MOBIL)
    # ------------------------------------------------------------------

    def _change_lanes(self, lanes: Lanes, dt: float) -> None:
        """
        MOBIL lane changing (Kesting, Treiber & Helbing 2007), instantaneous.
        A blocked mandatory change leaves a merge request that courteous
        drivers in the target lane answer by opening a gap.

        Mandatory: the current lane does not allow the vehicle's next turn;
        it moves one lane toward an allowed one as soon as the gap is safe
        (if never, it stops at the line, see "lane" hold).
        Voluntary: an adjacent lane that also allows the turn gives an
        acceleration gain, net of the inconvenience to the new follower
        weighted by the driver's politeness, above LC_THRESHOLD.
        Safety, both cases: the new follower never has to brake harder than
        LC_SAFE_DECEL (LC_SAFE_DECEL_MANDATORY when forced).
        """
        self._merge_requests = {}
        for key, vehs in list(lanes.items()):
            street_id, forward, lane = key
            street = self.city.streets[street_id]
            n = street.lanes_in(forward)
            if n < 2:
                continue
            stop_margin = self.city.intersections[street.exit_intersection(forward)].stop_line_distance
            for v in list(vehs):
                if v.lane_change_cooldown > 0.0:
                    v.lane_change_cooldown -= dt
                    continue
                if v.current_lane_index != lane or v.current_street_id != street_id:
                    continue  # already moved this tick
                if v.box_intersection_id is not None:
                    continue  # inside the box
                dist_to_line = street.length - v.lane_pos - stop_margin
                if dist_to_line < -0.1:
                    continue
                allowed = self._nav(v, street)[4]
                mandatory = lane not in allowed
                if mandatory:
                    target = min(allowed, key=lambda i: abs(i - lane))
                    options = [lane + (1 if target > lane else -1)]
                elif dist_to_line < LC_NO_VOLUNTARY_M or len(allowed) < 2:
                    continue
                else:
                    options = [x for x in (lane - 1, lane + 1) if x in allowed]
                changed = False
                for new_lane in options:
                    if self._try_lane_change(v, street, forward, lane, new_lane, lanes, mandatory):
                        changed = True
                        break
                if mandatory and not changed:
                    # Ask the target lane to make room (courtesy, see update)
                    self._merge_requests.setdefault(
                        (street_id, forward, options[0]), []
                    ).append(v)

    def _reroute_for_lane(self, v: Vehicle, street: Street, iid: str) -> bool:
        """
        Give up on a turn the vehicle cannot get into the lane for: take the
        best movement its current lane allows and re-plan from there, like
        a driver going round the block. Returns True if a new route exists.
        """
        route: Route | None = v.planned_route  # type: ignore[assignment]
        if not route or route.next_intersection_id != iid:
            return False
        lane = street.lane(v.forward, v.current_lane_index)
        dest_node = route.intersection_ids[-1]
        best: tuple[float, list[str]] | None = None
        for sid in self.city.intersections[iid].street_ids:
            nxt = self.city.streets.get(sid)
            fwd = nxt.direction_from(iid) if nxt else None
            if nxt is None or fwd is None:
                continue
            if not lane.allows(self._movement(iid, street, nxt).turn_name):
                continue
            far = nxt.exit_intersection(fwd)
            r = self.router.find_route(far, dest_node)
            if r is None:
                continue
            self.router.compute_route_metrics(r)
            cost = r.optimal_time + nxt.length / max(1.0, nxt.effective_max_speed_ms)
            if best is None or cost < best[0]:
                best = (cost, r.intersection_ids)
        if best is None:
            return False
        route.intersection_ids = route.intersection_ids[: route.current_index + 1] + best[1]
        self.reroutes += 1
        return True

    def _desired_speed(self, v: Vehicle, street: Street) -> float:
        return min(street.effective_max_speed_ms * v.desired_speed_factor, v.max_speed)

    def _try_lane_change(
        self,
        v: Vehicle,
        street: Street,
        forward: bool,
        lane: int,
        new_lane: int,
        lanes: Lanes,
        mandatory: bool,
    ) -> bool:
        old_list = lanes[(street.id, forward, lane)]
        new_list = lanes.setdefault((street.id, forward, new_lane), [])
        # Neighbours in the target lane (list is sorted front → back)
        pos = 0
        while pos < len(new_list) and new_list[pos].lane_pos > v.lane_pos:
            pos += 1
        leader = new_list[pos - 1] if pos > 0 else None
        follower = new_list[pos] if pos < len(new_list) else None

        gap_front = leader.lane_pos - leader.length - v.lane_pos if leader else 1e9
        gap_back = v.lane_pos - v.length - follower.lane_pos if follower else 1e9
        if gap_front < 1.0 or gap_back < 1.0:
            return False

        # Safety criterion for the new follower
        a_f_new = 0.0
        if follower is not None:
            v0_f = self._desired_speed(follower, street)
            a_f_new = acc_acceleration(
                follower, v0_f, [(gap_back, v.speed, v.acceleration)]
            )
            safe = LC_SAFE_DECEL_MANDATORY if mandatory else LC_SAFE_DECEL
            if a_f_new < -safe:
                return False

        if not mandatory:
            # Incentive criterion
            v0 = self._desired_speed(v, street)
            idx = old_list.index(v)
            old_leader = old_list[idx - 1] if idx > 0 else None
            a_old = acc_acceleration(v, v0, [] if old_leader is None else [(
                old_leader.lane_pos - old_leader.length - v.lane_pos,
                old_leader.speed, old_leader.acceleration,
            )])
            a_new = acc_acceleration(v, v0, [] if leader is None else [
                (gap_front, leader.speed, leader.acceleration)
            ])
            disadvantage = 0.0
            if follower is not None:
                v0_f = self._desired_speed(follower, street)
                a_f_old = acc_acceleration(follower, v0_f, [] if leader is None else [(
                    leader.lane_pos - leader.length - follower.lane_pos,
                    leader.speed, leader.acceleration,
                )])
                disadvantage = a_f_old - a_f_new
            politeness = 0.5 * (1.0 - v.driver.aggression)
            if a_new - a_old - politeness * disadvantage < LC_THRESHOLD:
                return False

        old_list.remove(v)
        new_list.insert(pos, v)
        v.current_lane_index = new_lane
        v.lane_change_cooldown = LC_COOLDOWN_S
        # Positive shift = still to the left of the new lane's centre
        v.lane_shift += (new_lane - lane) * street.lane_width
        v.lane_changes += 1
        self.lane_changes += 1
        return True

    def _moto_filtering(self, v: Vehicle, vehs: list[Vehicle], idx: int) -> bool:
        """A motorcycle that can filter does it while a slow car is close
        ahead, and keeps doing it while it still overlaps a car behind."""
        for a in reversed(vehs[:idx]):
            if a.filters:
                continue
            gap = a.lane_pos - a.length - v.lane_pos
            if gap < self.config.moto_filter_range_m and a.speed < QUEUE_SPEED_MS:
                return True
            break
        for b in vehs[idx + 1:]:
            if b.filters:
                continue
            return b.lane_pos > v.lane_pos - v.length - 1.0
        return False

    def _resolve_overlaps(self, lanes: Lanes) -> None:
        """
        Safety net after integration: walk each lane from its front and push
        back any vehicle closer than 0.2 m to the rear of the one ahead (less
        than the tightest queue gap drivers keep, see population.LIMITS).
        """
        gap_m = 0.2
        for (street_id, forward, _), vehs in lanes.items():
            if len(vehs) < 2:
                continue
            street = self.city.get_street(street_id)
            if not street:
                continue
            # Vehicles removed this tick (arrived) must not push anyone.
            vehs = [x for x in vehs if x.id in self.city.vehicles]
            # Filtering motorcycles ride between the lanes: they overlap cars
            vehs = [x for x in vehs if not x.filtering]
            for i in range(1, len(vehs)):
                ahead, behind = vehs[i - 1], vehs[i]
                max_pos = ahead.lane_pos - ahead.length - gap_m
                if behind.lane_pos > max_pos + 1e-9:
                    self.overlap_corrections += 1
                    behind.lane_pos = max(0.0, max_pos)
                    behind.speed = min(behind.speed, ahead.speed)
                    behind.position, behind.heading = street.pose(forward, behind.lane_pos)

    # ------------------------------------------------------------------
    # 4. Transfer & Despawn
    # ------------------------------------------------------------------

    def _transfer_vehicle(self, vehicle: Vehicle) -> None:
        street = self.city.get_street(vehicle.current_street_id)
        if not street:
            self.city.remove_vehicle(vehicle.id)
            self.total_despawned += 1
            return

        L = street.length
        arrived_at_id = street.exit_intersection(vehicle.forward)
        left_from = street.entry_intersection(vehicle.forward)
        # Meters driven past the end of this street during the last tick
        overshoot = max(0.0, vehicle.lane_pos - L)

        def wait_at_end() -> None:
            # Can't enter the next street: stay just before the end, stopped,
            # and retry next tick.
            vehicle.speed = 0.0
            vehicle.acceleration = 0.0
            vehicle.state = VehicleState.STOPPED
            vehicle.lane_pos = L - 0.5

        route: Route | None = vehicle.planned_route  # type: ignore[assignment]
        if route:
            if route.next_intersection_id == arrived_at_id:
                route.advance()

            if route.is_finished:
                # Route intersections done — enter destination street for final leg
                if route.destination_street_id and not route.on_final_street:
                    dest_street = self.city.get_street(route.destination_street_id)
                    if dest_street:
                        if self._place_on_street(
                            vehicle, dest_street, arrived_at_id, at_m=overshoot
                        ):
                            route.on_final_street = True
                            self._entered_street(vehicle, street, left_from, dest_street)
                            return
                        route.current_index = max(0, route.current_index - 1)
                        wait_at_end()
                        return

                # No destination street or already on it — despawn
                self._record_trip(vehicle)
                self.city.remove_vehicle(vehicle.id)
                self.total_despawned += 1
                return

            # Follow route: find the street to the next intersection
            next_target = route.next_intersection_id
            if next_target:
                street_id = self.router.street_between(arrived_at_id, next_target)
                next_street = self.city.get_street(street_id) if street_id else None
                if next_street:
                    if not self._place_on_street(
                        vehicle, next_street, arrived_at_id, at_m=overshoot
                    ):
                        # Undo the route advance so we retry next tick
                        route.current_index = max(0, route.current_index - 1)
                        wait_at_end()
                        return
                    self._entered_street(vehicle, street, left_from, next_street)
                    return

        # Fallback: no route or route broken — despawn
        self.city.remove_vehicle(vehicle.id)
        self.total_despawned += 1

    def _entered_street(self, v: Vehicle, left: Street, left_from: str, entered: Street) -> None:
        """`v` moved from `left` to `entered`: report the time it took on
        `left` and let it choose where to go after `entered`."""
        rc = self.route_choice
        rc.on_leave_street(v, left, left_from)
        v.street_entered_at = self.time
        v.street_partial = False
        rc.on_enter_street(v, entered)
        self._roll_kerb_stop(v, entered)

    def _roll_kerb_stop(self, v: Vehicle, street: Street) -> None:
        """Will `v` stop somewhere along `street` (colectivo, delivery, parking)?
        Only in the kerb lane, where stopping blocks the lane but not the others."""
        v.stop_at = v.stop_until = None
        cfg = self.config
        if street.length < cfg.stop_min_street_m:
            return
        if v.current_lane_index != street.lanes_in(v.forward) - 1:
            return
        r = self.rng.random()
        if v.stopper and r < cfg.stopper_prob_per_street:
            med, sig = cfg.stopper_duration_s
        elif r > 1.0 - cfg.friction_prob_per_street:
            med, sig = cfg.friction_duration_s
        else:
            return
        v.stop_at = street.length * self.rng.uniform(0.3, 0.8)
        v.stop_duration = med * self.rng.lognormvariate(0.0, sig)

    def _vehicles_by_street(self) -> dict[tuple[str, bool], list[Vehicle]]:
        """(street, direction) → vehicles on it, for placing vehicles without
        scanning them all. Built once per tick and kept up to date by
        _place_on_street, the only place where a vehicle changes street;
        removed vehicles are filtered on read."""
        index = getattr(self, "_street_index", None)
        if index is None:
            index = {}
            for v in self.city.vehicles.values():
                if v.current_street_id:
                    index.setdefault((v.current_street_id, v.forward), []).append(v)
            self._street_index = index
        return index

    def _place_on_street(
        self,
        vehicle: Vehicle,
        street: Street,
        from_intersection_id: str,
        at_m: float = 0.0,
    ) -> bool:
        """
        Put `vehicle` on the lane of `street` that starts at
        `from_intersection_id`, with its front `at_m` meters past the lane
        entry. Returns False (and changes nothing) if that spot overlaps
        another vehicle; it never moves the vehicle elsewhere to make room.
        """
        forward = street.direction_from(from_intersection_id)
        if forward is None or street.length <= 0:
            return False
        front = max(0.0, min(at_m, street.length))

        # Room ahead in each lane of that direction (None = spot not free)
        room: dict[int, float | None] = {
            i: float("inf") for i in range(street.lanes_in(forward))
        }
        min_gap_m = 1.0
        index = self._vehicles_by_street()
        alive = self.city.vehicles
        for other in index.get((street.id, forward), ()):
            if other is vehicle or alive.get(other.id) is not other:
                continue
            lane_i = other.current_lane_index
            r = room.get(lane_i)
            if r is None:
                continue
            if other.lane_pos >= front:
                gap = other.lane_pos - other.length - front
                room[lane_i] = None if gap < min_gap_m else min(r, gap)
            # Don't cut in front of someone: leave the gap they need to brake
            # comfortably to our standstill, like a car pulling out of a
            # driveway waits for a hole in the traffic.
            elif front - vehicle.length - other.lane_pos < max(min_gap_m, safe_gap_behind(other)):
                room[lane_i] = None

        # Prefer lanes that allow our next turn; among them the emptiest.
        # Otherwise any free lane: a lane change will follow.
        def best(cands: list[int]) -> int | None:
            free = [i for i in cands if room.get(i) is not None]
            # Ties (all empty): the kerb-most, as a driver pulling in would
            return max(free, key=lambda i: (room[i], i)) if free else None

        lane = best(self._lane_candidates(vehicle, street, forward))
        if lane is None:
            lane = best(list(room))
        if lane is None:
            return False

        old_key = (vehicle.current_street_id, vehicle.forward)
        if old_key in index:
            index[old_key] = [x for x in index[old_key] if x is not vehicle]
        index.setdefault((street.id, forward), []).append(vehicle)
        vehicle.current_street_id = street.id
        vehicle.forward = forward
        vehicle.current_lane_index = lane
        vehicle.lane_pos = front
        vehicle.lane_shift = 0.0
        # New street: new approach, new speed choice
        vehicle.yellow_decision = None
        vehicle.desired_speed_factor = vehicle.driver.effective_speed_limit(1.0, self.rng)

        pos, new_heading = street.pose(forward, front)
        # Safety net: the approach logic already slowed the vehicle to the
        # turn speed; never carry more than that through the corner.
        vehicle.speed = min(vehicle.speed, turn_speed(vehicle.heading, new_heading) + 1.0)
        vehicle.heading = new_heading
        vehicle.position = pos
        return True

    def _despawn_vehicles(self) -> None:
        to_remove: list[str] = []
        for v in self.city.vehicles.values():
            if v.time_alive > MAX_TRIP_S:
                route = v.planned_route
                ideal = route.optimal_time if route is not None else 0.0
                if v.time_alive > TRIP_TIMEOUT_FACTOR * ideal + MAX_TRIP_S / 2.5:
                    to_remove.append(v.id)
            elif not self.city.bounds.contains(v.position):
                to_remove.append(v.id)

        self.aborted_trips += len(to_remove)
        for vid in to_remove:
            self.metrics.on_trip_timed(self.city.vehicles[vid])
            self.city.remove_vehicle(vid)
            self.total_despawned += 1
