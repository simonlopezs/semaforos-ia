"""
Core simulation engine.

Responsibilities:
  1. Step each intersection's SignalController and mirror its state onto
     the signal heads (TrafficLight).
  2. Spawn vehicles at SpawnPoints with a route to a random point.
  3. Move vehicles with the Intelligent Driver Model (IDM): each vehicle
     reacts to the most restrictive of its leader, a red/yellow stop line,
     a blocked exit street and its destination.
  4. Follow the planned route at each intersection.
  5. Despawn vehicles when they reach their destination.
"""
from __future__ import annotations

import math
import random

from src.simulation.config import SimulationConfig
from src.simulation.enums import TrafficLightState, VehicleState, VehicleType
from src.simulation.models.city import City
from src.simulation.models.driver import Driver
from src.simulation.models.signal_controller import ControlMode, Interval
from src.simulation.models.spawn_point import SpawnKind, SpawnPoint
from src.simulation.models.street import Street
from src.simulation.models.traffic_light import TrafficLight
from src.simulation.models.vehicle import VEHICLE_SPECS, Vehicle
from src.simulation.movements import (
    Movement,
    TurnType,
    build_movement,
    comes_from_right,
    movements_conflict,
    signed_turn,
)
from src.simulation.physics import G, compute_effective_friction
from src.simulation.router import Route, Router

# IDM acceleration exponent (standard value)
IDM_DELTA = 4.0
# ACC 'coolness' c: 0 = pure IDM, 1 = pure CAH. 0.99 is the published value.
ACC_COOLNESS = 0.99
# How far ahead (m) a vehicle looks into the next street for a leader
LOOKAHEAD_M = 80.0
# Distance (m) from the stop line at which right-of-way is evaluated
YIELD_LOOKAHEAD_M = 50.0
# Priority vehicles farther than this from their stop line are ignored
PRIORITY_HORIZON_M = 80.0
# A driver waiting this long with the box clear goes anyway (breaks the
# "everyone yields to the right" deadlock)
YIELD_DEADLOCK_S = 8.0
# Vehicles alive longer than this are removed and counted as aborted trips
MAX_TRIP_S = 300.0


# ---------------------------------------------------------------------------
# Turning
# ---------------------------------------------------------------------------

def heading_change(from_deg: float, to_deg: float) -> float:
    """Absolute heading change in degrees, 0–180."""
    return abs(((to_deg - from_deg + 180) % 360) - 180)


def turn_speed(from_deg: float, to_deg: float) -> float:
    """
    Comfortable speed (m/s) to take a turn of the given heading change.
    Straight on: no limit. Right angle ≈ 5.5 m/s (20 km/h), U-turn 3 m/s.
    Roughly v = √(a_lat·R) with a_lat ≈ 2 m/s² and urban corner radii.
    """
    angle = heading_change(from_deg, to_deg)
    if angle < 20.0:
        return float("inf")
    return max(3.0, 8.0 - 5.0 * angle / 180.0)


def street_heading_from(street: Street, intersection_id: str) -> float:
    """Heading of travel on `street` when leaving `intersection_id`."""
    if street.start_intersection_id == intersection_id:
        return street.bearing_deg
    return (street.bearing_deg + 180.0) % 360.0


# ---------------------------------------------------------------------------
# Signal timing randomisation helper
# ---------------------------------------------------------------------------

def randomize_signal_timings(city: City, seed: int = 0) -> None:
    """Give every fixed-time controller random greens (15–45 s) and yellow (3–5 s)."""
    rng = random.Random(seed)
    for ctrl in city.signal_controllers.values():
        ctrl.fixed_green = [rng.uniform(15, 45) for _ in ctrl.stages]
        ctrl.yellow = rng.uniform(3, 5)
        ctrl.all_red = 2.0
        ctrl.current_stage = 0
        ctrl.interval = Interval.GREEN
        ctrl.time_in_interval = 0.0
        ctrl.target_stage = None


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

class Simulator:
    def __init__(
        self,
        city: City,
        config: SimulationConfig,
        seed: int = 42,
        randomize_signals: bool = True,
    ):
        self.city = city
        self.config = config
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

        self._decel_cache: dict[tuple, float] = {}
        # Intersection logic caches (the network is static)
        self._movements: dict[tuple[str, str, str], Movement] = {}
        self._conflicts: dict[tuple[Movement, Movement], bool] = {}
        self._approaches: dict[str, list[tuple[Street, int]]] = {}
        for iid, inter in city.intersections.items():
            entering: list[tuple[Street, int]] = []
            for sid in inter.street_ids:
                st = city.streets.get(sid)
                if not st:
                    continue
                if st.end_intersection_id == iid:
                    entering.append((st, 0))
                if st.is_bidirectional and st.start_intersection_id == iid:
                    entering.append((st, 1))
            self._approaches[iid] = entering
        # Validation metric: pairs of vehicles inside the same box on
        # conflicting paths. Should stay 0.
        self.box_conflicts: int = 0
        self._conflict_pairs_seen: set[tuple[str, str]] = set()
        self._spawn_accum: dict[str, float] = {
            sp_id: 0.0 for sp_id in city.spawn_points
        }

        # (intersection_id, approach street_id) → signal head
        self._heads: dict[tuple[str, str], TrafficLight] = {
            (light.intersection_id, light.controlled_street_id): light
            for light in city.traffic_lights.values()
            if light.controlled_street_id
        }

        if randomize_signals:
            randomize_signal_timings(city, seed=seed)
        for ctrl in city.signal_controllers.values():
            ctrl.apply_offset()
        self._sync_heads()
        self.router = Router(city)

        # Pre-spawn vehicles so the city isn't empty at start
        self._pre_spawn()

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
        self._advance_lights(dt)
        self._spawn_vehicles(dt)
        self._update_vehicles(dt)
        self._despawn_vehicles()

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
                light.state = ctrl.state_for_approach(light.controlled_street_id)

    def _signal_for(self, intersection_id: str, street_id: str) -> TrafficLightState | None:
        """What the head facing `street_id` at `intersection_id` shows, if any."""
        head = self._heads.get((intersection_id, street_id))
        return head.current_state if head else None

    # ------------------------------------------------------------------
    # 2. Spawn
    # ------------------------------------------------------------------

    def _spawn_vehicles(self, dt: float) -> None:
        if len(self.city.vehicles) >= self.config.max_vehicles:
            return

        for sp in self.city.spawn_points.values():
            if not sp.is_active:
                continue

            rate = sp.spawn_rate * self.config.traffic_level
            expected = rate * dt / 60.0

            self._spawn_accum[sp.id] += expected
            while self._spawn_accum[sp.id] >= 1.0:
                self._spawn_accum[sp.id] -= 1.0
                self._try_spawn(sp)
                if len(self.city.vehicles) >= self.config.max_vehicles:
                    return

    def _try_spawn(self, sp: SpawnPoint) -> None:
        street = self.city.get_street(sp.street_id)
        if not street:
            return

        # Pick vehicle type
        types = list(sp.vehicle_type_weights.keys())
        weights = list(sp.vehicle_type_weights.values())
        vtype = VehicleType(self.rng.choices(types, weights=weights, k=1)[0])
        spec = VEHICLE_SPECS.get(vtype, VEHICLE_SPECS[VehicleType.CAR])

        driver = Driver.random(seed=self.rng.randint(0, 2**31))
        vehicle = Vehicle.from_spec(spec, driver=driver, seed=self.rng.randint(0, 2**31))

        # Determine direction on street.
        if sp.kind == SpawnKind.CITY_BORDER:
            start_inter = self.city.get_intersection(street.start_intersection_id)
            end_inter = self.city.get_intersection(street.end_intersection_id)
            if start_inter and sp.position.distance_to(start_inter.position) < 5:
                forward = True
                vehicle.street_progress = 0.01
            elif end_inter and sp.position.distance_to(end_inter.position) < 5:
                forward = False
                vehicle.street_progress = 0.99
            else:
                forward = self.rng.choice([True, False])
                vehicle.street_progress = sp.street_progress
        else:
            forward = self.rng.choice([True, False])
            vehicle.street_progress = sp.street_progress

        # The route starts at the intersection the vehicle is driving TOWARD,
        # not the one behind it: the vehicle is already committed to this
        # street, so the first node it can choose a turn at is the one ahead.
        origin_intersection_id = (
            street.end_intersection_id if forward
            else street.start_intersection_id
        )

        # Pick a random point on a random street as destination
        all_streets = list(self.city.streets.values())
        if not all_streets:
            return

        dest_street = self.rng.choice(all_streets)
        dest_progress = self.rng.uniform(0.15, 0.85)  # avoid extremes near intersections

        # Route to either end of the destination street; keep the faster one.
        route: Route | None = None
        for dest_iid in (dest_street.start_intersection_id, dest_street.end_intersection_id):
            if dest_iid == origin_intersection_id and dest_street.id == street.id:
                continue  # skip routing to ourselves
            candidate = self.router.find_route(origin_intersection_id, dest_iid)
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
            first_leg = (
                (1.0 - vehicle.street_progress) if forward else vehicle.street_progress
            ) * street.length
            candidate.total_distance += first_leg
            if street.effective_max_speed_ms > 0:
                candidate.optimal_time += first_leg / street.effective_max_speed_ms
            if route is None or candidate.optimal_time < route.optimal_time:
                route = candidate

        if not route:
            return  # can't route, skip

        vehicle.planned_route = route
        vehicle.destination_id = dest_street.id

        # Temporarily set lane to check room
        vehicle.current_lane_index = 0 if forward else 1

        # Find the entry intersection for this direction
        entry_intersection = (
            street.start_intersection_id if forward
            else street.end_intersection_id
        )

        # Spawn at the spawn point itself (border or mid-block); skip if occupied
        from_entry = (
            vehicle.street_progress if forward else 1.0 - vehicle.street_progress
        ) * street.length
        placed = self._place_on_street(vehicle, street, entry_intersection, at_m=from_entry)
        if not placed:
            return  # street is full, skip this spawn

        vehicle.state = VehicleState.ACCELERATING

        pos, _ = street.point_at_distance(
            max(0.0, min(1.0, vehicle.street_progress)) * street.length
        )
        vehicle.position = pos

        self.city.add_vehicle(vehicle)
        self.total_spawned += 1

    # ------------------------------------------------------------------
    # 3. Vehicle update
    # ------------------------------------------------------------------

    def _lanes(self) -> dict[tuple[str, int], list[Vehicle]]:
        """(street_id, lane_index) → vehicles, the one closest to the lane's end first."""
        lanes: dict[tuple[str, int], list[Vehicle]] = {}
        for v in self.city.vehicles.values():
            if v.current_street_id:
                lanes.setdefault((v.current_street_id, v.current_lane_index), []).append(v)
        for (_, lane_idx), vehs in lanes.items():
            if lane_idx == 0:  # forward: higher progress = closer to end
                vehs.sort(key=lambda x: -x.street_progress)
            else:              # backward: lower progress = closer to end
                vehs.sort(key=lambda x: x.street_progress)
        return lanes

    def _max_physical_decel(self, v: Vehicle, street: Street) -> float:
        # Cached per (vehicle, pavement, weather): it is asked every tick.
        key = (v.id, street.pavement_condition, self.config.weather)
        val = self._decel_cache.get(key)
        if val is None:
            mu = compute_effective_friction(
                self.config.weather, street.pavement_condition, v.mass
            )
            val = self._decel_cache[key] = min(mu * G, v.emergency_deceleration)
        return val

    def _next_street(self, v: Vehicle, target_iid: str) -> Street | None:
        """The street the vehicle will take after `target_iid`, per its route."""
        route: Route | None = v.planned_route  # type: ignore[assignment]
        if not route or route.on_final_street:
            return None
        if route.next_intersection_id != target_iid:
            return None
        peek = route.current_index + 1
        if peek < len(route.intersection_ids):
            sid = self.router.street_between(target_iid, route.intersection_ids[peek])
            return self.city.get_street(sid) if sid else None
        if route.destination_street_id:
            return self.city.get_street(route.destination_street_id)
        return None

    def _rearmost_on_entry(
        self,
        street: Street,
        from_iid: str,
        lanes: dict[tuple[str, int], list[Vehicle]],
    ) -> tuple[float, float, float] | None:
        """
        For the lane of `street` that starts at `from_iid`: distance (m) from
        the lane entry to the rear of its last vehicle, its speed and acceleration.
        None if the lane is empty or doesn't start at `from_iid`.
        """
        if street.start_intersection_id == from_iid:
            lane_idx = 0
        elif street.end_intersection_id == from_iid:
            lane_idx = 1
        else:
            return None
        vehs = lanes.get((street.id, lane_idx))
        if not vehs:
            return None
        last = vehs[-1]
        front_from_entry = (
            last.street_progress if lane_idx == 0 else 1.0 - last.street_progress
        ) * street.length
        return front_from_entry - last.length, last.speed, last.acceleration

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
        # Distance covered while reacting (already alert: reduced reaction)
        usable = dist_to_line - v.speed * v.driver.reaction_time * 0.3
        if usable <= 0.0:
            return True
        needed = v.speed ** 2 / (2.0 * usable)
        if needed <= v.driver.comfortable_deceleration:
            return False
        if needed > self._max_physical_decel(v, street):
            return True
        return v.driver.will_run_yellow(self.rng)

    @staticmethod
    def _idm_acceleration(
        v: Vehicle, v0: float, obstacles: list[tuple[float, float, float]]
    ) -> float:
        """
        ACC model (Kesting, Treiber & Helbing 2010): the Intelligent Driver
        Model blended with the Constant-Acceleration Heuristic, which removes
        IDM's over-braking when a gap closes but the situation is not
        actually critical.

            IDM:  a = a_max · [1 − (v/v0)^δ − (s*/s)²]
                  s* = s0 + max(0, v·T + v·Δv / (2·√(a_max·b)))
            CAH:  what is needed assuming the leader keeps its acceleration
            ACC:  a_IDM if a_IDM ≥ a_CAH, else
                  (1−c)·a_IDM + c·[a_CAH + b·tanh((a_IDM − a_CAH)/b)]

        `obstacles` are (gap m, speed m/s, acceleration m/s²) of everything
        ahead the vehicle must not hit; the most restrictive one wins.
        """
        d = v.driver
        a_max = max(0.1, v.max_acceleration * d.acceleration_usage)
        b = d.comfortable_deceleration
        s0, T = d.min_gap, d.time_headway
        speed = v.speed
        free = 1.0 - (speed / v0) ** IDM_DELTA if v0 > 0.1 else -1.0
        # Above the desired speed (new, slower street), plain IDM brakes far
        # too hard; like IIDM, cap that "too fast" braking at comfortable b.
        result = max(a_max * free, -b)
        for gap, lead_speed, lead_acc in obstacles:
            s = max(gap, 0.1)
            dv = speed - lead_speed
            s_star = s0 + max(0.0, speed * T + speed * dv / (2.0 * math.sqrt(a_max * b)))
            a_idm = a_max * (free - (s_star / s) ** 2)

            a_l = min(lead_acc, a_max)
            if lead_speed * dv <= -2.0 * s * a_l:
                denom = lead_speed ** 2 - 2.0 * s * a_l
                a_cah = speed ** 2 * a_l / denom if denom > 1e-6 else a_l
            else:
                a_cah = a_l - (max(dv, 0.0) ** 2) / (2.0 * s)

            if a_idm >= a_cah:
                acc = a_idm
            else:
                acc = (1 - ACC_COOLNESS) * a_idm + ACC_COOLNESS * (
                    a_cah + b * math.tanh((a_idm - a_cah) / b)
                )
            result = min(result, acc)
        return result

    # ------------------------------------------------------------------
    # Intersection box: movements, occupancy and right of way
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

    def _conflict(self, a: Movement, b: Movement) -> bool:
        key = (a, b)
        c = self._conflicts.get(key)
        if c is None:
            c = self._conflicts[key] = self._conflicts[(b, a)] = movements_conflict(a, b)
        return c

    def _box_occupancy(self) -> dict[str, list[tuple[Vehicle, Movement]]]:
        """Vehicles currently inside each intersection box; clears those that left."""
        occ: dict[str, list[tuple[Vehicle, Movement]]] = {}
        for v in self.city.vehicles.values():
            iid = v.box_intersection_id
            if iid is None:
                continue
            m: Movement = v.box_movement  # type: ignore[assignment]
            if v.current_street_id == m.to_street_id:
                st = self.city.streets[m.to_street_id]
                entry_fwd = st.start_intersection_id == iid
                front = (v.street_progress if entry_fwd else 1.0 - v.street_progress) * st.length
                if front - v.length > self.city.intersections[iid].stop_line_distance:
                    v.box_intersection_id = None
                    v.box_movement = None
                    continue
            elif v.current_street_id != m.from_street_id:
                v.box_intersection_id = None
                v.box_movement = None
                continue
            occ.setdefault(iid, []).append((v, m))

        # Validation: two vehicles in the same box on crossing paths
        for iid, items in occ.items():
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

    @staticmethod
    def _is_open(signal: TrafficLightState | None) -> bool:
        return signal in (TrafficLightState.GREEN, TrafficLightState.YELLOW,
                          TrafficLightState.FLASHING_YELLOW)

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
        occupancy: dict[str, list[tuple[Vehicle, Movement]]],
        lanes: dict[tuple[str, int], list[Vehicle]],
    ) -> str | None:
        """Why `v` must wait at its stop line: "box", "priority" or None."""
        iid = mv.intersection_id
        # 1. Someone is inside the box on a crossing path: wait for them to clear.
        #    (Same exit = merge: we will simply follow them.)
        box_busy = False
        for o, om in occupancy.get(iid, ()):
            if o is not v and om.to_street_id != mv.to_street_id and self._conflict(mv, om):
                box_busy = True
                break
        if box_busy:
            return "box"
        # After a long wait (e.g. four drivers each yielding to the one on
        # their right) stop deferring to *stopped* vehicles; moving
        # traffic is still respected.
        deadlock = v.yield_wait > YIELD_DEADLOCK_S

        # 2. Approaching vehicles with right of way, arriving within our gap
        t_c = v.driver.critical_gap(mv.turn.value)
        box_half = self.city.intersections[iid].stop_line_distance
        for ap_street, lane_idx in self._approaches.get(iid, ()):
            if ap_street.id == mv.from_street_id:
                continue
            # First vehicle of that approach not yet inside the box (those
            # inside are already handled by rule 1).
            f = next(
                (x for x in lanes.get((ap_street.id, lane_idx), ())
                 if x.box_intersection_id != iid),
                None,
            )
            if f is None:
                continue
            f_dist = (
                (1.0 - f.street_progress) if lane_idx == 0 else f.street_progress
            ) * ap_street.length - box_half
            if f_dist > PRIORITY_HORIZON_M:
                continue
            f_next = self._next_street(f, iid)
            if f_next is None:
                continue
            fm = self._movement(iid, ap_street, f_next)
            if not self._conflict(mv, fm):
                continue
            f_signal = self._signal_for(iid, ap_street.id)
            if f_signal in (TrafficLightState.RED, TrafficLightState.FLASHING_RED) and (
                f.yellow_decision is not True
            ):
                continue  # they have to stop: no threat
            if f_signal == TrafficLightState.YELLOW and f.yellow_decision is False:
                continue
            if f.speed < 0.5:
                if f.stop_cause in ("light", "congestion"):
                    continue  # held at its line: no threat
                if deadlock and not (
                    f.yield_wait > YIELD_DEADLOCK_S
                    and (f.yield_wait, v.id) > (v.yield_wait, f.id)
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
                return "priority"
        return None

    def _update_vehicles(self, dt: float) -> None:
        lanes = self._lanes()
        occupancy = self._box_occupancy()
        to_transfer: list[Vehicle] = []

        for v in list(self.city.vehicles.values()):
            street = self.city.get_street(v.current_street_id) if v.current_street_id else None
            if not street:
                continue
            L = street.length
            if L <= 0:
                continue

            is_forward = v.current_lane_index == 0
            if is_forward:
                dist_to_end = (1.0 - v.street_progress) * L
                target_iid = street.end_intersection_id
            else:
                dist_to_end = v.street_progress * L
                target_iid = street.start_intersection_id

            target_inter = self.city.get_intersection(target_iid)
            stop_margin = (
                target_inter.stop_line_distance if target_inter else self.config.stop_margin
            )
            dist_to_line = dist_to_end - stop_margin
            s0 = v.driver.min_gap
            v0 = min(street.effective_max_speed_ms * v.desired_speed_factor, v.max_speed)
            route: Route | None = v.planned_route  # type: ignore[assignment]

            obstacles: list[tuple[float, float, float]] = []

            # --- 1. Leader in the same lane ---
            vehs = lanes.get((v.current_street_id, v.current_lane_index), [])
            idx = vehs.index(v)
            if idx > 0:
                ahead = vehs[idx - 1]
                gap = abs(ahead.street_progress - v.street_progress) * L - ahead.length
                obstacles.append((gap, ahead.speed, ahead.acceleration))

            # --- 2. Signal at the stop line ---
            must_stop_for_light = False
            signal = self._signal_for(target_iid, street.id)
            if signal in (TrafficLightState.RED, TrafficLightState.FLASHING_RED):
                # A vehicle that committed on yellow clears on early red
                # (that is what the all-red interval is for).
                if v.yellow_decision is not True and dist_to_line > -0.1:
                    must_stop_for_light = True
            elif signal == TrafficLightState.YELLOW:
                if v.yellow_decision is None:
                    v.yellow_decision = self._decide_yellow(v, street, dist_to_line)
                must_stop_for_light = not v.yellow_decision and dist_to_line > -0.1
            else:
                v.yellow_decision = None

            # --- 3. Exit street blocked: don't enter the intersection ---
            must_stop_congestion = False
            next_street = None
            if route and not route.on_final_street:
                next_street = self._next_street(v, target_iid)
            if next_street is not None and not must_stop_for_light and dist_to_line > -0.1:
                rear = self._rearmost_on_entry(next_street, target_iid, lanes)
                if rear is not None:
                    room, rear_speed, rear_acc = rear
                    if dist_to_end + room < LOOKAHEAD_M:
                        # Room the exit will have once its last car stops
                        # (braking at least 2 m/s², or harder if it already
                        # is): if that is not enough
                        # for us, don't enter the box.
                        final_room = room + rear_speed ** 2 / (2.0 * max(2.0, -rear_acc))
                        # We must fit entirely past the box edge, or our rear
                        # would stay in the box and block cross traffic.
                        exit_box = self.city.intersections[target_iid].stop_line_distance
                        if final_room < v.length + s0 + exit_box:
                            must_stop_congestion = True
                        else:
                            # Follow the last car of the exit street across
                            # the intersection, even with a leader in our
                            # lane: after the turn it becomes our leader.
                            obstacles.append((dist_to_end + room, rear_speed, rear_acc))

            # --- 3b. Right of way in the intersection box ---
            must_yield = False
            mv: Movement | None = None
            if next_street is not None and v.box_intersection_id != target_iid:
                mv = self._movement(target_iid, street, next_street)
                yield_reason = None
                if not must_stop_for_light and -0.1 < dist_to_line < YIELD_LOOKAHEAD_M:
                    yield_reason = self._must_yield(v, mv, signal, occupancy, lanes)
                if yield_reason is not None:
                    # Only if we can still stop; at low speed anyone can
                    # (a hard stop at walking pace). Fast and too close:
                    # committed, we go through.
                    needed = v.speed ** 2 / (2.0 * max(dist_to_line, 0.1))
                    must_yield = (
                        v.speed < 6.0 or needed <= self._max_physical_decel(v, street)
                    )
                # Deadlock timer: only time spent waiting for other drivers,
                # not for an occupied box (that one always clears).
                if must_yield and yield_reason == "priority" and v.speed < 0.5:
                    v.yield_wait += dt
                elif not must_yield:
                    v.yield_wait = 0.0
            v.stop_cause = (
                "light" if must_stop_for_light
                else "congestion" if must_stop_congestion
                else "yield" if must_yield
                else None
            )

            if must_stop_for_light or must_stop_congestion or must_yield:
                # Virtual stopped vehicle placed so that IDM's rest gap s0
                # ends exactly at the stop line.
                obstacles.append((dist_to_line + s0, 0.0, 0.0))

            # --- 4. Destination point on the final street ---
            if route and route.on_final_street:
                dest = (
                    route.destination_progress - v.street_progress if is_forward
                    else v.street_progress - route.destination_progress
                ) * L
                obstacles.append((max(dest, 0.0) + s0, 0.0, 0.0))

            # --- Acceleration ---
            acc = self._idm_acceleration(v, v0, obstacles)

            # Slow down before a turn so the corner is taken at turn speed.
            # The driver starts braking once the needed deceleration reaches
            # half of what they find comfortable, then tracks it.
            if next_street is not None:
                v_turn = turn_speed(
                    v.heading, street_heading_from(next_street, target_iid)
                )
                if v.speed > v_turn and dist_to_end > 0.1:
                    needed = (v_turn ** 2 - v.speed ** 2) / (2.0 * dist_to_end)
                    if needed <= -0.5 * v.driver.comfortable_deceleration:
                        acc = min(acc, needed)

            acc = max(-self._max_physical_decel(v, street), acc)

            # Start-up lost time: a stopped driver reacts late when the way clears
            if v.speed < 0.1:
                if acc <= 0.0:
                    v.startup_timer = v.driver.startup_delay  # arm while blocked
                elif v.startup_timer > 0.0:
                    v.startup_timer -= dt
                    acc = 0.0

            # --- Integrate (ballistic, never reversing) ---
            if v.speed + acc * dt < 0.0:
                travel = v.speed ** 2 / (-2.0 * acc) if acc < 0 else 0.0
                v.speed = 0.0
            else:
                travel = v.speed * dt + 0.5 * acc * dt * dt
                v.speed += acc * dt
            v.acceleration = acc

            delta = travel / L
            v.street_progress += delta if is_forward else -delta

            # --- Hard clamps (safety net; IDM should already respect them) ---
            if route and route.on_final_street:
                if (is_forward and v.street_progress > route.destination_progress) or (
                    not is_forward and v.street_progress < route.destination_progress
                ):
                    v.street_progress = route.destination_progress
                    v.speed = 0.0
            if must_stop_for_light or must_stop_congestion or must_yield:
                if is_forward:
                    stop_progress = 1.0 - stop_margin / L
                    if v.street_progress > stop_progress:
                        v.street_progress = stop_progress
                        v.speed = 0.0
                else:
                    stop_progress = stop_margin / L
                    if v.street_progress < stop_progress:
                        v.street_progress = stop_progress
                        v.speed = 0.0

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

            # --- Enter the box when the front passes the stop line ---
            if mv is not None and v.box_intersection_id != target_iid:
                new_dist_end = (
                    (1.0 - v.street_progress) if is_forward else v.street_progress
                ) * L
                if new_dist_end < stop_margin:
                    v.box_intersection_id = target_iid
                    v.box_movement = mv

            clamped_progress = max(0.0, min(1.0, v.street_progress))
            pos, heading = street.point_at_distance(clamped_progress * L)
            v.position = pos
            v.heading = heading if is_forward else (heading + 180) % 360

            v.distance_traveled += travel
            v.time_alive += dt
            if v.speed < 0.1:
                v.time_waiting += dt

            # --- Reached destination on final street ---
            if route and route.on_final_street:
                reached = (
                    v.street_progress >= route.destination_progress - 0.005 if is_forward
                    else v.street_progress <= route.destination_progress + 0.005
                )
                if reached and v.speed < 0.5:
                    self._record_trip(v)
                    self.city.remove_vehicle(v.id)
                    self.total_despawned += 1
                    continue

            # --- Reached end of street ---
            if (is_forward and v.street_progress >= 1.0) or (
                not is_forward and v.street_progress <= 0.0
            ):
                to_transfer.append(v)

        # --- Enforce no-overlap: push vehicles apart post-integration ---
        self._resolve_overlaps(lanes)

        for v in to_transfer:
            self._transfer_vehicle(v)

    def _resolve_overlaps(
        self, lane_vehicles: dict[tuple[str, int], list[Vehicle]]
    ) -> None:
        """
        After integration, ensure no two vehicles overlap.
        Walk from the front of the queue backward, pushing each vehicle
        so it sits at least 1m behind the rear of the one ahead.
        """
        gap_m = 1.0  # minimum bumper-to-bumper gap

        for (street_id, lane_idx), vehs in lane_vehicles.items():
            if len(vehs) < 2:
                continue
            street = self.city.get_street(street_id)
            if not street or street.length <= 0:
                continue

            # Vehicles removed this tick (arrived) must not push anyone.
            vehs = [x for x in vehs if x.id in self.city.vehicles]
            # vehs is already sorted: first element is closest to the END of the street
            for i in range(1, len(vehs)):
                ahead = vehs[i - 1]
                behind = vehs[i]

                if lane_idx == 0:  # forward
                    # ahead has higher progress
                    # Rear of ahead = ahead.progress - ahead.length / street.length
                    rear_ahead = ahead.street_progress - ahead.length / street.length
                    # Front of behind should be at most rear_ahead - gap/street.length
                    max_progress = rear_ahead - gap_m / street.length
                    if behind.street_progress > max_progress + 1e-9:
                        self.overlap_corrections += 1
                        behind.street_progress = max(0.0, max_progress)
                        behind.speed = min(behind.speed, ahead.speed)
                else:  # backward
                    rear_ahead = ahead.street_progress + ahead.length / street.length
                    min_progress = rear_ahead + gap_m / street.length
                    if behind.street_progress < min_progress - 1e-9:
                        self.overlap_corrections += 1
                        behind.street_progress = min(1.0, min_progress)
                        behind.speed = min(behind.speed, ahead.speed)

                # Update world position
                clamped = max(0.0, min(1.0, behind.street_progress))
                pos, heading = street.point_at_distance(clamped * street.length)
                behind.position = pos
                if lane_idx == 1:
                    heading = (heading + 180) % 360
                behind.heading = heading

    # ------------------------------------------------------------------
    # 4. Transfer & Despawn
    # ------------------------------------------------------------------

    def _transfer_vehicle(self, vehicle: Vehicle) -> None:
        street = self.city.get_street(vehicle.current_street_id)
        if not street:
            self.city.remove_vehicle(vehicle.id)
            self.total_despawned += 1
            return

        is_forward = vehicle.current_lane_index == 0
        arrived_at_id = (
            street.end_intersection_id if is_forward
            else street.start_intersection_id
        )
        # Meters driven past the end of this street during the last tick
        overshoot = max(
            0.0,
            ((vehicle.street_progress - 1.0) if is_forward else -vehicle.street_progress)
            * street.length,
        )

        # Advance route
        route: Route | None = vehicle.planned_route  # type: ignore[assignment]
        if route:
            if route.next_intersection_id == arrived_at_id:
                route.advance()

            if route.is_finished:
                # Route intersections done — enter destination street for final leg
                if (
                    route.destination_street_id
                    and not route.on_final_street
                ):
                    dest_street = self.city.get_street(route.destination_street_id)
                    if dest_street:
                        placed = self._place_on_street(
                            vehicle, dest_street, arrived_at_id, at_m=overshoot
                        )
                        if placed:
                            route.on_final_street = True
                            return
                        # Can't enter — wait
                        vehicle.speed = 0.0
                        vehicle.state = VehicleState.STOPPED
                        route.current_index = max(0, route.current_index - 1)
                        if is_forward:
                            vehicle.street_progress = 0.99
                        else:
                            vehicle.street_progress = 0.01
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
                if street_id:
                    next_street = self.city.get_street(street_id)
                    if next_street:
                        placed = self._place_on_street(
                            vehicle, next_street, arrived_at_id, at_m=overshoot
                        )
                        if not placed:
                            # Street is full — stay at end of current street, stopped
                            vehicle.speed = 0.0
                            vehicle.acceleration = 0.0
                            vehicle.state = VehicleState.STOPPED
                            # Undo the route advance so we retry next tick
                            route.current_index = max(0, route.current_index - 1)
                            # Clamp progress so we don't re-trigger transfer
                            if is_forward:
                                vehicle.street_progress = 0.99
                            else:
                                vehicle.street_progress = 0.01
                            return
                        return

        # Fallback: no route or route broken — despawn
        self.city.remove_vehicle(vehicle.id)
        self.total_despawned += 1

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
        if street.start_intersection_id == from_intersection_id:
            lane_idx = 0  # forward
        elif street.end_intersection_id == from_intersection_id:
            lane_idx = 1  # backward
        else:
            return False
        if street.length <= 0:
            return False

        min_gap_m = 1.0
        front = max(0.0, min(at_m, street.length))
        for other in self.city.vehicles.values():
            if other is vehicle or other.current_street_id != street.id:
                continue
            if other.current_lane_index != lane_idx:
                continue
            other_front = (
                other.street_progress if lane_idx == 0 else 1.0 - other.street_progress
            ) * street.length
            if other_front >= front:
                if other_front - other.length - front < min_gap_m:
                    return False  # would hit the one ahead
            else:
                # Don't cut in front of someone: leave the gap they want at
                # their speed (IDM desired gap) plus what they need to brake
                # comfortably to our standstill, like a car pulling out of a
                # driveway waits for a hole in the traffic.
                needed = (
                    other.driver.min_gap
                    + other.speed * other.driver.time_headway
                    + other.speed ** 2 / (2.0 * other.driver.comfortable_deceleration)
                )
                if front - vehicle.length - other_front < max(min_gap_m, needed):
                    return False

        entry_progress = front / street.length
        if lane_idx == 1:
            entry_progress = 1.0 - entry_progress

        vehicle.current_street_id = street.id
        vehicle.current_lane_index = lane_idx
        vehicle.street_progress = entry_progress
        # New street: new approach, new speed choice
        vehicle.yellow_decision = None
        vehicle.desired_speed_factor = (
            vehicle.driver.effective_speed_limit(1.0, self.rng)
        )

        is_forward = lane_idx == 0
        new_heading = (
            street.bearing_deg if is_forward
            else (street.bearing_deg + 180) % 360
        )

        # Safety net: the approach logic already slowed the vehicle to the
        # turn speed; never carry more than that through the corner.
        vehicle.speed = min(vehicle.speed, turn_speed(vehicle.heading, new_heading) + 1.0)

        vehicle.heading = new_heading

        # Update world position immediately so vehicle doesn't blink
        clamped = max(0.0, min(1.0, entry_progress))
        pos, _ = street.point_at_distance(clamped * street.length)
        vehicle.position = pos

        return True

    def _despawn_vehicles(self) -> None:
        to_remove: list[str] = []
        for v in self.city.vehicles.values():
            if v.time_alive > MAX_TRIP_S:
                to_remove.append(v.id)
            elif not self.city.bounds.contains(v.position):
                to_remove.append(v.id)

        self.aborted_trips += len(to_remove)
        if len(self._decel_cache) > 20 * max(1, len(self.city.vehicles)):
            alive = self.city.vehicles
            self._decel_cache = {k: x for k, x in self._decel_cache.items() if k[0] in alive}
        for vid in to_remove:
            self.city.remove_vehicle(vid)
            self.total_despawned += 1
