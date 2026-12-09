//! The simulation step: port of Simulator.tick without spawning (stage 4)
//! and without lane changes, motorcycles, kerb stops or distraction
//! (stage 3). Vehicles come in through `inject` / `inject_route` and
//! follow a fixed route (a list of dirs) to its end.
//!
//! Per tick, like Simulator.tick / _update_vehicles:
//!   1. controllers step;
//!   2. box occupancy (_box_occupancy): who is inside each intersection
//!      box, clearing those whose rear left it;
//!   3. every vehicle, in spawn order: leader, `decide` (signal, full
//!      exit, right of way, lane), acceleration, integration, entering the
//!      box, arriving; then the no-overlap safety net, lane by lane;
//!   4. arrivals leave; vehicles past the end of their street move to the
//!      next street of their route (_transfer_vehicle), in spawn order;
//!   5. timeouts and vehicles off the map are removed (_despawn_vehicles).
//!
//! Update order: spawn order, as Python (City.vehicles insertion order).
//! It matters: a queue's leader that just crossed into the exit street is
//! older than its follower, so the follower sees where it is *now* (an
//! update lane by lane lagged one tick there, +0.2 s of start-up lost time
//! at a saturated signal). Everything a vehicle reads from others (leader,
//! exit street, crossing approaches) is, as in Python, whatever state they
//! have at that moment of the tick.

use std::collections::{HashMap, HashSet};

use crate::follow::{acc_acceleration, safe_gap_behind, Follower, Obstacle};
use crate::network::Network;
use crate::rng::Rng;
use crate::signal::{Controller, Light};
use crate::vehicle::{Pool, StopCause, Vehicle, YellowDecision};

/// config.stop_margin: stop line distance when the lane ends at no node.
pub const DEFAULT_STOP_MARGIN: f64 = 1.5;
/// _resolve_overlaps: minimum bumper gap enforced after integration.
pub const OVERLAP_GAP_M: f64 = 0.2;
// simulator.py
pub const LOOKAHEAD_M: f64 = 80.0;
pub const COMMIT_FACTOR: f64 = 1.3;
pub const DRIVEWAY_SPEED: f64 = 4.0;
pub const MAX_TRIP_S: f64 = 300.0;
pub const TRIP_TIMEOUT_FACTOR: f64 = 6.0;
// right_of_way.py
pub const YIELD_LOOKAHEAD_M: f64 = 50.0;
pub const PRIORITY_HORIZON_M: f64 = 80.0;
pub const YIELD_DEADLOCK_S: f64 = 8.0;
pub const IMPATIENCE_S: f64 = 60.0;
pub const IMPATIENCE_MIN: f64 = 0.6;
/// _place_on_street: smallest gap to a vehicle ahead of the spot.
const PLACE_MIN_GAP_M: f64 = 1.0;

pub struct Sim {
    pub net: Network,
    pub controllers: Vec<Controller>,
    pub pool: Pool,
    /// Per lane: vehicle slots, the one closest to the lane's end first.
    pub lanes: Vec<Vec<u32>>,
    pub rng: Rng,
    pub time: f64,
    pub next_serial: u64,
    pub slot_of: HashMap<u64, u32>,
    /// Stage 3 switch: let a vehicle enter a lane that doesn't allow its
    /// next turn when no allowed one has room (Python does, then changes
    /// lanes). Off in stage 2, which has no lane changes: it waits instead.
    pub lane_fallback: bool,
    // counters
    pub exits: u64,    // vehicles without a route that reached the end of their street
    pub arrivals: u64, // routed vehicles that reached their destination
    pub aborted: u64,  // timed out or off the map (Simulator.aborted_trips)
    pub trip_time_sum: f64,
    pub box_conflicts: u64,
    pub overlap_corrections: u64,
    pub vehicle_steps: u64,
    pub box_log: Option<Vec<(f64, u32, u32)>>, // (time, node, movement) on entering a box
    /// (serial, slot) of the vehicles in spawn order: the update order
    order: Vec<(u64, u32)>,
    // scratch
    obstacles: Vec<Obstacle>,
    occ: Vec<Vec<(u32, u32)>>, // per node: (slot, movement) inside the box
    occ_nodes: Vec<u32>,
    in_box: Vec<u32>,
    conflict_pairs_seen: HashSet<(u64, u64)>,
    to_transfer: Vec<u32>,
    gone: Vec<u32>,
}

/// What holds a vehicle at its stop line this tick (Simulator.Decision),
/// plus the driver state `decide` updates.
struct Dec {
    light: bool,
    congestion: bool,
    yield_: bool,
    wrong_lane: bool,
    follow: Option<Obstacle>,
    yellow: YellowDecision,
    yellow_react_until: f64,
    yield_wait: f64,
    lane_stuck_s: f64,
    stop_cause: StopCause,
}

impl Dec {
    fn hold(&self) -> bool {
        self.light || self.congestion || self.yield_ || self.wrong_lane
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum YieldReason {
    Box,
    Priority,
}

/// Read-only view of the simulation while one vehicle decides.
struct View<'a> {
    net: &'a Network,
    controllers: &'a [Controller],
    pool: &'a [Vehicle],
    lanes: &'a [Vec<u32>],
    occ: &'a [Vec<(u32, u32)>],
    time: f64,
}

#[inline]
fn signed_turn(a: f64, b: f64) -> f64 {
    (b - a + 180.0).rem_euclid(360.0) - 180.0
}

/// car_following.turn_speed
#[inline]
pub fn turn_speed(from: f64, to: f64) -> f64 {
    let angle = signed_turn(from, to).abs();
    if angle < 20.0 { f64::INFINITY } else { (8.0 - 5.0 * angle / 180.0).max(3.0) }
}

/// Driver.critical_gap
#[inline]
fn critical_gap(turn: u8, gap_acceptance: f64) -> f64 {
    let base = match turn {
        1 => 4.5,
        2 => 5.5,
        3 => 6.0,
        _ => 5.0,
    };
    base * (0.75 + 0.5 * gap_acceptance)
}

#[inline]
fn light_of(controllers: &[Controller], ctrl: i32, grant: u64) -> Option<Light> {
    if ctrl >= 0 { Some(controllers[ctrl as usize].light(grant)) } else { None }
}

#[inline]
fn box_node(net: &Network, v: &Vehicle) -> i32 {
    if v.box_movement >= 0 { net.movements.node[v.box_movement as usize] as i32 } else { -1 }
}

#[inline]
fn sgb(v: &Vehicle) -> f64 {
    safe_gap_behind(v.speed, v.driver.min_gap, v.driver.time_headway, v.driver.comfortable_deceleration)
}

/// Turn made at the end of `route[j]` (-1: none, the route ends there).
fn turn_after(net: &Network, route: &[u32], j: usize) -> i32 {
    if j + 1 < route.len() {
        match net.mov_of.get(&(route[j], route[j + 1])) {
            Some(&m) => net.movements.turn[m as usize] as i32,
            None => -1,
        }
    } else {
        -1
    }
}

/// Route-derived facts for the current dir (Simulator._nav): the movement
/// at its end and the lanes of the next dir allowing the turn after it.
fn set_nav(net: &Network, v: &mut Vehicle) {
    let j = v.ri as usize;
    if j + 1 < v.route.len() {
        v.next_movement = net.mov_of.get(&(v.route[j], v.route[j + 1])).map_or(-1, |&m| m as i32);
        v.exit_cands = net.cands(v.route[j + 1] as usize, turn_after(net, &v.route, j + 1));
    } else {
        v.next_movement = -1;
        v.exit_cands = 0;
    }
}

/// Simulator._decide_yellow: true = go through.
fn decide_yellow(v: &Vehicle, dist_to_line: f64, rng: &mut Rng) -> bool {
    if dist_to_line <= 0.0 {
        return true;
    }
    if v.speed < 0.5 {
        return false;
    }
    let usable = dist_to_line - v.speed * v.driver.yellow_reaction;
    if usable <= 0.0 {
        return true;
    }
    let needed = v.speed * v.speed / (2.0 * usable);
    if needed <= v.driver.comfortable_deceleration {
        return false;
    }
    if needed > v.max_decel {
        return true;
    }
    rng.random() < v.driver.yellow_light_behavior
}

impl<'a> View<'a> {
    /// Simulator._rearmost_on_entry: of the candidate lanes of `to_dir`,
    /// the one with most room: (rear of its last vehicle, speed, acc).
    /// None if one of them is empty (or there is none).
    fn rearmost_on_entry(&self, to_dir: usize, cands: u64) -> Option<(f64, f64, f64)> {
        let net = self.net;
        let first = net.dirs.lane_first[to_dir] as usize;
        let n = net.dirs.lanes[to_dir] as usize;
        let mut best: Option<(f64, f64, f64)> = None;
        for i in 0..n {
            if cands & (1 << i) == 0 {
                continue;
            }
            let last = self.lanes[first + i].last()?;
            let o = &self.pool[*last as usize];
            let cand = (o.pos - o.length, o.speed, o.acc);
            if best.map_or(true, |b| cand.0 > b.0) {
                best = Some(cand);
            }
        }
        best
    }

    /// RightOfWay._other_has_priority: does `other` go before `me`?
    fn other_has_priority(&self, me: usize, my_light: Option<Light>, other: usize) -> bool {
        let m = &self.net.movements;
        let node = m.node[me] as usize;
        let signalised = my_light.is_some();
        let prio = self.net.priority_streets(node);
        if !signalised && !prio.is_empty() {
            let mine = prio.contains(&m.from_street[me]);
            let theirs = prio.contains(&m.from_street[other]);
            if mine != theirs {
                return theirs;
            }
        }
        let my_left = m.turn[me] >= 2;
        let their_left = m.turn[other] >= 2;
        let d = signed_turn(m.in_heading[me], m.in_heading[other]);
        if (d.abs() > 135.0 || signalised) && my_left != their_left {
            return my_left;
        }
        (45.0..=135.0).contains(&d)
    }

    /// Simulator._can_stop_comfortably: can `f` still stop at its line at `node`?
    fn can_stop_comfortably(&self, f: usize, node: usize) -> bool {
        let f = &self.pool[f];
        let l = self.net.lane_length(f.lane as usize);
        let dist = l - f.pos - self.net.nodes.stop_line[node];
        if dist <= 0.5 {
            return false;
        }
        let usable = dist - f.speed * f.driver.reaction_time * 0.5;
        usable > 0.0 && f.speed * f.speed / (2.0 * usable) <= f.driver.comfortable_deceleration
    }

    /// RightOfWay._must_yield: why vehicle `i` making `mv` must wait at its
    /// line: the box is busy, or a priority vehicle arrives within its gap.
    fn must_yield(&self, i: usize, mv: usize, my_light: Option<Light>) -> Option<(YieldReason, Option<usize>)> {
        let net = self.net;
        let m = &net.movements;
        let v = &self.pool[i];
        let node = m.node[mv] as usize;
        // 1. someone inside the box on a crossing path (or merging into a
        //    single-lane exit)
        let single_exit = net.dirs.lanes[m.to_dir[mv] as usize] < 2;
        for &(o, om) in &self.occ[node] {
            if o as usize == i || !net.conflict(mv, om as usize) {
                continue;
            }
            if m.to_street[om as usize] != m.to_street[mv] || single_exit {
                return Some((YieldReason::Box, None));
            }
        }
        let deadlock = v.yield_wait > YIELD_DEADLOCK_S;
        // 2. approaching vehicles with right of way, within our gap
        let t_c = critical_gap(m.turn[mv], v.driver.gap_acceptance)
            * IMPATIENCE_MIN.max(1.0 - v.yield_wait / IMPATIENCE_S);
        let box_half = net.nodes.stop_line[node];
        for &d in net.in_dirs(node) {
            let d = d as usize;
            if net.dirs.street[d] == m.from_street[mv] {
                continue;
            }
            let first = net.dirs.lane_first[d] as usize;
            let l_len = net.dir_length(d);
            for lane in first..first + net.dirs.lanes[d] as usize {
                // first vehicle of that lane not yet inside this box
                let Some(&fs) = self.lanes[lane]
                    .iter()
                    .find(|&&s| box_node(net, &self.pool[s as usize]) != node as i32)
                else {
                    continue;
                };
                let fs = fs as usize;
                let f = &self.pool[fs];
                let f_dist = l_len - f.pos - box_half;
                if f_dist > PRIORITY_HORIZON_M {
                    continue;
                }
                if f.next_movement < 0 {
                    continue;
                }
                let fm = f.next_movement as usize;
                if !net.conflict(mv, fm) {
                    continue;
                }
                let f_light = light_of(self.controllers, m.ctrl[fm], m.grant[fm]);
                if f_light == Some(Light::Red) && f.yellow != YellowDecision::Go {
                    continue; // they have to stop: no threat
                }
                if f_light == Some(Light::Yellow) && f.yellow == YellowDecision::Stop {
                    continue;
                }
                if f.speed < 0.5 {
                    if matches!(f.stop_cause, StopCause::Light | StopCause::Congestion | StopCause::Lane) {
                        continue; // held at its line
                    }
                    if deadlock
                        && !(f.yield_wait > YIELD_DEADLOCK_S
                            && (f.yield_wait > v.yield_wait
                                || (f.yield_wait == v.yield_wait && v.serial > f.serial)))
                    {
                        continue; // breaking a deadlock
                    }
                }
                if !self.other_has_priority(mv, my_light, fm) {
                    continue;
                }
                let t_arrive = if f.speed >= 1.0 {
                    f_dist.max(0.0) / f.speed
                } else {
                    let a = (f.max_acceleration * f.driver.acceleration_usage).max(0.5);
                    f.startup_timer + (2.0 * f_dist.max(0.5) / a).sqrt()
                };
                if t_arrive < t_c {
                    return Some((YieldReason::Priority, Some(fs)));
                }
            }
        }
        None
    }

    /// Simulator._decide: what holds vehicle `i` (on `lane`, dir `dir`,
    /// heading to node `target`) at its stop line, if anything.
    #[allow(clippy::too_many_arguments)]
    fn decide(&self, rng: &mut Rng, i: usize, lane: usize, target: i32, dist_to_end: f64,
              dtl: f64, dt: f64) -> Dec {
        let net = self.net;
        let v = &self.pool[i];
        let dir = net.lanes.dir[lane] as usize;
        let s0 = v.driver.min_gap;
        let b = v.driver.comfortable_deceleration;
        let mv = v.next_movement;

        // --- 2. signal at the stop line ---
        let light = if mv >= 0 {
            let m = mv as usize;
            light_of(self.controllers, net.movements.ctrl[m], net.movements.grant[m])
        } else {
            light_of(self.controllers, net.dirs.ctrl[dir], net.dirs.grant[dir])
        };
        let mut yellow = v.yellow;
        let mut react_until = v.yellow_react_until;
        let mut must_light = false;
        match light {
            Some(Light::Red) => {
                if yellow != YellowDecision::Go && dtl > -0.1 {
                    must_light = true;
                }
            }
            Some(Light::Yellow) => {
                if yellow == YellowDecision::Undecided {
                    let go = decide_yellow(v, dtl, rng);
                    yellow = if go { YellowDecision::Go } else { YellowDecision::Stop };
                    if !go && v.speed > 0.5 {
                        react_until = self.time + v.driver.yellow_reaction;
                    }
                }
                must_light = yellow == YellowDecision::Stop && dtl > -0.1 && self.time >= react_until;
            }
            _ => yellow = YellowDecision::Undecided,
        }

        // --- 3. exit street blocked: don't enter the intersection ---
        let mut congestion = false;
        let mut follow = None;
        if mv >= 0 && !must_light && dtl > -0.1 {
            let to_dir = net.movements.to_dir[mv as usize] as usize;
            if let Some((room, rs, ra)) = self.rearmost_on_entry(to_dir, v.exit_cands) {
                if dist_to_end + room < LOOKAHEAD_M {
                    let final_room = room + rs * rs / (2.0 * (-ra).max(2.0));
                    let exit_box = net.nodes.stop_line[target as usize];
                    let needed = v.speed * v.speed / (2.0 * dtl.max(0.1));
                    if final_room < v.length + s0 + exit_box
                        && !(needed > COMMIT_FACTOR * b && final_room >= v.length + s0)
                    {
                        congestion = true;
                    } else {
                        follow = Some(Obstacle { gap: dist_to_end + room, speed: rs, acc: ra });
                    }
                }
            }
        }

        // --- 3b. right of way in the intersection box ---
        let in_box_here = box_node(net, v) == target;
        let mut must_yield = false;
        let mut yield_wait = v.yield_wait;
        if mv >= 0 && !in_box_here {
            let mut reason = None;
            let mut threat = None;
            if !must_light && -0.1 < dtl && dtl < YIELD_LOOKAHEAD_M {
                if let Some((r, t)) = self.must_yield(i, mv as usize, light) {
                    reason = Some(r);
                    threat = t;
                }
            }
            if let Some(r) = reason {
                let needed = v.speed * v.speed / (2.0 * dtl.max(0.1));
                must_yield = match r {
                    YieldReason::Box => v.speed < 6.0 || needed <= v.max_decel,
                    YieldReason::Priority => {
                        v.speed < 1.0
                            || needed <= COMMIT_FACTOR * b
                            || !threat.is_some_and(|f| self.can_stop_comfortably(f, target as usize))
                    }
                };
            }
            if must_yield && reason == Some(YieldReason::Priority) && v.speed < 0.5 {
                yield_wait += dt;
            } else if !must_yield {
                yield_wait = 0.0;
            }
        }

        // --- 3c. lane that doesn't allow the turn: stop at the line ---
        let wrong_lane = mv >= 0
            && !in_box_here
            && dtl > -0.1
            && net.lanes.turn_mask[lane] & (1 << net.movements.turn[mv as usize]) == 0;
        let lane_stuck_s = if wrong_lane && v.speed < 0.5 && dtl < 5.0 { v.lane_stuck_s + dt } else { 0.0 };

        let stop_cause = if must_light {
            StopCause::Light
        } else if congestion {
            StopCause::Congestion
        } else if must_yield {
            StopCause::Yield
        } else if wrong_lane {
            StopCause::Lane
        } else {
            StopCause::None
        };
        Dec {
            light: must_light,
            congestion,
            yield_: must_yield,
            wrong_lane,
            follow,
            yellow,
            yellow_react_until: react_until,
            yield_wait,
            lane_stuck_s,
            stop_cause,
        }
    }
}

impl Sim {
    pub fn new(net: Network, controllers: Vec<Controller>, seed: u64, time: f64) -> Sim {
        let n = net.n_lanes();
        let n_nodes = net.nodes.x.len();
        Sim {
            net,
            controllers,
            pool: Pool::default(),
            lanes: vec![Vec::new(); n],
            rng: Rng::new(seed),
            time,
            next_serial: 0,
            slot_of: HashMap::new(),
            lane_fallback: false,
            exits: 0,
            arrivals: 0,
            aborted: 0,
            trip_time_sum: 0.0,
            box_conflicts: 0,
            overlap_corrections: 0,
            vehicle_steps: 0,
            box_log: None,
            order: Vec::new(),
            obstacles: Vec::with_capacity(8),
            occ: vec![Vec::new(); n_nodes],
            occ_nodes: Vec::new(),
            in_box: Vec::new(),
            conflict_pairs_seen: HashSet::new(),
            to_transfer: Vec::new(),
            gone: Vec::new(),
        }
    }

    fn insert_in_lane(&mut self, slot: u32, lane: usize) {
        let pos = self.pool.v[slot as usize].pos;
        let v = &self.pool.v;
        let at = self.lanes[lane].partition_point(|&o| v[o as usize].pos >= pos);
        self.lanes[lane].insert(at, slot);
    }

    fn admit(&mut self, mut veh: Vehicle, lane: usize, pos: f64, speed: f64) -> u64 {
        let street = self.net.lanes.street[lane] as usize;
        veh.lane = lane as u32;
        veh.pos = pos;
        veh.speed = speed.max(0.0);
        veh.max_decel = veh.physical_decel(self.net.weather_mu, self.net.streets.friction_mult[street]);
        veh.serial = self.next_serial;
        veh.street_entered_at = self.time;
        self.next_serial += 1;
        let serial = veh.serial;
        let slot = self.pool.insert(veh);
        self.insert_in_lane(slot, lane);
        self.slot_of.insert(serial, slot);
        self.order.push((serial, slot));
        serial
    }

    /// Put `veh` on `lane` at `pos` (front bumper, m from the lane entry),
    /// without a route: it leaves the network at the end of its street.
    pub fn inject(&mut self, mut veh: Vehicle, lane: usize, pos: f64, speed: f64) -> Result<u64, String> {
        if lane >= self.lanes.len() {
            return Err(format!("lane {lane} out of range"));
        }
        veh.route = vec![self.net.lanes.dir[lane]];
        veh.ri = 0;
        veh.has_route = false;
        set_nav(&self.net, &mut veh);
        veh.requested_at = self.time;
        Ok(self.admit(veh, lane, pos, speed))
    }

    /// Street list (the vehicle's street first, driven `forward` or not)
    /// → dirs, checking that each street leaves the node the previous one
    /// ends at and has lanes that way.
    pub fn route_dirs(&self, streets: &[u32], forward: bool) -> Result<Vec<u32>, String> {
        let net = &self.net;
        let ns = net.streets.length.len();
        let Some(&s0) = streets.first() else { return Err("empty route".into()) };
        if s0 as usize >= ns {
            return Err(format!("street {s0} out of range"));
        }
        let mut dirs = vec![2 * s0 + if forward { 0 } else { 1 }];
        for &s in &streets[1..] {
            if s as usize >= ns {
                return Err(format!("street {s} out of range"));
            }
            let node = net.dirs.exit_node[*dirs.last().unwrap() as usize];
            let d = net
                .dir_from(s as usize, node)
                .ok_or_else(|| format!("street {s} does not leave node {node}"))?;
            if !net.mov_of.contains_key(&(*dirs.last().unwrap(), d)) {
                return Err(format!("no movement onto street {s} at node {node}"));
            }
            dirs.push(d);
        }
        if net.dirs.lanes[dirs[0] as usize] == 0 {
            return Err(format!("street {s0} has no lanes that way"));
        }
        Ok(dirs)
    }

    /// Simulator._finish_spawn with a fixed route: `veh` enters at `pos`
    /// on route[0] unless someone is about to turn into that spot
    /// (_incoming_too_close) or there is no room (_place_on_street).
    /// Ok(None) = blocked, retry later.
    #[allow(clippy::too_many_arguments)]
    pub fn inject_route(&mut self, mut veh: Vehicle, route: Vec<u32>, pos: f64, speed: f64,
                        dest_progress: Option<f64>, keep_speed_factor: bool,
                        requested_at: Option<f64>) -> Result<Option<u64>, String> {
        let d0 = route[0] as usize;
        let entry = self.net.dirs.entry_node[d0];
        if entry >= 0 && self.incoming_too_close(d0, entry as usize, pos, veh.length) {
            return Ok(None);
        }
        let cands = self.net.cands(d0, turn_after(&self.net, &route, 0));
        let Some((lane, front)) = self.find_spot(None, veh.length, cands, d0, pos) else {
            return Ok(None);
        };
        if let Some(p) = dest_progress {
            let dl = *route.last().unwrap() as usize;
            let fwd = self.net.dirs.forward[dl];
            veh.dest_pos = (if fwd { p } else { 1.0 - p }) * self.net.dir_length(dl);
        }
        veh.route = route;
        veh.ri = 0;
        veh.has_route = true;
        set_nav(&self.net, &mut veh);
        veh.yellow = YellowDecision::Undecided;
        if !keep_speed_factor {
            veh.desired_speed_factor =
                if self.rng.random() < veh.driver.speed_compliance { 1.0 } else { veh.driver.speed_excess_factor };
        }
        veh.requested_at = requested_at.unwrap_or(self.time);
        Ok(Some(self.admit(veh, lane, front, speed)))
    }

    /// Simulator._incoming_too_close: would a vehicle placed at `at_m` on
    /// dir `d` (lanes starting at `entry`) appear right in front of one
    /// about to turn into that street through `entry`?
    fn incoming_too_close(&self, d: usize, entry: usize, at_m: f64, length: f64) -> bool {
        let net = &self.net;
        let street = net.dirs.street[d];
        for &din in net.in_dirs(entry) {
            let din = din as usize;
            let l_len = net.dir_length(din);
            let first = net.dirs.lane_first[din] as usize;
            for lane in first..first + net.dirs.lanes[din] as usize {
                for &o in &self.lanes[lane] {
                    let o = &self.pool.v[o as usize];
                    let to_node = l_len - o.pos;
                    if to_node > LOOKAHEAD_M {
                        continue;
                    }
                    if o.next_movement < 0 || net.movements.to_street[o.next_movement as usize] != street {
                        continue;
                    }
                    if to_node + at_m - length < sgb(o).max(1.0) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Room ahead of a vehicle of `length` placed with its front at `front`
    /// on `lane` (None: the spot is not free). _place_on_street, per lane.
    fn room_in_lane(&self, lane: usize, front: f64, length: f64, exclude: Option<u32>) -> Option<f64> {
        let mut room = f64::INFINITY;
        for &o in &self.lanes[lane] {
            if Some(o) == exclude {
                continue;
            }
            let o = &self.pool.v[o as usize];
            if o.pos >= front {
                let gap = o.pos - o.length - front;
                if gap < PLACE_MIN_GAP_M {
                    return None;
                }
                room = room.min(gap);
            } else if front - length - o.pos < sgb(o).max(PLACE_MIN_GAP_M) {
                // don't cut in front of someone
                return None;
            }
        }
        Some(room)
    }

    /// Simulator._place_on_street's choice: among the lanes of dir `d` in
    /// `cands` that have room, the one with most room ahead (ties: the
    /// kerb-most). Returns (global lane, front position).
    fn find_spot(&self, exclude: Option<u32>, length: f64, cands: u64, d: usize, at_m: f64) -> Option<(usize, f64)> {
        let net = &self.net;
        let l_len = net.dir_length(d);
        if l_len <= 0.0 {
            return None;
        }
        let front = at_m.clamp(0.0, l_len);
        let first = net.dirs.lane_first[d] as usize;
        let n = net.dirs.lanes[d] as usize;
        let best = |mask: u64| {
            let mut best: Option<(f64, usize)> = None;
            for i in 0..n {
                if mask & (1 << i) == 0 {
                    continue;
                }
                if let Some(r) = self.room_in_lane(first + i, front, length, exclude) {
                    if best.map_or(true, |(br, _)| r >= br) {
                        best = Some((r, i));
                    }
                }
            }
            best.map(|(_, i)| first + i)
        };
        let mut lane = best(cands);
        if lane.is_none() && self.lane_fallback {
            lane = best(net.cands(d, -1));
        }
        lane.map(|l| (l, front))
    }

    pub fn step(&mut self, seconds: f64) {
        let dt = self.net.dt;
        let n = ((seconds / dt).round() as i64).max(1);
        for _ in 0..n {
            self.tick(dt);
        }
    }

    pub fn tick(&mut self, dt: f64) {
        self.time += dt;
        for c in self.controllers.iter_mut() {
            c.step(dt);
        }
        self.box_occupancy();
        // each vehicle's place in its lane (leader = the one before it)
        for list in &self.lanes {
            for (k, &sl) in list.iter().enumerate() {
                self.pool.v[sl as usize].lane_k = k as u32;
            }
        }
        // Python's order: spawn order, so a leader that just crossed into
        // the next street is usually updated before its old follower
        let pool = &self.pool.v;
        self.order.retain(|&(serial, sl)| {
            let v = &pool[sl as usize];
            v.alive && v.serial == serial
        });
        let order = std::mem::take(&mut self.order);
        for &(_, sl) in &order {
            self.update_vehicle(sl as usize, dt);
        }
        self.order = order;
        self.resolve_overlaps();
        // arrivals leave
        let gone = std::mem::take(&mut self.gone);
        for &s in &gone {
            let v = &self.pool.v[s as usize];
            self.arrivals += 1;
            self.trip_time_sum += v.time_alive;
            self.remove(s);
        }
        self.gone = gone;
        self.gone.clear();
        // street ends, in spawn order (Python: vehicle dict order)
        let mut tt = std::mem::take(&mut self.to_transfer);
        let pool = &self.pool.v;
        tt.sort_unstable_by_key(|&s| pool[s as usize].serial);
        for &s in &tt {
            self.transfer(s);
        }
        tt.clear();
        self.to_transfer = tt;
        self.despawn();
    }

    /// Take a vehicle out of the simulation.
    fn remove(&mut self, s: u32) {
        let v = &mut self.pool.v[s as usize];
        v.box_movement = -1;
        let (lane, serial) = (v.lane as usize, v.serial);
        if let Some(k) = self.lanes[lane].iter().position(|&o| o == s) {
            self.lanes[lane].remove(k);
        }
        self.slot_of.remove(&serial);
        self.pool.remove(s);
    }

    /// RightOfWay._box_occupancy, plus its validation counter.
    fn box_occupancy(&mut self) {
        for &n in &self.occ_nodes {
            self.occ[n as usize].clear();
        }
        self.occ_nodes.clear();
        self.in_box.sort_unstable();
        self.in_box.dedup();
        let net = &self.net;
        let m = &net.movements;
        let mut in_box = std::mem::take(&mut self.in_box);
        in_box.retain(|&s| {
            let v = &mut self.pool.v[s as usize];
            if !v.alive || v.box_movement < 0 {
                return false;
            }
            let mv = v.box_movement as usize;
            let node = m.node[mv] as usize;
            let street = net.lanes.street[v.lane as usize];
            if street == m.to_street[mv] {
                // on the exit street: out once the rear clears the box edge
                if v.pos - v.length > net.nodes.stop_line[node] {
                    v.box_movement = -1;
                    return false;
                }
            } else if street != m.from_street[mv] {
                v.box_movement = -1;
                return false;
            }
            if self.occ[node].is_empty() {
                self.occ_nodes.push(node as u32);
            }
            self.occ[node].push((s, mv as u32));
            true
        });
        self.in_box = in_box;
        // validation: two vehicles in the same box on crossing paths
        for &n in &self.occ_nodes {
            let items = &self.occ[n as usize];
            for a in 0..items.len() {
                for b in a + 1..items.len() {
                    let ((va, ma), (vb, mb)) = (items[a], items[b]);
                    if m.to_street[ma as usize] != m.to_street[mb as usize] && net.conflict(ma as usize, mb as usize) {
                        let (sa, sb) = (self.pool.v[va as usize].serial, self.pool.v[vb as usize].serial);
                        if self.conflict_pairs_seen.insert((sa.min(sb), sa.max(sb))) {
                            self.box_conflicts += 1;
                        }
                    }
                }
            }
        }
        if self.conflict_pairs_seen.len() > 10_000 {
            self.conflict_pairs_seen.clear();
        }
    }

    fn update_vehicle(&mut self, i: usize, dt: f64) {
        let Sim {
            net, controllers, pool, lanes, rng, time, occ, obstacles, to_transfer, gone, in_box,
            box_log, vehicle_steps, ..
        } = self;
        let net: &Network = net;
        let lanes: &Vec<Vec<u32>> = lanes;
        let time = *time;
        let lane = pool.v[i].lane as usize;
        let k = pool.v[i].lane_k as usize;
        let street = net.lanes.street[lane] as usize;
        let forward = net.lanes.forward[lane];
        let l_len = net.streets.length[street];
        if l_len <= 0.0 {
            return;
        }
        *vehicle_steps += 1;
        let target = net.dirs.exit_node[net.lanes.dir[lane] as usize];
        let stop_margin = net.stop_margin(lane, DEFAULT_STOP_MARGIN);
        let vmax = net.streets.vmax[street];
        let list = &lanes[lane];
        {
            let dist_to_end = l_len - pool.v[i].pos;
            let dtl = dist_to_end - stop_margin;
            // --- 1. leader in the same lane (its state as of now) ---
            obstacles.clear();
            if k > 0 {
                let a = &pool.v[list[k - 1] as usize];
                obstacles.push(Obstacle { gap: a.pos - a.length - pool.v[i].pos, speed: a.speed, acc: a.acc });
            }
            // --- 2–3. signal, full exit, right of way, lane ---
            let dec = View { net, controllers, pool: &pool.v, lanes, occ, time }
                .decide(rng, i, lane, target, dist_to_end, dtl, dt);

            let v = &mut pool.v[i];
            v.yellow = dec.yellow;
            v.yellow_react_until = dec.yellow_react_until;
            v.yield_wait = dec.yield_wait;
            v.lane_stuck_s = dec.lane_stuck_s;
            v.stop_cause = dec.stop_cause;
            let s0 = v.driver.min_gap;
            let b = v.driver.comfortable_deceleration;
            let v0 = (vmax * v.desired_speed_factor).min(v.max_speed);
            if let Some(f) = dec.follow {
                obstacles.push(f);
            }
            let hold = dec.hold();
            if hold {
                // virtual stopped vehicle whose rest gap s0 ends at the line
                obstacles.push(Obstacle { gap: dtl + s0, speed: 0.0, acc: 0.0 });
            }
            // --- 4. destination point on the last street of the route ---
            let last = v.ri as usize + 1 >= v.route.len();
            let dest_pos = if last && !v.dest_pos.is_nan() { Some(v.dest_pos) } else { None };

            // --- acceleration ---
            let f = Follower {
                speed: v.speed,
                max_acceleration: v.max_acceleration,
                acceleration_usage: v.driver.acceleration_usage,
                b,
                s0,
                t: v.driver.time_headway,
            };
            let mut acc = acc_acceleration(&f, v0, obstacles);
            // slow down to take the corner at turn speed (never below 3 m/s)
            let mv = v.next_movement;
            if mv >= 0 && v.speed > 3.0 && dist_to_end > 0.1 {
                let heading = net.pose(street, forward, v.pos).2;
                let v_turn = turn_speed(heading, net.movements.out_heading[mv as usize]);
                if v.speed > v_turn {
                    let needed = (v_turn * v_turn - v.speed * v.speed) / (2.0 * dist_to_end);
                    if needed <= -0.5 * b {
                        acc = acc.min(needed);
                    }
                }
            }
            // held at the line: track the deceleration that stops exactly there
            if hold && dtl > 0.05 && v.speed > 0.1 {
                let needed = v.speed * v.speed / (2.0 * dtl);
                if needed >= 0.5 * b {
                    acc = acc.min(-needed);
                }
            }
            // same for turning off into the destination driveway
            if let Some(dp) = dest_pos {
                let dist = dp - v.pos;
                if v.speed > DRIVEWAY_SPEED && dist > 0.1 {
                    let needed = (DRIVEWAY_SPEED * DRIVEWAY_SPEED - v.speed * v.speed) / (2.0 * dist);
                    if needed <= -0.5 * b {
                        acc = acc.min(needed.max(-b));
                    }
                }
            }
            acc = acc.max(-v.max_decel);

            // start-up lost time (distraction: stage 3)
            if v.speed < 0.1 {
                if acc <= 0.0 {
                    v.startup_timer = v.driver.startup_delay + v.distract_extra;
                } else if v.startup_timer > 0.0 {
                    v.startup_timer -= dt;
                    acc = 0.0;
                }
            }

            // --- integrate (ballistic, never reversing) ---
            let travel;
            if v.speed + acc * dt < 0.0 {
                travel = if acc < 0.0 { v.speed * v.speed / (-2.0 * acc) } else { 0.0 };
                v.speed = 0.0;
            } else {
                travel = v.speed * dt + 0.5 * acc * dt * dt;
                v.speed += acc * dt;
            }
            v.acc = acc;
            v.pos += travel;
            if hold && v.pos > l_len - stop_margin {
                v.pos = l_len - stop_margin;
                v.speed = 0.0;
            }
            // --- enter the box when the front passes the stop line ---
            if mv >= 0 && box_node(net, v) != target && l_len - v.pos < stop_margin {
                v.box_movement = mv;
                in_box.push(i as u32);
                if let Some(log) = box_log.as_mut() {
                    log.push((time, target as u32, mv as u32));
                }
            }
            v.distance += travel;
            v.time_alive += dt;
            if v.speed < 0.1 {
                v.time_waiting += dt;
            }
            if let Some(dp) = dest_pos {
                if v.pos >= dp {
                    v.gone = true;
                    gone.push(i as u32);
                    return;
                }
            }
            if v.pos >= l_len {
                to_transfer.push(i as u32);
            }
        }
    }

    /// Simulator._resolve_overlaps: walk each lane from its front and push
    /// back anyone closer than OVERLAP_GAP_M to the vehicle ahead.
    fn resolve_overlaps(&mut self) {
        let pool = &mut self.pool.v;
        for list in &self.lanes {
            let mut ahead: Option<usize> = None;
            for &s in list {
                let s = s as usize;
                if pool[s].gone {
                    continue;
                }
                if let Some(a) = ahead {
                    let (ap, al, asp) = {
                        let a = &pool[a];
                        (a.pos, a.length, a.speed)
                    };
                    let bv = &mut pool[s];
                    let max_pos = ap - al - OVERLAP_GAP_M;
                    if bv.pos > max_pos + 1e-9 {
                        self.overlap_corrections += 1;
                        bv.pos = max_pos.max(0.0);
                        bv.speed = bv.speed.min(asp);
                    }
                }
                ahead = Some(s);
            }
        }
    }

    /// Simulator._transfer_vehicle: at the end of its street, the vehicle
    /// moves onto the next street of its route, or its trip ends.
    fn transfer(&mut self, s: u32) {
        let v = &self.pool.v[s as usize];
        if !v.alive {
            return;
        }
        let lane = v.lane as usize;
        let street = self.net.lanes.street[lane] as usize;
        let l_len = self.net.streets.length[street];
        let j = v.ri as usize;
        if j + 1 >= v.route.len() {
            // route done (border exit, or the end of the destination
            // street), or no route at all: leave
            if v.has_route {
                self.arrivals += 1;
                self.trip_time_sum += v.time_alive;
            } else {
                self.exits += 1;
            }
            self.remove(s);
            return;
        }
        let next = v.route[j + 1] as usize;
        let overshoot = (v.pos - l_len).max(0.0);
        let cands = self.net.cands(next, turn_after(&self.net, &v.route, j + 1));
        match self.find_spot(Some(s), v.length, cands, next, overshoot) {
            Some((new_lane, front)) => self.move_to(s, new_lane, front),
            None => {
                // can't enter: wait just before the end, stopped, retry next tick
                let v = &mut self.pool.v[s as usize];
                v.speed = 0.0;
                v.acc = 0.0;
                v.pos = l_len - 0.5;
            }
        }
    }

    /// The rest of _place_on_street (+ _entered_street): vehicle `s` moves
    /// to the next dir of its route, on `lane` at `front`.
    fn move_to(&mut self, s: u32, lane: usize, front: f64) {
        let old_lane = self.pool.v[s as usize].lane as usize;
        let old_street = self.net.lanes.street[old_lane] as usize;
        let old_heading = self.net.pose(old_street, self.net.lanes.forward[old_lane], self.pool.v[s as usize].pos).2;
        if let Some(k) = self.lanes[old_lane].iter().position(|&o| o == s) {
            self.lanes[old_lane].remove(k);
        }
        let street = self.net.lanes.street[lane] as usize;
        let new_heading = self.net.pose(street, self.net.lanes.forward[lane], front).2;
        let (sc, sx) = {
            let d = &self.pool.v[s as usize].driver;
            (d.speed_compliance, d.speed_excess_factor)
        };
        let dsf = if self.rng.random() < sc { 1.0 } else { sx };
        let net = &self.net;
        let v = &mut self.pool.v[s as usize];
        v.ri += 1;
        v.lane = lane as u32;
        v.pos = front;
        v.yellow = YellowDecision::Undecided;
        v.desired_speed_factor = dsf;
        v.speed = v.speed.min(turn_speed(old_heading, new_heading) + 1.0);
        v.max_decel = v.physical_decel(net.weather_mu, net.streets.friction_mult[street]);
        v.street_entered_at = self.time;
        set_nav(net, v);
        self.insert_in_lane(s, lane);
    }

    /// Simulator._despawn_vehicles: trips far over their ideal time, and
    /// vehicles off the map, are aborted.
    fn despawn(&mut self) {
        let net = &self.net;
        let [x_lo, y_lo, x_hi, y_hi] = net.bounds;
        let mut out = Vec::new();
        for (s, v) in self.pool.v.iter().enumerate() {
            if !v.alive {
                continue;
            }
            if v.time_alive > MAX_TRIP_S {
                if v.time_alive > TRIP_TIMEOUT_FACTOR * v.optimal_time + MAX_TRIP_S / 2.5 {
                    out.push(s as u32);
                }
            } else {
                let street = net.lanes.street[v.lane as usize] as usize;
                if !net.geom.inside[street] {
                    let (x, y, _) = net.pose(street, net.lanes.forward[v.lane as usize], v.pos);
                    if !(x_lo <= x && x <= x_hi && y_lo <= y && y <= y_hi) {
                        out.push(s as u32);
                    }
                }
            }
        }
        self.aborted += out.len() as u64;
        for s in out {
            self.remove(s);
        }
    }

    /// Smallest bumper-to-bumper gap in any lane (inf if none).
    pub fn min_gap(&self) -> f64 {
        let mut m = f64::INFINITY;
        for list in &self.lanes {
            for w in list.windows(2) {
                let (a, b) = (&self.pool.v[w[0] as usize], &self.pool.v[w[1] as usize]);
                m = m.min(a.pos - a.length - b.pos);
            }
        }
        m
    }

    /// Vehicles inside each box right now on crossing paths (pairs), for tests.
    pub fn box_conflicts_now(&self) -> u64 {
        let m = &self.net.movements;
        let mut by_node: HashMap<u32, Vec<u32>> = HashMap::new();
        for v in self.pool.v.iter().filter(|v| v.alive && v.box_movement >= 0) {
            let mv = v.box_movement as usize;
            by_node.entry(m.node[mv]).or_default().push(mv as u32);
        }
        let mut n = 0;
        for items in by_node.values() {
            for a in 0..items.len() {
                for b in a + 1..items.len() {
                    let (ma, mb) = (items[a] as usize, items[b] as usize);
                    if m.to_street[ma] != m.to_street[mb] && self.net.conflict(ma, mb) {
                        n += 1;
                    }
                }
            }
        }
        n
    }
}
