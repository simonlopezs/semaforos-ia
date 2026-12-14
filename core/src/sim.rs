//! The simulation step: port of Simulator.tick. Vehicles come in from the
//! demand model (spawn.rs, when the export has a "demand" group) or
//! through `inject` / `inject_route`, and follow a route (a list of dirs)
//! that navigators and erratic drivers may change at each street they
//! enter (router.rs), to its end.
//!
//! Per tick, like Simulator.tick / _update_vehicles:
//!   1. controllers step; arrivals and entry queues (_spawn_vehicles);
//!   2. box occupancy (_box_occupancy): who is inside each intersection
//!      box, clearing those whose rear left it;
//!   3. lanes sorted by position (Simulator._lanes: filtering motorcycles
//!      overtake inside a lane), then MOBIL lane changes (_change_lanes),
//!      which leave merge requests for courteous drivers;
//!   4. every vehicle, in spawn order: motorcycle filtering, leader, kerb
//!      stop, courtesy gap, `decide` (signal, full exit, right of way,
//!      lane), acceleration, distraction and start-up delay, integration,
//!      entering the box, arriving; then the no-overlap safety net, lane by
//!      lane, filtering motorcycles excluded;
//!   5. arrivals leave; vehicles past the end of their street move to the
//!      next street of their route (_transfer_vehicle), in spawn order, and
//!      roll a kerb stop on it (_roll_kerb_stop);
//!   6. timeouts and vehicles off the map are removed (_despawn_vehicles);
//!   7. spillback sampled about every second (metrics.rs).
//!
//! Update order: spawn order, as Python (City.vehicles insertion order).
//! It matters: a queue's leader that just crossed into the exit street is
//! older than its follower, so the follower sees where it is *now* (an
//! update lane by lane lagged one tick there, +0.2 s of start-up lost time
//! at a saturated signal). Everything a vehicle reads from others (leader,
//! exit street, crossing approaches) is, as in Python, whatever state they
//! have at that moment of the tick.

use std::collections::{HashMap, HashSet};

use crate::demand::{Demand, EntryQueue};
use crate::follow::{acc_acceleration, safe_gap_behind, Follower, Obstacle};
use crate::metrics::{Metrics, MOVING_SPEED, STOP_SPEED};
use crate::probe::Probe;
use crate::network::Network;
use crate::rng::Rng;
use crate::router::{best_next, follow, RouteChoice, Router, ERRATIC, NAVIGATOR, PLANNED};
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
/// signal_realism.ped_conflict: turning vehicles look at the crosswalk from this close (m).
pub const PED_LOOKAHEAD_M: f64 = 20.0;
/// _place_on_street: smallest gap to a vehicle ahead of the spot.
const PLACE_MIN_GAP_M: f64 = 1.0;
// lane changes (MOBIL), simulator.py
pub const LC_SAFE_DECEL: f64 = 3.0;
pub const LC_SAFE_DECEL_MANDATORY: f64 = 4.0;
pub const LC_THRESHOLD: f64 = 0.3;
pub const LC_NO_VOLUNTARY_M: f64 = 20.0;
pub const LC_COOLDOWN_S: f64 = 3.0;
pub const COURTESY_MAX_AGGRESSION: f64 = 0.8;
pub const LANE_GIVE_UP_S: f64 = 15.0;
/// Slower than this counts as queued (metrics.QUEUE_SPEED)
pub const QUEUE_SPEED_MS: f64 = 1.5;
/// Above this speed a stopped driver is moving again (distraction re-arms)
pub const MOVING_AGAIN_MS: f64 = 2.0;

#[derive(Clone)]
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
    /// Let a vehicle enter a lane that doesn't allow its next turn when no
    /// allowed one has room, and change lanes after (Python's behaviour, on
    /// by default). Off: it waits at the end of the street instead.
    pub lane_fallback: bool,
    // counters
    pub exits: u64,    // vehicles without a route that reached the end of their street
    pub arrivals: u64, // routed vehicles that reached their destination
    pub aborted: u64,  // timed out or off the map (Simulator.aborted_trips)
    pub trip_time_sum: f64,
    pub box_conflicts: u64,
    pub overlap_corrections: u64,
    pub vehicle_steps: u64,
    pub lane_changes: u64,
    /// Vehicles that stayed LANE_GIVE_UP_S stuck at the line in a lane not
    /// allowing their turn. Python re-plans them (_reroute_for_lane); here
    /// that needs the router (stage 4): see View::reroute_for_lane.
    pub lane_give_ups: u64,
    pub box_log: Option<Vec<(f64, u32, u32)>>, // (time, node, movement) on entering a box
    // --- stage 4: demand, routes, route choice, metrics ---
    pub router: Router,
    pub rc: RouteChoice,
    /// None: vehicles only come in through inject / inject_route
    pub demand: Option<Demand>,
    pub entries: Vec<EntryQueue>,
    pub metrics: Metrics,
    pub total_spawned: u64,
    pub entry_backlog: u64,
    pub entry_wait_s: f64,
    pub rejected_demand: u64,
    /// Demand bookkeeping: requests made, served (a vehicle entered),
    /// unroutable (no route: dropped); requests = served + unroutable + backlog.
    pub requests: u64,
    pub requests_served: u64,
    pub requests_unroutable: u64,
    /// vehicles re-planned after giving up a lane (Simulator.reroutes)
    pub lane_reroutes: u64,
    /// Read-only counters for the turning matrix (probe.rs): they never
    /// feed back into the simulation.
    pub probe: Probe,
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
    /// per lane: vehicles that must merge into it and could not (courtesy)
    merge: Vec<Vec<u32>>,
    merge_lanes: Vec<u32>,
    lc_snapshot: Vec<u32>,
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
    gave_up: bool,
    /// stuck past LANE_GIVE_UP_S: re-plan (Simulator._reroute_for_lane)
    try_reroute: bool,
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

/// A uniform number in [0, 1) from (key, k): splitmix64 of both.
#[inline]
fn hash_unit(key: u64, k: u64) -> f64 {
    let mut z = key.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ k.wrapping_add(0xD1B5_4A32_D192_ED03);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

#[inline]
fn light_of(controllers: &[Controller], ctrl: i32, grant: u64) -> Option<Light> {
    if ctrl >= 0 { Some(controllers[ctrl as usize].light(grant)) } else { None }
}

#[inline]
fn box_node(net: &Network, v: &Vehicle) -> i32 {
    if v.box_movement >= 0 { net.movements.node[v.box_movement as usize] as i32 } else { -1 }
}

/// The car-following inputs of a vehicle.
#[inline]
fn follower(v: &Vehicle) -> Follower {
    Follower {
        speed: v.speed,
        max_acceleration: v.max_acceleration,
        acceleration_usage: v.driver.acceleration_usage,
        b: v.driver.comfortable_deceleration,
        s0: v.driver.min_gap,
        t: v.driver.time_headway,
    }
}

/// Simulator._desired_speed
#[inline]
fn desired_speed(v: &Vehicle, vmax: f64) -> f64 {
    (vmax * v.desired_speed_factor).min(v.max_speed)
}

#[inline]
fn obstacle_of(a: &Vehicle, behind_pos: f64) -> Obstacle {
    Obstacle { gap: a.pos - a.length - behind_pos, speed: a.speed, acc: a.acc }
}

/// Simulator._moto_filtering: a motorcycle that can filter does it while a
/// slow car is close ahead, and keeps doing it while it still overlaps a
/// car behind. `list` is its lane (front first), `k` its place in it.
fn moto_filtering(pool: &[Vehicle], list: &[u32], k: usize, range: f64) -> bool {
    let v = &pool[list[k] as usize];
    for &a in list[..k].iter().rev() {
        let a = &pool[a as usize];
        if a.filters {
            continue;
        }
        if a.pos - a.length - v.pos < range && a.speed < QUEUE_SPEED_MS {
            return true;
        }
        break;
    }
    for &b in &list[k + 1..] {
        let b = &pool[b as usize];
        if b.filters {
            continue;
        }
        return b.pos > v.pos - v.length - 1.0;
    }
    false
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

    /// signal_realism.ped_conflict (A55): is the crosswalk that turning
    /// movement `mv` crosses on its exit street in use right now? Only during
    /// the first walk + width / speed seconds of the green. The pedestrians
    /// that gathered during the red cross first (2 s + width / speed, if any
    /// arrived: probability 1 - exp(-flow * red)); then, second by second,
    /// the crosswalk is busy with HCM's occupancy (Exhibit 16-? : v_pedg / 2000,
    /// 0.4 + v_pedg / 10000 above 1,000 ped/h, at most 0.9; v_pedg = flow * C / walk
    /// window). Draws hash (node, exit dir, green start, second): every
    /// vehicle sees the same pedestrians and the simulation's random stream
    /// is untouched.
    fn crosswalk_busy(&self, mv: usize) -> bool {
        let Some(p) = self.net.behaviour.peds.as_ref() else { return false };
        let w = p.xwalk.get(mv).copied().unwrap_or(0.0);
        if w <= 0.0 {
            return false;
        }
        let m = &self.net.movements;
        let ci = m.ctrl[mv];
        if ci < 0 {
            return false;
        }
        let c = &self.controllers[ci as usize];
        let t = c.time_in_interval;
        let window = p.walk + w / p.speed;
        if t >= window {
            return false;
        }
        let cycle = c.cycle_length().max(window + 1.0);
        let green_start = ((self.time - t) * 10.0).round() as i64 as u64;
        let key = (m.node[mv] as u64) << 44 ^ (m.to_dir[mv] as u64) << 24 ^ green_start;
        let platoon = 2.0 + w / p.speed;
        if t < platoon {
            let red = cycle - window;
            return hash_unit(key, u64::MAX) < 1.0 - (-p.flow / 3600.0 * red).exp();
        }
        let v = p.flow * cycle / window;
        let occ = if v <= 1000.0 { v / 2000.0 } else { 0.4 + v / 10000.0 }.min(0.9);
        hash_unit(key, t.floor() as u64) < occ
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
                } else if dtl < PED_LOOKAHEAD_M && light == Some(Light::Green) && self.crosswalk_busy(mv as usize) {
                    // pedestrians on the exit street's crosswalk (A55): wait at the line
                    reason = Some(YieldReason::Box);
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
        let wrong_lane = wrong_lane;
        let mut lane_stuck_s = 0.0;
        let mut gave_up = false;
        let mut try_reroute = false;
        if wrong_lane && v.speed < 0.5 && dtl < 5.0 {
            lane_stuck_s = v.lane_stuck_s + dt;
            if lane_stuck_s > LANE_GIVE_UP_S {
                gave_up = v.lane_stuck_s <= LANE_GIVE_UP_S;
                try_reroute = true;
            }
        }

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
            gave_up,
            try_reroute,
            stop_cause,
        }
    }
}

/// Simulator._reroute_for_lane: give up the turn the vehicle cannot get
/// into the lane for, take the best movement its lane allows and re-plan
/// from there (shortest in metres), like a driver going round the block.
/// True if it found a new route (already spliced into `v.route`).
fn reroute_for_lane(net: &Network, router: &mut Router, v: &mut Vehicle) -> bool {
    let k = v.ri as usize;
    let n_nodes = v.n_nodes as usize;
    if !v.has_route || k >= n_nodes {
        return false; // the node ahead is not on the route (final street)
    }
    let here = v.route[k] as usize;
    let iid = net.dirs.exit_node[here];
    if iid < 0 {
        return false;
    }
    let dest_node = net.dirs.exit_node[v.route[n_nodes - 1] as usize] as u32;
    let mask = net.lanes.turn_mask[v.lane as usize];
    let (a, b) = (net.nodes.mov_ptr[iid as usize] as usize, net.nodes.mov_ptr[iid as usize + 1] as usize);
    let mut best: Option<(f64, Vec<u32>)> = None;
    for &m in &net.nodes.mov_idx[a..b] {
        let m = m as usize;
        if net.movements.from_dir[m] as usize != here || mask & (1 << net.movements.turn[m]) == 0 {
            continue;
        }
        let to = net.movements.to_dir[m] as usize;
        let far = net.dirs.exit_node[to];
        if far < 0 {
            continue;
        }
        let fin = if v.route.len() > n_nodes { v.route.last().copied() } else { None };
        let Some(nodes) = router.find_route(far as u32, dest_node, None, Some(to as u32), fin) else { continue };
        let (_, t) = router.path_metrics(net, &nodes);
        let s = net.dirs.street[to] as usize;
        let cost = t + net.streets.length[s] / net.streets.vmax[s].max(1.0);
        if best.as_ref().map_or(true, |(c, _)| cost < *c) {
            best = Some((cost, nodes));
        }
    }
    let Some((_, nodes)) = best else { return false };
    let mut tail = Vec::with_capacity(nodes.len() + 1);
    let Some(first) = router.street_between(iid as u32, nodes[0]) else { return false };
    tail.push(first);
    if !router.dirs_of(&nodes, &mut tail) {
        return false;
    }
    let has_dest = v.route.len() > n_nodes;
    let dest_dir = *v.route.last().unwrap();
    v.route.truncate(k + 1);
    v.route.extend_from_slice(&tail);
    v.n_nodes = (k + 1 + nodes.len()) as u32;
    if has_dest {
        v.route.push(dest_dir);
    }
    set_nav(net, v);
    true
}

impl Sim {
    pub fn new(net: Network, controllers: Vec<Controller>, seed: u64, time: f64) -> Sim {
        let n = net.n_lanes();
        let n_nodes = net.nodes.x.len();
        let router = Router::new(&net);
        let r = &net.route;
        let rc = RouteChoice::new(&router, r.shares, r.window_s, r.refresh_s, r.min_gain_frac,
                                  r.min_gain_s, r.sigma);
        let metrics = Metrics::new(net.dirs.street.len());
        let n_spawns = net.spawns.active.len();
        Sim {
            router,
            rc,
            demand: None,
            entries: vec![EntryQueue::default(); n_spawns],
            metrics,
            total_spawned: 0,
            entry_backlog: 0,
            entry_wait_s: 0.0,
            rejected_demand: 0,
            requests: 0,
            requests_served: 0,
            requests_unroutable: 0,
            lane_reroutes: 0,
            probe: Probe::new(&net),
            net,
            controllers,
            pool: Pool::default(),
            lanes: vec![Vec::new(); n],
            rng: Rng::new(seed),
            time,
            next_serial: 0,
            slot_of: HashMap::new(),
            lane_fallback: true,
            exits: 0,
            arrivals: 0,
            aborted: 0,
            trip_time_sum: 0.0,
            box_conflicts: 0,
            overlap_corrections: 0,
            vehicle_steps: 0,
            lane_changes: 0,
            lane_give_ups: 0,
            box_log: None,
            order: Vec::new(),
            obstacles: Vec::with_capacity(8),
            occ: vec![Vec::new(); n_nodes],
            occ_nodes: Vec::new(),
            in_box: Vec::new(),
            conflict_pairs_seen: HashSet::new(),
            to_transfer: Vec::new(),
            gone: Vec::new(),
            merge: vec![Vec::new(); n],
            merge_lanes: Vec::new(),
            lc_snapshot: Vec::new(),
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
        veh.n_nodes = 1;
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
        if veh.n_nodes == 0 {
            veh.n_nodes = (route.len() - dest_progress.is_some() as usize) as u32;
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
        if self.demand.is_some() {
            self.spawn_vehicles(dt);
        }
        self.box_occupancy();
        // Simulator._lanes: front first (ties: spawn order, as Python's
        // stable sort over City.vehicles)
        let pool = &self.pool.v;
        for list in self.lanes.iter_mut() {
            if list.len() > 1 {
                list.sort_by(|&a, &b| {
                    let (a, b) = (&pool[a as usize], &pool[b as usize]);
                    b.pos.partial_cmp(&a.pos).unwrap_or(std::cmp::Ordering::Equal).then(a.serial.cmp(&b.serial))
                });
            }
        }
        self.change_lanes(dt);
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
            self.record_trip(s);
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
        self.metrics_on_step(dt);
    }

    /// Simulator._record_trip: a routed vehicle arrived.
    fn record_trip(&mut self, s: u32) {
        let v = &self.pool.v[s as usize];
        self.arrivals += 1;
        self.trip_time_sum += v.time_alive;
        if v.optimal_time > 0.0 && v.time_alive > 0.1 {
            let m = &mut self.metrics;
            m.completed_trips += 1;
            m.completed_delay_s += v.delay_s;
            m.trip_timed(self.time, v.requested_at, v.optimal_time);
        }
    }

    /// Take a vehicle out of the simulation.
    fn remove(&mut self, s: u32) {
        let v = &mut self.pool.v[s as usize];
        v.box_movement = -1;
        let (lane, serial) = (v.lane as usize, v.serial);
        self.probe.left[self.net.lanes.dir[lane] as usize] += 1;
        if let Some(k) = self.lanes[lane].iter().position(|&o| o == s) {
            self.lanes[lane].remove(k);
        }
        self.slot_of.remove(&serial);
        self.pool.remove(s);
    }

    /// Simulator._change_lanes: MOBIL (Kesting, Treiber & Helbing 2007),
    /// instantaneous. Mandatory when the lane doesn't allow the next turn
    /// (one lane toward an allowed one as soon as the gap is safe; if not,
    /// a merge request asks the target lane for courtesy). Voluntary to an
    /// adjacent lane that also allows the turn, for an acceleration gain
    /// net of the new follower's loss weighted by politeness.
    fn change_lanes(&mut self, dt: f64) {
        for &l in &self.merge_lanes {
            self.merge[l as usize].clear();
        }
        self.merge_lanes.clear();
        let mut snap = std::mem::take(&mut self.lc_snapshot);
        for lane in 0..self.lanes.len() {
            let dir = self.net.lanes.dir[lane] as usize;
            let n = self.net.dirs.lanes[dir] as usize;
            if n < 2 || self.lanes[lane].is_empty() {
                continue;
            }
            let first = self.net.dirs.lane_first[dir] as usize;
            let li = lane - first;
            let l_len = self.net.dir_length(dir);
            let stop_margin = self.net.stop_margin(lane, DEFAULT_STOP_MARGIN);
            snap.clear();
            snap.extend_from_slice(&self.lanes[lane]);
            for &s in &snap {
                let v = &mut self.pool.v[s as usize];
                if v.lane_change_cooldown > 0.0 {
                    v.lane_change_cooldown -= dt;
                    continue;
                }
                if v.lane as usize != lane || v.box_movement >= 0 {
                    continue; // already moved this tick, or inside the box
                }
                let dtl = l_len - v.pos - stop_margin;
                if dtl < -0.1 {
                    continue;
                }
                let turn = if v.next_movement >= 0 { self.net.movements.turn[v.next_movement as usize] as i32 } else { -1 };
                let allowed = self.net.cands(dir, turn);
                let mandatory = allowed & (1 << li) == 0;
                let mut opts = [usize::MAX; 2];
                if mandatory {
                    // one lane toward the closest allowed one
                    let target = (0..n).filter(|&x| allowed >> x & 1 == 1).min_by_key(|&x| x.abs_diff(li)).unwrap();
                    opts[0] = if target > li { li + 1 } else { li - 1 };
                } else if dtl < LC_NO_VOLUNTARY_M || allowed.count_ones() < 2 {
                    continue;
                } else {
                    let mut k = 0;
                    if li > 0 && allowed >> (li - 1) & 1 == 1 {
                        opts[k] = li - 1;
                        k += 1;
                    }
                    if li + 1 < n && allowed >> (li + 1) & 1 == 1 {
                        opts[k] = li + 1;
                    }
                }
                let mut changed = false;
                for &o in &opts {
                    if o == usize::MAX {
                        break;
                    }
                    if self.try_lane_change(s, lane, first + o, mandatory) {
                        changed = true;
                        break;
                    }
                }
                if mandatory && !changed {
                    let t = first + opts[0];
                    if self.merge[t].is_empty() {
                        self.merge_lanes.push(t as u32);
                    }
                    self.merge[t].push(s);
                }
            }
        }
        self.lc_snapshot = snap;
    }

    /// Simulator._try_lane_change: move `s` from `lane` to `new_lane` if
    /// the gaps and the new follower's braking allow it (and, voluntary,
    /// if it pays off).
    fn try_lane_change(&mut self, s: u32, lane: usize, new_lane: usize, mandatory: bool) -> bool {
        let pool = &self.pool.v;
        let v = &pool[s as usize];
        let vmax = self.net.streets.vmax[self.net.lanes.street[lane] as usize];
        let new_list = &self.lanes[new_lane];
        // neighbours in the target lane (front → back)
        let mut pos = 0;
        while pos < new_list.len() && pool[new_list[pos] as usize].pos > v.pos {
            pos += 1;
        }
        let leader = if pos > 0 { Some(&pool[new_list[pos - 1] as usize]) } else { None };
        let follower_v = new_list.get(pos).map(|&f| &pool[f as usize]);
        let gap_front = leader.map_or(1e9, |l| l.pos - l.length - v.pos);
        let gap_back = follower_v.map_or(1e9, |f| v.pos - v.length - f.pos);
        if gap_front < 1.0 || gap_back < 1.0 {
            return false;
        }
        // safety criterion for the new follower
        let mut a_f_new = 0.0;
        if let Some(f) = follower_v {
            a_f_new = acc_acceleration(
                &follower(f),
                desired_speed(f, vmax),
                &[Obstacle { gap: gap_back, speed: v.speed, acc: v.acc }],
            );
            let safe = if mandatory { LC_SAFE_DECEL_MANDATORY } else { LC_SAFE_DECEL };
            if a_f_new < -safe {
                return false;
            }
        }
        if !mandatory {
            // incentive criterion
            let v0 = desired_speed(v, vmax);
            let old_list = &self.lanes[lane];
            let idx = old_list.iter().position(|&o| o == s).unwrap();
            let fv = follower(v);
            let a_old = match idx {
                0 => acc_acceleration(&fv, v0, &[]),
                _ => acc_acceleration(&fv, v0, &[obstacle_of(&pool[old_list[idx - 1] as usize], v.pos)]),
            };
            let a_new = match leader {
                None => acc_acceleration(&fv, v0, &[]),
                Some(l) => acc_acceleration(&fv, v0, &[Obstacle { gap: gap_front, speed: l.speed, acc: l.acc }]),
            };
            let mut disadvantage = 0.0;
            if let Some(f) = follower_v {
                let obs: &[Obstacle] = &match leader {
                    None => vec![],
                    Some(l) => vec![obstacle_of(l, f.pos)],
                };
                disadvantage = acc_acceleration(&follower(f), desired_speed(f, vmax), obs) - a_f_new;
            }
            let politeness = 0.5 * (1.0 - v.driver.aggression);
            if a_new - a_old - politeness * disadvantage < LC_THRESHOLD {
                return false;
            }
        }
        if let Some(k) = self.lanes[lane].iter().position(|&o| o == s) {
            self.lanes[lane].remove(k);
        }
        self.lanes[new_lane].insert(pos, s);
        let v = &mut self.pool.v[s as usize];
        v.lane = new_lane as u32;
        v.lane_change_cooldown = LC_COOLDOWN_S;
        v.lane_changes += 1;
        self.lane_changes += 1;
        true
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
            box_log, vehicle_steps, merge, lane_give_ups, router, metrics, lane_reroutes, probe, ..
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
        let dir = net.lanes.dir[lane] as usize;
        let beh = &net.behaviour;
        let list = &lanes[lane];
        {
            let dist_to_end = l_len - pool.v[i].pos;
            let dtl = dist_to_end - stop_margin;
            let me_pos = pool.v[i].pos;
            let s0 = pool.v[i].driver.min_gap;
            obstacles.clear();
            // --- motorcycles filtering between the lanes ---
            let filtering = pool.v[i].filters && moto_filtering(&pool.v, list, k, beh.moto_filter_range);
            pool.v[i].filtering = filtering;
            // --- 1. leader in the same lane (its state as of now). A
            //     filtering motorcycle rides between the lanes: nobody
            //     follows it, and it does not follow the queue it passes.
            let mut j = k;
            while j > 0 {
                j -= 1;
                let a = &pool.v[list[j] as usize];
                if a.filtering && !filtering {
                    continue;
                }
                if filtering && !a.filters && a.speed < QUEUE_SPEED_MS {
                    continue;
                }
                obstacles.push(obstacle_of(a, me_pos));
                break;
            }
            // --- kerb-lane stop (colectivo, delivery, parking) ahead ---
            {
                let v = &mut pool.v[i];
                if !v.stop_at.is_nan() {
                    if v.stop_until.is_nan() {
                        let left = v.stop_at - v.pos;
                        if left < -0.5 || net.lanes.index[lane] + 1 != net.dirs.lanes[dir] {
                            v.stop_at = f64::NAN; // overshot it, or left the kerb lane
                        } else {
                            if left <= 0.5 && v.speed < 0.1 {
                                v.stop_until = time + v.stop_duration;
                            }
                            obstacles.push(Obstacle { gap: left.max(0.0) + s0, speed: 0.0, acc: 0.0 });
                        }
                    } else if time < v.stop_until {
                        obstacles.push(Obstacle { gap: s0, speed: 0.0, acc: 0.0 });
                    } else {
                        v.stop_at = f64::NAN;
                        v.stop_until = f64::NAN;
                    }
                }
            }
            // --- courtesy: let in a vehicle that must merge into our lane,
            //     if it is already ahead of us ---
            if pool.v[i].driver.aggression < COURTESY_MAX_AGGRESSION {
                for &r in &merge[lane] {
                    let r = &pool.v[r as usize];
                    let gap = r.pos - r.length - me_pos;
                    if 0.5 < gap && gap < 40.0 {
                        obstacles.push(Obstacle { gap, speed: r.speed, acc: r.acc });
                    }
                }
            }
            // --- 2–3. signal, full exit, right of way, lane ---
            let mut dec = View { net, controllers, pool: &pool.v, lanes, occ, time }
                .decide(rng, i, lane, target, dist_to_end, dtl, dt);
            if dec.gave_up {
                *lane_give_ups += 1;
            }
            if dec.try_reroute && reroute_for_lane(net, router, &mut pool.v[i]) {
                *lane_reroutes += 1;
                dec.lane_stuck_s = 0.0;
                dec.wrong_lane = false;
                if dec.stop_cause == StopCause::Lane {
                    dec.stop_cause = StopCause::None;
                }
            }

            let v = &mut pool.v[i];
            v.yellow = dec.yellow;
            v.yellow_react_until = dec.yellow_react_until;
            v.yield_wait = dec.yield_wait;
            v.lane_stuck_s = dec.lane_stuck_s;
            v.stop_cause = dec.stop_cause;
            let b = v.driver.comfortable_deceleration;
            let mut v0 = desired_speed(v, vmax);
            if filtering {
                v0 = v0.min(beh.moto_filter_speed);
            }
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
            let mut acc = acc_acceleration(&follower(v), v0, obstacles);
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

            // start-up lost time: a stopped driver reacts late when the way clears
            if v.speed < 0.1 {
                if acc <= 0.0 {
                    // stopped at a red light: maybe looking at the phone
                    if dec.light && !v.distract_rolled {
                        v.distract_rolled = true;
                        if rng.random() < net.distraction_prob {
                            let (med, sig) = beh.distraction_delay;
                            v.distract_extra = med * rng.lognormal(0.0, sig);
                        }
                    }
                    v.startup_timer = v.driver.startup_delay + v.distract_extra; // arm while blocked
                } else if v.startup_timer > 0.0 {
                    v.startup_timer -= dt;
                    acc = 0.0;
                }
            } else if v.distract_rolled && v.speed > MOVING_AGAIN_MS {
                v.distract_rolled = false;
                v.distract_extra = 0.0;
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
                metrics.ap_arrivals[dir] += 1;
                metrics.ap_arrivals_turn[4 * dir + net.movements.turn[mv as usize] as usize] += 1;
                if let Some(log) = box_log.as_mut() {
                    log.push((time, target as u32, mv as u32));
                }
                probe.crossed(lane as u32, mv as u32);
            }
            v.distance += travel;
            v.time_alive += dt;
            // metrics.on_vehicle: delay against the limit, stops
            let lost = if vmax > 0.0 { dt * (1.0 - v.speed / vmax).max(0.0) } else { 0.0 };
            v.delay_s += lost;
            metrics.total_delay_s += lost;
            metrics.ap_delay[dir] += lost;
            if v.speed < STOP_SPEED {
                if v.stop_armed {
                    v.stop_armed = false;
                    v.stops += 1;
                    metrics.total_stops += 1;
                    metrics.ap_stops[dir] += 1;
                }
            } else if v.speed > MOVING_SPEED {
                v.stop_armed = true;
            }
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
                // arrived this tick; filtering motorcycles overlap cars
                if pool[s].gone || pool[s].filtering {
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
                self.record_trip(s);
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
        // RouteChoice.on_leave_street: report the time on the street it left
        {
            let v = &self.pool.v[s as usize];
            if !v.street_partial {
                let took = self.time - v.street_entered_at;
                self.rc.report(&self.router, self.net.lanes.dir[old_lane] as usize, took, self.time);
            }
        }
        let net = &self.net;
        let v = &mut self.pool.v[s as usize];
        v.street_partial = false;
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
        self.choose_route(s);
        self.probe.entered(&self.net, &self.pool.v[s as usize], false);
        self.roll_kerb_stop(s);
    }

    /// RouteChoice._maybe_refresh: the navigators' view of travel times,
    /// at most every refresh_s: estimates, raised to the time the oldest
    /// vehicle on each street has already spent there.
    fn maybe_refresh(&mut self) {
        let now = self.time;
        if now < self.rc.next_refresh {
            return;
        }
        self.rc.next_refresh = now + self.rc.refresh_s;
        let mut live = self.rc.est.clone();
        for v in self.pool.v.iter().filter(|v| v.alive && !v.street_partial) {
            let d = self.net.lanes.dir[v.lane as usize] as usize;
            let spent = now - v.street_entered_at;
            if spent > live[d] {
                live[d] = spent;
            }
        }
        self.rc.set_live(live);
    }

    /// RouteChoice.on_enter_street: vehicle `s` just entered route[ri];
    /// navigators and erratic drivers may change where to go after it.
    pub fn choose_route(&mut self, s: u32) {
        let v = &self.pool.v[s as usize];
        let profile = v.route_profile;
        if !v.has_route || profile == PLANNED {
            return;
        }
        let k = v.ri as usize;
        let n_nodes = v.n_nodes as usize;
        if k + 1 >= n_nodes {
            return; // the node ahead is the last one (or on the final street)
        }
        let net = &self.net;
        let node = net.dirs.exit_node[v.route[k] as usize] as u32;
        let target = net.dirs.exit_node[v.route[n_nodes - 1] as usize] as u32;
        let came_dir = v.route[k];
        let planned_next = net.dirs.exit_node[v.route[k + 1] as usize] as u32;
        let live = profile == NAVIGATOR;
        if live {
            self.maybe_refresh();
        }
        self.rc.ensure_ctg(&self.router, target, live);
        let v = &self.pool.v[s as usize];
        let ctg = self.rc.ctg(target, live);
        let w: &[f64] = if live { &self.rc.live } else { &self.router.ff };
        let next = if live {
            let Some((nb, best)) = best_next(&self.router, node, came_dir, ctg, w, None) else { return };
            if nb == planned_next {
                return;
            }
            let current: f64 = v.route[k + 1..n_nodes].iter().map(|&d| w[d as usize]).sum();
            let gain = current - best;
            if gain <= self.rc.min_gain_s || gain <= self.rc.min_gain_frac * current {
                return;
            }
            nb
        } else {
            debug_assert_eq!(profile, ERRATIC);
            let noise = Some((&mut self.rng, self.rc.sigma));
            let Some((nb, _)) = best_next(&self.router, node, came_dir, ctg, w, noise) else { return };
            if nb == planned_next {
                return;
            }
            nb
        };
        let Some(first) = self.router.street_between(node, next) else { return };
        let Some(path) = follow(&self.router, next, target, ctg, w, first) else { return };
        let mut tail = Vec::with_capacity(path.len() + 1);
        tail.push(first);
        if !self.router.dirs_of(&path, &mut tail) {
            return;
        }
        let v = &mut self.pool.v[s as usize];
        let has_dest = v.route.len() > n_nodes;
        let dest_dir = *v.route.last().unwrap();
        if has_dest && self.router.is_banned(*tail.last().unwrap(), dest_dir) {
            return; // the new way would end with a banned turn into the destination street
        }
        v.route.truncate(k + 1);
        v.route.extend_from_slice(&tail);
        v.n_nodes = (k + 1 + path.len()) as u32;
        if has_dest {
            v.route.push(dest_dir);
        }
        set_nav(&self.net, v);
        self.rc.reroutes += 1;
    }

    /// Simulator._roll_kerb_stop: will `s` stop somewhere along the street
    /// it just entered (colectivo, delivery, parking)? Only in the kerb
    /// lane, where stopping blocks the lane but not the others.
    fn roll_kerb_stop(&mut self, s: u32) {
        let net = &self.net;
        let b = &net.behaviour;
        let v = &mut self.pool.v[s as usize];
        v.stop_at = f64::NAN;
        v.stop_until = f64::NAN;
        let lane = v.lane as usize;
        let l_len = net.lane_length(lane);
        if l_len < b.stop_min_street_m || net.lanes.index[lane] + 1 != net.dirs.lanes[net.lanes.dir[lane] as usize] {
            return;
        }
        let r = self.rng.random();
        let (med, sig) = if v.stopper && r < b.stopper_prob {
            b.stopper_duration
        } else if r > 1.0 - b.friction_prob {
            b.friction_duration
        } else {
            return;
        };
        v.stop_at = l_len * self.rng.uniform(0.3, 0.8);
        v.stop_duration = med * self.rng.lognormal(0.0, sig);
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
                    out.push((s as u32, true));
                }
            } else {
                let street = net.lanes.street[v.lane as usize] as usize;
                if !net.geom.inside[street] {
                    let (x, y, _) = net.pose(street, net.lanes.forward[v.lane as usize], v.pos);
                    if !(x_lo <= x && x <= x_hi && y_lo <= y && y <= y_hi) {
                        out.push((s as u32, false));
                    }
                }
            }
        }
        self.aborted += out.len() as u64;
        for (s, timeout) in out {
            let v = &self.pool.v[s as usize];
            self.metrics.trip_timed(self.time, v.requested_at, v.optimal_time);
            // read-only bookkeeping of the aborts (where, and their trip times)
            let m = &mut self.metrics;
            if v.optimal_time > 0.0 {
                m.aborted_real_s += self.time - v.requested_at;
                m.aborted_opt_s += v.optimal_time;
            }
            if timeout {
                m.ap_aborted[self.net.lanes.dir[v.lane as usize] as usize] += 1;
            } else {
                m.aborted_offmap += 1;
            }
            self.remove(s);
        }
    }

    /// Smallest bumper-to-bumper gap in any lane (inf if none), between
    /// vehicles not filtering (a filtering motorcycle rides between lanes).
    pub fn min_gap(&self) -> f64 {
        let mut m = f64::INFINITY;
        for list in &self.lanes {
            let mut ahead: Option<&Vehicle> = None;
            for &s in list {
                let b = &self.pool.v[s as usize];
                if b.filtering {
                    continue;
                }
                if let Some(a) = ahead {
                    m = m.min(a.pos - a.length - b.pos);
                }
                ahead = Some(b);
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
