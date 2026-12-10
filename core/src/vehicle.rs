//! Vehicles and drivers. Port of models/vehicle.py, models/driver.py and
//! population.py (sampling).
//!
//! Vehicles live in a `Pool`: a Vec with a free list, so slots are reused
//! and indices stay valid while a vehicle is alive. `serial` is the stable
//! identity seen from Python (spawn order, like Vehicle.serial).

use crate::network::{DriverTypes, Network, VClasses};
use crate::rng::Rng;

pub const VCLASS_MOTORCYCLE: u8 = 0;
pub const VCLASS_CAR: u8 = 1;

/// Per-driver parameters (traits: fixed for the whole trip).
#[derive(Clone, Debug)]
pub struct Driver {
    pub driver_type: u8,
    pub impulsivity: f64,
    // car following (IDM/ACC)
    pub acceleration_usage: f64,       // share of the vehicle's max acceleration
    pub comfortable_deceleration: f64, // b
    pub time_headway: f64,             // T
    pub min_gap: f64,                  // s0
    pub startup_delay: f64,
    // signals
    pub reaction_time: f64,
    pub yellow_reaction: f64,
    pub yellow_light_behavior: f64,
    pub traffic_light_compliance: f64,
    // speed choice, gaps, lane changes (stages 2–4)
    pub speed_compliance: f64,
    pub speed_excess_factor: f64,
    pub gap_acceptance: f64,
    pub aggression: f64,
    pub attention: f64,
}

impl Default for Driver {
    /// Python's Driver() defaults (impulsivity 0.3).
    fn default() -> Self {
        let i = 0.3;
        let fdf = 1.0;
        let reaction_time: f64 = 1.0;
        let attention: f64 = 0.9;
        Driver {
            driver_type: 0,
            impulsivity: i,
            acceleration_usage: 0.45 + 0.45 * i,
            comfortable_deceleration: 2.0 + 1.5 * i,
            time_headway: (1.2f64 * fdf).clamp(0.6, 2.5),
            min_gap: 1.0 + fdf,
            startup_delay: (0.45 * reaction_time * (1.5 - 0.5 * attention)).clamp(0.3, 1.5),
            reaction_time,
            yellow_reaction: reaction_time * 0.3,
            yellow_light_behavior: 0.5,
            traffic_light_compliance: 0.95,
            speed_compliance: 0.9,
            speed_excess_factor: 1.0,
            gap_acceptance: 0.5,
            aggression: 0.3,
            attention,
        }
    }
}

fn truncnorm(rng: &mut Rng, mean: f64, sd: f64, lo: f64, hi: f64) -> f64 {
    rng.gauss(mean, sd).clamp(lo, hi)
}

impl Driver {
    /// population.sample_driver + Driver._from_impulsivity (same
    /// distributions, not the same draws: other RNG, other order).
    pub fn sample(rng: &mut Rng, types: &DriverTypes) -> Driver {
        let t = rng.pick(&types.share);
        let i = rng.uniform(types.imp_lo[t], types.imp_hi[t]);
        let jitter = |rng: &mut Rng, base: f64, sigma: f64| (base + rng.gauss(0.0, sigma)).clamp(0.0, 1.0);
        let reaction_time = (2.0 - 1.6 * i + rng.gauss(0.0, 0.1)).clamp(0.3, 2.5);
        let speed_compliance = jitter(rng, 1.0 - 0.7 * i, 0.05);
        let speed_excess_factor = (1.0 + 0.5 * i + rng.gauss(0.0, 0.05)).max(1.0);
        let traffic_light_compliance = jitter(rng, 1.0 - 0.6 * i, 0.05);
        let yellow_light_behavior = jitter(rng, 0.2 + 0.7 * i, 0.05);
        let gap_acceptance = jitter(rng, 1.0 - 0.8 * i, 0.05);
        let _following_distance_factor = (1.5 - 1.2 * i + rng.gauss(0.0, 0.1)).max(0.3);
        let attention = jitter(rng, 0.95 - 0.4 * i, 0.05);
        let aggression = jitter(rng, 0.1 + 0.8 * i, 0.1);
        let p = |v: &Vec<f64>| (v[2 * t], v[2 * t + 1]);
        let (m, s) = p(&types.stopped_gap_m);
        let min_gap = truncnorm(rng, m, s, 0.3, 4.0);
        let (m, s) = p(&types.headway_s);
        let time_headway = truncnorm(rng, m, s, 0.5, 3.0);
        let (m, s) = p(&types.startup_s);
        let startup_delay = truncnorm(rng, m, s, 0.2, 3.0);
        let (m, s) = p(&types.yellow_reaction_s);
        let yellow_reaction = truncnorm(rng, m, s, 0.3, 2.5);
        Driver {
            driver_type: t as u8,
            impulsivity: i,
            acceleration_usage: 0.45 + 0.45 * i,
            comfortable_deceleration: 2.0 + 1.5 * i,
            time_headway,
            min_gap,
            startup_delay,
            reaction_time,
            yellow_reaction,
            yellow_light_behavior,
            traffic_light_compliance,
            speed_compliance,
            speed_excess_factor,
            gap_acceptance,
            aggression,
            attention,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YellowDecision {
    Undecided,
    Stop,
    Go,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum StopCause {
    None = 0,
    Light = 1,
    Congestion = 2,
    Yield = 3,
    Lane = 4,
}

#[derive(Clone, Debug)]
pub struct Vehicle {
    pub alive: bool,
    pub serial: u64,
    pub vclass: u8,
    pub subclass: u8,
    // body and engine
    pub length: f64,
    pub mass: f64,
    pub max_speed: f64,
    pub max_acceleration: f64,
    pub emergency_deceleration: f64,
    pub driver: Driver,
    // kinematics: lane (global index) and front bumper position from its entry
    pub lane: u32,
    pub pos: f64,
    pub speed: f64,
    pub acc: f64,
    // per-street behaviour
    pub desired_speed_factor: f64,
    pub max_decel: f64, // physical braking limit on the current street (cached)
    pub startup_timer: f64,
    pub yellow: YellowDecision,
    pub yellow_react_until: f64,
    pub stop_cause: StopCause,
    // --- stage 2+: route and intersection box ---
    /// Dirs to drive, the current one at `route[ri]`. A vehicle without a
    /// route (`has_route` false: Core.inject) has just its own dir and
    /// leaves the network at its end, like Python's no-route fallback.
    pub route: Vec<u32>,
    pub ri: u32,
    pub has_route: bool,
    /// lane_pos where the trip ends on the last dir of the route (the
    /// destination point of Route.destination_street_id); NaN: at its end
    pub dest_pos: f64,
    pub optimal_time: f64,  // Route.optimal_time (timeout scale)
    pub next_movement: i32, // movement at the end of this lane, -1 none
    pub exit_cands: u64,    // lanes of the next dir allowing the turn after it
    pub box_movement: i32,  // movement whose box we are in, -1 none
    pub dest_despawn: i32,
    pub route_profile: u8,
    pub yield_wait: f64,
    pub gone: bool, // arrived this tick, removed at the end of the update
    pub lane_k: u32, // place in its lane list (0 = front), set each tick
    // --- stage 3: lane changes, motorcycles, stops, distraction ---
    pub lane_change_cooldown: f64,
    pub lane_stuck_s: f64,
    pub filters: bool,
    pub filtering: bool,
    pub stopper: bool,
    pub stop_at: f64,     // NaN = none
    pub stop_until: f64,  // NaN = none
    pub stop_duration: f64,
    pub lane_changes: u32,
    pub distract_rolled: bool,
    pub distract_extra: f64,
    // --- measures ---
    pub time_alive: f64,
    pub distance: f64,
    pub time_waiting: f64,
    pub delay_s: f64,
    pub stops: u32,
    pub requested_at: f64,
    pub street_entered_at: f64,
    // --- stage 4: metrics and route choice ---
    pub stop_armed: bool,     // moving again: the next standstill is a stop
    pub street_partial: bool, // spawned mid-street: no full traversal to report
    /// Route.total_distance (m): the trip's length, for the TTI of trips under way
    pub total_distance: f64,
    /// Route nodes (Route.intersection_ids): route[k] ends at node k for
    /// k < n_nodes; route[n_nodes], if any, is the destination street
    pub n_nodes: u32,
}

impl Vehicle {
    pub fn new(serial: u64, vclass: u8, cls: &VClasses, driver: Driver) -> Vehicle {
        let c = vclass as usize;
        Vehicle {
            alive: true,
            serial,
            vclass,
            subclass: 0,
            length: cls.length[c],
            mass: cls.mass[c],
            max_speed: cls.max_speed[c],
            max_acceleration: cls.max_acceleration[c],
            emergency_deceleration: cls.emergency_deceleration[c],
            driver,
            lane: 0,
            pos: 0.0,
            speed: 0.0,
            acc: 0.0,
            desired_speed_factor: 1.0,
            max_decel: f64::NAN,
            startup_timer: 0.0,
            yellow: YellowDecision::Undecided,
            yellow_react_until: -1.0,
            stop_cause: StopCause::None,
            route: Vec::new(),
            ri: 0,
            has_route: false,
            dest_pos: f64::NAN,
            optimal_time: 0.0,
            next_movement: -1,
            exit_cands: 0,
            box_movement: -1,
            gone: false,
            lane_k: 0,
            dest_despawn: -1,
            route_profile: crate::router::PLANNED,
            yield_wait: 0.0,
            lane_change_cooldown: 0.0,
            lane_stuck_s: 0.0,
            filters: false,
            filtering: false,
            stopper: false,
            stop_at: f64::NAN,
            stop_until: f64::NAN,
            stop_duration: 0.0,
            lane_changes: 0,
            distract_rolled: false,
            distract_extra: 0.0,
            time_alive: 0.0,
            distance: 0.0,
            time_waiting: 0.0,
            delay_s: 0.0,
            stops: 0,
            requested_at: 0.0,
            street_entered_at: 0.0,
            stop_armed: false,
            street_partial: true,
            total_distance: 0.0,
            n_nodes: 0,
        }
    }

    /// Vehicle.from_spec (±5 % jitter) + population.sample_vehicle's subclass length.
    pub fn sample(rng: &mut Rng, serial: u64, vclass: u8, net: &Network) -> Vehicle {
        let cls = &net.vclasses;
        let c = vclass as usize;
        let vary = |rng: &mut Rng, b: f64| b * (1.0 + rng.uniform(-0.05, 0.05));
        let driver = Driver::sample(rng, &net.driver_types);
        let mut v = Vehicle::new(serial, vclass, cls, driver);
        v.length = vary(rng, cls.length[c]);
        v.mass = vary(rng, cls.mass[c]);
        v.max_speed = vary(rng, cls.max_speed[c]);
        v.max_acceleration = vary(rng, cls.max_acceleration[c]);
        v.emergency_deceleration = vary(rng, cls.emergency_deceleration[c]);
        // subclass and its length, mass scaled with it
        let sc = &net.subclasses;
        let idx: Vec<usize> = (0..sc.vclass.len()).filter(|&k| sc.vclass[k] == vclass).collect();
        if !idx.is_empty() {
            let shares: Vec<f64> = idx.iter().map(|&k| sc.share[k]).collect();
            let k = idx[rng.pick(&shares)];
            let (m, sd) = (sc.length_mean[k], sc.length_sd[k]);
            let length = truncnorm(rng, m, sd, m - 2.5 * sd, m + 2.5 * sd);
            v.mass *= length / cls.length[c];
            v.length = length;
            v.subclass = k as u8;
        }
        // population.sample_vehicle: makes kerb stops; filters between lanes
        let b = &net.behaviour;
        v.stopper = rng.random() < b.stopper_share.get(c).copied().unwrap_or(0.0);
        if vclass == VCLASS_MOTORCYCLE {
            v.filters = rng.random() < b.moto_filter_share;
        }
        v.desired_speed_factor =
            if rng.random() < v.driver.speed_compliance { 1.0 } else { v.driver.speed_excess_factor };
        v
    }

    /// Physics.compute_effective_friction → min(μ·g, emergency deceleration).
    pub fn physical_decel(&self, weather_mu: f64, friction_mult: f64) -> f64 {
        let ratio = 1400.0 / self.mass.max(100.0);
        let mu = (weather_mu * friction_mult * ratio.powf(0.08)).clamp(0.1, 1.0);
        (mu * 9.81).min(self.emergency_deceleration)
    }
}

/// Slot storage with reuse.
#[derive(Default, Debug, Clone)]
pub struct Pool {
    pub v: Vec<Vehicle>,
    free: Vec<u32>,
    pub alive: usize,
}

impl Pool {
    pub fn insert(&mut self, veh: Vehicle) -> u32 {
        self.alive += 1;
        if let Some(i) = self.free.pop() {
            self.v[i as usize] = veh;
            i
        } else {
            self.v.push(veh);
            (self.v.len() - 1) as u32
        }
    }

    pub fn remove(&mut self, i: u32) {
        let veh = &mut self.v[i as usize];
        if veh.alive {
            veh.alive = false;
            self.alive -= 1;
            self.free.push(i);
        }
    }

    pub fn clear(&mut self) {
        self.v.clear();
        self.free.clear();
        self.alive = 0;
    }
}
