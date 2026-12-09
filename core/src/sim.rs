//! The simulation step. Stage 1: signals, and vehicles following each other
//! along one lane, stopping at a red/yellow stop line, leaving the network
//! at the lane's end. Ported from Simulator._update_vehicles / _decide
//! (only the parts that apply without intersections).
//!
//! Update order: lane by lane, front to back, each vehicle seeing its
//! leader's *new* state. Python updates vehicles in spawn order, which in a
//! lane is almost always front to back, so this matches it there; it also
//! makes the result independent of spawn order.

use std::collections::HashMap;

use crate::follow::{acc_acceleration, Follower, Obstacle};
use crate::network::Network;
use crate::rng::Rng;
use crate::signal::{Controller, Light};
use crate::vehicle::{Pool, StopCause, Vehicle, YellowDecision};

/// config.stop_margin: stop line distance when the lane ends at no node.
pub const DEFAULT_STOP_MARGIN: f64 = 1.5;
/// _resolve_overlaps: minimum bumper gap enforced after integration.
pub const OVERLAP_GAP_M: f64 = 0.2;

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
    // counters
    pub exits: u64,
    pub overlap_corrections: u64,
    pub vehicle_steps: u64,
    obstacles: Vec<Obstacle>,
}

impl Sim {
    pub fn new(net: Network, controllers: Vec<Controller>, seed: u64, time: f64) -> Sim {
        let n = net.n_lanes();
        Sim {
            net,
            controllers,
            pool: Pool::default(),
            lanes: vec![Vec::new(); n],
            rng: Rng::new(seed),
            time,
            next_serial: 0,
            slot_of: HashMap::new(),
            exits: 0,
            overlap_corrections: 0,
            vehicle_steps: 0,
            obstacles: Vec::with_capacity(8),
        }
    }

    /// Put `veh` on `lane` at `pos` (front bumper, m from the lane entry).
    pub fn inject(&mut self, mut veh: Vehicle, lane: usize, pos: f64, speed: f64) -> Result<u64, String> {
        if lane >= self.lanes.len() {
            return Err(format!("lane {lane} out of range"));
        }
        let street = self.net.lanes.street[lane] as usize;
        veh.lane = lane as u32;
        veh.pos = pos;
        veh.speed = speed.max(0.0);
        veh.max_decel = veh.physical_decel(self.net.weather_mu, self.net.streets.friction_mult[street]);
        veh.serial = self.next_serial;
        veh.requested_at = self.time;
        veh.street_entered_at = self.time;
        self.next_serial += 1;
        let serial = veh.serial;
        let slot = self.pool.insert(veh);
        let list = &self.lanes[lane];
        let v = &self.pool.v;
        let at = list.partition_point(|&o| v[o as usize].pos >= pos);
        self.lanes[lane].insert(at, slot);
        self.slot_of.insert(serial, slot);
        Ok(serial)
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
        for lane in 0..self.lanes.len() {
            if !self.lanes[lane].is_empty() {
                self.update_lane(lane, dt);
            }
        }
    }

    fn update_lane(&mut self, lane: usize, dt: f64) {
        let net = &self.net;
        let street = net.lanes.street[lane] as usize;
        let dir = net.lanes.dir[lane] as usize;
        let l_len = net.streets.length[street];
        if l_len <= 0.0 {
            return;
        }
        let stop_margin = net.stop_margin(lane, DEFAULT_STOP_MARGIN);
        let vmax = net.streets.vmax[street];
        let ctrl = net.dirs.ctrl[dir];
        let grant = net.dirs.grant[dir];
        let list = std::mem::take(&mut self.lanes[lane]);
        let pool = &mut self.pool.v;

        for k in 0..list.len() {
            let i = list[k] as usize;
            // leader (already updated this tick)
            self.obstacles.clear();
            if k > 0 {
                let a = &pool[list[k - 1] as usize];
                self.obstacles.push(Obstacle { gap: a.pos - a.length - pool[i].pos, speed: a.speed, acc: a.acc });
            }
            let time = self.time;
            let v = &mut pool[i];
            let d = &v.driver;
            let s0 = d.min_gap;
            let b = d.comfortable_deceleration;
            let dist_to_end = l_len - v.pos;
            let dist_to_line = dist_to_end - stop_margin;
            let v0 = (vmax * v.desired_speed_factor).min(v.max_speed);

            // --- signal at the stop line (Simulator._decide, part 2) ---
            let light = if ctrl >= 0 { Some(self.controllers[ctrl as usize].light(grant)) } else { None };
            let mut must_stop = false;
            match light {
                Some(Light::Red) => {
                    if v.yellow != YellowDecision::Go && dist_to_line > -0.1 {
                        must_stop = true;
                    }
                }
                Some(Light::Yellow) => {
                    if v.yellow == YellowDecision::Undecided {
                        let go = decide_yellow(v, dist_to_line, &mut self.rng);
                        v.yellow = if go { YellowDecision::Go } else { YellowDecision::Stop };
                        if !go && v.speed > 0.5 {
                            v.yellow_react_until = time + v.driver.yellow_reaction;
                        }
                    }
                    must_stop = v.yellow == YellowDecision::Stop && dist_to_line > -0.1 && time >= v.yellow_react_until;
                }
                _ => v.yellow = YellowDecision::Undecided,
            }
            v.stop_cause = if must_stop { StopCause::Light } else { StopCause::None };
            let hold = must_stop;
            if hold {
                // virtual stopped vehicle whose rest gap s0 ends at the line
                self.obstacles.push(Obstacle { gap: dist_to_line + s0, speed: 0.0, acc: 0.0 });
            }

            // --- acceleration ---
            let f = Follower {
                speed: v.speed,
                max_acceleration: v.max_acceleration,
                acceleration_usage: v.driver.acceleration_usage,
                b,
                s0,
                t: v.driver.time_headway,
            };
            let mut acc = acc_acceleration(&f, v0, &self.obstacles);
            if hold && dist_to_line > 0.05 && v.speed > 0.1 {
                let needed = v.speed * v.speed / (2.0 * dist_to_line);
                if needed >= 0.5 * b {
                    acc = acc.min(-needed);
                }
            }
            acc = acc.max(-v.max_decel);

            // start-up lost time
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
            v.distance += travel;
            v.time_alive += dt;
            if v.speed < 0.1 {
                v.time_waiting += dt;
            }
        }
        self.vehicle_steps += list.len() as u64;

        // --- no-overlap safety net (Simulator._resolve_overlaps) ---
        for k in 1..list.len() {
            let (ap, al, asp) = {
                let a = &pool[list[k - 1] as usize];
                (a.pos, a.length, a.speed)
            };
            let b = &mut pool[list[k] as usize];
            let max_pos = ap - al - OVERLAP_GAP_M;
            if b.pos > max_pos + 1e-9 {
                self.overlap_corrections += 1;
                b.pos = max_pos.max(0.0);
                b.speed = b.speed.min(asp);
            }
        }

        // --- leave the network at the lane's end (stage 1: no intersections) ---
        let mut list = list;
        let n_out = list.iter().take_while(|&&s| self.pool.v[s as usize].pos >= l_len).count();
        for &s in &list[..n_out] {
            let serial = self.pool.v[s as usize].serial;
            self.slot_of.remove(&serial);
            self.pool.remove(s);
            self.exits += 1;
        }
        list.drain(..n_out);
        self.lanes[lane] = list;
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
