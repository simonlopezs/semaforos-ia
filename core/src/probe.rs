//! Read-only measurements for the turning matrix and the mini simulator
//! (docs/investigacion/06-matriz-virajes-mini-simulador.md). Nothing here
//! feeds back into the simulation: the counters are only incremented, the
//! snapshots only read the state, and none of them draws from the RNG.
//!
//! Counters (cumulative; the caller differences them per pulse):
//!   - `crossed_mv[m]`: vehicles that entered the box on movement m;
//!   - `crossed_lane[(lane, m)]`: the same, by lane of origin;
//!   - `chosen_mv[m]`: vehicles that entered the dir of m (from upstream or
//!     spawned on it) with m as their next movement, after route choice:
//!     the intention at entry;
//!   - `entered[d]`, `spawned[d]`, `left[d]`: vehicles that came onto dir d
//!     through a node, appeared on it (demand), or left the network on it
//!     (trip done, exit, aborted).
//!
//! Snapshots: `lane_intent` (queue by lane, next movement, distance to the
//! line, stopped or moving) and `dir_stats` (storage and occupied metres by
//! dir, queue tail).

use std::collections::BTreeMap;

use crate::metrics::{QUEUE_JOIN_M, QUEUE_SPEED};
use crate::network::Network;
use crate::sim::Sim;
use crate::vehicle::Vehicle;

#[derive(Clone, Debug, Default)]
pub struct Probe {
    pub crossed_mv: Vec<u64>,
    pub crossed_lane: BTreeMap<(u32, u32), u64>,
    pub chosen_mv: Vec<u64>,
    pub entered: Vec<u64>,
    pub spawned: Vec<u64>,
    pub left: Vec<u64>,
}

impl Probe {
    pub fn new(net: &Network) -> Probe {
        let nm = net.movements.node.len();
        let nd = net.dirs.street.len();
        Probe {
            crossed_mv: vec![0; nm],
            crossed_lane: BTreeMap::new(),
            chosen_mv: vec![0; nm],
            entered: vec![0; nd],
            spawned: vec![0; nd],
            left: vec![0; nd],
        }
    }

    #[inline]
    pub fn crossed(&mut self, lane: u32, mv: u32) {
        self.crossed_mv[mv as usize] += 1;
        *self.crossed_lane.entry((lane, mv)).or_insert(0) += 1;
    }

    /// `v` is now on a new dir (route choice done).
    pub fn entered(&mut self, net: &Network, v: &Vehicle, spawned: bool) {
        let d = net.lanes.dir[v.lane as usize] as usize;
        if spawned {
            self.spawned[d] += 1;
        } else {
            self.entered[d] += 1;
        }
        if v.next_movement >= 0 {
            self.chosen_mv[v.next_movement as usize] += 1;
        }
    }
}

/// One vehicle's place in a lane, front first.
pub struct Footprint {
    pub slot: u32,
    /// metres of lane it takes: its length plus the gap behind its leader
    /// (actual gap, at most the gap it wants: min_gap + speed × headway);
    /// 0 for a motorcycle filtering between the lanes
    pub metres: f64,
    pub stopped: bool,
}

impl Sim {
    /// Footprints of the vehicles of `lane`, front first. Vehicles already
    /// inside the box at the end of the lane are left out (as in queues()).
    pub fn lane_footprints(&self, lane: usize) -> Vec<Footprint> {
        let net = &self.net;
        let d = net.lanes.dir[lane] as usize;
        let node = net.dirs.exit_node[d];
        let mut out = Vec::with_capacity(self.lanes[lane].len());
        let mut leader_rear: Option<f64> = None;
        for &s in &self.lanes[lane] {
            let v = &self.pool.v[s as usize];
            if node >= 0 && v.box_movement >= 0 && net.movements.node[v.box_movement as usize] as i32 == node {
                continue;
            }
            let stopped = v.speed < QUEUE_SPEED;
            if v.filtering {
                out.push(Footprint { slot: s, metres: 0.0, stopped });
                continue;
            }
            let want = v.driver.min_gap + v.speed * v.driver.time_headway;
            let gap = match leader_rear {
                Some(r) => (r - v.pos).clamp(0.0, want),
                None => want,
            };
            leader_rear = Some(v.pos - v.length);
            out.push(Footprint { slot: s, metres: v.length + gap, stopped });
        }
        out
    }

    /// Distance from the end of dir `d`'s lanes back to its stop line, and
    /// the room the upstream box takes at its start.
    pub fn dir_line_and_box(&self, d: usize) -> (f64, f64) {
        let net = &self.net;
        let node = net.dirs.exit_node[d];
        let line = net.dir_length(d) - if node >= 0 { net.nodes.stop_line[node as usize] } else { 0.0 };
        let up = net.dirs.entry_node[d];
        let up_box = if up >= 0 { net.nodes.stop_line[up as usize] } else { 0.0 };
        (line, up_box)
    }
}

/// lane_intent's output: one row per (lane, movement, distance bin, stopped).
#[derive(Default)]
pub struct IntentRows {
    pub lane: Vec<u32>,
    pub movement: Vec<i32>,
    pub bin: Vec<u32>,
    pub stopped: Vec<bool>,
    pub vehicles: Vec<u32>,
    pub metres: Vec<f64>,
}

/// dir_stats' output, one entry per dir.
#[derive(Default)]
pub struct DirStats {
    pub length: Vec<f64>,
    pub lanes: Vec<u32>,
    pub storage_m: Vec<f64>,
    pub occ_stopped_m: Vec<f64>,
    pub occ_moving_m: Vec<f64>,
    pub n_stopped: Vec<u32>,
    pub n_moving: Vec<u32>,
    pub queue_m: Vec<f64>,
    pub tail_to_upstream_m: Vec<f64>,
    pub entry_free_m: Vec<f64>,
}

impl Sim {
    /// Queue intention by lane: vehicles on lanes ending at a node, by their
    /// next movement (-1 none), distance from the front bumper to the stop
    /// line (`bins`: upper edges, ascending; past the last edge = last bin
    /// + 1), stopped (< QUEUE_SPEED) or moving.
    pub fn lane_intent(&self, bins: &[f64]) -> IntentRows {
        let net = &self.net;
        let mut acc: BTreeMap<(u32, i32, u32, bool), (u32, f64)> = BTreeMap::new();
        for lane in 0..net.n_lanes() {
            let d = net.lanes.dir[lane] as usize;
            if net.dirs.exit_node[d] < 0 {
                continue;
            }
            let (line, _) = self.dir_line_and_box(d);
            for f in self.lane_footprints(lane) {
                let v = &self.pool.v[f.slot as usize];
                let dist = (line - v.pos).max(0.0);
                let b = bins.iter().position(|&e| dist <= e).unwrap_or(bins.len()) as u32;
                let e = acc.entry((lane as u32, v.next_movement, b, f.stopped)).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += f.metres;
            }
        }
        let mut r = IntentRows::default();
        for ((lane, m, b, st), (n, metres)) in acc {
            r.lane.push(lane);
            r.movement.push(m);
            r.bin.push(b);
            r.stopped.push(st);
            r.vehicles.push(n);
            r.metres.push(metres);
        }
        r
    }

    /// Per dir: length, lanes, storage (lanes × room between the upstream
    /// box and the stop line), metres taken by stopped and by moving
    /// vehicles, the longest queue from the line (queues() rule), the
    /// distance from that queue's tail to the upstream box, and the
    /// smallest free room behind the last vehicle of any lane.
    pub fn dir_stats(&self) -> DirStats {
        let net = &self.net;
        let nd = net.dirs.street.len();
        let mut o = DirStats {
            length: vec![0.0; nd],
            lanes: vec![0; nd],
            storage_m: vec![0.0; nd],
            occ_stopped_m: vec![0.0; nd],
            occ_moving_m: vec![0.0; nd],
            n_stopped: vec![0; nd],
            n_moving: vec![0; nd],
            queue_m: vec![0.0; nd],
            tail_to_upstream_m: vec![0.0; nd],
            entry_free_m: vec![0.0; nd],
        };
        for d in 0..nd {
            let nl = net.dirs.lanes[d] as usize;
            let (line, up_box) = self.dir_line_and_box(d);
            let room = (line - up_box).max(0.0);
            o.length[d] = net.dir_length(d);
            o.lanes[d] = nl as u32;
            o.storage_m[d] = room * nl as f64;
            let mut free = if nl > 0 { room } else { 0.0 };
            let first = net.dirs.lane_first[d] as usize;
            for lane in first..first + nl {
                let fps = self.lane_footprints(lane);
                let mut queued = net.dirs.exit_node[d] >= 0;
                let mut tail = line;
                let mut qlen: f64 = 0.0;
                let mut last_rear = line;
                for f in &fps {
                    let v = &self.pool.v[f.slot as usize];
                    if f.stopped {
                        o.occ_stopped_m[d] += f.metres;
                        o.n_stopped[d] += 1;
                    } else {
                        o.occ_moving_m[d] += f.metres;
                        o.n_moving[d] += 1;
                    }
                    if !v.filtering {
                        last_rear = last_rear.min(v.pos - v.length);
                    }
                    if queued && f.stopped && tail - v.pos <= QUEUE_JOIN_M {
                        tail = v.pos - v.length;
                        qlen = line - tail;
                        continue;
                    }
                    queued = false;
                }
                o.queue_m[d] = o.queue_m[d].max(qlen);
                free = free.min((last_rear - up_box).max(0.0));
            }
            o.tail_to_upstream_m[d] = (room - o.queue_m[d]).max(0.0);
            o.entry_free_m[d] = free;
        }
        o
    }
}
