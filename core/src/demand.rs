//! Travel demand: port of src/simulation/demand.py (DemandModel) as it runs
//! every step: arrivals per entry point (Bernoulli approximation of
//! Poisson), the hourly origin-destination table of eod_demand.py or the
//! time-of-day profile, `frozen_hour` (static scenario), `traffic_level`,
//! and the choice of destination. Everything precomputed comes from
//! fast_export.export_demand; here only the draws.

use std::collections::VecDeque;

use crate::rng::Rng;

pub const KIND_BORDER: u8 = 0;

/// One hour of the OD table: per spawn, despawn indices and weights (veh/h).
#[derive(Default, Debug, Clone)]
pub struct HourTable {
    pub ptr: Vec<u32>, // n_spawns + 1
    pub idx: Vec<u32>,
    pub w: Vec<f64>,
    pub row_rate: Vec<f64>, // per spawn: Σ w (veh/h)
}

impl HourTable {
    #[inline]
    pub fn row(&self, sp: usize) -> (&[u32], &[f64]) {
        let (a, b) = (self.ptr[sp] as usize, self.ptr[sp + 1] as usize);
        (&self.idx[a..b], &self.w[a..b])
    }
}

#[derive(Default, Debug, Clone)]
pub struct Demand {
    pub start_hour: f64,
    pub frozen_hour: Option<f64>,
    /// time-of-day profile (hour, multiplier), sorted
    pub profile: Vec<(f64, f64)>,
    /// hour 0–23 → table (None: no trips that hour); empty = no table
    pub tables: Vec<Option<HourTable>>,
    pub has_table: bool,
    pub traffic_level: f64,
    pub max_vehicles: usize,
    // per spawn point
    pub sp_x: Vec<f64>,
    pub sp_y: Vec<f64>,
    /// city-border entry at a node: 0 forward from 1 % of the street,
    /// 1 backward, -1 a random direction at `progress`
    pub sp_border_dir: Vec<i8>,
    pub sp_exit_share: Vec<f64>,
    pub sp_hourly: Vec<f64>, // 24 per spawn
    pub sp_target_ptr: Vec<u32>,
    pub sp_target_idx: Vec<u32>,
    pub sp_odw_ptr: Vec<u32>,
    pub sp_odw_idx: Vec<u32>,
    pub sp_odw_w: Vec<f64>,
    // per despawn point
    pub dp_x: Vec<f64>,
    pub dp_y: Vec<f64>,
}

impl Demand {
    pub fn hour_at(&self, t: f64) -> f64 {
        match self.frozen_hour {
            Some(h) => h.rem_euclid(24.0),
            None => (self.start_hour + t / 3600.0).rem_euclid(24.0),
        }
    }

    /// DemandModel._hour_blend: (h0, h1, weight of h1).
    pub fn hour_blend(&self, t: f64) -> (usize, usize, f64) {
        let x = self.hour_at(t) - 0.5;
        let f = x.floor();
        let h0 = (f as i64).rem_euclid(24) as usize;
        (h0, (h0 + 1) % 24, x - f)
    }

    pub fn multiplier(&self, t: f64) -> f64 {
        let h = self.hour_at(t);
        let pts = &self.profile;
        if pts.is_empty() {
            return 1.0;
        }
        if h <= pts[0].0 {
            return pts[0].1;
        }
        for w in pts.windows(2) {
            let ((h0, m0), (h1, m1)) = (w[0], w[1]);
            if h0 <= h && h <= h1 {
                return if h1 == h0 { m0 } else { m0 + (m1 - m0) * (h - h0) / (h1 - h0) };
            }
        }
        pts[pts.len() - 1].1
    }

    fn row_rate(&self, h: usize, sp: usize) -> f64 {
        self.tables[h].as_ref().map_or(0.0, |t| t.row_rate[sp])
    }

    /// DemandModel.rate_per_s (spawn_rate in veh/min for the profile mode).
    pub fn rate_per_s(&self, sp: usize, spawn_rate: f64, t: f64) -> f64 {
        let hour = self.hour_at(t) as usize % 24;
        let local = self.sp_hourly[sp * 24 + hour];
        if self.has_table {
            let (h0, h1, a) = self.hour_blend(t);
            let r = (1.0 - a) * self.row_rate(h0, sp) + a * self.row_rate(h1, sp);
            return r / 3600.0 * self.traffic_level * local;
        }
        spawn_rate / 60.0 * self.traffic_level * self.multiplier(t) * local
    }

    /// DemandModel.arrivals
    pub fn arrivals(&self, sp: usize, spawn_rate: f64, t: f64, dt: f64, rng: &mut Rng) -> u32 {
        let p = self.rate_per_s(sp, spawn_rate, t) * dt;
        if p <= 0.0 {
            return 0;
        }
        let mut n = p as u32;
        if rng.random() < p - n as f64 {
            n += 1;
        }
        n
    }
}

/// Entry queue of one spawn point (Simulator._spawn_accum, _due,
/// _spawn_retry_at).
#[derive(Default, Debug, Clone)]
pub struct EntryQueue {
    pub accum: f64,
    pub due: VecDeque<f64>,
    pub retry_at: f64,
}

/// Uniform index (Python's rng.choice).
#[inline]
pub fn choice(rng: &mut Rng, n: usize) -> usize {
    ((rng.random() * n as f64) as usize).min(n.saturating_sub(1))
}
