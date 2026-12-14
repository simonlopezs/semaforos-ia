//! Traffic measures: port of src/simulation/metrics.py (TrafficMetrics).
//! Approaches are keyed by dir (Python: (intersection the dir leads to,
//! street)). Definitions are in metrics.py; the numbers here follow them
//! step by step.

use crate::sim::Sim;

pub const QUEUE_SPEED: f64 = 1.5;
pub const QUEUE_JOIN_M: f64 = 12.0;
pub const STOP_SPEED: f64 = 0.1;
pub const MOVING_SPEED: f64 = 2.0;
pub const APPROACH_RANGE_M: f64 = 150.0;

#[derive(Default, Debug, Clone)]
pub struct Metrics {
    // per dir (approach)
    pub ap_delay: Vec<f64>,
    pub ap_stops: Vec<u64>,
    pub ap_arrivals: Vec<u64>,
    pub ap_arrivals_turn: Vec<u64>, // 4 per dir (through, right, left, u-turn)
    pub ap_spillback: Vec<f64>,
    /// per dir: vehicles aborted by the trip timeout while on it
    pub ap_aborted: Vec<u64>,
    /// aborted for leaving the map (not the timeout)
    pub aborted_offmap: u64,
    /// trip time and optimal time of the aborted trips (they are also in trips_*)
    pub aborted_real_s: f64,
    pub aborted_opt_s: f64,
    pub total_delay_s: f64,
    pub total_stops: u64,
    pub completed_delay_s: f64,
    pub completed_trips: u64,
    // TTI
    pub trips_real_s: f64,
    pub trips_opt_s: f64,
    pub trips_ratio_sum: f64,
    pub trips_n: u64,
    pub window_ratios: Vec<f64>,
    pub since_sample: f64,
    /// cumulative values at the previous window() (WINDOW_CUMULATIVE order)
    pub last_window: [f64; 14],
}

/// Queue on one approach (metrics.queues()).
#[derive(Default, Debug, Clone, Copy)]
pub struct Queue {
    pub vehicles: u32,
    pub length_m: f64,
    pub approaching: u32,
    pub spillback: bool,
}

/// Keys of TrafficMetrics.snapshot() (plus the abort bookkeeping); the
/// cumulative ones are those window() differences.
pub const WINDOW_CUMULATIVE: [&str; 14] = [
    "time_s", "completed_trips", "aborted_trips", "total_delay_s", "total_stops",
    "entry_wait_s", "spillback_s", "trips_real_s", "trips_opt_s", "trips_ratio_sum", "trips_n",
    "aborted_offmap", "aborted_real_s", "aborted_opt_s",
];

impl Metrics {
    pub fn new(n_dirs: usize) -> Metrics {
        Metrics {
            ap_delay: vec![0.0; n_dirs],
            ap_stops: vec![0; n_dirs],
            ap_arrivals: vec![0; n_dirs],
            ap_arrivals_turn: vec![0; 4 * n_dirs],
            ap_spillback: vec![0.0; n_dirs],
            ap_aborted: vec![0; n_dirs],
            ..Default::default()
        }
    }

    /// TrafficMetrics.on_trip_timed: a trip ended (arrived or aborted).
    pub fn trip_timed(&mut self, now: f64, requested_at: f64, opt: f64) {
        if opt <= 0.0 {
            return;
        }
        let real = now - requested_at;
        self.trips_real_s += real;
        self.trips_opt_s += opt;
        self.trips_ratio_sum += real / opt;
        self.trips_n += 1;
        self.window_ratios.push(real / opt);
    }
}

impl Sim {
    /// TrafficMetrics.queues(): per dir ending at a node.
    pub fn queues(&self) -> Vec<Queue> {
        let net = &self.net;
        let nd = net.dirs.street.len();
        let mut out = vec![Queue::default(); nd];
        for d in 0..nd {
            let node = net.dirs.exit_node[d];
            if node < 0 {
                continue;
            }
            let q = &mut out[d];
            let line = net.dir_length(d) - net.nodes.stop_line[node as usize];
            let up = net.dirs.entry_node[d];
            let up_box = if up >= 0 { net.nodes.stop_line[up as usize] } else { 0.0 };
            let first = net.dirs.lane_first[d] as usize;
            for lane in first..first + net.dirs.lanes[d] as usize {
                let (mut n, mut length) = (0u32, 0.0);
                let mut queued = true;
                let mut tail = line;
                for &s in &self.lanes[lane] {
                    let v = &self.pool.v[s as usize];
                    if v.box_movement >= 0 && net.movements.node[v.box_movement as usize] as i32 == node {
                        continue; // already crossing
                    }
                    if queued && v.speed < QUEUE_SPEED && tail - v.pos <= QUEUE_JOIN_M {
                        n += 1;
                        tail = v.pos - v.length;
                        length = line - tail;
                        continue;
                    }
                    queued = false;
                    if line - v.pos < APPROACH_RANGE_M {
                        q.approaching += 1;
                    }
                }
                q.vehicles += n;
                q.length_m = q.length_m.max(length);
                if n > 0 && length >= line - up_box - 1.0 {
                    q.spillback = true;
                }
            }
        }
        out
    }

    /// TrafficMetrics.on_step: spillback time, sampled about each second.
    pub fn metrics_on_step(&mut self, dt: f64) {
        self.metrics.since_sample += dt;
        if self.metrics.since_sample < 1.0 {
            return;
        }
        let qs = self.queues();
        let m = &mut self.metrics;
        for (d, q) in qs.iter().enumerate() {
            if q.spillback {
                m.ap_spillback[d] += m.since_sample;
            }
        }
        m.since_sample = 0.0;
    }

    /// Requests waiting beyond the physical entry queue (MAX_ENTRY_QUEUE):
    /// virtual, but their wait counts like any other.
    pub fn virtual_backlog(&self) -> u64 {
        let cap = crate::spawn::MAX_ENTRY_QUEUE as usize;
        self.entries.iter().map(|q| q.due.len().saturating_sub(cap) as u64).sum()
    }

    /// Simulator.entry_wait_pending_s
    pub fn entry_wait_pending_s(&self) -> f64 {
        self.entries.iter().flat_map(|q| q.due.iter()).map(|t| self.time - t).sum()
    }

    /// TrafficMetrics.tti: (tti_total, tti_mean) of every trip so far; with
    /// `unfinished`, also the vehicles under way and those waiting to enter.
    pub fn tti(&self, unfinished: bool) -> (f64, f64) {
        let m = &self.metrics;
        let (mut real, mut opt, mut rsum, mut n) = (m.trips_real_s, m.trips_opt_s, m.trips_ratio_sum, m.trips_n);
        if unfinished {
            let (r, o, rs, k) = self.unfinished_sums();
            real += r;
            opt += o;
            rsum += rs;
            n += k;
        }
        (if opt > 0.0 { real / opt } else { 0.0 }, if n > 0 { rsum / n as f64 } else { 0.0 })
    }

    /// (real, optimal, Σ ratio, n) of the vehicles under way and the
    /// requests still waiting to enter (their wait is real time, virtual
    /// ones included).
    fn unfinished_sums(&self) -> (f64, f64, f64, u64) {
        let (mut real, mut opt, mut rsum, mut n) = (0.0, 0.0, 0.0, 0u64);
        for v in self.pool.v.iter().filter(|v| v.alive) {
            if v.total_distance <= 0.0 || v.optimal_time <= 0.0 {
                continue;
            }
            let o = v.optimal_time * (v.distance / v.total_distance).min(1.0);
            let r = self.time - v.requested_at;
            real += r;
            opt += o;
            if o > 1.0 {
                rsum += r / o;
                n += 1;
            }
        }
        real += self.entry_wait_pending_s();
        (real, opt, rsum, n)
    }

    /// TrafficMetrics.snapshot(): (key, value) in Python's order.
    pub fn snapshot(&self) -> Vec<(&'static str, f64)> {
        let m = &self.metrics;
        let trips = m.completed_trips as f64;
        let queued: u32 = self.queues().iter().map(|q| q.vehicles).sum();
        vec![
            ("time_s", self.time),
            ("vehicles", self.pool.alive as f64),
            ("completed_trips", trips),
            ("aborted_trips", self.aborted as f64),
            ("total_delay_s", m.total_delay_s),
            ("total_stops", m.total_stops as f64),
            ("avg_delay_per_trip_s", if trips > 0.0 { m.completed_delay_s / trips } else { 0.0 }),
            ("entry_wait_s", self.entry_wait_s),
            ("entry_backlog", self.entry_backlog as f64),
            ("virtual_backlog", self.virtual_backlog() as f64),
            ("requests", self.requests as f64),
            ("requests_served", self.requests_served as f64),
            ("requests_unroutable", self.requests_unroutable as f64),
            ("spillback_s", m.ap_spillback.iter().sum()),
            ("queued_vehicles", queued as f64),
            ("trips_real_s", m.trips_real_s),
            ("trips_opt_s", m.trips_opt_s),
            ("trips_ratio_sum", m.trips_ratio_sum),
            ("trips_n", m.trips_n as f64),
            ("aborted_offmap", m.aborted_offmap as f64),
            ("aborted_real_s", m.aborted_real_s),
            ("aborted_opt_s", m.aborted_opt_s),
        ]
    }

    /// TrafficMetrics.window(): change of the cumulative measures since the
    /// previous call, the rest as now, plus the TTI and PTI of the trips
    /// that ended in the window.
    pub fn window(&mut self) -> Vec<(&'static str, f64)> {
        let snap = self.snapshot();
        let mut out = Vec::with_capacity(snap.len() + 3);
        let mut cum = [0.0; 14];
        for (k, val) in snap {
            if let Some(i) = WINDOW_CUMULATIVE.iter().position(|&c| c == k) {
                cum[i] = val;
                out.push((k, val - self.metrics.last_window[i]));
            } else {
                out.push((k, val));
            }
        }
        self.metrics.last_window = cum;
        let get = |k: &str| out.iter().find(|(x, _)| *x == k).map_or(0.0, |p| p.1);
        let (real, opt, rsum, n) = (get("trips_real_s"), get("trips_opt_s"), get("trips_ratio_sum"), get("trips_n"));
        let (ar, ao) = (get("aborted_real_s"), get("aborted_opt_s"));
        out.push(("tti_total", if opt > 0.0 { real / opt } else { 0.0 }));
        out.push(("tti_mean", if n > 0.0 { rsum / n } else { 0.0 }));
        // TTI B of the trips that reached their destination (aborts out)
        out.push(("tti_completed", if opt - ao > 0.0 { (real - ar) / (opt - ao) } else { 0.0 }));
        // the same with what has not ended (under way + waiting to enter):
        // a plan cannot look good by leaving trips unfinished
        let (ur, uo, us, un) = self.unfinished_sums();
        let (real, opt) = (real + ur, opt + uo);
        out.push(("tti_total_open", if opt > 0.0 { real / opt } else { 0.0 }));
        out.push(("tti_mean_open", if n + un as f64 > 0.0 { (rsum + us) / (n + un as f64) } else { 0.0 }));
        let mut r = std::mem::take(&mut self.metrics.window_ratios);
        r.sort_by(|a, b| a.total_cmp(b));
        let pti = if r.is_empty() { 0.0 } else { r[(r.len() - 1).min((0.95 * r.len() as f64) as usize)] };
        out.push(("pti", pti));
        out
    }
}
