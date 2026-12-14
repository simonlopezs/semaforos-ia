//! Road network as structure-of-arrays, built from fast_export.export_network.
//! Index conventions are documented in src/simulation/fast_export.py.

pub const TURN_THROUGH: u8 = 0;
pub const TURN_RIGHT: u8 = 1;
pub const TURN_LEFT: u8 = 2;
pub const TURN_UTURN: u8 = 3;
pub const ANY_TURN: u8 = 0b1111;
pub const NONE: i32 = -1;

#[derive(Default, Debug, Clone)]
pub struct Nodes {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub stop_line: Vec<f64>,
    pub ctrl: Vec<i32>,
    pub roundabout: Vec<bool>,
    pub stop_sign: Vec<bool>,
    pub border: Vec<bool>,
    pub priority_ptr: Vec<u32>,
    pub priority_idx: Vec<u32>, // streets with priority (unsignalised)
    pub mov_ptr: Vec<u32>,
    pub mov_idx: Vec<u32>, // movements through the node
    pub in_dir_ptr: Vec<u32>,
    pub in_dir_idx: Vec<u32>, // dirs ending at the node (Intersection.street_ids order)
}

#[derive(Default, Debug, Clone)]
pub struct Streets {
    pub length: Vec<f64>,
    pub start: Vec<i32>,
    pub end: Vec<i32>,
    pub bidir: Vec<bool>,
    pub lanes_per_dir: Vec<u32>,
    pub vmax: Vec<f64>,          // effective (pavement) limit, m/s
    pub posted_ms: Vec<f64>,     // posted limit, m/s (delay is measured against it)
    pub friction_mult: Vec<f64>, // pavement multiplier on μ
    pub width: Vec<f64>,
    pub bearing: Vec<f64>,
    pub poly_ptr: Vec<u32>,
    pub poly_x: Vec<f64>,
    pub poly_y: Vec<f64>,
}

/// Directed streets: d = 2*street + (0 forward, 1 backward).
#[derive(Default, Debug, Clone)]
pub struct Dirs {
    pub street: Vec<u32>,
    pub forward: Vec<bool>,
    pub entry_node: Vec<i32>,
    pub exit_node: Vec<i32>,
    pub lanes: Vec<u32>,
    pub lane_first: Vec<u32>,
    pub ctrl: Vec<i32>,  // signal seen with no next movement (-1: none)
    pub grant: Vec<u64>, // stage bitmask for that signal
}

#[derive(Default, Debug, Clone)]
pub struct Lanes {
    pub street: Vec<u32>,
    pub dir: Vec<u32>,
    pub forward: Vec<bool>,
    pub index: Vec<u32>,
    pub turn_mask: Vec<u8>,
    pub width: Vec<f64>,
    pub offset: Vec<f64>,
}

#[derive(Default, Debug, Clone)]
pub struct Movements {
    pub node: Vec<u32>,
    pub from_street: Vec<u32>,
    pub to_street: Vec<u32>,
    pub from_dir: Vec<u32>,
    pub to_dir: Vec<u32>,
    pub turn: Vec<u8>,
    pub in_heading: Vec<f64>,
    pub out_heading: Vec<f64>,
    pub entry_x: Vec<f64>,
    pub entry_y: Vec<f64>,
    pub exit_x: Vec<f64>,
    pub exit_y: Vec<f64>,
    pub ctrl: Vec<i32>,
    pub grant: Vec<u64>,
    pub conflict_ptr: Vec<u32>,
    pub conflict_idx: Vec<u32>,
}

#[derive(Default, Debug, Clone)]
pub struct Spawns {
    pub street: Vec<i32>,
    pub node: Vec<i32>,
    pub progress: Vec<f64>,
    pub lane_index: Vec<u32>,
    pub rate: Vec<f64>,
    pub kind: Vec<u8>,
    pub active: Vec<bool>,
    pub weights: Vec<f64>, // 5 per spawn, vehicle class order
}

#[derive(Default, Debug, Clone)]
pub struct Despawns {
    pub street: Vec<i32>,
    pub node: Vec<i32>,
    pub progress: Vec<f64>,
    pub capture_radius: Vec<f64>,
    pub kind: Vec<u8>,
    pub active: Vec<bool>,
}

/// Vehicle class specs (motorcycle, car, van, bus, truck).
#[derive(Default, Debug, Clone)]
pub struct VClasses {
    pub length: Vec<f64>,
    pub width: Vec<f64>,
    pub max_speed: Vec<f64>,
    pub max_acceleration: Vec<f64>,
    pub max_deceleration: Vec<f64>,
    pub emergency_deceleration: Vec<f64>,
    pub mass: Vec<f64>,
}

#[derive(Default, Debug, Clone)]
pub struct DriverTypes {
    pub name: Vec<String>,
    pub share: Vec<f64>,
    pub imp_lo: Vec<f64>,
    pub imp_hi: Vec<f64>,
    // (mean, sd) pairs, flattened
    pub stopped_gap_m: Vec<f64>,
    pub headway_s: Vec<f64>,
    pub startup_s: Vec<f64>,
    pub yellow_reaction_s: Vec<f64>,
}

/// Vehicle subclasses (population.sample_vehicle): length ~ N(mean, sd).
#[derive(Default, Debug, Clone)]
pub struct Subclasses {
    pub vclass: Vec<u8>,
    pub share: Vec<f64>,
    pub length_mean: Vec<f64>,
    pub length_sd: Vec<f64>,
}

/// Street polyline as segments (Street._geometry), for poses.
#[derive(Default, Debug, Clone)]
pub struct Geometry {
    pub seg_ptr: Vec<u32>, // per street, into the arrays below
    pub seg_start: Vec<f64>,
    pub seg_len: Vec<f64>,
    pub seg_bearing: Vec<f64>,
    pub x0: Vec<f64>,
    pub y0: Vec<f64>,
    pub dx: Vec<f64>,
    pub dy: Vec<f64>,
    /// the whole polyline lies inside the city bounds
    pub inside: Vec<bool>,
}

#[derive(Default, Debug, Clone)]
pub struct Network {
    pub nodes: Nodes,
    pub streets: Streets,
    pub dirs: Dirs,
    pub lanes: Lanes,
    pub movements: Movements,
    pub spawns: Spawns,
    pub despawns: Despawns,
    pub vclasses: VClasses,
    pub driver_types: DriverTypes,
    pub subclasses: Subclasses,
    pub bounds: [f64; 4], // min_x, min_y, max_x, max_y
    pub geom: Geometry,
    /// (from dir, to dir) → movement
    pub mov_of: std::collections::HashMap<(u32, u32), u32>,
    /// per dir, 5 masks (turn 0..3, 4 = none) of the lanes (bit = index in
    /// the dir) that allow that turn; all lanes if none does
    /// (Simulator._lane_candidates)
    pub cand_mask: Vec<u64>,
    pub dt: f64,
    pub weather_mu: f64,
    pub distraction_prob: f64,
    pub behaviour: Behaviour,
    pub route: RouteCfg,
}

/// Route choice knobs (SimulationConfig.route_*), route_choice.py.
#[derive(Debug, Clone)]
pub struct RouteCfg {
    /// navigator, planned, erratic (not normalised)
    pub shares: [f64; 3],
    pub window_s: f64,
    pub refresh_s: f64,
    pub min_gain_frac: f64,
    pub min_gain_s: f64,
    pub sigma: f64,
}

impl Default for RouteCfg {
    fn default() -> Self {
        RouteCfg { shares: [0.2, 0.7, 0.1], window_s: 180.0, refresh_s: 30.0, min_gain_frac: 0.10,
                   min_gain_s: 30.0, sigma: 0.3 }
    }
}

/// Stage 3 knobs from SimulationConfig (fast_export config group): kerb
/// stops, distraction and filtering motorcycles.
#[derive(Debug, Clone)]
pub struct Behaviour {
    /// distraction_delay_s: lognormal (median s, sigma)
    pub distraction_delay: (f64, f64),
    /// stopper_share per vehicle class (motorcycle, car, van, bus, truck)
    pub stopper_share: Vec<f64>,
    pub stopper_prob: f64,
    pub stopper_duration: (f64, f64),
    pub friction_prob: f64,
    pub friction_duration: (f64, f64),
    pub stop_min_street_m: f64,
    pub moto_filter_share: f64,
    pub moto_filter_speed: f64,
    pub moto_filter_range: f64,
    /// signal_realism.ped_conflict (A55): None = no pedestrians (the default).
    pub peds: Option<Peds>,
    /// signal_realism.ped_min_green (A54): floor of each stage's green per
    /// controller (empty = none); `Core.set_plan` never goes below it.
    pub ped_min_green: Vec<Vec<f64>>,
}

/// Pedestrians crossing the exit street of turning movements at signals.
#[derive(Debug, Clone)]
pub struct Peds {
    /// pedestrians per hour on each crosswalk (both directions)
    pub flow: f64,
    /// walk interval (s) and walking speed (m/s): the crosswalk is in use
    /// for the first walk + width / speed seconds of the green
    pub walk: f64,
    pub speed: f64,
    /// per movement: width (m) of the crosswalk it crosses on its exit street
    /// while its green runs (0 = none: through movements, unsignalised nodes)
    pub xwalk: Vec<f64>,
}

impl Default for Behaviour {
    /// SimulationConfig's defaults.
    fn default() -> Self {
        Behaviour {
            distraction_delay: (2.5, 0.5),
            stopper_share: vec![0.0, 0.05, 0.2, 0.5, 0.05],
            stopper_prob: 0.3,
            stopper_duration: (20.0, 0.6),
            friction_prob: 0.01,
            friction_duration: (30.0, 0.7),
            stop_min_street_m: 40.0,
            moto_filter_share: 0.6,
            moto_filter_speed: 4.0,
            moto_filter_range: 25.0,
            peds: None,
            ped_min_green: Vec::new(),
        }
    }
}

impl Network {
    pub fn n_lanes(&self) -> usize {
        self.lanes.street.len()
    }

    #[inline]
    pub fn lane_length(&self, lane: usize) -> f64 {
        self.streets.length[self.lanes.street[lane] as usize]
    }

    /// Distance from the end of lane `lane` back to its stop line.
    #[inline]
    pub fn stop_margin(&self, lane: usize, fallback: f64) -> f64 {
        let n = self.dirs.exit_node[self.lanes.dir[lane] as usize];
        if n >= 0 { self.nodes.stop_line[n as usize] } else { fallback }
    }

    pub fn conflicts(&self, m: usize) -> &[u32] {
        let (a, b) = (self.movements.conflict_ptr[m] as usize, self.movements.conflict_ptr[m + 1] as usize);
        &self.movements.conflict_idx[a..b]
    }

    /// movements_conflict(a, b), precomputed.
    #[inline]
    pub fn conflict(&self, a: usize, b: usize) -> bool {
        self.conflicts(a).contains(&(b as u32))
    }

    pub fn in_dirs(&self, n: usize) -> &[u32] {
        let (a, b) = (self.nodes.in_dir_ptr[n] as usize, self.nodes.in_dir_ptr[n + 1] as usize);
        &self.nodes.in_dir_idx[a..b]
    }

    pub fn priority_streets(&self, n: usize) -> &[u32] {
        let (a, b) = (self.nodes.priority_ptr[n] as usize, self.nodes.priority_ptr[n + 1] as usize);
        &self.nodes.priority_idx[a..b]
    }

    /// Street.direction_from: dir of `street` whose lanes start at `node`.
    pub fn dir_from(&self, street: usize, node: i32) -> Option<u32> {
        if self.streets.start[street] == node {
            Some(2 * street as u32)
        } else if self.streets.end[street] == node && self.streets.bidir[street] {
            Some(2 * street as u32 + 1)
        } else {
            None
        }
    }

    #[inline]
    pub fn dir_length(&self, d: usize) -> f64 {
        self.streets.length[self.dirs.street[d] as usize]
    }

    /// Lane candidates of dir `d` for `turn` (-1 = none) as a bitmask.
    #[inline]
    pub fn cands(&self, d: usize, turn: i32) -> u64 {
        self.cand_mask[d * 5 + if turn < 0 { 4 } else { turn as usize }]
    }

    /// Street.pose: centre-line point and travel heading (deg) at `pos` m
    /// from the entry of the lanes of `street` in direction `forward`.
    pub fn pose(&self, street: usize, forward: bool, pos: f64) -> (f64, f64, f64) {
        let g = &self.geom;
        let (a, b) = (g.seg_ptr[street] as usize, g.seg_ptr[street + 1] as usize);
        let l = self.streets.length[street];
        if a == b {
            let p = self.streets.poly_ptr[street + 1] as usize - 1;
            return (self.streets.poly_x[p], self.streets.poly_y[p], 0.0);
        }
        let d = (if forward { pos } else { l - pos }).clamp(0.0, l);
        let mut i = b - 1;
        while i > a && d < g.seg_start[i] {
            i -= 1;
        }
        let t = if g.seg_len[i] > 0.0 { ((d - g.seg_start[i]) / g.seg_len[i]).clamp(0.0, 1.0) } else { 0.0 };
        let h = g.seg_bearing[i];
        (g.x0[i] + g.dx[i] * t, g.y0[i] + g.dy[i] * t, if forward { h } else { (h + 180.0).rem_euclid(360.0) })
    }

    /// Derived tables: geometry, movement lookup, lane candidates.
    pub fn prepare(&mut self) {
        let ns = self.streets.length.len();
        let mut g = Geometry { seg_ptr: vec![0], ..Default::default() };
        let [x_lo, y_lo, x_hi, y_hi] = self.bounds;
        for s in 0..ns {
            let (a, b) = (self.streets.poly_ptr[s] as usize, self.streets.poly_ptr[s + 1] as usize);
            let mut acc = 0.0;
            let mut inside = true;
            for p in a..b {
                let (x, y) = (self.streets.poly_x[p], self.streets.poly_y[p]);
                inside &= x_lo <= x && x <= x_hi && y_lo <= y && y <= y_hi;
                if p + 1 < b {
                    let (dx, dy) = (self.streets.poly_x[p + 1] - x, self.streets.poly_y[p + 1] - y);
                    let len = (dx * dx + dy * dy).sqrt();
                    g.seg_start.push(acc);
                    g.seg_len.push(len);
                    g.seg_bearing.push(dy.atan2(dx).to_degrees());
                    g.x0.push(x);
                    g.y0.push(y);
                    g.dx.push(dx);
                    g.dy.push(dy);
                    acc += len;
                }
            }
            g.inside.push(inside);
            g.seg_ptr.push(g.seg_start.len() as u32);
        }
        self.geom = g;
        self.mov_of = (0..self.movements.node.len())
            .map(|m| ((self.movements.from_dir[m], self.movements.to_dir[m]), m as u32))
            .collect();
        let nd = self.dirs.street.len();
        self.cand_mask = vec![0; nd * 5];
        for d in 0..nd {
            let (first, n) = (self.dirs.lane_first[d] as usize, self.dirs.lanes[d] as usize);
            let all = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
            for t in 0..4 {
                let mut m = 0u64;
                for i in 0..n {
                    if self.lanes.turn_mask[first + i] & (1 << t) != 0 {
                        m |= 1 << i;
                    }
                }
                self.cand_mask[d * 5 + t] = if m == 0 { all } else { m };
            }
            self.cand_mask[d * 5 + 4] = all;
        }
    }

    pub fn check(&self) -> Result<(), String> {
        let ns = self.streets.length.len();
        if self.dirs.street.len() != 2 * ns {
            return Err(format!("dirs: {} for {} streets", self.dirs.street.len(), ns));
        }
        if self.nodes.in_dir_ptr.len() != self.nodes.x.len() + 1 {
            return Err("nodes.in_dir_ptr length".into());
        }
        if self.dirs.lanes.iter().any(|&n| n > 64) {
            return Err("more than 64 lanes in one direction".into());
        }
        if self.movements.conflict_ptr.len() != self.movements.node.len() + 1 {
            return Err("movements.conflict_ptr length".into());
        }
        for (l, &d) in self.lanes.dir.iter().enumerate() {
            let d = d as usize;
            let first = self.dirs.lane_first[d] as usize;
            if l < first || l >= first + self.dirs.lanes[d] as usize {
                return Err(format!("lane {l} outside its dir {d}"));
            }
        }
        Ok(())
    }
}
