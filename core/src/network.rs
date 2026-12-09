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
    pub dt: f64,
    pub weather_mu: f64,
    pub distraction_prob: f64,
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

    pub fn check(&self) -> Result<(), String> {
        let ns = self.streets.length.len();
        if self.dirs.street.len() != 2 * ns {
            return Err(format!("dirs: {} for {} streets", self.dirs.street.len(), ns));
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
