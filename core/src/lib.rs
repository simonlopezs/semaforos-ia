//! semaforos_core: the simulation step in Rust (docs/nucleo-rust.md).
//!
//! Python builds the network and exports it with
//! src/simulation/fast_export.export_network; `Core(export, seed)` runs it.

pub mod follow;
pub mod network;
pub mod rng;
pub mod signal;
pub mod sim;
pub mod vehicle;

use pyo3::exceptions::{PyIndexError, PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use network::*;
use signal::{Controller, Interval, Mode};
use sim::Sim;
use vehicle::Vehicle;

fn group<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyDict>> {
    let item = d.get_item(key)?.ok_or_else(|| PyKeyError::new_err(key.to_string()))?;
    Ok(item.cast_into::<PyDict>()?)
}

fn item<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(key)?.ok_or_else(|| PyKeyError::new_err(key.to_string()))
}

macro_rules! getter {
    ($name:ident, $t:ty) => {
        fn $name(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<$t>> {
            item(d, key)?.extract::<Vec<$t>>().map_err(|e| PyValueError::new_err(format!("{key}: {e}")))
        }
    };
}
getter!(f64s, f64);
getter!(i32s, i32);
getter!(u32s, u32);
getter!(u64s, u64);
getter!(u8s, u8);
getter!(bools, bool);
getter!(strings, String);

fn parse_network(e: &Bound<'_, PyDict>) -> PyResult<(Network, Vec<Controller>, f64)> {
    let n = group(e, "nodes")?;
    let nodes = Nodes {
        x: f64s(&n, "x")?,
        y: f64s(&n, "y")?,
        stop_line: f64s(&n, "stop_line")?,
        ctrl: i32s(&n, "ctrl")?,
        roundabout: bools(&n, "roundabout")?,
        stop_sign: bools(&n, "stop_sign")?,
        border: bools(&n, "border")?,
        priority_ptr: u32s(&n, "priority_ptr")?,
        priority_idx: u32s(&n, "priority_idx")?,
        mov_ptr: u32s(&n, "mov_ptr")?,
        mov_idx: u32s(&n, "mov_idx")?,
    };
    let s = group(e, "streets")?;
    let streets = Streets {
        length: f64s(&s, "length")?,
        start: i32s(&s, "start")?,
        end: i32s(&s, "end")?,
        bidir: bools(&s, "bidir")?,
        lanes_per_dir: u32s(&s, "lanes_per_dir")?,
        vmax: f64s(&s, "vmax")?,
        posted_ms: f64s(&s, "posted_ms")?,
        friction_mult: f64s(&s, "friction_mult")?,
        width: f64s(&s, "width")?,
        bearing: f64s(&s, "bearing")?,
        poly_ptr: u32s(&s, "poly_ptr")?,
        poly_x: f64s(&s, "poly_x")?,
        poly_y: f64s(&s, "poly_y")?,
    };
    let d = group(e, "dirs")?;
    let dirs = Dirs {
        street: u32s(&d, "street")?,
        forward: bools(&d, "forward")?,
        entry_node: i32s(&d, "entry_node")?,
        exit_node: i32s(&d, "exit_node")?,
        lanes: u32s(&d, "lanes")?,
        lane_first: u32s(&d, "lane_first")?,
        ctrl: i32s(&d, "ctrl")?,
        grant: u64s(&d, "grant")?,
    };
    let l = group(e, "lanes")?;
    let lanes = Lanes {
        street: u32s(&l, "street")?,
        dir: u32s(&l, "dir")?,
        forward: bools(&l, "forward")?,
        index: u32s(&l, "index")?,
        turn_mask: u8s(&l, "turn_mask")?,
        width: f64s(&l, "width")?,
        offset: f64s(&l, "offset")?,
    };
    let m = group(e, "movements")?;
    let movements = Movements {
        node: u32s(&m, "node")?,
        from_street: u32s(&m, "from_street")?,
        to_street: u32s(&m, "to_street")?,
        from_dir: u32s(&m, "from_dir")?,
        to_dir: u32s(&m, "to_dir")?,
        turn: u8s(&m, "turn")?,
        in_heading: f64s(&m, "in_heading")?,
        out_heading: f64s(&m, "out_heading")?,
        entry_x: f64s(&m, "entry_x")?,
        entry_y: f64s(&m, "entry_y")?,
        exit_x: f64s(&m, "exit_x")?,
        exit_y: f64s(&m, "exit_y")?,
        ctrl: i32s(&m, "ctrl")?,
        grant: u64s(&m, "grant")?,
        conflict_ptr: u32s(&m, "conflict_ptr")?,
        conflict_idx: u32s(&m, "conflict_idx")?,
    };
    let sp = group(e, "spawns")?;
    let spawns = Spawns {
        street: i32s(&sp, "street")?,
        node: i32s(&sp, "node")?,
        progress: f64s(&sp, "progress")?,
        lane_index: u32s(&sp, "lane_index")?,
        rate: f64s(&sp, "rate")?,
        kind: u8s(&sp, "kind")?,
        active: bools(&sp, "active")?,
        weights: f64s(&sp, "weights")?,
    };
    let dp = group(e, "despawns")?;
    let despawns = Despawns {
        street: i32s(&dp, "street")?,
        node: i32s(&dp, "node")?,
        progress: f64s(&dp, "progress")?,
        capture_radius: f64s(&dp, "capture_radius")?,
        kind: u8s(&dp, "kind")?,
        active: bools(&dp, "active")?,
    };
    let vc = group(e, "vclasses")?;
    let vclasses = VClasses {
        length: f64s(&vc, "length")?,
        width: f64s(&vc, "width")?,
        max_speed: f64s(&vc, "max_speed")?,
        max_acceleration: f64s(&vc, "max_acceleration")?,
        max_deceleration: f64s(&vc, "max_deceleration")?,
        emergency_deceleration: f64s(&vc, "emergency_deceleration")?,
        mass: f64s(&vc, "mass")?,
    };
    let dt_ = group(e, "driver_types")?;
    let driver_types = DriverTypes {
        name: strings(&dt_, "name")?,
        share: f64s(&dt_, "share")?,
        imp_lo: f64s(&dt_, "imp_lo")?,
        imp_hi: f64s(&dt_, "imp_hi")?,
        stopped_gap_m: f64s(&dt_, "stopped_gap_m")?,
        headway_s: f64s(&dt_, "headway_s")?,
        startup_s: f64s(&dt_, "startup_s")?,
        yellow_reaction_s: f64s(&dt_, "yellow_reaction_s")?,
    };
    let cfg = group(e, "config")?;
    let net = Network {
        nodes,
        streets,
        dirs,
        lanes,
        movements,
        spawns,
        despawns,
        vclasses,
        driver_types,
        dt: item(&cfg, "dt")?.extract()?,
        weather_mu: item(&cfg, "weather_mu")?.extract()?,
        distraction_prob: item(&cfg, "distraction_prob")?.extract()?,
    };
    net.check().map_err(PyValueError::new_err)?;
    let time: f64 = item(&cfg, "time")?.extract()?;

    let c = group(e, "controllers")?;
    let node = u32s(&c, "node")?;
    let yellow = f64s(&c, "yellow")?;
    let all_red = f64s(&c, "all_red")?;
    let offset = f64s(&c, "offset")?;
    let mode = u8s(&c, "mode")?;
    let grp = i32s(&c, "group")?;
    let cur = u32s(&c, "current_stage")?;
    let interval = i32s(&c, "interval")?;
    let tin = f64s(&c, "time_in_interval")?;
    let target = i32s(&c, "target_stage")?;
    let req = i32s(&c, "requested_stage")?;
    let switches = u64s(&c, "switches")?;
    let ptr = u32s(&c, "stage_ptr")?;
    let fixed = f64s(&c, "fixed_green")?;
    let ming = f64s(&c, "min_green")?;
    let maxg = f64s(&c, "max_green")?;
    let opt = |x: i32| if x < 0 { None } else { Some(x as usize) };
    let controllers = (0..node.len())
        .map(|k| {
            let (a, b) = (ptr[k] as usize, ptr[k + 1] as usize);
            Controller {
                node: node[k],
                fixed_green: fixed[a..b].to_vec(),
                min_green: ming[a..b].to_vec(),
                max_green: maxg[a..b].to_vec(),
                yellow: yellow[k],
                all_red: all_red[k],
                offset: offset[k],
                mode: if mode[k] == 1 { Mode::External } else { Mode::Fixed },
                group: grp[k],
                current_stage: cur[k] as usize,
                interval: Interval::from_code(interval[k] as i64),
                time_in_interval: tin[k],
                target_stage: opt(target[k]),
                requested_stage: opt(req[k]),
                switches: switches[k],
            }
        })
        .collect();
    Ok((net, controllers, time))
}

/// One simulation in Rust.
#[pyclass(module = "semaforos_core")]
pub struct Core {
    sim: Sim,
}

#[pymethods]
impl Core {
    /// `export`: fast_export.export_network(sim). The controllers start in
    /// the state they had in the exported simulator (offset already applied).
    #[new]
    #[pyo3(signature = (export, seed = 0))]
    fn new(export: &Bound<'_, PyDict>, seed: u64) -> PyResult<Self> {
        let (net, controllers, time) = parse_network(export)?;
        Ok(Core { sim: Sim::new(net, controllers, seed, time) })
    }

    /// Advance `seconds` in fixed steps of config.dt (at least one).
    fn step(&mut self, py: Python<'_>, seconds: f64) {
        let sim = &mut self.sim;
        py.detach(|| sim.step(seconds));
    }

    /// Put a vehicle on `lane` (global index) with its front at `pos` m from
    /// the lane entry. `params` (fast_export.vehicle_params keys) override
    /// a vehicle and driver sampled from the population. Returns its serial.
    #[pyo3(signature = (lane, pos, speed = 0.0, vclass = 1, params = None))]
    fn inject(&mut self, lane: usize, pos: f64, speed: f64, vclass: u8,
              params: Option<&Bound<'_, PyDict>>) -> PyResult<u64> {
        if vclass as usize >= self.sim.net.vclasses.length.len() {
            return Err(PyValueError::new_err("vclass out of range"));
        }
        let serial = self.sim.next_serial;
        let mut v = Vehicle::sample(&mut self.sim.rng, serial, vclass, &self.sim.net);
        if let Some(p) = params {
            for (k, val) in p.iter() {
                let key: String = k.extract()?;
                if key == "vclass" {
                    continue;
                }
                let x: f64 = val.extract()?;
                let d = &mut v.driver;
                match key.as_str() {
                    "length" => v.length = x,
                    "max_speed" => v.max_speed = x,
                    "max_acceleration" => v.max_acceleration = x,
                    "emergency_deceleration" => v.emergency_deceleration = x,
                    "mass" => v.mass = x,
                    "desired_speed_factor" => v.desired_speed_factor = x,
                    "impulsivity" => d.impulsivity = x,
                    "acceleration_usage" => d.acceleration_usage = x,
                    "comfortable_deceleration" => d.comfortable_deceleration = x,
                    "time_headway" => d.time_headway = x,
                    "min_gap" => d.min_gap = x,
                    "startup_delay" => d.startup_delay = x,
                    "reaction_time" => d.reaction_time = x,
                    "yellow_reaction" => d.yellow_reaction = x,
                    "yellow_light_behavior" => d.yellow_light_behavior = x,
                    "traffic_light_compliance" => d.traffic_light_compliance = x,
                    "speed_compliance" => d.speed_compliance = x,
                    "speed_excess_factor" => d.speed_excess_factor = x,
                    "gap_acceptance" => d.gap_acceptance = x,
                    "aggression" => d.aggression = x,
                    "attention" => d.attention = x,
                    _ => return Err(PyKeyError::new_err(format!("unknown vehicle param {key}"))),
                }
            }
        }
        self.sim.inject(v, lane, pos, speed).map_err(PyIndexError::new_err)
    }

    /// Alive vehicles, lane by lane (front first): dict of lists.
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (mut serial, mut lane, mut pos, mut speed, mut acc, mut length) =
            (vec![], vec![], vec![], vec![], vec![], vec![]);
        for (l, list) in self.sim.lanes.iter().enumerate() {
            for &s in list {
                let v = &self.sim.pool.v[s as usize];
                serial.push(v.serial);
                lane.push(l as u32);
                pos.push(v.pos);
                speed.push(v.speed);
                acc.push(v.acc);
                length.push(v.length);
            }
        }
        let d = PyDict::new(py);
        d.set_item("serial", serial)?;
        d.set_item("lane", lane)?;
        d.set_item("pos", pos)?;
        d.set_item("speed", speed)?;
        d.set_item("acc", acc)?;
        d.set_item("length", length)?;
        Ok(d)
    }

    /// (lane, pos, speed, acc) of a vehicle, None once it left.
    fn vehicle(&self, serial: u64) -> Option<(u32, f64, f64, f64)> {
        let s = *self.sim.slot_of.get(&serial)?;
        let v = &self.sim.pool.v[s as usize];
        Some((v.lane, v.pos, v.speed, v.acc))
    }

    /// Per controller: (current stage, interval 0 green/1 yellow/2 all-red, time in interval).
    fn signals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let items: Vec<(usize, u8, f64)> = self
            .sim
            .controllers
            .iter()
            .map(|c| (c.current_stage, c.interval as u8, c.time_in_interval))
            .collect();
        PyList::new(py, items)
    }

    fn request_stage(&mut self, controller: usize, stage: usize) -> PyResult<()> {
        let c = self.sim.controllers.get_mut(controller).ok_or_else(|| PyIndexError::new_err("controller"))?;
        c.request_stage(stage).map_err(PyIndexError::new_err)
    }

    /// External control on every controller (True) or back to fixed time.
    fn set_external(&mut self, external: bool) {
        for c in self.sim.controllers.iter_mut() {
            c.mode = if external { Mode::External } else { Mode::Fixed };
        }
    }

    fn min_gap(&self) -> f64 {
        self.sim.min_gap()
    }

    #[getter]
    fn time(&self) -> f64 {
        self.sim.time
    }
    #[getter]
    fn n_vehicles(&self) -> usize {
        self.sim.pool.alive
    }
    #[getter]
    fn n_lanes(&self) -> usize {
        self.sim.lanes.len()
    }
    #[getter]
    fn exits(&self) -> u64 {
        self.sim.exits
    }
    #[getter]
    fn overlap_corrections(&self) -> u64 {
        self.sim.overlap_corrections
    }
    #[getter]
    fn vehicle_steps(&self) -> u64 {
        self.sim.vehicle_steps
    }
}

#[pymodule]
fn semaforos_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Core>()?;
    Ok(())
}
