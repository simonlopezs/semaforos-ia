//! semaforos_core: the simulation step in Rust (docs/nucleo-rust.md).
//!
//! Python builds the network and exports it with
//! src/simulation/fast_export.export_network; `Core(export, seed)` runs it.

pub mod demand;
pub mod follow;
pub mod metrics;
pub mod mini_physics;
pub mod network;
pub mod probe;
pub mod rng;
pub mod router;
pub mod signal;
pub mod sim;
pub mod spawn;
pub mod vehicle;

use pyo3::exceptions::{PyIndexError, PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use demand::{Demand, HourTable};
use network::*;
use signal::{Controller, Interval, Mode, Sync};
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

fn pair(d: &Bound<'_, PyDict>, key: &str) -> PyResult<(f64, f64)> {
    let v = f64s(d, key)?;
    if v.len() != 2 {
        return Err(PyValueError::new_err(format!("{key}: expected (median, sigma)")));
    }
    Ok((v[0], v[1]))
}

fn parse_behaviour(cfg: &Bound<'_, PyDict>) -> PyResult<Behaviour> {
    let x = |k: &str| -> PyResult<f64> { item(cfg, k)?.extract() };
    let stopper_share = f64s(cfg, "stopper_share")?;
    if stopper_share.len() != 5 {
        return Err(PyValueError::new_err("stopper_share: one per vehicle class"));
    }
    Ok(Behaviour {
        distraction_delay: pair(cfg, "distraction_delay_s")?,
        stopper_share,
        stopper_prob: x("stopper_prob_per_street")?,
        stopper_duration: pair(cfg, "stopper_duration_s")?,
        friction_prob: x("friction_prob_per_street")?,
        friction_duration: pair(cfg, "friction_duration_s")?,
        stop_min_street_m: x("stop_min_street_m")?,
        moto_filter_share: x("moto_filter_share")?,
        moto_filter_speed: x("moto_filter_speed_ms")?,
        moto_filter_range: x("moto_filter_range_m")?,
        peds: parse_peds(cfg)?,
        ped_min_green: match cfg.get_item("ped_min_green")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        },
    })
}

/// signal_realism.ped_conflict, exported by fast_export as config["peds"]
/// (absent or None = off).
fn parse_peds(cfg: &Bound<'_, PyDict>) -> PyResult<Option<Peds>> {
    let Some(p) = cfg.get_item("peds")? else { return Ok(None) };
    if p.is_none() {
        return Ok(None);
    }
    let p = p.cast_into::<PyDict>()?;
    let x = |k: &str| -> PyResult<f64> { item(&p, k)?.extract() };
    Ok(Some(Peds { flow: x("flow")?, walk: x("walk")?, speed: x("speed")?, xwalk: f64s(&p, "xwalk")? }))
}

fn parse_route(cfg: &Bound<'_, PyDict>) -> PyResult<RouteCfg> {
    let x = |k: &str| -> PyResult<f64> { item(cfg, k)?.extract() };
    let shares: std::collections::HashMap<String, f64> = item(cfg, "route_profile_shares")?.extract()?;
    let g = |k: &str| shares.get(k).copied().unwrap_or(0.0);
    Ok(RouteCfg {
        shares: [g("navigator"), g("planned"), g("erratic")],
        window_s: x("route_info_window_s")?,
        refresh_s: x("route_refresh_s")?,
        min_gain_frac: x("route_min_gain_frac")?,
        min_gain_s: x("route_min_gain_s")?,
        sigma: x("route_erratic_sigma")?,
    })
}

/// fast_export.export_demand's group (None: no autonomous demand).
fn parse_demand(e: &Bound<'_, PyDict>, n_spawns: usize) -> PyResult<Option<Demand>> {
    let Some(d) = e.get_item("demand")? else { return Ok(None) };
    if d.is_none() {
        return Ok(None);
    }
    let d = d.cast_into::<PyDict>()?;
    let x = |k: &str| -> PyResult<f64> { item(&d, k)?.extract() };
    let frozen: Option<f64> = item(&d, "frozen_hour")?.extract()?;
    let ph = f64s(&d, "profile_h")?;
    let pm = f64s(&d, "profile_m")?;
    let mut tables: Vec<Option<HourTable>> = vec![None; 24];
    let tl = item(&d, "tables")?.cast_into::<PyList>()?;
    for t in tl.iter() {
        let t = t.cast_into::<PyDict>()?;
        let h: usize = item(&t, "hour")?.extract()?;
        let ptr = u32s(&t, "ptr")?;
        let w = f64s(&t, "w")?;
        if ptr.len() != n_spawns + 1 || h >= 24 {
            return Err(PyValueError::new_err("demand.tables: one row per spawn point"));
        }
        let row_rate = (0..n_spawns).map(|k| w[ptr[k] as usize..ptr[k + 1] as usize].iter().sum()).collect();
        tables[h] = Some(HourTable { ptr, idx: u32s(&t, "idx")?, w, row_rate });
    }
    let dem = Demand {
        start_hour: x("start_hour")?,
        frozen_hour: frozen,
        profile: ph.into_iter().zip(pm).collect(),
        tables,
        has_table: item(&d, "table")?.extract()?,
        traffic_level: x("traffic_level")?,
        max_vehicles: item(&d, "max_vehicles")?.extract()?,
        sp_x: f64s(&d, "sp_x")?,
        sp_y: f64s(&d, "sp_y")?,
        sp_border_dir: i32s(&d, "sp_border_dir")?.into_iter().map(|v| v as i8).collect(),
        sp_exit_share: f64s(&d, "sp_exit_share")?,
        sp_hourly: f64s(&d, "sp_hourly")?,
        sp_target_ptr: u32s(&d, "sp_target_ptr")?,
        sp_target_idx: u32s(&d, "sp_target_idx")?,
        sp_odw_ptr: u32s(&d, "sp_odw_ptr")?,
        sp_odw_idx: u32s(&d, "sp_odw_idx")?,
        sp_odw_w: f64s(&d, "sp_odw_w")?,
        dp_x: f64s(&d, "dp_x")?,
        dp_y: f64s(&d, "dp_y")?,
    };
    if dem.sp_x.len() != n_spawns || dem.sp_hourly.len() != 24 * n_spawns || dem.sp_target_ptr.len() != n_spawns + 1
        || dem.sp_odw_ptr.len() != n_spawns + 1
    {
        return Err(PyValueError::new_err("demand: per-spawn arrays of the wrong length"));
    }
    Ok(Some(dem))
}

fn parse_network(e: &Bound<'_, PyDict>) -> PyResult<(Network, Vec<Controller>, f64, Option<Demand>)> {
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
        in_dir_ptr: u32s(&n, "in_dir_ptr")?,
        in_dir_idx: u32s(&n, "in_dir_idx")?,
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
    let sc = group(e, "subclasses")?;
    let subclasses = Subclasses {
        vclass: u8s(&sc, "vclass")?,
        share: f64s(&sc, "share")?,
        length_mean: f64s(&sc, "length_mean")?,
        length_sd: f64s(&sc, "length_sd")?,
    };
    let cfg = group(e, "config")?;
    let b: Vec<f64> = item(&cfg, "bounds")?.extract()?;
    if b.len() != 4 {
        return Err(PyValueError::new_err("config.bounds"));
    }
    let mut net = Network {
        nodes,
        streets,
        dirs,
        lanes,
        movements,
        spawns,
        despawns,
        vclasses,
        driver_types,
        subclasses,
        bounds: [b[0], b[1], b[2], b[3]],
        dt: item(&cfg, "dt")?.extract()?,
        weather_mu: item(&cfg, "weather_mu")?.extract()?,
        distraction_prob: item(&cfg, "distraction_prob")?.extract()?,
        behaviour: parse_behaviour(&cfg)?,
        route: parse_route(&cfg)?,
        ..Default::default()
    };
    net.check().map_err(PyValueError::new_err)?;
    net.prepare();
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
                pending_plan: None,
                clock: time,
                sync: None,
                shift_now: 0.0,
                last_start: f64::NAN,
            }
        })
        .collect();
    let demand = parse_demand(e, net.spawns.active.len())?;
    Ok((net, controllers, time, demand))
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
    /// With a "demand" group (export_network(sim, demand=True)) the core
    /// runs on its own: arrivals, destinations, routes and route choice
    /// (call `prespawn()` first, like Simulator.__init__).
    #[new]
    #[pyo3(signature = (export, seed = 0))]
    fn new(export: &Bound<'_, PyDict>, seed: u64) -> PyResult<Self> {
        let (net, controllers, time, demand) = parse_network(export)?;
        let mut sim = Sim::new(net, controllers, seed, time);
        sim.demand = demand;
        Ok(Core { sim })
    }

    /// Simulator._pre_spawn: max_vehicles × traffic_level × 0.3 vehicles
    /// at random entry points. Returns the vehicles spawned so far.
    fn prespawn(&mut self) -> PyResult<u64> {
        if self.sim.demand.is_none() {
            return Err(PyValueError::new_err("no demand: export_network(sim, demand=True)"));
        }
        Ok(self.sim.prespawn())
    }

    /// TrafficMetrics.window(): same keys as the Python window.
    fn window<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in self.sim.window() {
            set_measure(&d, k, v)?;
        }
        Ok(d)
    }

    /// TrafficMetrics.snapshot()
    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in self.sim.snapshot() {
            set_measure(&d, k, v)?;
        }
        Ok(d)
    }

    /// TrafficMetrics.tti(unfinished): {"tti_total", "tti_mean"} since t=0.
    #[pyo3(signature = (unfinished = true))]
    fn tti<'py>(&self, py: Python<'py>, unfinished: bool) -> PyResult<Bound<'py, PyDict>> {
        let (total, mean) = self.sim.tti(unfinished);
        let d = PyDict::new(py);
        d.set_item("tti_total", total)?;
        d.set_item("tti_mean", mean)?;
        Ok(d)
    }

    /// TrafficMetrics.queues(), per dir (2*street + backward; zeros for
    /// dirs not ending at a node): vehicles, length_m, approaching, spillback.
    fn queues<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let q = self.sim.queues();
        let d = PyDict::new(py);
        d.set_item("vehicles", q.iter().map(|x| x.vehicles).collect::<Vec<_>>())?;
        d.set_item("length_m", q.iter().map(|x| x.length_m).collect::<Vec<_>>())?;
        d.set_item("approaching", q.iter().map(|x| x.approaching).collect::<Vec<_>>())?;
        d.set_item("spillback", q.iter().map(|x| x.spillback).collect::<Vec<_>>())?;
        Ok(d)
    }

    /// Cumulative per-approach measures (metrics.approaches), per dir:
    /// delay_s, stops, arrivals, arrivals_by_turn (4 per dir: through,
    /// right, left, u-turn), spillback_s.
    fn approach_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = &self.sim.metrics;
        let d = PyDict::new(py);
        d.set_item("delay_s", m.ap_delay.clone())?;
        d.set_item("stops", m.ap_stops.clone())?;
        d.set_item("arrivals", m.ap_arrivals.clone())?;
        d.set_item("arrivals_by_turn", m.ap_arrivals_turn.clone())?;
        d.set_item("spillback_s", m.ap_spillback.clone())?;
        Ok(d)
    }

    /// control.movement_demand in arrays: per movement, vehicles within
    /// `range_m` of the stop line that will make it, not yet in the box
    /// (queued: slower than 1.5 m/s; moving) and the distance of the
    /// nearest (range_m if none); per dir, vehicles driving on it.
    /// Python keeps only signalised nodes (movements.ctrl >= 0, and dirs
    /// whose entry node is signalised for `leaving`).
    #[pyo3(signature = (range_m = 150.0))]
    fn movement_demand<'py>(&self, py: Python<'py>, range_m: f64) -> PyResult<Bound<'py, PyDict>> {
        let sim = &self.sim;
        let net = &sim.net;
        let nm = net.movements.node.len();
        let (mut queued, mut moving, mut nearest) = (vec![0u32; nm], vec![0u32; nm], vec![range_m; nm]);
        let mut on_dir = vec![0u32; net.dirs.street.len()];
        for v in sim.pool.v.iter().filter(|v| v.alive) {
            let lane = v.lane as usize;
            let d = net.lanes.dir[lane] as usize;
            on_dir[d] += 1;
            if v.box_movement >= 0 || v.next_movement < 0 {
                continue;
            }
            let node = net.dirs.exit_node[d];
            if node < 0 {
                continue;
            }
            let dist = net.dir_length(d) - net.nodes.stop_line[node as usize] - v.pos;
            if dist > range_m {
                continue;
            }
            let m = v.next_movement as usize;
            if v.speed < metrics::QUEUE_SPEED {
                queued[m] += 1;
            } else {
                moving[m] += 1;
            }
            nearest[m] = nearest[m].min(dist.max(0.0));
        }
        let d = PyDict::new(py);
        d.set_item("queued", queued)?;
        d.set_item("moving", moving)?;
        d.set_item("nearest_m", nearest)?;
        d.set_item("on_dir", on_dir)?;
        Ok(d)
    }

    /// Advance `seconds` in fixed steps of config.dt (at least one).
    fn step(&mut self, py: Python<'_>, seconds: f64) {
        let sim = &mut self.sim;
        py.detach(|| sim.step(seconds));
    }

    /// Put a vehicle on `lane` (global index) with its front at `pos` m from
    /// the lane entry, without a route: it leaves the network at the end of
    /// its street. `params` (fast_export.vehicle_params keys) override a
    /// vehicle and driver sampled from the population. Returns its serial.
    #[pyo3(signature = (lane, pos, speed = 0.0, vclass = 1, params = None))]
    fn inject(&mut self, lane: usize, pos: f64, speed: f64, vclass: u8,
              params: Option<&Bound<'_, PyDict>>) -> PyResult<u64> {
        let v = self.new_vehicle(vclass, params)?.0;
        self.sim.inject(v, lane, pos, speed).map_err(PyIndexError::new_err)
    }

    /// A vehicle with a fixed route (Simulator._finish_spawn): `streets`
    /// are street indices, the one it starts on first (driven `forward` or
    /// not, front at `pos` m from that lane entry), then each street it
    /// takes (fast_export.route_streets). The trip ends at the end of the
    /// last street, or at `dest_progress` along it (Route.destination_progress).
    /// The lane is chosen as _place_on_street does. Returns the serial, or
    /// None if the spot is taken now (retry later, like an entry queue).
    #[pyo3(signature = (streets, forward, pos, speed = 0.0, vclass = 1, params = None,
                        dest_progress = None, optimal_time = 0.0, requested_at = None))]
    #[allow(clippy::too_many_arguments)]
    fn inject_route(&mut self, streets: Vec<u32>, forward: bool, pos: f64, speed: f64, vclass: u8,
                    params: Option<&Bound<'_, PyDict>>, dest_progress: Option<f64>,
                    optimal_time: f64, requested_at: Option<f64>) -> PyResult<Option<u64>> {
        let route = self.sim.route_dirs(&streets, forward).map_err(PyValueError::new_err)?;
        let (mut v, keep_dsf) = self.new_vehicle(vclass, params)?;
        v.optimal_time = optimal_time;
        self.sim
            .inject_route(v, route, pos, speed, dest_progress, keep_dsf, requested_at)
            .map_err(PyValueError::new_err)
    }

    /// Demand multiplier from now on (`Demand.traffic_level`): time-varying
    /// demand scenarios (surge). Returns the previous value.
    fn set_traffic_level(&mut self, level: f64) -> PyResult<f64> {
        let d = self.sim.demand.as_mut().ok_or_else(|| PyValueError::new_err("no demand model"))?;
        Ok(std::mem::replace(&mut d.traffic_level, level))
    }

    /// Incident: a stopped vehicle on `lane` (global index) at `pos` m from
    /// the lane entry that stays there `duration` s (the kerb-lane stop
    /// mechanism: `stop_at`/`stop_until`) and then leaves at the end of its
    /// street. It has no optimal time, so no trip metric counts it, and its
    /// age starts at -duration so the 300 s despawn rule does not remove it.
    #[pyo3(signature = (lane, pos, duration, vclass = 1))]
    fn block_lane(&mut self, lane: usize, pos: f64, duration: f64, vclass: u8) -> PyResult<u64> {
        let mut v = self.new_vehicle(vclass, None)?.0;
        v.stop_at = pos;
        v.stop_duration = duration;
        v.stop_until = self.sim.time + duration;
        v.time_alive = -duration;
        v.stopper = false;
        self.sim.inject(v, lane, pos, 0.0).map_err(PyIndexError::new_err)
    }

    /// Start/stop recording box entries; returns what was recorded.
    fn set_box_log(&mut self, enabled: bool) -> Vec<(f64, u32, u32)> {
        let old = self.sim.box_log.take().unwrap_or_default();
        if enabled {
            self.sim.box_log = Some(Vec::new());
        }
        old
    }

    /// Box entries recorded since the last call: (time, node, movement).
    fn take_box_log(&mut self) -> Vec<(f64, u32, u32)> {
        match self.sim.box_log.as_mut() {
            Some(l) => std::mem::take(l),
            None => Vec::new(),
        }
    }

    /// Pairs of vehicles inside the same box on crossing paths right now.
    fn box_conflicts_now(&self) -> u64 {
        self.sim.box_conflicts_now()
    }

    /// Everything about one vehicle (None once it left).
    fn vehicle_info<'py>(&self, py: Python<'py>, serial: u64) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(&s) = self.sim.slot_of.get(&serial) else { return Ok(None) };
        let v = &self.sim.pool.v[s as usize];
        let net = &self.sim.net;
        let l = v.lane as usize;
        let d = PyDict::new(py);
        d.set_item("street", net.lanes.street[l])?;
        d.set_item("forward", net.lanes.forward[l])?;
        d.set_item("lane", l)?;
        d.set_item("lane_index", net.lanes.index[l])?;
        d.set_item("pos", v.pos)?;
        d.set_item("speed", v.speed)?;
        d.set_item("acc", v.acc)?;
        d.set_item("length", v.length)?;
        d.set_item("route_index", v.ri)?;
        d.set_item("route_nodes", v.n_nodes)?;
        d.set_item("route_profile", v.route_profile)?;
        d.set_item("optimal_time", v.optimal_time)?;
        d.set_item("total_distance", v.total_distance)?;
        d.set_item("requested_at", v.requested_at)?;
        d.set_item("delay_s", v.delay_s)?;
        d.set_item("stops", v.stops)?;
        d.set_item("route", v.route.iter().map(|&x| x / 2).collect::<Vec<u32>>())?;
        d.set_item("next_movement", v.next_movement)?;
        d.set_item("box_movement", v.box_movement)?;
        d.set_item("stop_cause", v.stop_cause as u8)?;
        d.set_item("yield_wait", v.yield_wait)?;
        d.set_item("time_alive", v.time_alive)?;
        d.set_item("dest_pos", v.dest_pos)?;
        d.set_item("filters", v.filters)?;
        d.set_item("filtering", v.filtering)?;
        d.set_item("stopper", v.stopper)?;
        d.set_item("stop_at", v.stop_at)?;
        d.set_item("lane_changes", v.lane_changes)?;
        d.set_item("driver_type", v.driver.driver_type)?;
        d.set_item("min_gap", v.driver.min_gap)?;
        d.set_item("time_headway", v.driver.time_headway)?;
        Ok(Some(d))
    }

    /// Alive vehicles, lane by lane (front first): dict of lists.
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (mut serial, mut lane, mut pos, mut speed, mut acc, mut length) =
            (vec![], vec![], vec![], vec![], vec![], vec![]);
        let (mut next_mv, mut box_mv, mut cause) = (vec![], vec![], vec![]);
        let (mut filtering, mut vclass, mut stopped_kerb) = (vec![], vec![], vec![]);
        for (l, list) in self.sim.lanes.iter().enumerate() {
            for &s in list {
                let v = &self.sim.pool.v[s as usize];
                serial.push(v.serial);
                lane.push(l as u32);
                pos.push(v.pos);
                speed.push(v.speed);
                acc.push(v.acc);
                length.push(v.length);
                next_mv.push(v.next_movement);
                box_mv.push(v.box_movement);
                cause.push(v.stop_cause as u8);
                filtering.push(v.filtering);
                vclass.push(v.vclass);
                stopped_kerb.push(!v.stop_until.is_nan() && self.sim.time < v.stop_until);
            }
        }
        let d = PyDict::new(py);
        d.set_item("next_movement", next_mv)?;
        d.set_item("box_movement", box_mv)?;
        d.set_item("stop_cause", cause)?;
        d.set_item("filtering", filtering)?;
        d.set_item("vclass", vclass)?;
        d.set_item("kerb_stopped", stopped_kerb)?;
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

    /// Full runtime state per controller, for policies run in Python
    /// (stage 5): (current stage, interval code, time in interval,
    /// target stage or -1, requested stage or -1, switches).
    fn signal_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let items: Vec<(usize, u8, f64, i64, i64, u64)> = self
            .sim
            .controllers
            .iter()
            .map(|c| {
                (
                    c.current_stage,
                    c.interval as u8,
                    c.time_in_interval,
                    c.target_stage.map_or(-1, |s| s as i64),
                    c.requested_stage.map_or(-1, |s| s as i64),
                    c.switches,
                )
            })
            .collect();
        PyList::new(py, items)
    }

    fn request_stage(&mut self, controller: usize, stage: usize) -> PyResult<()> {
        let c = self.sim.controllers.get_mut(controller).ok_or_else(|| PyIndexError::new_err("controller"))?;
        c.request_stage(stage).map_err(PyIndexError::new_err)
    }

    /// New fixed greens (s per stage) for one controller, clamped to
    /// [min_green, max_green]. Applied at the end of the cycle in progress.
    #[pyo3(signature = (controller, greens, min_green = 5.0, max_green = 60.0))]
    fn set_plan(&mut self, controller: usize, greens: Vec<f64>, min_green: f64, max_green: f64) -> PyResult<()> {
        let c = self.sim.controllers.get_mut(controller).ok_or_else(|| PyIndexError::new_err("controller"))?;
        // pedestrian minimum greens (A54), when on: never below them
        if let Some(floor) = self.sim.net.behaviour.ped_min_green.get(controller) {
            if floor.len() == greens.len() {
                let g: Vec<f64> = greens.iter().zip(floor).map(|(g, f)| g.clamp(min_green, max_green).max(*f)).collect();
                let hi = floor.iter().fold(max_green, |a, b| a.max(*b));
                return c.set_plan(&g, min_green, hi).map_err(PyValueError::new_err);
            }
        }
        c.set_plan(&greens, min_green, max_green).map_err(PyValueError::new_err)
    }

    /// Current fixed greens per controller (not the pending plan).
    fn fixed_greens(&self) -> Vec<Vec<f64>> {
        self.sim.controllers.iter().map(|c| c.fixed_green.clone()).collect()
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
    fn arrivals(&self) -> u64 {
        self.sim.arrivals
    }
    #[getter]
    fn aborted(&self) -> u64 {
        self.sim.aborted
    }
    /// Per dir: vehicles aborted by the trip timeout while on it (cumulative).
    fn aborted_by_dir(&self) -> Vec<u64> {
        self.sim.metrics.ap_aborted.clone()
    }
    /// Consecutive (dir, dir) pairs in the routes of the vehicles alive
    /// that have no movement in the network (should be 0: routes avoid
    /// banned turns).
    fn route_pairs_without_movement(&self) -> u64 {
        let net = &self.sim.net;
        let mut n = 0;
        for v in self.sim.pool.v.iter().filter(|v| v.alive && v.has_route) {
            for w in v.route.windows(2) {
                if net.dirs.exit_node[w[0] as usize] >= 0 && !net.mov_of.contains_key(&(w[0], w[1])) {
                    n += 1;
                }
            }
        }
        n
    }
    /// (in dir, out dir) pairs at a node with no movement (banned turns);
    /// routes avoid them when there is any.
    #[getter]
    fn banned_turns(&self) -> usize {
        self.sim.router.n_banned()
    }
    #[getter]
    fn trip_time_sum(&self) -> f64 {
        self.sim.trip_time_sum
    }
    #[getter]
    fn box_conflicts(&self) -> u64 {
        self.sim.box_conflicts
    }
    /// Enter a lane that doesn't allow the next turn when no allowed one
    /// has room, then change lanes, like Python (default on; off: wait at
    /// the end of the street instead).
    #[getter]
    fn get_lane_fallback(&self) -> bool {
        self.sim.lane_fallback
    }
    #[setter]
    fn set_lane_fallback(&mut self, on: bool) {
        self.sim.lane_fallback = on;
    }
    #[getter]
    fn overlap_corrections(&self) -> u64 {
        self.sim.overlap_corrections
    }
    #[getter]
    fn vehicle_steps(&self) -> u64 {
        self.sim.vehicle_steps
    }
    #[getter]
    fn lane_changes(&self) -> u64 {
        self.sim.lane_changes
    }
    /// Vehicles stuck LANE_GIVE_UP_S in a lane not allowing their turn
    /// (then re-planned: lane_reroutes).
    #[getter]
    fn lane_give_ups(&self) -> u64 {
        self.sim.lane_give_ups
    }
    /// Re-plans after giving up a lane (Simulator.reroutes).
    #[getter]
    fn lane_reroutes(&self) -> u64 {
        self.sim.lane_reroutes
    }
    /// Route changes on the way (RouteChoice.reroutes).
    #[getter]
    fn reroutes(&self) -> u64 {
        self.sim.rc.reroutes
    }
    /// Stage changes over all controllers (Σ SignalController.switches).
    #[getter]
    fn switches(&self) -> u64 {
        self.sim.controllers.iter().map(|c| c.switches).sum()
    }
    #[getter]
    fn total_spawned(&self) -> u64 {
        self.sim.total_spawned
    }
    #[getter]
    fn rejected_demand(&self) -> u64 {
        self.sim.rejected_demand
    }
    #[getter]
    fn entry_backlog(&self) -> u64 {
        self.sim.entry_backlog
    }
    #[getter]
    fn entry_wait_s(&self) -> f64 {
        self.sim.entry_wait_s
    }
    #[getter]
    fn entry_wait_pending_s(&self) -> f64 {
        self.sim.entry_wait_pending_s()
    }
    /// Per spawn point (export order): requests waiting to enter (physical
    /// queue + virtual backlog), and the oldest wait in s (0 if none).
    fn entry_queue_by_spawn(&self) -> Vec<(u64, f64)> {
        let now = self.sim.time;
        self.sim.entries.iter()
            .map(|q| (q.due.len() as u64, q.due.iter().map(|t| now - t).fold(0.0, f64::max)))
            .collect()
    }
    #[getter]
    fn completed_trips(&self) -> u64 {
        self.sim.metrics.completed_trips
    }
    #[getter]
    fn completed_delay_s(&self) -> f64 {
        self.sim.metrics.completed_delay_s
    }
    #[getter]
    fn total_delay_s(&self) -> f64 {
        self.sim.metrics.total_delay_s
    }
    #[getter]
    fn total_stops(&self) -> u64 {
        self.sim.metrics.total_stops
    }
    /// Simulated hour of day (DemandModel.hour_at), None without demand.
    #[getter]
    fn clock_hour(&self) -> Option<f64> {
        self.sim.demand.as_ref().map(|d| d.hour_at(self.sim.time))
    }
    /// Per vehicle class (motorcycle, car, van, bus, truck) and route
    /// profile (navigator, planned, erratic): alive vehicles.
    fn census(&self) -> (Vec<u64>, Vec<u64>) {
        let (mut c, mut p) = (vec![0u64; 5], vec![0u64; 3]);
        for v in self.sim.pool.v.iter().filter(|v| v.alive) {
            c[(v.vclass as usize).min(4)] += 1;
            p[(v.route_profile as usize).min(2)] += 1;
        }
        (c, p)
    }

    // --- turning matrix and parallel scenarios (core/src/probe.rs) ---

    /// Deep copy: vehicles, signals, RNG state, routes, route-choice
    /// estimates, entry queues, metrics and probe counters. The copy and
    /// the original, stepped the same way, give identical results.
    #[pyo3(name = "clone")]
    fn clone_core(&self) -> Core {
        Core { sim: self.sim.clone() }
    }

    fn __copy__(&self) -> Core {
        Core { sim: self.sim.clone() }
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Core {
        Core { sim: self.sim.clone() }
    }

    /// Restart the RNG from `seed` (same state otherwise): a future with
    /// the same present and other random draws (arrivals, drivers, stops).
    fn reseed(&mut self, seed: u64) {
        self.sim.rng = rng::Rng::new(seed);
    }

    /// Cumulative probe counters: crossed (per movement), crossed by lane
    /// of origin as (lane, movement, count) lists, chosen (per movement:
    /// next movement on entering its dir), entered / spawned / left (per dir).
    fn probe_counters<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let p = &self.sim.probe;
        let d = PyDict::new(py);
        d.set_item("crossed", p.crossed_mv.clone())?;
        d.set_item("crossed_lane_lane", p.crossed_lane.keys().map(|k| k.0).collect::<Vec<_>>())?;
        d.set_item("crossed_lane_mv", p.crossed_lane.keys().map(|k| k.1).collect::<Vec<_>>())?;
        d.set_item("crossed_lane_n", p.crossed_lane.values().copied().collect::<Vec<_>>())?;
        d.set_item("chosen", p.chosen_mv.clone())?;
        d.set_item("entered", p.entered.clone())?;
        d.set_item("spawned", p.spawned.clone())?;
        d.set_item("left", p.left.clone())?;
        Ok(d)
    }

    /// Queue intention by lane (lanes ending at a node): rows of lane,
    /// movement (the vehicle's real next movement, -1 none), distance bin
    /// (`bins` = ascending upper edges in m from the stop line; len(bins)
    /// = beyond the last), stopped (< 1.5 m/s), vehicles, metres (length +
    /// gap behind the leader, at most the wanted gap; 0 for a filtering
    /// motorcycle).
    #[pyo3(signature = (bins = vec![25.0, 50.0, 100.0, 150.0]))]
    fn lane_intent<'py>(&self, py: Python<'py>, bins: Vec<f64>) -> PyResult<Bound<'py, PyDict>> {
        let r = self.sim.lane_intent(&bins);
        let d = PyDict::new(py);
        d.set_item("lane", r.lane)?;
        d.set_item("movement", r.movement)?;
        d.set_item("bin", r.bin)?;
        d.set_item("stopped", r.stopped)?;
        d.set_item("vehicles", r.vehicles)?;
        d.set_item("metres", r.metres)?;
        Ok(d)
    }

    /// Per dir: length, lanes, storage_m, occ_stopped_m, occ_moving_m,
    /// n_stopped, n_moving, queue_m (longest queue from the line),
    /// tail_to_upstream_m (from that tail to the upstream box), entry_free_m
    /// (smallest room behind the last vehicle of a lane).
    fn dir_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.sim.dir_stats();
        let d = PyDict::new(py);
        d.set_item("length", s.length)?;
        d.set_item("lanes", s.lanes)?;
        d.set_item("storage_m", s.storage_m)?;
        d.set_item("occ_stopped_m", s.occ_stopped_m)?;
        d.set_item("occ_moving_m", s.occ_moving_m)?;
        d.set_item("n_stopped", s.n_stopped)?;
        d.set_item("n_moving", s.n_moving)?;
        d.set_item("queue_m", s.queue_m)?;
        d.set_item("tail_to_upstream_m", s.tail_to_upstream_m)?;
        d.set_item("entry_free_m", s.entry_free_m)?;
        Ok(d)
    }

    /// Coordination (A52): steer controller `controller` so that its stage 0
    /// starts at `phase + k * period` of the simulation clock; `period <= 0`
    /// switches it off. The correction goes into the green of stage 0, within [lo, hi].
    fn set_sync(&mut self, controller: usize, period: f64, phase: f64, lo: f64, hi: f64) -> PyResult<()> {
        let c = self.sim.controllers.get_mut(controller).ok_or_else(|| PyIndexError::new_err("controller"))?;
        c.set_sync(if period > 0.0 { Some(Sync { period, phase, lo, hi }) } else { None });
        Ok(())
    }

    /// Per controller: (clock time stage 0 last started or NaN, shift now, phase target or NaN).
    fn sync_state(&self) -> Vec<(f64, f64, f64)> {
        self.sim
            .controllers
            .iter()
            .map(|c| (c.last_start, c.shift_now, c.sync.map_or(f64::NAN, |s| s.phase)))
            .collect()
    }

    /// Per controller: (fixed greens, pending plan or None, yellow, all red).
    fn signal_plans(&self) -> Vec<(Vec<f64>, Option<Vec<f64>>, f64, f64)> {
        self.sim
            .controllers
            .iter()
            .map(|c| (c.fixed_green.clone(), c.pending_plan.clone(), c.yellow, c.all_red))
            .collect()
    }
}

/// Counts as int, like Python's window (completed_trips, total_stops…).
fn set_measure(d: &Bound<'_, PyDict>, k: &str, v: f64) -> PyResult<()> {
    match k {
        "vehicles" | "completed_trips" | "aborted_trips" | "total_stops" | "entry_backlog"
        | "queued_vehicles" | "trips_n" | "aborted_offmap" => d.set_item(k, v.round() as i64),
        _ => d.set_item(k, v),
    }
}

impl Core {
    /// A vehicle sampled from the population, with `params` applied.
    /// Also says whether params fixed the desired speed factor.
    fn new_vehicle(&mut self, vclass: u8, params: Option<&Bound<'_, PyDict>>) -> PyResult<(Vehicle, bool)> {
        if vclass as usize >= self.sim.net.vclasses.length.len() {
            return Err(PyValueError::new_err("vclass out of range"));
        }
        let serial = self.sim.next_serial;
        let mut v = Vehicle::sample(&mut self.sim.rng, serial, vclass, &self.sim.net);
        let mut keep_dsf = false;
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
                    "desired_speed_factor" => {
                        v.desired_speed_factor = x;
                        keep_dsf = true;
                    }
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
                    "driver_type" => d.driver_type = x as u8,
                    "stopper" => v.stopper = x != 0.0,
                    "filters" => v.filters = x != 0.0,
                    _ => return Err(PyKeyError::new_err(format!("unknown vehicle param {key}"))),
                }
            }
        }
        Ok((v, keep_dsf))
    }
}

#[pymodule]
fn semaforos_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Core>()?;
    m.add_function(wrap_pyfunction!(mini_physics::phys_run, m)?)?;
    m.add_function(wrap_pyfunction!(mini_physics::green_timeline, m)?)?;
    Ok(())
}
