//! Vehicles entering the network: port of Simulator._spawn_vehicles,
//! _pre_spawn, _try_spawn and _finish_spawn, with DemandModel's choice of
//! destination. Every spawn point keeps an entry queue: vehicles due that
//! cannot enter yet wait (entry_wait_s) and retry every SPAWN_RETRY_S;
//! demand is never dropped: past MAX_ENTRY_QUEUE the excess waits in a
//! virtual queue (virtual_backlog) and its wait still counts.

use crate::demand::{choice, KIND_BORDER};
use crate::sim::Sim;
use crate::vehicle::Vehicle;

pub const SPAWN_RETRY_S: f64 = 0.5;
pub const MAX_ENTRY_QUEUE: f64 = 50.0;

pub enum Spawn {
    Ok(u32),
    Blocked,
    Skip,
}

impl Sim {
    /// Simulator._pre_spawn: an initial batch so the city isn't empty.
    pub fn prespawn(&mut self) -> u64 {
        let Some(dem) = self.demand.as_ref() else { return 0 };
        let target = (dem.max_vehicles as f64 * dem.traffic_level * 0.3) as u64;
        let active: Vec<usize> = (0..self.net.spawns.active.len()).filter(|&k| self.net.spawns.active[k]).collect();
        if active.is_empty() {
            return 0;
        }
        let mut attempts = 0;
        while self.total_spawned < target && attempts < target * 3 {
            let sp = active[choice(&mut self.rng, active.len())];
            self.try_spawn(sp);
            attempts += 1;
        }
        self.total_spawned
    }

    /// Simulator._spawn_vehicles
    pub fn spawn_vehicles(&mut self, dt: f64) {
        let Some(dem) = self.demand.as_ref() else { return };
        let max_vehicles = dem.max_vehicles;
        let mut backlog = 0u64;
        for sp in 0..self.net.spawns.active.len() {
            if !self.net.spawns.active[sp] {
                continue;
            }
            let dem = self.demand.as_ref().unwrap();
            let before = self.entries[sp].accum;
            let n = dem.arrivals(sp, self.net.spawns.rate[sp], self.time, dt, &mut self.rng);
            let mut acc = before + n as f64;
            for _ in 0..(acc as i64 - before as i64) {
                self.entries[sp].due.push_back(self.time);
                self.requests += 1;
            }
            while acc >= 1.0 && self.time >= self.entries[sp].retry_at {
                if self.pool.alive >= max_vehicles {
                    break;
                }
                let r = self.try_spawn(sp);
                if let Spawn::Blocked = r {
                    self.entries[sp].retry_at = self.time + SPAWN_RETRY_S;
                    break;
                }
                acc -= 1.0;
                let t_due = self.entries[sp].due.pop_front().unwrap_or(self.time);
                if let Spawn::Skip = r {
                    self.requests_unroutable += 1;
                }
                if let Spawn::Ok(slot) = r {
                    self.requests_served += 1;
                    self.pool.v[slot as usize].requested_at = t_due;
                }
            }
            self.entries[sp].accum = acc;
            backlog += acc as u64;
        }
        self.entry_backlog = backlog;
        self.entry_wait_s += backlog as f64 * dt;
    }

    /// DemandModel.choose_destination: a despawn point, or None.
    fn choose_destination(&mut self, sp: usize, origin: i32) -> Option<usize> {
        let dem = self.demand.as_ref().unwrap();
        let dps = &self.net.despawns;
        let rng = &mut self.rng;
        if dem.has_table {
            let (h0, h1, a) = dem.hour_blend(self.time);
            let h = if rng.random() < a { h1 } else { h0 };
            let other = if h == h1 { h0 } else { h1 };
            let row_of = |hh: usize| dem.tables[hh].as_ref().map(|t| t.row(sp)).filter(|(i, _)| !i.is_empty());
            if let Some((idx, w)) = row_of(h).or_else(|| row_of(other)) {
                let (mut ids, mut ws) = (Vec::with_capacity(idx.len()), Vec::with_capacity(idx.len()));
                for (&d, &wt) in idx.iter().zip(w) {
                    let d = d as usize;
                    if !dps.active[d] || (origin >= 0 && dps.node[d] == origin) {
                        continue;
                    }
                    ids.push(d);
                    ws.push(wt);
                }
                if !ids.is_empty() {
                    return Some(ids[rng.pick(&ws)]);
                }
            }
        }
        let (sx, sy) = (dem.sp_x[sp], dem.sp_y[sp]);
        let (ta, tb) = (dem.sp_target_ptr[sp] as usize, dem.sp_target_ptr[sp + 1] as usize);
        let targets = &dem.sp_target_idx[ta..tb];
        let allowed = |d: usize| targets.is_empty() || targets.contains(&(d as u32));
        let mut exits = Vec::new();
        let mut internal = Vec::new();
        for d in 0..dps.active.len() {
            if !dps.active[d] || !allowed(d) {
                continue;
            }
            if dps.kind[d] == KIND_BORDER {
                if dps.node[d] >= 0 && dps.node[d] != origin {
                    exits.push(d);
                }
            } else if ((dem.dp_x[d] - sx).powi(2) + (dem.dp_y[d] - sy).powi(2)).sqrt() > 1.0 {
                internal.push(d);
            }
        }
        let share = dem.sp_exit_share[sp];
        let group = if (rng.random() < share && !exits.is_empty()) || internal.is_empty() { exits } else { internal };
        if group.is_empty() {
            return None;
        }
        let (wa, wb) = (dem.sp_odw_ptr[sp] as usize, dem.sp_odw_ptr[sp + 1] as usize);
        if wb > wa {
            let (oi, ow) = (&dem.sp_odw_idx[wa..wb], &dem.sp_odw_w[wa..wb]);
            let weights: Vec<f64> = group
                .iter()
                .map(|&d| oi.iter().position(|&x| x as usize == d).map_or(0.0, |k| ow[k]))
                .collect();
            if weights.iter().sum::<f64>() > 0.0 {
                return Some(group[rng.pick(&weights)]);
            }
        }
        Some(group[choice(rng, group.len())])
    }

    /// Simulator._try_spawn: a vehicle at spawn point `sp` with a route to
    /// a destination drawn from the demand model.
    pub fn try_spawn(&mut self, sp: usize) -> Spawn {
        let s = self.net.spawns.street[sp];
        if s < 0 {
            return Spawn::Skip;
        }
        let s = s as usize;
        let l_len = self.net.streets.length[s];
        let w = &self.net.spawns.weights[sp * 5..sp * 5 + 5];
        let vclass = self.rng.pick(w) as u8;
        let veh = Vehicle::sample(&mut self.rng, self.next_serial, vclass, &self.net);

        // direction and position (m from the lane entry)
        let dem = self.demand.as_ref().unwrap();
        let border = self.net.spawns.kind[sp] == KIND_BORDER;
        let bd = dem.sp_border_dir[sp];
        let p = self.net.spawns.progress[sp];
        let (mut fwd, mut at) = if border && bd == 0 {
            (true, 0.01 * l_len)
        } else if border && bd == 1 {
            (false, 0.01 * l_len)
        } else {
            let f = choice(&mut self.rng, 2) == 0;
            (f, (if f { p } else { 1.0 - p }) * l_len)
        };
        if self.net.dirs.lanes[2 * s + if fwd { 0 } else { 1 }] == 0 {
            fwd = !fwd;
            at = l_len - at;
        }
        let d0 = (2 * s + if fwd { 0 } else { 1 }) as u32;
        let origin = self.net.dirs.exit_node[d0 as usize];
        let entry = self.net.dirs.entry_node[d0 as usize];
        if origin < 0 {
            return Spawn::Skip;
        }
        let origin = origin as u32;
        let v0 = self.net.streets.vmax[s];
        let first_leg = l_len - at;
        let first_t = if v0 > 0.0 { first_leg / v0 } else { 0.0 };

        let dp = self.choose_destination(sp, if border { entry } else { -1 });
        let ff = std::mem::take(&mut self.router.ff);
        let planned = self.plan(dp, s, d0, origin, first_leg, first_t, &ff);
        self.router.ff = ff;
        let Some((nodes, dest, dist, opt)) = planned else { return Spawn::Skip };
        let mut route = vec![d0];
        if !self.router.dirs_of(&nodes, &mut route) {
            return Spawn::Skip;
        }
        let n_nodes = nodes.len() as u32;
        let mut dest_progress = None;
        if let Some((ds, dprog)) = dest {
            match self.net.dir_from(ds, *nodes.last().unwrap() as i32) {
                Some(d) => route.push(d),
                None => return Spawn::Skip,
            }
            dest_progress = Some(dprog);
        }
        self.finish_spawn(veh, route, n_nodes, at, dest_progress, opt, dist)
    }

    /// The route part of _try_spawn: (nodes, destination street and
    /// progress, total distance, optimal time), or None if unroutable.
    #[allow(clippy::type_complexity)]
    fn plan(&mut self, dp: Option<usize>, s: usize, d0: u32, origin: u32, first_leg: f64, first_t: f64,
            ff: &[f64]) -> Option<(Vec<u32>, Option<(usize, f64)>, f64, f64)> {
        let net = &self.net;
        if let Some(d) = dp {
            if net.despawns.kind[d] == KIND_BORDER {
                // leave the map through a border node
                let nodes = self.router.find_route(origin, net.despawns.node[d] as u32, Some(ff), Some(d0), None)?;
                let (dist, t) = self.router.path_metrics(net, &nodes);
                return Some((nodes, None, dist + first_leg, t + first_t));
            }
        }
        let (ds, dprog) = match dp.map(|d| net.despawns.street[d]).filter(|&x| x >= 0) {
            Some(x) => (x as usize, net.despawns.progress[dp.unwrap()]),
            None => {
                let n = net.streets.length.len();
                if n == 0 {
                    return None;
                }
                let k = choice(&mut self.rng, n);
                (k, self.rng.uniform(0.15, 0.85))
            }
        };
        let dl = net.streets.length[ds];
        let dv = net.streets.vmax[ds];
        let mut best: Option<(Vec<u32>, f64, f64, bool)> = None;
        for dest_iid in [net.streets.start[ds], net.streets.end[ds]] {
            if dest_iid < 0 || (dest_iid as u32 == origin && ds == s) {
                continue;
            }
            if net.dir_from(ds, dest_iid).is_none() {
                continue; // one-way: it can't be entered from this end
            }
            let fin = net.dir_from(ds, dest_iid);
            let Some(nodes) = self.router.find_route(origin, dest_iid as u32, Some(ff), Some(d0), fin) else { continue };
            let (mut dist, mut t) = self.router.path_metrics(net, &nodes);
            let last = *nodes.last().unwrap() as i32;
            let leg = if last == net.streets.start[ds] {
                dprog * dl
            } else if last == net.streets.end[ds] {
                (1.0 - dprog) * dl
            } else {
                dprog * dl
            };
            dist += leg;
            if dv > 0.0 {
                t += leg / dv;
            }
            dist += first_leg;
            t += first_t;
            let last_street = if nodes.len() >= 2 {
                self.router.street_between(nodes[nodes.len() - 2], nodes[nodes.len() - 1]).map(|d| d as usize / 2)
            } else {
                Some(s)
            };
            let u_turn = last_street == Some(ds);
            let better = match &best {
                None => true,
                Some((_, _, bt, bu)) => (*bu && !u_turn) || (u_turn == *bu && t < *bt),
            };
            if better {
                best = Some((nodes, dist, t, u_turn));
            }
        }
        let (nodes, dist, t, _) = best?;
        Some((nodes, Some((ds, dprog)), dist, t))
    }

    /// Simulator._finish_spawn: place the vehicle (Blocked if the spot is
    /// taken), give it its route profile and let it choose its way at the
    /// node ahead.
    #[allow(clippy::too_many_arguments)]
    fn finish_spawn(&mut self, mut veh: Vehicle, route: Vec<u32>, n_nodes: u32, at: f64,
                    dest_progress: Option<f64>, opt: f64, dist: f64) -> Spawn {
        veh.optimal_time = opt;
        veh.total_distance = dist;
        veh.n_nodes = n_nodes;
        match self.inject_route(veh, route, at, 0.0, dest_progress, false, None) {
            Ok(Some(serial)) => {
                self.total_spawned += 1;
                let slot = self.slot_of[&serial];
                let profile = self.rc.draw_profile(&mut self.rng);
                self.pool.v[slot as usize].route_profile = profile;
                self.choose_route(slot);
                self.probe.entered(&self.net, &self.pool.v[slot as usize], true);
                Spawn::Ok(slot)
            }
            _ => Spawn::Blocked,
        }
    }
}
