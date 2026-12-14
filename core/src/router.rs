//! Routes and route choice: port of src/simulation/router.py (A* on the
//! intersection graph) and src/simulation/route_choice.py (navigator,
//! planned and erratic drivers, travel-time estimates per directed street,
//! cost-to-go tables).
//!
//! Graph: Router._adj, in the same order (streets in export order, the
//! forward edge from the start node, then the backward one from the end
//! node if the street is two-way). An edge is a dir (2*street + backward),
//! so Python's (street id, from node) keys are dir indices here.
//!
//! Banned movements: when the network leaves out some (in dir, out dir)
//! movements at a node (OSM turn restrictions, right-in/right-out, see
//! osm_import.py), `turns` is on and routes are searched on dirs instead of
//! nodes, so they never use a missing movement; route choice skips them
//! too. Without bans (every movement present) the node search is used, as
//! before, so results do not change.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

use crate::network::Network;
use crate::rng::Rng;

#[derive(Clone, Copy, Debug)]
pub struct Edge {
    pub to: u32,
    pub len: f64,
    pub dir: u32,
}

/// Heap entry: smallest (key, counter) first, like Python's heapq with an
/// insertion counter (deterministic ties).
#[derive(Clone, Copy)]
struct Item {
    key: f64,
    n: u64,
    node: u32,
}

impl PartialEq for Item {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Item {}
impl PartialOrd for Item {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Item {
    fn cmp(&self, o: &Self) -> Ordering {
        // reversed: BinaryHeap is a max-heap
        o.key.total_cmp(&self.key).then(o.n.cmp(&self.n))
    }
}

#[derive(Clone)]
pub struct Router {
    /// per node: edges leaving it (Router._adj)
    pub adj: Vec<Vec<Edge>>,
    /// per node: (previous node, dir) of the edges arriving at it (RouteChoice.rev)
    pub rev: Vec<Vec<(u32, u32)>>,
    /// per dir: free-flow seconds (Router.free_flow_time), inf at vmax 0
    pub ff: Vec<f64>,
    /// per dir: it is an edge of the graph (a key of RouteChoice.ff)
    pub is_edge: Vec<bool>,
    x: Vec<f64>,
    y: Vec<f64>,
    vmax_net: f64,
    /// some movement is missing: search routes on dirs (see module doc)
    pub turns: bool,
    /// (in dir, out dir) pairs with no movement (only when `turns`)
    banned: HashSet<(u32, u32)>,
    /// per dir: node it leads to
    dir_to: Vec<u32>,
    // A* scratch
    dist: Vec<f64>,
    prev: Vec<i64>,
    closed: Vec<bool>,
    touched: Vec<u32>,
    // A* scratch on dirs (turns)
    ddist: Vec<f64>,
    dprev: Vec<i64>,
    dclosed: Vec<bool>,
    dtouched: Vec<u32>,
}

impl Router {
    pub fn new(net: &Network) -> Router {
        let nn = net.nodes.x.len();
        let ns = net.streets.length.len();
        let mut adj = vec![Vec::new(); nn];
        let mut ff = vec![f64::INFINITY; 2 * ns];
        let mut is_edge = vec![false; 2 * ns];
        for s in 0..ns {
            let (a, b) = (net.streets.start[s], net.streets.end[s]);
            if a < 0 || b < 0 {
                continue;
            }
            let len = net.streets.length[s];
            let v = net.streets.vmax[s];
            let t = if v > 0.0 { len / v } else { f64::INFINITY };
            adj[a as usize].push(Edge { to: b as u32, len, dir: 2 * s as u32 });
            ff[2 * s] = t;
            is_edge[2 * s] = true;
            if net.streets.bidir[s] {
                adj[b as usize].push(Edge { to: a as u32, len, dir: 2 * s as u32 + 1 });
                ff[2 * s + 1] = t;
                is_edge[2 * s + 1] = true;
            }
        }
        let mut rev = vec![Vec::new(); nn];
        for (node, edges) in adj.iter().enumerate() {
            for e in edges {
                rev[e.to as usize].push((node as u32, e.dir));
            }
        }
        let vmax = net.streets.vmax.iter().cloned().fold(0.0, f64::max);
        let mut dir_to = vec![u32::MAX; 2 * ns];
        for edges in adj.iter() {
            for e in edges {
                dir_to[e.dir as usize] = e.to;
            }
        }
        // movements the network leaves out at a node
        let mut banned = HashSet::new();
        for (node, edges) in adj.iter().enumerate() {
            for &(_, din) in &rev[node] {
                for e in edges {
                    if !net.mov_of.contains_key(&(din, e.dir)) {
                        banned.insert((din, e.dir));
                    }
                }
            }
        }
        Router {
            adj,
            rev,
            ff,
            is_edge,
            x: net.nodes.x.clone(),
            y: net.nodes.y.clone(),
            vmax_net: if vmax > 0.0 { vmax } else { 1.0 },
            turns: !banned.is_empty(),
            banned,
            dir_to,
            dist: vec![f64::INFINITY; nn],
            prev: vec![-1; nn],
            closed: vec![false; nn],
            touched: Vec::new(),
            ddist: vec![f64::INFINITY; 2 * ns],
            dprev: vec![-1; 2 * ns],
            dclosed: vec![false; 2 * ns],
            dtouched: Vec::new(),
        }
    }

    /// The movement from dir `din` into dir `dout` is not in the network.
    #[inline]
    pub fn is_banned(&self, din: u32, dout: u32) -> bool {
        self.turns && self.banned.contains(&(din, dout))
    }

    /// Number of (in dir, out dir) pairs without a movement.
    pub fn n_banned(&self) -> usize {
        self.banned.len()
    }

    /// Route from the end of dir `from_dir` (at node `origin`) to `dest`,
    /// never using a banned movement: A* on dirs. Same costs and heuristic
    /// as find_route.
    fn find_route_turns(&mut self, origin: u32, dest: u32, cost: Option<&[f64]>,
                        from_dir: Option<u32>, final_dir: Option<u32>) -> Option<Vec<u32>> {
        for &t in &self.dtouched {
            let t = t as usize;
            self.ddist[t] = f64::INFINITY;
            self.dprev[t] = -1;
            self.dclosed[t] = false;
        }
        self.dtouched.clear();
        let (gx, gy) = (self.x[dest as usize], self.y[dest as usize]);
        let scale = if cost.is_none() { 1.0 } else { 1.0 / self.vmax_net };
        let h = |x: f64, y: f64| ((x - gx).powi(2) + (y - gy).powi(2)).sqrt() * scale;
        let mut counter = 0u64;
        let mut pq = BinaryHeap::new();
        // Item.node holds a dir here
        for e in &self.adj[origin as usize] {
            if let Some(fd) = from_dir {
                if self.banned.contains(&(fd, e.dir)) {
                    continue;
                }
            }
            let w = match cost {
                None => e.len,
                Some(c) => c[e.dir as usize],
            };
            let d = e.dir as usize;
            if w < self.ddist[d] {
                if self.ddist[d].is_infinite() {
                    self.dtouched.push(e.dir);
                }
                self.ddist[d] = w;
                self.dprev[d] = -2; // first dir of the route
                counter += 1;
                let to = e.to as usize;
                pq.push(Item { key: w + h(self.x[to], self.y[to]), n: counter, node: e.dir });
            }
        }
        let mut goal: Option<u32> = None;
        while let Some(Item { node: dir, .. }) = pq.pop() {
            let du = dir as usize;
            if self.dclosed[du] {
                continue;
            }
            self.dclosed[du] = true;
            let at = self.dir_to[du];
            if at == dest && final_dir.is_none_or(|f| !self.banned.contains(&(dir, f))) {
                goal = Some(dir);
                break;
            }
            let here = self.ddist[du];
            for e in &self.adj[at as usize] {
                if self.banned.contains(&(dir, e.dir)) {
                    continue;
                }
                let w = match cost {
                    None => e.len,
                    Some(c) => c[e.dir as usize],
                };
                let nc = here + w;
                let d = e.dir as usize;
                if nc < self.ddist[d] {
                    if self.ddist[d].is_infinite() {
                        self.dtouched.push(e.dir);
                    }
                    self.ddist[d] = nc;
                    self.dprev[d] = dir as i64;
                    counter += 1;
                    let to = e.to as usize;
                    pq.push(Item { key: nc + h(self.x[to], self.y[to]), n: counter, node: e.dir });
                }
            }
        }
        let mut cur = goal?;
        let mut path = vec![self.dir_to[cur as usize]];
        loop {
            let p = self.dprev[cur as usize];
            if p < 0 {
                break;
            }
            cur = p as u32;
            path.push(self.dir_to[cur as usize]);
        }
        path.push(origin);
        path.reverse();
        Some(path)
    }

    /// Router.street_between: the first edge from `a` to `b`, as a dir.
    #[inline]
    pub fn street_between(&self, a: u32, b: u32) -> Option<u32> {
        self.adj[a as usize].iter().find(|e| e.to == b).map(|e| e.dir)
    }

    /// Router.find_route: nodes from `origin` to `dest` (A*). `cost` per dir
    /// in seconds (free-flow times, estimates), None = length in metres.
    /// `from_dir`: the dir the vehicle arrives at `origin` by (only used
    /// when some movements are banned).
    /// `final_dir`: the dir it leaves `dest` by afterwards (a destination
    /// street), so the last movement is allowed too (only with bans).
    pub fn find_route(&mut self, origin: u32, dest: u32, cost: Option<&[f64]>,
                      from_dir: Option<u32>, final_dir: Option<u32>) -> Option<Vec<u32>> {
        if self.turns {
            let ok = |r: &Router| match (from_dir, final_dir) {
                (Some(a), Some(b)) => !r.banned.contains(&(a, b)),
                _ => true,
            };
            if origin == dest && ok(self) {
                return Some(vec![origin]);
            }
            return self.find_route_turns(origin, dest, cost, from_dir, final_dir);
        }
        if origin == dest {
            return Some(vec![origin]);
        }
        for &t in &self.touched {
            let t = t as usize;
            self.dist[t] = f64::INFINITY;
            self.prev[t] = -1;
            self.closed[t] = false;
        }
        self.touched.clear();
        let (gx, gy) = (self.x[dest as usize], self.y[dest as usize]);
        let scale = if cost.is_none() { 1.0 } else { 1.0 / self.vmax_net };
        let h = |x: f64, y: f64| ((x - gx).powi(2) + (y - gy).powi(2)).sqrt() * scale;
        let o = origin as usize;
        self.dist[o] = 0.0;
        self.prev[o] = o as i64; // origin marker (Python: prev[origin] = None)
        self.touched.push(origin);
        let mut counter = 0u64;
        let mut pq = BinaryHeap::new();
        pq.push(Item { key: h(self.x[o], self.y[o]), n: counter, node: origin });
        let mut found = false;
        while let Some(Item { node, .. }) = pq.pop() {
            if node == dest {
                found = true;
                break;
            }
            let nu = node as usize;
            if self.closed[nu] {
                continue;
            }
            self.closed[nu] = true;
            let here = self.dist[nu];
            for e in &self.adj[nu] {
                let w = match cost {
                    None => e.len,
                    Some(c) => c[e.dir as usize],
                };
                let nc = here + w;
                let to = e.to as usize;
                if nc < self.dist[to] {
                    if self.dist[to].is_infinite() && self.prev[to] < 0 {
                        self.touched.push(e.to);
                    }
                    self.dist[to] = nc;
                    self.prev[to] = nu as i64;
                    counter += 1;
                    pq.push(Item { key: nc + h(self.x[to], self.y[to]), n: counter, node: e.to });
                }
            }
        }
        if !found && self.prev[dest as usize] < 0 {
            return None;
        }
        let mut path = vec![dest];
        let mut cur = dest as usize;
        while cur != o {
            cur = self.prev[cur] as usize;
            path.push(cur as u32);
        }
        path.reverse();
        Some(path)
    }

    /// Node list → dirs between consecutive nodes (street_between).
    pub fn dirs_of(&self, nodes: &[u32], out: &mut Vec<u32>) -> bool {
        for w in nodes.windows(2) {
            match self.street_between(w[0], w[1]) {
                Some(d) => out.push(d),
                None => return false,
            }
        }
        true
    }

    /// Router.compute_route_metrics over consecutive node pairs:
    /// (metres, seconds at the speed limit).
    pub fn path_metrics(&self, net: &Network, nodes: &[u32]) -> (f64, f64) {
        let (mut d, mut t) = (0.0, 0.0);
        for w in nodes.windows(2) {
            if let Some(dir) = self.street_between(w[0], w[1]) {
                let s = net.dirs.street[dir as usize] as usize;
                let l = net.streets.length[s];
                d += l;
                let v = net.streets.vmax[s];
                if v > 0.0 {
                    t += l / v;
                }
            }
        }
        (d, t)
    }
}

pub const NAVIGATOR: u8 = 0;
pub const PLANNED: u8 = 1;
pub const ERRATIC: u8 = 2;

/// RouteChoice state: travel-time estimates per dir and cost-to-go tables.
#[derive(Clone)]
pub struct RouteChoice {
    /// cumulative shares of navigator, planned, erratic
    pub shares: [f64; 3],
    pub window_s: f64,
    pub refresh_s: f64,
    pub min_gain_frac: f64,
    pub min_gain_s: f64,
    pub sigma: f64,
    pub est: Vec<f64>,
    pub last_obs: Vec<f64>, // NaN: never reported
    pub live: Vec<f64>,
    pub next_refresh: f64,
    ctg_live: HashMap<u32, Vec<f64>>,
    ctg_ff: HashMap<u32, Vec<f64>>,
    pub reroutes: u64,
}

impl RouteChoice {
    pub fn new(router: &Router, shares: [f64; 3], window_s: f64, refresh_s: f64,
               min_gain_frac: f64, min_gain_s: f64, sigma: f64) -> RouteChoice {
        let total: f64 = shares.iter().sum();
        let total = if total > 0.0 { total } else { 1.0 };
        let mut acc = 0.0;
        let mut cum = [0.0; 3];
        for k in 0..3 {
            acc += shares[k] / total;
            cum[k] = acc;
        }
        RouteChoice {
            shares: cum,
            window_s,
            refresh_s,
            min_gain_frac,
            min_gain_s,
            sigma,
            est: router.ff.clone(),
            last_obs: vec![f64::NAN; router.ff.len()],
            live: router.ff.clone(),
            next_refresh: 0.0,
            ctg_live: HashMap::new(),
            ctg_ff: HashMap::new(),
            reroutes: 0,
        }
    }

    /// RouteChoice.assign_profile
    pub fn draw_profile(&self, rng: &mut Rng) -> u8 {
        let r = rng.random();
        for k in 0..3 {
            if r < self.shares[k] {
                return k as u8;
            }
        }
        2
    }

    /// RouteChoice.on_leave_street: a vehicle drove all of `dir` in `took` s.
    pub fn report(&mut self, router: &Router, dir: usize, took: f64, now: f64) {
        if !router.is_edge[dir] {
            return;
        }
        let last = self.last_obs[dir];
        let a = if last.is_nan() { 0.5 } else { 1.0 - (-(now - last) / self.window_s).exp() };
        self.est[dir] += a * (took - self.est[dir]);
        self.last_obs[dir] = now;
    }

    /// The live view changed (RouteChoice._maybe_refresh): new `live`.
    pub fn set_live(&mut self, live: Vec<f64>) {
        self.live = live;
        self.ctg_live.clear();
    }

    /// RouteChoice._cost_to_go: seconds from every node to `target`
    /// (backward Dijkstra; inf = unreachable), cached.
    pub fn ensure_ctg(&mut self, router: &Router, target: u32, live: bool) {
        let cache = if live { &self.ctg_live } else { &self.ctg_ff };
        if cache.contains_key(&target) {
            return;
        }
        let w: &[f64] = if live { &self.live } else { &router.ff };
        let n = router.adj.len();
        let mut dist = vec![f64::INFINITY; n];
        let mut done = vec![false; n];
        dist[target as usize] = 0.0;
        let mut counter = 0u64;
        let mut pq = BinaryHeap::new();
        pq.push(Item { key: 0.0, n: 0, node: target });
        while let Some(Item { key: d, node, .. }) = pq.pop() {
            let nu = node as usize;
            if done[nu] {
                continue;
            }
            done[nu] = true;
            for &(prev, dir) in &router.rev[nu] {
                let nd = d + w[dir as usize];
                if nd < dist[prev as usize] {
                    dist[prev as usize] = nd;
                    counter += 1;
                    pq.push(Item { key: nd, n: counter, node: prev });
                }
            }
        }
        if live {
            self.ctg_live.insert(target, dist);
        } else {
            self.ctg_ff.insert(target, dist);
        }
    }

    pub fn ctg(&self, target: u32, live: bool) -> &[f64] {
        if live { &self.ctg_live[&target] } else { &self.ctg_ff[&target] }
    }
}

/// RouteChoice._best_next: the next node from `node` (not back along the
/// street `came_by`) minimising edge + cost-to-go, with the erratic
/// driver's lognormal error if `noise` is given.
/// `came_dir`: the dir it arrives by (banned movements are skipped).
pub fn best_next(router: &Router, node: u32, came_dir: u32, ctg: &[f64], w: &[f64],
                 mut noise: Option<(&mut Rng, f64)>) -> Option<(u32, f64)> {
    let came_by = came_dir / 2;
    let mut best: Option<(u32, f64)> = None;
    let mut best_c = f64::INFINITY;
    for e in &router.adj[node as usize] {
        if e.dir / 2 == came_by || ctg[e.to as usize].is_infinite() || router.is_banned(came_dir, e.dir) {
            continue;
        }
        let mut c = w[e.dir as usize] + ctg[e.to as usize];
        if let Some((rng, sigma)) = noise.as_mut() {
            c *= rng.lognormal(0.0, *sigma);
        }
        if c < best_c {
            best_c = c;
            best = Some((e.to, c));
        }
    }
    best
}

/// RouteChoice._follow: nodes from `start` to `target` along the table.
/// `prev_dir`: the dir it arrives at `start` by (banned movements are
/// skipped; the table does not know them, so a dead end gives None and the
/// vehicle keeps its route).
pub fn follow(router: &Router, start: u32, target: u32, ctg: &[f64], w: &[f64],
              prev_dir: u32) -> Option<Vec<u32>> {
    let mut path = vec![start];
    let mut node = start;
    let mut prev = prev_dir;
    while node != target {
        let mut nb: Option<(u32, u32)> = None;
        let mut cb = f64::INFINITY;
        for e in &router.adj[node as usize] {
            if ctg[e.to as usize].is_infinite() || router.is_banned(prev, e.dir) {
                continue;
            }
            let c = w[e.dir as usize] + ctg[e.to as usize];
            if c < cb {
                cb = c;
                nb = Some((e.to, e.dir));
            }
        }
        let (n, d) = nb?;
        if path.contains(&n) {
            return None;
        }
        path.push(n);
        node = n;
        prev = d;
    }
    Some(path)
}
