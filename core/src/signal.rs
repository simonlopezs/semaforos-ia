//! Signal controller: port of src/simulation/models/signal_controller.py.
//!
//! GREEN(stage k) → YELLOW(stage k) → ALL_RED → GREEN(stage k+1), FIXED
//! (fixed greens in order) or EXTERNAL (`request_stage`, with min/max green).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interval {
    Green = 0,
    Yellow = 1,
    AllRed = 2,
}

impl Interval {
    pub fn from_code(c: i64) -> Self {
        match c {
            1 => Interval::Yellow,
            2 => Interval::AllRed,
            _ => Interval::Green,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Fixed = 0,
    External = 1,
}

/// What a vehicle sees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Light {
    Green = 0,
    Yellow = 1,
    Red = 2,
}

#[derive(Clone, Debug)]
pub struct Controller {
    pub node: u32,
    pub fixed_green: Vec<f64>,
    pub min_green: Vec<f64>,
    pub max_green: Vec<f64>,
    pub yellow: f64,
    pub all_red: f64,
    pub offset: f64,
    pub mode: Mode,
    pub group: i32,
    // runtime
    pub current_stage: usize,
    pub interval: Interval,
    pub time_in_interval: f64,
    pub target_stage: Option<usize>,
    pub requested_stage: Option<usize>,
    pub switches: u64,
    /// Plan queued by `set_plan`: applied when the running cycle ends.
    pub pending_plan: Option<Vec<f64>>,
    /// Controller clock (s): starts at the simulation time, advanced in `step`.
    pub clock: f64,
    /// Coordination (A52): stage 0 should start at `phase + k * period` on the clock.
    pub sync: Option<Sync>,
    /// Extra seconds on the green of stage 0 in the cycle in progress (closed loop on `sync`).
    pub shift_now: f64,
    /// Clock time at which stage 0 last started (NaN before the first start seen).
    pub last_start: f64,
}

/// Target phase of a coordinated controller; `lo`/`hi` bound the stage-0 green
/// the correction may produce.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sync {
    pub period: f64,
    pub phase: f64,
    pub lo: f64,
    pub hi: f64,
}

impl Controller {
    pub fn n_stages(&self) -> usize {
        self.fixed_green.len()
    }

    pub fn cycle_length(&self) -> f64 {
        self.fixed_green.iter().sum::<f64>() + self.n_stages() as f64 * (self.yellow + self.all_red)
    }

    /// State for a movement/approach whose stage grants are `grant` (bit k = stage k).
    #[inline]
    pub fn light(&self, grant: u64) -> Light {
        if (grant >> self.current_stage) & 1 == 0 {
            return Light::Red;
        }
        match self.interval {
            Interval::Green => Light::Green,
            Interval::Yellow => Light::Yellow,
            Interval::AllRed => Light::Red,
        }
    }

    pub fn request_stage(&mut self, stage: usize) -> Result<(), String> {
        if stage >= self.n_stages() {
            return Err(format!("stage {stage} out of range"));
        }
        self.requested_stage = Some(stage);
        Ok(())
    }

    /// Queue new fixed greens (clamped to [lo, hi]); they replace the plan
    /// when the controller is about to start stage 0 again, i.e. at the end
    /// of the cycle in progress (no green is cut, no yellow/all-red skipped).
    pub fn set_plan(&mut self, greens: &[f64], lo: f64, hi: f64) -> Result<(), String> {
        if greens.len() != self.n_stages() {
            return Err(format!("{} greens for {} stages", greens.len(), self.n_stages()));
        }
        let g: Vec<f64> = greens.iter().map(|x| x.clamp(lo, hi)).collect();
        if self.n_stages() < 2 {
            self.fixed_green = g;
        } else {
            self.pending_plan = Some(g);
        }
        Ok(())
    }

    /// Start (or stop, with None) steering the start of stage 0 to
    /// `phase + k * period` (clock time). Each time stage 0 starts, its green is
    /// lengthened or shortened by the error of the NEXT start (never beyond
    /// [lo, hi]); the rest is corrected in the following cycles. Without it
    /// nothing changes.
    pub fn set_sync(&mut self, sync: Option<Sync>) {
        self.sync = sync;
        if sync.is_none() {
            self.shift_now = 0.0;
        }
    }

    pub fn apply_offset(&mut self) {
        let c = self.cycle_length();
        if self.mode == Mode::Fixed && c > 0.0 {
            self.step(self.offset.rem_euclid(c));
        }
    }

    pub fn step(&mut self, dt: f64) {
        self.clock += dt;
        self.time_in_interval += dt;
        loop {
            match self.interval {
                Interval::Green => {
                    let Some((nxt, green_end)) = self.green_decision() else { return };
                    self.time_in_interval -= green_end;
                    self.target_stage = Some(nxt);
                    self.interval = Interval::Yellow;
                }
                Interval::Yellow => {
                    if self.time_in_interval < self.yellow {
                        return;
                    }
                    self.time_in_interval -= self.yellow;
                    self.interval = Interval::AllRed;
                }
                Interval::AllRed => {
                    if self.time_in_interval < self.all_red {
                        return;
                    }
                    self.time_in_interval -= self.all_red;
                    self.current_stage = self.target_stage.take().expect("target stage");
                    if self.current_stage == 0 {
                        if let Some(g) = self.pending_plan.take() {
                            self.fixed_green = g;
                        }
                    }
                    if self.current_stage == 0 {
                        self.on_stage0_start();
                    }
                    self.interval = Interval::Green;
                    self.switches += 1;
                }
            }
        }
    }

    /// Stage 0 has just started (time_in_interval = time already elapsed in it).
    fn on_stage0_start(&mut self) {
        let start = self.clock - self.time_in_interval;
        self.last_start = start;
        self.shift_now = 0.0;
        let Some(sy) = self.sync else { return };
        if self.mode != Mode::Fixed || self.n_stages() < 2 || sy.period <= 0.0 {
            return;
        }
        let predicted = start + self.cycle_length();
        let k = ((predicted - sy.phase) / sy.period).round();
        let err = sy.phase + k * sy.period - predicted;
        let g0 = self.fixed_green[0];
        self.shift_now = err.clamp(sy.lo - g0, (sy.hi - g0).max(sy.lo - g0));
    }

    fn green_decision(&mut self) -> Option<(usize, f64)> {
        let n = self.n_stages();
        if n < 2 {
            return None;
        }
        let t = self.time_in_interval;
        let following = (self.current_stage + 1) % n;
        if self.mode == Mode::Fixed {
            let mut limit = self.fixed_green[self.current_stage];
            if self.current_stage == 0 {
                limit += self.shift_now;
            }
            return if t >= limit { Some((following, limit)) } else { None };
        }
        let mut req = self.requested_stage;
        if req == Some(self.current_stage) {
            self.requested_stage = None;
            req = None;
        }
        if let Some(r) = req {
            if t >= self.min_green[self.current_stage] {
                self.requested_stage = None;
                return Some((r, t));
            }
        }
        let max_g = self.max_green[self.current_stage];
        if t >= max_g {
            self.requested_stage = None;
            return Some((req.unwrap_or(following), max_g));
        }
        None
    }
}
