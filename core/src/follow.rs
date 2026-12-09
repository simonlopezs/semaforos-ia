//! Longitudinal model: port of src/simulation/car_following.py
//! (ACC = IDM blended with the Constant-Acceleration Heuristic).

pub const IDM_DELTA: f64 = 4.0;
pub const ACC_COOLNESS: f64 = 0.99;

/// Something ahead: gap to its rear (m), its speed and acceleration.
#[derive(Clone, Copy, Debug)]
pub struct Obstacle {
    pub gap: f64,
    pub speed: f64,
    pub acc: f64,
}

/// Inputs of car_following.acc_acceleration that come from the vehicle and driver.
#[derive(Clone, Copy, Debug)]
pub struct Follower {
    pub speed: f64,
    pub max_acceleration: f64,
    pub acceleration_usage: f64,
    pub b: f64,
    pub s0: f64,
    pub t: f64,
}

#[inline]
pub fn acc_acceleration(f: &Follower, v0: f64, obstacles: &[Obstacle]) -> f64 {
    let a_max = (f.max_acceleration * f.acceleration_usage).max(0.1);
    let b = f.b;
    let speed = f.speed;
    let free = if v0 > 0.1 { 1.0 - (speed / v0).powi(4) } else { -1.0 };
    let mut result = (a_max * free).max(-b);
    let sqrt_ab = 2.0 * (a_max * b).sqrt();
    for o in obstacles {
        let s = o.gap.max(0.1);
        let dv = speed - o.speed;
        let s_star = f.s0 + (speed * f.t + speed * dv / sqrt_ab).max(0.0);
        let r = s_star / s;
        let a_idm = a_max * (free - r * r);

        let a_l = o.acc.min(a_max);
        let a_cah = if o.speed * dv <= -2.0 * s * a_l {
            let denom = o.speed * o.speed - 2.0 * s * a_l;
            if denom > 1e-6 { speed * speed * a_l / denom } else { a_l }
        } else {
            let p = dv.max(0.0);
            a_l - p * p / (2.0 * s)
        };
        let acc = if a_idm >= a_cah {
            a_idm
        } else {
            (1.0 - ACC_COOLNESS) * a_idm + ACC_COOLNESS * (a_cah + b * ((a_idm - a_cah) / b).tanh())
        };
        if acc < result {
            result = acc;
        }
    }
    result
}

/// car_following.safe_gap_behind: gap a follower needs ahead to brake comfortably.
#[inline]
pub fn safe_gap_behind(speed: f64, s0: f64, t: f64, b: f64) -> f64 {
    s0 + speed * t + speed * speed / (2.0 * b)
}
