//! Planar Newtonian three-body problem (G = 1): a high-order Taylor-series
//! integrator with dense output, plus the free-fall helpers used by the scan
//! and the Newton refinement.
//!
//! State layout: `[x1, y1, x2, y2, x3, y3, vx1, vy1, vx2, vy2, vx3, vy3]`.

pub mod dual;

pub const ORDER: usize = 20;
const NV: usize = 12;
const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

pub type State = [f64; NV];

/// Taylor integrator. Holds the coefficients of the last step so callers can
/// evaluate the solution anywhere inside it (dense output).
pub struct Taylor {
    pub m: [f64; 3],
    pub tol: f64,
    /// `c[v][k]`: k-th normalised derivative of variable v at the step start.
    pub c: [[f64; ORDER + 1]; NV],
    dx: [[f64; ORDER + 1]; 3],
    dy: [[f64; ORDER + 1]; 3],
    s: [[f64; ORDER + 1]; 3],
    w: [[f64; ORDER + 1]; 3],
}

impl Taylor {
    pub fn new(m: [f64; 3], tol: f64) -> Self {
        Taylor {
            m,
            tol,
            c: [[0.0; ORDER + 1]; NV],
            dx: [[0.0; ORDER + 1]; 3],
            dy: [[0.0; ORDER + 1]; 3],
            s: [[0.0; ORDER + 1]; 3],
            w: [[0.0; ORDER + 1]; 3],
        }
    }

    /// Fill `self.c` with the Taylor coefficients of the flow at `q`.
    pub fn coefficients(&mut self, q: &State) {
        for v in 0..NV {
            self.c[v][0] = q[v];
        }
        for k in 0..ORDER {
            let mut acc = [0.0f64; 6];
            for (p, &(i, j)) in PAIRS.iter().enumerate() {
                self.dx[p][k] = self.c[2 * j][k] - self.c[2 * i][k];
                self.dy[p][k] = self.c[2 * j + 1][k] - self.c[2 * i + 1][k];
                let mut sk = 0.0;
                for l in 0..=k {
                    sk += self.dx[p][l] * self.dx[p][k - l] + self.dy[p][l] * self.dy[p][k - l];
                }
                self.s[p][k] = sk;
                // w = s^(-3/2), Jorba–Zou power recurrence.
                if k == 0 {
                    self.w[p][0] = sk.powf(-1.5);
                } else {
                    let mut wk = 0.0;
                    for l in 0..k {
                        wk += (-1.5 * (k - l) as f64 - l as f64) * self.s[p][k - l] * self.w[p][l];
                    }
                    self.w[p][k] = wk / (k as f64 * self.s[p][0]);
                }
                let (mut fx, mut fy) = (0.0, 0.0);
                for l in 0..=k {
                    fx += self.dx[p][l] * self.w[p][k - l];
                    fy += self.dy[p][l] * self.w[p][k - l];
                }
                acc[2 * i] += self.m[j] * fx;
                acc[2 * i + 1] += self.m[j] * fy;
                acc[2 * j] -= self.m[i] * fx;
                acc[2 * j + 1] -= self.m[i] * fy;
            }
            let inv = 1.0 / (k as f64 + 1.0);
            for v in 0..6 {
                self.c[v][k + 1] = self.c[v + 6][k] * inv;
                self.c[v + 6][k + 1] = acc[v] * inv;
            }
        }
    }

    /// Jorba–Zou step size from the last two coefficients.
    pub fn step_size(&self) -> f64 {
        let (mut n0, mut n1, mut n2) = (0.0f64, 0.0f64, 0.0f64);
        for v in 0..NV {
            n0 = n0.max(self.c[v][0].abs());
            n1 = n1.max(self.c[v][ORDER - 1].abs());
            n2 = n2.max(self.c[v][ORDER].abs());
        }
        let eps = self.tol * n0.max(1.0);
        let h1 = (eps / n1).powf(1.0 / (ORDER as f64 - 1.0));
        let h2 = (eps / n2).powf(1.0 / ORDER as f64);
        h1.min(h2) * (-0.7 / (ORDER as f64 - 1.0)).exp()
    }

    /// Evaluate variable `v` and its time derivative at offset `h` in the step.
    #[inline]
    pub fn eval(&self, v: usize, h: f64) -> (f64, f64) {
        let c = &self.c[v];
        let mut x = c[ORDER];
        let mut d = ORDER as f64 * c[ORDER];
        for k in (1..ORDER).rev() {
            x = x * h + c[k];
            d = d * h + k as f64 * c[k];
        }
        (x * h + c[0], d)
    }

    pub fn state_at(&self, h: f64) -> State {
        let mut q = [0.0; NV];
        for (v, qv) in q.iter_mut().enumerate() {
            *qv = self.eval(v, h).0;
        }
        q
    }

    /// Kinetic energy and its time derivative at offset `h`.
    pub fn kinetic_at(&self, h: f64) -> (f64, f64) {
        let (mut k, mut dk) = (0.0, 0.0);
        for b in 0..3 {
            for a in 0..2 {
                let (v, acc) = self.eval(6 + 2 * b + a, h);
                k += 0.5 * self.m[b] * v * v;
                dk += self.m[b] * v * acc;
            }
        }
        (k, dk)
    }

    /// Integrate from `q` for exactly `t` (may be negative). `obs(t0, h, self)`
    /// is called after the coefficients of each step are known; returning
    /// `false` stops early. Returns the final state, the time reached and
    /// the number of steps.
    pub fn propagate<F>(&mut self, q: &State, t: f64, max_steps: usize, mut obs: F) -> (State, f64, usize)
    where
        F: FnMut(f64, f64, &Taylor) -> bool,
    {
        let dir = t.signum();
        let mut cur = *q;
        let mut now = 0.0;
        let mut n = 0;
        while (t - now) * dir > 0.0 && n < max_steps {
            self.coefficients(&cur);
            let mut h = self.step_size();
            let left = (t - now).abs();
            if h >= left {
                h = left;
            }
            let hs = h * dir;
            if !obs(now, hs, self) {
                return (cur, now, n);
            }
            cur = self.state_at(hs);
            now = if h == left { t } else { now + hs };
            n += 1;
        }
        (cur, now, n)
    }
}

pub fn energy(m: &[f64; 3], q: &State) -> f64 {
    let mut e = 0.0;
    for b in 0..3 {
        e += 0.5 * m[b] * (q[6 + 2 * b].powi(2) + q[7 + 2 * b].powi(2));
    }
    for &(i, j) in PAIRS.iter() {
        let r = ((q[2 * j] - q[2 * i]).powi(2) + (q[2 * j + 1] - q[2 * i + 1]).powi(2)).sqrt();
        e -= m[i] * m[j] / r;
    }
    e
}

pub fn angular_momentum(m: &[f64; 3], q: &State) -> f64 {
    (0..3).map(|b| m[b] * (q[2 * b] * q[7 + 2 * b] - q[2 * b + 1] * q[6 + 2 * b])).sum()
}

pub fn momentum(m: &[f64; 3], q: &State) -> [f64; 2] {
    let mut p = [0.0; 2];
    for b in 0..3 {
        p[0] += m[b] * q[6 + 2 * b];
        p[1] += m[b] * q[7 + 2 * b];
    }
    p
}

pub fn min_distance(q: &State) -> f64 {
    PAIRS
        .iter()
        .map(|&(i, j)| ((q[2 * j] - q[2 * i]).powi(2) + (q[2 * j + 1] - q[2 * i + 1]).powi(2)).sqrt())
        .fold(f64::INFINITY, f64::min)
}

/// Free-fall start: bodies 1, 2 at (∓1/2, 0), body 3 at (x, y), all at rest,
/// shifted so the centre of mass is at the origin.
pub fn free_fall_state(m: &[f64; 3], x: f64, y: f64) -> State {
    let pos = [-0.5, 0.0, 0.5, 0.0, x, y];
    let mt = m[0] + m[1] + m[2];
    let cx = (m[0] * pos[0] + m[1] * pos[2] + m[2] * pos[4]) / mt;
    let cy = (m[0] * pos[1] + m[1] * pos[3] + m[2] * pos[5]) / mt;
    let mut q = [0.0; NV];
    for b in 0..3 {
        q[2 * b] = pos[2 * b] - cx;
        q[2 * b + 1] = pos[2 * b + 1] - cy;
    }
    q
}

/// Twice the signed area of the triangle; its zeros are syzygies.
pub fn signed_area(q: &State) -> f64 {
    (q[2] - q[0]) * (q[5] - q[1]) - (q[3] - q[1]) * (q[4] - q[0])
}

/// Index (1-based) of the body lying between the other two on a collinear
/// configuration.
pub fn middle_body(q: &State) -> u8 {
    // Project on the direction of the longest side.
    let mut best = (0usize, 1usize, -1.0f64);
    for &(i, j) in PAIRS.iter() {
        let d = (q[2 * j] - q[2 * i]).powi(2) + (q[2 * j + 1] - q[2 * i + 1]).powi(2);
        if d > best.2 {
            best = (i, j, d);
        }
    }
    (3 - best.0 - best.1 + 1) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn figure_eight() -> ([f64; 3], State) {
        // Chenciner–Montgomery figure-eight (Šuvakov setup, equal masses).
        let (p1, p2) = (0.3471128135672417, 0.532726851767674);
        let q = [-1.0, 0.0, 1.0, 0.0, 0.0, 0.0, p1, p2, p1, p2, -2.0 * p1, -2.0 * p2];
        ([1.0; 3], q)
    }

    #[test]
    fn conserves_energy_momentum_and_angular_momentum() {
        let (m, q) = figure_eight();
        let mut t = Taylor::new(m, 1e-16);
        let (e0, l0) = (energy(&m, &q), angular_momentum(&m, &q));
        let (end, _, _) = t.propagate(&q, 60.0, 1_000_000, |_, _, _| true);
        assert!(((energy(&m, &end) - e0) / e0).abs() < 1e-12);
        assert!((angular_momentum(&m, &end) - l0).abs() < 1e-12);
        let p = momentum(&m, &end);
        assert!(p[0].abs() < 1e-12 && p[1].abs() < 1e-12);
    }

    #[test]
    fn figure_eight_returns_after_its_period() {
        let (m, q) = figure_eight();
        let mut t = Taylor::new(m, 1e-16);
        let (end, _, _) = t.propagate(&q, 6.325, 1_000_000, |_, _, _| true);
        let err: f64 = (0..12).map(|v| (end[v] - q[v]).abs()).fold(0.0, f64::max);
        assert!(err < 2e-3, "return error {err}");
    }

    #[test]
    fn time_reversible() {
        let m = [1.0, 0.8, 0.6];
        let q = free_fall_state(&m, 0.1, 0.4);
        let mut t = Taylor::new(m, 1e-16);
        let (fwd, _, _) = t.propagate(&q, 2.0, 1_000_000, |_, _, _| true);
        let (back, _, _) = t.propagate(&fwd, -2.0, 1_000_000, |_, _, _| true);
        let err: f64 = (0..12).map(|v| (back[v] - q[v]).abs()).fold(0.0, f64::max);
        assert!(err < 1e-7, "reversibility error {err}");
    }

    #[test]
    fn dense_output_matches_step_end() {
        let m = [1.0, 1.0, 0.5];
        let q = free_fall_state(&m, 0.2, 0.5);
        let mut t = Taylor::new(m, 1e-16);
        t.coefficients(&q);
        let h = t.step_size();
        let mid = t.state_at(h / 2.0);
        let (direct, _, _) = Taylor::new(m, 1e-16).propagate(&q, h / 2.0, 10, |_, _, _| true);
        let err: f64 = (0..12).map(|v| (mid[v] - direct[v]).abs()).fold(0.0, f64::max);
        assert!(err < 1e-14);
    }
}
