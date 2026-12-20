//! Forward-mode automatic differentiation through the Taylor integrator.
//!
//! `D3` carries a value and its derivatives with respect to the two free-fall
//! parameters (x, y). Running the same Taylor recurrences on `D3` numbers,
//! with the step sizes chosen from the values only, gives the exact derivative
//! of the numerical flow: the Jacobian the Newton solver needs, without finite
//! differences.
use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::ORDER;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct D3 {
    pub v: f64,
    pub d: [f64; 2],
}

impl D3 {
    pub fn c(v: f64) -> Self {
        D3 { v, d: [0.0; 2] }
    }
    pub fn powf(self, a: f64) -> Self {
        let p = self.v.powf(a);
        let k = a * self.v.powf(a - 1.0);
        D3 { v: p, d: [k * self.d[0], k * self.d[1]] }
    }
}

impl Add for D3 {
    type Output = D3;
    fn add(self, o: D3) -> D3 {
        D3 { v: self.v + o.v, d: [self.d[0] + o.d[0], self.d[1] + o.d[1]] }
    }
}
impl Sub for D3 {
    type Output = D3;
    fn sub(self, o: D3) -> D3 {
        D3 { v: self.v - o.v, d: [self.d[0] - o.d[0], self.d[1] - o.d[1]] }
    }
}
impl Neg for D3 {
    type Output = D3;
    fn neg(self) -> D3 {
        D3 { v: -self.v, d: [-self.d[0], -self.d[1]] }
    }
}
impl Mul for D3 {
    type Output = D3;
    fn mul(self, o: D3) -> D3 {
        D3 { v: self.v * o.v, d: [self.d[0] * o.v + self.v * o.d[0], self.d[1] * o.v + self.v * o.d[1]] }
    }
}
impl Mul<f64> for D3 {
    type Output = D3;
    fn mul(self, k: f64) -> D3 {
        D3 { v: self.v * k, d: [self.d[0] * k, self.d[1] * k] }
    }
}
impl Div for D3 {
    type Output = D3;
    fn div(self, o: D3) -> D3 {
        let q = self.v / o.v;
        D3 { v: q, d: [(self.d[0] - q * o.d[0]) / o.v, (self.d[1] - q * o.d[1]) / o.v] }
    }
}

const NV: usize = 12;
const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
pub type StateD = [D3; NV];

/// Taylor coefficients of the flow on dual numbers (same recurrences as `Taylor`).
pub struct TaylorD {
    pub m: [f64; 3],
    pub tol: f64,
    pub c: [[D3; ORDER + 1]; NV],
}

impl TaylorD {
    pub fn new(m: [f64; 3], tol: f64) -> Self {
        TaylorD { m, tol, c: [[D3::default(); ORDER + 1]; NV] }
    }

    pub fn coefficients(&mut self, q: &StateD) {
        let mut dx = [[D3::default(); ORDER + 1]; 3];
        let mut dy = [[D3::default(); ORDER + 1]; 3];
        let mut s = [[D3::default(); ORDER + 1]; 3];
        let mut w = [[D3::default(); ORDER + 1]; 3];
        for v in 0..NV {
            self.c[v][0] = q[v];
        }
        for k in 0..ORDER {
            let mut acc = [D3::default(); 6];
            for (p, &(i, j)) in PAIRS.iter().enumerate() {
                dx[p][k] = self.c[2 * j][k] - self.c[2 * i][k];
                dy[p][k] = self.c[2 * j + 1][k] - self.c[2 * i + 1][k];
                let mut sk = D3::default();
                for l in 0..=k {
                    sk = sk + dx[p][l] * dx[p][k - l] + dy[p][l] * dy[p][k - l];
                }
                s[p][k] = sk;
                if k == 0 {
                    w[p][0] = sk.powf(-1.5);
                } else {
                    let mut wk = D3::default();
                    for l in 0..k {
                        wk = wk + s[p][k - l] * w[p][l] * (-1.5 * (k - l) as f64 - l as f64);
                    }
                    w[p][k] = wk / (s[p][0] * k as f64);
                }
                let (mut fx, mut fy) = (D3::default(), D3::default());
                for l in 0..=k {
                    fx = fx + dx[p][l] * w[p][k - l];
                    fy = fy + dy[p][l] * w[p][k - l];
                }
                acc[2 * i] = acc[2 * i] + fx * self.m[j];
                acc[2 * i + 1] = acc[2 * i + 1] + fy * self.m[j];
                acc[2 * j] = acc[2 * j] - fx * self.m[i];
                acc[2 * j + 1] = acc[2 * j + 1] - fy * self.m[i];
            }
            let inv = 1.0 / (k as f64 + 1.0);
            for v in 0..6 {
                self.c[v][k + 1] = self.c[v + 6][k] * inv;
                self.c[v + 6][k + 1] = acc[v] * inv;
            }
        }
    }

    /// Same rule as `Taylor::step_size`, on the values only.
    pub fn step_size(&self) -> f64 {
        let (mut n0, mut n1, mut n2) = (0.0f64, 0.0f64, 0.0f64);
        for v in 0..NV {
            n0 = n0.max(self.c[v][0].v.abs());
            n1 = n1.max(self.c[v][ORDER - 1].v.abs());
            n2 = n2.max(self.c[v][ORDER].v.abs());
        }
        let eps = self.tol * n0.max(1.0);
        let h1 = (eps / n1).powf(1.0 / (ORDER as f64 - 1.0));
        let h2 = (eps / n2).powf(1.0 / ORDER as f64);
        h1.min(h2) * (-0.7 / (ORDER as f64 - 1.0)).exp()
    }

    pub fn state_at(&self, h: f64) -> StateD {
        let mut q = [D3::default(); NV];
        for (v, qv) in q.iter_mut().enumerate() {
            let c = &self.c[v];
            let mut x = c[ORDER];
            for k in (0..ORDER).rev() {
                x = x * h + c[k];
            }
            *qv = x;
        }
        q
    }

    /// Integrate for exactly `t` > 0; returns None if the step cap is hit.
    pub fn propagate(&mut self, q: &StateD, t: f64, max_steps: usize) -> Option<StateD> {
        let mut cur = *q;
        let mut now = 0.0;
        for _ in 0..max_steps {
            if now >= t {
                return Some(cur);
            }
            self.coefficients(&cur);
            let h = self.step_size().min(t - now);
            cur = self.state_at(h);
            now = if h == t - now { t } else { now + h };
        }
        if now >= t { Some(cur) } else { None }
    }
}

/// Free-fall start on dual numbers: derivatives with respect to (x, y).
pub fn free_fall_dual(m: &[f64; 3], x: f64, y: f64) -> StateD {
    let mut q = [D3::default(); NV];
    let base = crate::free_fall_state(m, x, y);
    let f = m[2] / (m[0] + m[1] + m[2]);
    for b in 0..3 {
        let own = if b == 2 { 1.0 } else { 0.0 };
        q[2 * b] = D3 { v: base[2 * b], d: [own - f, 0.0] };
        q[2 * b + 1] = D3 { v: base[2 * b + 1], d: [0.0, own - f] };
    }
    q
}

/// Values of a dual state (for cross-checks with `Taylor`).
pub fn values(q: &StateD) -> [f64; NV] {
    let mut o = [0.0; NV];
    for v in 0..NV {
        o[v] = q[v].v;
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Taylor;

    #[test]
    fn dual_values_match_plain_flow_and_derivative_matches_differences() {
        let m = [1.0, 0.8, 0.6];
        let (x, y, t) = (0.12, 0.41, 1.1);
        let mut td = TaylorD::new(m, 1e-16);
        let qd = td.propagate(&free_fall_dual(&m, x, y), t, 1_000_000).unwrap();
        let mut tp = Taylor::new(m, 1e-16);
        let (qp, _, _) = tp.propagate(&crate::free_fall_state(&m, x, y), t, 1_000_000, |_, _, _| true);
        for v in 0..NV {
            assert!((qd[v].v - qp[v]).abs() < 1e-12);
        }
        let h = 1e-6;
        let (qa, _, _) = tp.propagate(&crate::free_fall_state(&m, x + h, y), t, 1_000_000, |_, _, _| true);
        let (qb, _, _) = tp.propagate(&crate::free_fall_state(&m, x - h, y), t, 1_000_000, |_, _, _| true);
        for v in 0..NV {
            let fd = (qa[v] - qb[v]) / (2.0 * h);
            assert!((qd[v].d[0] - fd).abs() < 1e-5 * (1.0 + fd.abs()), "var {v}: {} vs {fd}", qd[v].d[0]);
        }
    }
}
