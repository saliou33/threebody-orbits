//! `tb` command line: free-fall scan, Newton refinement, orbit report.
//!
//! tb scan   m1 m2 m3 tstar_max kthr nx ny row0 row1   > candidates
//! tb refine m1 m2 m3 < "x y tau" lines                > refined lines
//! tb refine2 m1 m2 m3 < "x y tau" lines               > same, exact Jacobian + Levenberg-Marquardt
//! tb orbit  m1 m2 m3 x y tau nsamples                 > JSON
use std::io::{self, BufRead, BufWriter, Write};
use tb::*;

const MAX_STEPS: usize = 4_000_000;

fn f(a: &str) -> f64 {
    a.parse().unwrap_or_else(|_| panic!("not a number: {a}"))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("usage: tb scan|refine|orbit m1 m2 m3 ...");
        std::process::exit(2);
    }
    let m = [f(&args[2]), f(&args[3]), f(&args[4])];
    match args[1].as_str() {
        "scan" => scan(m, &args[5..]),
        "refine" => refine(m),
        "refine2" => refine2(m),
        "orbit" => orbit(m, &args[5..]),
        other => panic!("unknown command {other}"),
    }
}

/// Grid over the Agekyan–Anosova-type domain: body 3 at (x, y), y > 0,
/// |r3 - r1| <= 1 and |r3 - r2| <= 1 (so r12 = 1 is the longest side).
/// x in [-1/2, 1/2] when m1 != m2, else [0, 1/2].
fn scan(m: [f64; 3], a: &[String]) {
    let (tstar_max, kthr) = (f(&a[0]), f(&a[1]));
    let (nx, ny) = (f(&a[2]) as usize, f(&a[3]) as usize);
    let (row0, row1) = (f(&a[4]) as usize, f(&a[5]) as usize);
    let xmin = if m[0] == m[1] { 0.0 } else { -0.5 };
    let ymax = 3f64.sqrt() / 2.0;
    let out = io::stdout();
    let mut w = BufWriter::new(out.lock());
    let mut tay = Taylor::new(m, 1e-15);
    for iy in row0..row1.min(ny) {
        let y = ymax * (iy as f64 + 0.5) / ny as f64;
        for ix in 0..nx {
            let x = xmin + (0.5 - xmin) * (ix as f64 + 0.5) / nx as f64;
            if (x + 0.5).powi(2) + y * y > 1.0 || (x - 0.5).powi(2) + y * y > 1.0 {
                continue;
            }
            let q = free_fall_state(&m, x, y);
            let e = energy(&m, &q).abs();
            let tau_max = 0.5 * tstar_max / e.powf(1.5);
            let mut rmin = f64::INFINITY;
            let mut hits: Vec<(f64, f64)> = Vec::new();
            let (_, _, steps) = tay.propagate(&q, tau_max, MAX_STEPS, |t0, h, t| {
                let (_, dk0) = t.kinetic_at(0.0);
                let (_, dk1) = t.kinetic_at(h);
                rmin = rmin.min(min_distance(&t.state_at(0.0)));
                if t0 > 0.0 && dk0 < 0.0 && dk1 >= 0.0 {
                    // Bisection on dK/dt inside the step.
                    let (mut lo, mut hi) = (0.0, h);
                    for _ in 0..60 {
                        let mid = 0.5 * (lo + hi);
                        if t.kinetic_at(mid).1 < 0.0 { lo = mid } else { hi = mid }
                    }
                    let k = t.kinetic_at(lo).0 / e;
                    if k < kthr {
                        hits.push((t0 + lo, k));
                    }
                }
                rmin * e > 1e-6
            });
            for (tau, k) in hits {
                writeln!(w, "{x:.17e} {y:.17e} {tau:.17e} {k:.6e} {:.4e} {steps}", rmin * e).unwrap();
            }
        }
        w.flush().unwrap();
    }
}

/// Free-fall velocities at time tau (bodies 1 and 2; body 3 follows from P = 0),
/// scaled so the residual is dimensionless.
fn residual(tay: &mut Taylor, m: &[f64; 3], x: f64, y: f64, tau: f64) -> Option<([f64; 4], [f64; 4], f64)> {
    if !(y > 0.0 && tau > 0.0 && x.is_finite() && x.abs() < 2.0 && y < 2.0) {
        return None;
    }
    let q = free_fall_state(m, x, y);
    let e = energy(m, &q).abs();
    let (end, reached, _) = tay.propagate(&q, tau, 400_000, |_, _, _| true);
    if reached != tau || !end.iter().all(|v| v.is_finite()) {
        return None;
    }
    tay.coefficients(&end);
    let s = 1.0 / e.sqrt();
    let r = [end[6] * s, end[7] * s, end[8] * s, end[9] * s];
    let a = [tay.c[6][1] * s, tay.c[7][1] * s, tay.c[8][1] * s, tay.c[9][1] * s];
    Some((r, a, e))
}

fn norm(r: &[f64; 4]) -> f64 {
    r.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn refine(m: [f64; 3]) {
    let mut tay = Taylor::new(m, 1e-16);
    let stdin = io::stdin();
    let out = io::stdout();
    let mut w = BufWriter::new(out.lock());
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        let v: Vec<f64> = line.split_whitespace().map(f).collect();
        let (mut x, mut y, mut tau) = (v[0], v[1], v[2]);
        let Some((mut r, mut _a, mut e)) = residual(&mut tay, &m, x, y, tau) else {
            writeln!(w, "FAIL {x:.17e} {y:.17e} {tau:.17e} inf 0 0 0").unwrap();
            continue;
        };
        let mut res = norm(&r);
        let mut it = 0;
        let mut ok = false;
        while it < 40 {
            it += 1;
            if res < 1e-12 {
                ok = true;
                break;
            }
            // Give up on candidates that are not converging.
            if (it > 8 && res > 1e-5) || (it > 15 && res > 1e-9) || it > 25 {
                break;
            }
            // Jacobian columns: d/dx, d/dy by central differences, d/dtau = a(tau).
            let d = 1e-7;
            let (Some((rxp, _, _)), Some((rxm, _, _)), Some((ryp, _, _)), Some((rym, _, _))) = (
                residual(&mut tay, &m, x + d, y, tau),
                residual(&mut tay, &m, x - d, y, tau),
                residual(&mut tay, &m, x, y + d, tau),
                residual(&mut tay, &m, x, y - d, tau),
            ) else {
                break;
            };
            let at = _a;
            let mut j = [[0.0; 3]; 4];
            for i in 0..4 {
                j[i][0] = (rxp[i] - rxm[i]) / (2.0 * d);
                j[i][1] = (ryp[i] - rym[i]) / (2.0 * d);
                j[i][2] = at[i];
            }
            let dz = match lstsq(&j, &r) {
                Some(dz) => dz,
                None => break,
            };
            // Damped update.
            let mut lam = 1.0;
            let mut improved = false;
            while lam > 1e-4 {
                let (nx, ny, nt) = (x - lam * dz[0], y - lam * dz[1], tau - lam * dz[2]);
                if nt <= 0.0 || ny <= 0.0 {
                    lam *= 0.5;
                    continue;
                }
                let Some((nr, na, ne)) = residual(&mut tay, &m, nx, ny, nt) else {
                    lam *= 0.5;
                    continue;
                };
                let nres = norm(&nr);
                if nres < res {
                    x = nx; y = ny; tau = nt; r = nr; _a = na; e = ne; res = nres;
                    improved = true;
                    break;
                }
                lam *= 0.5;
            }
            if !improved {
                break;
            }
        }
        let tstar = 2.0 * tau * e.powf(1.5);
        writeln!(w, "{} {x:.17e} {y:.17e} {tau:.17e} {res:.3e} {it} {e:.17e} {tstar:.15e}",
                 if ok { "OK" } else { "FAIL" }).unwrap();
        w.flush().unwrap();
    }
}

/// Least squares via 3x3 normal equations (Cramer).
fn lstsq(j: &[[f64; 3]; 4], r: &[f64; 4]) -> Option<[f64; 3]> {
    let mut a = [[0.0; 3]; 3];
    let mut b = [0.0; 3];
    for p in 0..3 {
        for q in 0..3 {
            a[p][q] = (0..4).map(|i| j[i][p] * j[i][q]).sum();
        }
        b[p] = (0..4).map(|i| j[i][p] * r[i]).sum();
    }
    let det = |m: &[[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(&a);
    if d.abs() < 1e-300 || !d.is_finite() {
        return None;
    }
    let mut z = [0.0; 3];
    for c in 0..3 {
        let mut ac = a;
        for p in 0..3 {
            ac[p][c] = b[p];
        }
        z[c] = det(&ac) / d;
    }
    Some(z)
}

/// Full-period report: conservation, return error, syzygy sequence, samples.
fn orbit(m: [f64; 3], a: &[String]) {
    let (x, y, tau) = (f(&a[0]), f(&a[1]), f(&a[2]));
    let ns = f(&a[3]) as usize;
    let mut tay = Taylor::new(m, 1e-16);
    let q = free_fall_state(&m, x, y);
    let (e0, l0) = (energy(&m, &q), angular_momentum(&m, &q));
    let period = 2.0 * tau;
    let mut syz: Vec<(f64, u8)> = Vec::new();
    let mut samples: Vec<(f64, State)> = Vec::new();
    let mut next = 0usize;
    let mut rmin = f64::INFINITY;
    let mut steps_total = 0;
    let (end, _, steps) = tay.propagate(&q, period, MAX_STEPS, |t0, h, t| {
        let a0 = signed_area(&t.state_at(0.0));
        let a1 = signed_area(&t.state_at(h));
        rmin = rmin.min(min_distance(&t.state_at(0.0)));
        if a0 != 0.0 && a0.signum() != a1.signum() {
            let (mut lo, mut hi) = (0.0, h);
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                if signed_area(&t.state_at(mid)).signum() == a0.signum() { lo = mid } else { hi = mid }
            }
            syz.push((t0 + lo, middle_body(&t.state_at(lo))));
        }
        while next < ns && (next as f64) * period / ns as f64 <= t0 + h {
            let ts = next as f64 * period / ns as f64;
            samples.push((ts, t.state_at(ts - t0)));
            next += 1;
        }
        true
    });
    steps_total += steps;
    let e1 = energy(&m, &end);
    let ret: f64 = (0..12).map(|v| (end[v] - q[v]).abs()).fold(0.0, f64::max);
    // Time-reversal check: back from tau with reversed velocities lands at rest.
    let (half, _, _) = tay.propagate(&q, tau, MAX_STEPS, |_, _, _| true);
    let vmax = (6..12).map(|v| half[v].abs()).fold(0.0, f64::max);
    // Reversibility: flip velocities at tau and integrate tau more.
    let mut flipped = half;
    for v in 6..12 {
        flipped[v] = -flipped[v];
    }
    let (back, _, _) = tay.propagate(&flipped, tau, MAX_STEPS, |_, _, _| true);
    let rev: f64 = (0..12).map(|v| (back[v] + if v >= 6 { 0.0 } else { -q[v] }).abs()).fold(0.0, f64::max);
    let mut o = String::new();
    o.push_str(&format!(
        "{{\"m\":[{},{},{}],\"x\":{x:.17e},\"y\":{y:.17e},\"tau\":{tau:.17e},\"E\":{e0:.17e},\"L\":{l0:.3e},\"dE_rel\":{:.3e},\"return_err\":{ret:.3e},\"v_half_max\":{vmax:.3e},\"reverse_err\":{rev:.3e},\"rmin\":{rmin:.6e},\"steps\":{steps_total},",
        m[0], m[1], m[2], ((e1 - e0) / e0).abs()
    ));
    o.push_str(&format!(
        "\"brake2\":[{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}],",
        half[0], half[1], half[2], half[3], half[4], half[5]
    ));
    o.push_str("\"syzygies\":[");
    o.push_str(&syz.iter().map(|(_, b)| b.to_string()).collect::<Vec<_>>().join(","));
    o.push_str("],\"syzygy_times\":[");
    o.push_str(&syz.iter().map(|(t, _)| format!("{t:.6}")).collect::<Vec<_>>().join(","));
    o.push_str("],\"samples\":[");
    o.push_str(
        &samples
            .iter()
            .map(|(_, s)| format!("[{:.5},{:.5},{:.5},{:.5},{:.5},{:.5}]", s[0], s[1], s[2], s[3], s[4], s[5]))
            .collect::<Vec<_>>()
            .join(","),
    );
    o.push_str("]}");
    println!("{o}");
}

/// Residual and exact Jacobian (dual numbers through the integrator).
fn residual_dual(td: &mut tb::dual::TaylorD, tay: &mut Taylor, m: &[f64; 3], x: f64, y: f64, tau: f64)
    -> Option<([f64; 4], [[f64; 3]; 4], f64)> {
    if !(y > 0.0 && tau > 0.0 && x.is_finite() && x.abs() < 2.0 && y < 2.0) {
        return None;
    }
    let e = energy(m, &free_fall_state(m, x, y)).abs();
    let end = td.propagate(&tb::dual::free_fall_dual(m, x, y), tau, 400_000)?;
    let vals = tb::dual::values(&end);
    if !vals.iter().all(|v| v.is_finite()) {
        return None;
    }
    tay.coefficients(&vals);
    let s = 1.0 / e.sqrt();
    let mut r = [0.0; 4];
    let mut j = [[0.0; 3]; 4];
    for i in 0..4 {
        r[i] = end[6 + i].v * s;
        j[i][0] = end[6 + i].d[0] * s;
        j[i][1] = end[6 + i].d[1] * s;
        j[i][2] = tay.c[6 + i][1] * s;
    }
    Some((r, j, e))
}

/// Gauss-Newton (backtracking, then Levenberg-Marquardt) with the exact Jacobian: reaches near-collision orbits
/// that the finite-difference Newton in `refine` loses.
fn refine2(m: [f64; 3]) {
    let mut tay = Taylor::new(m, 1e-16);
    let mut td = tb::dual::TaylorD::new(m, 1e-16);
    let stdin = io::stdin();
    let out = io::stdout();
    let mut w = BufWriter::new(out.lock());
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        let v: Vec<f64> = line.split_whitespace().map(f).collect();
        let (mut x, mut y, mut tau) = (v[0], v[1], v[2]);
        let Some((mut r, mut j, mut e)) = residual_dual(&mut td, &mut tay, &m, x, y, tau) else {
            writeln!(w, "FAIL {x:.17e} {y:.17e} {tau:.17e} inf 0 0 0").unwrap();
            continue;
        };
        let mut res = norm(&r);
        let mut it = 0;
        while it < 40 && res >= 1e-12 {
            it += 1;
            let mut a = [[0.0; 3]; 3];
            let mut bb = [0.0; 3];
            for p in 0..3 {
                for q in 0..3 {
                    a[p][q] = (0..4).map(|i| j[i][p] * j[i][q]).sum();
                }
                bb[p] = (0..4).map(|i| j[i][p] * r[i]).sum();
            }
            // Gauss-Newton step with backtracking; if that fails, increasingly
            // damped Levenberg-Marquardt steps.
            let mut tries: Vec<(f64, f64)> = (0..8).map(|k| (0.0, 0.5f64.powi(k))).collect();
            tries.extend([1e-4, 1e-2, 1.0, 1e2].iter().map(|&mu| (mu, 1.0)));
            let mut improved = false;
            for (mu, lam) in tries {
                let mut am = a;
                for p in 0..3 {
                    am[p][p] *= 1.0 + mu;
                }
                let Some(dz) = solve3(&am, &bb) else { continue };
                let (nx, ny, nt) = (x - lam * dz[0], y - lam * dz[1], tau - lam * dz[2]);
                if let Some((nr, nj, ne)) = residual_dual(&mut td, &mut tay, &m, nx, ny, nt) {
                    if norm(&nr) < res {
                        x = nx; y = ny; tau = nt; r = nr; j = nj; e = ne; res = norm(&r);
                        improved = true;
                        break;
                    }
                }
            }
            if !improved {
                break;
            }
        }
        let tstar = 2.0 * tau * e.powf(1.5);
        writeln!(w, "{} {x:.17e} {y:.17e} {tau:.17e} {res:.3e} {it} {e:.17e} {tstar:.15e}",
                 if res < 1e-12 { "OK" } else { "FAIL" }).unwrap();
        w.flush().unwrap();
    }
}

fn solve3(a: &[[f64; 3]; 3], b: &[f64; 3]) -> Option<[f64; 3]> {
    let det = |m: &[[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(a);
    if d.abs() < 1e-300 || !d.is_finite() {
        return None;
    }
    let mut z = [0.0; 3];
    for c in 0..3 {
        let mut ac = *a;
        for p in 0..3 {
            ac[p][c] = b[p];
        }
        z[c] = det(&ac) / d;
    }
    Some(z)
}
