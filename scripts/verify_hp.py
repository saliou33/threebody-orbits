"""Independent high-precision verification of free-fall periodic orbits.

Uses heyoka (Taylor method, LLVM JIT) in multiprecision, a different code and
a different arithmetic from the Rust scanner. For each orbit:

1. Newton–Gauss refinement of (x, y, tau) with first-order variational
   equations (quad precision) until the residual stops improving; accepted
   when the velocities at tau are below 1e-22 (double precision stops near 1e-12).
2. Re-integrate to tau in MPFR (PREC2 bits) from the quad initial
   conditions: the velocities must vanish there (a brake orbit stopping at
   T/2 is periodic, see docs/learn/01), and energy must hold.
3. Monodromy matrix over T from the half-period one by time reversal,
   M = R Phi(tau)^-1 R Phi(tau); eigenvalues give linear stability.


Usage:
  python verify_hp.py m1 m2 m3 < "[id] x y tau" lines > JSON lines
Env: PREC1 (Newton bits, default 113 = quad), PREC2 (MPFR bits for the cross-check, default 192); DAMPED=1 for far
starting points (line search, up to 25 iterations).
"""
from __future__ import annotations

import json
import os
import sys
import time

import heyoka as hy
import mpmath as mp
import numpy as np

PREC2 = int(os.environ.get("PREC2", "192"))


def system(m):
    names = ["x1", "y1", "x2", "y2", "x3", "y3", "vx1", "vy1", "vx2", "vy2", "vx3", "vy3"]
    v = hy.make_vars(*names)
    pos = [(v[0], v[1]), (v[2], v[3]), (v[4], v[5])]
    acc = [[0, 0], [0, 0], [0, 0]]
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            dx = pos[j][0] - pos[i][0]
            dy = pos[j][1] - pos[i][1]
            r3 = (dx * dx + dy * dy) ** -1.5
            acc[i][0] = acc[i][0] + m[j] * dx * r3
            acc[i][1] = acc[i][1] + m[j] * dy * r3
    rhs = [v[6], v[7], v[8], v[9], v[10], v[11],
           acc[0][0], acc[0][1], acc[1][0], acc[1][1], acc[2][0], acc[2][1]]
    return list(zip(v, rhs))


def free_fall(m, x, y):
    """Initial state (mp) and its derivative w.r.t. (x, y)."""
    mt = m[0] + m[1] + m[2]
    pos = [mp.mpf(-0.5), mp.mpf(0), mp.mpf(0.5), mp.mpf(0), x, y]
    cx = (m[0] * pos[0] + m[1] * pos[2] + m[2] * pos[4]) / mt
    cy = (m[0] * pos[1] + m[1] * pos[3] + m[2] * pos[5]) / mt
    q = [pos[0] - cx, pos[1] - cy, pos[2] - cx, pos[3] - cy, pos[4] - cx, pos[5] - cy] + [mp.mpf(0)] * 6
    f = m[2] / mt
    dq = mp.zeros(12, 2)
    for b in range(3):
        dq[2 * b, 0] = (1 if b == 2 else 0) - f
        dq[2 * b + 1, 1] = (1 if b == 2 else 0) - f
    return q, dq


def energy(m, q):
    e = mp.mpf(0)
    for b in range(3):
        e += m[b] * (q[6 + 2 * b] ** 2 + q[7 + 2 * b] ** 2) / 2
    for i, j in ((0, 1), (0, 2), (1, 2)):
        e -= m[i] * m[j] / mp.sqrt((q[2 * j] - q[2 * i]) ** 2 + (q[2 * j + 1] - q[2 * i + 1]) ** 2)
    return e


class Flow:
    """heyoka integrator in quad (real128, 113 bits) or MPFR precision."""

    def __init__(self, m, prec, variational=True):
        self.prec = prec
        mp.mp.prec = max(prec, 113)
        self.m = [mp.mpf(str(v)) for v in m]
        if prec == 113:
            self.fp, self.num = hy.real128, (lambda v: hy.real128(str(v)))
            kw = dict(fp_type=hy.real128)
        else:
            self.fp, self.num = hy.real, (lambda v: hy.real(str(v), prec))
            kw = dict(fp_type=hy.real, prec=prec)
        sysm = system([self.num(v) for v in m])
        self.nvar = 12 * 13 if variational else 12
        eqs = hy.var_ode_sys(sysm, hy.var_args.vars, order=1) if variational else sysm
        init = np.array([self.num(0.0)] * 12)
        init[0], init[2], init[4], init[5] = self.num(-0.5), self.num(0.5), self.num(0.1), self.num(0.3)
        self.ta = hy.taylor_adaptive(eqs, init, compact_mode=True, **kw)

    def run(self, q0, t):
        """State and (if variational) 12x12 state-transition matrix at time t."""
        ta = self.ta
        dig = self.prec // 3 + 10
        ta.time = self.num(0)
        st = ta.state.copy()
        for i in range(len(st)):
            st[i] = self.num(0)
        for i in range(12):
            st[i] = self.num(mp.nstr(q0[i], dig))
        if self.nvar > 12:
            for i in range(12):
                st[12 + i * 12 + i] = self.num(1)
        ta.state[:] = st
        ta.propagate_until(self.num(mp.nstr(t, dig)))
        s = ta.state
        q = [mp.mpf(str(s[i])) for i in range(12)]
        if self.nvar == 12:
            return q, None
        phi = mp.matrix(12, 12)
        for i in range(12):
            for j in range(12):
                phi[i, j] = mp.mpf(str(s[12 + i * 12 + j]))
        return q, phi

    def accel(self, q):
        a = [mp.mpf(0)] * 6
        for i in range(3):
            for j in range(3):
                if i != j:
                    dx = q[2 * j] - q[2 * i]
                    dy = q[2 * j + 1] - q[2 * i + 1]
                    r3 = (dx * dx + dy * dy) ** mp.mpf(-1.5)
                    a[2 * i] += self.m[j] * dx * r3
                    a[2 * i + 1] += self.m[j] * dy * r3
        return a

    def residual(self, x, y, tau):
        q0, dq0 = free_fall(self.m, x, y)
        q, phi = self.run(q0, tau)
        r = mp.matrix([q[6], q[7], q[8], q[9]])
        return q, phi, dq0, r, mp.norm(r)

    def newton(self, x, y, tau, max_it=8, damped=False):
        """Gauss-Newton on (x, y, tau). Iterates until the residual stops
        improving (the precision floor, which rises with the orbit's
        instability) and returns the best iterate. With damped=True (far
        starts, e.g. near-collision candidates) a step is halved until the
        residual drops, up to 6 times."""
        mp.mp.prec = self.prec
        x, y, tau = mp.mpf(x), mp.mpf(y), mp.mpf(tau)
        hist = []
        best = None
        stall = 0
        q, phi, dq0, r, res = self.residual(x, y, tau)
        for it in range(max_it):
            hist.append(float(mp.log10(res)) if res > 0 else -999)
            if best is None or res < best[3] / 10:
                stall = 0
            else:
                stall += 1
            if best is None or res < best[3]:
                best = (x, y, tau, res, it, phi)
            if res < mp.mpf(10) ** -25 or (stall >= 2 and res < mp.mpf(10) ** -15):
                break
            a = self.accel(q)
            J = mp.matrix(4, 3)
            for i in range(4):
                for c in range(2):
                    J[i, c] = sum(phi[6 + i, k] * dq0[k, c] for k in range(12))
                J[i, 2] = a[i]
            try:
                dz = mp.lu_solve(J.T * J, J.T * r)
            except ZeroDivisionError:
                break
            lam = mp.mpf(1)
            nres = None
            for _ in range(7 if damped else 1):
                nx, ny, nt = x - lam * dz[0], y - lam * dz[1], tau - lam * dz[2]
                if ny > 0 and nt > 0:
                    try:
                        nq, nphi, ndq0, nr, nres = self.residual(nx, ny, nt)
                    except Exception:  # noqa: BLE001  (integration blew up)
                        nres = None
                    if nres is not None and (not damped or nres < res):
                        break
                lam /= 2
            else:
                break
            if nres is None:
                break
            x, y, tau, q, phi, dq0, r, res = nx, ny, nt, nq, nphi, ndq0, nr, nres
        bx, by, bt, bres, bit, bphi = best
        self.last_phi = bphi
        return bx, by, bt, bres, bit, hist


def stability(phi):
    """Non-trivial monodromy eigenvalues. 8 of the 12 eigenvalues are 1 for
    symmetry reasons; the other 4 come in pairs (lam, 1/lam)."""
    ev = mp.eig(phi, left=False, right=False)
    mods = sorted((abs(e) for e in ev), reverse=True)
    return ev, mods


def main():
    """Quad-precision Newton + monodromy, then an MPFR re-integration of the
    full period from the quad initial conditions (a different arithmetic)."""
    m = [float(v) for v in sys.argv[1:4]]
    prec1 = int(os.environ.get("PREC1", "113"))  # >113: MPFR Newton for orbits whose quad floor is above 1e-22
    q = Flow(m, prec1)
    q160 = None  # built on first need: MPFR Newton for quad-floor stalls
    hi = Flow(m, PREC2, variational=False)
    for line in sys.stdin:
        v = line.split()
        if len(v) < 3:
            continue
        oid = v.pop(0) if len(v) == 4 else None
        t0 = time.time()
        try:
            damped = os.environ.get("DAMPED") == "1"
            x, y, tau, res, it, hist = q.newton(v[0], v[1], v[2], max_it=25 if damped else 8, damped=damped)
        except Exception as e:  # noqa: BLE001  (singular Jacobian, step failure)
            print(json.dumps(dict(id=oid, m=m, x0=v[0], y0=v[1], tau0=v[2], converged=False,
                                  error=str(e)[:200])), flush=True)
            continue
        ok = res < mp.mpf(10) ** -22
        used, bits = q, prec1
        if not ok and prec1 == 113 and res < mp.mpf(10) ** -15:
            # Quad rounding floor of a very unstable orbit: finish at 160 bits.
            try:
                q160 = q160 or Flow(m, 160)
                x, y, tau, res, it2, hist2 = q160.newton(str(x), str(y), str(tau), max_it=4)
                it, hist, used, bits = it + it2, hist + hist2, q160, 160
                ok = res < mp.mpf(10) ** -22
            except Exception:  # noqa: BLE001
                pass
        out = dict(id=oid, m=m, x0=v[0], y0=v[1], tau0=v[2], newton_iters=it, newton_log10res=hist,
                   converged=bool(ok), prec_bits=bits, newton_version=2)
        if ok:
            # Monodromy over the full period from the half-period matrix, using
            # time reversal R(q, p) = (q, -p): M = R Phi(tau)^-1 R Phi(tau).
            mp.mp.prec = 113
            phi = used.last_phi
            R = mp.diag([1] * 6 + [-1] * 6)
            M = R * mp.inverse(phi) * R * phi
            ev, mods = stability(M)
            # Independent MPFR run to tau: velocities must vanish there.
            mp.mp.prec = PREC2
            q0, _ = free_fall(hi.m, x, y)
            qh, _ = hi.run(q0, tau)
            vhalf = max(abs(qh[i]) for i in range(6, 12))
            e0, e1 = energy(hi.m, q0), energy(hi.m, qh)
            E = abs(e0)
            out.update(
                x=mp.nstr(x, 32), y=mp.nstr(y, 32), tau=mp.nstr(tau, 32),
                T=mp.nstr(2 * tau, 32), E=mp.nstr(e0, 32),
                Tstar=mp.nstr(2 * tau * E ** mp.mpf(1.5), 25),
                v_half_mp=mp.nstr(vhalf, 3), v_half_scaled_mp=mp.nstr(vhalf / mp.sqrt(E), 3),
                dE_rel_mp=mp.nstr(abs((e1 - e0) / e0), 3),
                eig_moduli=[mp.nstr(v, 12) for v in mods],
                eig=[[mp.nstr(mp.re(e), 12), mp.nstr(mp.im(e), 12)] for e in ev],
                prec2_bits=PREC2,
            )
        out["seconds"] = round(time.time() - t0, 1)
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
