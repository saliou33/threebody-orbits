"""Quad-precision search refinement for near-collision candidates.

Close binary encounters cost double precision too many digits: the residual
becomes noise at the 1e-3 level, and the double-precision Newton (`tb refine`,
`tb refine2`) stalls there. This script redoes the damped Gauss-Newton in
quad precision (heyoka real128) on the plain equations, with forward
differences (step 1e-13) for the x, y columns. That is about four times
cheaper than the variational equations used by verify_hp.py.
Converged points (residual < 1e-18) still go through verify_hp.py.

python find_hp.py m1 m2 m3 < "id x y tau" lines > JSON lines
"""
import json
import os
import sys
import time

import mpmath as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_hp import Flow, energy, free_fall  # noqa: E402

H = mp.mpf("1e-13")


def main():
    m = [float(v) for v in sys.argv[1:4]]
    fl = Flow(m, 113, variational=False)
    mp.mp.prec = 113

    def res_at(x, y, tau):
        q0, _ = free_fall(fl.m, x, y)
        q, _ = fl.run(q0, tau)
        return q, mp.matrix([q[6], q[7], q[8], q[9]])

    for line in sys.stdin:
        v = line.split()
        if len(v) < 4:
            continue
        oid, (x, y, tau) = v[0], (mp.mpf(t) for t in v[1:4])
        t0 = time.time()
        hist = []
        try:
            q, r = res_at(x, y, tau)
            res = mp.norm(r)
            for it in range(30):
                hist.append(round(float(mp.log10(res)), 2))
                if res < mp.mpf("1e-24"):
                    break
                _, rx = res_at(x + H, y, tau)
                _, ry = res_at(x, y + H, tau)
                a = fl.accel(q)
                J = mp.matrix(4, 3)
                for i in range(4):
                    J[i, 0] = (rx[i] - r[i]) / H
                    J[i, 1] = (ry[i] - r[i]) / H
                    J[i, 2] = a[i]
                dz = mp.lu_solve(J.T * J, J.T * r)
                lam = mp.mpf(1)
                for _ in range(8):
                    nx, ny, nt = x - lam * dz[0], y - lam * dz[1], tau - lam * dz[2]
                    if ny > 0 and nt > 0:
                        nq, nr = res_at(nx, ny, nt)
                        if mp.norm(nr) < res:
                            break
                    lam /= 2
                else:
                    break
                x, y, tau, q, r, res = nx, ny, nt, nq, nr, mp.norm(nr)
        except Exception as e:  # noqa: BLE001
            print(json.dumps(dict(id=oid, ok=False, error=str(e)[:200], log10res=hist)), flush=True)
            continue
        E = abs(energy(fl.m, free_fall(fl.m, x, y)[0]))
        print(json.dumps(dict(id=oid, ok=bool(res < mp.mpf("1e-18")), x=mp.nstr(x, 30), y=mp.nstr(y, 30),
                              tau=mp.nstr(tau, 30), Tstar=mp.nstr(2 * tau * E ** mp.mpf(1.5), 20),
                              log10res=hist, seconds=round(time.time() - t0, 1))), flush=True)


if __name__ == "__main__":
    main()
