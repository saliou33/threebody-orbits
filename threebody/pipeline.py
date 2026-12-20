"""Scan → cluster → refine helpers around the `tb` binary."""
from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TB = os.environ.get("TB_BIN", str(ROOT / "core/target/release/tb"))


def energy_free_fall(m, x, y):
    """|E| of the free-fall start (bodies at (-1/2,0), (1/2,0), (x,y), at rest)."""
    r12 = 1.0
    r13 = math.hypot(x + 0.5, y)
    r23 = math.hypot(x - 0.5, y)
    return m[0] * m[1] / r12 + m[0] * m[2] / r13 + m[1] * m[2] / r23


def read_candidates(paths):
    out = []
    for p in paths:
        for line in open(p):
            v = line.split()
            if len(v) >= 5:
                out.append(tuple(float(t) for t in v[:5]))
    return out


def cluster(cands, m, cell, kmax=1.0, rel_t=0.02, rmin_floor=1e-6):
    """Keep the best (lowest K/|E|) candidate per neighbourhood in (x, y, T*)."""
    rows = []
    for x, y, tau, k, rmin in cands:
        if k > kmax or rmin < rmin_floor:
            continue
        ts = 2 * tau * energy_free_fall(m, x, y) ** 1.5
        rows.append((k, x, y, tau, ts))
    rows.sort()
    kept: list[tuple] = []
    grid: dict[tuple[int, int], list[tuple]] = {}
    for k, x, y, tau, ts in rows:
        gx, gy = int(x / cell), int(y / cell)
        clash = False
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                for (_, x2, y2, _, t2) in grid.get((gx + dx, gy + dy), []):
                    if abs(x2 - x) <= 2.5 * cell and abs(y2 - y) <= 2.5 * cell and abs(t2 - ts) < rel_t * ts:
                        clash = True
                        break
                if clash:
                    break
            if clash:
                break
        if not clash:
            r = (k, x, y, tau, ts)
            kept.append(r)
            grid.setdefault((gx, gy), []).append(r)
    return kept


def refine(m, rows, nice=15):
    """Run `tb refine` on (x, y, tau) rows; returns parsed result dicts."""
    inp = "".join(f"{x!r} {y!r} {tau!r}\n" for x, y, tau in rows)
    out = subprocess.run(["nice", "-n", str(nice), TB, "refine", *map(str, m)],
                         input=inp, capture_output=True, text=True, check=True).stdout
    res = []
    for line in out.splitlines():
        v = line.split()
        res.append(dict(status=v[0], x=float(v[1]), y=float(v[2]), tau=float(v[3]),
                        res=float(v[4]), iters=int(v[5]), E=float(v[6]), tstar=float(v[7])))
    return res
