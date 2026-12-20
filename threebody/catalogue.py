"""Build the orbit catalogue from refined candidates.

Body labels: we always report in the Li & Liao labelling for (1, 0.8, 0.6):
body 1 has mass 1, body 2 mass 0.8, body 3 mass 0.6.

Each free-fall orbit has two rest (brake) points, at t = 0 and t = T/2.
Both are mapped to a canonical starting triangle: the longest side lies on
(−½,0)–(½,0) with the heavier of its two bodies on the left, and the third
body (the "apex") at (x, y), y > 0. The arrangement is named by the apex
mass. Li & Liao (2019) searched two of the six copies: apex 0.6 with x ≥ 0
and apex 1 with x ≤ 0 (their (0.6, 0.8, 1) runs).
"""
from __future__ import annotations

import json
import math
import subprocess

from .pipeline import TB
from .words import word

MASSES = (1.0, 0.8, 0.6)


def run_orbit(m, x, y, tau, samples=0):
    out = subprocess.run([TB, "orbit", *map(str, m), repr(x), repr(y), repr(tau), str(samples)],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def canonical_label(m):
    """Map scan body index (0..2) to Li & Liao label ('1'..'3') by mass."""
    return {i: str(MASSES.index(mi) + 1) for i, mi in enumerate(m)}


def canonical_brake(m, pos):
    """(apex mass, x, y) of a rest configuration given scan masses and positions."""
    p = [(pos[0], pos[1]), (pos[2], pos[3]), (pos[4], pos[5])]
    best = None
    for i, j in ((0, 1), (0, 2), (1, 2)):
        d = math.dist(p[i], p[j])
        if best is None or d > best[0]:
            best = (d, i, j)
    d, i, j = best
    if m[j] > m[i]:
        i, j = j, i
    k = 3 - i - j
    # Similarity sending p_i -> (-1/2, 0), p_j -> (1/2, 0).
    ux, uy = (p[j][0] - p[i][0]) / d, (p[j][1] - p[i][1]) / d
    cx, cy = (p[i][0] + p[j][0]) / 2, (p[i][1] + p[j][1]) / 2
    rx, ry = p[k][0] - cx, p[k][1] - cy
    x = (rx * ux + ry * uy) / d
    y = (-rx * uy + ry * ux) / d
    return m[k], x, abs(y)


def in_li_liao_region(apex, x):
    """Li & Liao searched x >= 0 with side 1-2 longest, for (1, 0.8, 0.6) and
    for (0.6, 0.8, 1). In our canonical frame (heavier base body on the left)
    the second is apex 1 with x <= 0."""
    return (abs(apex - 0.6) < 1e-12 and x >= 0) or (abs(apex - 1.0) < 1e-12 and x <= 0)


def describe(m, x, y, tau):
    """Topology and both canonical rest points of a refined orbit."""
    o = run_orbit(m, x, y, tau)
    lab = canonical_label(m)
    seq = "".join(lab[b - 1] for b in o["syzygies"])
    half = seq[: len(seq) // 2]
    w1 = word(half + half[::-1])
    w2 = word(half[::-1] + half)
    b1 = canonical_brake(m, (-0.5, 0.0, 0.5, 0.0, x, y))
    b2 = canonical_brake(m, o["brake2"])
    return dict(
        seq_half=half, word=min(w1, w2, key=lambda w: (len(w), w)), words=[w1, w2],
        brakes=[b1, b2], rmin_scaled=o["rmin"] * abs(o["E"]),
        dE_rel=o["dE_rel"], return_err=o["return_err"], reverse_err=o["reverse_err"],
        li_liao_region=in_li_liao_region(b1[0], b1[1]) or in_li_liao_region(b2[0], b2[1]),
    )
