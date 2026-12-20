"""Topology words: our syzygy-pair encoding reproduces Li & Liao (2019)."""
import json
import subprocess

import pytest

from threebody.pipeline import TB
from threebody.words import full_sequence, reduce, word

# Li & Liao (2019) free-fall orbits for masses (1, 0.8, 0.6), refined by
# `tb refine` from their 10-digit initial conditions: (F_i, x, y, tau, word).
CASES = [
    ("F5", 1.29088109023607733e-1, 4.01076142742708697e-1, 1.25038243550632600, "AbAbBaBa"),
    ("F1", 4.45314005823521097e-2, 7.40216426832511765e-1, 1.40154989962484233, "AbBa"),
    ("F3", 1.17455603711665524e-1, 7.16752918957124896e-1, 1.36848284613577698, "AbAaBa"),
]


def syzygies(m, x, y, tau):
    out = subprocess.run([TB, "orbit", *map(str, m), repr(x), repr(y), repr(tau), "4"],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


@pytest.mark.parametrize("name,x,y,tau,expected", CASES)
def test_word_matches_li_liao(name, x, y, tau, expected):
    o = syzygies((1, 0.8, 0.6), x, y, tau)
    seq = "".join(map(str, o["syzygies"]))
    half = seq[: len(seq) // 2]
    assert seq == full_sequence(half), "brake orbit must retrace its syzygies"
    assert word(seq) == expected


def test_brake_orbit_word_reduces_to_identity():
    # A brake orbit retraces its path, so the loop is null-homotopic.
    for _, x, y, tau, _ in CASES:
        o = syzygies((1, 0.8, 0.6), x, y, tau)
        assert reduce(word("".join(map(str, o["syzygies"])))) == ""
