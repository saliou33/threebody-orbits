"""Property tests on the Rust integrator through the `tb` CLI (Hypothesis)."""
import json
import subprocess

from hypothesis import given, settings, strategies as st

from threebody.pipeline import TB

masses = st.sampled_from([(1, 1, 1), (1, 0.8, 0.6), (0.6, 1, 0.8), (1, 0.6, 0.8)])
# Body 3 inside the free-fall domain, away from the binary-collision corners.
xs = st.floats(-0.4, 0.4)
ys = st.floats(0.15, 0.8)


def orbit(m, x, y, tau):
    out = subprocess.run([TB, "orbit", *map(str, m), repr(x), repr(y), repr(tau), "2"],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def inside(x, y):
    return (x + 0.5) ** 2 + y * y <= 1 and (x - 0.5) ** 2 + y * y <= 1


@settings(max_examples=25, deadline=None)
@given(masses, xs, ys, st.floats(0.2, 1.0))
def test_energy_conserved_and_angular_momentum_zero(m, x, y, tau):
    if not inside(x, y):
        return
    o = orbit(m, x, y, tau)
    if o["rmin"] < 1e-3:  # near-collision: not what the scan keeps anyway
        return
    assert o["dE_rel"] < 1e-11
    assert abs(o["L"]) < 1e-14  # starts at rest, so L = 0 exactly


@settings(max_examples=25, deadline=None)
@given(masses, xs, ys, st.floats(0.2, 1.0))
def test_time_reversible(m, x, y, tau):
    if not inside(x, y):
        return
    o = orbit(m, x, y, tau)
    if o["rmin"] < 1e-2:
        return
    assert o["reverse_err"] < 1e-8
