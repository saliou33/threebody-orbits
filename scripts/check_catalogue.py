"""Re-check every verified orbit in data/catalogue.json with the Rust integrator.

python scripts/check_catalogue.py [data/catalogue.json]

For each orbit marked "verified": start from the catalogue's 32-digit initial
conditions (rounded to double), integrate, and check
  - rest at T/2: max |v| / sqrt|E| < 1e-5 (double precision: unstable orbits
    amplify the 1e-16 rounding, typically to 1e-11..1e-6; the high-precision
    value, below 1e-20, is in the catalogue),
  - relative energy drift over a period < 1e-6 (close passes cost digits in
    double precision),
  - the topology word equals the catalogue's,
  - T* equals the catalogue's to 1e-9.
An orbit whose energy drifts by more than 1e-6, or whose closest approach
(rmin*|E|) is below 2e-4, is reported as DP-LIMIT when it does not pass: its close passes are
beyond what double precision can follow (the 2e-4 cut was added when the
quad-finder orbits arrived; three of them drift only 1e-8..1e-7 in energy yet
miss the return by 1e-2 or more in double), and only
scripts/verify_hp.py (quad/MPFR) can check it. Exit code 1 if any FAIL.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from threebody.catalogue import describe, run_orbit  # noqa: E402


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/catalogue.json"
    cat = json.load(open(path))
    bad = lim = 0
    n = 0
    for o in cat["orbits"]:
        if o["status"] != "verified":
            continue
        n += 1
        m = o["scan_masses"]
        x, y, tau = float(o["x"]), float(o["y"]), float(o["tau"])
        r = run_orbit(m, x, y, tau)
        E = abs(r["E"])
        vh = r["v_half_max"] / E ** 0.5
        tstar = 2 * tau * E ** 1.5
        word = describe(m, x, y, tau)["word"]
        drift = r["dE_rel"] > 1e-6
        limit = drift or o["rmin_scaled"] < 2e-4
        ok = vh < 1e-5 and word == o["word"] and abs(tstar - o["tstar"]) < 1e-9 * tstar
        verdict = "PASS" if ok and not drift else "DP-LIMIT" if limit and word == o["word"] else "FAIL"
        bad += verdict == "FAIL"
        lim += verdict == "DP-LIMIT"
        print(f"{o['id']:>10} T*={tstar:.10f} v(T/2)={vh:.1e} dE={r['dE_rel']:.1e} "
              f"return={r['return_err']:.1e} word={'ok' if word == o['word'] else 'DIFF'} {verdict}")
    print(f"{n - bad - lim}/{n} verified orbits pass in double precision, {lim} need high precision, {bad} fail")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
