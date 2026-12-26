# threebody-orbits: free-fall periodic orbits for masses 1, 0.8, 0.6

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25450528.svg)](https://doi.org/10.5281/zenodo.25450528)

A catalogue of periodic orbits of the planar Newtonian three-body problem
(G = 1) in which the three bodies start at rest, for the mass set
{1, 0.8, 0.6}, with scale-free period T\* = T·|E|^{3/2} ≤ 40.

- **1,367 distinct orbits**, found by a grid search over all six copies of
  the starting-triangle space and Newton refinement in double precision
  (quad precision for orbits with near-collisions).
- **95 orbits match** the 96 entries with T\* ≤ 40 published by Li & Liao (2019, New Astronomy 70, 22;
  [arXiv:1805.07980](https://arxiv.org/abs/1805.07980)), who list this mass
  set as (1, 0.8, 0.6) and as (0.6, 0.8, 1); one orbit appears in both
  lists. **1,272 are not in their tables**,
  and we found no other catalogue of unequal-mass free-fall orbits.
- **All 1,367 orbits are verified at high precision** (1,272 of them new):
  quad-precision Newton with variational equations (heyoka) brings the
  velocities at T/2 below 1e-22 (MPFR Newton at 160 bits for the few whose
  quad floor is higher), and an independent 192-bit MPFR integration
  from those initial conditions confirms the stop at T/2 (velocities below
  1e-21).
- **Stability:** none of the verified orbits is linearly stable.
- **Not complete:** of the 96 Li & Liao orbits with T\* ≤ 40 our grid
  found 77, the quad-precision finder 18 more, and one (F67) only from their
  printed initial conditions. Orbits with very close binary encounters
  cannot be refined in double precision; the finder (`scripts/find_hp.py`,
  orbits marked `recovered` in the JSON) has only tried part of the failed
  grid starts, so more surely remain.

Context: Doron-Arad and Mossel ([arXiv:2612.22767](https://arxiv.org/abs/2612.22767), December 2026 preprint) show that predicting three-body motion in general is PSPACE-hard; this catalogue does something narrower, listing specific periodic orbits. The same sensitivity to small errors is why each orbit here is re-verified by an independent high-precision integration rather than trusted from one run.

## The setup

Bodies 1 and 2 (the two masses on the longest side, heavier on the left) at
(−½, 0) and (½, 0), the third body (the "apex") at (x, y), all at rest; the
centre of mass is then moved to the origin. Columns `m_left, m_right, m_apex`
give the masses. Every free-fall periodic orbit is a brake orbit: it comes to
rest again at T/2 in another triangle (given in `other_rest_point`), then
retraces its path. `tau` = T/2.

`word` is the free-group word from the syzygy sequence in the Li & Liao
convention (23→a, 32→A, 13→b, 31→B, 12→bA, 21→aB, body 1 = mass 1, body 2 =
mass 0.8, body 3 = mass 0.6), not reduced (it reduces to the identity for any
brake orbit). Of the two possible starting rest points we print the shorter,
then alphabetically first word; `data/catalogue.json` has both.

## Files

| File | Content |
|---|---|
| `data/catalogue.csv` | One row per orbit: id, known/new, status, T\*, masses, x, y, tau, word, stability, largest monodromy multiplier, the other rest point |
| `data/catalogue.json` | Same plus both rest triangles, all monodromy moduli, residuals, energy |
| `data/reference/` | Li & Liao's orbits for this mass set, refined by our code from their 10-digit tables |
| `scripts/verify_hp.py` | Independent high-precision verifier (heyoka, quad + MPFR) |
| `scripts/find_hp.py` | Quad-precision finder used for near-collision orbits |
| `scripts/check_catalogue.py` | Fast re-check of every verified orbit in double precision |
| `core/` | Rust Taylor-series integrator (order 20) with `tb orbit/refine/scan` |
| `rest_points.png` | Where every orbit comes to rest, by arrangement |
| `stability.png` | Period against largest monodromy multiplier, verified orbits |

## Check it yourself

```bash
cd core && cargo build --release && cd ..
python3 -m venv .venv && . .venv/bin/activate && pip install pytest hypothesis
python -m pytest -q
python scripts/check_catalogue.py
```

High precision (Python 3.12, Linux; ~1 minute per orbit):

```bash
pip install -r requirements-lock.txt    # the exact versions; or: pip install heyoka numpy mpmath
python - <<'PY' > one.txt
import csv
r = next(row for row in csv.DictReader(open("data/catalogue.csv")) if row["status"] == "verified")
print(r["m_left"], r["m_right"], r["m_apex"], r["x"], r["y"], r["tau"])
PY
read ml mr ma x y tau < one.txt
echo "$x $y $tau" | python scripts/verify_hp.py $ml $mr $ma
```

The output's `Tstar` must match the catalogue, with `converged: true` and
`v_half_scaled_mp` below 1e-20.

## How this was made

Serigne Saliou Lo directed the work and is responsible for the results. The searches, programs and text were made
with AI assistance (Claude, Anthropic). Every orbit was checked by a separate high-precision integration. This release has not been peer-reviewed.

## Licence

Data (`data/`, `rest_points.png`, `stability.png`): [CC BY 4.0](data/LICENSE). Code: [Apache-2.0](LICENSE).
Li & Liao's published initial conditions in `data/reference/` are cited, re-derived values.

Please cite as: Serigne Saliou Lo, *threebody-orbits: unequal-mass free-fall periodic orbits of the three-body problem*, version 1.4 (2026-12-23), Zenodo, https://doi.org/10.5281/zenodo.25450528 (this DOI covers all versions; each release also has its own, e.g. v1.1 is 10.5281/zenodo.25450529); see `CITATION.cff`.

## Author and contact

Serigne Saliou Lo, ORCID [0009-0002-6889-5042](https://orcid.org/0009-0002-6889-5042), saliou@zaleo.dev. Corrections and cross-checks are welcome as GitHub issues or by e-mail.
