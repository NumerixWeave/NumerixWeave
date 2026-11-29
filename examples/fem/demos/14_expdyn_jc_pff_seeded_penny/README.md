# Demo 14 — Explicit Dynamic JC + Coupled PFF with Seeded Penny Crack

> **Retired from the current release.** This demo is not validated: fracture never activates. `tools/run_all_demos.py` skips it unless `--include-retired` is passed; see `examples/retired_demos.toml`.

3D explicit-dynamic impact of an AISI 4340 steel bar that already carries
a sharp penny-shaped crack at its midspan when the simulation begins.

* **Mesh.** Same `impact_bar` geometry (5 × 5 × 50 mm) as demo 12, but
  `config.yaml` (and `_spall_cfl03.yaml`) read `meshes/impact_bar_n10.inp`:
  10 × 10 × 100 cubes of 0.5 mm. Demo 12's `impact_bar.inp` has 0.5 × 0.5 × 1.0 mm
  elements, so the seed (ell0 = 0.5 mm, normal z) would see node layers 1.0 mm
  apart along its normal (ell0/h = 0.5); tifem measures h along the seed normal
  and refuses that. `run.py` builds the file on first use (not committed).
  `refined_config.yaml` (ell0 = b = 0.125 mm) reads `meshes/impact_bar_n52.inp`:
  52 × 52 × 520 cubes, h = 0.096 mm, so the seed's ell0/h = 1.30 (tifem refuses a
  pattern seed below 1). The file (~220 MB) is not committed; `run.py` builds it
  with `tools/gen_fem_meshes.py` on first use (~20 s).
* **Physics.** Johnson-Cook J2 viscoplasticity with locally adiabatic
  Taylor-Quinney heating, plus the coupled spall + ASB phase-field
  fracture model. The PFF stagger uses the **history approach** here, so
  every PF time step is one linear CG solve (no FISTA box constraint).
* **Initial damage.** `physics.damage.initial_damage` lists one
  `pattern: penny` seed that runs through the PF-CZM PF-FFT relaxation (the
  material's `zhang_spall_pfczm` family; tifem refuses a seed of another family) in
  `tiprpo.pre.damage_seeding`. The penny disc is centred at the bar
  midspan (z = 25 mm) with its normal along +z, so the post-impact
  longitudinal tension opens the crack. The seeder populates `Phi`,
  `Phi0`, and the GP `History` field with the equilibrium `H_seed_floor`,
  which makes the seeded crack irreversible from t = 0 under the history
  update rule.
* **Loading.** Identical to demo 12: −200 m/s initial velocity, the
  `impact_face` Dirichlet ramp decelerates the bar against the wall.

```bash
uv run python run.py
TI_BACKEND=cuda uv run python run.py
```

Compare against demo 12 to see how the pre-seeded crack changes the
fracture pattern and the time at which the bar separates.
