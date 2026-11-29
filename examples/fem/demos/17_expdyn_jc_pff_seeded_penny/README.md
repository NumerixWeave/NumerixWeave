# Demo 17 — True Total-Lagrangian Explicit-Dynamic JC + Coupled PFF (Seeded Penny)

> **Retired from the current release.** This demo is not validated: damage is not confined to the seeded penny (~70 % of nodes reach Phi > 0.9). `tools/run_all_demos.py` skips it unless `--include-retired` is passed; see `examples/retired_demos.toml`.

The **true Total-Lagrangian** counterpart of demo 14. Same `impact_bar`
geometry, Johnson-Cook material, seeded penny crack, and explicit
central-difference loop — the only physics change is `formulation:
total_lagrangian`, so the explicit internal force is assembled on the
reference configuration (corotational PK2, §A5 explicit note). Demo 14 ran
small-strain.

* **Mesh.** Same `impact_bar` (5 × 5 × 50 mm) as demos 12/14. The `meshes/`
  directory is shared with demo 14 (relative symlink to
  `../14_expdyn_jc_pff_seeded_penny/meshes`). On a Windows checkout without
  symlink support the link materializes as a text file; copy demo 14's
  `meshes/` here if the mesh fails to resolve.
  `config.yaml` reads `meshes/impact_bar_n10.inp` (0.5 mm cubes, as demo 14): the
  0.5 × 0.5 × 1.0 mm `impact_bar.inp` puts the node layers along the seed
  normal 1.0 mm apart (ell0/h = 0.5), which tifem refuses. `run.py` builds it on
  first use.
  `refined_config.yaml` (ell0 = b = 0.125 mm) reads `meshes/impact_bar_n52.inp`:
  52 × 52 × 520 cubes, h = 0.096 mm, so the seed's ell0/h = 1.30 (tifem refuses a
  pattern seed below 1). The file (~220 MB) is not committed; `run.py` builds it
  with `tools/gen_fem_meshes.py` on first use (~20 s).
* **Physics.** Johnson-Cook J2 viscoplasticity through the Hughes-Winget
  corotational rate update with locally adiabatic Taylor-Quinney heating,
  plus the coupled spall + ASB phase-field fracture model. The PFF stagger
  uses the **history approach**, so every PF time step is one linear CG solve
  (no FISTA box constraint).
* **Initial damage.** A `pattern: penny` seed runs through the PF-CZM PF-FFT
  relaxation in `tiprpo.pre.damage_seeding` (the material's `zhang_spall_pfczm`
  family, with its `Gf`, `ft`, `b`), centred at the bar midspan
  (z = 25 mm) with normal +z, so the post-impact longitudinal tension opens
  the crack.
* **Loading.** Identical to demo 14: −200 m/s initial velocity, the
  `impact_face` Dirichlet ramp decelerates the bar against the wall.

## `geometric_stiffness` is a no-op here

This config intentionally does **not** set `geometric_stiffness`. The explicit
central-difference path assembles no global tangent (it only forms the
internal force and lumped mass), so a geometric-stiffness term has nothing to
contribute. Only the **internal force** gains the TL/PK2 treatment relative to
demo 14.

Note: the schema defaults `geometric_stiffness=True`, so the
explicit+`geometric_stiffness` no-op warning is emitted at parse time
whether the key is present or omitted. It is benign — the small-strain sibling
demo 14 emits the same warning — and silencing it belongs in the schema, not in
this demo.

## Output stress measure

Output fields carry **Cauchy stress** (with its von-Mises invariant in the
`stress` field), matching demo 14 so the `stress`/`peeq`/`temperature` fields
are directly comparable. The PK2 stress used during TL internal-force assembly
is an internal transient and is not written.

## A/B against the small-strain sibling (demo 14)

Run both and compare the per-step diagnostics CSVs:

```bash
# small-strain baseline
cd examples/fem/demos/14_expdyn_jc_pff_seeded_penny
TI_BACKEND=cpu uv run python run.py
# true-TL variant
cd ../17_expdyn_jc_pff_seeded_penny
TI_BACKEND=cpu uv run python run.py
```

Demo 14 writes `results/sim14_seeded_penny/step_diagnostics.csv`; demo 17
writes `results/sim17_seeded_penny/step_diagnostics.csv`. Under the large
rotations near the impact front the TL internal force should diverge from the
small-strain baseline; far from the front the two should track closely.

## Running

```bash
uv run python run.py
TI_BACKEND=cuda uv run python run.py
```
