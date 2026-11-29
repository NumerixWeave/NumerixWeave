# Demo 18: True Total-Lagrangian Two-Ring Cracks under Shear + Tension

> **Retired from the current release.** The seed was redesigned on 2026-11-07 together with demo 15's (full rings that the mesh resolves); the full load ramp has not been verified yet. `tools/run_all_demos.py` skips this demo unless `--include-retired` is passed; see `examples/retired_demos.toml`.

The **true Total-Lagrangian** counterpart of demo 15. Same 25 mm cube, two
pre-seeded ring cracks, power-law material, and combined shear+tension loading —
the only physics change is that `formulation: total_lagrangian` is now honored
(demo 15 ran small-strain), with `geometric_stiffness: true`. The combined
xy-shear + z-tension drive makes this the **strongest `K_geo` stress test** of
the true-TL demo set.

## What it demonstrates

- 3D implicit quasi-static analysis
- **True Total-Lagrangian kinematics**: power-law J2 plasticity through the
  Hughes-Winget corotational rate update (A2/A5); internal force assembled as
  `(B + B_NL)ᵀ S` from PK2 stress.
- **`geometric_stiffness: true`** — the assembled consistent tangent is the
  full `K_mat + K_geo`. The combined shear+tension loading drives the largest
  PK2 stresses and rotations of the demo set, so this is where `K_geo`
  contributes most.
- Two full ring cracks (radius 5 mm, isotropic Gaussian tube of width
  `ell0 = 1 mm`) on the x=const and y=const planes, so the combined drive gives
  each ring front a different mode mix. The seed, mesh and seed check are
  demo 15's: AT1 seeds on an AT1 material, `ell0/h = 1.28` on the 32^3 cube,
  nodal `Phi` peak 0.988 (`apps/tifem/tests/regression/test_demo15_18_ring_seed.py`).
- AT1 phase-field fracture via the **history approach** (FISTA box solve on
  `phi` per stagger; a step is accepted once `max|dphi| < 1e-4`), in f64.

## Output stress measure

Output fields carry **Cauchy stress** (with its von-Mises invariant in the
`stress` field), matching the small-strain sibling demo 15 so `stress`/`peeq`
are directly comparable. The PK2 stress used during TL assembly is an internal
transient and is not written.

## A/B against the small-strain sibling (demo 15)

Both demos write a `solver_iteration_diagnostics.csv` under their respective
`output.directory`:

```bash
# small-strain baseline
cd examples/fem/demos/15_qs_two_ring_cracks_shear_tension
TI_BACKEND=cpu uv run python run.py
# true-TL variant
cd ../18_qs_two_ring_cracks_shear_tension
TI_BACKEND=cpu uv run python run.py
```

Compare `results/sim15_two_ring_cracks/solver_iteration_diagnostics.csv`
against `results/sim18_two_ring_cracks/solver_iteration_diagnostics.csv`. Under
the combined shear+tension the TL run's Newton-iteration profile and
load–displacement path should diverge most strongly from the small-strain
baseline, since the geometric tangent and finite-rotation kinematics matter
most here.

## Mesh requirements

| Property     | Value                        |
|--------------|------------------------------|
| Element type | HEX8                         |
| Geometry     | 25 mm cube, 32^3 (`cube_n32`) |
| Point sets   | `sym_z`, `top`               |

`refined_config.yaml` uses a 64^3 cube (`ell0/h = 2.56`, same `ell`) that is not
committed; `run.py` builds it with demo 15's `gen_mesh.py` on first use.

The `meshes/` directory is shared with demo 15 (relative symlink to
`../15_qs_two_ring_cracks_shear_tension/meshes`). On a Windows checkout without
symlink support the link materializes as a text file; copy demo 15's `meshes/`
here if the mesh fails to resolve.

## Running

```bash
uv run python run.py
uv run python run.py refined_config.yaml
TI_BACKEND=cuda uv run python run.py
```

Cost on one Apple-silicon CPU (f64, measured 2026-11-07): 23 s per load step
averaged over the first 10 steps (JIT included), so the 100-step ramp takes
roughly 35-40 minutes; demo 15 (small strain) takes 4.9 s per step.
