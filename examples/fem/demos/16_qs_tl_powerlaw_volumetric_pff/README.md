# Demo 16: True Total-Lagrangian Power-Law Plasticity + Volumetric-Driven PFF

> **Retired from the current release.** This demo is not validated: crack onset threshold is ~100x the loading, so it never cracks. `tools/run_all_demos.py` skips it unless `--include-retired` is passed; see `examples/retired_demos.toml`.

The **true Total-Lagrangian** counterpart of demo 13. Same mesh, material,
boundary conditions, and PFF driver — the only physics change is that
`formulation: total_lagrangian` is now *honored* (demo 13 ran small-strain),
so the internal force and consistent tangent are assembled on the reference
configuration.

## What it demonstrates

- 3D implicit quasi-static analysis
- **True Total-Lagrangian kinematics**: power-law J2 plasticity integrated
  through the Hughes-Winget corotational rate update (A2/A5), with the
  internal force assembled as `(B + B_NL)ᵀ S` from PK2 stress.
- **`geometric_stiffness: true`** — the assembled consistent tangent is the
  full `K_mat + K_geo`; the geometric term scales with the (degraded) PK2
  stress. This demo exercises the `K_geo` path.
- Phase-field fracture driven by the **volumetric (tensile) strain energy
  component**: `psi+ = 0.5 * K * <trace(eps)>_+^2`
- Staggered alternating minimization (outer Newton on u, inner box-constrained
  FISTA on phi)

## Output stress measure

Output fields carry **Cauchy stress** (and its von-Mises invariant in the
`stress` field), consistent with the small-strain sibling demo 13. The PK2
stress used internally during TL assembly is a transient and is not written.
This makes the `stress`/`peeq` fields directly comparable between demos 13 and
16.

## A/B against the small-strain sibling (demo 13)

Both demos write a `solver_iteration_diagnostics.csv` under their respective
`output.directory`. To compare the true-TL response against the small-strain
baseline:

```bash
# small-strain baseline
cd examples/fem/demos/13_qs_tl_powerlaw_volumetric_pff
TI_BACKEND=cpu uv run python run.py
# true-TL variant
cd ../16_qs_tl_powerlaw_volumetric_pff
TI_BACKEND=cpu uv run python run.py
```

Then diff `results/sim04_qs_tl_powerlaw_volumetric_pff/solver_iteration_diagnostics.csv`
against `results/sim16_qs_tl_powerlaw_volumetric_pff/solver_iteration_diagnostics.csv`.
Under finite rotation the TL run should show a different load–displacement path
and Newton-iteration profile; under small strain + small rotation the two
should converge to the same response.

## Mesh requirements

| Property     | Value                        |
|--------------|------------------------------|
| Element type | HEX8                         |
| Geometry     | Notched bar                  |
| Point sets   | `bottom`, `top`              |

The `meshes/` directory is shared with demo 13 (relative symlink to
`../13_qs_tl_powerlaw_volumetric_pff/meshes`). On a Windows checkout without
symlink support (`git config core.symlinks=false`) the link materializes as a
text file; copy demo 13's `meshes/` into this directory if the mesh fails to
resolve.

## Running

```bash
uv run python run.py                  # uses ./config.yaml
uv run python run.py path/to/cfg.yaml
TI_BACKEND=cuda uv run python run.py   # override Taichi backend
```
