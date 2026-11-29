# Demo 05: Quench of a Hot Block — Thermo-Mechanical Residual Stresses

> **Retired from the current release.** This demo is not validated: thermal_expansion is never applied, so there is no thermo-mechanical response. `tools/run_all_demos.py` skips it unless `--include-retired` is passed; see `examples/retired_demos.toml`.

## What it demonstrates

- Staggered multi-physics coupling (mechanics ↔ thermal)
- Johnson-Cook plasticity with temperature-dependent yield
- Fourier heat conduction with temperature-dependent properties
- Implicit dynamics (Newmark average-acceleration)
- Thermal boundary conditions (prescribed surface temperature ramp)

## Physics

A steel block initially at 800 °C is rapidly cooled at the surfaces.
The surface contracts first while the core remains hot, creating tensile
thermal stresses at the surface and compression in the core during cooling.
If stresses exceed the (temperature-dependent) yield stress, plastic
deformation occurs.  After full cooldown, residual stresses remain locked
in: typically surface compression and core tension for a quenched block.

The staggered coupling solves mechanics and thermal alternately each step:
1. Mechanical solve (equilibrium with thermal strain)
2. Thermal solve (conduction + plastic dissipation source term)

## Mesh requirements

| Property        | Value                                    |
|-----------------|------------------------------------------|
| Element type    | HEX8                                     |
| Geometry        | 1/8-symmetry block                       |
| Dimensions      | 25 × 25 × 25 mm (quarter of 50 × 50 × 50 mm) |
| Refinement      | Near surfaces (thermal gradient zone)     |
| Node sets       | `sym_x`, `sym_y`, `sym_z` (symmetry faces), `surface_nodes` (exposed surfaces) |
| Format          | `.msh` (Gmsh) or `.inp` (Abaqus)         |

`meshes/block_eighth.inp` (and `refined_block_eighth.inp` for `refined_config.yaml`) is generated, not committed: `run.py` builds it on first use, or run `python tools/gen_all_meshes.py --only fem05_block_eighth` from the repository root (needs gmsh, the `mesh` extra).

## Expected results

- During cooling: surface temperature drops first → surface in tension initially
- As plasticity activates: stress redistribution
- After cooldown: residual stress — surface compression, core tension
- Temperature field: not uniform at the end. Steel diffuses at
  alpha = k / (rho c_p) = 1.25e-5 m^2/s, so in the 10 s ramp heat travels
  2 sqrt(alpha t) ~ 22 mm, about the 25 mm half-width. The surface reaches
  293 K at t = 10 s; the centre starts to cool at about 2 s and is near
  922 K at 10 s (mean nodal temperature about 528 K). The implicit
  (backward-Euler) and explicit thermal routes agree on these numbers
  to 0.1 K at the centre.

The thermal half runs to completion (1000 steps, every step converged).
The mechanical response is still zero because `thermal_expansion` is
never applied (issue #943), so the stress results listed above do not
appear yet.

## Running

```bash
python run.py
```
