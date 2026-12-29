# Demo 10: Quasi-Static TL + Power-Law Plasticity

## What it demonstrates

- 3D implicit quasi-static analysis
- Total-Lagrangian kinematics (small-strain + large-rotation)
- Rate- and temperature-independent power-law hardening:
  `sigma_y(eps_p) = sigma0 + K * ((eps_p + p0)^n - p0^n)`, with the optional shift
  `p0` (default 1e-4), which keeps the hardening slope finite at `eps_p = 0`
- Newton-Krylov solver with CG + diagonal preconditioner and Armijo line search
- Monotonic displacement ramp on the top face of a block

## Physics

A 25 mm cube is pulled uniaxially in z: its bottom face is held in z and a
displacement ramp is prescribed on its top face (the symmetry-plane conditions
on `sym_x` and `sym_y` are present in `config.yaml` but commented out). The
material is mild steel with isotropic power-law hardening. Because the sim is monotonic and
isothermal, neither rate nor temperature effects are active.

## Mesh requirements

| Property       | Value                               |
|----------------|-------------------------------------|
| Element type   | HEX8                                |
| Geometry       | 25 mm cube                          |
| Point sets     | `sym_x`, `sym_y`, `bottom`, `top`   |
| Format         | `.msh` (Gmsh) / `.vtu` / `.inp`     |

`meshes/block.inp` (and `refined_block.inp` for `refined_config.yaml`) is generated, not committed: `run.py` builds it on first use, or run `python tools/gen_all_meshes.py --only fem10_block` from the repository root (needs gmsh, the `mesh` extra).

## Solver settings

`config.yaml` ramps the top displacement to `5.0e-4` m over 100 load steps,
which is 2 % nominal strain on the 0.025 m cube (`mesh.scale_factor: 1.0e-3`
scales the mesh coordinates, not the prescribed displacement).

- The diagonal preconditioner divides the residual by the assembled global
  diagonal of the tangent, stored in the nodal field `GlobalDiag`
  (`apps/tifem/tests/regression/test_jacobi_precon_multi_element.py` checks it
  against the dense diagonal on a 2×2×2 mesh).
- The inner tolerance is fixed (`nk_eta_choice: constant`,
  `nk_eta_constant: 1.0e-4`, `nk_krylov_maxiter: 300`) instead of the
  Eisenstat-Walker schedule. This is a setting of this demo, not a statement
  about the library default.
- `apps/tifem/tests/regression/test_block_jacobi_demo10.py` runs one load step
  of this config on a 2×2×2 cube with the point-Jacobi and the block-Jacobi
  preconditioner and checks that both reach the same stress.

## Running

```bash
uv run python run.py                 # uses ./config.yaml
uv run python run.py path/to/cfg.yaml
TI_BACKEND=cuda uv run python run.py  # override Taichi backend
```
