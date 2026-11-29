# Demo 13: Quasi-Static TL + Power-Law Plasticity + Volumetric-Driven PFF

> **Retired from the current release.** This demo is not validated: crack onset threshold is ~100x the loading, so it never cracks. `tools/run_all_demos.py` skips it unless `--include-retired` is passed; see `examples/retired_demos.toml`.

## What it demonstrates

- 3D implicit quasi-static analysis
- Small-strain kinematics
- Rate- and temperature-independent power-law hardening
- Phase-field fracture driven by the **volumetric (tensile) strain energy
  component**: `psi+ = 0.5 * K * <trace(eps)>_+^2`
- Staggered alternating minimization (outer Newton on u, inner box-constrained
  FISTA on phi)

## Physics

A block is pulled uniaxially until volumetric tensile strain energy
concentrates enough to nucleate and grow a mode-I crack. The `spall` branch
of the PFF decomposition adapter uses
`StrainEnergyDecomposition.volumetric_energy_tensile`, which is exactly
`0.5*K*<trace(eps)>_+^2`. The Macaulay bracket ensures only the positive
hydrostatic part drives the phase field.

## Mesh requirements

| Property       | Value                          |
|----------------|--------------------------------|
| Element type   | HEX8                           |
| Geometry       | Block (optionally notched)     |
| Point sets     | `bottom`, `top`                |

`meshes/notched_bar.inp` (and `refined_notched_bar.inp` for `refined_config.yaml`) is generated, not committed: `run.py` builds it on first use, or run `python tools/gen_all_meshes.py --only fem13_notched_bar` from the repository root (needs gmsh, the `mesh` extra). Demo 16 reads the same files through its `meshes` symlink.

## Runtime status

> **Current status: schema-valid; runtime BLOCKED on current `main`.**
>
> This demo passes Pydantic schema validation and resolves
> `QuasiStaticStrategy` (with the PFF sub-solver) correctly, but it cannot
> execute step 1. The PFF pipeline DOES allocate a real `Phi` field, but
> it allocates it as a plain scalar field (`ti.field(f64, shape=...)`)
> while `FE_integrator_Disp_PF.py:71` routes it through
> `map_Vec_node_to_elem`, which stacks via `ti.Matrix.rows` and requires
> tensor-typed entries:
>
> ```
> TaichiCompilationError: Getting shape of non-tensor type: f64
>   at Sim_manager_base.py:49 in map_Vec_node_to_elem
>   called from FE_integrator_Disp_PF.py:71
> ```
>
> Fixing this requires either (a) allocating `Phi` as
> `ti.Vector.field(1, f64, shape=...)` in the PFF FieldAllocator, or (b)
> switching the integrator to call `map_scalar_node_to_elem` (which
> already exists in `Sim_manager_base.py:52`) for scalar nodal fields.
>
> Verified with `scratch_test_demos_10_13.py` on 2026-04-10.

## Running

```bash
uv run python run.py                 # uses ./config.yaml
uv run python run.py path/to/cfg.yaml
TI_BACKEND=cuda uv run python run.py  # override Taichi backend
```
