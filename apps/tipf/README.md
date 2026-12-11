# tipf

Multi-phase multi-species phase-field simulator on Taichi, with explicit,
IMEX, and implicit finite-difference time-stepping strategies, packaged as
the `tipf` application member of NumerixWeave.

`tipf` is an Alpha member (0.1.x). It has a maintained source tree,
member tests, docs under `docs/apps/tipf/`, and runnable examples under
`examples/pf/`. The remaining roadmap is tracked in follow-up issues, not in
a scaffold banner.

## Install (from the workspace)

The distribution is `nw-tipf`; you `import tipf`.

```bash
uv sync --all-packages
uv sync --extra viz --package nw-tipf --inexact
```

The development backend comes from the workspace root. For the beta install,
use the engine bundle with the `tipf` extra.

## Runtime Surface

- `ticonstit` supplies shared microstructure constitutive physics such as KKS
  coupling and anisotropy kernels.
- `tisolvers` supplies the matrix-free linear and nonlinear solvers used by the
  IMEX and implicit-FD strategies.
- `tiprpo` supplies microstructure schema reuse, voxel handoff readers, and
  VTI/NPZ output writers.

The app owns problem assembly: grids, boundary-condition topology, stencils,
initial conditions, strategies, managers, config validation, debug tools, and
example workflows.

## Examples

Maintained PF demos live in `examples/pf/`:

- `demos/01a_three_phase_liquid_layer_gb_2d/`
- `demos/01b_three_phase_liquid_layer_gb_3d/`
- `demos/02a_three_phase_grooving_dihedral_2d/`
- `demos/02b_three_phase_grooving_dihedral_3d/`
- `demos/03_three_phase_three_species_solidification_3d/` (scaffold until user
  physics is supplied)
- `demos/05_binary_allen_cahn_mixed_bc_3d/` (species-free `binary_allen_cahn`,
  Dirichlet `phis` on x, Neumann on y/z)
- `04_grain_structure_to_fft_elasticity/`

Run the maintained set through:

```bash
python tools/run_all_demos.py --filter pf/
```

Historical one-off plotting and analysis scripts are archived under
`examples/pf/legacy_analysis/` for provenance.

## Documentation

The member docs are in `docs/apps/tipf/` and cover the config schema, model
registry, strategy/integrator choices, mechanical-coupling seam, debug toolkit,
verification map, and PF data artifacts.
