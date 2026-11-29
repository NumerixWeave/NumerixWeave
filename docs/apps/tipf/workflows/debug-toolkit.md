# Debug Toolkit

The debug package is import-light at the package surface and offers a CLI through
`python -m tipf.debug`.

| Command | Purpose |
|---|---|
| `python -m tipf.debug inspect <path>` | Inspect continuous or label handoff `.npz` archives. |
| `python -m tipf.debug invariants <path>` | Run simplex, concentration, and energy invariant checks on a debug snapshot. |
| `python -m tipf.debug slice <path> --axis z --index middle` | Plot a 2-D slice from a saved field. |
| `python -m tipf.debug profile <config.yaml> --steps 100` | Profile kernels and field memory for a short run. |
| `python -m tipf.debug compare <actual> <reference> --rtol 1e-6` | Compare field trajectories or snapshots. |
| `python -m tipf.debug validate-stencils --scheme central5` | Fit stencil order of accuracy. |
| `python -m tipf.debug fourier --stencil gradient_central3` | Inspect modified wavenumber behavior. |
| `python -m tipf.debug isotropy --stencil laplacian_5pt --dims 2` | Analyze angular isotropy. |

The Python API re-exports helpers for invariant checks, snapshot dump/load,
slice plotting, kernel profiling, step walking, checkpoint inspection,
reference comparison, derivative validation, and Fourier/isotropy analysis.
