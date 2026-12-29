# Demo 03 — Small-Strain Linear-Elasticity Homogenization (GooseFFT-matched)

A pure-elastic FFT-Galerkin homogenization on a 31×31×31 voxel grid with a
single stiff cubical inclusion under macroscopic shear. **No damage** — this
is the canonical small-strain elastic verification demo, matched
byte-for-byte (microstructure, moduli, loading) to the GooseFFT reference
example [`small-strain/linear-elasticity.py`](https://github.com/tdegeus/GooseFFT)
(MIT, tdegeus/GooseFFT).

The homogenized shear stress this demo produces is locked against the GooseFFT
golden in
[`apps/tifft/tests/regression/goose/test_goose_linear_elasticity.py`](../../../../apps/tifft/tests/regression/goose/test_goose_linear_elasticity.py):
`<σ_xy> = 8.059433e-03` at `<ε_xy> = 0.01`.

## The problem

| | |
|---|---|
| Grid | 31³ (odd), unit spacing, periodic |
| Phases | matrix `K=0.833, G=0.386`; inclusion `K=8.33, G=3.86` (10× stiffer) |
| Microstructure | cubical inclusion, volume fraction 9³/31³ (`microstructure.npz`) |
| Loading | macroscopic shear `ε_xy = 0.01` (strain control) |
| Solver | PyTorch FFT backend, `standard` scheme, CG, 1 step |

The microstructure is a deterministic phase snapshot persisted from the
GooseFFT reference and shipped here as `microstructure.npz`; the demo loads it
via `microstructure.type: voxel_file` so the run is exactly reproducible.

## How to run

```bash
uv sync --all-packages   # one-time setup from the repo root
TI_BACKEND=cpu uv run python examples/fft/demos/03_linear_elasticity_homogenization/run.py
```

`run.py` is the standard ~60-line shim: it loads `config.yaml`, resolves the
relative `microstructure.npz` path against this directory (so you can run from
anywhere), constructs `UnifiedSimManager(config=cfg)`, and calls `.run()`.
Pick a backend with `TI_BACKEND` (`cpu` | `cuda` | `vulkan`; tifft is not supported on Apple Metal).

Outputs land in `results/sim03_linear_elasticity_homogenization/` (one `.vti`
snapshot + a `.pvd` index). Switch `output.format` to `npz` in `config.yaml`
for quick scripting.

## How to inspect

1. Open `results/sim03_linear_elasticity_homogenization/sim03_linear_elasticity_homogenization.pvd` in ParaView.
2. Colour by `phase_indicator` to see the cubical inclusion, or by
   `stress_xy` to see the shear-stress concentration around the stiff block.
3. The volume average of `stress_xy` over the cell is the homogenized shear
   stress `≈ 8.06e-3` — the quantity the E2E test checks.

## How to modify

Every key in `config.yaml` maps to a Pydantic validator in
`apps/tifft/src/tifft/Sim_managers/config/schema.py`:

| YAML key | Validated by |
|---|---|
| `grid.dims`, `grid.spacing` | `GridConfig` |
| `materials[].Elastic` | `BulkShearElasticParams` |
| `microstructure.type: voxel_file` | `MicrostructureConfig` / `VoxelFileParams` |
| `loading.components` (6-Voigt) | `LoadingConfig` |
| `solver.fft.mechanical_scheme`, `.phase_field_scheme`, `.rtol`, `.maxiter` | `FFTSolverConfig` |
| `output.format`, `.fields` | `OutputConfig` |

To use your own microstructure, point `microstructure.params.path` at any
`.npz` holding an integer `phase` array of matching grid shape.

## Notes

- Companion even-grid demo with a random-spheres microstructure:
  [`04_linear_elasticity_spheres`](../04_linear_elasticity_spheres/).
- The two shipped damage demos (`01_elastic_pff_random_spheres`,
  `02_constrained_damage`) exercise the staggered phase-field path; this demo
  exercises the pure-elastic mechanical solve.
- This demo only uses small-strain linear elasticity — the physics GooseFFT's
  small-strain examples cover. The finite-strain hyperelastic GooseFFT case is
  demo [`05_hyperelasticity_homogenization`](../05_hyperelasticity_homogenization/);
  finite-strain elasto-plasticity has no demo yet.
