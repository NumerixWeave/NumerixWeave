# Demo 05 — Finite-Strain Hyperelasticity Homogenization (GooseFFT-matched)

A finite-strain FFT-Galerkin homogenization on a 31×31×31 voxel grid with a
single stiff cubical inclusion under one **large** macroscopic deformation step
(`F[0,1] += 1.0`). **No damage** — this is the canonical finite-strain
verification demo, matched (microstructure, moduli, loading) to the GooseFFT
reference example
[`finite-strain/hyper-elasticity.py`](https://github.com/tdegeus/GooseFFT)
(MIT, tdegeus/GooseFFT).

The constitutive law is **St.-Venant–Kirchhoff** — geometrically nonlinear but
materially linear: `S = C4:E`, `E = ½(FᵀF − I)`, `P = F·S`. The full 3×3
deformation gradient `F` (9 components) is the degree of freedom and the 1st
Piola–Kirchhoff stress `P` is its two-point work-conjugate; the macroscopic
`<P>` is locked against the GooseFFT golden in
[`apps/tifft/tests/regression/goose/test_goose_hyperelasticity.py`](../../../../apps/tifft/tests/regression/goose/test_goose_hyperelasticity.py):
`<P[0,1]> ≈ 1.1342`, `<P[0,0]> ≈ 0.7183` at `<F[0,1]> = 1.0`.

## The problem

| | |
|---|---|
| Grid | 31³ (odd), unit spacing, periodic |
| Phases | matrix `K=0.833, G=0.386`; inclusion `K=8.33, G=3.86` (10× stiffer) |
| Microstructure | cubical inclusion, volume fraction 9³/31³ (`microstructure.npz`) |
| Loading | one large step, `F[0,1] = 1.0` on top of the identity (deformation-gradient control) |
| Constitutive | St.-Venant–Kirchhoff (`physics.mechanics.formulation: finite_strain`) |
| Solver | PyTorch FFT backend, `standard` scheme, CG, 1 step |

The microstructure is the same deterministic phase snapshot as demo 03 (a
cubical inclusion), shipped here as `microstructure.npz`; the demo loads it via
`microstructure.type: voxel_file` so the run is exactly reproducible.

## How to run

```bash
uv sync --all-packages   # one-time setup from the repo root
TI_BACKEND=cpu uv run python examples/fft/demos/05_hyperelasticity_homogenization/run.py
```

`run.py` is the standard ~60-line shim: it loads `config.yaml`, resolves the
relative `microstructure.npz` path against this directory (so you can run from
anywhere), constructs `UnifiedSimManager(config=cfg)`, and calls `.run()`.
Pick a backend with `TI_BACKEND` (`cpu` | `cuda` | `vulkan`; tifft is not supported on Apple Metal).

Outputs land in `results/sim05_hyperelasticity_homogenization/` (one `.vti`
snapshot + a `.pvd` index). With `output.fields: [P, F, phase_indicator]` the
non-symmetric 3×3 `P` and `F` are decomposed into their 9 components in the
`.vti`. Switch `output.format` to `npz` in `config.yaml` for quick scripting.

## How to inspect

1. Open `results/sim05_hyperelasticity_homogenization/sim05_hyperelasticity_homogenization.pvd` in ParaView.
2. Colour by `phase_indicator` to see the cubical inclusion, or by a `P_*`
   component to see the PK1-stress concentration around the stiff block.
3. The volume average of `P_xy` over the cell is the homogenized PK1 shear
   stress `≈ 1.1342` — the quantity the E2E test checks.

## How to modify

Every key in `config.yaml` maps to a Pydantic validator in
`apps/tifft/src/tifft/Sim_managers/config/schema.py`:

| YAML key | Validated by |
|---|---|
| `grid.dims`, `grid.spacing` | `GridConfig` |
| `physics.mechanics.formulation` | `MechanicsPhysicsConfig` |
| `materials[].Elastic` | `BulkShearElasticParams` |
| `microstructure.type: voxel_file` | `MicrostructureConfig` / `VoxelFileParams` |
| `loading.components` (9 `F_*`) | `LoadingConfig` (`control: deformation_gradient`) |
| `solver.fft.mechanical_scheme`, `.phase_field_scheme`, `.rtol`, `.maxiter` | `FFTSolverConfig` |
| `output.format`, `.fields` | `OutputConfig` |

To use your own microstructure, point `microstructure.params.path` at any
`.npz` holding an integer `phase` array of matching grid shape.

## Notes

- This is the single large deformation step from GooseFFT (`F[0,1] += 1.0`); it
  converges hard (upstream equilibrium residual ~9e-6) and the homogenized
  `<P>` agrees with the golden to ~1e-5 relative.
- The small-strain companions are demos `03`/`04` (linear elasticity); the two
  damage demos (`01`, `02`) exercise the staggered phase-field path. This demo
  is the finite-strain (hyperelastic) mechanical solve.
- Finite-strain elasto-plasticity (GooseFFT case 2) has no demo here yet.
