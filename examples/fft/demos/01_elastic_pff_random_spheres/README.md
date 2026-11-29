# Demo 01 — Elastic + Phase-Field Fracture, Random-Spheres Microstructure

End-to-end FFT-Galerkin homogenization on a 32×32×16 voxel grid with a
two-phase random-spheres microstructure, strain control on a single
axis, and staggered phase-field damage coupling.  This is the canonical
end-user UX example for `tifft` and the first thing a new grad student
should run after `uv sync --all-packages`.

## How to run

```bash
uv sync --all-packages   # one-time setup from the repo root
TI_BACKEND=cpu uv run python examples/fft/demos/01_elastic_pff_random_spheres/run.py
```

Expected output (a few seconds on CPU, faster on `cuda`):

```
results/sim01_elastic_pff_random_spheres/
├── manifest.json     # step -> time -> mech-converged map
├── sim01_elastic_pff_random_spheres.pvd   # ParaView time-series index
├── sim01_*.vti       # one ImageData snapshot per output step
└── ...
```

The `run.py` shim is ~50 lines: it loads `config.yaml` into `SimConfig`,
constructs `UnifiedSimManager(config=cfg)`, and calls `.run()`.  Picking
a different backend is just the `TI_BACKEND` env var (`cpu` | `cuda` |
`vulkan`; tifft is not supported on Apple Metal).

To run with your own YAML:

```bash
TI_BACKEND=cuda uv run python examples/fft/demos/01_elastic_pff_random_spheres/run.py /path/to/my_config.yaml
```

The bundled 24³ Wu PF-CZM calibration smoke reuses the same runner:

```bash
TI_BACKEND=cpu uv run python examples/fft/demos/01_elastic_pff_random_spheres/run.py examples/fft/demos/01_elastic_pff_random_spheres/config_wu_pfczm_24.yaml
```

Its two phases supply ``ft`` and select linear/Cornelissen softening; ticonstit
derives ``a1/a2/a3`` before the existing FFT damage kernels are constructed.

## How to inspect

1. Open ParaView and **File → Open** `results/sim01_elastic_pff_random_spheres/sim01_elastic_pff_random_spheres.pvd` — the
   `.pvd` index loads every `.vti` snapshot as a single time series.
2. Apply with the default settings, then in the **Properties** panel
   set **Coloring** to `phase_indicator` to see the random-spheres
   microstructure, or to `stress_xx` / `damage` to see the loaded
   fields.
3. Use the playback bar to scrub through load steps.  At step 0 the
   stress field should be near-zero; by the last step you should see a
   non-zero stress concentration around the spheres and (for the PFF
   case) damage values rising above ~0.1 near the most stressed regions.

If you'd rather script it, `output.format: npz` writes the same fields
as numpy arrays under `results/sim01_*/sim01_*.npz` per step.

## How to modify

The full simulation is driven by `config.yaml` in this directory.
Every key maps to a Pydantic validator site in
`apps/tifft/src/tifft/Sim_managers/config/schema.py`:

| YAML key | Where it's validated |
|---|---|
| `grid.dims`, `grid.spacing` | `GridConfig` |
| `materials[].Elastic` | `BulkShearElasticParams` |
| `materials[].PFParams` | `PFParams` (`xi` is restricted to `1` or `2`; use `model: wu_pfczm` with `ft` for cohesive calibration) |
| `microstructure.type` (`random_spheres` \| `voxel_file`) | `MicrostructureConfig` |
| `loading.components` (6-Voigt) | `LoadingConfig` |
| `solver.fft.mechanical_scheme`, `.phase_field_scheme`, `.rtol`, `.maxiter` | `FFTSolverConfig` |
| `solver.damage.phi_solver.type` (`fista` \| `pdas_cg`) | `PhiSolverConfig` |
| `output.format`, `.fields`, `.frequency` | `OutputConfig` |
| `physics.damage.initial_damage` | `InitialDamagePatternConfig` |

To swap a solver, hook custom callables into `UnifiedSimManager` via
the six override kwargs — see
[`docs/apps/tifft/workflows/providers.md`](../../../../docs/apps/tifft/workflows/providers.md)
for the override contract.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `pydantic.ValidationError` mentioning `xi` | YAML sets an unsupported intermediate `xi`, or combines `wu_pfczm` with `xi != 2` | Use canonical `xi: 1.0`, or `model: wu_pfczm` with `xi: 2.0` (the default for that model). |
| `pydantic.ValidationError` on grid / loading | YAML key shape doesn't match the schema | Cross-check the table above; the validator names the offending key. |
| NaN in the mechanical residual | Bad initial config (loading too aggressive, ill-conditioned microstructure) | Set `debug.check_nan_inf: true` in the YAML: the run then stops with `FloatingPointError` at the first step that leaves a NaN/Inf in strain, stress or damage, naming the field and count (`nan_inf_raise: false` warns instead). `debug.step_diagnostics_csv` / `solver_iteration_csv` record the iteration history up to that point. |
| `CUDA out of memory` | Grid too large for the GPU | Drop `grid.dims` (e.g. 32×32×16 → 16×16×8) or run on `TI_BACKEND=cpu`. |
| Dimension mismatch in a custom override | Override callable signature drifted from `SimDataBridge` | Re-read [`providers.md`](../../../../docs/apps/tifft/workflows/providers.md); every override has a well-defined signature, and with damage enabled the nine mandatory hooks must all be provided together. |
| Slow first run | Taichi kernel compilation cache cold | Subsequent runs reuse the on-disk JIT cache. |

## Notes

- The legacy `examples/fft/full_sim.py` was retired (see `CHANGELOG.md`);
  this demo is the supported replacement.
