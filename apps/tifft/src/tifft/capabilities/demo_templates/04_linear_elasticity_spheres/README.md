# Demo 04 — Linear Elasticity, Random Spheres, Even Grid (GooseFFT-matched)

A pure-elastic FFT-Galerkin homogenization on a 32×32×32 (**even**) voxel grid
with random spherical inclusions (volume fraction ≈ 0.20) under macroscopic
shear. **No damage.** Matched to the GooseFFT reference example
[`small-strain/spherical-inclusions/linear_elasticity_even.py`](https://github.com/tdegeus/GooseFFT)
(MIT, tdegeus/GooseFFT).

This is the **even-grid** counterpart of demo 03 (odd 31³, cubical inclusion):
it exercises the Nyquist-handling FFT path and a random, anisotropic
microstructure. The homogenized stress is locked against the GooseFFT golden in
[`apps/tifft/tests/regression/goose/test_goose_linear_elasticity_spheres.py`](../../../../apps/tifft/tests/regression/goose/test_goose_linear_elasticity_spheres.py).

## The problem

| | |
|---|---|
| Grid | 32³ (**even**), unit spacing, periodic |
| Phases | matrix `K=0.833, G=0.386`; inclusion `K=8.33, G=3.86` (10× stiffer) |
| Microstructure | random spheres, vf ≈ 0.20 (`microstructure.npz`, `seed=42`) |
| Loading | macroscopic shear `ε_xy = 0.01` (strain control) |
| Solver | PyTorch FFT backend, `standard` scheme, `plane` Nyquist, CG, 1 step |

### Even-grid Nyquist convention

On an **even** grid the Nyquist frequency has an ill-defined derivative, so its
treatment in the Green operator is a free choice. tifft exposes it as
`solver.fft.nyquist`:

- `component` (tifft default) — zero only the Nyquist *component* per axis
  (keeps cross-terms, preserves Hermitian symmetry).
- `plane` — zero the entire Nyquist *planes* (classical Moulinec–Suquet /
  GooseFFT even-grid convention).

The two agree exactly on odd grids and homogeneous fields, and differ by ~1% on
heterogeneous even grids. **This demo sets `nyquist: plane`** so it reproduces
the GooseFFT golden exactly; demo 03 (odd 31³) is unaffected by the choice.

GooseFFT's example builds its spheres with numpy's *unseeded* global RNG. To
make the run reproducible and golden-comparable, the golden generator seeds the
RNG (`np.random.seed(42)`) and persists the exact phase to `microstructure.npz`,
loaded here via `microstructure.type: voxel_file`. (tifft has a native
`random_spheres` generator, but its algorithm/RNG differ from GooseFFT's, so it
would not reproduce the GooseFFT golden — hence the persisted phase.)

## How to run

```bash
uv sync --all-packages   # one-time setup from the repo root
TI_BACKEND=cpu uv run python examples/fft/demos/04_linear_elasticity_spheres/run.py
```

`run.py` loads `config.yaml`, resolves the relative `microstructure.npz` path
against this directory, builds `UnifiedSimManager(config=cfg)`, and calls
`.run()`. Outputs land in `results/sim04_linear_elasticity_spheres/`.

## How to inspect

1. Open `results/sim04_linear_elasticity_spheres/sim04_linear_elasticity_spheres.pvd` in ParaView.
2. Colour by `phase_indicator` to see the random spheres, or by `stress_xy`
   to see shear-stress concentrations around the stiff inclusions.
3. Because the microstructure is randomly arranged (not symmetric), the
   homogenized stress has small non-shear components in addition to the
   dominant `<σ_xy> ≈ 1.16e-2` — the E2E test checks the full 3×3 tensor.

## How to modify

See the key→validator table in
[`03_linear_elasticity_homogenization/README.md`](../03_linear_elasticity_homogenization/README.md);
the schema is identical. The microstructure and the GooseFFT golden come from
one generator that is not shipped with the repository, so a microstructure with
a different seed or volume fraction must be written to a new
`microstructure.npz` (and no longer matches the regression golden).

## Notes

- Odd-grid cubical-inclusion companion:
  [`03_linear_elasticity_homogenization`](../03_linear_elasticity_homogenization/).
- Small-strain linear elasticity only. The finite-strain (hyperelastic)
  GooseFFT case is demo
  [`05_hyperelasticity_homogenization`](../05_hyperelasticity_homogenization/).
