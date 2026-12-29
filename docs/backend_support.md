# Backend and precision support

The beta uses NW_Engine 0.2 (`nw-engine` on PyPI), which supplies the `taichi` import package.
Its wheels are for CPython 3.12 on Linux x86_64 and aarch64 (CPU and CUDA) and on macOS
arm64 (CPU only). There is no Windows wheel and no wheel for another Python version.

```bash
pip install numerixweave-engine
```

## Historical precision results on stock Taichi

The following measurements used upstream Taichi 1.7.4. Engine wheel availability
does not establish numerical qualification on either Linux architecture.

| Member | CPU f64 | CUDA f64 | CUDA f32 | Metal f32 (experimental) |
|---|---|---|---|---|
| tipf | supported | supported | expected¹: `explicit_fd`, `imex_fd`; `implicit_fd` does not converge in f32 | `explicit_fd`, `imex_fd`; `implicit_fd` refused |
| tiprpo | supported | supported | expected¹ | damage seeding, voxel output averages |
| tisolvers | supported | supported | expected¹, except the f64-only eigen family (LOBPCG, projected, orthogonalisation), block-Jacobi/multicycle qualification and `utils.eig3` | CG, MINRES, GMRES, L-BFGS-box, NewtonKrylov. Not claimed: BiCGSTAB (breakdown at 64², see below), AMG/Schwarz setup (f64 host uploads), the eigen family |
| ticonstit | supported | supported | partial¹: laws with an f32 recipe (EVP_Uni, small-strain anisotropic); Hencky, R4/`tensor_spectral`, finite-strain composite boxel and local CZM are f64-only | not supported: material laws still hard-code f64 |
| tifem | supported | supported | partial¹: the f32 lane is validated on CPU; the finite-strain plastic route is f64-only | **not supported**: `UnifiedSimManager` raises `UnsupportedBackendError` |
| tifft | supported | supported | partial¹: small-strain f32 paths; finite-strain and composite-boxel paths are f64-only | **not supported**: `UnifiedSimManager` raises `UnsupportedBackendError` (lesson L251). The torch MPS FFT device is a separate setting |

¹ The f32 code paths are validated on CPU at `rtol=1e-5` against f64
(see [f32 production profile](performance/f32_production_profile.md)); no CUDA f32 run is
part of any lane.

The historical macOS runs used CPU for tifem and tifft.

## Precision on Metal

- f32 results agree with CPU f64 to about `1e-6` relative on the supported paths
  (measured: tipf explicit 5.8e-7 to 7.5e-7, tipf IMEX 5.2e-6, tiprpo seeding 1e-6 absolute).
- Use f32 tolerances: `rtol >= 1e-5`. MINRES and GMRES stall at a true relative residual of
  1.5e-5 to 2.7e-5 in f32, so solve them to `rtol=1e-4`.
- tipf `solver.imex.tol` defaults to `1e-8` in f64 and `1e-5` in f32.
- `tisolvers.NewtonKrylov` takes `dtype` from the active `default_fp` and, in f32, a
  finite-difference step of `sqrt(eps_f32) * sqrt(n_dofs)`; the f64 step stays `1e-8`.
- BiCGSTAB reports breakdown (`info=2`) on Metal at 64x64 while CPU f32 converges; it is
  not claimed on Metal until that is understood.

## Running on Metal

The beta's macOS arm64 NW_Engine wheel is CPU only, so `TI_BACKEND=metal` is not
available in an install from that wheel; use `TI_BACKEND=cpu` there. The Metal results on
this page come from upstream Taichi 1.7.4.

The tipf demos choose the precision from `TI_BACKEND`: Metal runs in f32, CPU and CUDA in
the configured f64.

```bash
TI_BACKEND=metal uv run python examples/pf/demos/01a_three_phase_liquid_layer_gb_2d/run.py
```

Metal is not run by CI. The opt-in Metal smoke lane
([testing strategy](testing_strategy.md#metal-smoke-lane)) is the evidence for this table;
run it on a Mac before claiming a change keeps Metal working.
