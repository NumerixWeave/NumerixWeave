# Demo 05: Quench of a Hot Block — Thermo-Mechanical Stresses

## What it demonstrates

- Staggered thermo-mechanical coupling: each step solves mechanics, then conduction
- Thermal eigenstrain `alpha (T - T_sf)` driving the mechanics
  (`physics.mechanics.eigenstrains: [thermal]`, `Thermal.stress_free_temperature`)
- Johnson-Cook plasticity with temperature-dependent yield
- Fourier heat conduction (backward Euler) with a plastic-work heat source (Taylor-Quinney 0.9)
- Implicit dynamics (Newmark average acceleration), Total Lagrangian HEX8
- A time-dependent temperature Dirichlet condition (surface ramp)

## Physics

One eighth of a 50 mm steel cube (the octant `0 <= x, y, z <= 25 mm`) starts at
1073.15 K (800 °C) with no stress. The three symmetry faces `x = 0`, `y = 0`, `z = 0`
carry roller conditions and are insulated by symmetry. The three free faces
`x, y, z = 25 mm` follow `T = 1073.15 - 78 t` K and reach 293.15 K (20 °C) at
`t = 10 s`, where the run ends.

The surface cools first and wants to contract, the hot core holds it back: the
surface goes into tension and the core into compression. The tension exceeds the
Johnson-Cook yield stress `(A + B p^n)(1 - T*)`, `T* = (T - 293) / 1500`, which rises
as the surface cools, so the surface yields while it is being cooled. Heat diffuses
at `alpha = k / (rho c_p) = 1.2542e-5 m^2/s`, so in 10 s it travels
`2 sqrt(alpha t) ~ 22 mm`, about the half-width. The run ends during the transient,
not after cooldown: at `t = 10 s` the centre is still at 923 K while the surface is at
293 K, so the stresses at the end are transient thermal stresses, not residual
stresses. The surface is still in tension and the core in compression; the sign
reversal of a quench (compressive surface, tensile core) comes only once the core has
cooled, after the end of the run.

## Configs

| Config | Mesh | dt | Steps | Wall time | Use |
|---|---|---|---|---|---|
| `config.yaml` | uniform 32^3 HEX8, h = 0.78125 mm (35 937 nodes) | 2.5 ms | 4000 | 61 min on an A100 (CUDA, f64); about 4 s per step on a 24-core Mac (CPU, f64) | the checked configuration (below) |
| `coarse_config.yaml` | uniform 16^3 HEX8, h = 1.5625 mm (4 913 nodes) | 10 ms | 1000 | about 30 min, Mac CPU f64 | quick look; misses the conduction tolerance at 5 s |

Both write a frame every 0.5 s (`output.mode: time_interval`), so `t = 5 s` and the
final state at `t = 10 s` are on disk. Mac wall times are for a 24-core Mac shared
with other jobs.

`meshes/block_eighth.inp` (16^3) and `meshes/refined_block_eighth.inp` (its 1 -> 8
refinement) are generated, not committed: `run.py` builds the config's mesh on first
use, or run `python tools/gen_all_meshes.py --only fem05_block_eighth
fem05_refined_block_eighth` from the workspace root (needs gmsh, the `mesh` extra).
Both are reproduced bit for bit (sha256 in `examples/meshes.json`).
Node sets: `sym_x`, `sym_y`, `sym_z` (symmetry faces), `surface_nodes` (free faces).

## Checks (`config.yaml`)

Measured from a CUDA run of `config.yaml` at 32^3 (A100, f64 solve). It ran all 4000
steps to `t = 10 s` at `dt = 2.5 ms`, with no cut-back and no non-convergence. The
frames are float32, so temperatures are resolved to about 6e-5 K.

**Conduction against the analytic solution.** With the surface ramp `T_s = T0 - r t`
(`r = 78 K/s`) and constant properties, Duhamel's theorem with the product of three
slab solutions gives

    T(x, t) = T0 - r * integral_0^t [1 - S(x, s) S(y, s) S(z, s)] ds,
    S(x, t) = sum_n 4 (-1)^n / ((2n+1) pi) cos(lambda_n x) exp(-alpha lambda_n^2 t),
    lambda_n = (2n+1) pi / (2a),  a = 25 mm.

The analytic solution leaves out the plastic-work heat source. The tolerance is 1.5 %
of the temperature drop from 1073.15 K at that point.

| Node | t | FE [K] | Analytic [K] | Error [K] | Tolerance [K] |
|---|---|---|---|---|---|
| (0, 0, 0) | 5 s | 1060.061 | 1060.217 | -0.156 | ±0.194 |
| (0, 0, 0) | 10 s | 922.855 | 923.010 | -0.156 | ±2.252 |
| (12.5, 0, 0) mm | 5 s | 1020.877 | 1021.032 | -0.155 | ±0.782 |
| (12.5, 0, 0) mm | 10 s | 817.740 | 817.821 | -0.081 | ±3.830 |

Over all 20 frames the largest error at these nodes and at (12.5, 12.5, 12.5) mm is
0.205 K (centre, 7 s); over every fourth interior node it is 0.169 K at 5 s and
0.175 K at 10 s.

**Why 32^3 and 2.5 ms.** The centre has dropped only 13 K at 5 s, so its tolerance is
0.19 K. Conduction alone (mechanics off, same thermal solver, Mac CPU f64), centre at 5 s:

| Mesh | dt | T [K] | Error [K] |
|---|---|---|---|
| 16^3 | 10 ms | 1059.596 | -0.621 |
| 16^3 | 2.5 ms | 1059.711 | -0.506 |
| 32^3 | 10 ms | 1059.945 | -0.272 |
| 32^3 | 5 ms | 1060.022 | -0.195 |
| 32^3 | 2.5 ms | 1060.061 | -0.156 |

The error has a spatial part (about -0.47 K on 16^3, a quarter of that on 32^3) and a
temporal part from backward Euler (about -0.15 K at 10 ms, halving with dt). No time
step brings the 16^3 mesh inside the tolerance, and 32^3 needs dt <= 2.5 ms.

**Other checks:**

| Check | Result |
|---|---|
| Free-face temperature against `1073.15 - 78 t`, every frame | max error 2.4e-5 K |
| Cooling is monotone frame to frame; `293.15 <= T <= 1073.15` | yes; T in [293.15, 922.85] K at 10 s |
| x/y/z permutation symmetry of T, u and peeq; of the stress | exact in every frame; stress to 3e-8 of its maximum |
| Volume change `int (J - 1) dV` against the thermal volume change `int (exp(3 alpha dT) - 1) dV` | ratio 0.9997 at 10 s, 0.993 at 0.5 s; the rest is the mechanics reading the temperature of the previous step (within 5e-5 once that is allowed for, from 1 s on) |
| Normal force through every slab of elements, `abs(int s_nn dV) / int abs(s_nn) dV` | at most 4.1e-3 (10 s) |
| Normal stress on the free face `x = 25 mm`, element means, 10 s | at most 3.1 MPa, against an in-plane mean of 298 MPa (Gauss-point values alternate by ±100 MPa across the steep gradient in the surface element) |
| von Mises / Johnson-Cook yield (Gauss-point temperature and peeq), every Gauss point, every frame | at most 0.9999 |
| peeq | starts at the free faces between 0.5 and 1 s; never decreases; max 6.85e-3 at 10 s (face centre); 80 % of the volume has yielded by 10 s |
| max \|u\| at 7 s; at 10 s | 1.97e-4 m; 3.05e-4 m (free corner) |
| Free-face elements at 7 s: von Mises / Johnson-Cook yield (element means of stress, T and peeq) | median 0.9998 (318.5 MPa against 318.6 MPa) |
| Free-face peeq at 7 s | median 2.6e-3, max 5.7e-3 |
| Hydrostatic stress of the corner element at the origin, 7 s; 10 s | -398 MPa; -527 MPa (compression) |
| In-plane stress of the surface element at the face centre, 10 s | 388 MPa (element mean, tension), at yield |

## Running

```bash
python run.py                          # config.yaml
python run.py coarse_config.yaml       # 16^3 quick look
TI_BACKEND=cuda python run.py          # Taichi backend: cpu (default), cuda, vulkan; tifem refuses Metal
```

`run.py` always runs in f64. Results go to `results/quench/` (`results/quench_coarse/` for
the coarse config) under the working directory, as raw per-step dumps
(`step_NNNNNN/{meta.json,*.bin}`, stress and peeq per Gauss point); `tifem-to-vtu
results/quench` converts them for ParaView.
