# Demo 28 — composite boxels with a Chen (2021) cohesive interface (experimental)

A two-phase voxel bar whose interface is an oblique plane running through the elements, not
along element faces. The elements the plane cuts are *composite boxels*: tifem's
`composite_boxel` route runs them with ticonstit's surface-jump laminate, in which the two phase
strains and a displacement jump on the plane are solved at every Gauss point, the jump obeying
the frictionless Chen (2021) traction-separation law with irreversible damage. The bar is pulled
past the interface strength, unloaded and reloaded.

Workflow page: `docs/apps/tifem/workflows/composite-boxel-interface.md`. The perfect-bond
version of the same idea (no interface compliance, no damage) is demo 27.

## Geometry, materials, interface

- Bar 8 x 2 x 2 mm, 8 x 2 x 2 HEX8 elements of 1 mm, each made of 4³ fine voxels of a label
  image: phase 0 where `x + 0.5 z < 4 mm`, phase 1 beyond. The plane cuts the 4 elements of the
  fourth column (mesh region 4); the others are pure (regions 0 and 1).
- Phase 0: E = 100 GPa, ν = 0.3. Phase 1: E = 40 GPa, ν = 0.25 (isotropic `Elastic` cards).
- Interface: `t0n = 30 MPa`, `t0t = 40 MPa`, `GIc = 100 J/m²`, `GIIc = 150 J/m²`,
  `eta_shape = 0.99` (normal stiffness `K = 4.5e14 Pa/m`, full separation at `sc = 6.7 µm`).
- `run.py` writes `meshes/specimen.inp` and `meshes/geometry.npz` with tiprpo on its first run
  (needs torch for the ComBoNormal interface normals); they are not committed. Or run
  `python tools/gen_all_meshes.py --only fem28_composite_boxel_bar`.

## Loading

Rollers on `left` (x), `front` (y), `bottom` (z); the `right` face is displaced along x by
0 → 8 µm (t = 0.5) → 3 µm (t = 0.75) → 12 µm (t = 1), in 16 quasi-static steps. Newton-Krylov
with GMRES (the softening tangent is unsymmetric), cut-back enabled.

## Run

```bash
uv run python examples/fem/demos/28_composite_boxel_chen_interface/run.py
```

About 80 s wall time on a laptop CPU (most of it JIT compilation). Output: `results/sim28_composite_boxel_chen_interface/`
(npz per step: displacement, stress, `interface_z`, `interface_s`, `interface_traction`) and
`run_metadata.json` naming the experimental option.

## What it shows

| step | u_end [µm] | ⟨σ_xx⟩ [MPa] | z_max | damaged Gauss points |
|---:|---:|---:|---:|---:|
| 1–4 | 1–4 | 6.73 per µm | 0 | 0 |
| 5 | 5.0 | 33.42 | 0.619 | 16 |
| 6 | 6.0 | 31.91 | 0.963 | 32 |
| 7 | 7.0 | 21.84 | 0.993 | 32 |
| 8 | 8.0 | 9.55 | 1.000 | 32 |
| 9–14 | 6.75 → 3.0 → 7.5 | secant, 1.19 MPa/µm | 1.000 | 32 |
| 16 | 12.0 | 13.38 | 1.000 | 32 |

- Linear response until the plane reaches its strength, then softening as the interface
  damage grows at all 32 Gauss points of the cut elements.
- Unloading and reloading up to the previous maximum are secant: the damage is frozen and never
  decreases.
- After full separation the bar still carries load. The plane is oblique to the bar and lies
  inside the elements, so with the lateral rollers the cut elements keep carrying stress
  parallel to the plane (the stress locking of an element-embedded interface that is not
  aligned with the load).

Regression test: `apps/tifem/tests/regression/test_demo28_composite_boxel_chen.py`.
