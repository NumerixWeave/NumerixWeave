# Demo 06 — Woven Fibre Ply with Per-Tow Local Orientation

A finite-strain FFT-Galerkin homogenization of a **plain-weave composite** on a
24×24×24 voxel grid. Three phases — an isotropic Neo-Hookean **matrix**, **warp
tows**, and **weft tows** — where the warp and weft tows are the *same* oriented
fibre material and differ **only by their local orientation**. This is the
per-voxel-orientation proof for the FFT path:
the per-tow fibre direction is threaded end-to-end through the finite-strain FFT
solve, and the oriented anisotropy is visible in the homogenized PK1 stress.

Two material variants share the one weave geometry:

| Config | Tows | Law | Linear solver |
|---|---|---|---|
| `config.yaml` (default) | fibre-**HGO** (stateless) | `HyperElasticHGO` | CG |
| `config_hill.yaml` | anisotropic **Hill** plastic (history) | `LogStrainHill` | MINRES |

## Orientation source — per-tow phases (palette + `orient_id`)

The spec lets the demo pick how per-voxel orientation enters. This demo uses
**per-tow phases**, NOT a dense per-voxel quaternion field:

- The microstructure (`microstructure.npz`, built by `make_microstructure.py`)
  carries an **integer phase id only** — `0` matrix, `1` warp, `2` weft. It holds
  no orientation data.
- The per-tow **orientation** uses the per-phase mechanism
  (`orient_id == f(mat_id)`): each tow material owns a one-entry `orientation`
  palette holding that tow's material→global rotation `R`. The warp tows take
  `R_warp` (fibre braided **+25°** in-plane about `z`, with a **+8°** crimp about
  `x`); the weft tows take `R_weft` (the mirror, **−25° / −8°**).
- At build time `MaterialDomainManager` concatenates the per-phase palettes into
  one small `R_palette` (`ti.Matrix.field(3,3,f64,(n_orient,))`, index 0 reserved
  for the identity) and an `int32` per-voxel `orient_id` field. The FFT
  constitutive kernel does the branch-free per-voxel rotate-in/out
  (`R = R_palette[orient_id[I]]`, `F_mat = RᵀFR`, single material-frame
  `eval_pk1`, rotate `(P, K4)` out).

**Why per-tow phases, not a dense field.** A woven ply has piecewise-constant
orientation (one direction per tow family), so a palette of two rotations + an
index field captures it exactly — `≈32 MiB` for the index at `256³` vs `≈1.13 GiB`
for a dense `3×3 f64` field. A dense per-voxel quaternion field
(`quat_to_R`) is only needed for **continuous** orientation textures
(EBSD-style, spatially varying within a phase), which this composite does not
have. The dense path remains available (`OrientationEntryQuaternion`) for that
case, but it would require new tifft-side orientation-field input plumbing the
weave does not need.

## Load OFF the rotation axis (so the anisotropy is visible)

The macroscopic load is a **simple shear `F_xy`** on top of the identity — NOT a
stretch along a tow axis. The warp fibres (`+25°`) and weft fibres (`−25°`) sit
symmetrically about the `x`-axis, so the `F_xy` shear stretches the warp family
along its fibre (`I4 > 1`, the tension-only HGO term engages) while the weft
family is relatively unloaded. The two tow families therefore carry **different**
PK1 stress, and the per-tow orientation is plainly visible in the output. (A load
*along* a tow axis would show no oriented effect.)

## How to run

```bash
uv sync --all-packages   # one-time setup from the repo root

# HGO variant (default):
TI_BACKEND=cpu uv run python examples/fft/demos/06_woven_fibre_orientation/run.py

# oriented-Hill variant:
TI_BACKEND=cpu uv run python examples/fft/demos/06_woven_fibre_orientation/run.py \
    examples/fft/demos/06_woven_fibre_orientation/config_hill.yaml
```

`run.py` is the standard shim: it loads the YAML, resolves the relative
`microstructure.npz` path against this directory, constructs
`UnifiedSimManager(config=cfg)`, and calls `.run()`. Pick a backend with
`TI_BACKEND` (`cpu` | `cuda` | `vulkan`; tifft is not supported on Apple Metal).

The committed `microstructure.npz` is the deterministic output of
`make_microstructure.py`; re-run that script only if you change the weave
geometry.

## How to inspect

Outputs land in `results/sim06_woven_fibre_orientation/` (HGO) or
`results/sim06_woven_hill_orientation/` (Hill): one `.vti` snapshot + a `.pvd`
index. With `output.fields: [P, F, phase_indicator]` the non-symmetric 3×3 `P`
and `F` are decomposed into their 9 components.

1. Open `results/sim06_*/*.pvd` in ParaView.
2. Colour by `phase_indicator` to see the warp/weft tow interlace.
3. Colour by `P_xx` (or any `P_*` component): the warp tows (in fibre tension
   under the shear) light up while the weft tows stay soft — the oriented
   anisotropy. The volume-averaged `<P>` is the homogenized macroscopic PK1
   stress (the work-conjugate of the applied `<F>`).

A quick scripted check (HGO variant) of the per-tow split:

```python
import numpy as np, json
from pathlib import Path
d = Path("results/sim06_woven_fibre_orientation/_chunks/step_000000")
P  = np.fromfile(d / "P.bin",  np.float64).reshape(24, 24, 24, 3, 3)
ph = np.fromfile(d / "phase_indicator.bin", np.int32).reshape(24, 24, 24)
print("mean P_xx  matrix=%.3f  warp=%.3f  weft=%.3f"
      % tuple(P[ph == i].mean(0)[0, 0] for i in (0, 1, 2)))
# warp (+theta, fibre stretched) carries more P_xx than weft (-theta).
```

## How to modify

Every key maps to a Pydantic validator in
`apps/tifft/src/tifft/Sim_managers/config/schema.py`:

| YAML key | Validated by |
|---|---|
| `grid.dims`, `grid.spacing` | `GridConfig` |
| `physics.mechanics.formulation: finite_strain` | `MechanicsPhysicsConfig` |
| `materials[].HGO` | `HyperElasticHGOParams` |
| `materials[].Hill` | `LogStrainHillParams` |
| `materials[].orientation.palette[]` | `OrientationConfig` / `OrientationEntry*` |
| `microstructure.type: voxel_file` | `MicrostructureConfig` / `VoxelFileParams` |
| `loading.components` (9 `F_*`) | `LoadingConfig` (`control: deformation_gradient`) |
| `solver.mechanical.linear_solver` | `MechanicalSolverConfig` (`cg` \| `minres` \| …) |
| `output.format`, `.fields` | `OutputConfig` |

- To re-orient a tow family, edit its `orientation.palette[0]` entry. Any
  input form works (`axis_angle`, `quaternion`, `euler_xyz`, `two_vectors`,
  `explicit_R`); this demo uses `explicit_R` because each tow's rotation is a
  *composition* of a braid and a crimp (a single `axis_angle` entry cannot
  express a composite rotation).
- To change the weave, edit `make_microstructure.py` and re-run it.

## Notes

- **Single rotation source.** The HGO / Hill laws are built **material-frame**
  (fibre `a0`, Hill metric un-rotated). `R` lives only in the palette and is
  applied once, in the kernel. The matrix phase (no `orientation`) takes
  `orient_id = 0 → R = I`, a byte-identical no-op.
- **The Hill plastic tangent is symmetric-INDEFINITE**, so `config_hill.yaml`
  uses **MINRES** (CG needs SPD and stalls on the indefinite system).
- **FFT reference stiffness `C0` under anisotropy.** The Green operator's
  homogeneous reference `C0` is isotropic; per-voxel anisotropy raises the
  contrast and can slow FFT-Galerkin convergence — a failure mode tifem's direct
  assembly never faced. On this demo the contrast is modest (soft Neo-Hookean
  matrix + stiff oriented tows) and the off-axis HGO solve converges in a handful
  of Newton iterations with no `C0` tuning needed. On a higher-contrast oriented
  microstructure, watch the Newton/Krylov iteration counts; if the solve stalls,
  tune `C0` rather than relaxing the tolerances.
- The companion finite-strain demo is `05` (hyperelasticity, isotropic StVK); the
  small-strain demos are `03`/`04`; the damage demos are `01`/`02`.
