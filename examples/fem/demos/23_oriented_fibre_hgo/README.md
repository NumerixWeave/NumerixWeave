# Demo 23 — Oriented HGO Fibre-Reinforced Hyperelastic Block

A single-material HGO (Holzapfel-Gasser-Ogden) fibre-reinforced hyperelastic
block under off-axis in-plane uniaxial tension, demonstrating the
oriented Total-Lagrangian route in tifem: a **single rotation source**
per element — the palette entry indexed by `orient_id` — applied branch-free
in the FE integrator.

## What this demo demonstrates

- **`type: HyperElastic`, `model: hgo`** — HGO fibre-reinforced hyperelastic law
  with a Neo-Hookean matrix and one tension-only exponential fibre family.
- **Oriented fibre in the material frame** — `a0=[1,0,0]` is the fibre direction
  in the material frame. The global direction is set by the orientation palette.
- **`orientation.palette`** — two entries: `palette[0]` = identity (required),
  `palette[1]` = Rz(30°) so the global fibre direction is
  `a_global = [cos30°, sin30°, 0] ≈ [0.866, 0.500, 0]`.
- **`orientation.assignments`** — region 0 (all elements) → `orient_id=1`.
- **Branch-free rotate-in / rotate-out** — the TL integrator computes
  `F_mat = Rᵀ F R`, calls `eval_pk2(F_mat)` in the material frame, and
  pushes `(S, C)` back to the global frame.  No conditional branches.
- **Fibre activation and off-axis shear coupling** — the fibre lies at 30°
  to the X-axis (stretch direction). X-stretch puts the fibre in tension
  (I₄ > 1 from step 1) and generates `σ_xy ≠ 0` shear stress — the clean
  signatures of oriented anisotropy.

## Constitutive model

```
W = (μ/2)(I₁−3) + (κ/2)(J−1)²              [Neo-Hookean matrix]
  + (k1/2k2)·(exp(k2·⟨I₄−1⟩₊²)−1)           [tension-only fibre family]
```

| Parameter | Value    | Units |
|-----------|----------|-------|
| μ (shear modulus) | 1.0×10⁵ | Pa |
| κ (bulk modulus)  | 5.0×10⁵ | Pa |
| k1 (fibre scale)  | 2.0×10⁴ | Pa |
| k2 (stiffening)   | 5.0     | —  |

Fibre direction `a0 = [1, 0, 0]` in the material frame → rotated 30° about Z
globally → `a_global ≈ [0.866, 0.500, 0]`.

## Physics: why X-stretch activates the fibre and produces shear coupling

The global fibre direction `a_global = [cos30°, sin30°, 0]` lies in the X-Y
plane.  Under uniaxial X-stretch with nominal strain ε = 0.05 %:

```
F ≈ diag(1+ε, 1, 1)
C = FᵀF ≈ diag((1+ε)², 1, 1)
I₄ = a_global · C · a_global
   = cos²(30°)·(1+ε)² + sin²(30°)·1
   = 0.75·(1.001)² + 0.25
   ≈ 1.00150  >  1   →  fibre in tension, term activates ✓
```

The off-diagonal fibre contribution `∂²W/∂F` has cross terms between the
X and Y directions, so the Cauchy stress has `σ_xy ≠ 0` even though the
applied displacement is purely along X — the classic off-axis shear coupling.
Setting `orient_id=0` (identity palette) removes the tilt and eliminates the
shear coupling (`σ_xy ≈ 0`).

## Mesh

```
meshes/hgo_block.inp  —  27 nodes, 8 HEX8 elements
```

Block: 10 mm × 10 mm × 10 mm (scale_factor=1e-3 → metres).

| ELSET | Region ID | Elements | Orient ID | Rotation  |
|-------|-----------|----------|-----------|-----------|
| `0`   | 0         | all 8    | 1         | Rz(30°)   |

NSETs: `bottom` (z=0), `top` (z=10 mm), `left` (x=0), `right` (x=10 mm).

## Boundary conditions

- `left` face (x=0): clamped in X (`u_x = 0`).
- `bottom` face (z=0): clamped in Y and Z (`u_y = u_z = 0`), removing rigid-body
  modes in Y and Z.
- `right` face (x=10 mm): uniaxial X-stretch ramp from 0 to 5×10⁻⁵ m over
  5 quasi-static steps (0.05 % nominal strain in X).

## Run

```bash
# From repo root:
TI_BACKEND=cpu uv run python examples/fem/demos/23_oriented_fibre_hgo/run.py

# From inside the demo directory:
cd examples/fem/demos/23_oriented_fibre_hgo
TI_BACKEND=cpu uv run python run.py
```

Optional GPU backend via `TI_BACKEND=cuda` / `vulkan` (tifem is not supported on Apple Metal).

Expected wall-clock time: < 120 s on CPU (HGO law, 8 elements, 5 steps; most
time is Taichi JIT compilation on first run).

## Expected behaviour

- 5 Newton steps; each converges in 1–3 iterations (consistent tangent via
  `eval_pk2` oriented route).
- Output in `results/sim23_oriented_fibre_hgo/`: VTU field files + manifest.
  Post-process with ParaView.
- The `stress` field should show non-zero `σ_xy` (off-axis shear coupling due
  to the 30° fibre tilt) at all integration points under X-stretch.
- The fibre invariant I₄ ≈ 1.0015 > 1 from step 1 — the HGO fibre term is
  active and contributes to the stiffness beyond the Neo-Hookean matrix.
- Zeroing the orientation (setting `orient_id=0` for all elements) removes the
  30° tilt: `σ_xy ≈ 0` everywhere and I₄ = 1 (fibre aligned with stretch
  axis, no shear coupling).

## Troubleshooting

| Symptom | Likely cause |
|---------|-------------|
| `ConfigError: Orientation palette index 0 must be the identity` | `palette[0]` is not `I₃`. The config's first entry is `explicit_R: I` — check it has not been edited. |
| `ConfigError: orientation.assignments references region_id=N which does not exist` | Region N is not in the mesh. The HGO block mesh provides ELSET `0` only. |
| Newton diverges | Confirm `ti_type: f64`; the HGO exponential term is sensitive to large strains at f32. |

## Related

- `apps/tifem/tests/integration/orientation/test_tifem_layered_ply_demos.py` — integration tests for
  oriented HGO response (test_oriented_hgo_fibre_integration_vs_oracle).
- `examples/fem/demos/22_layered_ply_orientation/` — layered-ply orthotropic
  elastic demo (same orientation pipeline, linear elastic law).
