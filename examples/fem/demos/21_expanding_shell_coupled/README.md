# Demo 21 — Coupled Spall + ASB Explicit Phase-Field (SS304L, 2023)

**Explicit forward-Euler coupled spall + ASB phase-field fracture** on SS304L stainless
steel (Zhang et al. 2023). This is the end-to-end demo of the coupled explicit
phase-field route. It exercises:

- `solver_approach: explicit` (forward-Euler damage sweep)
- `pf_type: coupled` (dual damage fields)
- `pf_coupling: coupled` (cross-coupling: `(1-d_other)` factor + combined `d = 1-(1-d_t)(1-d_s)`, Eq.11)
- Johnson-Cook plasticity with a linear elastic bulk response (no EOS; the spall
  PF-CZM calibration uses K = E/(3(1−2ν)) = 138.7 GPa, `volumetric_tangent: elastic_bulk`)
- the elastic deviatoric ASB drive, pinned in `config.yaml` as
  `asb.drive: {elastic: true, plastic: false}` (owner decision: the drive the CI-scale
  thresholds of the regression test are tuned for)
- Genuine 3D mesh with lateral roller BCs and symmetric-impact V/2 velocity pulse

**CI regression:** `apps/tifem/tests/regression/test_demo21_coupled_explicit.py`

Despite its name this demo is a plate-impact column. The paper's expanding shell
(two-stage boundary pressure, Mie-Grüneisen EOS, the paper's full plastic-work ASB
drive) is demo [`26_zhang2023_expanding_shell`](../26_zhang2023_expanding_shell/), and
its plate-impact spall verification is [`25_zhang2023_plate_impact_spall`](../25_zhang2023_plate_impact_spall/).

---

## Material — SS304L (Zhang et al. 2023)

| Group | Parameter | Value | YAML key |
|---|---|---|---|
| Density | rho0 | 7900 kg/m³ | `Elastic.rho` |
| JC constitutive | G0 | 71.5 GPa | → E=183.04 GPa, nu=0.28 (K = 138.7 GPa, the volumetric response) |
| | A | 0.1 GPa | `Plastic.A` |
| | B | 1.072 GPa | `Plastic.B` |
| | n | 0.34 | `Plastic.n` |
| | C | 0.05 | `Plastic.C` |
| | edot0 | 1 s⁻¹ | `Plastic.edot0` |
| Spall driver (t) | η_t | 5e-9 s | `physics.damage.pf_viscosity` |
| | b_t | 10 µm | `PF_model.params.spall.b` |
| | G_tf | 1000 J/m² | `PF_model.params.spall.Gf` |
| | f_t | 2 GPa | `PF_model.params.spall.ft` |
| ASB driver (s) | η_s | 1e-8 s | `physics.damage.pf_viscosity_asb` |
| | b_s | 10 µm | `PF_model.params.asb.ell` |
| | G_fs | 15200 J/m² | `PF_model.params.asb.Gc` |
| | a1 | 0.8 | `PF_model.params.asb.a1` |

> **Note on G0 → E,ν:** The paper reports G0 = 71.5 GPa. SS304L Poisson's ratio ν ≈ 0.28
> (typical); then E = 2G(1+ν) = 2×71.5×1.28 = 183.04 GPa. This round-trips exactly:
> G = E/(2(1+ν)) = 183.04e9/2.56 = 71.5 GPa.

---

## Randomized Yield Strength

Zhang et al. 2023 §4 use a spatially-randomized initial yield strength to trigger
realistic ASB nucleation heterogeneity: without weak spots, localization in a
perfectly uniform field is seeded only by mesh artifacts.

**Implemented (this demo):** `tifem` exposes per-element yield scatter through two
`MaterialConfig` keys, set on material `id: 0` of this demo's `config.yaml`:

```yaml
yield_scatter_std: 0.08          # 8% relative std of per-element yield
yield_scatter_seed: 20240611     # fixed seed -> reproducible scatter field
```

**Mechanics.** At material-allocation time the component factory draws one
standard-normal value `z_e ~ N(0, 1)` per element from
`numpy.random.default_rng(yield_scatter_seed)` and forms a per-element multiplier

```
yield_scale_e = clip(1 + yield_scatter_std * z_e, 0.05, 3.0)
```

stored in `sim.yield_scale_by_elem`. The explicit integrator passes
`yield_scale_e` into `Closest_Point_Projection(..., yield_scale=...)`, which scales
`R(peeq)` **and** its tangent `dR/dpeeq` at the plasticity-model source
(`JohnsonCook.eval_components`). Scaling at the source guarantees the yield surface
and its derivative can never desync, and the `clip` lower bound `0.05 > 0` keeps the
effective initial yield `A_e = yield_scale_e · A` strictly positive for every draw.

**Reproducibility.** The same `(std, seed)` pair produces a bit-identical
`yield_scale_by_elem` field (rtol 1e-10), so the CI regression remains fully
deterministic. Setting `yield_scatter_std: 0.0` (or omitting both keys) allocates no
per-element field and the integrator passes the literal `1.0` — byte-identical to
the unscattered path. To sweep heterogeneity strength, vary `yield_scatter_std`; to
draw a different realization at fixed strength, change `yield_scatter_seed`.

---

## Loading Model

**3D genuine mesh + lateral roller BCs + symmetric-impact V/2 pulse** (same approach
as Demo 20 OFHC reproduction):

- `impact_face` (z=0): tabular velocity pulse `v_z(t)`.
  Symmetric same-material impact (SS304L flyer into SS304L target) → impact-face
  particle velocity = V/2 = 100 m/s (V = 200 m/s impact speed).
  Pulse holds for `t_pulse = 2·t_flyer/c ≈ 1.094 µs`, then releases.
- `free_face` (z=L): traction-free. Compressive wave reflects as tension → spall.
- `x_min/x_max`: `u_x = 0` (lateral confinement).
- `y_min/y_max`: `u_y = 0` (lateral confinement).
  → uniaxial strain: the stress state in the central region of a wide 3D plate.

---

## Quick-Run (CI coarse mesh)

> The CI regression monkeypatches in a tiny 2×2×4 HEX8 mesh — you do not need
> to generate a mesh to run the regression test.

To run the coarse CI config manually (qualitative only, h >> b). `run.py` builds the
mesh on first use (it is not committed); step 1 builds it by hand:

```bash
# 1. Generate the coarse CI mesh
uv run python gen_mesh.py --nz 4 --ncx 2 --ncy 2 \
    --out meshes/ss304l_ci_coarse.inp

# 2. Run
TI_BACKEND=cpu uv run python run.py
```

**What the coarse mesh gives:** Both damage drivers activate and stay bounded [0,1].
The spatial patterns are heavily mesh-smeared (h ≈ 2.5 mm >> b = 10 µm) and are
qualitative only. The cross-coupling effect is mechanically exercised but not
quantitatively meaningful at this resolution.

---

## Full Paper-Reproduction Recipe

### Step 1 — Generate the fine mesh

```bash
# 5 mm specimen, h_z = 2.5 µm (< b/2 = 5 µm — mesh-converged for b = 10 µm)
uv run python gen_mesh.py --lz 5e-3 --hz 2.5e-6 \
    --out meshes/ss304l_fine_hz2p5um.inp
```

Mesh-convergence sweep (h = 5, 2.5, 1 µm):

```bash
uv run python gen_mesh.py --lz 5e-3 --hz 5e-6   --out meshes/ss304l_hz5um.inp
uv run python gen_mesh.py --lz 5e-3 --hz 2.5e-6 --out meshes/ss304l_hz2p5um.inp
uv run python gen_mesh.py --lz 5e-3 --hz 1e-6   --out meshes/ss304l_hz1um.inp
```

### Step 2 — Update config.yaml

```yaml
mesh:
  file: meshes/ss304l_fine_hz2p5um.inp
```

At h_z = 2.5 µm:
- dt_mech ≈ 0.5 × 2.5e-6 / 4570 ≈ 0.27 ns
- dt_damage (spall) ≈ η_t · h² / (2b²) = 5e-9 × (2.5e-6)² / (2×(10e-6)²) ≈ 0.156 ns
- `min(dt_mech, dt_damage) ≈ 0.156 ns` (damage CFL governs at fine mesh)
- 5 µs run → ~32,000 steps

### Step 3 — Run on GPU

```bash
TI_BACKEND=cuda uv run python run.py         # NVIDIA (CUDA 12.4)
```

tifem is not supported on Apple Metal; on macOS run on CPU (`TI_BACKEND=cpu`).

### Step 4 — Post-process

Outputs in `results/demo21_ss304l_coupled/`. Use ParaView on the VTU files.

Key observables (Zhang et al. 2023):
- **Free-surface velocity pullback** at the spall plane: v_z trace on `free_face`.
- **Spall plane location**: z-coordinate of max(d_t) at peak damage.
- **ASB localization**: d_s forms shear bands distinct from the tensile spall plane.
- **Cross-coupling effect**: Compare `pf_coupling: decoupled` vs `pf_coupling: coupled`
  runs — coupling suppresses both drivers in doubly-damaged zones.

---

## Degeneration Check

To verify that the coupled residual reduces to single-field spall when ASB is suppressed:

1. Set `physics.damage.pf_coupling: decoupled` (or zero the ASB driver Gc → very large to
   prevent activation).
2. The spall result must match Demo 20 (single-field spall, same material params) to
   within numerical tolerance.

The Demo 21 regression test
(`test_demo21_coupled_explicit.py`) verifies end-to-end distinctness of the two damage
patterns, confirming that coupling is active and both drivers evolve independently.

---

## Mesh Resolution Notes

Both b_t = b_s = 10 µm → the same mesh h_z < 5 µm resolves both drivers.

| h_z | h/b | Status | Use |
|---|---|---|---|
| 2.5 mm | 250 | severely under-resolved | CI smoke only |
| 5 µm | 0.5 | mesh-converged (just) | production / reproduction |
| 2.5 µm | 0.25 | well-converged | preferred for paper figures |
| 1 µm | 0.1 | overkill (GPU needed) | mesh-convergence verification |

---

## Cross-Coupling Physics (pf_coupling: coupled)

This demo exercises the **cross-coupling** (2023 Eq.11):

```
PF residual for driver t:   R_t = ω'(d_comb) · H_t · (1 - d_s)   + diffusion
PF residual for driver s:   R_s = ω'(d_comb) · H_s · (1 - d_t)   + diffusion
d_comb = 1 - (1 - d_t)(1 - d_s)     (combined damage, Eq.11)
```

The mechanical stress degradation also uses `ω(d_comb)`, not `ω(d_t)`.

With `pf_coupling: decoupled` (the default, protecting Demo 12), each driver uses
only its own field — 2023 Eq.14. The `coupled` mode is opt-in and is the physical
form for multi-driver fracture.

---

## Reference

Zhang, W., Peng, J., Qian, L., et al. (2023). "A phase-field model for simulating
the coupled spall and shear band in SS304L under dynamic loading." *(journal TBD)*
