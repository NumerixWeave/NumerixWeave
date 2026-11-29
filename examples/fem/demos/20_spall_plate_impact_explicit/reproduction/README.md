# Demo 20 — Fine-mesh reproduction (Zhang 2021, Fig. 5–7)

Manual / HPC reproduction of the OFHC-copper spall plate-impact experiments
from **Zhang, Peng & Qian (2021)** using the explicit forward-Euler phase-field
path (`solver_approach="explicit"`, `ExplicitForwardEulerPFFStrategy`).

> **Not a CI test.** The CI smoke version is the parent demo
> (`../config.yaml`, coarse mesh, qualitative checks only — and with
> deliberately coarse-appropriate placeholder PF values). **This folder uses
> the real paper parameters** (Tables I–III) and is meant to be run on a
> GPU/HPC box.

---

## Paper parameters (Zhang 2021, Tables I–III)

**Material — OFHC copper (Table II):**

| Quantity | Value |
|----------|-------|
| Shear modulus G | 46.6 GPa |
| Yield stress | 0.23 GPa |
| EOS (Mie–Grüneisen) | ρ₀ = 8.924 g/cm³, C₀ = 3910 m/s, S₁ = 1.51, γ₀ = 2, α = 0 (not used here: this config is elastic-bulk, K = 136.7 GPa ≈ ρ₀C₀²; the EOS run is demo fem/25) |

**Phase-field spall (Table III):**

| η̄ | b | G_f | f_t | TSL |
|----|----|-----|-----|-----|
| 3.33×10⁻³ µs (= **3.33e-9 s**) | **8.2 µm** | 4.5 kJ/m² | 1.3 GPa | Exponential |

> The η̄ unit is **µs** — a time. This confirms the demo's units invariant:
> `pf_viscosity` is the TIME-dimensioned (`cα·b/G`-scaled) η̄, not a Pa·s
> stress-viscosity.

**Experiments (Table I) — pick one; `config.yaml` defaults to A3:**

| Exp | Impact velocity (m/s) | Flyer thickness (mm) | Specimen thickness (mm) | Spall strength (GPa) |
|-----|----------------------:|---------------------:|------------------------:|---------------------:|
| **A3** | **246** | **0.42** | **0.82** | **1.3** |
| A6  | 114 | 1.54 | 3.05 | 0.72 |
| B7  | 138 | 3.06 | 6.10 | 0.92 |
| B13 | 158 | 3.10 | 6.14 | 0.94 |

To switch experiment, edit four `config.yaml` values (impact velocity
`v_impact`, the cosine-ramp `t_end = 2·t_flyer/c`, specimen length via the mesh
`--lz`, and the output dir) and regenerate the mesh.

---

## Files

| File | Purpose |
|------|---------|
| `gen_mesh.py` | Structured HEX8 plate-impact bar generator (`.inp`, SI metres) with `impact_face` / `free_face` node sets. |
| `config.yaml` | Real-parameter OFHC config — `dt: auto`, defaults to experiment A3. |
| `run.py` | Loads the config → `UnifiedSimManager.run()` (checks the mesh exists first). |

---

## Quick start (experiment A3)

```bash
cd examples/fem/demos/20_spall_plate_impact_explicit/reproduction

# 1. Mesh: specimen length 0.82 mm, h_z = 2 µm  (b = 8.2 µm ⇒ need h_z < 4.1 µm)
uv run python gen_mesh.py --lz 0.82e-3 --hz 2e-6 --out meshes/ofhc_A3_hz2um.inp

# 2. Run (GPU recommended)
TI_BACKEND=cuda uv run python run.py
```

Outputs land in `results/demo20_A3/` (VTU series + `step_diagnostics.csv`).

**With the real parameters the run is tractable.** At `h_z = 2 µm`, `b = 8.2 µm`,
`η̄ = 3.33e-9 s` the auto-CFL picks **dt ≈ 0.06 ns** (the viscous-damage limit
`dt_damage ∝ η·h²/b²` governs), so ~1 µs is **~1.7×10⁴ steps** with only
`2×2×410 ≈ 1.6k` elements for the A3 specimen. (Earlier scare numbers were from
placeholder values — `b = 500 µm`, `η = 1e-7` — not the paper's.)

| Exp | specimen | nz @ h_z=2µm | elements (2×2 cross) |
|-----|---------:|-------------:|---------------------:|
| A3  | 0.82 mm | 410 | ~1.6k |
| A6  | 3.05 mm | 1525 | ~6.1k |
| B7  | 6.10 mm | 3050 | ~12k |
| B13 | 6.14 mm | 3070 | ~12k |

---

## Loading model — symmetric impact, 3D, uniaxial strain

**Genuine 3D mesh with lateral confinement.** The specimen is a real 3D HEX8
block; the four lateral faces get roller BCs (`u_x = 0` on `x_min`/`x_max`,
`u_y = 0` on `y_min`/`y_max`), so the material can only move along the impact
axis `z` — **uniaxial strain**, the stress state in the central region of a wide
plate. Widen `--lx/--ly/--ncx/--ncy` in `gen_mesh.py` for a fuller 3D plate; the
confined-column default is the standard, cheapest faithful model.

**Symmetric flyer impact = V/2 velocity pulse.** The specimen starts at rest;
the impact face is driven by a `tabular` velocity pulse: a fast rise to the
symmetric-impact particle velocity `V/2`, a **hold** for the flyer round-trip
`t_pulse = 2·t_flyer/c`, then a **release** to 0. This injects a finite
compressive pulse that reflects off the free surface into tension → spall, with
no need for an explicit flyer body or contact. A smoke run confirms the expected
**free-surface velocity ≈ 2·(V/2) = V** (the classic free-surface doubling).

Per experiment, set the pulse amplitude `V/2` and `t_pulse` in the `tabular`
table (values given inline in `config.yaml` for A3/A6/B7/B13) and the specimen
length via the mesh `--lz`.

**Still worth confirming:**
- **TSL** — Table III specifies an **Exponential** traction–separation law.
  `zhang_spall_pfczm` encodes the TSL through the `UniPF_Frac` degradation `ω(d)`
  coefficients (`a1, …`); confirm it reproduces the exponential softening (or
  pass the matching `a1`).
- **Plasticity** — Table II gives only the OFHC yield (0.23 GPa), so the config
  uses a ~perfectly-plastic Johnson–Cook (`A = 0.23 GPa`, `B = 0`). Adjust if the
  paper used a fuller hardening law.

---

## Mesh-convergence sweep (Fig. 4–5)

```bash
for h in 4e-6 2e-6 1e-6; do
  tag=$(python -c "print(f'{$h*1e6:.0f}')")
  uv run python gen_mesh.py --lz 0.82e-3 --hz $h --out meshes/ofhc_A3_hz${tag}um.inp
done
# run each (edit config.yaml mesh.file or pass a per-mesh config); overlay z_spall + v_z(t)
```

`gen_mesh.py` refines only along the impact axis `z`; the cross-section stays a
fixed thin bar (`2×2`).

---

## What to extract

| Quantity | How |
|----------|-----|
| **Free-surface velocity `v_z(t)`** | z-velocity at the `free_face` node(s), from VTU or `step_diagnostics.csv`. Look for the HEL plateau and the **pullback dip** (spall signature). |
| **Spall plane `z_spall`** | z of the `max(phi)` node at the final step. |
| **Spall strength σ_spall** | `σ_spall = ρ·c_lon·|Δv_pullback|/2`; compare to the Table-I value (A3: 1.3 GPa) and the input `f_t`. Converges as `η → 0` (Fig. 7b). |
| **Mesh independence** | overlay `v_z(t)`, `z_spall` for `h = 4/2/1 µm`. |

---

## Reference

Zhang W., Peng J., Qian L. (2021). *Phase-field model for predicting spall
failure under dynamic loadings.* Int. J. Mech. Sci. **205**, 106568.
https://doi.org/10.1016/j.ijmecsci.2021.106568
