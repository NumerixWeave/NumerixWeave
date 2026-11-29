# Demo 20 — OFHC Copper Spall: Explicit Forward-Euler Phase-Field

**Physics:** Johnson-Cook viscoplasticity with a linear elastic bulk response
(no EOS) + single-field spall phase-field fracture (Zhang 2021 PF-CZM) with
**explicit forward-Euler** damage integration (`solver_approach="explicit"`).
The spall drive is `K/2 <ln J>+²` and the PF-CZM calibration uses the elastic
bulk modulus K = E/(3(1−2ν)) = 125 GPa (`volumetric_tangent: elastic_bulk`).
The Mie-Grüneisen EOS version of this verification (Zhang et al. 2023, Fig. 6)
is demo [`25_zhang2023_plate_impact_spall`](../25_zhang2023_plate_impact_spall/).

**Strategy:** `ExplicitForwardEulerPFFStrategy`. One nodal damage sweep
per mechanical step — no inner CG/FISTA solve, no stagger-to-tolerance loop.

---

## Quick start

```bash
uv run python run.py
```

On first run `run.py` builds `meshes/ofhc_plate_10mm.inp` (gitignored) with
`reproduction/gen_mesh.py`: a 10 mm plate column of 2 × 2 × 50 HEX8 elements
(200 µm cubes, so h < b/2 = 250 µm). Lateral rollers hold it in uniaxial
strain. `dt: auto` gives dt ≈ 0.8 ns (the viscous-damage limit), so the 7 µs
run is about 8,750 steps: minutes on CPU. A GPU backend is optional:

```bash
TI_BACKEND=cuda uv run python run.py
```

Outputs land in `results/demo20_spall_explicit/` as fast-dump files + a `step_diagnostics.csv`.

---


## Physical setup

```
    z=0 impact face: v_z = +100 m/s pulse for 2.54 µs, then 0   (flyer, V/2)
    ┌──────────────────────────────┐
    │   OFHC Cu   L = 10 mm        │   specimen at rest, lateral rollers
    │   (uniaxial strain)          │   → z
    └──────────────────────────────┘
    z=L free face (traction-free)
```

Symmetric plate impact at V = 200 m/s by a same-material flyer of thickness
t_f = L/2 = 5 mm. The flyer is a velocity pulse on the impact face: particle
velocity u_p = V/2 = 100 m/s held for the flyer round trip
t_pulse = 2 t_f / C0 = 2.54 µs, then released (the loading model of
`reproduction/`). The compressive pulse (P = ρ0 U_s u_p ≈ 3.65 GPa, about
3.7 ft) reflects at the free face as tension. The reflected tension head meets
the pulse tail at half the pulse length from the free face, so the spall plane
forms near the mid-plane `z_spall ≈ L/2` at `t ≈ 1.5 L / C0 ≈ 3.8 µs`.

---


## Material parameters (OFHC copper)

| Parameter | Symbol | Value | Source |
|-----------|--------|-------|--------|
| Density | ρ | 8930 kg/m³ | Zhang 2021 |
| Bulk modulus (volumetric response, spall calibration) | K = E/(3(1−2ν)) | 125 GPa | derived |
| Young's modulus | E | 120 GPa | Zhang 2021 |
| Poisson's ratio | ν | 0.34 | Zhang 2021 |
| JC initial yield | A | 90 MPa | Johnson & Cook 1983 |
| JC hardening coeff | B | 292 MPa | Johnson & Cook 1983 |
| JC hardening exp | n | 0.31 | Johnson & Cook 1983 |
| JC rate sensitivity | C | 0.025 | Johnson & Cook 1983 |
| JC thermal softening | m | 1.09 | Johnson & Cook 1983 |
| Reference strain rate | ε̇₀ | 1 s⁻¹ | — |
| Reference temperature | T_ref | 300 K | — |
| Melting temperature | T_melt | 1356 K | — |
| Specific heat | Cp | 385 J/(kg·K) | — |
| Taylor-Quinney factor | β | 0.9 | — |

### Phase-field spall (Zhang 2021 PF-CZM)

| Parameter | Symbol | Value | Notes |
|-----------|--------|-------|-------|
| Spall tensile strength | f_t | 1.0 GPa | Zhang 2021 (OFHC Cu, ~1–1.5 GPa range) |
| Fracture energy | Gf | 5000 J/m² | Zhang 2021 |
| PF length scale | b | 500 µm | Mesh must resolve: h < b/2 = 250 µm |
| PF viscosity | η_t | 1×10⁻⁷ Pa·s | Rate regularizer (must be >0; η-convergence: reduce) |
| Degradation | α(d) | 2d − d² | xi=2, cohesive (c_α = π) |
| Drive mode | — | vol+ | Volumetric-tensile energy H_t = max ψ⁺_vol |

**η-convergence check:** Run with η = 1e-7, 1e-8, 1e-9 s. The computed spall
strength (peak free-surface velocity pullback → σ_spall) should converge toward
the input f_t. See Zhang 2021 Fig. 7b.

---

## Explicit forward-Euler stability

Two limits apply; `ExplicitForwardEulerPFFStrategy` takes the smaller:

1. **Mechanical CFL:** `dt_mech = cfl · h_min / c_max`, with
   `c_lon = sqrt((K + 4G/3)/ρ) ≈ 4.7 km/s`. At h = 200 µm, `dt_mech ≈ 25 ns`.

2. **Viscous damage:** the lumped damage mass is `M_φ = ∫ η_t · Gc/(cα·b) N dΩ`
   (`pf_viscosity` η_t is the time-dimensioned, `cα·b/Gc`-scaled viscosity), so
   the damage equation is `η_t ḋ = 2b² ∇²d + …`. The code uses
   `dt_damage = cfl · η_t h² / (C · 2b²)` with `C = 6` on HEX8, i.e.
   `dt ≤ η_t h² / (12 b²)` (`_DAMAGE_CFL_C_BY_NVERTS`: 12 on HEX20, 8 on TET4/TET10);
   the element eigen-scan `tools/element_cfl_scan.py` needs `C ≥ 2` on a lumped HEX8 cube
   and at most 3.4 on distorted HEX8.
   At h = 200 µm, b = 500 µm, η_t = 1e-7 s: `dt_damage = 0.8 ns`, which governs.
   It scales with h², so halving h costs 4× more steps.

3. **Damage reaction:** the local term of the residual adds its tangent
   `K2 = Gc/(cα b) α''(d) + (1-κ) ω''(d) H` to the sweep's eigenvalue. `PF_R` reduces
   the largest `K2` over the Gauss points on the device each step, and the next step is
   `dt = dt_damage / (1 + λ dt_damage / (2 cfl))` with `λ = ρ K2 / (η_t Gc/(cα b))`
   (`ρ` per element, `_DAMAGE_REACTION_RHO_BY_NVERTS`). A sweep whose own `K2` grew past
   that bound (a drive jumping at impact onset) is split into sub-sweeps. Before damage
   starts (`H = 0`, AT1 / PF-CZM) the step is `dt_damage`; once the spall drive builds up
   it falls, here from 1.25 ns to about 0.3 ns.

Use `dt: auto` (the shipped setting). A fixed `dt` above `η_t h²/(12 b²)` makes
the sweep advance a damage front by one element per step until it fills the
plate.

---


## Spall plane analytic estimate

For a symmetric 1-D impact with flyer thickness t_f, target thickness L and
wave speed c ≈ C0 = 3.94 km/s (the copper shock speed, used to size the pulse;
the elastic-bulk run carries its plastic wave at sqrt(K/ρ) ≈ 3.74 km/s, inside
the test tolerances below):

```
pulse length        λ = 2 t_f        (t_pulse = 2 t_f / C0)
free-surface jump   t_arrival ≈ L / C0 ≈ 2.5 µs,  v_fs → 2 u_p = 200 m/s
spall plane         z_spall ≈ L − λ/2 = L − t_f = 5 mm
spall time          t_spall ≈ (L + t_f) / C0 ≈ 3.8 µs
pulse tail at free face  t_tail ≈ L/C0 + t_pulse ≈ 5.1 µs
```

Without spall the free surface comes back to rest after `t_tail`. With spall
the scab keeps its momentum, so v_fs stays near 200 m/s. On the 250 µm test
column the run reproduces these numbers: arrival 2.68 µs, plateau 196 m/s,
damage onset at 4.0 µs at z = 5.0–5.25 mm, v_fs ≈ 190 m/s after 5.6 µs (a
no-damage control drops to about 0).

Quantitative spall strength from the pullback needs the fine-mesh recipe below.

---


## Full paper-reproduction recipe (Zhang 2021 Fig. 5–7)

> Do NOT run this sweep in CI — it requires ~10⁶ elements and takes O(hours)
> even on GPU. Document only; run manually on HPC.

### Step 1: Generate plate mesh

```
Plate geometry: 2 mm × 2 mm × 10 mm (face dimensions × length)
Mesh grading:   uniform HEX8 with edge length h
Impact face (z=0): tagged "impact_face"
Free face  (z=L): tagged "free_face"
All lateral faces: traction-free (no tag needed)
```

| Fig. | h (µm) | Elements (approx.) | Nodes |
|------|--------|-------------------|-------|
| Fig.4–5 fine | 5 | ~3.2M | ~3.3M |
| — | 2 | ~20M | ~21M |
| — | 1 | ~160M | ~160M |

### Step 2: Set config for fine-mesh run

```yaml
mesh:
  file: meshes/ofhc_plate_h5um.inp   # your mesh file
  element_type: hex8
  scale_factor: 1.0                  # meters

solver:
  time:
    total: 6.0e-6      # 6 µs (two wave transits)
    dt: auto           # auto CFL computes min(dt_mech, dt_damage)
    cfl_factor: 0.5
```

### Step 3: Mesh-independence check (Fig. 4–5)

Run h = 5, 2, 1 µm with identical material params. The spall band location and
free-surface velocity profile should converge. Report:
- `z_spall`: location of max(phi) node
- `v_fs(t)`: free-surface velocity time-history (z-component of velocity on
  `free_face` region nodes)

### Step 4: η-convergence check (Fig. 7b)

Fix h = 2 µm. Run η = 1e-7, 1e-8, 1e-9 Pa·s. Extract spall strength as:
```
σ_spall = ρ · c_lon · |v_pullback| / 2
```
where v_pullback is the velocity drop at the free surface after spall. Plot
σ_spall vs η; it should converge toward f_t = 1.0 GPa as η → 0.

### Step 5: Free-surface velocity (Fig. 5–7)

Plot `v_z(t)` at the node closest to the free surface centroid. Look for:
1. **Hugoniot Elastic Limit (HEL) plateau** during shock transit
2. **Free-surface acceleration** when the compressive pulse arrives
3. **Pullback signal** (velocity drop) when tensile wave causes spall

---

## Acceptance criteria (regression test)

`apps/tifem/tests/regression/test_demo20_spall_explicit.py` runs the shipped
config on a 1 × 1 × 40 column (h = 250 µm = b/2) to 5.8 µs (about 70 s on CPU)
and checks:

| Criterion | Check |
|-----------|-------|
| Config | explicit spall PFF, specimen at rest, V/2 pulse for 2.54 µs, rollers on the four lateral faces |
| Uniaxial strain | `u_x = 0` on x faces and `u_y = 0` on y faces |
| Damage | finite, in [0, 1], non-decreasing per node |
| Free-surface doubling | v_fs first exceeds u_p within 15 % of L/C0; plateau 2 u_p ± 5 % |
| Spall plane | onset within 15 % of 1.5 L/C0, within 2 h of z = L/2; final peak within 1 mm of L/2; both 1 mm face layers pristine (φ < 0.05) |
| Spall momentum trap | v_fs > u_p after `t_tail + 0.5 µs` (an intact plate is back near 0 m/s) |

---


## Files in this demo

```
20_spall_plate_impact_explicit/
├── run.py          — ~70-line shim: loads YAML → SimConfig → UnifiedSimManager.run()
├── config.yaml     — plate-impact config (pulse + rollers, dt: auto)
└── README.md       — this file
```

---

## References

1. Zhang W., Peng J., Qian L. (2021). "Phase-field model for predicting spall
   failure under dynamic loadings." *Int. J. Mech. Sci.* **205**, 106568.
   https://doi.org/10.1016/j.ijmecsci.2021.106568

2. Johnson G.R., Cook W.H. (1983). "A constitutive model and data for metals
   subjected to large strains, high strain rates and high temperatures."
   *Proc. 7th Int. Symp. Ballistics*, The Hague, pp. 541–547.

3. Zhang H., Peng H., Pei X.Y., Wu J.Y., et al. (2023). "Phase-field modeling of
   coupled spall and adiabatic shear banding and simulation of complex cracks in
   ductile metals." *J. Mech. Phys. Solids* **172**, 105186 (the EOS version is
   demo fem/25).
