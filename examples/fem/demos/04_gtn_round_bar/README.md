# Case 4: Notched Round Bar — GTN Ductile Damage

## Overview

This demo simulates the failure of a quarter-symmetry notched round bar under tension using an explicit dynamic solver with GTN (Gurson-Tvergaard-Needleman) ductile damage. The simulation captures void nucleation via a strain-controlled mechanism, void growth driven by plastic dilatation, coalescence at a critical void fraction, and element failure when the damage localization threshold is exceeded.

## Physics

### Void Evolution

The GTN damage model tracks four mechanisms:

1. **Void Nucleation**: Controlled by a strain-activated Gaussian distribution with parameters:
   - `nucleation_strain`: Threshold plastic strain at which nucleation begins (0.3)
   - `gaussian_width`: Standard deviation controlling onset width (0.1)
   - `f_N`: Rate (initial void fraction addition per step)

2. **Void Growth**: Driven by volumetric plastic strain:
   - Growth rate proportional to `(1 - f) * trace(D_plastic)`
   - Accelerates as void fraction increases

3. **Coalescence**: Critical void fraction `fc = 0.15`
   - Once void fraction exceeds `fc`, effective void fraction accelerates via
   - `f_eff = fc + (ff - fc) * (f - fc) / (fu - fc)` where `fu` is the unconstrained limit

4. **Element Failure**: Occurs when `gp_failure_fraction` (default 0.45, i.e. 4 of 8) of the Gauss points exceed the void fraction limit `ff = 0.25`
   - Failed elements are removed from computation

### Material Parameters

- **Elastic**: E = 210 GPa, ν = 0.3, ρ = 7800 kg/m³
- **Plastic (Voce Hardening)**:
  - σ₀ = 400 MPa, Q_inf = 200 MPa, b = 10, m = 0.0 (rate-independent)
  - edot0 = 1.0 (reference strain rate)
- **GTN Damage**:
  - q1 = 1.5, q2 = 1.0 (Tvergaard parameters)
  - Initial void fraction = 0.001

### Geometry & Loading

- **Mesh**: Quarter-symmetry notched round bar
  - Outer radius R = 5 mm
  - Notch radius r = 2.5 mm (reducing gauge diameter to 5 mm)
  - Gauge length = 20 mm
  - Mesh refined at notch throat for damage localization
- **Boundary Conditions**:
  - Symmetry: x and y displacement = 0 on sym_x and sym_y planes
  - Fixed end: z = 0 on base
  - Loading: Ramp displacement z from 0 → 2.0 mm over 1.0 ms (pulled at ~2 m/s)
- **Analysis**: Explicit central difference with adaptive dt (CFL = 0.8)

## Mesh Requirements

| Parameter | Value | Notes |
|-----------|-------|-------|
| Domain | Quarter-symmetry round bar | Symmetry reduces DOFs; use node sets sym_x, sym_y |
| Outer radius | 5.0 mm | Unnotched section |
| Notch radius | 2.5 mm | Stress concentration region |
| Gauge length | 20.0 mm | Primary deformation zone |
| Element type | HEX8 | 8-node linear hexahedron |
| Refinement | Notch throat | ≈2-3× finer than far-field |
| Node sets required | sym_x, sym_y, fixed_end, loaded_end | For BC application |
| Format | .msh (Gmsh) or .inp (Abaqus) | Via meshio |
| Scale factor | 1.0e-3 | Converts mm → m internally |

## Expected Results

### Force-Displacement Response

1. **Linear-elastic regime** (0–0.2 mm): Stiffness K₀ ≈ 150–200 kN/mm
2. **Hardening** (0.2–0.8 mm): Nonlinear increase; void fraction remains <0.05
3. **Softening** (0.8–2.0 mm): Void coalescing and localizing; force drops
4. **Failure** (>1.5 mm): Strain localization at notch throat; progressive element removal

### Damage Field

- Void fraction peaks at notch throat center
- Spatial profile: Gaussian-like with width ≈ 3–5 mm
- Time evolution: Rapid acceleration after t ≈ 0.7 ms (coalescence onset)
- Failure zone: ~2–3 elements wide before complete separation

### Energy Dissipation

- Stored elastic energy: ≈ 5–10 J (from reaction force integral)
- Plastic work: ≈ 50–70 J
- Damage dissipation: ≈ 10–20 J (void expansion work)

## Running the Demo

This demo runs through the unified pipeline: `run.py` loads `config.yaml` into a
`SimConfig` and calls `UnifiedSimManager(config=cfg).run()`. The `GTN:` material
block routes the build (via `ticonstit.Mat_Obj_builder`) to the
`GTN_Uni.constitutive_model` integrator, and the
`(analysis_type=explicit_dynamic, damage.model=gtn)` pair selects the
`ExplicitDynamicGTNStrategy` + the `FE_integrator_Disp_GTN` mechanical integrator.
The GTN return map, void evolution, and consistent tangent live entirely in the
`ticonstit` library (`INV-IMP-4`); the app owns only assembly, the element-failure
bookkeeping pass, and I/O.

### Basic Usage

```bash
cd examples/fem/demos/04_gtn_round_bar
uv run python run.py
```

### Custom Config

```bash
uv run python run.py path/to/custom_config.yaml
```

### Stress-update integrator & corrector

The `GTN:` block selects the constitutive integrator and, for the explicit-dynamic
rate path, its inner Φ-corrector:

```yaml
materials:
  - id: 0
    GTN:
      # ... q1/q2/fc/ff/nucleation params ...
      update_flag: rate_tangent   # 'implicit' (Aravas return map) | 'rate_tangent'
                                  #   (Peirce–Needleman θ-method; the explicit path)
      corrector: newton_sbar      # 'picard' (default) | 'newton_sbar'
```

- **`update_flag`** — `implicit` is the Aravas backward-Euler return map (for
  quasi-static / implicit global solves); `rate_tangent` is the explicit-dynamic
  Peirce–Needleman forward-gradient path used by this demo.
- **`corrector`** (rate_tangent only; ignored by `implicit`) — selects how the inner
  iteration drives the GTN flow potential to consistency:
  - `picard` *(default)* — the blended-θ Δλ-Picard. Relaxes the plastic multiplier
    with σ̄ lagged; robust inside its stable envelope (a single large step at high
    triaxiality may need substepping, i.e. a smaller `dt`).
  - `newton_sbar` — a faithful adaptation of the reference Fortran **PHICHK**
    drift corrector: exact Newton on the matrix flow stress σ̄ (θ-free), which
    converges single large steps the Picard cannot close without substepping. It
    reaches a *different converged state* (adjusts σ̄ vs relaxing q) by design.
    Targets `do_rate=0` parity first; on the rate-dependent surface (`do_rate=1`)
    its Newton Jacobian is approximate (issue #531).

### GPU Acceleration

```bash
TI_BACKEND=cuda uv run python run.py
```

### Output

Results are written to `results/gtn_bar/` every 20 time steps:
- `displacement.vtu` — Nodal displacements
- `stress.vtu` — Cauchy stress tensor (σ_xx, σ_yy, σ_zz, σ_xy, σ_yz, σ_zx)
- `peeq.vtu` — Equivalent plastic strain
- `volfrc` — GTN void volume fraction f (porosity) per Gauss point
- `triaxiality` — stress triaxiality σ_m / σ_eq of the Cauchy stress per Gauss
  point (σ_m = tr σ / 3, σ_eq = von Mises)

Visualize in ParaView: File → Open → results/gtn_bar/

## Validation & Benchmarks

| Metric | Baseline | Notes |
|--------|----------|-------|
| Final void fraction | 0.20–0.25 | Reaches `ff = 0.25` (coalescence cap) at the notch throat |
| Failure time | 0.85–0.95 ms | Load-dependent |
| Peak reaction force | 180–220 kN | Mesh density, element removal scheme |
| CPU time (8-core) | 15–25 min | ~3000 time steps; GPU: 2–5 min |

### Automated regression

A bounded, deterministic GP void/stress regression for this demo's GTN path
lives in
`apps/tifem/tests/regression/gtn/test_gtn_regression.py`
(`TestGTNDemo04VoidRegression`). It runs this exact `config.yaml` (material,
solver, GTN block) on a tiny in-memory HEX8 column at a fixed `dt`, drives it
past `nucleation_strain`, and pins a Δt-staged void-fraction baseline (≈1e-2
tolerance — the explicit-dynamics path floor) up to the `ff = 0.25` coalescence
cap.

> **Element-deletion caveat.** Void *coalescence to the failure porosity*
> `ff` is fully modelled. The element-*deletion* step (the per-element `Frac`
> counter that vanishes an element once enough GPs fail) is a faithful port of
> the legacy `Sim_Dyn_GTN` orchestration, whose vanish predicate
> (`Frac > 3 OR Force_degradation > 0`) never self-bootstraps from porosity
> reaching `ff` — so the `Frac` deletion is inert in both the legacy source and
> this port. The regression pins that legacy-faithful behavior; a real
> `ff`-triggered deletion is a future, deliberately-rebaselined change.

## Troubleshooting

### Simulation aborts with NaN in void fraction
- Check initial void fraction > 0 (0.001 ✓)
- Verify nucleation_strain not too small (<0.01 → premature nucleation)
- Check for mesh distortion (Jacobian determinant)

### Force drops too abruptly
- Element removal scheme may be overly aggressive
- Raise `gp_failure_fraction` to allow partial element softening first
- Verify mesh sufficiently refined at notch

### No damage evolution
- Check `nucleation_strain` against actual accumulated plastic strain at notch
- Verify `initial_void_fraction > 0`
- Confirm GTN material parameters registered in config

## References

- Gurson, A. L. (1977). "Continuum theory of ductile rupture by void nucleation and growth: Part I—yield criteria and flow rules for porous ductile media." *J. Eng. Mater. Tech.*, 99(1), 2–15.
- Tvergaard, V., & Needleman, A. (1984). "Analysis of the cup-cone fracture in a round tensile bar." *Acta Metall.*, 32(2), 157–169.

## Files

- `config.yaml` — SimConfig with GTN damage, material, and solver setup
- `run.py` — Driver script to parse config and run UnifiedSimManager
- `README.md` — This file
