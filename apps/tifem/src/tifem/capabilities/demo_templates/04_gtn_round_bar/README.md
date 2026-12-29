# Case 4: Notched Round Bar — GTN Ductile Damage

## Overview

This demo simulates the failure of a quarter-symmetry notched round bar under tension using an explicit dynamic solver with GTN (Gurson-Tvergaard-Needleman) ductile damage. The simulation captures void nucleation via a strain-controlled mechanism, void growth driven by plastic dilatation, coalescence at a critical void fraction, and element failure when the damage localization threshold is exceeded.

## Physics

### Void Evolution

The GTN damage model tracks four mechanisms:

1. **Void Nucleation**: Controlled by a strain-activated Gaussian distribution with parameters:
   - `nucleation_strain`: Threshold plastic strain at which nucleation begins (0.3)
   - `gaussian_width`: Standard deviation controlling onset width (0.1)
   - `f_N`: Volume fraction of the voids that can nucleate (0.04)

2. **Void Growth**: Driven by volumetric plastic strain:
   - Growth rate proportional to `(1 - f) * trace(D_plastic)`
   - Accelerates as void fraction increases

3. **Coalescence**: Critical void fraction `fc = 0.15`
   - Once the void fraction exceeds `fc`, the effective void fraction `f*` that enters the
     yield function grows faster than `f`

4. **Element Failure**: A Gauss point fails when `f*` reaches 99 % of its failure value `0.9 / q1`,
   just before `f` reaches `ff = 0.25`
   - When at least the share `gp_failure_fraction` (default 0.45, i.e. 4 of 8) of the points of
     an element has failed, all its points fail
   - The force of a failed point is ramped to zero over `ramp_window` steps (default 50), and its
     void fraction is held at `ff`

### Material Parameters

- **Elastic**: E = 210 GPa, ν = 0.3, ρ = 7800 kg/m³
- **Plastic (Voce Hardening)**:
  - σ₀ = 400 MPa, Q_inf = 200 MPa, b = 10, m = 0.0 (rate-independent)
  - edot0 = 1.0 (reference strain rate)
- **GTN Damage**:
  - q1 = 1.5, q2 = 1.0 (Tvergaard parameters)
  - Initial void fraction = 0.001

### Geometry & Loading

- **Mesh**: Quarter-symmetry round bar with a circumferential notch
  - Outer radius R = 5 mm, length 20 mm (z = 0 to 20)
  - Semicircular groove of radius 2.5 mm centred at z = 10 mm: the outer radius is
    `5 - sqrt(2.5² - (z - 10)²)` for `|z - 10| < 2.5` mm, so the root radius is 2.5 mm
    (throat diameter 5 mm) at z = 10 and the groove meets the cylinder at z = 7.5 and
    12.5 mm with a vertical tangent (a sharp 90° shoulder edge)
  - 44,480 HEX8 in 64 uniform layers of 0.3125 mm; the notch plane and both shoulders
    are node layers. The mesh is not refined at the throat: the cross-section is
    compressed by the groove (by half at the root), so throat elements are smaller
    radially only
  - The elements in the layer next to each shoulder are the most distorted (minimum
    scaled Jacobian 0.086, against 0.31 elsewhere); none is inverted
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
| Notch | Semicircular groove, radius 2.5 mm, centred at z = 10 mm | Root radius 2.5 mm; shoulders at z = 7.5 and 12.5 mm |
| Bar length | 20.0 mm | |
| Element type | HEX8 | 8-node linear hexahedron |
| Layers | 64 uniform (0.3125 mm) | Multiple of 8, so the notch plane and shoulders are node layers |
| Node sets required | sym_x, sym_y, fixed_end, loaded_end | For BC application |
| Format | .msh (Gmsh) or .inp (Abaqus) | Via meshio |
| Scale factor | 1.0e-3 | Converts mm → m internally |

## Expected Results

Values of the shipped `config.yaml` in double precision on a GPU. Forces are for the whole bar
(four times the quarter model) and are the mean axial force over the length of the bar. The bar
is pulled at 2 m/s, so stress waves run through it and the force oscillates by several percent.

| Displacement [mm] | Time [ms] | Axial force [kN] | What happens |
|---|---|---|---|
| 0.02 | 0.011 | 10.2 | The notch root yields |
| 0.24 | 0.12 | 13.9 | Largest force of the stored steps |
| 0.52 | 0.26 | 12.4 | The throat narrows, the force falls slowly |
| 0.78 | 0.39 | 10.3 | Coalescence (`f > fc`) starts on the axis in the notch plane |
| 0.91 | 0.46 | 8.3 | The first Gauss points fail, close to the axis |
| 1.09 | 0.54 | 5.6 | The crack has reached about half the throat radius |
| 1.30 | 0.65 | 2.4 | The crack approaches the notch surface |
| 1.43 | 0.72 | 0 | The bar is separated |

What you should see:

- **Load curve**: a steep rise until the throat is plastic, a flat maximum between about 0.1 and
  0.4 mm, a slow decrease while the throat narrows, and a faster decrease once elements fail.
  After separation the force oscillates around zero by about 0.2 kN: the two halves vibrate.
  The work up to separation is about 13 J.
- **Failure**: it starts in the centre of the notch plane and runs outward to the notch
  surface. One complete layer of elements next to z = 10 mm fails
  (695 elements, 0.31 mm thick); nothing fails elsewhere.
- **Final state**: `f = ff = 0.25` in the failed layer, largest plastic strain about 0.89 at the
  notch surface, throat radius reduced from 2.5 to 1.85 mm.

Read single Gauss-point values with care. The fully integrated linear hexahedra are too stiff
against the nearly volume-preserving plastic flow, so the mean stress, and with it the
triaxiality and the void fraction, alternates between the Gauss points of an element. Up to a
displacement of about 0.65 mm this puts the largest single value of `volfrc` up to 1.2 mm away
from the notch plane; that position is not a physical result. The failed zone is one element
layer thick, so the softening part of the load curve and the work depend on the mesh. No mesh
study has been made, and the values above have not been compared with an experiment.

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
rate path, its inner Φ-corrector. The shipped config sets neither key and so uses the implicit
return map. To try the rate tangent:

```yaml
materials:
  - id: 0
    GTN:
      # ... q1/q2/fc/ff/nucleation params ...
      update_flag: rate_tangent   # 'implicit' (default, Aravas return map) | 'rate_tangent'
                                  #   (Peirce–Needleman θ-method)
      corrector: newton_sbar      # 'picard' (default) | 'newton_sbar'
```

- **`update_flag`** — `implicit` (default) is the Aravas backward-Euler return map, the only
  update quasi-static and implicit-dynamic runs admit; `rate_tangent` is the
  explicit-dynamic Peirce–Needleman forward-gradient path, admitted with
  `analysis_type: explicit_dynamic` only (validation refuses it on any other route).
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
    its Newton Jacobian is approximate.

### GPU Acceleration

```bash
TI_BACKEND=cuda uv run python run.py
```

### Output

Results are written to `results/gtn_bar/` every 3000 time steps (`output.frequency`) and at the
last step. The run takes about 276,000 steps, so that is 94 dumps and 1.2 GB; every 20 steps
would write about 185 GB. Lower `output.frequency` only together with `solver.time.total`.
Each dump is a folder `step_<number>` with a binary file per field:
- `displacement` — Nodal displacements
- `stress` — Cauchy stress tensor per Gauss point
- `peeq` — Equivalent plastic strain per Gauss point
- `volfrc` — GTN void volume fraction f (porosity) per Gauss point
- `triaxiality` — stress triaxiality σ_m / σ_eq of the Cauchy stress per Gauss
  point (σ_m = tr σ / 3, σ_eq = von Mises)

Convert the folder to ParaView files, then open the `.pvd` file in `results/gtn_bar/vtu/`:

```bash
uv run tifem-to-vtu results/gtn_bar
```

## Validation & Benchmarks

| Metric | Value | Notes |
|--------|----------|-------|
| Largest axial force | 13.9 kN | Whole bar, at 0.24 mm; the force oscillates by several percent |
| Start of coalescence | 0.39 ms, 0.78 mm | First Gauss points above `fc = 0.15`, on the axis |
| First failed Gauss points | about 0.45 ms, 0.9 mm | On the axis, next to the notch plane |
| Separation | about 0.72 ms, 1.43 mm | All 695 elements of one layer have failed |
| Final void fraction | 0.25 | `ff`, in the failed layer |
| Time steps | about 276,000 | 1.0 ms at a stable step of 3.62 ns (`cfl_factor: 0.8`) |
| Wall time | about 1.9 h | One GB10 GPU that was shared |

### Automated regression

A bounded, deterministic GP void/stress regression for this demo's GTN path
lives in
`apps/tifem/tests/regression/gtn/test_gtn_regression.py`
(`TestGTNDemo04VoidRegression`). It runs this exact `config.yaml` (material,
solver, GTN block) on a tiny in-memory HEX8 column at a fixed `dt`, drives it
past `nucleation_strain`, and pins a Δt-staged void-fraction baseline (≈1e-2
tolerance — the explicit-dynamics path floor) up to the `ff = 0.25` coalescence
cap.

The same test checks that points at the failure porosity are removed with the force ramp.

## Troubleshooting

### Simulation aborts with NaN in void fraction
- Check initial void fraction > 0 (0.001 ✓)
- Verify nucleation_strain not too small (<0.01 → premature nucleation)
- Check for mesh distortion (Jacobian determinant)

### Force drops too abruptly
- Element removal may be too early for the element size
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
