# Case 3: Notched Bar — Brittle Phase-Field Fracture

> **Retired from the current release.** This demo is not validated: mesh has no notch and the 1 % strain ramp does not nucleate a crack. `tools/run_all_demos.py` skips it unless `--include-retired` is passed; see `examples/retired_demos.toml`.

## Overview

This demo simulates a **single-edge notched bar under tension** using **phase-field fracture mechanics** (SPALL volumetric+ driving force). The simulation demonstrates crack nucleation at the notch tip and subsequent horizontal propagation across the bar.

### Physics

- **Geometry**: Single-edge notched tensile specimen (quasi-2D extrusion)
- **Loading**: Monotonic displacement-controlled tension applied to the top surface
- **Fracture Model**: the AT2 phase-field law of Miehe et al. (2010), `model: at2_miehe`
  (`alpha = d^2`, `omega = (1-d)^2`, `c_alpha = 2`), driven by the SPALL volumetric+ energy. The
  damage is solved with the bounded FISTA route (`solver_approach: damage_solver`, irreversibility
  as the lower bound), not with Miehe's history field
- **Crack Behavior**: Mode-I tensile crack nucleates at the notch tip and propagates horizontally
- **Load-Displacement Response**: Exhibits snap-back behavior typical of brittle fracture
- **Benchmark Reference**: Miehe, Welschinger & Hofacker (2010) — "Thermodynamically consistent phase-field models of fracture"

## Mesh Requirements

| Parameter | Value | Notes |
|-----------|-------|-------|
| **Dimensions** | 1 × 1 × 0.1 mm | Quasi-2D extrusion (thin through thickness) |
| **Element Type** | Hex8 (8-node linear hexahedron) | Structured or unstructured in x-y plane |
| **Notch Geometry** | Single-edge, mid-height | Extends from x=0 to x=0.5 mm |
| **Notch Position** | Center of bar | y=0.5 mm depth |
| **Refinement** | h ≤ ell/3 along crack path | ell=0.015e-3 mm (length scale parameter) |
| **Boundary Sets** | `bottom_face`, `top_face` | Node sets for BC application |
| **Format** | `.msh` (Gmsh) or `.inp` (Abaqus) | Via `meshio` loader |

The shipped `meshes/notched_bar.inp` (50 x 50 x 1 HEX8) is generated, not committed: `run.py` builds it on first use, or run `python tools/gen_all_meshes.py --only fem03_notched_bar` from the repository root (needs gmsh, the `mesh` extra).

### Example Mesh Specifications
- Global element size: ~0.05 mm
- Refined zone near crack path: h ≤ 0.005 mm
- Structured quad/hex grid recommended for stability

## Expected Results

### Measured (CPU f64, 200 steps, ~3 min)

The top face is pulled to u_y = 0.01 mm (1 % nominal strain; the config's
`end: 1.0e-5` is in metres, since BC values are SI and `scale_factor` scales the
mesh only). All 200 load steps converge, every phase-field solve converges, and
**no crack forms**: φ = 0 everywhere at t = 1, with mean σ_yy = 2.21 GPa (peak
4.17 GPa): the volumetric tensile drive at 1 % strain (~1.9 MJ/m³ on the
mean stress) stays below the onset threshold, and the mesh (`notched_bar.inp`,
shared with demos 13/16, 1 × 1 × 0.1 mm) has no notch. The nucleation,
propagation and snap-back below are the benchmark's intent, not what this
config produces.

### Benchmark intent (not reproduced)
- **Nucleation**: phase field φ increases to 1.0 at the notch tip
- **Propagation**: horizontal crack path from the notch tip toward the free surface
- **Load-displacement**: linear elastic rise, then a sharp force drop as the crack grows
- **Energy dissipation**: Gc = 2700.0 J/m² over the length scale ell = 15 μm

### Output Fields
- **displacement**: u_x, u_y, u_z (deformation)
- **stress**: σ_xx, σ_yy, σ_zz, σ_xy, etc. (Cauchy or P-K2 per formulation)
- **phase_field**: φ ∈ [0, 1] (damage indicator; φ=1 → fully fractured)

## Running the Demo

### Basic Execution
```bash
cd examples/fem/demos/03_notched_bar_pff
python run.py
```

### Custom Configuration
```bash
python run.py path/to/custom_config.yaml
```

### VTU Output
Results are written to `results/notched_pff/` every 5 time steps:
- `results/notched_pff/displacement_*.vtu`
- `results/notched_pff/stress_*.vtu`
- `results/notched_pff/phase_field_*.vtu`

View with ParaView or VisIt:
```bash
paraview results/notched_pff/
```

## Physics & Parameters

### Material Properties (Steel)
- Young's modulus: E = 210.0 GPa
- Poisson's ratio: ν = 0.3
- Density: ρ = 7800 kg/m³
- Bulk law: degraded St. Venant–Kirchhoff on the total-Lagrangian route,
  S = g(φ) C_el : E, with C_el the isotropic `Elastic` StressModel
  (μ = 80.77 GPa, K = 175.0 GPa). The config carries no `HyperElastic` block:
  the hyperelastic family (neo-Hookean, HGO, …) builds no phase-field coupling,
  and tifem refuses a `HyperElastic` material on a phase-field route.

### Phase-Field Parameters (Brittle Fracture)
- Law: AT2 (`model: at2_miehe`): no elastic threshold, damage grows from the first load step
- Fracture toughness: Gc = 2700.0 J/m²
- Length scale (regularization): ell = 0.015e-3 mm = 15 μm
- Damage constraint: κ = 1.0e-8 (residual stiffness)

### Time Integration
- Total simulation time: 1.0 (dimensionless or seconds per mesh scale)
- Time steps: 200 (adaptive via Newton–Krylov)
- Target step size: Δt = 0.005
- Newton tolerance: rtol = 1.0e-8
- Staggered coupling tolerance: 1.0e-6

## Troubleshooting

### Mesh Issues
- **"Notch not aligned"**: Verify mesh has sharp notch geometry and node sets at boundaries
- **Convergence failure**: Refine mesh around notch tip; reduce dt or increase Newton iterations

### Fracture Not Nucleating
- **Check load magnitude**: Ensure applied displacement reaches ~0.005 mm for notched geometry
- **Verify phase-field parameters**: Gc and ell must be physically consistent
- **Initial conditions**: φ(t=0)=0 everywhere (no pre-existing damage)

### Snap-Back Issues
- **Load control vs. displacement control**: This demo uses displacement control (stable for snap-back)
- **Solver divergence**: Increase `max_stagger` or reduce `stagger_tol`

## References

1. Miehe, C., Welschinger, F., & Hofacker, M. (2010).
   "Thermodynamically consistent phase-field models of fracture: variational principles and multi-field FE implementations."
   *International Journal for Numerical Methods in Engineering*, 83(10), 1273–1311.

2. Ambati, M., Gerasimov, T., & De Lorenzis, L. (2015).
   "Phase-field modeling of ductile fracture."
   *Computational Mechanics*, 54(5), 1029–1047.

3. Borden, M. J., Hughes, T. J. R., Landis, C. M., & Verhoosel, C. V. (2012).
   "A higher-order phase-field model for brittle fracture."
   *Journal of the Mechanics and Physics of Solids*, 60(5), 1006–1031.
