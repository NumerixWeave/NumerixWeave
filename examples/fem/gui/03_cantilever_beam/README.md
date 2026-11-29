# Example 03: Cantilever Beam

## Overview

This classic example analyzes a cantilever beam under end loading.
It allows comparison with Euler-Bernoulli beam theory and demonstrates mesh convergence.

## Learning Objectives

After completing this example, you will:

1. Understand beam deflection mechanics
2. Apply distributed and point loads
3. Compare FEM results with Euler-Bernoulli theory
4. Perform mesh convergence studies

## Problem Description

A cantilever beam fixed at one end with a point load at the free end:

```
        ████████████████████████████████
        █                              ┃
   Fixed█       Cantilever Beam        ┃→ P = 1000 N
        █                              ┃
        ████████████████████████████████
             L = 200 mm
```

### Geometry

- Length (L): 200 mm
- Height (H): 20 mm
- Width (W): 10 mm
- Rectangular cross-section

### Material: Steel

- Young's Modulus (E): 210 GPa
- Poisson's Ratio (ν): 0.3

### Boundary Conditions

- Left end: Fixed (clamped)
- Right end: Point force P = 1000 N downward

## Analytical Solution (Euler-Bernoulli)

### Second Moment of Area

I = (W × H³) / 12 = (10 × 20³) / 12 = 6666.67 mm⁴

### Maximum Deflection (at free end)

δ_max = PL³ / (3EI)

δ_max = (1000 × 200³) / (3 × 210000 × 6666.67)
δ_max = 8 × 10⁹ / (4.2 × 10⁹)
δ_max ≈ **1.90 mm**

### Maximum Stress (at fixed end)

σ_max = (P × L × H/2) / I = M × c / I

σ_max = (1000 × 200 × 10) / 6666.67
σ_max ≈ **300 MPa**

### Deflection Curve

y(x) = (P / 6EI) × (3Lx² - x³)

## Step-by-Step Instructions

### 1. Create New Project

1. File → New Project
2. Name: "Cantilever Beam"

### 2. Generate Mesh

1. Right-click "Mesh" → Generate from Template → Simple Beam
2. Parameters:
   - Length: 200
   - Height: 20
   - Width: 10
   - Mesh size: 5
   - Element type: hex8
3. Generate

### 3. Add Material

1. Add Material → Linear Elastic
2. Name: Steel
3. E: 210 GPa, ν: 0.3

### 4. Apply Boundary Conditions

**Fixed BC:**
1. Add BC → Fixed on "left"
2. All DOFs constrained

**Force BC:**
1. Add BC → Force on "right" nodes
2. Force: [0, -1000 N, 0]

### 5. Run and Analyze

1. Generate Script
2. Run Simulation
3. Check deflection at free end
4. Compare with analytical solution

## Expected Results

### Deflection

| Location | FEM (mm) | Analytical (mm) | Error |
|----------|----------|-----------------|-------|
| Free end | ~1.85-1.95 | 1.90 | <5% |
| L/2 | ~0.95 | 0.95 | <5% |

### Stress

| Location | σ_xx (MPa) | Analytical (MPa) |
|----------|------------|------------------|
| Fixed end, top | -300 | -300 |
| Fixed end, bottom | +300 | +300 |
| Free end | ~0 | 0 |

### Displacement Profile

The deflection should follow a cubic curve along the beam length.

## Mesh Convergence Study

| Elements (length) | δ_max (mm) | % Error |
|-------------------|------------|---------|
| 4 (hex8) | 1.78 | 6.3% |
| 10 (hex8) | 1.87 | 1.6% |
| 20 (hex8) | 1.89 | 0.5% |
| 10 (hex20) | 1.90 | <0.1% |

## Discussion Questions

1. Why does Euler-Bernoulli theory give a different result than 3D FEM?
2. How does shear deformation affect the results?
3. What's the effect of element order (hex8 vs hex20)?
4. How would results change with a distributed load instead of point load?
5. What happens if we use plane stress (2D) instead of 3D?

## Variations to Try

### Distributed Load

Replace point force with distributed load:
- q = 50 N/mm along length
- δ_max = qL⁴/(8EI) ≈ 1.43 mm

### Different Materials

| Material | E (GPa) | δ_max (mm) |
|----------|---------|------------|
| Steel | 210 | 1.90 |
| Aluminum | 70 | 5.71 |
| Titanium | 115 | 3.48 |

### Aspect Ratio Study

| L/H Ratio | δ_max (mm) | Shear Effect |
|-----------|------------|--------------|
| 10 (L=200, H=20) | 1.90 | Small |
| 5 (L=100, H=20) | 0.24 | Noticeable |
| 2.5 (L=50, H=20) | 0.03 | Significant |

## Files

- `cantilever_beam.tifem` - Project file
- `expected_results.md` - Detailed calculations

## Common Issues

- **Incorrect deflection**: Check boundary conditions and load direction
- **Stress singularity at fixed end**: Normal behavior, refine mesh locally
- **Shear locking**: Use higher-order elements or reduced integration

## Next Steps

1. Study the effect of beam aspect ratio
2. Compare 2D and 3D solutions
3. Try different element formulations
4. Move to more advanced examples
