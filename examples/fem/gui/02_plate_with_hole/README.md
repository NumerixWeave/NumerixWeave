# Example 02: Plate with Circular Hole

## Overview

This example analyzes stress concentration around a circular hole in a rectangular plate.
It introduces the concept of stress concentration factors and mesh refinement.

## Learning Objectives

After completing this example, you will:

1. Understand stress concentration phenomena
2. Use refined mesh near stress concentrations
3. Compare FEM results with analytical solutions
4. Perform basic mesh convergence studies

## Problem Description

A rectangular plate with a central circular hole under uniaxial tension:

```
                          ↑ ↑ ↑ ↑ σ = 100 MPa
        ┌─────────────────────────────────────┐
        │                                     │
        │              ┌─────┐                │
        │              │     │                │
   Fixed│              │  o  │                │
        │              │     │                │
        │              └─────┘                │
        │                                     │
        └─────────────────────────────────────┘
                          ↓ ↓ ↓ ↓

              W = 100 mm, H = 50 mm, R = 10 mm
```

### Geometry

- Width (W): 100 mm
- Height (H): 50 mm
- Hole radius (R): 10 mm
- Thickness: 1 mm (2D plane stress)

### Material: Steel

- Young's Modulus (E): 210 GPa
- Poisson's Ratio (ν): 0.3

### Boundary Conditions

- Left edge: Fixed (u = v = 0)
- Right edge: Traction (σ = 100 MPa in x-direction)

## Analytical Background

### Stress Concentration Factor

For an infinite plate with a hole under uniaxial tension, the stress concentration factor is:

**K_t = 3.0**

This means the maximum stress at the hole edge is approximately 3 times the applied stress.

For a finite plate, K_t depends on the ratio R/W:
- R/W = 0.1 → K_t ≈ 2.7
- R/W = 0.2 → K_t ≈ 2.5
- R/W = 0.5 → K_t ≈ 2.1

### Expected Maximum Stress

σ_max = K_t × σ_applied ≈ 2.7 × 100 MPa ≈ **270 MPa**

Location: At the hole edge, on the horizontal centerline (θ = 90°)

## Step-by-Step Instructions

### 1. Create New Project

1. File → New Project
2. Name: "Plate with Hole"

### 2. Generate Mesh

1. Right-click "Mesh" → Generate from Template → Plate with Hole
2. Enter parameters:
   - Width: 100
   - Height: 50
   - Hole radius: 10
   - Mesh size: 2 (refine near hole)
   - Element type: tri6 (quadratic triangles)
   - Dimension: 2
3. Click Generate

### 3. Add Material

1. Right-click "Materials" → Add Material → Linear Elastic
2. Enter:
   - Name: Steel
   - Young's Modulus: 210 GPa
   - Poisson's Ratio: 0.3

### 4. Apply Boundary Conditions

**Fixed BC:**
1. Add BC → Fixed on "left" set
2. DOFs: x, y

**Traction BC:**
1. Add BC → Traction on "right" set
2. Traction: [100 MPa, 0, 0]

### 5. Generate and Run

1. Generate Script (Ctrl+G)
2. Run Simulation (F5)
3. View results in ParaView

## Expected Results

### Stress Distribution

| Location | σ_xx (MPa) | σ_yy (MPa) |
|----------|------------|------------|
| Far field | 100 | 0 |
| Hole edge (θ=0°) | -100 | 0 |
| Hole edge (θ=90°) | 270-300 | 0 |

### Stress Contour Pattern

The stress field should show:
- Uniform tension far from hole
- Stress concentration at hole edge (top/bottom)
- Compressive stress at hole edge (left/right)
- Symmetric about centerline

## Mesh Convergence Study

Perform a convergence study by varying mesh size:

| Mesh Size | Elements | σ_max (MPa) | K_t |
|-----------|----------|-------------|-----|
| 5 mm | ~200 | ~250 | 2.5 |
| 2 mm | ~1000 | ~270 | 2.7 |
| 1 mm | ~4000 | ~280 | 2.8 |
| 0.5 mm | ~15000 | ~285 | 2.85 |

The stress should converge as mesh is refined.

## Discussion Questions

1. Why is the maximum stress at θ=90° and not θ=0°?
2. How does the stress concentration factor change with hole size?
3. Why do quadratic elements (tri6) give better results than linear (tri3)?
4. What happens near the corners of the plate?
5. How would a different material (e.g., Aluminum) affect the stress concentration?

## Common Errors

- **Mesh too coarse near hole**: Refine mesh near stress concentration
- **Wrong boundary conditions**: Ensure symmetry or proper constraints
- **Singular stress at hole edge**: Normal for linear elasticity

## Verification Checklist

- [ ] Maximum stress ≈ 270-300 MPa (K_t ≈ 2.7-3.0)
- [ ] Far-field stress = 100 MPa
- [ ] Symmetric stress distribution
- [ ] Smooth stress contours

## Files

- `plate_with_hole.tifem` - Project file
- `expected_results.md` - Detailed analytical solution

## Next Steps

1. Study the effect of hole size on K_t
2. Add a second hole and observe interaction
3. Try different element types
4. Move to Example 03: Cantilever Beam
