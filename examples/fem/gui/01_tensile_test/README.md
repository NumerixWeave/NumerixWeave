# Example 01: Simple Tensile Test

## Overview

This example demonstrates a simple tensile test simulation on a rectangular beam.
It's designed as an introductory exercise for students learning finite element analysis.

## Learning Objectives

After completing this example, you will:

1. Understand how to create a new TiFEM GUI project
2. Generate a simple beam mesh using templates
3. Assign a linear elastic material
4. Apply fixed and displacement boundary conditions
5. Generate and understand the simulation script

## Problem Description

A rectangular steel beam is pulled in tension:

```
        Fixed (left)                    Displacement (right)
             │                                   │
             │    ┌─────────────────────────┐    │
             ▼    │                         │    ▼
             ━━━━━│       Steel Beam        │━━━━━→ u = 0.1 mm
                  │     L=100, H=10, W=10   │
                  └─────────────────────────┘
                            x→
```

### Geometry

- Length (L): 100 mm
- Height (H): 10 mm
- Width (W): 10 mm (3D) or 0 (2D plane stress)

### Material: Steel

- Young's Modulus (E): 210 GPa
- Poisson's Ratio (ν): 0.3

### Boundary Conditions

- Left face: Fixed (u = 0)
- Right face: Prescribed displacement (u_x = 0.1 mm)

## Step-by-Step Instructions

### 1. Create New Project

1. Open TiFEM GUI
2. File → New Project
3. Name: "Tensile Test"
4. Click Create

### 2. Generate Mesh

1. Right-click "Mesh" in Model Tree
2. Select "Generate from Template → Simple Beam"
3. Enter parameters:
   - Length: 100
   - Height: 10
   - Width: 10 (or 0 for 2D)
   - Mesh size: 5
   - Element type: hex8
4. Click Generate

### 3. Add Material

1. Right-click "Materials"
2. Select "Add Material → Linear Elastic"
3. Enter:
   - Name: Steel
   - Young's Modulus: 210 GPa
   - Poisson's Ratio: 0.3
4. Click Add

### 4. Apply Boundary Conditions

**Fixed BC:**
1. Right-click "Boundary Conditions"
2. Add BC → Fixed
3. Select set: "left"
4. DOFs: x, y, z
5. Click Add

**Displacement BC:**
1. Right-click "Boundary Conditions"
2. Add BC → Displacement
3. Select set: "right"
4. Displacement: [0.1 mm, 0, 0]
5. Click Add

### 5. Generate Script

1. Click Simulation → Generate Script (Ctrl+G)
2. Review the generated Python code
3. Save to a file

### 6. Run Simulation

1. Click Simulation → Run (F5)
2. Monitor progress in Console
3. View results when complete

## Expected Results

### Analytical Solution

For uniaxial tension:

- **Strain**: ε = ΔL / L = 0.1 / 100 = 0.001 (0.1%)
- **Stress**: σ = E × ε = 210 GPa × 0.001 = 210 MPa
- **Reaction Force**: F = σ × A = 210 MPa × (10 × 10) mm² = 21 kN

### FEM Results

Your simulation should produce:

| Quantity | Expected | Units |
|----------|----------|-------|
| Max displacement | 0.1 | mm |
| Axial stress (σ_xx) | ~210 | MPa |
| Reaction force | ~21 | kN |

### Verification

1. Check that displacement at right face = 0.1 mm
2. Check that stress is approximately uniform
3. Compare reaction force with analytical solution

## Discussion Questions

1. What happens if you refine the mesh? Does the stress change significantly?
2. Why is the stress not exactly uniform across the beam?
3. What effect does Poisson's ratio have on the transverse strain?
4. How would results differ with different element types (hex8 vs hex20)?

## Common Errors

- **Mesh too coarse**: Increase mesh refinement for better accuracy
- **Wrong units**: Ensure material properties are in consistent units
- **Missing BC**: Both fixed and load BCs are required

## Files

- `tensile_test.tifem` - Project file (load in TiFEM GUI)
- `expected_results.md` - Detailed expected results

## Next Steps

After completing this example, try:

1. Changing the material to Aluminum (E=70 GPa)
2. Applying a traction instead of displacement
3. Moving to Example 02: Plate with Hole
