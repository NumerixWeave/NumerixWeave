# Demo 02: Plate with Hole — Elastic Stress Concentration

## What it demonstrates

- Quasi-static mechanics with Newton-Krylov solver
- HyperElastic (NeoHookean) constitutive model
- Symmetry boundary conditions
- Prescribed displacement loading
- VTU output for ParaView visualization

## Physics

A rectangular plate with a central circular hole is loaded in uniaxial
tension.  Due to double symmetry, only a quarter of the plate is modeled.
The analytical stress concentration factor at the hole edge is Kt ≈ 3.0
(Kirsch, 1898).

## Mesh requirements

| Property        | Value                                    |
|-----------------|------------------------------------------|
| Element type    | HEX8                                     |
| Geometry        | Quarter-symmetry plate with hole         |
| Dimensions      | 50 × 100 × 2.5 mm (quarter of 100×200×5)|
| Hole radius     | 10 mm                                    |
| Refinement      | Around hole edge (≥ 4 elements across radius) |
| Node sets       | `sym_x` (x=0 face), `sym_y` (y=0 face), `load_face` (y=100mm face) |
| Format          | `.msh` (Gmsh) or `.inp` (Abaqus)         |

## Expected results

- Stress contours show σ_yy concentration at hole edge
- Peak σ_yy / applied σ ≈ 3.0 (within 5% for adequate mesh)
- Smooth, symmetric stress distribution

## Running

```bash
python run.py
```
