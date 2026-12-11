# Phase-Field Examples

This folder contains maintained `tipf` examples.

## Demo Slots

- `demos/01a_three_phase_liquid_layer_gb_2d/` - three-phase KKS liquid layer
  at a 2D grain boundary, plus a single-order-parameter Allen-Cahn reference
  (`config_binary_ac.yaml`) checked against the analytic tanh front.
- `demos/01b_three_phase_liquid_layer_gb_3d/` - 3D sibling of the 01a liquid
  layer case.
- `demos/02a_three_phase_grooving_dihedral_2d/` - 2D grooving / dihedral-angle
  smoke case.
- `demos/02b_three_phase_grooving_dihedral_3d/` - 3D grooving / dihedral-angle
  smoke case.
- `demos/03_three_phase_three_species_solidification_3d/` - scaffold slot for
  user-supplied 3D, three-species solidification physics.
- `demos/05_binary_allen_cahn_mixed_bc_3d/` - 3D binary Allen-Cahn example with
  a mixed Dirichlet/Neumann `phis` boundary (schema v2 field-keyed policies),
  relaxed to its symmetric steady front.
- `04_grain_structure_to_fft_elasticity/` - phase-field grain structure to FFT
  elasticity handoff workflow.

## Legacy Analysis

`legacy_analysis/` stores historical one-off analysis scripts and the archived
spreadsheet that were previously at this folder root. They are retained for
provenance, but they are not maintained demo entrypoints.
