# Demo 02b — Three-phase grooving with anisotropic interface energies (3D, z-periodic)

## What this demo does

Same physics as demo 02a (CASE_5 initialisation, γ₁₂ = 3.0, γ₁₃ = γ₂₃ = 1.0)
but extruded into 3D with a periodic z axis.  The groove geometry is uniform
along z, so slices through the 3D result should match the 2D reference (02a)
up to the 3D averaging tolerance.

Purpose: verify that the anisotropic interface-energy coupling, antitrapping
correction, and mobility correction all work correctly in the 3D explicit-FD
code path.

## Upstream case

`examples/pf/legacy_analysis/cases/Case_18.yaml` — `Initialization_case: CASE_5` (`physics.initial_condition: CASE_5` in `config.yaml`), extruded to 3D.

All physics parameters identical to Case_18 / demo 02a.

## Running

```bash
TI_BACKEND=cpu uv run python run.py
```

## Expected runtime

- CPU (f64): ~90–120 s for 20 000 steps on a 250×100×16 grid (marked `slow`).
- CUDA, or Metal (experimental, f32): ~20–30 s.

## Expected qualitative result

Same groove geometry as 02a, uniform along z.  The handoff NPZ `phis` array
will have shape `(250, 100, 16, 3)`.  The z-mean of the `phis` slice should
match the 02a result within a 3D averaging tolerance (rtol ~ 1e-3 for the
phase-field order parameter).
