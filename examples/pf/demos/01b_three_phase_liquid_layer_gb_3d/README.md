# Demo 01b — Three-phase liquid layer at grain boundary (3D, z-periodic)

## What this demo does

Same physics as demo 01a (CASE_2 initialisation, equal interface energies
γ_ij = 1.0, antitrapping on solid-liquid pairs) but extruded into three
dimensions.  The z axis uses periodic boundary conditions to verify the 3D
explicit-FD code path without introducing spurious z-face artefacts.

The grain boundary liquid film is invariant along z, so the 3D result should
match the 2D result slice-by-slice up to any z-periodic discretisation error.

## Upstream case

`examples/pf/legacy_analysis/cases/Case_1.yaml` — `Initialization_case: CASE_2` (`physics.initial_condition: CASE_2` in `config.yaml`), extruded to 3D.

All physics parameters identical to Case_1 / demo 01a.

## Running

```bash
TI_BACKEND=cpu uv run python run.py
```

## Expected runtime

- CPU (f64): ~60–90 s for 5 000 steps on a 60×30×16 grid.
- CUDA, or Metal (experimental, f32): < 30 s.

## Expected qualitative result

Same as 01a: a thin band of φ₃ ≈ 1 running through the centre of the domain
in the x–y plane, uniform along z.  The handoff NPZ files will have shape
`(60, 30, 16, 3)` for `phis`.
