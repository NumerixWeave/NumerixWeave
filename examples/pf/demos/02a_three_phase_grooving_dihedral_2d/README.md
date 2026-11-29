# Demo 02a — Three-phase grooving with anisotropic interface energies (2D)

## What this demo does

Simulates three-phase groove formation using the KKS phase-field model with
anisotropic interface energies:

- γ₁₂ = 3.0 — solid-solid grain boundary (energetically costly)
- γ₁₃ = γ₂₃ = 1.0 — solid-liquid interfaces

The high solid-solid energy drives the liquid phase (φ₃) to wet the grain
boundary and form a groove at the triple junction.  The equilibrium geometry
is governed by Young's equation:

```
cos(θ/2) = γ₁₂ / (2 γ₁₃) = 3.0 / 2.0 = 1.5
```

Because cos(θ/2) = 1.5 > 1, the grain boundary is fully wetted by the liquid
film (θ → 0 in the sharp-interface limit).  The phase-field equilibrium
provides a reference dihedral angle for regression testing (the diffuse
interface broadens the apparent angle; see the `tipf.debug` tools).

## Upstream case

`examples/pf/legacy_analysis/cases/Case_18.yaml` — `Initialization_case: CASE_5` (`physics.initial_condition: CASE_5` in `config.yaml`; before the knob existed the manager hard-coded `CASE_2` for every demo, so this demo now runs the case its provenance names).

Physics parameters identical to Case_18.  Domain shrunk to 250×100 nm
(legacy: 1000×100 nm); steps reduced to 20 000 (legacy: 10⁹).

## Running

```bash
TI_BACKEND=cpu uv run python run.py
```

## Expected runtime

- CPU (f64): ~30–60 s for 20 000 steps on a 250×100 grid (marked `slow`).
- CUDA, or Metal (experimental, f32): ~10 s.

## Expected qualitative result

The `phis` array in the handoff NPZ will show a symmetric groove centred on
the domain, with φ₃ ≈ 1 in the grain-boundary channel widening toward the
surface.  Because γ₁₂ > 2 γ₁₃, the liquid film spans the full grain
boundary rather than forming a discrete pocket.
