# Demo 03 — Three-phase three-species solidification, 3D (scaffold)

> **Status: SCAFFOLD — physics not yet supplied.**
> Running `run.py` as-is raises `NotImplementedError`.
> See "What to fill in" below to unlock the simulation.

## What this demo represents

A 3D solidification simulation of a three-phase, three-species alloy on a
120×120×120 nm periodic domain.  This is a toy problem; the user specifies
the alloy chemistry by filling in the material parameters in `config.yaml`.

Intended physics:
- Three phases: two solid phases (e.g. α and β) and one liquid.
- Three species: solvent + two solute elements.
- KKS free-energy coupling with per-species diffusion and linearised
  liquidus/solidus slopes.
- Fully periodic domain (all six faces).

## Why this slot exists before the physics are supplied

The scaffold verifies that the following code path is correctly plumbed
**before** committing to a specific alloy system:

1. `SimConfig` validates a 3D, 3-phase, 3-species configuration.
2. `UnifiedSimManager` constructs the 3D grid, BC neighbor map, and
   constitutive model without error.
3. `ExplicitFDStrategy.step()` runs at least one time step on a 3D
   periodic domain.
4. The two-channel output (VTI viz + label/continuous handoff NPZ) lands
   correctly for a 120³ grid.

This is a "plumbing works" gate, not a "physics is correct" gate.

## What to fill in

Open `config.yaml` and replace all `# TODO` values:

- [ ] `materials.molar_volume` — molar volume for your alloy [m³/mol].
- [ ] `materials.solvent_melting_temp` — melting temperature of the solvent [K].
- [ ] `materials.interactions["12"].interface_energy` — γ₁₂ [J/m² in non-dim units].
- [ ] `materials.interactions["12"].mobility` — M₁₂ [m⁴/(J·s)].
- [ ] `materials.interactions["12"].antitrapping_correction` — `true` if solid-liquid.
- [ ] `materials.interactions["12"].mobility_correction` — `true` if solid-liquid.
- [ ] Repeat for pairs `"13"` and `"23"`.
- [ ] `materials.phase_species["X_Y"].diffusion` — Dₓᵧ for each phase-species pair.
- [ ] `materials.phase_species["X_Y"].slope` — linearised liquidus slope for each pair.
- [ ] `time.dt` — explicit-FD stability limit for your parameters.
- [ ] `time.n_steps` — number of steps for the desired physical time.
- [ ] `grid.n_cells_interface` — interface resolution (typically 10–20 voxels).
- [ ] `physics.initial_condition` — pick a KKS `CASE_*` initial condition once a
      registered model supports the three-species arity.
- [ ] Set `physics_complete: true` at the top of `config.yaml` to run `run.py`; a missing key keeps
      the guard closed. The key is not part of the schema: `run.py` removes it before validation.
      To validate or submit the document without `run.py`, delete the line instead.

## Expected output (to be filled in after the first run)

_User fills in after running the demo successfully._

## Running (once physics is supplied)

```bash
TI_BACKEND=cpu uv run python run.py
```

## Demo runner behavior

`tools/run_all_demos.py` includes this slot in the PF sweep, but the default
configuration is intentionally a scaffold. Until `physics_complete: true` is
set with real material parameters, the runner expects the immediate
`NotImplementedError` guard and treats that as the scaffold smoke result.

## Expected runtime

- Depends heavily on `n_steps` and alloy parameters. At 5 000 steps on
  120³ voxels, expect ~10–30 min on CPU (f64); much less on GPU.
