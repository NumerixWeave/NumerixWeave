# tipf Package Manual

## Public Runtime Shape

`tipf` is assembled through `UnifiedSimManager(config, ...)`. The manager takes a
validated `SimConfig`, resolves `physics.model` through the model registry,
builds grid, boundary-condition, model, output, and strategy objects, then runs
the selected strategy.

The app owns problem assembly and phase-field workflow orchestration. Shared
pre/post-processing lives in `tiprpo`; constitutive and solver libraries remain
separate workspace members. The app does not import from `tifem` or `tifft`.

## Main Entry Points

| Symbol or command | Role |
|---|---|
| `tipf.Sim_managers.config.loader.load_sim_config(path)` | Load YAML/JSON and return `SimConfig`. |
| `tipf.Sim_managers.config.schema.SimConfig` | Root Pydantic model for canonical tiPF configs. |
| `tipf.Sim_managers.unified_manager.UnifiedSimManager` | Config-driven simulation manager. |
| `tipf.Models.registry.resolve(name)` | Resolve a registered model class lazily. |
| `tipf.Models.registry.capabilities_of(name)` | Read model arity/capability metadata without importing Taichi-heavy models. |
| `python -m tipf.debug ...` | Debug CLI for snapshots, invariants, stencils, comparisons, and profiling. |

## Config Flow

1. `ConfigLoader.load()` parses `.yaml`, `.yml`, or `.json`.
2. `SimConfig.model_validate()` validates all typed blocks.
3. `SimConfig._validate_physics_model_capabilities()` checks
   `materials.n_phases`, `materials.n_species`, and anisotropy against the
   selected model's registry capabilities, and `physics.initial_condition` /
   `physics.temperature` against the model's initial-state vocabulary
   (`ModelCapabilities.initial_conditions` / `.default_initial_condition` / `.isothermal`).
4. `UnifiedSimManager` resolves the model and strategy only after validation
   and forwards the resolved initial condition and temperature to the model
   through the legacy dict keys `Initialization_case` / `temperature`.

Every schema key has a consumer; `grid.stencil_scheme` accepts only `3`
because both registered models require a 3-point neighbor map.

## Current Boundaries

`multiphase_kks` declares exactly three phases and one species. The three-species
solidification demo keeps `physics_complete: false` so its runner fails before
schema validation until real physics values and model support exist.

`binary_allen_cahn` declares one order parameter and zero species. It is the
reference sibling model that proves the registry seam is not hard-coded to KKS.

`physics.anisotropy.kind: cubic` (experimental) runs `multiphase_kks` on 2-D grids with
`explicit_fd`, with one strength and one crystal angle for all phases. Different values per
phase are not offered: the law reads only the first phase of a pair, so the two phases of an
interface would see different energies.
