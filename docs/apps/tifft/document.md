# tifft Package Manual

Reference manual of the `tifft` package (`apps/tifft/src/tifft`): its
configuration surface, the unified manager, strategies, operators and outputs.

## 1. Overview

`tifft` is the FFT-Galerkin micromechanics and homogenization application
package in NumerixWeave. The active YAML-driven runtime is
`tifft.Sim_managers.unified_manager.UnifiedSimManager`, which accepts a
`SimConfig`, builds FFT grid and microstructure components, wires constitutive
materials and iterative solvers from workspace libraries, runs a macro-control
strategy, and writes structured output.

Current dependency boundaries:

- Constitutive models come from `ticonstit`.
- Linear/nonlinear/damage solvers come from `tisolvers`.
- Microstructure schema and post-processing support come from `tiprpo`.
- `tifft` must not import from `tifem`; duplicated config types document their
  provenance in source comments.

## 2. Entry Points and Workflows

### Unified manager

```python
from tifft.Sim_managers.config import ConfigLoader
from tifft.Sim_managers.unified_manager import UnifiedSimManager

config = ConfigLoader.load("case.yaml")
manager = UnifiedSimManager(config=config)
results = manager.run()
```

`run()` returns a list of `StepResult` objects, writes `manifest.json` through
the output manager, and calls `output_manager.finalize()` when available. For
`output.format: vti`, finalization converts per-step chunks into VTI/PVD output.

### Override-callable workflow

`UnifiedSimManager` accepts eleven optional override callables:
`loading_fn`, `mech_step`, `mech_reequilibrate`, `pff_operator_builder`,
`pff_rhs_builder`, `pff_state_provider`, `pff_lipschitz_provider`,
`field_provider`, `begin_load_step_fn`, `rollback_load_step_fn`, and
`commit_load_step_fn`. Source contract: if any one of them is supplied,
`SimDataBridge` construction is skipped entirely and the caller owns the hooks.
With `damage.enabled=true` a partial set raises `ValueError`; see
[workflows/providers.md](workflows/providers.md) for the mandatory set.

### Examples and consumers

The demos under `examples/fft/demos/` call `UnifiedSimManager`, and the tests
cover smoke runs, VTI round-trips, macro-strain stagger loops, damage dispatch,
bridge wiring, and factory contracts.

### Initial damage patterns

`physics.damage.initial_damage` accepts a list of `type: voxel` or
`type: pattern` entries. Pattern names on
`InitialDamagePatternConfig.pattern` are `penny`, `cylinder_conic`,
`curved_band`, `sphere`, `ellipsoid`, and `superellipsoid`. The last
three are axis-aligned pore seeds dispatched to
`PF_PatternSeeder.run_sphere` / `run_ellipsoid` / `run_superellipsoid`
(κ-floored damaged solids; the phase map is untouched). Pore YAML should
set `profile: exp`. That profile decays slowly: the seeder's local FFT
window needs about `14*ell0` of clearance *beyond the pore surface*
(schema default `grid_size: [64,64,64]` is usually too small; the
recipe below uses 128³ at `spacing = ell0/3`). AT2 far-tail
admissibility also depends on material (`Y0 = ft²/(2 E0)`) and
exponent — not on exponent alone. See tiprpo
`docs/libs/tiprpo/damage_seeding/DOCS.md` §2.6 Pore distance fields.

```yaml
- type: pattern
  pattern: sphere
  family: at2
  center: [1.0, 1.0, 0.5]
  radius: 0.12
  profile: exp
  ell0: 0.125
  Gf: 4.7
  ft: 3.0e5          # Y0 = ft^2 / (2 E0); demo-01 ft/E0 clamps the exp tail
  E0: 30.0e9
  grid_size: [128, 128, 128]
  spacing: 0.0417    # ell0 / 3
```

## 3. Architecture and Dataflow

```mermaid
flowchart TD
  YAML["YAML / SimConfig"] --> Config["ConfigLoader / schema"]
  Config --> Manager["UnifiedSimManager"]
  Manager --> Grid["GridFactory"]
  Manager --> Material["MaterialFactory -> ticonstit"]
  Manager --> Micro["MicrostructureFactory -> tiprpo schema"]
  Manager --> FFT["FFTBackendFactory"]
  Manager --> GOps["OperatorFactory / GOps"]
  Manager --> Solver["SolverFactory -> tisolvers"]
  Manager --> Output["OutputFactory"]
  Manager --> Bridge["SimDataBridge or override hooks"]
  Bridge --> Strategy["MacroStrainStrategy"]
  Solver --> Strategy
  FFT --> Strategy
  GOps --> Strategy
  Strategy --> Results["StepResult list"]
  Results --> Manifest["manifest.json"]
  Output --> VTI["VTI/PVD or NPZ artifacts"]
```

`UnifiedSimManager.__init__` performs this source-visible sequence:

1. Store `SimConfig` and derive Taichi dtype from `optimization.ti_type`.
2. Build grid metadata.
3. Build materials from config via `MaterialFactory.create`.
4. Build microstructure phase array.
5. Build FFT backend wrapper.
6. Build Green-operator object.
7. Build output manager.
8. Build mechanical solver and optional damage solver.
9. Build `SimDataBridge` unless override callables are supplied.
10. Assert precision invariant.
11. Use `SolveStrategyOrchestrator.build` for dispatch.
12. Wire `MacroStrainStrategy` with bridge or caller-supplied hooks.

## 4. Module Inventory

The package has 127 Python source files.

| Area | Files | Current role |
|---|---:|---|
| `Math` | 8 | Tensor operations, Taichi FFT reference, PyTorch FFT backend, RFFT experiments/tests. |
| `Operators` | 9 | Frequency vectors and Green-operator kernels. |
| `Sim_managers` | 66 | Config schema, factories, strategies, unified manager, precision checks, bridge wiring. |
| `SimManager` | 3 | Older simulation data/manager stack used through bridge paths. |
| `IOPost` | 7 | Output, post-processing, weave conversion/generation helpers. |
| `PreCond` | 4 | Homogenized preconditioner helpers. |
| `capabilities` | 8 | `nw-capabilities` provider: manifest, generated schema, authoring profile, catalogs, operations, runs. |
| `domains` | 21 | Material/voxel domain grouping, composite boxels, and DOF maps. |
| `Utils` | 3 | Elastic constant conversions and Green-operator utilities. |
| package root | 1 | Package metadata and top-level module exports. |

## 5. Contracts and Public API

### Configuration

Root schema: `tifft.Sim_managers.config.schema.SimConfig`.

Important nested models include `GridConfig`, `LoadingConfig`,
`FFTSolverConfig`, `MechanicalSolverConfig`, `DamageSolverConfig`,
`PhysicsConfig`, `MaterialConfig`, `OutputConfig`, `RestartConfig`,
`OptimizationConfig`, and `DebugConfig`.

Source-visible constraints include:

- `FFTSolverConfig.backend` accepts `auto`, `pytorch`, `cufft`, and `taichi_f64`.
- `PhiSolverConfig.type` accepts `cg`, `fista`, `pdas_cg`, `pdas_vi`,
  `hybrid`, or `lbfgs_b`; the default is `pdas_cg`.
- `DamageSolverConfig.type` is `staggered_iteration`. A phase-field solve that stops without
  meeting its own tolerance fails its stagger pass: under the default
  `on_stagger_failure: raise` the load step is rolled back and the run stops; `accept_last`
  keeps the iterate and records `phase_solve_failures`
  ([config reference](api/config-reference.md#solverdamageon_stagger_failure-a-failed-stagger-pass)).
- `OutputConfig.format` is `vtu | npz | vti | fastdump`, defaulting to `vti`.
  `vtu` is accepted by the schema but rejected at write time (`OutputFactory`
  treats it as FEM-side only). `fastdump` streams raw per-field binaries
  through `tiprpo.post.fast_dump.VoxelFieldDumper`.
- `MechanicalSolverConfig` carries the composite-boxel Jacobian policy and the
  Newton-Krylov knobs; `PFModelParams` carries the crack drive and degradation
  split. Both are enumerated in [api/config-reference.md](api/config-reference.md).
- `MicrostructureConfig` is a direct re-export of
  `tiprpo.pre.microstructure.schema.MicrostructureConfig`.

### Manager

| Symbol | Signature | Contract |
|---|---|---|
| `UnifiedSimManager.__init__` | `(config, *, loading_fn=None, mech_step=None, mech_reequilibrate=None, pff_operator_builder=None, pff_rhs_builder=None, pff_state_provider=None, pff_lipschitz_provider=None, field_provider=None, begin_load_step_fn=None, rollback_load_step_fn=None, commit_load_step_fn=None, config_dir=None)` | Wire factories, bridge or overrides, solvers, output, precision invariant, and strategy. |
| `UnifiedSimManager.run` | `() -> list[StepResult]` | Execute strategy, write manifest, finalize output. |
| `_has_override_callables` | keyword-only hooks | Returns true if any override hook is supplied. |
| `_evaluate_time_varying` | `(value, t)` | Evaluates every `TimeVaryingValue` type (`ramp`, `cosine_ramp`, `cyclic`, `tabular`) through `value.evaluate(t)`. |

### FFT backend

`FFTBackendFactory.build(cfg, dims, ti_type="f64")` returns an `FFTBackend`
wrapper with `forward(real, imag)` and `backward(real, imag)`. The manager defaults to cuFFT for qualified FP64 CUDA field routes and PyTorch elsewhere. Direct factory calls without a route use PyTorch. Select `taichi_f64` for the reference path.

## 6. Class and Function Reference

| Symbol | Kind | Responsibility |
|---|---|---|
| `UnifiedSimManager` | manager | User-facing YAML/config runtime entry point. |
| `ConfigLoader`, `load_config` | config | YAML-to-`SimConfig` loading. |
| `GridFactory`, `MaterialFactory`, `MicrostructureFactory`, `FFTBackendFactory`, `OperatorFactory`, `SolverFactory`, `OutputFactory` | factories | Build runtime components from typed config. |
| `FFTBackend`, `FFT3D_PyTorch`, `FFT3D` | FFT | Uniform interface for PyTorch, direct cuFFT, and the Taichi reference FFT. |
| `GOps`, `Frequencies` | operators | Frequency vectors and Green-operator application. |
| `MacroStrainStrategy` | strategy | Active implemented macro-control strategy. |
| `MacroStressStrategy`, `MacroDisplacementStrategy`, `MacroMixedStrategy` | strategies | Stub/routing strategy classes; unsupported modes raise through orchestrator paths as source states. |
| `PFFSubSolver` | sub-solver | Phase-field damage sub-solver wiring. |
| `SimDataBridge` | wiring | Bridges older `SimManager` stack to the unified strategy callables. |
| `MaterialDomainManager` | domains | Voxel/material domain grouping and PFF/plastic DOF maps. |
| `Output` / `TifftOutputManager` | output | Structured output and finalization. |

Tensor utilities include `tifft.Math.Tensor_Ops.*`,
`tifft.Math.Tensor_Func_Ops.*`, and `tifft.Utils.Econst` conversions.

## 7. Algorithm Boxes

### Unified manager wiring

```text
Input: SimConfig and optional override hooks.
1. Build grid, materials, microstructure, FFT backend, Green operator, output.
2. Build mechanical solver and optional phase-field damage solver.
3. If no override hooks are supplied, build SimDataBridge.
4. Assert optimization dtype, SimData dtype, and FFT backend precision invariant.
5. Ask SolveStrategyOrchestrator for routing.
6. Wire MacroStrainStrategy with loading/mechanics/damage/output callables.
7. run(): iterate strategy, collect StepResult, write manifest, finalize output.
```

### Time-varying loading

```text
Input: LoadingComponentEntry and time t.
1. If value is a float, return it.
2. If value is a TimeVaryingValue, return value.evaluate(t): ramp, cosine_ramp,
   cyclic and tabular are all evaluated by tiprpo.pre.loading.evaluate_time_varying,
   the evaluator tifem also uses.
3. A loading_fn override, when supplied, replaces this evaluation.
```

The keys of each type are in the
[configuration reference](api/config-reference.md) (`loading.components[].value`).

Detailed FFT-Galerkin residual/update derivations are not restated here unless
the equations are explicit in the source.

## 8. Examples

Minimal manager example:

```python
from tifft.Sim_managers.config import ConfigLoader
from tifft.Sim_managers.unified_manager import UnifiedSimManager

cfg = ConfigLoader.load("examples/fft/demos/01_elastic_pff_random_spheres/config.yaml")
manager = UnifiedSimManager(config=cfg)
results = manager.run()
```

Example entry points:

- `examples/fft/demos/01_elastic_pff_random_spheres/run.py`
- `examples/fft/demos/02_constrained_damage/run.py`

## 9. Glossary and Conventions

| Term | Code identifiers | Meaning |
|---|---|---|
| Grid | `GridConfig`, `grid.dims` | Structured FFT grid dimensions and spacing. |
| Microstructure | `MicrostructureConfig`, phase array | Voxel phase assignment. |
| FFT backend | `FFTBackend.backend_name` | `pytorch`, `cufft`, or the `taichi_f64` reference backend. |
| Green operator | `GOps`, `Frequencies` | Fourier-space operator machinery. |
| Macro strain | `LoadingConfig`, `LoadingComponentEntry`, `_VOIGT_INDICES` | Symmetric macroscopic strain driver. |
| Damage | `DamagePhysicsConfig`, `PFFSubSolver` | Optional phase-field staggered damage arm. |
| Initial damage pattern | `InitialDamagePatternConfig` | Analytic PF seed (`penny` / `cylinder_conic` / `curved_band` / `sphere` / `ellipsoid` / `superellipsoid`) via the tiprpo FFT seeder. |
| Step result | `StepResult` | Strategy iteration output. |
| Manifest | `manifest.json` | Output summary written by manager. |

The Voigt loading map in source covers `eps_xx`, `eps_yy`, `eps_zz`,
`eps_xy`, `eps_yz`, and `eps_zx`. Shear components are mirrored into symmetric
tensor entries by `_default_loading_fn`.

## 10. Artifacts and File Formats

| Artifact | Producer | Format | Notes |
|---|---|---|---|
| Simulation config | user/examples/tests | YAML to `SimConfig` | Extra fields are generally forbidden by Pydantic models. |
| Microstructure | `MicrostructureFactory` / `tiprpo` | phase array | Grid-aligned phase assignment. |
| Manifest | `UnifiedSimManager._write_manifest` | JSON | Contains config name, steps, FFT backend, grid dims, damage model, convergence flags. |
| Per-step chunks | output manager | app-specific arrays | Finalized to VTI/PVD for `output.format: vti`. |
| VTI/PVD | output finalizer | VTK Image Data and collection files | Structured-grid visualization output. |
| NPZ | output manager | NumPy archive | Used when configured. |
| Fast dump | `VoxelFieldDumper` | `t{step:06d}/<field>.bin` + `meta.json` | Written for `output.format: fastdump`; raw per-field binaries in native dtypes, no post-convert. |

## 11. Validation Map

Paths are relative to `apps/tifft/tests/` and carry their tier directory
(see `docs/testing_strategy.md`).

| Target | Tests |
|---|---|
| Config and schema | `unit/config/test_config_loader.py`, `unit/config/test_sim_config_schema.py`, `unit/config/test_modal_amor_pf_schema.py`. |
| FFT backends | `unit/math/test_fft_taichi.py`, `unit/math/test_fft_pytorch.py`, `unit/factories/test_fft_backend_factory.py`. |
| Operators and tensors | `unit/operators/test_gops.py`, `unit/math/test_tensor_ops.py`. |
| Unified manager | `integration/manager/test_unified_manager.py`, `integration/strategies/test_macro_strain_load_steps.py`, `integration/wiring/test_sim_data_bridge_mech.py`. |
| Damage dispatch and solvers | `unit/factories/test_solver_factory.py`, `integration/wiring/test_mechanical_sensitivity.py`. |
| Phase-field splits | `integration/wiring/test_pf_history_drive.py`, `integration/wiring/test_pf_aniso_ell_operator.py`. |
| Output | `unit/iopost/test_output.py`, `integration/iopost/test_output_formats.py`. |
| Capability surface | `capabilities/test_authoring.py`, `capabilities/test_documents.py`, `capabilities/test_runs.py`. |
| Examples | `integration/wiring/test_demo_smoke.py`, `examples/fft/demos/*`. |

Full package test command (includes compilation-heavy integration tests):

```bash
uv run pytest apps/tifft/tests -x
```

## 12. Stability and Dependency Policy

Public:

- `tifft.Sim_managers.unified_manager.UnifiedSimManager`
- `tifft.Sim_managers.config.ConfigLoader`, `load_config`, and `SimConfig`
- `FFTBackendFactory` / `FFTBackend`
- strategy result types used by `run()`

Semi-public:

- Factory classes under `tifft.Sim_managers.factories`
- Strategy classes under `tifft.Sim_managers.strategies`
- Math/operator modules used by tests and examples

Internal:

- Older `tifft.SimManager` stack except through `SimDataBridge`
- Stub strategy modes that raise for unsupported controls

Dependency graph invariant: `apps/tifft` may depend on workspace libraries, but
must not import from `apps/tifem` or any other app.

## 13. Scope and limits of this manual

- Detailed FFT-Galerkin constitutive and residual formulas are not derived
  here.
- `loading.control: stress`, `mixed` and `displacement` are not implemented;
  their strategy classes raise `NotImplementedError` on construction.
