# `tipf.Models` — phase-field model package

Models own the per-cell physics and the Taichi fields; they own **no** outer
time loop and **no** I/O. `UnifiedSimManager.run()` drives the loop, a
`Sim_managers.strategies` strategy drives one step through the model's
`explicit_fd_step_plan()` (or IMEX/implicit seams), and `TipfOutputManager`
writes output.

| Module | Role |
|---|---|
| `__init__.py` | Import trigger only: `preregister()`s `"multiphase_kks"` and `"binary_allen_cahn"` with their honest capabilities (arity, anisotropy, boundary fields). Never imports Taichi. |
| `registry.py` | `register_model` / `preregister` / `resolve` / `capabilities_of`; `ModelCapabilities` and `BoundaryFieldSpec` (what the SimConfig validator and `BoundaryPlan` consume). |
| `contracts.py` | `typing.Protocol` surface: `PFModelBase`, `ExplicitFDStepModel` + `ExplicitFDStepPlan`, `MultiphaseNonConservedPF`, `BinaryNonConservedPF`, `ConcentrationCouplingMixin`, `MechanicalDrivingForce`. Plain-Python methods only (Taichi kernels are not protocol-checkable). |
| `kks.py` | `KKSModel`: 3-phase / 1-species KKS Allen–Cahn + species diffusion, physics from `ticonstit.Microstructure.multiphase.kks_coupling`; four explicit step kernels, per-cell partition Newton (INV-IMP-4 exception, documented in the class docstring), injectable `AnisotropyKernel` and `MechanicalDrivingForce`. Initial temperature comes from the legacy key `"temperature"` (default 900 K). |
| `binary_ac.py` | `BinaryAllenCahn`: single order parameter, double-well + gradient energy, no species; explicit plan plus `imex_split()` / implicit operator seams for `tisolvers`. |

Adding a model: implement the relevant protocol from `contracts.py`, return an
`ExplicitFDStepPlan`, expose `boundary_state_fields()`, and `preregister()` it
in `__init__.py` with capabilities that match what the kernels actually
support. Regression goldens for the explicit KKS trajectory live in
`tests/regression/fixtures/` (see `test_explicit_fd_strategy_trajectory.py`).
