# Anisotropic plasticity in tifft

`tifft` assembles periodic-grid mechanics and manages voxel history. It calls
registered `ticonstit` behaviours and consumes `tisolvers` solvers. The live
path is `UnifiedSimManager` → strategy → `SimDataBridge` → `SimData`, with
material/domain factories constructing the concrete material groups.

## Material card and loading conventions

Anisotropic criteria remain submodels of the existing EVP family. Material
cards use independent `Criterion` and `Behaviour` selectors; omitting both
keeps the optimized J2-compatible default. This material fragment selects Hill:

```yaml
id: 0
type: PowerLawSimp
Elastic: {K: 10000.0, G: 5000.0}
Plastic: {sigma0: 100.0, K: 200.0, n: 0.2, p0: 0.001}
Criterion:
  model: hill48
  params: {F: 0.7, G: 0.45, H: 0.6, L: 1.4, M: 1.2, N: 1.6}
Behaviour:
  model: AssociativeAnisotropicPlasticity
```

This is not a full `SimConfig`. Supply grid, microstructure, loading, solver
and output sections. Use one consistent stress unit for elastic and hardening
constants. Internal raw tensorial Voigt order is **(xx, yy, zz, xy, xz, yz)**.
The grid stores tensors, so loading components such as `eps_xy` specify the
tensor shear itself. At finite strain prescribe `F`, not an infinitesimal
strain tensor or a Voigt vector in its place.

## Grouping, parameter palettes and orientation

Material IDs identify domains in the microstructure. Different configured
materials can carry different parameter rows, while compatible signatures
share the library's typed construction policy. Parameter IDs and orientation
IDs are independent selections; an orientation must not choose hardening data.
Do not infer FEM's grouped parameter-row support from the FFT domain path.

An `orientation.palette` contains proper rotations; the library criterion
remains material-frame. The application rotates inputs and outputs exactly
once. Per-voxel committed history belongs to `SimData`, not to a shared mutable
material object. Fixed material orientations do not implement evolving texture.

## Demonstrated combinations

| Workflow | Evidence scope | Boundary |
|---|---|---|
| Small strain | Live J2/Hill/Yld2004/Yld2011 routing and material-point comparisons; homogeneous and mixed-manager workflows | Match the tested material, dtype and loading configuration |
| Finite strain | Registered finite-strain associative behaviours plus supported elastic types; oriented history routing | Unsupported material types are rejected by the finite-strain factory |
| Mixed materials and orientation | Real manager and per-domain comparisons in the recovery tests | A shared criterion class does not imply shared history |
| Phase field | Fixed-load stagger and rollback tests | Accept a step only when the final coupled state is accepted |
| Generalized GTN | No FFT consumer | Do not substitute the FEM explicit GTN route or claim FFT support |

Constitutive convergence flags and whole-step acceptance both matter. Failed
returns cannot be treated as successful finite stresses. Mechanical history is
committed after an accepted coupled step; rollback includes the registered
material state. An inner converged solve alone is not a coupled-step certificate.

## Backend evidence and limitations

Backend-portability tests compare candidate trajectories with independent
CPU-f64 references. The certified small-strain f32 recipe uses requested
`rel_tol=5e-6`, with `abs_tol=0.1*rel_tol`; the shipped looser setting is not
covered by that recipe. Tangent gates are derived separately from state gates.
The recorded tifft f32 ruling certifies stress fields; equivalent plastic
strain is measured but not asserted at the same bound. Hencky f32 remains
unsupported because its R4/spectral components are f64.

Yld2004 ran on Metal with `advanced_optimization=False` and
`cfg_optimization=False`. That bounded compile result is not proof that all
criteria and derivative backends work under the default optimizer. Vulkan was
not probed. The constitutive library's CUDA qualification is met (the
anisotropic, Yld, Hill48 and generalized GTN test files run green on CUDA in the
release gate; issue 909 is closed), but that does not extend to Metal or Vulkan,
and it does not add a generalized-GTN FFT implementation.

The registered finite-strain route is guarded the same way as tifem's: when a
`SimData` is built with a Hencky state brick (`eval_pk1_state_diagnostics`),
`SimData._require_safe_cfg_optimization` refuses Taichi's default
`cfg_optimization` (with `advanced_optimization` and `opt_level >= 1`), which
returns a near-zero but finite fused dP/dF with `converged == 1`
(lesson L126), and which also blows the fused
Hencky + Yld compile past the cluster memory cap (issue 889). Run that route
with `TI_CFG_OPTIMIZATION=0` or `ti.init(..., cfg_optimization=False)`. The
tifft aniso test directory and the two unit files that init Taichi themselves
set the variable in a module fixture, and
`test_finite_strain_registered_behaviour.py` proves the refusal in a
default-CFG subprocess.

## Executable evidence and source map

- `apps/tifft/src/tifft/Sim_managers/config/schema.py` — material, grid, loading and orientation validation.
- `apps/tifft/src/tifft/Sim_managers/factories/material_factory.py` — registered small/finite-strain construction and fail-closed routing.
- `apps/tifft/src/tifft/Sim_managers/wiring/sim_data_bridge.py` — bridge to live simulation state.
- `apps/tifft/tests/integration/aniso/test_small_strain_plasticity_live_routing.py` — small-strain live routing and independent material-point comparisons.
- `apps/tifft/tests/integration/aniso/test_finite_strain_registered_behaviour.py` — finite-strain registered behaviour integration.
- `apps/tifft/tests/integration/aniso/test_anisotropic_manager_workflows.py` — homogeneous, mixed and oriented manager workflows.
- `apps/tifft/tests/integration/aniso/test_plastic_pff_load_step_transaction.py` — coupled-step commit and rollback.
- `apps/tifft/tests/integration/backends/test_anisotropic_backend_portability.py` — backend trajectory predicates.

The compact anisotropic FFT demo is under
`examples/fft/demos/07_anisotropic_plasticity/`. It generates its small grid and
uses actual manager execution; it is not a new FFT solver or constitutive law.
