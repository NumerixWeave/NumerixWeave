# tifem Package Manual

Reference manual of the `tifem` package (`apps/tifem/src/tifem`): its
configuration surface, simulation managers, strategies, element and operator
layers and outputs.

## 1. Overview

`tifem` is the Taichi finite-element application package in NumerixWeave. Its
active runtime centers on `tifem.Sim_managers.unified_manager.UnifiedSimManager`,
which loads a validated `SimConfig`, allocates Taichi fields, builds mesh,
element, material, boundary-condition, operator, and solver components through
factories, selects a solve strategy, and executes time stepping.

The package consumes workspace libraries:

- `ticonstit` for material and constitutive update objects.
- `tisolvers` for linear, nonlinear, and constrained damage solvers.
- `tiprpo` for pre-processing (damage seeding, load evaluation, composite-boxel
  geometry) and post-processing.
- `nw-capabilities` for the capability-provider contract and the
  experimental-option markers.

Current public-facing workflows are configuration-driven simulation runs and
conversion of FastDump output to VTU/PVD files with `tifem-to-vtu`.

## 2. Entry Points and Workflows

### Unified simulation manager

```python
from tifem.Sim_managers.config.loader import ConfigLoader
from tifem.Sim_managers.unified_manager import UnifiedSimManager

config = ConfigLoader.load("simulation.yaml")
manager = UnifiedSimManager(config=config)
manager.run()
```

`UnifiedSimManager` also accepts a YAML path directly:

```python
from tifem.Sim_managers.unified_manager import UnifiedSimManager

UnifiedSimManager("simulation.yaml").run()
```

The constructor requires exactly one of `config_path` or `config`. It raises
`ValueError` if both or neither are supplied. It raises `RuntimeError` when the
domain manager cannot be built from mesh/material/physics identifiers.

### Legacy compatibility entry point

`UnifiedSimManager.from_legacy(manager_name, **kwargs)` routes legacy manager
arguments through `tifem.Sim_managers.config.migration.config_from_legacy`.
Legacy wrapper classes still exist under `tifem.Sim_managers.legacy.wrappers`,
but the active path is the unified manager.
`Sim_Dyn_GTN` raises `ValueError` (after its `DeprecationWarning`): its legacy
arguments carry no GTN law, and `damage.model: gtn` needs a material card with
`Plastic` and `GTN` blocks, so write that config instead.

### Output conversion CLI

`apps/tifem/pyproject.toml` exposes:

```bash
tifem-to-vtu <dump_dir> [--out DIR] [--steps N ...] [--no-deformed] \
  [--include FIELD ...] [--exclude FIELD ...] [--no-spr] \
  [--spr-fields FIELD ...] [--spr-order Linear|Quadratic] \
  [--patch-size K] [--spr-method ne|qr] [--gp-mode gp_points|none] \
  [--arch cpu|cuda|vulkan|metal|opengl] [--fp64|--fp32]
```

The CLI validates that `<dump_dir>/manifest.json` exists, initializes Taichi
late, constructs `tifem.IOPost.AssembleVTU.VTUAssembler`, and writes VTU/PVD
output to `<dump_dir>/vtu/` unless `--out` is supplied.

### Consumer propagation

`UnifiedSimManager` is imported by the FEM demos under `examples/fem/demos/`
(`00` through `28`, plus `demo_RMT`) and by example smoke tests.
The same surface is exercised by tests
around initialization, strategy selection, component assembly, legacy wrapper
compatibility, and regression workflows. See
[workflows/fem-demos.md](workflows/fem-demos.md) for the current demo map.

## 3. Architecture and Dataflow

```mermaid
flowchart TD
  YAML["YAML or SimConfig"] --> Loader["ConfigLoader / SimConfig"]
  Loader --> Manager["UnifiedSimManager"]
  Manager --> MeshFactory["MeshFactory"]
  Manager --> ElementFactory["ElementFactory"]
  MeshFactory --> Domain["DomainManager"]
  ElementFactory --> Fields["FieldAllocator"]
  Domain --> Fields
  Fields --> Components["ComponentFactory"]
  Components --> Materials["MaterialFactory -> ticonstit"]
  Components --> Solvers["SolverFactory -> tisolvers"]
  Components --> Operators["FEOperatorFactory / FE integrators"]
  Components --> BCs["BCContextFactory / bc_loads"]
  Components --> Strategy["SolveStrategyOrchestrator"]
  Strategy --> StepLoop["SolveStrategyBase.execute"]
  StepLoop --> Output["OutputManager / FastDump artifacts"]
  Output --> VTU["tifem-to-vtu / VTUAssembler"]
```

`UnifiedSimManager.__init__` performs runtime assembly in this order: load or
accept `SimConfig`, select Taichi precision, load mesh and element metadata,
build the domain manager, allocate fields, expose legacy field aliases, upload
mesh geometry/connectivity, compute `Vol0`, build components, and select a solve
strategy.

The package keeps legacy-style direct field access by implementing
`UnifiedSimManager.__getattr__`, which proxies missing attributes to
`self.fields` when a field exists.

## 4. Module Inventory

AST inventory found 197 Python source files under `apps/tifem/src/tifem` on
2026-11-23 (plus the one-file `tifem_capability_descriptor` entry-point package).

| Area | Files | Current role |
|---|---:|---|
| `Elements` | 7 | Total-Lagrangian elements, kinematics helpers, cohesive elements, the hourglass-controlled one-point HEX8, protocols. |
| `Ref_elements` | 7 | Hex/tet/face reference element shape functions and quadrature data. |
| `Mesh` | 5 | Mesh readers, domain grouping, connectivity and region helpers. |
| `Sim_managers` | 73 | Config schema, factories, allocation, unified manager, strategies, legacy wrappers. |
| `capabilities` | 31 | App-owned capability provider (`TifemCapabilityProvider`): catalogs, documents, authoring data, operations and runs for the neutral capability service. |
| `FE_integrators` | 24 | Mechanical (elastic, plastic, phase-field, GTN, composite-boxel), thermal, and block-Jacobi assembly kernels, with F-bar, hourglass, erosion and consistent-tangent helpers. |
| `fe_operators` | 9 | Operator adapters, layouts, block/switchable operator abstractions. |
| `bc_loads` | 10 | Constraint policies, external load types, pressure load, rigid-wall contact, BC context manager, radiation BC. |
| `Time_integration` | 5 | Explicit Newmark, generalized/Newmark variants, adaptive control, subcycling. |
| `IOPost` | 9 | FastDump conversion, VTU writing, SPR recovery, mesh topology. |
| `utils` | 12 | Field operations, tensor math, YAML IO, numerics guards, backend guard, sync audit. |
| `cli` | 2 | `tifem-to-vtu` command. |
| `MatrixOps` | 1 | Placeholder package for matrix-operation utilities (currently empty). |
| `LinOps` | 1 | Placeholder package for linear-operator implementations (currently empty). |
| `(package root)` | 1 | Top-level `__init__` public exports. |

## 5. Contracts and Public API

### Configuration contract

Root schema: `tifem.Sim_managers.config.schema.SimConfig`.

Important nested models include `MeshConfig`, `PhysicsConfig`,
`MaterialConfig`, `BCConfig`, `TimeConfig`, `SolverConfig`, `OutputConfig`,
`RestartConfig`, `OptimizationConfig`, and `DebugConfig`. Most models set
`extra="forbid"`, so unrecognized YAML keys fail validation.

**`Physical` material block (tifem only).** Density, specific heat, and the
Taylor–Quinney factor live on `MaterialConfig.Physical` as
`Physical: {rho, cp, taylor_quinney}`. The historical fields
`Elastic.rho`, `EOS.rho0`, `Thermal.specific_heat`, and `Thermal.QT_factor`
are **write-only mirrors**: an unmigrated YAML that still declares them is
back-filled into `Physical` and remains valid. Dynamic analysis requires a
density from any source on every material; every material with a `Plastic` or
`GTN` block requires a specific heat (even when no thermal PDE is enabled —
adiabatic Taylor–Quinney heating). This block is a **tifem** config feature;
`apps/tifft` and `apps/tipf` schemas use `extra="forbid"` and will reject a
`Physical:` key if copied into FFT / phase-field configs.

**`Plastic` material block.** `MaterialConfig.type` names the flow-stress law. The
four hand-written laws keep typed blocks: `JohnsonCook` (`JohnsonCookParams`),
`PowerLawModel` (`PowerLawRateParams`), `PowerLawSimp` (`PowerLawSimpleParams`)
and `VoceHardening` (`VoceHardeningParams`). Any other `type` names a generated
(MechDSL) law from `ticonstit.generated` — `SwiftVoce`, `JohnsonCookGenerated`,
`ZerilliArmstrong` — and its `Plastic` block holds that law's parameters, flat,
under the names the law declares; it is kept as `GeneratedPlasticParams` (the
parameters plus `law`, filled in from `type`). The parameters are checked against
the law's registry entry (`ticonstit.registry.check_plasticity_parameters`):
unknown law, missing, undeclared, non-numeric and non-finite parameters fail with
the law's declared names. Laws with a table or string parameter
(`TabulatedIsotropic`, the `ZerilliArmstrong` `variant`) and kinematic-hardening
laws (`ArmstrongFrederick`, `Chaboche`, which need backstress state) are refused.
Rate-coupled ZerilliArmstrong (`C4 != 0`) is refused because its `dR` omits the
strain-rate derivative. Admitted, in f64 with an isotropic `Elastic` block, small strain
or total Lagrangian: one card on quasi-static, explicit or implicit dynamics, with
Taylor–Quinney heating, and with the staggered thermal PDE on quasi-static or explicit
mechanics; several J2 plastic cards (generated and typed) on the grouped quasi-static and
explicit rate-form routes without the thermal PDE. Damage, GTN, EOS,
`Behaviour`/`Criterion`, orientation, yield scatter and eigenstrains are refused. See `docs/libs/ticonstit/constitutive_codegen.md`.

Key constraints visible in source:

- `MeshConfig.element_type` is one of `hex8`, `hex20`, `tet4`, `tet10`, or `mesh`
  (`mesh` takes the element types from disconnected HEX8/TET4 or HEX20/TET10
  blocks of the mesh file).
  `hex8_full` is accepted as a diagnostic alias and rewritten to
  `element_type: hex8` with `integration: full` (8 GP HEX8).
- `MeshConfig.integration` defaults to `full` (2x2x2 Gauss) for HEX8, which
  gives a rank-sufficient tangent on every route but locks volumetrically for
  near-incompressible response. `integration: reduced` (one point) is
  unstabilised unless `MeshConfig.hourglass_control: deviatoric_fluctuation` is
  set; setting `hourglass_control` without `integration` selects `reduced`. See
  `workflows/hourglass-control.md` (issue #533). On homogeneous HEX20 and
  tetrahedra an omitted key resolves to `reduced` (HEX20 uses eight points for
  stiffness, tetrahedra their standard rules); the `mesh` route requires `full`.
- `MeshConfig.volumetric` is `standard` (default) or `fbar`: F-bar for the fully
  integrated HEX8 (`F_bar = (J_bar / J)^(1/3) F`, consistent internal force), with
  `MeshConfig.fbar_jbar` `centroid` (default) or `volume_average`. Explicit
  total-Lagrangian phase-field route in f64 only; `centroid` is patch-test exact only on
  parallelepiped cells, so prefer `volume_average` on distorted meshes. See
  `workflows/fbar-hex8.md` ("Known limitation").
- `DamageConfig.erosion` (off by default): phase-field element erosion on the explicit
  total-Lagrangian phase-field route (every volumetric mode and HEX20); criterion
  `phi_threshold` on the spall, shear, larger or combined damage (`all_gp` or
  `element_mean`; `null` turns the damage trigger off) plus the optional `min_jacobian` and
  `min_cfl_ratio` (collapse) triggers; see
  `workflows/element-erosion.md`. The retired `DamageConfig.gp_failure_threshold`
  (inert) is rejected with its replacements (`gp_failure_fraction`, `erosion`).
- `EOSParams.energy` is `plastic_work` (default) or `full` (adds `-p dJ` of the carried
  pressure, explicit VPF route only); see `workflows/eos-energy.md` for it next to the spall drive's
  `eos_energy`.
- `PFDriveParams.eos_energy` (spall drive with an EOS) defaults to `full`, the Zhang 2023
  eq. 19 path integral of the EOS pressure, when the material has plasticity (every tifem EOS
  material does), else `cold`; an explicit value wins. A route that cannot accumulate the path
  integral refuses `full`; see `workflows/eos-energy.md`.
- `PFParams.model` is `canonical`, `at2_miehe`, `wu_pfczm` or `zhang_spall_pfczm`; a preset
  fixes `xi` (one of {0, 1, 2}) and derives `m`, `a1`-`a3`, `c_alpha`, which it refuses when
  set. `canonical` (also the default when `model` is absent) selects no law and requires `xi`,
  `a1` and `a2` (`m = 2`, `a3 = 0` when absent); AT1 is `xi: 1, m: 2, a1: 2, a2: -0.5, a3: 0`. `wu_pfczm` needs an isotropic `Elastic` block. A phase-field block whose local energy is
  non-convex at damage onset fails validation unless the top-level
  `allow_pfczm_nonconvex_onset: true` is set (for every law, `canonical` cards included): `a1`
  below `m + a2` for `xi = 1`, below `m + a2 + 1/2` for `xi = 2` (for a PF-CZM preset, a length
  scale too large for its `l_ch`); `xi = 0` has no floor. A `canonical` card with `a1 = 1`,
  `a2 = 0`, `m = 2` is below the AT1 floor. An `xi = 0` path that jumps, `b > l_ch/4` and a
  finest element above `b/5` warn (`PFCZMLengthScaleWarning`); see
  `workflows/phase-field-families.md`.
- `PFModelParams.pf_type` / `mechanical_degradation` `spectral` and `modal_amor` are
  experimental (`allow_experimental: true`), quasi-static small-strain degraded-elastic only.
- `MeshConfig.scale_factor` must be positive.
- `MechanicsConfig.formulation` is `total_lagrangian` (default), `updated_lagrangian`,
  or `small_strain`; `updated_lagrangian` is refused when the manager is built.
- `MechanicsConfig.analysis_type` is `quasi_static`, `explicit_dynamic`, or
  `implicit_dynamic`.
- `TimeConfig.cutback` is the unconverged-step policy of the implicit routes
  (implicit dynamics, quasi-static Newton including GTN, and the staggered
  thermo-mechanical pass with implicit-dynamic mechanics) and of the grouped
  explicit rate-form trial, which is rolled back on a failed return map or a
  nonfinite state and retried with `dt * factor`. A step whose mechanical
  Newton solve does not converge is rolled back to the last accepted state (every
  old-state pair plus the live displacement, velocity, acceleration, temperature,
  `El_Temp`, phase fields and histories) and retried with `dt * factor`
  (default 0.5); after `grow_after` accepted steps (default 2) the dt grows by
  `growth` (default 2) back to `solver.time.dt`, also across steps. Cut steps
  subdivide the configured step and end on its end time exactly, so output, BC
  and step counting keep the uncut time grid (`n_T_skip` / `n_phi_skip` count
  configured steps). A failure that needs more than `max_cuts` cuts (default 6,
  dt / 64) or a dt below `dt_min` stops the run with `CutbackBudgetExhausted`,
  leaving the last accepted state. With `enabled: false` a failed Newton
  solve stops the run with a `RuntimeError` that names the step, its time and the Newton
  status and reason; the step is not committed (quasi-static, implicit-dynamic and the
  transient thermo-mechanical pass with implicit-dynamic mechanics). An exhausted phase-field
  stagger is not a Newton failure and keeps following
  `solver.damage.on_stagger_failure`. The cut-back warning and the
  `CutbackBudgetExhausted` message quote the Newton status and reason reported by
  tisolvers (for example `Newton status 'failed' (line search failed to reduce ||F||)
  after 12 iterations, ||R|| = ..., tol = ...`).
- `MechanicalSolverConfig.rtol` / `atol`: a quasi-static Newton solve converges when
  `||R|| < max(atol, rtol * r_ref)`. `r_ref` is the load-step reference: `||R||` at the
  plain start of the step (new boundary values, old interior), the same for every
  phase-field stagger pass of that step, so a later pass that starts below the
  tolerance is converged in zero iterations. A cut-back retry and the first step after a
  restart take their own reference. `atol` is absolute, in force units; set it above the
  round-off floor of the assembled residual, or the `rtol` term carries the test. A
  `stagnated` Newton solve (the residual at its round-off floor above the tolerance) is not
  cut back: on the quasi-static, implicit-dynamic and transient thermo-mechanical routes the
  step is kept and committed like any kept step (phase field, histories, plastic state and
  displacement advance) and reported `converged=False` with the Newton status and reason. A
  `failed` solve is never committed.
- `MechanicalSolverConfig.residual_floor_factor` (**experimental**, needs
  `allow_experimental: true`; default `None`, off): set to `C` (64 is a typical value), the mechanical operator also assembles `a_i = sum_e |f^e_i| + |f_ext_i|`
  during the residual and the quasi-static Newton solve passes `||a||_2` over the free DOFs
  to tisolvers `NewtonKrylov.set_residual_scale`. A solve whose last iteration (converged
  inner solve) does not halve `||R||` while `||R|| <= C * eps * ||a||_2` ends
  `converged_at_floor`: the step is converged, committed, and carries
  `StepResult.metadata['newton']` with that status, the reason and `residual_floor`, and the
  per-iteration diagnostics CSV shows it in `nk_exit_flag`; each such solve is logged at INFO.
  The scale is assembled by the elastic, J2/EVP plastic and phase-field mechanical
  integrators (single or grouped, small strain or TL, every element type). A route with GTN,
  composite boxels, cohesive elements or erosion logs a warning and keeps the plain test.
  The implicit-dynamic and transient thermo-mechanical routes do not pass the scale yet; they
  count a `converged_at_floor` status as converged. The estimate leaves out the resolution of
  the displacement itself, so it can only underestimate the floor, which is safe.

  Choosing `C`: a residual row sums the forces of the `k` elements around a node (8 at an
  interior HEX8 node, up to about 20 for tetrahedra), each a quadrature sum over 1 to 27
  Gauss points of a stress from the constitutive update. The worst-case rounding of such a
  sum is about `k_terms * eps` times `a_i`, the typical one `sqrt(k_terms) * eps`. `C = 64`
  covers the worst case for up to 64 summands per row. On a stiff HEX8 column the residual
  at which Newton stagnated was 0.7 to 0.8 of `eps * ||a||` (f64 and f32), so 64 leaves a
  margin of about 50. A large `C` cannot end a solve that still converges (the floor is
  accepted only after an iteration that failed to halve `||R||`); it only stops the
  iterations that wander at the noise level sooner. Start from 64. If steps still end
  `stagnated` with `||R||` above the reported floor, the residual has a round-off source the
  scale does not see (for example a large rigid translation, or forces added outside the
  integrators); raise `C` only after checking that. A `C` below about 2 is below the measured
  floor and leaves the plain test in place.
- `MechanicalSolverConfig.nk_krylov_maxiter` caps each inner Krylov solve of
  Newton-Krylov. An inner solve that stops at the cap is used as an inexact Newton
  direction; the quasi-static and implicit-dynamic routes warn for the first three Newton
  solves that have one, count the rest and log the run total at the end of the run (also
  when it aborts).
- A local return that does not converge (the `EVP_Uni` radial return out of iterations or
  with a stalled line search) fails the step on the implicit routes, grouped or
  single-material: the law's flag is read with each residual norm (no extra device read), and
  the step is cut back like an unconverged Newton solve. Without cut-back the run stops,
  grouped or single-material: the single-material step raises the same `RuntimeError` as a
  failed Newton solve (above), naming the local return failure, and is not committed. On the
  single-material route the warning, the
  `CutbackBudgetExhausted` message and the step's `material_failure` metadata give the number of failed local returns of the rejected
  residual evaluation and their largest relative residual `|g| / flow`. The staggered
  strategy with quasi-static mechanics reads the flag after each mechanical pass and reports
  the step unconverged without archiving it; an ungrouped explicit step reads it once after
  its stress update and stops the run (for `GTN_Uni`, its rate-tangent corrector flag).
  Only `EVP_Uni` laws are read on the implicit single-material routes: the `GTN_Uni` flag also
  marks coalesced points.
- `TimeConfig.damage_subcycling` (off by default; forward-Euler phase-field route only):
  `enabled`, `max_substeps` (default 32) and `max_damage_increment` (default 0.05). With it
  on the explicit step follows the mechanical limits, capped by `max_substeps` times the
  stable damage step and by the damage-increment controller, and both damage fields advance
  in sub-sweeps at frozen mechanics and drives; see
  `workflows/forward-euler-damage-subcycling.md`.
- `MechanicsConfig.tl_tangent` is `symmetric` (default), `exact` or
  `consistent`. On the corotational plastic route `symmetric` and `exact` are
  variants of the pull-back stress modulus (#929, derivation in
  `workflows/fem-demos.md`): `symmetric` keeps its major-symmetric part, so
  CG/MINRES accept the operator, but it is not positive definite once the
  material flows; `exact` keeps the unsymmetric stretch term. Both freeze the
  Hughes–Winget rotation and the midpoint gradient, so neither is the Jacobian
  of the discrete residual (relative directional error 3e-3 to 6e-3 on a
  step with a 0.1 rad rotation). `consistent` is that Jacobian: it differentiates the
  midpoint kinematics, both half-step rotations, the rotation of the carried
  stress, the return map and the frame of an orthotropic thermal eigenstrain
  increment, and assembles
  $K_{3a+i,\,3b+k} = \sum_{j,l} \partial_j N_a\, A_{ijkl}\, \partial_l N_b\, V_0$
  with $A = \partial\mathbf{P}/\partial\mathbf{F}$ (no separate
  $\mathbf{K}_{\text{geo}}$). It is available for the closest-point J2 law
  without equation of state (single material or material groups, HEX8,
  HEX20, Tet4 and Tet10, quasi-static and implicit dynamic) and for the implicit phase-field
  plastic route (`disp_pf`, staggered phase field) at fixed phase field. There
  the degraded stress is differentiated in the carried effective stress and the
  strain increment; the derivative with respect to the phase field is not part of
  the mechanical block, and eigenstrains are not available on that route. It
  is also available on the implicit classical GTN route (`damage.model: gtn`
  with the implicit return map, single integrator): the porous return is
  differentiated in the carried stress and the strain increment at fixed
  start-of-step porosity, matrix strain and nucleation maximum, with a
  rate-dependent matrix and strain or stress nucleation. It
  needs `geometric_stiffness: true`, Newton–Krylov and a nonsymmetric Krylov
  solver, and is refused with an error on every other route (the GTN
  rate-tangent update, the explicit and generalized GTN routes, the explicit
  phase-field mechanics, the degraded-elastic phase-field integrator, the
  elastic integrator, an equation of state on the J2 routes, externally
  composed degradation, explicit analysis); `C_PK2` element dumps are refused
  with it. Each integrator
  class declares whether it implements the tangent (`CONSISTENT_TL_TANGENT_REFUSAL`). The older tangents are wrong only by about $\sigma/\mu$
  plus the step's strain increment, so the gain is about one Newton iteration
  in five on rotating plastic steps, not the rescue of a stalled run.
  Derivation and measurements: `workflows/fem-demos.md`. On
  the oriented finite-strain history route (`LogStrainHill` / `LogStrainJ2`
  laws on the elastic integrator) `symmetric` assembles the PK2 tangent
  $(\mathbf{B}+\mathbf{B}_{NL})^T\mathbb{C}(\mathbf{B}+\mathbf{B}_{NL}) + \mathbf{K}_{\text{geo}}$
  and `exact` the PK1 tangent
  $K_{3a+i,\,3b+k} = \sum_{j,l} \partial_j N_a\, A_{ijkl}\, \partial_l N_b\, V_0$
  with $A_{ijkl} = \partial P_{ij}/\partial F_{kl}$ from the law's `eval_pk1`.
  The Hill-Hencky law uses a fixed spatial Hill metric, so it is not objective
  and its $\partial\mathbf{S}/\partial\mathbf{E}$ is not minor-symmetric once
  plastic: no 6x6 PK2 tangent is consistent there (on a single HEX8 the symmetrised
  PK2 tangent misses the residual's derivative by 0.16-0.34 %, the PK1 tangent
  matches it to the difference quotient's accuracy). The PK1 path caches the 81
  entries of $\mathbb{A}$ per Gauss point instead of the 36 of $\mathbb{C}$;
  a transactional law (`LogStrainHill`, `LogStrainJ2`) serves it through
  `eval_pk1_diagnostics`, one return map per Gauss point as on the PK2 path.
  Either way `exact` requires `solver.mechanical.linear_solver` in
  `gmres`, `gmres_fused`, `fgmres` or `bicgstab`, and a validation error names
  both knobs otherwise. It takes effect only with
  `formulation: total_lagrangian`, `geometric_stiffness: true` and an implicit
  analysis; elsewhere it warns and does nothing ($\mathbb{A}$ carries the
  initial-stress part, so `geometric_stiffness: false` keeps the history route
  on its PK2 tangent). The PF-plastic, VPF, GTN and registered finite-strain
  routes do not implement it yet (#333), so the operator factory warns and
  keeps their tangent.
- `MechanicsConfig.eigenstrains` is a list of stress-free strains removed from the
  kinematics before every law; default `[]`. `thermal` is driven by the nodal temperature
  when `physics.thermal.enabled`, otherwise (rate-form plastic cards only) by the adiabatic
  Gauss-point temperature accepted at the end of the previous step. It reads
  `Thermal.thermal_expansion` (or `Thermal.thermal_expansion_principal`, orthotropic in
  the card's orientation frame) and `Thermal.stress_free_temperature` [K], which has no default
  and is required on every card with nonzero expansion. Routes that do not apply it refuse
  it, as does an integrator that takes its pressure from an EOS; see `workflows/thermal-expansion.md` for the route
  table and the temperature the mechanics sees. Without the switch `thermal_expansion` has no
  mechanical effect and the build warns when it is nonzero.
- `DamageConfig.model` is `phase_field`, `gtn`, `none`, or `auto` (per-material
  participation: a spall phase field active on some material owners only, in a narrow
  envelope that is refused elsewhere).
- `MaterialConfig.Elastic.model` is `isotropic` (`E`, `nu`), `anisotropic`
  (`C_voigt`) or `field` (`C_voigt`). `anisotropic` requires
  `formulation: total_lagrangian`; `field` runs under `total_lagrangian` or
  `small_strain`. See "Elastic stiffness field" below.
- `PhysicsConfig` auto-corrects `coupling_mode` to `single_physics` when only
  one physics block is active, and to `staggered` when multiple physics blocks
  are active but `single_physics` was requested.

### Elastic stiffness field (`Elastic.model: field`)

A stateless linear elastic law (`ticonstit.ElasticField`) whose 6×6 stiffness
can differ at every element and Gauss point. Intended for frozen, linear
stiffness studies (for example a compliance `c = fᵀK⁻¹f` over many sampled
stiffness fields) where the mesh, loads and solver stay fixed and only the
stiffness changes.

```yaml
materials:
  - id: 0
    regions: [0]
    type: Elastic
    Elastic:
      model: field
      C_voigt: [[...6x6...]]   # initial uniform fill, Pa
      rho: 1.0
```

| Key | Type | Meaning |
|---|---|---|
| `model` | `"field"` | selects `ElasticFieldParams` |
| `C_voigt` | 6×6 list | initial **uniform** fill of every `(element, GP)`; symmetric positive-definite; material frame, Pattern-1 tensorial Voigt (order 11 22 33 12 13 23, no shear doubling, isotropic shear diagonal = μ), Pa |
| `rho` | float, optional | write-only mirror of `Physical.rho` |

Validation (`ElasticFieldParams`, `SimConfig._validate_elastic_field`):
`C_voigt` is checked like the `anisotropic` one; the model requires
`formulation: total_lagrangian` or `small_strain`, `type: Elastic`, no
`physics.damage`, and must be the **only** material of the config. Under
`total_lagrangian` an `orientation` palette, if given, rotates the field per
element exactly as it rotates `anisotropic`; under `small_strain` an
`orientation` palette is rejected (the small-strain kernels do not rotate, so
give the field in the global frame).

Kinematics:

| `formulation` | Law | Notes |
|---|---|---|
| `total_lagrangian` | `S = C[e, gp] : E`, Green–Lagrange `E`, `∂S/∂E = C[e, gp]` (St.-Venant–Kirchhoff with the per-point stiffness) | uniform field reproduces `model: anisotropic` to round-off; geometrically nonlinear, O(\|∇u\|) away from linear elasticity |
| `small_strain` | `σ = C[e, gp] : ε`, `K_e = Σ_gp Bᵀ (G C[e, gp]) B dV` | exactly linear in `u`: a frozen field gives the linear-elasticity solution to solver tolerance; uniform isotropic field reproduces `model: isotropic` to round-off |

The small-strain route reads `ElasticField.get_Lmat_gp(e, gp)`, the stored
Pattern-2 matrix (`σ_v = C @ ε_v` for tensorial Voigt strain, the `is_eng=2`
convention of `ElasticIsotropic.get_Lmat`); the build refuses a material with
any other `is_eng`.

Refilling (no rebuild, no re-JIT): the simulation build allocates the field
with shape `(NELM, nGP)` (`nGP` after `mesh.integration`; 8 for `hex8` +
`integration: full`). The host then refills it any number of times:

```python
from tifem.Sim_managers.elastic_field import elastic_field_law

law = elastic_field_law(manager)
law.set_C_voigt(C)                 # (6,6) | (NELM,6,6) | (NELM,nGP,6,6), Pattern-1, Pa
law.set_C_mandel(C_m, "23-13-12")  # orthonormal Mandel; shear order is required
res = manager.solve_static()       # u = 0 start; warm_start=True starts from the current u
assert res.converged, res          # res.iterations, res.residual_norm, res.metadata["linear_iterations"]
u = manager.Displacement.to_numpy()
```

`UnifiedSimManager.solve_static` (see "Manager contract") is the public
re-solve: one Newton-Krylov solve with the current field, no time advance, no
output.

The element axis is the kernel element order (rows of `manager.ICON`; take
coordinates from `manager.position`, not from the mesh file); the GP axis is
the element quadrature order (`manager.element.GPs`). Every fill is validated
(shape, real dtype, finite, symmetric, Mandel-SPD at every point; a failed fill
leaves the previous field untouched) and replaces the whole field, so no state
from a previous field survives. The law has no `get_Lmat` and no index-free
`eval_pk2`: any other integrator route fails at JIT rather than reading one
point's stiffness.

Refill and the tangent / preconditioners: every fill increments
`ElasticField.n_fills`. Under `small_strain` the mechanical operator assembles
the (constant) tangent once and reuses it; it also records `n_fills` and
re-assembles `Ktangent` (and `GlobalDiag`) when it changed, so a refill never
solves with the previous field's `K`. Under `total_lagrangian` the tangent is
re-assembled every Newton iteration anyway. `NewtonKrylov` rebuilds the
preconditioner (`diagonal`, `block_jacobi`, `additive_schwarz`,
`hp_multigrid`) at the first Newton iteration of every solve, from the
current `Ktangent`; the small-strain integration tests check the diagonal,
block-Jacobi and AMG preconditioners after a refill (one Newton iteration, the
exact answer).

### Manager contract

| Symbol | Signature | Contract |
|---|---|---|
| `UnifiedSimManager.__init__` | `(config_path=None, *, config=None)` | Load/validate config, allocate fields, build components and strategy. |
| `UnifiedSimManager.run` | `()` | Delegates to `strategy.execute()`. |
| `UnifiedSimManager.solve_static` | `(*, warm_start=False, t=None) -> SubSolveResult` | One static mechanical solve with the **current** material state, through the configured `tisolvers` Newton-Krylov solver, on the built manager (no rebuild, no re-JIT). It does not advance time, archive state, run a phase-field stagger or write output. `warm_start=False` starts from `u = 0`, `True` from the current `Displacement`; `t` (optional) first evaluates time-dependent BCs at `t`. Returns `converged`, `iterations` (Newton), `residual_norm` and `metadata` (`status`, `linear_iterations`, `initial_residual_norm`). Delegates to `QuasiStaticStrategy.solve_static`; managers whose strategy has none raise `NotImplementedError`. |
| `UnifiedSimManager.from_legacy` | `(manager_name, **kwargs)` | Converts legacy manager inputs to `SimConfig`, then constructs a manager. |
| `UnifiedSimManager.Fill_Vol0` | Taichi kernel | Stores raw reference Jacobian determinants per element and Gauss point. |

### Component contracts

| Component | Builder | Output surface |
|---|---|---|
| Mesh | `MeshFactory.create(config)` | Mesh object with coordinates, element dictionary, and domain manager. |
| Element | `ElementFactory.create(mesh_config, physics_config, ti_type)`; `create_for_mesh` for `element_type: mesh` | Element class with `nGP`, `nverts`, shape/Jacobian methods. |
| Fields | `FieldAllocator.allocate(...)` | `FieldSet` with named Taichi fields and metadata. |
| Materials | `MaterialFactory.create*` | `ticonstit` material objects. |
| Operators | `FEOperatorFactory.create` | Mechanical, thermal, phase-field, or block operators. |
| Solvers | `SolverFactory.create` | `SolverSet` wrapping `tisolvers` linear/nonlinear/damage solvers. |
| Strategy | `SolveStrategyOrchestrator.create` | `SolveStrategyBase` subclass for active physics and analysis mode. |

## 6. Class and Function Reference

| Symbol | Responsibility | Notes |
|---|---|---|
| `UnifiedSimManager` | Primary app entry point and lifecycle owner. | Public, demo-facing surface. |
| `SimManagerBase` | Shared Taichi gather/mapping helpers used by manager paths. | Base of `UnifiedSimManager` and of `ElementBlock` (one block per element type on the `mesh` route). |
| `ComponentFactory` / `ComponentSet` | Assemble mesh, materials, operators, solvers, BCs, output. | Factory output is passed into strategies. |
| `SolveStrategyBase` | Strategy lifecycle and shared time/output state. | Concrete subclasses implement execution behavior. |
| `StaggeredMultiPhysicsStrategy`, `QuasiStaticStrategy`, `ExplicitDynamicStrategy`, `ImplicitDynamicStrategy` | Time-stepping policy variants. | Algorithm details are only documented where source is explicit. |
| `MechanicalSubSolver`, `PFFSubSolver`, `ThermalSubSolver` | Per-physics solve arms used by strategies. | Used by unified multiphysics paths. |
| `FEOperatorBase`, `BlockOperator`, `SwitchableFEOperator` | Matrix-free/assembled operator interfaces. | Bridge FE integrators to solvers. |
| `ConstraintPolicyBase`, `ExternalLoadBase`, `BCContext` | Boundary-condition and external-load contract. | Scalar/vector Dirichlet and nodal/surface/radiation loads are implemented. |

Important functions and kernels include
`assemble_nodal_diagonal_blocks_3d`, `assemble_nodal_diagonal_blocks_1d`,
`solve_phase_field`, `check_fields_finite`, `nan_inf_guard`,
`estimate_error_newmark`, `estimate_error_richardson`, `tifem.utils.math_utils`
tensor helpers, and damage seeding utilities.

## 7. Algorithm Boxes

### Unified manager assembly

```text
Input: YAML path or SimConfig.
1. Validate exactly one config source.
2. Load mesh and element class.
3. Build material/physics ids and DomainManager.
4. Allocate all Taichi fields required by active physics and material state.
5. Upload mesh coordinates/connectivity and compute Vol0.
6. Build component set through factories.
7. Select solve strategy from physics and solver config.
8. Execute strategy loop on run().
Output: simulation state fields and configured output artifacts.
```

### FastDump to VTU conversion

```text
Input: FastDump directory with manifest.json.
1. Validate input directory and manifest.
2. Initialize requested Taichi backend and precision.
3. Construct VTUAssembler with output and SPR settings.
4. Select steps and fields.
5. Write deformed/reference cell VTU, optional GP point clouds, and PVD index.
Output: VTU/PVD files under <dump>/vtu or --out directory.
```

Algorithms inside individual FE integrators are source-heavy Taichi kernels.
This manual documents their contracts and placement, but does not restate
element-level residual/tangent derivations unless the equations are explicit in
the source.

## 8. Examples

Minimal manager example:

```python
from tifem.Sim_managers.config.loader import ConfigLoader
from tifem.Sim_managers.unified_manager import UnifiedSimManager

cfg = ConfigLoader.load("examples/fem/demos/00_elastic_smoke/config.yaml")
sim = UnifiedSimManager(config=cfg)
sim.run()
```

FastDump conversion example:

```bash
uv run tifem-to-vtu results/quench --out /tmp/quench_vtu --gp-mode gp_points
```

Expected artifacts are `.vtu` files for selected steps plus `.pvd` collection
files. The CLI exits with status `1` if the dump directory or manifest is
missing.

## 9. Glossary and Conventions

| Term | Code identifiers | Meaning |
|---|---|---|
| Element | `NELM`, `ICON`, `element.nverts` | Finite element and its node connectivity. |
| Node | `Nnodes`, `position` | Mesh point in the reference configuration. |
| Gauss point | `nGP`, `Vol0` | Quadrature point; `Vol0` stores raw determinant before quadrature weight. |
| Displacement | `Displacement`, `dU`, operator fields | Mechanical nodal degree of freedom. |
| Temperature | `Temperature`, `Temperature0`, `dTemperature` | Thermal scalar state fields. |
| Phase field | `Phi`, damage config `phase_field` | Damage/fracture scalar variable. |
| Domain | `DomainManager`, `DomainInfo` | Grouping by element type, material and physics identifiers. |
| Layout | `BlockLayout`, `LayoutSpec`, `tisolvers.utils.layout.Layout` | Mapping from fields/components to solver vectors. |

Conventions are 3D-first in the unified manager (`dim=3` is passed to field
allocation), with schema allowance for `dim=2`. Mechanics formulations are named
in configuration rather than inferred from element type.

## 10. Artifacts and File Formats

| Artifact | Producer | Format | Notes |
|---|---|---|---|
| Simulation config | User/tests/examples | YAML loaded into `SimConfig` | Extra keys are generally forbidden. |
| Mesh | `MeshFactory` and mesh classes | `.msh`, `.inp`, generated mesh data | Mesh fields feed Taichi `position` and `ICON`. |
| FastDump output | Strategy/output manager paths | Directory with `manifest.json` and field payloads | Canonical input to `tifem-to-vtu`. |
| VTU/PVD output | `VTUAssembler` via `tifem-to-vtu` | VTK XML | Optional SPR recovery and GP point clouds. |
| Solver diagnostics | `DebugConfig` / solver code | CSV paths when configured | Exact schema depends on active solver path. |

## 11. Validation Map

| Validation target | Test sources |
|---|---|
| Unified manager construction and strategy wiring | `apps/tifem/tests/integration/manager/test_unified_sim_manager_wiring.py`, `test_strategy_base.py`, `test_strategy_orchestrator.py`, `test_staggered_multiphysics_strategy.py`. |
| Legacy wrapper compatibility | `apps/tifem/tests/regression/manager/test_legacy_wrappers.py`, unified regression tests. |
| Factories | `apps/tifem/tests/unit/manager/test_solver_factory.py`, `test_operator_factory.py`, `test_material_factory.py`, `test_component_factory.py`. |
| Solver contract integration | `apps/tifem/tests/integration/solvers/test_solver_contracts.py`. |
| FE operators/integrators | `apps/tifem/tests/unit/fe_operators/`, integrator and regression tests. |
| Boundary conditions and loads | `apps/tifem/tests/unit/bc_loads/`, radiation and thermal contract tests. |
| CLI/post-processing | IOPost, VTU, SPR, output tests under `apps/tifem/tests`. |
| Examples | `examples/fem/tests/*` imports and smoke-runs selected demos. |

Full package test command (includes compilation-heavy integration tests):

```bash
uv run pytest apps/tifem/tests -x
```

## 12. Stability and Dependency Policy

Public: `UnifiedSimManager`, `ConfigLoader`, `SimConfig` and nested config
models, and `tifem-to-vtu`.

Semi-public: factories, strategies, operator classes, BC/load classes, and
`VTUAssembler`.

Internal: leading-underscore helper kernels.

Dependency graph invariant: `apps/tifem` may depend on libraries such as
`ticonstit`, `tisolvers`, and `tiprpo`, but must not import another app or a
bundle.

## 13. Scope and limits of this manual

- Detailed FE residual/tangent derivations are not restated unless explicit
  in source.
- Mixed element types are supported only through `element_type: mesh`
  (disconnected per-type blocks); `_populate_mesh_fields` raises
  `NotImplementedError` for mixed node counts on every other route.
