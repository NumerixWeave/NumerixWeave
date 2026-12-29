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

`--spr-order` is the order of the polynomial that SPR fits to the integration points around
a node; the default is `Linear`. With `Quadratic`, a node whose points do not determine the
quadratic fit gets the linear one. These are the nodes on the surface of a regular HEX8 mesh,
and with 8-point HEX20 elements also the mid-edge nodes inside the body.

The points move only by a nodal field named `U`, and `--no-deformed` keeps them in place
even then. tifem runs write the field `displacement`, so their files keep the undeformed
shape and carry the displacement as a point field; warp by it in the viewer (ParaView's
"Warp By Vector") to see the deformed shape.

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
and `VoceHardening` (`VoceHardeningParams`). `PowerLawSimp` is
`sigma0 + K ((p + p0)^n - p0^n)` with the optional `p0 > 0` (default `1e-4`). Any other `type` names a generated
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

**`Law` material block (experimental).** `type: Law` with `Law: {name, params}` runs a law
with its own state from the ticonstit law registry (`ticonstit.registry.get_law`; `Chaboche`
ships, the kinematic-hardening law the `Plastic` block refuses; hardening laws from installed
packages are found by name too). The card needs an
isotropic `Elastic` block and `Physical.rho`; its parameters are checked by the law's spec
and every problem is reported together with its path. It runs on explicit dynamics or,
for a rate-independent law with a consistent tangent, on implicit quasi-statics
(`newton_krylov` with `linear_solver: gmres`, preconditioner `none` or `diagonal`, the
tangent rebuilt at every Newton iteration; a step is committed only when it converges, a
failed step is cut back or stops the run). On explicit dynamics a step whose failed points
all report status 1 is repeated with a smaller dt under `solver.time.cutback` (the
default); any other status stops the run. Small strain, full-integration HEX8 or an
installed element (`mesh.table_element`), f64, one card, isothermal, on its own integrator;
every other route and every other constitutive block beside it is refused by name. `output.fields` takes
the state names the law declares (`p`, `X1`, ...). Checkpoints hold the law's committed
state, stress and strain, and record the law's name, version, precision, state layout and,
for an installed law, the hashes of its files, and, as on every route, the nodes and faces
each boundary condition and load acts on; a restart under any other is refused by name. See `docs/libs/ticonstit/user_laws.md`.

Key constraints visible in source:

- `MeshConfig.element_type` is one of `hex8`, `hex20`, `tet4`, `tet10`, `wedge6`, or `mesh`
  (`mesh` takes the element types from disconnected HEX8/TET4 or HEX20/TET10
  blocks of the mesh file; the schema refuses it with damage). `wedge6`
  (**experimental**) needs `mesh.table_element` naming an installed wedge table; see
  `MeshConfig.table_element` below.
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
  `workflows/element-erosion.md`. `restart.restart_from` with erosion needs two material cards
  (the grouped explicit spall route); the schema refuses any other number. The retired `DamageConfig.gp_failure_threshold`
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
- `PFModelParams.params` is required on every card that builds a phase field, also with damage
  disabled.
- `PFModelParams.deviatoric_spall_closure: crack_normal` (**experimental**) runs on explicit
  dynamics with phase-field damage only. The schema refuses it on other routes, with
  `physics.thermal.enabled`, with hourglass control and with an `EOS` card.
- `MeshConfig.scale_factor` must be positive.
- `MechanicsConfig.formulation` is `total_lagrangian` (default), `updated_lagrangian`,
  or `small_strain`; `updated_lagrangian` is refused when the manager is built.
- `MechanicsConfig.analysis_type` is `quasi_static`, `explicit_dynamic`, or
  `implicit_dynamic`.
- `TimeConfig.dt` without `n_steps` sets the step count of the quasi-static,
  implicit-dynamic and thermal-only routes and of the staggered pass without
  explicit mechanics: `total / dt` steps when that is a whole number, to `1e-6`
  of a step, otherwise one more, shorter step. The last step ends on `total`
  exactly, so a ramp or table that ends there reaches its end value; a `dt`
  above `total` gives one step of length `total`. `dt: auto` is `total / 100`
  (implicit dynamics refuses it). `dt` must be finite and positive. With
  `n_steps` the run takes that many steps of `total / n_steps`, also where a
  numeric `dt` is set. A restart takes the steps left from the checkpoint's
  time with the current `total`, `dt` and `n_steps` and ends on `total`; a
  `dt` other than the checkpoint's is logged. With unchanged settings it takes
  the steps of the uninterrupted run. The explicit routes read `dt` as
  a cap on their CFL step and end on `total`, or after `n_steps` steps if that
  comes first; after a restart with
  changed solver settings they lower the checkpoint's step to the limit of the
  current `dt`, `cfl_factor` and deformed mesh, and never raise it; a limit
  below `min_dt_ratio` of the initial step stops the restart. Path
  following (`solver.path: arc_length`) counts `arc_length.max_steps`.
- `TimeConfig.cutback` is the unconverged-step policy of the implicit routes
  (implicit dynamics, quasi-static Newton including GTN, and the staggered
  thermo-mechanical route with quasi-static or implicit-dynamic mechanics) and of the grouped
  explicit rate-form trial, which is rolled back on a failed return map or a
  nonfinite state and retried with `dt * factor`. On explicit dynamics with a Law card
  it also repeats a step whose failed points all report status 1 with `dt * factor`,
  within `max_cuts` and `dt_min`, from the start of the step; growth does not apply there,
  the next step takes the normal dt. A step whose mechanical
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
  `solver.damage.on_stagger_failure`. With heat conduction a quasi-static step is also cut when
  its thermo-mechanical stagger runs out of passes under `solver.thermal.on_stagger_failure:
  raise`, when a mechanical, thermal or phase-field linear solve or a local return fails, and when
  a pass gives a non-finite field; `accept_last` still keeps a pass that is merely not converged.
  An implicit-dynamic step with heat conduction is also cut when its thermal or phase-field solve
  fails. A rollback on these routes restores the plastic heat, the temperature increment, the
  Gauss-point temperature and the temperature rates too. A thermal-only run and explicit
  mechanics are not cut. The cut-back warning and the
  `CutbackBudgetExhausted` message quote the Newton status and reason reported by
  tisolvers (for example `Newton status 'failed' (line search failed to reduce ||F||)
  after 12 iterations, ||R|| = ..., tol = ...`).
- `solver.time.cutback.max_cohesive_damage_fraction` (**experimental**, needs
  `allow_experimental: true`, default `None`) limits the fraction of remaining
  cohesive stiffness lost in one accepted substep. It requires enabled cutbacks,
  stepped quasi-static mechanics, a cohesive interface (`mesh.cohesive_block` or
  `mesh.precrack_block`) and at least one cohesive card. Every cohesive
  card must have finite positive `eta_visc` because the guard checks every point.
  Set a fraction `f` strictly between zero and one. Before committing, the
  strategy re-evaluates trial damage at the final displacement. It rolls back and
  retries if any point has `d_trial - d_old > f * (1 - d_old)`, allowing one
  machine epsilon of absolute damage for rounding. This includes relaxation at
  unchanged opening. A fully damaged point cannot trigger the limit.
  Backward Euler bounds the fraction by `dt / (eta_visc + dt)`. Allow enough
  cuts to reach `dt <= eta_visc * f / (1 - f)` when points reach their failure
  opening. This is a resolution control. Check the work balance separately
  under refinement because opening changes also affect the energy error.
  Each guarded converged trial repeats the interface evaluation and copies both
  full damage arrays to the host with `to_numpy()`. On a GPU these reads
  synchronize the device and transfer two scalars per integration point.
- `solver.time.cutback.max_cohesive_driven_damage` (**experimental**, needs
  `allow_experimental: true`, default `None`: not evaluated) retries a stepped
  quasi-static trial whose largest *driven* damage increment exceeds the bound
  `b` in (0, 1]. Per point the driven increment is `w max(h_1 - h_0, 0)`, the
  update at the trial opening less the update at the committed opening at the
  same time increment (`h` the lead of the rate-independent target over the
  committed damage, `w = dt / (eta_visc + dt)`, 1 without viscosity). Relaxation
  of a lagging, saturated or failed point does not count, so unlike
  `max_cohesive_damage_fraction` it does not flag every step of a viscous
  post-peak run; it acts where the opening drives points along the softening
  line and across failure. It requires enabled cutbacks, `solver.path: none`, a
  cohesive interface and a cohesive card (any `eta_visc`). Accepted steps carry
  `metadata["cohesive_driven_damage"]`, and `run_metadata.json` gains
  `cohesive_driven_damage: {route, limit, rejected_attempts}` at the end of the
  run. Each check is one interface pass (two law updates per point) and a host
  copy of one scalar per point.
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
  `failed` solve is never committed. Every implicit route, the coupled staggered route
  included, decides this with one test (`SolveStrategyBase._keeps_step`): with cut-back off,
  an unconverged step of a mixed-element simulation is restored to its entry state, so it is
  not committed either; every other step that is not a failed solve is committed.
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
  when it aborts). The quasi-static thermal stagger does not run Newton: it takes one linear
  mechanical solve per pass, with `solver.mechanical.preconditioner` refreshed from the tangent
  of that pass (`tangent_update_freq` and `preconditioner_update_freq` are not read). That solve
  stops at the larger of `1e-8` of the right-hand side and `solver.mechanical.atol`. Its cap is
  `nk_krylov_maxiter`. Both keys count only when the deck sets them; otherwise the cap is 500
  and the absolute tolerance `1e-12`, not the schema defaults. A file rendered with every
  default written out therefore sets them.
- `ArcLengthConfig.krylov_restart` / `krylov_restart_max` (`solver.arc_length`, beside
  `krylov_rtol` and `krylov_maxiter`) set the GMRES / FGMRES cycle and the Krylov basis
  capacity of the path solver's tangent solves. Neither has an upper bound; each basis vector
  is one displacement-sized field, and FGMRES keeps two bases (`2 * krylov_restart_max + 1`
  vectors). `krylov_restart` defaults to `solver.mechanical.nk_krylov_restart`, clamped to
  [2, 100]; under `solver.path: arc_length` a value outside that range warns at build time
  and names the key to set instead. `krylov_restart_max` defaults to the cycle (no
  escalation). When it is larger, a tangent solve that stops at `krylov_maxiter` is repeated
  from zero with the cycle doubled (capped at `krylov_restart_max`) before the attempt is
  judged, and the wider cycle is kept for the rest of the path. A solve still unconverged at
  the capacity fails the attempt as before (it is cut back). Both keys are refused with
  `linear_solver: bicgstab` or `direct`, and `krylov_restart_max` below the cycle is refused.
- `ArcLengthConfig.line_search` (`solver.arc_length`, values `armijo` and `armijo_on_cycle`
  **experimental**, need `allow_experimental: true`; default `off`) globalises the bordered
  corrector with tisolvers `CorrectorLineSearch` at its defaults. `armijo` backtracks from the
  first corrector iteration on the merit `sqrt((|R|/tol)^2 + (g/g_tol)^2)` (residual and
  constraint residual each over its convergence tolerance), at most 8 times per iteration; a
  cycle detector on the undamped residuals shortens the first trial of later iterations. It can
  change converged spherical and trial-control steps (it shortens steps that a full Newton step
  would also have brought in). `armijo_on_cycle` takes full steps, as `off`, until the detector
  first fires in an attempt and searches from then on: an attempt whose residuals never repeat
  is the attempt `off` takes (bit for bit on the tisolvers snap-back decks; the same path on the
  shipped configs of demos 29 and 30). A search that runs out of backtracks
  fails the attempt as `line_search_failed` (cut back; the failure hint names the key). Each
  backtrack is one residual evaluation at a trial state; trial states never touch committed
  history (the replay tests of the dissipation control run with both values). It does not
  make a nonsmooth switch smooth: with zero viscosity the pre-cracked beam in demo 30 still stalls where a contact
  flank meets a softening point.
- `solver.arc_length.time_per_length` and `solver.arc_length.eta_energy`
  are experimental and require `allow_experimental: true`. Under start control,
  pseudo-time defaults to attempted length divided by the initial arc length.
  This length is `dlam0` for load control, the folded lambda weight times
  `dlam0` for indirect control and the calibrated length after the first load
  step for a sphere. A fixed `time_per_length` overrides the reciprocal length.
- Under viscous dissipation control choose a reference energy increment ΔD_ref
  in joules and a viscosity ratio r at that increment. Set
  `eta_energy` (η_E) to r × ΔD_ref. The weight at target ΔD is
  ΔD / (ΔD + η_E). For example, 5% of a 200 µJ reference step gives
  η_E = 10 µJ. Keep η_E fixed when refining the steps. The entry probe and
  first energy attempt use the last accepted ΔD and dt = ΔD × η_visc / η_E.
  Each retry scales dt with its target. Reversing the load keeps dt positive.
  The operator, tangent and work all use the same `attempt_dt`.
  With distinct positive viscosities a common clock requires the alternative
  `time_per_energy` in 1/J, giving η_E = η_visc / time_per_energy per card.
  Supply exactly one positive finite energy scale for viscous dissipation control.
  With zero viscosity these scales have no effect.
- `ArcLengthControlConfig.type` selects one control: `indirect` (a linear measure of node
  sets plus `lambda_weight · Δλ`), `load_factor` (`Δλ = ds`, no measure keys; it stops at a
  limit point in λ and the error says so), `spherical`, or `dissipation` below, which needs a
  cohesive interface. λ drives each displacement entry whose value is a `ramp` or a two-row
  `tabular`; the schema refuses other time curves and `after_ramp: release` on such an entry.
  The node sets of the measure and of the rollers are named sets, not `all`.
- `ArcLengthControlConfig.type: dissipation` (`solver.arc_length.control`, **experimental**,
  needs `allow_experimental: true`) starts with the control named by `start` (`indirect`,
  the default, so decks written before the key keep their meaning; `load_factor`; or
  `spherical`), given with that control's keys (the measure keys only for `indirect`;
  `start` under another type is refused by name), and switches between steps to the energy
  the cohesive interface dissipates in the step (`InterfaceDissipation`, a trial constraint
  of the path solver, arc length in J); leaving puts the start constraint back. Entry needs
  an accepted step that dissipates: from `load_factor` it cannot happen where the limit point
  in λ is the damage onset (the error says so), and the spherical control fails at such an
  onset on the two-block snap-back deck with or without the switch.
  After each accepted step, `r = ΔD / max(|ΔW|, energy_floor_factor · Σ G_Ic dA)` with the
  trapezoidal external work `ΔW = ½ (Q₀ + Q₁) Δλ` (`Q = dW/dλ`: roller reactions on their
  travel plus the internal force on driven Dirichlet DOFs on their reference displacement) and
  the sum over the quadrature points that are not fully failed at the start (a pre-crack adds
  nothing; `G_Ic` is each region's own) (`enter_ratio`, `exit_ratio` and `energy_floor_factor` belong
  to this type only: under another type their presence is refused, whatever the value). It
  enters at `r ≥ enter_ratio` (0.05) when the step and the
  continuing-secant prediction (`ArcLengthSolver.secant_state`) both dissipate above the floor,
  seeding the arc length and the previous measure with the step's dissipation; it leaves at
  `r < exit_ratio` (0.01) or when an energy step exhausts its cut-backs, restoring the start
  constraint and its last arc length, which retries that step from the same base (no re-entry
  on it). Under energy control the arc length is bounded by `[0.01, 8] ×` the entry
  dissipation. The optional positive finite `control.max_energy_dlam` bounds
  the absolute load-factor change of a converged energy attempt, including a
  reversal. Divide the allowed travel by the roller stroke at unit load factor.
  A violation (`energy_travel`) retries with a smaller energy target from the
  same committed state. The usual fallback applies after exhausted retries.
  This limit does not apply to the starting control.
  The optional `control.max_driven_damage` (**experimental**, in (0, 1]) refuses
  a converged energy attempt whose largest driven damage increment (as for
  `solver.time.cutback.max_cohesive_driven_damage`) exceeds it (`driven_damage`,
  cut back like `energy_travel`) and caps the next energy arc length at the
  accepted one times the bound over its increment. It acts only under energy
  control. `run_metadata.json` records `cohesive_driven_damage: {route, limit,
  rejected_attempts, capped_steps}`.
  Converged attempts with `λ ≤ 0` or with a driven roller whose own load is not positive (each
  driven roller on its own, not their sum) are refused
  and cut back. The step metadata (`arc_length`) carries `constraint`, `constraint_measure`,
  `dissipation`, `work`, `ratio`, `Q`, the running totals `work_total` and `dissipation_total`
  and the step's switch events. With rollers, `roller_history.csv` adds the columns
  `constraint`, `constraint_measure`, `step_work`, `step_dissipation`, `ratio`, `work_total` and
  `dissipation_total` (only under this type, so other files keep their columns): the energy
  balance per step, external work against dissipation; `work_total - dissipation_total` is the
  estimated stored energy. It includes trapezoidal work error and the error in
  the cohesive work integral. Viscous dissipation approaches the fixed-mixity
  integral as viscosity tends to zero. When `dt` is much smaller than viscosity the energy
  constraint can lose sensitivity to cut-backs because damage growth scales with `dt`.
  For positive viscosity the history adds `step_relaxation` (dissipation at
  fixed opening on the start area, currently a serialized reduction that can limit GPU throughput) and `step_driven` (the signed remainder).
  The energy target still uses their sum. A converged energy attempt with
  nonpositive external work is refused if held relaxation supplies more
  than half of that sum. This permits driven snap-back. Rollback logs each
  failed attempt with step, control, ds, dt, iterations, force and constraint
  residuals and the solver reason. These include `max_corrector_iters`,
  `line_search_failed`, `residual_growth` and `rejected:relaxation_dominated`. Viscous runs also
  read the integrated relaxation at acceptance and during admissibility
  checks. A relaxation-dominated trial needs its work rate before acceptance.
  A path run without rollers writes no history file. Its balance is in the metadata,
  and a failure hint names an energy step that failed before the indirect retry. The entry probe of
  the continuing secant runs after the step is committed: if the provider raises there, the
  step stays accepted, the control stays indirect, and the event `lookahead_failed` and the
  reason (`lookahead_failure` in the step metadata) are recorded. The switch
  state is not checkpointed. Host cost: each accepted step reads the scalar `M` (one
  dissipation assembly and its gradient, kept on the device) and the work rate (the roller
  reactions already in the snapshot and, with a Dirichlet drive, one residual assembly and its
  copy) to the host once, the entry step one more `M` for the look-ahead; Newton iterations and
  cut-backs add none, while a converged energy attempt reads the roller loads for its
  admission. On a GPU backend this is a synchronisation per step, not per iteration. The
  gradient of `M` is checked by central differences on quad4 and quad8 faces, the two face kinds
  the manager builds (triangle faces exist in `face_elements` but no deck reaches them). The law admission of the dissipation (`require_incremental_dissipation`:
  bilinear or B-K, with or without viscosity, B-K `bk_eta > 0.5` unless `G_Ic == G_IIc`) applies to the global card and
  to every resolved `mesh.cohesive_regions` parameter row; a refused row names its region.
- `MechanicalSolverConfig.linear_solver: direct` (**experimental**, needs
  `allow_experimental: true`) replaces the inner Krylov solve of Newton and of
  `solver.path: arc_length` by a sparse LU (tisolvers `SparseDirectSolver`, Taichi
  `SparseSolver` LU/AMD) of the assembled consistent tangent: the bulk element tangents
  (with a factored hourglass stiffness), the consistent cohesive element tangents and the
  full roller node blocks, whatever `preconditioner_matrix` the operator keeps for
  preconditioners, with identity rows and columns on the Dirichlet (and velocity-held) DOFs.
  It is the matrix of the projected operator the Krylov solvers apply (the two agree to
  round-off on roller and softening cohesive decks, small strain and total Lagrangian). Newton
  and the path solver each hold one and refactorise it once per tangent assembly (Newton at
  `tangent_update_freq`; the path solver shares one factorisation between the residual and
  load-direction solves of an iterate). Its residual check uses the operator at the
  tolerance of the solve (Newton: the forcing term `eta ||R||`; arc length:
  `arc_length.krylov_rtol` / `krylov_atol`). Any failed or uncertified solve is a failed
  inner solve: Newton rejects the direction (the solve fails with the reason named), the path
  solver cuts the step back (a failed predictor solve fails the step). The `nk_krylov_*`
  settings and `arc_length.krylov_maxiter` do not apply; `arc_length.krylov_restart` /
  `krylov_restart_max` are refused. Validation refuses it, by name, unless the run is
  quasi-static `newton_krylov` / `newton_raphson` with `preconditioner: none` (an exact solve
  would ignore a preconditioner, so one is refused rather than dropped), stateless elastic bulk
  cards and cohesive cards (a viscous card, `eta_visc > 0`, too: the factorised matrix takes
  the cohesive tangents of the last operator update, which carry the attempt's time
  increment), no `composite_boxel`, no `mesh.element_type: mesh`,
  `parallel.decomposition: none`, `optimization.ti_type: f64` and no
  Dirichlet `after_ramp: release` (the identity rows are taken from the mask at setup).
  It also runs with the thermal PDE (`coupling: sequential` or `staggered`, with or without
  the thermal eigenstrain), with phase-field damage, and with both; the thermal and phase-field
  systems keep their own solvers. Damage means `model: phase_field` with one implicit phase
  field (`solver_approach: history` or `damage_solver`; `pf_type` `spall`, `asb`, `spectral` or
  `modal_amor`) on one elastic card with a `PF_model`; `gtn`, `auto`, `explicit`,
  `pf_type: coupled` and several bulk cards are refused. The quasi-static thermal stagger
  takes one linear mechanical solve per pass and uses Newton's direct solver for it, so one
  factorisation is held. Its residual check there is the larger of `1e-8` of the right-hand side
  and `solver.mechanical.atol`; a solve that fails it is cut back, or stops the run with the
  cut-back off, whatever `solver.thermal.on_stagger_failure` says. The model must have no mode
  without stiffness (a body that is not fully held, or a few HEX20 elements with the 2x2x2 rule):
  a direct solve gives such a mode an arbitrary amplitude in every pass, and the stagger does not
  converge. The factors are kept while the operator's tangent revision stands: small-strain linear elasticity without cohesive elements or rollers is
  factorised once per run, a damaged or total-Lagrangian tangent at every assembly. A tangent
  grouped by material (several elastic cards) keeps no revision and is factorised at every
  assembly. On
  CUDA the solve is NW Engine's cuDSS solver (`sparse.direct_solver`, f64); the solver
  factory refuses any other non-CPU setup before building anything (Taichi's CUDA
  `SparseSolver` is not used, see the tisolvers page). On CUDA the tangent values are built
  on the device when the engine also provides `sparse.assemble_csr_values_into`: the pattern
  is taken once from the host assembly, and each refresh sums `Sim.Ktangent`, the cohesive
  tangents and the roller blocks into one values array per solver, which cuDSS factorises in
  place (no host copy of the tangent). A model that fill cannot cover (a switchable mechanical
  operator, a tangent load without device nodal blocks, a `Sim.Ktangent` that is not an f64
  `(NELM, nd, nd)` field) is refused by name; an engine without the assembly op keeps the
  host assembly and logs why, or is refused with the thermal PDE or damage. A mixed-element mesh is refused when the solver is wired. Memory: the factors of a 3-D HEX8 mesh grow faster than the mesh (LU
  fill-in); see `docs/libs/tisolvers/sparse_direct.md`.
- A local return that does not converge (the `EVP_Uni` radial return out of iterations or
  with a stalled line search) fails the step on the implicit routes, grouped or
  single-material: the law's flag is read with each residual norm (no extra device read), and
  the step is cut back like an unconverged Newton solve. Without cut-back the run stops,
  grouped or single-material: the single-material step raises the same `RuntimeError` as a
  failed Newton solve (above), naming the local return failure, and is not committed. On the
  single-material route the warning, the
  `CutbackBudgetExhausted` message and the step's `material_failure` metadata give the number of failed local returns of the rejected
  residual evaluation and their largest relative residual `|g| / flow`. The staggered
  strategy with quasi-static mechanics reads the flag after each mechanical pass and cuts the step
  back; with cut-back off it reports the step unconverged without archiving it. An ungrouped
  explicit step reads it once after its stress update and stops the run. For a GTN card the
  integrator records the failed point of each explicit update, and the host reads these records
  every 10 steps, with the deformed-mesh time-step limit, and before it writes output, an element
  dump or a checkpoint. The run may thus stop up to 10 steps after the failure; the error names the
  step that failed. With a heat equation (`thermo_mechanical`) they are read each step.
  On the implicit single-material routes the flag of an `EVP_Uni` law is read at every iterate.
  For the implicit `GTN_Uni` return the integrator keeps its own flag, read once at the state the
  solve ended on; a coalesced point is not a failure there.
- An ungrouped explicit step with phase-field damage stops the run with a `RuntimeError` when
  the internal force (`Force`) or a damage residual (`Force_phi`, `Force_phi_shear`) holds a NaN
  or an infinity. The bounds of the damage update would otherwise hide it: `max(phi_new, phi_old)`
  returns the finite operand, which reads as no growth. On a route with a history field
  (`solver_approach: history` or `initial_damage`) the accumulated drives (`W_p_dev`,
  `W_p_vol_tensile`, `psi_vol_eos_full`) of the live elements are checked as well. The message
  names the fields, the step and its time. The check costs one device reduction and one scalar
  read per step, runs before the erosion pass and the state archive, and reaches every rank of a
  decomposed run through the shared step status. The grouped explicit spall route instead rejects
  the trial, and cuts the step back when `solver.time.cutback` is on.
- `TimeConfig.damage_subcycling` (off by default; forward-Euler phase-field route only):
  `enabled`, `max_substeps` (default 32) and `max_damage_increment` (default 0.05). With it
  on the explicit step follows the mechanical limits, capped by `max_substeps` times the
  stable damage step and by the damage-increment controller, and both damage fields advance
  in sub-sweeps at frozen mechanics and drives; see
  `workflows/forward-euler-damage-subcycling.md`.
- `MechanicsConfig.element_tangent` is `stored` (default: one dense matrix per element) or the
  experimental `quadrature`, which allocates no element matrix and applies the tangent
  at the quadrature points; see `workflows/quadrature-tangent.md`.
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
- `MaterialConfig.regions` are element sets of the mesh, by integer ID. A set takes the ID in
  its name: a plain integer, `region_<N>`, `Physical_<N>`, `Volume_<N>` or
  `gmsh:physical:<N>`; any other name gets the next ID in the order of the sets that hold
  volume cells, with a warning. For the built-in elements the sets are the element sets of an
  Abaqus file (see "Abaqus input files" in section 10) and the cell sets meshio gives for the
  named physical groups of a Gmsh 4.1 file; a Gmsh 2.2
  file, or a 4.1 file without `$PhysicalNames`, has none. For `element_type: wedge6` the physical volumes of a `.msh` file,
  2.2 and 4.1, are the element sets, named or not (`gmsh:physical:<tag>`), in the order in
  which `$PhysicalNames` lists them and then by tag. There a volume entity of a 4.1 file in several unnamed physical groups is read in the
  first only (meshio gives no other); named groups are complete. Physical surfaces of a 4.1
  file are face sets. VTK files carry no element sets.
  A card that names a region the mesh does not have is refused at set-up, with the regions of the
  mesh and the closest one; so is a mesh with elements that no card covers. A numbered set without
  cells is a known region: a card with only such regions gets a warning and is not used. A
  decomposed run compares with the whole mesh, not with the piece of a rank. A `Cohesive` card is
  the exception: its faces come from `mesh.cohesive_block` and `mesh.precrack_block`, and its
  region is a number that no region of the mesh has.
- `DamageConfig.model` is `phase_field`, `gtn`, `none`, or `auto` (per-material
  participation: a spall phase field active on some material owners only, in a narrow
  envelope that is refused elsewhere).
- `MaterialConfig.Elastic.model` is `isotropic` (`E`, `nu`), `anisotropic`
  (`C_voigt`) or `field` (`C_voigt`). `anisotropic` requires
  `formulation: total_lagrangian`; `field` runs under `total_lagrangian` or
  `small_strain`. Both are refused with phase-field damage, whose drive needs the scalar
  moduli of an isotropic card. See "Elastic stiffness field" below.
- `MaterialConfig.Cohesive.eta_visc` (**experimental**, needs `allow_experimental: true`;
  default 0, rate-independent): Duvaut-Lions viscosity of the cohesive damage, a relaxation
  time in the load time units of `solver.time` or the pseudo-time units of `solver.arc_length`.
  Each step moves the damage toward its rate-independent value by
  `dt / (eta_visc + dt)` of the gap (backward Euler, `dt` the step attempt's increment, the
  reduced one of a cut-back retry), and residual, tangent and history commit of the attempt use
  the same `dt`; between attempts no time passes. Admitted only with
  `analysis_type: quasi_static` and the thermal PDE off: explicit and implicit dynamics and the
  thermo-mechanical stagger refuse a positive value at validation. The response approaches the
  rate-independent one when `eta_visc` is small against the load increments; the stored
  (viscous) damage is the irreversibility threshold.
- `MeshConfig.table_element` (**experimental**, needs `allow_experimental: true`; default
  none, the built-in element of `element_type`): the name of an element from an installed
  `numerixweave-target/1` package (an entry point of `numerixweave.elements`), never a file or
  a path. The table is hash-checked and checked statically at validation. Only with
  `type: Law` cards; any other card, an unknown name, a refused table, a cell other than the
  8-node hexahedron on `element_type: hex8`, and a node order other than VTK's are refused by
  name. The table's stiffness rule integrates force and tangent, its mass rule the lumped mass;
  point fields are stored in the table's point order. `run_metadata.json` records the element
  and its provenance under `table_element`. See `docs/libs/ticonstit/user_laws.md`.
  With `element_type: wedge6` (**experimental**) the table must be a 6-node wedge, and the
  mesh must hold wedges only, in an `.inp` or `.msh` file (`.vtk` and `.vtu` files carry no
  element sets and are refused at validation). The reader puts
  each cell in the table's node order (matched by reference coordinates) and refuses inverted
  and degenerate elements, numbered from 0 in file order. Node, element and side sets keep
  their members; a side set with triangles and quadrilaterals is kept per face type. The
  default integration is `full`, the table's rules. The explicit step uses
  `h_e = 2 c / omega_e` of each free element with its HRZ-lumped mass, the larger value over
  the two ends of the Poisson range, and the measured Courant number of the assembled mesh.
  A pressure load (explicit and quasi-static) names a face set of the file, with triangles,
  quadrilaterals or both (physical surface groups of a `.msh` file, `gmsh:physical:<tag>`
  for an unnamed group of Gmsh 4.1), or a node set. A face set satisfies a pressure load
  only; a Dirichlet condition or another load needs a node set. On a node set every
  boundary face whose nodes are all in the set is loaded, as for HEX8; use a face set
  whenever the surface is not the whole of what its nodes enclose. Each face is matched to the one wedge it bounds and
  takes that wedge's outward order; a face of no wedge or of two, a face listed twice, and a
  node set whose faces are ambiguous are refused by name by the case check and when the run
  starts. The load follows the deformation as on HEX8 (`bc_loads/face_pressure.py`).
  VTU output writes VTK cell type 13 with the nodes in the order of the table's
  `vtk.permutation`, and records the table's point rule for `tifem-to-vtu`.
  Refused at validation, each by name: any card other than Law, heat-flux and
  radiation loads, other file formats, a table whose cell is not the
  wedge (and a wedge table with another `element_type`), mixed meshes, contact and rollers,
  cohesive and pre-crack blocks, damage and erosion, heating and phase field, decomposed
  runs, element dumps, reduced integration, hourglass control, F-bar, the
  total-Lagrangian formulation and f32.
- `MeshConfig.cohesive_tangent` is `assembled` (default) or `matrix_free` (**experimental**): the
  interface tangent as one dense matrix per element or as one 3x3 modulus per integration point.
- `MeshConfig.cohesive_tangent_variant` is `symmetric` (default) or `exact` (**experimental**,
  needs `allow_experimental: true`): the symmetric part of the cohesive law's derivative, or the
  whole derivative, which is not symmetric in mixed mode while the damage grows. `exact` needs a
  cohesive interface, `analysis_type: quasi_static`, `newton_krylov` or `newton_raphson`,
  and `linear_solver: direct` with `preconditioner: none`, or `gmres`, `gmres_fused` (not with
  `solver.path: arc_length` or implicit rollers), `fgmres` or `bicgstab` with `none`, `diagonal`
  or `block_jacobi`; every other choice is refused by name. The equations solved are the same.
  At its default the key is left out of a dumped
  configuration and of the checkpoint hashes. See `workflows/cohesive-interface.md`.
- `MeshConfig.cohesive_regions` (**experimental**, needs `allow_experimental: true`; default
  none): a list of regions of the cohesive interface of `cohesive_block` / `precrack_block`.
  Each has a `name`, one selector (`element_set`, `node_set`, `box`, `sphere`; box and sphere
  test the element centroid in reference coordinates) and one effect (`scale` factors on
  strengths, toughnesses and stiffnesses, per mode or per group; `law`, a replacement card of
  the same law kind and `eta_visc`; `initial_damage` in [0, 1], seeded as `precrack_block`
  seeds its faces). Same-kind overlaps and empty selections are refused by region and key.
  See `workflows/cohesive-interface.md`.
- `PhysicsConfig` auto-corrects `coupling_mode` to `single_physics` when only
  one physics block is active, and to `staggered` when multiple physics blocks
  are active but `single_physics` was requested.
- `PhysicsConfig.coupling_mode: monolithic` (**experimental**, needs `allow_experimental: true`)
  solves displacement and phase-field damage together; see the next section.

### Displacement and damage solved together

`physics.coupling_mode: monolithic` replaces the stagger by one Newton solve per load step
(tisolvers `BoundedBlockNewton`, `docs/libs/tisolvers/block_newton.md`). With the crack drive
`H = psi+(eps)` of the present strain it solves

- `int B^T sigma(eps, d) dV = 0` with the prescribed displacements;
- `int (a0(d) + s0(d, H)) N + k0 grad N . grad d dV = 0` for every nodal damage strictly between
  its bounds `d_n <= d <= 1`. At the lower bound the residual may be positive, at the upper one
  negative.

`d_n` is the damage of the last accepted step, so damage never heals. There is no history field:
the drive is not the largest one so far. The equations are those of `solver_approach:
damage_solver`, and a converged staggered run has the same solutions. HEX20 takes the reaction
`a0 + s0` at the nodes, as the staggered damage equation does, so its matrix is not symmetric.

```yaml
allow_experimental: true
physics:
  coupling_mode: monolithic
  mechanics: {analysis_type: quasi_static, formulation: small_strain}
  damage: {enabled: true, model: phase_field, pf_type: spectral, solver_approach: damage_solver}
solver:
  mechanical: {linear_solver: direct, preconditioner: none, rtol: 1.0e-8}
  monolithic:                  # optional; the defaults are shown
    max_iters: 30              # Newton iterations before the step is cut
    damage_rtol: 1.0e-8        # relative to Gc / (c_alpha ell) int N dV
    force_atol: null           # absolute force tolerance, in units of force
    max_backtracks: 8          # halvings in one line search
    fallback:                  # after a coupled solve that failed
      kind: none               # or staggered
      max_passes: 500
      tol: 1.0e-6              # largest relative change of a field in a settled pass
      order: null              # [u, d]; or [d, u]
      resume: 1.0e-2           # try the coupled solve at this fraction of the largest residual
```

A step is accepted by its residual alone, in two Euclidean norms:

- **Force.** The forces on the free displacements, at most `solver.mechanical.rtol` times those at
  the start of the step with the new prescribed displacements and nothing else moved. This is the
  load increment. The reactions do not count, so a small increment at a large load is solved as
  accurately as a first step.
- **Damage.** The residual of the damage equation, at most `damage_rtol` times its reference. At
  `d = d_n` only a negative residual counts, at `d = 1` only a positive one.

A step in which no prescribed displacement changes, a hold at constant load, has no increment. It is
accepted without a linear solve when its residual is still within the tolerance of the last accepted
step. A step that changes one is always measured against its own increment, however small.

`force_atol` adds an absolute force tolerance in the units of the deck. Without it the choice of
units does not change the result. `solver.mechanical.atol` is not read here, and a value other than
its default is refused.

Three things this test does not see:

- **Stiffness contrast.** The displacement of a part that hangs on a stiffness below `rtol` times
  that of the loaded part is not resolved, for example a fragment behind a finished crack. The
  staggered route has the same limit.
- **Tolerances below rounding.** Forces cannot be balanced much below 1e-13 of the internal forces.
  When `rtol` times the load increment is smaller, the step fails, and cutting it makes the
  increment smaller still. Set `force_atol`. The message of a failed step gives the residual, the
  tolerance and the reference of both equations.
- **Strongly graded meshes.** The damage residual of a node grows with the volume around it. Where
  the elements at the crack are, say, 100 times smaller than the rest, an error there counts
  little. Use a smaller `damage_rtol`.

The matrix is assembled for all four unknowns of a node and factorised once per iteration. On CUDA
the engine must provide `sparse.assemble_csr_values_into`.

When the coupled solve of a step fails, two things can follow, in this order:

1. **Fallback**, with `fallback.kind: staggered`. The solver starts again from the last accepted
   step with the new prescribed displacements, solves for `u` with `d` held and for `d` with `u`
   held, and repeats this until the coupled solve can finish. Use it when a crack jumps through
   the part within one load step: no equilibrium is near the start of the step, so neither a
   smaller step nor a damped Newton method helps. The step is accepted by the same residuals and
   tolerances as any other. With a fallback the coupled solve gives up before `max_iters` when its
   iterates go round in a circle or make no progress in 15 iterations. Every iteration of a pass
   assembles the full matrix and factorises the part of `u` or of `d` alone. The solvers of these
   parts are made, and take memory, when the fallback first runs.
2. **Cut**. If the fallback is off or fails too, the step is rolled back and cut by
   `solver.time.cutback`. When the cuts are used up, or with `cutback.enabled: false`, the run
   stops. Displacement, damage, stress, strain, internal force, prescribed values and all archived
   fields are then those of the last accepted step. The same holds after an error in the solve, in
   the evaluation of the stress or in the archive of the state: a step counts as accepted only
   when all three are done. For this every attempt copies these fields once on the device, also
   without the cut-back.

The fallback is an option of the `tisolvers` solver, described with its settings in
`docs/libs/tisolvers/block_newton.md`. The run warns the first time it is used.

Only the coupled mode has a use for it. `linear_solver: direct` with the displacement alone has one
field, and with the thermal PDE or `coupling_mode: staggered` damage the fields are already solved
one after the other, so there is no coupled solve that could fail.

It runs for HEX8 with full integration and HEX20, one isotropic elastic card with one phase field
(`spall`, `asb`, `spectral` or `modal_amor`; `canonical` with `xi` 0 or 1, or `at2_miehe`), f64 and
displacement conditions. The thermal PDE, eigenstrains, loads, contact, cohesive elements,
erosion, a start damage, hourglass control, F-bar, a `solver.damage` block and path following are
refused at their field. So is `restart.restart_from`: the scales of the solver come from the state
a run starts with, and a continued run has not been shown to equal an uninterrupted one. Writing
checkpoints is allowed.

`run_metadata.json` counts the accepted steps, rejected attempts, Newton iterations and linear
solves, also of a run that failed. Under `fallback` it has the uses and failures of the fallback,
what started it, and its passes, iterations by field, factorisations and seconds. An attempt that
ended in an exception counts as rejected; the iterations of a solve that raised are not known and
not counted.

A failed run of any analysis that writes `run_metadata.json` also has the key `failure` there:
`{step, error}`, with the number of the step in which the run stopped (the first is 1, and 0 is
before it) and the type and text of the exception. Nothing is added when the exception cannot give
its text. A run that ended well has no such key. The file is replaced in one step, so a write that
is interrupted leaves the previous one. A run that writes no `run_metadata.json` writes none when
it fails, and a decomposed run (`parallel.decomposition`) does not record the failure.

### Viscous post-peak work

Since ticonstit 0.20 the viscous dissipation books the start lag of each
point at the time-weighted driving force over the step and the rest along the
softening envelope (see the ticonstit manual, "Experimental viscous law"). It
is exact during a hold and second order in the discrete work balance of the
backward-Euler update along smooth paths: the traction trapezoid less the
change of stored energy matches the booked work to `O(Δt²)` in sum, though
not exactly step by step. Against the continuous Duvaut-Lions integral the
error stays first order, because the backward-Euler damage update is. Before
0.20 the discrete balance was first order too: during a hold above the failure opening the envelope
integral stopped at failure while the remaining stiffness still relaxed, and
the deficit scaled with Δt/η. Steps in which a point crosses onset or failure
are booked along the envelope under both rules and dominate at coarse steps.

For the stepped intact curved beam at η = 0.0001, the table sums the
1.00–1.20 mm drop at each equilibrium refinement. H = 0.002 in ramp
time (0.01 mm). R = W − ΔU − D, with the full stored energy and trapezoidal
actuator work. Orders use nominal spacings. Cutbacks occurred on the first
three grids. The stepped route does not evaluate the dissipation in its
solve, so both rules are audited on the same accepted states. The 0.20
columns are given at H and H/4; the second table below has the other spacings
to H/16.

| Step | Δt/η | D before 0.20 (mJ) | R (mJ) | R/D | Order | D 0.20 (mJ) | R (mJ) | R/D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H | 20 | 71.682 | 17.878 | 24.94% | — | 73.710 | 15.850 | 21.50% |
| H/2 | 10 | 64.813 | 15.440 | 23.82% | 0.21 | | | |
| H/4 | 5 | 67.882 | 12.019 | 17.71% | 0.36 | 72.566 | 7.334 | 10.11% |
| H/8 | 2.5 | 70.320 | 9.344 | 13.29% | 0.36 | | | |
| H/16 | 1.25 | 73.311 | 6.255 | 8.53% | 0.58 | | | |
| H/32 | 0.625 | 75.700 | 3.826 | 5.05% | 0.71 | | | |
| H/64 | 0.3125 | 77.339 | 2.171 | 2.81% | 0.82 | | | |
| H/256 | 0.078125 | 78.890 | 0.612 | 0.776% | 0.91 | | | |

Holding the H/8 equilibria fixed and refining only the cohesive time
integration along the piecewise linear motion between them (136 interface
elements, no re-equilibration) isolates the quadrature. The damage defect is
the endpoint traction trapezoid less the store change less the booked work:

| Subdivisions of H/8 | Δt/η | Defect before 0.20 (mJ) | % of D | Defect 0.20 (mJ) | % of D |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.5 | 9.346 | 13.29% | 3.596 | 4.73% |
| 4 | 0.625 | 2.041 | 3.16% | 0.272 | 0.410% |
| 16 | 0.15625 | 0.508 | 0.800% | 0.0194 | 0.030% |
| 64 | 0.0390625 | 0.128 | 0.202% | 0.00127 | 0.002% |
| 256 | 0.009765625 | 0.0319 | 0.051% | 0.00008 | 0.0001% |

The last orders are 1.00 before 0.20 and 2.00 with it. At one subdivision the
0.20 defect is 0.92 mJ for points held open and relaxing, 1.28 mJ for points
that reach full target within the step and 1.40 mJ for softening points.

The next table compares uniform steps with the experimental
`solver.time.cutback.max_cohesive_driven_damage` bound. All runs were made on one
machine (Linux arm64, CPU). The bound starts from the nominal step H, regrows after
two accepted steps and allows `max_cuts: 10` (the schema default is 6). Residual
evaluations count every attempt and measure the cost. R/D is under the 0.20 rule.
The errors are differences to uniform H/32 (Δt/η = 0.625, 3049 evaluations, R/D
0.35%) at the 20 travels all runs share: rms load over the peak load, rms relative
opening field, and largest difference in dissipated energy over its final value.

| Run | Accepted / rejected | Residual evaluations | R/D | Load error | Opening error | D error |
|---|---:|---:|---:|---:|---:|---:|
| uniform H | 27 / 5 | 310 | 21.50% | 7.49% | 41.8% | 51.3% |
| uniform H/2 | 41 / 1 | 279 | 20.79% | 6.33% | 28.0% | 46.4% |
| uniform H/4 | 83 / 2 | 508 | 10.11% | 3.67% | 17.7% | 31.8% |
| uniform H/8 | 160 / 0 | 834 | 4.72% | 2.10% | 9.7% | 19.1% |
| uniform H/16 | 320 / 0 | 1583 | 1.38% | 0.67% | 3.2% | 6.0% |
| H, bound 0.3 | 56 / 22 | 601 | 9.21% | 4.95% | 28.9% | 30.7% |
| H, bound 0.15 | 99 / 45 | 856 | 3.67% | 3.05% | 17.2% | 24.9% |
| H, bound 0.08 | 157 / 73 | 1272 | 1.94% | 1.31% | 8.2% | 10.7% |

A test on the energy balance itself was also tried, because the balance can be
measured at every step without a finer run. `CohesiveInterface.energy_defect` returns
the booked dissipation D of a step and the interface's defect r, the traction
trapezoid less the change of the secant store less D. The test refused a step with
|r| above a set fraction of D, or of the energy that fails one point if D is smaller.
It bounded the balance as intended, with R/D 1.00% in 1445 evaluations, but not the
error of the solution. Errors at equal cost, interpolated between the runs:

| Residual evaluations | Uniform: load / opening / D | Driven bound | Energy defect test |
|---:|---:|---:|---:|
| 900 | 1.8 / 8.5 / 17% | 2.7 / 16 / 22% | 3.7 / 25 / 25% |
| 1270 | 1.0 / 4.7 / 8.9% | 1.3 / 8.2 / 11% | 2.0 / 16 / 15% |

The test was not kept: at these costs its errors are the largest of the three. The
defect is second order on smooth paths, while the damage of the backward-Euler step,
and with it load and opening, is first order in Δt/η. A small R/D therefore does not
show that the step is small enough; check it by halving the step. `energy_defect`
remains as a measurement. The window is all softening, which favours uniform steps;
paths with long elastic parts were not measured. H/32 is itself first-order accurate,
so the errors of the finest rows are lower estimates.

For this drop only, H/256 = 7.8125 × 10⁻⁶ (0.0000390625 mm) was the
tested spacing below 1% imbalance under the rule before 0.20. Under the 0.20 rule
H/16 gives 1.38% and H/32 0.35%, but the load and opening still change between
them. The largest acceptable spacing remains
unknown. With `max_cohesive_damage_fraction: 0.073` and halving from H,
allow at least `max_cuts: 8` and a compatible `dt_min`. The default six
cuts reach H/64, where a saturated point still exceeds the limit and
exhausts the budget. The table used fixed refinements with the guard off.
Do not use viscous post-peak work as a reference without a step study.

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
current `Ktangent` (the quasi-static thermal stagger does so on every pass);
the small-strain integration tests check the diagonal, block-Jacobi and AMG
preconditioners after a refill (one Newton iteration, the exact answer).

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
| Element | `ElementFactory.for_config(config, ti_type)`, the one builder of the bulk element: `ElementFactory.create(mesh_config, physics_config, ti_type)`, or a `TableElement` for `mesh.table_element` (Law cards only); `create_for_mesh` for `element_type: mesh` | Element class with `nGP`, `nverts`, shape/Jacobian methods; a `TableElement` adds the mass rule (`nGP_full`, `GPs_Full`) and the table. |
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
| `FEOperatorBase`, `SwitchableFEOperator` | Matrix-free/assembled operator interfaces. | Bridge FE integrators to solvers. |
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
5. Write cell VTU (points moved by a nodal field `U` where the dump has one, else
   undeformed), optional GP point clouds, and PVD index.
Output: VTU/PVD files under <dump>/vtu or --out directory.
```

The manifest must give the node count (`nverts`) and the point count (`nGP`) of the
elements; the converter raises without them, except that an old dump of 8-node hexahedra
without `nGP` converts with 8 points, as before, and a warning. The dump of a table element
records its point rule (`quadrature`: points, weights, `N` and `dN` in the order of the
written connectivity), which SPR and the point cloud use; the built-in elements use tiprpo's
own tables. Every point value of the cloud sits at its integration point. Each field records
whether it lives at the nodes, the elements or the points (`location`), and the converter
places it by that record; a dump without it is placed by the lengths of its fields. The SPR
value of a field is the cell array `<name>_cell_spr` (`<base>_cell_spr` for `<base>_gp`;
`p_gp_cell_spr` when `p` is recovered as well), beside its cell average `<name>`
(`<base>_cell`).

The cell average of a point field of a table element is its volume average, each point
weighed by its weight times `|det J|` on the undeformed mesh. For the built-in elements it is
the plain mean of the element's points, as before; on a distorted element that differs from
the volume average. The run summary averages over the body by element volume, with the
points of a table element weighed as in the converter and those of a built-in element
counted alike.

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
| Layout | `LayoutSpec`, `tisolvers.utils.layout.Layout`, `tisolvers.nonlinear.BlockLayout` | Mapping from fields/components to solver vectors. |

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

### Abaqus input files (`.inp`)

tifem reads `.inp` files with its own reader, `tifem.Mesh.abaqus.read_abaqus`; every other
mesh format is read by meshio. `tifem.Mesh.mesh_files.read_mesh_file` picks the reader by the
file suffix, and every part of tifem that reads a mesh file goes through it. The reader
returns a `meshio.Mesh` with the layout of meshio's reader: the nodes in file order, one cell
block per `*ELEMENT` keyword in file order with the nodes of each element as the file lists
them, node sets and element sets. A file the reader cannot read exactly is refused with the
file and the line that decide it; it never drops elements or set members without an error.

Read:

- `*NODE` with `NSET=`, `SYSTEM=R` and `INPUT=`. A coordinate left out or left blank is 0.
  Fortran exponents (`1.5D+03`) are read.
- `*ELEMENT` with `TYPE=`, `ELSET=` and `INPUT=`. An element may go on over several data
  lines, with or without a trailing comma, and ends at the end of a line.
- `*NSET` and `*ELSET` with numbers, names of sets defined before, `GENERATE`, `UNSORTED`,
  `INTERNAL`, `INSTANCE=` and `INPUT=`.
- `*INCLUDE, INPUT=`, nested. The lines of the file take the place of the keyword, so a file
  of data lines can follow a `*NODE` line. A relative name is looked up in the folder of the
  file given to tifem, as Abaqus looks it up in the folder it runs in, and else beside the
  including file; two different files of that name in the two places are refused. `INPUT=` of
  `*NODE`, `*ELEMENT`, `*NSET` and `*ELSET` is looked up the same way. A cycle of includes is
  refused.
- At most one `*INSTANCE` that neither moves nor turns its part (no data lines, or a zero
  translation and a rotation of angle 0). It is read as a flat mesh with the sets of the part,
  of the instance and of the assembly (`INSTANCE=`, or numbers and names written
  `<instance>.<number>` and `<instance>.<name>`). The nodes and elements are those of the
  part, or, when the part has none, those inside the instance (an instance meshed on its own,
  as Abaqus/CAE writes it). A part that no instance uses is left out, with its nodes, elements
  and sets, with a warning. A file of one part and no instance is read as that part.
- Nodes of the assembly outside the instance (reference points). They have their own
  numbers, so node 1 of the assembly is not node 1 of the instance. No element may use them;
  they are left out of the mesh with one warning that gives their number.
- Comments (`**`) and blank lines anywhere, keywords and parameters in any case, spaces
  around commas and `=`, quoted names, keyword lines continued after a trailing comma, node
  and element numbers in any order and with gaps. The file is read as Latin-1, so comments in
  any 8-bit encoding are read; a UTF-8 byte-order mark at the start of a file is skipped.

Names (of sets, parts and instances) are compared as Abaqus compares them: a name in double
quotes exactly, case and blanks included, and any other name in upper case without its blanks.
So `"Mat"` and `"mat"` are two sets, `Mat A` and `MATA` are one, and since Abaqus keeps a name
without quotes in upper case, `"MAT"` and `mat` are one set too, while `"mat"` and `mat` are
two. The mesh keeps each name without its quotes.

Sets:

- A set keeps the spelling of its first definition, and a repeated definition adds to it.
  Node sets and element sets are separate. Two different sets that would be kept under one
  name (`"mat"` and `mat`) are refused.
- A set whose definitions are all `UNSORTED` keeps its members in the order listed, repeats
  included. A set defined both with and without `UNSORTED` is sorted by number without
  repeats, as Abaqus makes it; `*NODE, NSET=` and `*ELEMENT, ELSET=` count as definitions
  without `UNSORTED`. Any other set keeps each member once, at its first place: Abaqus sorts
  it, while tifem keeps the order of the file, so that two face sets paired row by row (a
  cohesive interface) stay paired. Membership is the same.
- The mesh keeps the members of an element set block by block. An element set of either of
  the first two kinds above that takes an element of an earlier `*ELEMENT` block after one of
  a later block is refused, since its order would be lost (and two face sets paired row by row
  would pair the wrong faces).
- A set may name only sets defined before it in the file, as in Abaqus, which reads the model
  data in order, and it takes their members at that line. A name defined later or nowhere is
  refused. Numbers may refer to nodes and elements defined anywhere in the file. A set that
  names another shares its members instead of copying them, so nesting does not make sets
  grow.
- The part (with its instance) and the assembly have their own sets. In the assembly
  `<instance>.<name>` is a set of the instance, and so is a plain name on a line of
  `INSTANCE=`; any other plain name is a set of the assembly only, so a set of the part named
  plainly from the assembly is refused, as in Abaqus. A set of the part defined again inside
  its instance is refused, as in Abaqus. A set of the part and a set of the assembly with one
  name are one set when their members are equal. Otherwise the assembly's keeps the name and
  the other is kept as `<instance>.<name>`, which is how Abaqus names it from the assembly,
  with a warning; when that other set is an element set whose name carries a region number
  (`region_1`, `1`), the file is refused instead, since the new name would change its region
  ID. `INTERNAL` sets are treated the same way.
- Nodes of the assembly leave every set. A set that holds only such nodes is left out, and
  the warning on these nodes names it. A set that also holds nodes of the mesh keeps those,
  with a warning that names it.
- Sets defined by `*NSET` and `*ELSET` come first, in the order of their first such
  definition in either scope (a set of the part and one of the assembly kept as one set take
  the earlier place); sets named only on `*NODE` or `*ELEMENT` lines follow. This is meshio's
  order. Region IDs given by position are therefore the same as with meshio for a file that
  meshio reads right, or the file is refused; this is checked on the files of the comparison
  tests and on random files of one part, one instance and element sets in both scopes. Files
  meshio misread can get other region IDs, as they should. A set name in quotes now gives the
  region of the name: meshio kept the quotes, so `"region_1"` got the region of its place
  instead of 1.

Refused, each by file and line: a node or element number given twice, a node or element
number of 2\*\*53 or more (a float64 holds whole numbers exactly below it), an element with the
wrong number of nodes or a node that is not defined, a set member that does not exist, a
`GENERATE` line whose step does not reach its last number or whose range holds more numbers
than are defined in it (checked before the range is made, so a range far past the mesh takes
no memory), an element type that has no cell in
tifem (`C3D15`, `COH3D8` and every type outside `ELEMENT_TYPES`), the keywords `*NGEN`,
`*NFILL`, `*NCOPY`, `*NMAP`, `*ELGEN`, `*ELCOPY`, `*SYSTEM`, `*PARAMETER`, `*IMPORT`,
`*SYMMETRIC MODEL GENERATION`, `*ADJUST` and `*IMPERFECTION` (which move nodes),
`*CONTACT INITIALIZATION DATA` (which moves contact nodes to close gaps or overlaps) and
`*MATRIX ASSEMBLE` (which adds elements given by their matrices), the keywords that move nodes
by a parameter (`*TIE` unless `ADJUST=NO`, `*CONTACT PAIR` with `ADJUST=`, `*CLEARANCE` with
`ADJUST=YES`, `*INITIAL CONDITIONS, TYPE=NODE REF COORDINATE`), an abbreviation of a keyword or parameter that the reader reads
or refuses (`*SYSTE`, `*INCLUD`, `*NSE`, `NS=`, `GEN`; Abaqus takes abbreviations, and
skipping them would change the mesh without a word), `*NODE, SYSTEM=` other than `R`, a
parameter of a read keyword that the reader does not know (`*NSET, ELSET=`, for example), data
lines after a keyword whose data come from `INPUT=`, a second instance, several parts and no
instance, an instance with a translation or rotation, nodes or elements in an instance of a part that has its own,
elements of the assembly outside the instance (they would use its nodes), numbers in an
element set of the assembly without `INSTANCE=`, and an `UNSORTED` set with more than
2\*\*31 - 1 members.

Skipped with their data lines: every other keyword (materials, sections, steps, boundary
conditions, surfaces, output). Only the keywords above make or move nodes and elements, while
Abaqus has several hundred others; a list of the keywords to skip would refuse ordinary files
and make no mesh safer. The general contact keyword `*CONTACT` is skipped although Abaqus
moves nodes of surfaces that overlap at the start, as it does for any contact; a model meant
to start without overlaps is not changed by it. Besides `*CONTACT`, which begins
`*CONTACT INITIALIZATION DATA`, no keyword of the manual is the beginning of one the reader
reads or refuses, so the check for abbreviations skips `*CONTACT`, `*NODE PRINT`,
`*ELEMENT OUTPUT`, `*INITIAL CONDITIONS` and the like.

Element types: every type of meshio 5.3's table (`C3D8`, `C3D8R`, `C3D20R`, `C3D4`, `C3D10`,
`C3D6`, shells, trusses, beams, ...) with the same cell, and the variants it lacks: the
`T`, `P`, `S`, `HS`, `M` forms of the solid elements, the heat-transfer elements `DC3D*` and
`DC2D*`, and the plane, axisymmetric, membrane and surface elements of the face cells (`CPS6`
and `CPS8` among them, which Gmsh writes for second-order faces). `C3D4H` is a tetrahedron
(meshio names a cell it does not have and fails). `B33` and `B33H` are two-node lines: they
are cubic beams on two nodes, which meshio read as three-node lines. A beam line with an
orientation node after its nodes (`B31` with three nodes, for example) is refused for its node
count. Nodes keep the order of the file, as in meshio; the Abaqus order of every cell read is
meshio's.

Large files: data lines are parsed by numpy a chunk of lines at a time; the Python work per
line is a strip, a look at the first character and an append. A file of 3.0 million nodes and
2.9 million HEX8 elements reads in one pass, with a peak memory of about three times the
final arrays.

Before this reader, tifem read `.inp` files with meshio 5.3, which gives a wrong mesh without
an error for some valid files: a comment inside a node, element or set block ends the block,
a set named on an `*ELEMENT` line after an unnamed block (or on two `*ELEMENT` lines) lands on
the wrong block, a set that lists two set names on one line keeps the first, a repeated set
definition replaces the earlier one, a second `*NODE` block replaces the first, element sets
inside included files are lost, numbers written `<instance>.<number>` are lost, several
instances collapse to one copy and the translation of an instance is ignored.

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
