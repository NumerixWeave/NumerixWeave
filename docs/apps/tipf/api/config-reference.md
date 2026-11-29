# tipf Config Reference

This page maps shipped `examples/pf/**/*.yaml` keys to the validator or consumer
surface that owns them. Canonical tiPF simulation files validate through
`tipf.Sim_managers.config.schema.SimConfig`. The
`examples/pf/04_grain_structure_to_fft_elasticity/config.yaml` file is a
PF-to-FFT handoff consumer config; its FFT/mechanics keys are documented in the
consumer-key table below.

## Canonical SimConfig Keys

| Key | Validator |
|---|---|
| `version` | `ConfigLoader.from_dict` version gate; supported value is `"2.0"` (schema v2, field-keyed `bc`). Legacy `"1.0"` flat-`bc` documents are rejected — migrate with `python tools/migrate_tipf_case.py INPUT OUTPUT`. |
| `name` | `SimConfig.name`. |
| `grid` | `GridConfig`. |
| `bc` | `BCConfig`. |
| `materials` | `MaterialsConfig`. |
| `time` | `TimeConfig`. |
| `physics` | `PhysicsConfig`. |
| `solver` | `SolverConfig`. |
| `output` | `OutputConfig`. |
| `optimization` | `OptimizationConfig`. |
| `allow_experimental` | `SimConfig.allow_experimental` (`bool`, default `false`): the run-level opt-in that options marked experimental require (`INV-EXP-*` in `INVARIANTS.md`). tipf has no experimental option today, so it is accepted and has no effect. |
| `physics_complete` | Demo runner sentinel for incomplete placeholder physics; read before `SimConfig` validation. |

## GridConfig

| Key | Validator |
|---|---|
| `grid.dims` | `GridConfig.dims`; canonical tiPF configs use `2` or `3`. The FFT handoff consumer config uses a vector shape under the delegated consumer surface. |
| `grid.physical_domain` | `GridConfig.physical_domain`; length must equal `grid.dims` in canonical tiPF configs. |
| `grid.space_step` | `GridConfig.space_step`; must be positive. |
| `grid.stencil_scheme` | `GridConfig.stencil_scheme`; `Literal[3]` (both registered models require a 3-point neighbor map; the 5-point / compact stencil code paths exist in `tipf.stencils` but no model selects them). |
| `grid.n_cells_interface` | `GridConfig.n_cells_interface`; must be positive. |

## Boundary Conditions (schema v2, field-keyed)

`bc` is validated by `tipf.bcs.schema.BCConfig`, keyed by **model state-field
name** (`phis` for both models, plus `c` for KKS) — not a single flat policy
shared across every field. Full schema, per-field semantics, Dirichlet
lifting, total-species conservation, the supported strategy matrix, and
migration/rollback guidance live in
[Boundary Conditions](../workflows/boundary-conditions.md); this table is the
key-to-validator index only.

| Key | Validator |
|---|---|
| `bc.fields` | `BCConfig.fields`; `dict[str, FieldBCConfig]` keyed by model state-field name. |
| `bc.fields.<field_name>` | `FieldBCConfig`; per-face policy for one state field (`phis`, or `c` for KKS). |
| `bc.fields.<field_name>.x_min` | `FaceBCConfig`; `kind` one of `periodic`, `neumann`, or `dirichlet`. |
| `bc.fields.<field_name>.x_max` | `FaceBCConfig`; same. |
| `bc.fields.<field_name>.y_min` | `FaceBCConfig`; same. |
| `bc.fields.<field_name>.y_max` | `FaceBCConfig`; same. |
| `bc.fields.<field_name>.z_min` | `FaceBCConfig`; same (3-D grids only). |
| `bc.fields.<field_name>.z_max` | `FaceBCConfig`; same (3-D grids only). |
| `bc.fields.<field_name>.<face>.kind` | `FaceBCConfig.kind`; one of `periodic`, `neumann`, or `dirichlet`. |
| `bc.fields.<field_name>.<face>.value` | `FaceBCConfig.value`; required non-empty finite vector for `dirichlet` faces, forbidden otherwise. |

Periodic faces must be paired per axis within each field's policy: `x_min`
with `x_max`, `y_min` with `y_max`, and `z_min` with `z_max`
(`FieldBCConfig._validate_periodic_pairs`). Required field names, the active
face set for the resolved grid dimensionality, and any simplex/corner
constraints are validated by `SimConfig` once the model and grid are known.
Legacy flat `bc.x_min: <kind>` documents (schema v1) are rejected by
`extra="forbid"`, never silently coerced.

## MaterialsConfig

`MaterialsConfig` owns the material block. Nested interaction records validate
through `PhaseInteractionParams`; nested phase/species records validate through
`PhaseSpeciesParams`.

| Key | Validator |
|---|---|
| `materials.n_phases` | `MaterialsConfig.n_phases`; must be at least `1`, then cross-checked against `physics.model` capabilities. |
| `materials.n_species` | `MaterialsConfig.n_species`; must be at least `0`, then cross-checked against `physics.model` capabilities. |
| `materials.gas_constant` | `MaterialsConfig.gas_constant`; positive, default `8.31446`. |
| `materials.molar_volume` | `MaterialsConfig.molar_volume`; positive. |
| `materials.solvent_melting_temp` | `MaterialsConfig.solvent_melting_temp`; positive. |
| `materials.interactions` | `dict[str, PhaseInteractionParams]`. |
| `materials.interactions.<pair>` | Pair record such as `12`, `13`, `23`, or binary demo bookkeeping pair `01`. |
| `materials.interactions.<pair>.interface_energy` | `PhaseInteractionParams.interface_energy`; positive. |
| `materials.interactions.<pair>.mobility` | `PhaseInteractionParams.mobility`; positive. |
| `materials.interactions.<pair>.antitrapping_correction` | `PhaseInteractionParams.antitrapping_correction`; boolean. |
| `materials.interactions.<pair>.mobility_correction` | `PhaseInteractionParams.mobility_correction`; boolean. |
| `materials.phase_species` | `dict[str, PhaseSpeciesParams]`. |
| `materials.phase_species.<phase_species>` | Per-phase/species record such as `1_1`. |
| `materials.phase_species.<phase_species>.diffusion` | `PhaseSpeciesParams.diffusion`; positive. |
| `materials.phase_species.<phase_species>.slope` | `PhaseSpeciesParams.slope`; float, sign follows thermodynamic convention. |

## TimeConfig

| Key | Validator |
|---|---|
| `time.dt` | `TimeConfig.dt`; positive. |
| `time.n_steps` | `TimeConfig.n_steps`; positive integer. |

## PhysicsConfig

| Key | Validator |
|---|---|
| `physics.model` | `PhysicsConfig.model`; registered through `tipf.Models.registry`. |
| `physics.initial_condition` | `PhysicsConfig.initial_condition`; optional name validated against the resolved model's `ModelCapabilities.initial_conditions` (`multiphase_kks`: `CASE_1`..`CASE_9` from `tipf.initialization.cases.InitialConditionRegistry`; `binary_allen_cahn`: `tanh_front`). Omitted selects the model default (`CASE_2` / `tanh_front`). Forwarded to the model as legacy key `Initialization_case`. |
| `physics.temperature` | `PhysicsConfig.temperature`; optional positive float, uniform isothermal temperature [K] seeded into the KKS `T` field (default 900 K). Rejected for models whose `ModelCapabilities.isothermal` is false (`binary_allen_cahn` is athermal). Forwarded as legacy key `temperature`. |
| `physics.anisotropy` | `AnisotropyConfig`. |
| `physics.anisotropy.kind` | `AnisotropyConfig.kind`; `isotropic` is the only YAML-wired value. |
| `physics.mechanical_coupling` | `MechanicalCouplingConfig`. |
| `physics.mechanical_coupling.enabled` | Requests injected mechanical driving-force provider when true. |
| `physics.mechanical_coupling.provider` | Traceability metadata for the provider family/name. |

The cross-block validator rejects mismatched `materials.n_phases` or
`materials.n_species` for constrained models. Unknown model names list all
registered names.

## SolverConfig

| Key | Validator |
|---|---|
| `solver.kind` | `SolverConfig.kind`; `explicit_fd`, `imex_fd`, or `implicit_fd`. |
| `solver.imex` | `ImexOptions`; only valid with `solver.kind: imex_fd`. |
| `solver.imex.linear` | `ImexOptions.linear`; `minres`, `gmres`, or `fgmres`. |
| `solver.imex.tol` | `ImexOptions.tol`; positive, optional. Unset: `1e-8` for `ti_type: f64`, `1e-5` for `f32` (an f32 solve cannot reach `1e-8`). |
| `solver.implicit` | `ImplicitOptions`; only valid with `solver.kind: implicit_fd`. |
| `solver.implicit.newton_max_iter` | `ImplicitOptions.newton_max_iter`; positive. |
| `solver.implicit.krylov` | `ImplicitOptions.krylov`; `gmres`, `fgmres`, `cg`, or `bicgstab`. |
| `solver.implicit.newton_tol` | `ImplicitOptions.newton_tol`; positive. |
| `solver.implicit.phi_gate` | `ImplicitOptions.phi_gate`; `frozen` (default: the KKS activity gate is evaluated once per step on φⁿ) or `live` (legacy, re-evaluated on every Newton trial). See [strategies](../workflows/strategies-integrators.md#kks-residual-options-solverimplicitphi_gate-solverimplicitlagged_prefactor). |
| `solver.implicit.lagged_prefactor` | `ImplicitOptions.lagged_prefactor`; boolean, default `true`: the KKS pair prefactor `sqrt(φ_α φ_β)` in the backward-Euler residual is read from φⁿ. |
| `solver.implicit.concentration_update` | `ImplicitOptions.concentration_update`; `explicit` (default), `subcycled`, or `linearly_implicit`. Any value other than `explicit` lifts the model's `dt` clamps. See [strategies](../workflows/strategies-integrators.md#kks-concentration-update-solverimplicitconcentration_update). |
| `solver.implicit.subcycle` | `SubcycleOptions`; only valid with `concentration_update: subcycled`. |
| `solver.implicit.subcycle.substeps` | `SubcycleOptions.substeps`; `auto` (default, `ceil(dt / (safety · dt_c))`) or an integer ≥ 1 (must keep `dt / substeps ≤ dt_c`). |
| `solver.implicit.subcycle.safety` | `SubcycleOptions.safety`; positive, default `1.0`. |
| `solver.implicit.subcycle.max_substeps` | `SubcycleOptions.max_substeps`; ≥ 1, default `1024`; ceiling of the retry ladder. |
| `solver.implicit.subcycle.cut_factor` | `SubcycleOptions.cut_factor`; ≥ 2, default `2`. |
| `solver.implicit.subcycle.retry_on_partition_nonconvergence` | `SubcycleOptions.retry_on_partition_nonconvergence`; boolean, default `false`. |
| `solver.implicit.concentration_linear` | `ConcentrationLinearOptions`; only valid with `concentration_update: linearly_implicit`. |
| `solver.implicit.concentration_linear.solver` | `ConcentrationLinearOptions.solver`; `cg` (the only value: the operator is SPD). |
| `solver.implicit.concentration_linear.tol` | `ConcentrationLinearOptions.tol`; positive, optional. Unset: `1e-10` for `f64`, `1e-5` for `f32`. |
| `solver.implicit.concentration_linear.maxiter` | `ConcentrationLinearOptions.maxiter`; ≥ 1, default `500`. |
| `solver.newton_max_iter` | Per-cell KKS partition-Newton iteration cap. |
| `solver.newton_norm_tol` | Per-cell KKS partition-Newton norm tolerance. |
| `solver.newton_res_tol` | Per-cell KKS partition-Newton residual tolerance. |

`fgmres` is an opt-in library solver for both the IMEX stiff substep and
implicit Newton–Krylov. Existing defaults remain `minres` (IMEX) and `gmres`
(implicit). The two routes get different `fgmres` defaults: `solver.imex.linear:
fgmres` builds `FGMRESSolver` directly with the library's `restart=20`
default, while `solver.implicit.krylov: fgmres` goes through
`tisolvers.nonlinear.NewtonKrylov`, whose own default `krylov_restart=30`
applies instead, with a `krylov_restart_max` escalation ceiling of 60. The
implicit route uses device-side finite-difference scaling; residual
evaluation still obeys the existing trial-state restoration contract. A fixed
restart-block schedule may execute inactive residual callbacks for the rest
of the current block even after convergence, so callback count and useful
Krylov iteration count need not agree — bounded, by default, to at most one
restart block's worth of slack. See [FGMRES](../../tisolvers-documentation/fgmres.md).

## OutputConfig

| Key | Validator |
|---|---|
| `output.directory` | `OutputConfig.directory`. |
| `output.mode` | `OutputConfig.mode`; `step_count` or `time_interval`. |
| `output.frequency` | `OutputConfig.frequency`; positive integer. |
| `output.time_interval` | `OutputConfig.time_interval`; required when `output.mode: time_interval`. |
| `output.format` | `OutputConfig.format`; `vti` or `npz`. |
| `output.fields` | `OutputConfig.fields`; field names to emit. |
| `output.handoff` | `OutputConfig.handoff`; `label`, `continuous`, or `both`. Files are always `<directory>/<name>/handoff_label.npz` / `handoff_continuous.npz`. |

## OptimizationConfig

| Key | Validator |
|---|---|
| `optimization.ti_type` | `OptimizationConfig.ti_type`; `f32` or `f64`; enforced by `assert_precision_invariant`. |

There is no `debug` block: kernel profiling is enabled with
`ti.init(kernel_profiler=True)` and read through `tipf.debug.kernel_profiler`,
NaN/Inf and simplex checks live in `tipf.debug.invariants` / `python -m tipf.debug`,
and the manager never opens a `ti.GUI`. The former `microstructure` block,
`time.show_frame_frequency`, `output.handoff_voxel_file`,
`optimization.kernel_profiler`, and the `debug.*` flags were validated but
consumed by nothing and are rejected as unknown keys.

## PF-to-FFT Handoff Consumer Keys

The grain-structure elasticity example under `examples/pf/04_*` is not a
canonical tiPF run config. It demonstrates the downstream consumer side of a
PF label handoff. These keys are intentionally delegated to the FFT/FEM-style
consumer config surface:

| Key | Consumer surface |
|---|---|
| `grid.spacing` | FFT elasticity consumer grid spacing. |
| `grid.periodic` | FFT elasticity consumer periodic-domain flag. |
| `physics.mechanics` | Consumer mechanics block. |
| `physics.mechanics.enabled` | Consumer mechanics enable flag. |
| `physics.mechanics.formulation` | Consumer mechanics formulation, e.g. `small_strain`. |
| `physics.mechanics.analysis_type` | Consumer mechanics analysis type. |
| `physics.damage` | Consumer damage block. |
| `physics.damage.enabled` | Consumer damage enable flag. |
| `physics.damage.model` | Consumer damage model selector. |
| `materials.id` | Consumer material id in a material list entry. |
| `materials.phase` | Consumer material phase label. |
| `materials.type` | Consumer material type selector. |
| `materials.Elastic` | Consumer elastic material parameter block. |
| `materials.Elastic.K` | Consumer bulk modulus. |
| `materials.Elastic.G` | Consumer shear modulus. |
| `loading` | Consumer loading block. |
| `loading.control` | Consumer loading control mode. |
| `loading.components` | Consumer loading component list. |
| `loading.components.field` | Consumer loading component field name. |
| `loading.components.value` | Consumer loading component value. |
| `solver.time` | Consumer pseudo-time block. |
| `solver.time.total` | Consumer total pseudo-time. |
| `solver.time.n_steps` | Consumer step count. |
| `solver.time.dt` | Consumer pseudo-time step. |
| `solver.fft` | Consumer FFT backend block. |
| `solver.fft.backend` | Consumer FFT backend selector. |
| `solver.fft.scheme` | Consumer FFT scheme. |
| `solver.fft.laplacian_scheme` | Consumer Laplacian scheme. |
| `solver.mechanical` | Consumer mechanical solver block. |
| `solver.mechanical.type` | Consumer mechanical solve type. |
| `solver.mechanical.linear_solver` | Consumer linear solver selector. |
| `solver.mechanical.preconditioner` | Consumer preconditioner selector. |
| `solver.mechanical.rtol` | Consumer relative tolerance. |
| `solver.mechanical.atol` | Consumer absolute tolerance. |
| `solver.mechanical.maxiter` | Consumer maximum iterations. |
| `optimization.torch_device` | Consumer PyTorch device selector. |
