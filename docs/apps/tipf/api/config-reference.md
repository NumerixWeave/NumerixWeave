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
| `parallel` | `ParallelConfig` (experimental, see [ParallelConfig](#parallelconfig-experimental)). |
| `allow_experimental` | `SimConfig.allow_experimental` (`bool`, default `false`): the run-level opt-in that options marked experimental require (`INV-EXP-*` in `INVARIANTS.md`). tipf's experimental options are `parallel.decomposition`, the `nccl` and `nccl_native` values of `parallel.transport`, and the `linearly_implicit` value of `solver.implicit.concentration_update` (see [stability](stability.md#experimental)). |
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
| `solver.implicit.concentration_update` | `ImplicitOptions.concentration_update`; `explicit` (default), `subcycled`, or `linearly_implicit` (**experimental**: needs `allow_experimental: true`; see [stability](stability.md#experimental)). Any value other than `explicit` lifts the model's `dt` clamps. See [strategies](../workflows/strategies-integrators.md#kks-concentration-update-solverimplicitconcentration_update). |
| `solver.implicit.subcycle` | `SubcycleOptions`; only valid with `concentration_update: subcycled`. |
| `solver.implicit.subcycle.substeps` | `SubcycleOptions.substeps`; `auto` (default, `ceil(dt / (safety · dt_c))`) or an integer ≥ 1 (must keep `dt / substeps ≤ dt_c`). |
| `solver.implicit.subcycle.safety` | `SubcycleOptions.safety`; positive, default `1.0`. |
| `solver.implicit.subcycle.max_substeps` | `SubcycleOptions.max_substeps`; ≥ 1, default `1024`; ceiling of the retry ladder. |
| `solver.implicit.subcycle.cut_factor` | `SubcycleOptions.cut_factor`; ≥ 2, default `2`. |
| `solver.implicit.subcycle.retry_on_partition_nonconvergence` | `SubcycleOptions.retry_on_partition_nonconvergence`; boolean, default `false`. |
| `solver.implicit.concentration_linear` | `ConcentrationLinearOptions`; only valid with `concentration_update: linearly_implicit` (experimental with it). |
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
| `output.handoff` | `OutputConfig.handoff`; `label`, `continuous`, or `both`. Files are `<directory>/<name>/handoff_label.npz` / `handoff_continuous.npz`; under `parallel.decomposition: x_slab` per-rank shards too, streamed into the same two files by rank 0. |

## OptimizationConfig

| Key | Validator |
|---|---|
| `optimization.ti_type` | `OptimizationConfig.ti_type`; `f32` or `f64`; enforced by `assert_precision_invariant`. Taichi's `default_fp` must be the same type: `UnifiedSimManager` refuses a mismatch (`ValueError`, serial and `x_slab`) before it allocates anything, since untyped kernel literals take `default_fp`. `tipf.backend.init_taichi_from_env` initialises Taichi to match. |

## ParallelConfig (experimental)

!!! warning "Experimental"
    `parallel.decomposition` is marked experimental, and so are the values `nccl` and
    `nccl_native` of `parallel.transport`: a config that sets either needs `allow_experimental: true`, the
    run warns once and lists them in `run_metadata.json`, and they may change or go in any
    minor release ([stability](stability.md)).

| Key | Validator |
|---|---|
| `parallel.decomposition` | `ParallelConfig.decomposition`; `none` (default) or `x_slab`. **Experimental.** `x_slab` cuts the grid along x into one slab per rank. Admitted only for `physics.model: binary_allen_cahn` or isotropic `multiphase_kks` with `solver.kind: explicit_fd`, and for `binary_allen_cahn` with `solver.kind: imex_fd` and `solver.imex.linear: minres` (the default); no mechanical coupling, isotropic; `output.format` `npz` and `vti` are both written as shards. Anything else (`imex_fd` with `gmres` or `fgmres`, or for `multiphase_kks`; `implicit_fd`; a mechanical driving force; cubic anisotropy) is refused while the config validates and again, on every rank, before any allocation. |
| `parallel.transport` | `ParallelConfig.transport`; `auto` (default: serial on one rank, the launcher's loopback connection under `python -m tidist.loopback`, `host` otherwise), `host` (mpi4py or torch.distributed gloo; ghost planes staged through host memory), `nccl` (**experimental value**: ghost planes stay on the GPU, packed into Torch CUDA buffers by the Taichi kernels and moved over NCCL; needs `TI_BACKEND=cuda`, one GPU per rank and `nw-tidist[torch]`; listed in `run_metadata.json` as `parallel.transport='nccl'`, also when `auto` resolved to it through `NW_TIDIST_TRANSPORT`), `nccl_native` (**experimental value**: Taichi CUDA buffers moved by direct NCCL calls, with mpi4py for launch and control; needs `nw-tidist[mpi]`). `cuda_mpi` is a reserved name, refused while the config validates. Valid only with `x_slab`. Read by `python -m tipf.parallel`; a context passed to `UnifiedSimManager` is used as given. With `auto`, the environment variable `NW_TIDIST_TRANSPORT` (`host` or `nccl`) chooses the transport instead, and `NW_TIDIST_NCCL_FENCE` (`stream`, the default, or `sync`) the ordering of `nccl` (see "The `nccl` transport" in the tidist transport documentation). `auto` never resolves to `nccl` without that variable, and will not until TiPF x-slab runs over `nccl`, on two GPUs and on four, have matched a one-GPU run within the comparison tolerance and the `host` transport bit for bit (see "The `nccl` transport" in the tidist transport documentation). Stalls under `nccl`: with the `sync` fence a stalled exchange raises `TransportTimeout` on that rank and the job aborts; with the default `stream` fence there is no `TransportTimeout`, and Torch's NCCL watchdog aborts the rank once the exchange has been pending longer than the process-group timeout, which is `NW_TIDIST_TIMEOUT` (seconds, default 600; not a config key). The rank's stderr then holds the watchdog's `Watchdog caught collective operation timeout` message; the NCCL log (`NCCL_DEBUG=INFO`, `NCCL_DEBUG_FILE=<dir>/nccl.%h.%p.log`) holds the communicator and transport details (see "Stalls under the `stream` fence" in the tidist transport documentation). |
| `parallel.check_halos` | `ParallelConfig.check_halos`; `false` (default). Debug mode: ghost planes are filled with NaN before every exchange (and, once at setup, those of state fields no stage reads at a neighbour, such as KKS `c`), messages carry a sequence word, and every step checks the owned `phis`/`phis_rates` (only `phis` with `imex_fd`) for non-finite values and `dt` for agreement across ranks, raising the same error on every rank. Valid only with `x_slab`. |

The rank count, device binding and rendezvous come from the launcher, not from the
config. Start one process per rank with `python -m tipf.parallel <config.yaml>` under
`srun`, `mpiexec` or `torchrun`; on a machine without MPI or a GPU,
`python -m tidist.loopback -n N tipf.parallel <config.yaml>` runs N CPU ranks connected by
the loopback transport, which `parallel.transport: auto` selects. To exercise the `host`
transport (gloo) under the same launcher, give gloo its rendezvous as well:

```bash
MASTER_ADDR=127.0.0.1 MASTER_PORT=29512 \
  python -m tidist.loopback -n 2 tipf.parallel config.yaml   # parallel.transport: host
```

`transport: nccl` needs one GPU per rank and `TI_BACKEND=cuda`, for example
`TI_BACKEND=cuda torchrun --standalone --nproc-per-node=2 -m tipf.parallel config.yaml`
(with `allow_experimental: true` in the config); every rank checks CUDA, NCCL and Taichi at
start-up and all of them refuse together if one cannot run it. `python -m tidist.selftest`
under the same launcher checks a node first.

Without `MASTER_ADDR` and `MASTER_PORT`, `transport: host` fails at start-up with
`TransportUnavailable`. A config with `x_slab` started as a single process runs the one-rank
identity. `UnifiedSimManager(config, context=ctx)` takes the `tidist.DistributedContext`
directly; without `context` it refuses an `x_slab` config, because the device binding and
the per-rank kernel cache must be set before Taichi starts, which `python -m tipf.parallel`
(`tipf.parallel.launch.run_x_slab`) does. When an exception escapes the manager on one rank
of several, that rank writes its traceback to stderr and ends the whole job through the
transport's abort.

For KKS the exchanges follow the stage schedule of the model's step plan, each field under
the face policy of the boundary field it belongs to: the old `phis` under the `phis` policy
before the rate stage, and `D_phi_i`, `c_i` (posted after the partition stage) and the
antitrapping current (posted after the rate stage) under the `c` policy, completed before
the concentration update reads them at their pre-advance values. `T`, `c`, `M_field` and the
rates are never exchanged. The initial `dt` and `dt_c` are the minimum over the ranks. The
state check after every step (`c_i`, the antitrapping current and `c` finite, `c` in
`[0, 1]`), and a `dt`
above `dt_c` on any rank, raise the serial guard's error on every rank at the end of that
step, with the partition Newton's unconverged count summed over the ranks. At every field
dump `tipf.parallel.slab.global_kks_diagnostics` reduces the global species inventory,
energy and largest simplex error: rank 0 logs them on the `tipf.parallel` logger (INFO;
`python -m tipf.parallel` sends it to stderr), and they are stored in the dump's manifest
entry and in `parallel.json`. Each rank sums its owned cells line by line along the last
axis and adds the line sums with `math.fsum`, so its inventory and energy are within a few
ulps of the exact sum and do not depend on the thread count; the ranks' values are then
summed.

For binary `imex_fd` the explicit forcing is pointwise, so no model field is exchanged; the
exchanges are those of the Helmholtz solve. Each application of `H = I + dt·L·κ·(-Δ_h)` copies
its operand's owned planes into a ghosted buffer, refreshes that buffer's ghost planes and
applies the 5-point (2-D) or 7-point (3-D) stencil on the owned planes: one exchange per
MINRES iteration, plus the true-residual checks inside the solver. MINRES iterates over the
owned planes only, padded to `ceil(Nx/R)` planes per rank, and takes
`tidist`'s reductions (`reductions=ctx.reductions`), so every dot product and norm is a
global sum with the same bits on every rank and every rank takes the same branches. With any
Dirichlet face every rank solves the lifted system `[P H P + (I - P)] w = P(b - Hg)` (a rank
whose slab has no constrained cell too), projecting each operand before its exchange, then
recovers `u = g + P w` and writes the Dirichlet slabs exactly; `Hg` costs one exchange of `g`
and is recomputed only when `dt·L·κ` changes. The solve's status and iteration count go into
the step's status check: a non-converged solve leaves `phis` at the previous step and raises
the serial `RuntimeError` on every rank, and the ranks are checked to agree on both numbers.
`IMEXStepResult.linear_residual` stays the solver's absolute true residual; `rhs_norm` (the
solved right-hand side's norm, the denominator) and `relative_residual` are recorded beside
it, on serial and `x_slab` runs alike. The rank records list the IMEX buffers (`imex.*`,
`imex_phi`, `imex_rate`) and the operand's exchange bytes (`imex_operand`).

An `x_slab` run differs from a serial one in its output only. Results agree with the serial
run within rtol 1e-10 (f64) / 1e-5 (f32). Each rank writes its owned planes, and no rank,
rank 0 included, ever holds a global array: fields leave the device in chunks of whole
planes of at most 256 MiB (`NW_TIPF_OUTPUT_CHUNK_BYTES` overrides the budget; a chunk holds
at least one plane), never through `to_numpy()`.

| File | Writer | Content |
|---|---|---|
| `shards/<name>_t<step:06d>_rank<r:04d>.npz` | every rank, `output.format: npz` | the configured `output.fields` on the owned planes, plus `global_shape`, `global_start`, `axis`, `step`, `t` |
| `shards/<name>_t<step:06d>_rank<r:04d>.vti` | every rank, `output.format: vti` | a VTK ImageData piece: the owned cells with the global extent `x0 x1 0 ny 0 nz` (node indices, N cells span N + 1 nodes, `0 1` in z for 2-D), cell data in i-fastest order, components interleaved, the serial spacing and origin |
| `<name>_t<step:06d>.pvti`, `<name>.pvd` | rank 0, `output.format: vti` | the piece index of each dump (open it in ParaView or VTK) and the time series |
| `shards_manifest.json` | rank 0 | `format: tipf.x_slab.fields`, `format_version: 1`, `status` (`running`, then `complete`), layout, owned ranges, VTI geometry, dtype and component shape of each field, and per committed dump its step, time, epoch (step + 1), shard files, piece extents and, for KKS, `diagnostics` (`inventory`, `energy`, `simplex_error`) |
| `shards/handoff_continuous_rank<r:04d>.npz`, `shards/handoff_label_rank<r:04d>.npz` | every rank | the handoff fields on the owned planes (`phis`, and `c`, `c_i`, `T` when the model has them; the int32 `phase` label), plus `global_dims`, `global_start`, `axis` and the time metadata |
| `handoff_label.npz`, `handoff_continuous.npz` | rank 0, last | the serial archives, streamed from the shards: same keys, shapes, dtypes and values as a serial run |
| `handoff_manifest.json` | rank 0 | `format: tipf.x_slab.handoff`, `format_version: 1`, mode, step, epoch, `t`, `dt`, `configured_dt`, each channel's arrays with dtype and global shape, the shards per rank, and `export`: `pending`, then `complete` with the archive `files`, or `failed` with the `error` and the `fallback` command |
| `parallel.json` | rank 0 | decomposition, rank count, global shape, owned ranges, transport; after the run, `kks_diagnostics` (KKS: step, time, epoch, inventory, energy, simplex error of every dump) |
| `parallel_rank<r:04d>.json` | every rank | host, transport, owned range, storage shape, exchange bytes per refresh, `device` (**experimental**; the rank's GPU and the run's rank-to-GPU map as `tidist.device.verify_rank_devices` checked them: `hostname`, `uuid` in `nvidia-smi`'s `GPU-…` form, `pci_bus_id`, `name`, `driver_version`, `local_rank`, `binding_source`, `visible_devices`, `mask_changed`, `verified` and `ranks`, the `[hostname, uuid]` of every rank; `verified` is `false` and the identity keys `null` on a CPU run; the whole key is `null` when the manager was given a context instead of being started by `python -m tipf.parallel`), allocation records of every storage-shaped field (one record per neighbor-map axis; the Dirichlet values, free mask and lift scratch only on a run that allocated them, a lifted `imex_fd` run: an explicit run writes its Dirichlet faces from the face values and holds none of them) and of the output staging buffers (`staging.*`, each also a device temporary of the same size); `exchange_schedules`, every exchange schedule of the run (label: the field, `phis`, `c_i` or `imex_operand`; peers; staging bytes and their location, `host` or `cuda:0` under `nccl`); after the run, `staging_allocated` lists the largest buffer actually used per purpose and, when `NW_TIDIST_PROFILE` is `host` or `sync`, `exchange_profile` gives per field the exchanges, messages and bytes sent and received, and the seconds of the pack, post, fence, wait and unpack phases; with `NW_TIPF_TIMING` set, `timings` (**experimental**; see "Timers" below) |
| `run_metadata.json` | rank 0, when the run starts | `experimental_options` |

Concatenating the shards along x in rank order gives the global arrays.
`python -m tipf.parallel.export <run dir> --dumps` streams the NPZ dump shards into the
serial `<name>_t<step:06d>.npz` archives (`--handoff` redoes the handoff archives and, in
place, records the outcome in `handoff_manifest.json`; `--out` picks the directory). Every
write is collective: each rank writes a temporary and renames it, all ranks check together,
and only then rank 0 publishes the manifest, so a write that fails on one rank raises the
same error on every rank and publishes nothing for it.

The serial handoff archives are the exception. Rank 0 streams them from the shards after
the run's last collective and after the run records, while the other ranks finish: the
export reads and writes the whole grid on one stream, so no peer waits for it under the
transport timeout (600 s, `NW_TIDIST_TIMEOUT`). Both archives are written as temporaries
and renamed together, so a failed export leaves neither. Rank 0 then records `failed` in the
manifest and exits with `HandoffExportError` (not a job abort: its peers are done); the
shards and the manifest are complete, and `python -m tipf.parallel.export <run dir>
--handoff` exports them again. A new run in the same directory first removes the manifests
of an earlier one, the files they published, any temporaries, any `handoff_label.npz` /
`handoff_continuous.npz` and `shards/`.

### Timers (experimental)

`NW_TIPF_TIMING=1` (also `true`, `yes`, `on`; an environment variable, not a config key)
switches on wall-clock timers for any run, serial or x-slab. Each timed region is bracketed
by `ti.sync()`, so it holds exactly the device work issued inside it; the added
synchronisations make a timed run slightly slower, so compare timed runs with timed runs.
Unset, no clock is read and no synchronisation added. `UnifiedSimManager.timings()` returns
the timers of the last `run()`, or `None` when the variable is unset; an x-slab run also
writes them into the rank record as `timings`:

| Key | Content |
|---|---|
| `steps` | `count`, `total_seconds`, `first_seconds` (includes kernel compilation), `steady_mean_seconds` and `steady_median_seconds` over the steps after the first, per-step `seconds`, and `linear_iters` / `linear_iters_total` when the strategy reports them. Dumps run inside a step, so a dump step is longer; the median is not affected by a few of them |
| `exchange` | x-slab: per halo-exchange phase (`post`, `complete`, `refresh`), `seconds` and `count` |
| `imex` | x-slab `imex_fd`: the counts `applications` (operator applications), `solves` and `iterations` (MINRES), and `{seconds, count}` of `solve` (the whole solve), `matvec` (the stencil kernels, exchange excluded), `exchange` (the operand exchanges, per phase) and `reductions` (the global reductions, host communication only) |
| `first_step` | the `exchange` and `imex` timers as they stood after the first step, to subtract the compilation step |

`UnifiedSimManager(..., device=record)` takes the rank's device record that `python -m
tipf.parallel` builds with `tidist.device.verify_rank_devices`; the manager only writes it
into the rank record.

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
