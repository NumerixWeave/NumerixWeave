# tifem API Stability

See [../document.md](../document.md) for the package manual.

## Public

- `tifem.Sim_managers.unified_manager.UnifiedSimManager`
- `tifem.Sim_managers.config.loader.ConfigLoader`
- `tifem.Sim_managers.config.schema.SimConfig` and nested Pydantic models
- `tifem-to-vtu`

These are the supported entry points for current examples, tests, and user
workflows.

## Semi-public

- `tifem.Sim_managers.factories.*`
- `tifem.Sim_managers.strategies.*` — the unified manager selects a strategy
  for the configured analysis and active physics. The mechanical sub-solver
  handles explicit and implicit dynamics.
- `tifem.fe_operators.*`
- `tifem.bc_loads.*`
- `tifem.IOPost.AssembleVTU.VTUAssembler` — deprecated compatibility re-export; the
  implementation now lives in `tiprpo.post` (`from tiprpo.post import
  SPRMethod, VTUAssembler`). The `tifem.IOPost.AssembleVTU` import path still
  resolves.

These are tested and used by package internals, examples, and integration
tests, but may change as the unified manager stabilizes.

## Experimental

Reachable from a config and covered by config-to-manager tests, but without an
admission-rule reference test and outside the release gate: these may change or
be removed in any minor release without a deprecation period (`INV-EXP-*` in
`INVARIANTS.md`). Each one needs the top-level `allow_experimental: true`; a run
that uses one warns once and writes `run_metadata.json` (with
`experimental_options`) to `output.directory`.

| Config path | Experimental part |
|---|---|
| `materials[].PF_model.deviatoric_spall_closure` | value `crack_normal` (fixed smeared-crack spall closure; explicit TL phase-field route only) |
| `materials[].PF_model.pf_type`, `physics.damage.pf_type` | values `spectral`, `modal_amor` (tension/compression split drives; quasi-static small-strain degraded-elastic route only, see `../workflows/phase-field-families.md`) |
| `materials[].PF_model.mechanical_degradation` | values `spectral`, `modal_amor` (split stress and tangent; same route) |
| `materials[].PF_model.params.dev_degradation_beta` | whole field (second degradation of the modal-Amor traceless modes) |
| `mesh.hourglass_tangent` | value `factored` (hourglass stabilisation tangent applied matrix-free from its factors; small-strain elastic implicit route only; slower than the assembled form when a tangent is applied many times, see `../workflows/hourglass-control.md`) |
| `solver.damage.phi_solver.type` | value `hybrid` (`HybridDamageSolver`; factory-supported, no smoke-demo gate) |
| `solver.thermal.type` | value `implicit_mcv` (Maxwell-Cattaneo-Vernotte hyperbolic heat transport; numerics not yet backed by a reference test) |
| `parallel.decomposition` | whole field, validated but refused at run start until wired: `UnifiedSimManager` raises `NotImplementedError` for any value other than `none` (distributed runs are wired in tipf). `centroid_slab` sorts the elements by centroid along `parallel.axis` into one piece of equal element count per rank. Admitted: f64 HEX8 total-Lagrangian explicit dynamics with one material card, either `Elastic` without damage or `PowerLawModel` with forward-Euler spall damage (`damage.model: phase_field`, no erosion, no damage subcycling, no `physics.damage.initial_damage`), and Taichi initialised with `default_fp=f64`; the rest is refused by name (`tifem.parallel.admission`). `parallel.axis`, `parallel.transport`, `parallel.check_ghosts` and `parallel.debug` are valid only with it and share its status |
| `parallel.transport` | value `nccl` (exchanged rows stay on the GPU; keeps its status until it has its own CUDA reference run) |
| `solver.mechanical.residual_floor_factor` | whole field (Newton-Krylov round-off floor of the quasi-static mechanical residual, status `converged_at_floor`; see `../document.md`) |
| `mesh.cohesive_tangent` | value `matrix_free` (the cohesive interface tangent is kept as one 3x3 modulus per integration point and applied without the dense element matrix; `MechanicalOperatorPartial` only) |
| `composite_boxel` | whole block (composite boxels with a Chen 2021 cohesive interface on tiprpo voxel HEX8 meshes; quasi-static small strain, full HEX8, f64; see `../workflows/composite-boxel-interface.md`) |
| `optimization.native_gtn_tangent_store` | whole field (classical GTN only: the total-Lagrangian tangent store uses the NW_Engine Mandel transform on every backend and dtype the engine provides; see below) |
| `optimization.native_generalized_gtn_lu` | whole field (generalized GTN only: the 9x9 LU of the local Newton and of the exact tangent uses the NW_Engine `solvers.lu_factor` / `solvers.lu_solve`; see below) |

With `centroid_slab`, the rank count, the device binding and the rendezvous are properties of
the launcher, not of the config; they are experimental with the decomposition. Each rank writes
its output to `output.directory/rank<k>/` (`k` zero-padded to four digits) with a partition shard
(`partition.npz`: global node and element IDs, owned-node mask); rank 0 writes
`shards_index.json`, `parallel.json` and the run's one `run_metadata.json` at the top of
`output.directory` (`tifem.parallel.output.write_run_metadata`, same keys as a serial run), and
every rank its `parallel_rank<k>.json`. The rank directories are meant to hold no
`run_metadata.json`: `tifem.parallel.output.manager_writes_run_metadata` is false under a
decomposition, and the distributed setup must skip the manager's own write for a rank's config.
That setup is not wired yet, so `UnifiedSimManager` refuses a config with `centroid_slab` at run
start, before any allocation (`NotImplementedError` naming the option), instead of running it
serially. The
host-side modules `tifem.Mesh.partition`, `tifem.parallel.admission`,
`tifem.parallel.decomposition`, `tifem.parallel.local_mesh` and `tifem.parallel.output` are
experimental too.

The capability provider derives maturity from these markers: the `thermal_mcv`
workflow and the `phi_solver.type = hybrid` constraint entries carry maturity
`experimental`, and a workflow seed that selects a marked value also sets
`allow_experimental: true`.

tifem has no separate config reference page; this table is the flag for each
experimental field.

### Native GTN paths

Two independent switches, both off by default, each turn on the NW_Engine operations of one
GTN model and nothing else; the Plastic and PF_Plastic stores and every other adapter keep
their default selection.

```yaml
allow_experimental: true
optimization:
  native_gtn_tangent_store: true    # classical GTN
  native_generalized_gtn_lu: true   # generalized GTN
```

- `native_gtn_tangent_store`: the classical GTN integrators rotate and pull back their 6x6
  tangent through the engine Mandel transform (`tensors.tensor4_transform`). The CUDA f64
  store already does so by default; the switch extends it to every other backend and dtype
  the engine provides.
- `native_generalized_gtn_lu`: the generalized GTN return factors and solves its 9x9 Newton
  system, and the six tangent solves, with the engine LU (`solvers.lu_factor` and
  `solvers.lu_solve`, capabilities version 7 or later). The generalized model's tangent
  store (the rotation and split of the phase-field consumer) has no engine path and is
  unchanged.

Precedence: the process-wide `_nw_engine.set_path_override` (tests and measurements) wins
over both switches: `"reference"` forces the reference even with a switch on, `"native"`
forces the engine everywhere. Without an override a body takes the engine when its triple
is in the qualified set or its switch is on. A switch on an engine that lacks the operation
(upstream Taichi, an older capabilities version, or an unsupported backend or dtype) falls
back to the reference, as the other adapters do; it does not raise. Differentiated kernels
always take the reference. A switch set on a run without the matching GTN integrator logs a
warning and has no effect. Results agree with the reference to rounding, not bit for bit.

Measured on one GB10, f64, native over reference: the classical GTN store and update at
262,144 points took 0.83 of the time on CUDA and 0.81 on the CPU, with a first launch of
0.9 s against 2.5 s; the generalized GTN return took 0.82 on CUDA at 262,144 points but
1.16 at 4,096 points and 1.09 on the CPU, so the generalized path is slower on small fields
and on the CPU. Neither has run on an A100 or on x86_64.

## Internal

- Leading-underscore helper kernels and modules.

## Dependency Surface

`apps/tifem` may consume workspace libraries (`ticonstit`, `tisolvers`,
`tiprpo`, `tidist`, `nw_capabilities`) and third-party runtime dependencies declared in
`apps/tifem/pyproject.toml`. It must not import another app or any bundle.
