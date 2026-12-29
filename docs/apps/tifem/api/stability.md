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
| `physics.mechanics.element_tangent` | value `quadrature` (the tangent is applied at the quadrature points and no element matrix is allocated; implicit analyses with elastic, hyperelastic, `log_strain_*`, rate-form plastic or classical GTN cards on one element type, preconditioner `none`, `diagonal` or `block_jacobi`; refused by name elsewhere; tested against the stored tangent on the CPU, no timing recorded; see `../workflows/quadrature-tangent.md`) |
| `solver.damage.phi_solver.type` | value `hybrid` (`HybridDamageSolver`; factory-supported, no smoke-demo gate) |
| `solver.thermal.type` | value `implicit_mcv` (Maxwell-Cattaneo-Vernotte hyperbolic heat transport; refused with quasi-static mechanics; numerics not yet backed by a reference test) |
| `parallel.decomposition` | `centroid_slab` sorts the elements by centroid along `parallel.axis` into one piece per rank, whose element counts differ by at most one. `recursive_bisection` halves the ranks and their elements repeatedly across the longest extent of the centroids, with the same element counts and no `parallel.axis`. Admitted for both: f64 total-Lagrangian explicit dynamics on a mesh of one element family (HEX8 with full integration, HEX20, TET4 or TET10; pressure loads on HEX8 only) with one material card: isotropic `Elastic` without damage; `PowerLawModel` with forward-Euler spall damage (`damage.model: phase_field`, no EOS); or, on HEX8 only, `JohnsonCook` with a Gruneisen `EOS` and coupled forward-Euler spall and shear damage (`pf_type: coupled`, `pf_coupling: coupled`), optionally with seeded yield scatter and with element erosion in either `mode` (`physics.damage.erosion`). Also admitted for both: f64 quasi-static and `implicit_dynamic` (Newmark) solves on the same meshes, on HEX8 also the one-point rule with `mesh.hourglass_control`, with one isotropic `Elastic` card (small strain or total Lagrangian), one `HyperElastic` card of a law without history (`neo_hookean`, `stvenant_kirchhoff`, `hgo`; total Lagrangian), one J2 plastic card (`Plastic` block, any hardening law) or one classical GTN card (`damage.model: gtn`, quasi-static, total Lagrangian; with `mesh.hourglass_control` only `PowerLawSimp` and `PowerLawModel`, small strain, quasi-static, and no GTN), any Krylov `linear_solver` and preconditioner `none`, `diagonal`, `block_jacobi` or `block_jacobi_coarse` (see `../workflows/entrypoints.md`, "Implicit runs on several GPUs"). Quasi-static runs with the `Elastic` card also take one phase field, staggered with the mechanics (`damage.model: phase_field`, `solver_approach: damage_solver` or `history`, any `phi_solver.type`; HEX8 with full integration; same page, "Fracture on several GPUs"). All of these take the `restart` block, except with erosion (same page, "Checkpoints and restart on several ranks"): `restart` itself is stable, and the files of a decomposed run share the status of this field. Which of these have run on two and four GPUs, and which on CPU ranks, is in the same page, "What has run on several GPUs". No erosion elsewhere, no damage subcycling, no `physics.damage.initial_damage`, and Taichi initialised with `default_fp=f64`; the rest is refused by name (`tifem.parallel.admission`). `parallel.axis`, `parallel.transport`, `parallel.check_ghosts` and `parallel.debug` are valid only with a decomposition and share its status |
| `parallel.refresh_every` | Refresh replicated fields after each pointwise update every N steps for debugging. Zero disables the fallback. |
| `parallel.transport` | value `nccl` (exchanged rows stay on the GPU; what has run with it is in `../workflows/entrypoints.md`, "What has run on several GPUs") |
| `python -m tifem.parallel` | the command itself, `tifem.parallel.launch` (`run_centroid_slab`, `LaunchRefused`), its exit statuses and messages: starts one rank of a run with a `parallel.decomposition` under `torchrun`, `srun`, `mpiexec` or `python -m tidist.loopback` (see `../workflows/entrypoints.md`, "Several GPUs"). Not a config path; the decomposition it requires carries the opt-in |
| `solver.mechanical.residual_floor_factor` | whole field (Newton-Krylov round-off floor of the quasi-static mechanical residual, status `converged_at_floor`; see `../document.md`) |
| `materials[].Cohesive.eta_visc` | whole field (Duvaut-Lions viscosity of the cohesive damage, backward Euler over the step's time increment; the dissipation starts each step from the committed opening of the point, which checkpoints carry since ticonstit 0.20 (an older checkpoint of a cohesive run is refused by name); admitted only with `analysis_type: quasi_static` and the thermal PDE off, where it is config-to-manager tested; refused at validation on explicit and implicit dynamics, and on the thermo-mechanical stagger; no reference test) |
| `solver.time.cutback.max_cohesive_damage_fraction` | whole field (stepped quasi-static cutback on fractional loss of remaining stiffness at any viscous cohesive point, including relaxation) |
| `solver.time.cutback.max_cohesive_driven_damage` | whole field (stepped quasi-static cutback on the largest driven cohesive damage increment `w max(h_1 - h_0, 0)`, relaxation excluded; config-to-manager tested, measured on the demo 30 viscous drop, no reference test) |
| `solver.arc_length.control.max_driven_damage` | whole field (dissipation control only: refuses an energy attempt over the same driven increment bound and caps the next energy arc length; config-to-manager tested on the two-block snap-back, not measured on demo 30) |
| `mesh.cohesive_tangent` | value `matrix_free` (the cohesive interface tangent is kept as one 3x3 modulus per integration point and applied without the dense element matrix; `MechanicalOperatorPartial` only) |
| `mesh.cohesive_tangent_variant` | value `exact` (the unsymmetric derivative of the cohesive law instead of its symmetric part, in both storage forms; quasi-static `newton_krylov` / `newton_raphson` with `direct` and preconditioner `none`, or with `gmres`, `gmres_fused`, `fgmres` or `bicgstab` and `none`, `diagonal` or `block_jacobi`, also (except `gmres_fused`) along `solver.path: arc_length` and with the thermal and phase-field staggers; `cg`, `minres`, `hp_multigrid`, `additive_schwarz`, dynamics and decomposed runs refused by name; config-to-manager tested against the symmetric tangent, no reference test; see `../workflows/cohesive-interface.md`) |
| `mesh.precrack_block` | whole field (a cohesive block whose faces start fully failed: no shear, no tension, the normal penalty in compression; beside `mesh.cohesive_block` it has the same face type and shares its law, quadrature and tangent form; given alone it is the whole interface) |
| `mesh.cohesive_regions` | whole field (parts of one cohesive interface, selected by face set, node set, or element centroid in a box or sphere, with scaled parameters, a replacement card of the same law family, or a start damage in [0, 1]; same-kind overlaps refused; per-element parameters read by the force, tangent, secant, direct-solve and arc-length paths; config-to-manager tested, no reference test; see `../workflows/cohesive-interface.md`). The replacement card's `eta_visc` keeps its own marker |
| `composite_boxel` | whole block (composite boxels with a Chen 2021 cohesive interface on tiprpo voxel HEX8 meshes; quasi-static small strain, full HEX8, f64; `interface` is one card for every phase pair or a list of cards keyed by `pair` (any phase ids; `[p, p]` for touching bodies of one phase) or by `bodies` (a body pair of a body-labelled geometry), with an optional `default`; any number of phases with a body-labelled geometry (tiprpo format version 2); phase cards are isotropic or anisotropic with one fixed orientation each; see `../workflows/composite-boxel-interface.md`) |
| `contact.rollers` | whole field (rigid cylindrical rollers, frictionless node-to-surface penalty on HEX8 surfaces; 3-D quasi-static or explicit; implicit runs take `gmres`, `fgmres` or `bicgstab` with no, `diagonal`, `block_jacobi` or `hp_multigrid` (with `fgmres`) preconditioning, which carry the roller tangent, or the experimental `direct`; refused with a `parallel.decomposition`) |
| `solver.mechanical.linear_solver` | value `direct` (sparse LU of the assembled consistent tangent, tisolvers `SparseDirectSolver`, as the inner solve of Newton and of `solver.path: arc_length`, and as the mechanical solve of the quasi-static thermal stagger; refactorised once per new tangent; CPU, or CUDA with an engine that provides `sparse.direct_solver`, one process, f64; quasi-static `newton_krylov` / `newton_raphson` with stateless elastic bulk cards and cohesive cards (viscous ones too), preconditioner `none`, no `after_ramp: release`; also with the thermal PDE and with one implicit phase field on one elastic card; refused by name elsewhere; config-to-manager tested against GMRES on roller and cohesive decks, no reference test; the thermal and damage combinations have tests against CG on small columns) |
| `physics.coupling_mode` | value `monolithic` (displacement and phase-field damage solved together by Newton's method, the damage held between its last accepted value and one; quasi-static, small strain, HEX8 with full integration or HEX20, one isotropic elastic card with one phase field, `canonical` with `xi` 0 or 1 or `at2_miehe`, `solver_approach: damage_solver`, `linear_solver: direct`, displacement conditions only, no restart from a checkpoint; refused by name elsewhere; an optional staggered fallback, `solver.monolithic.fallback`; config-to-manager tested against the closed form of the uniform bar and staggered runs on small columns; see `../document.md`) |
| `solver.monolithic` | whole block (Newton settings of `physics.coupling_mode: monolithic`, valid only with it; a step is accepted by its force residual relative to the load increment, `solver.mechanical.rtol` or the absolute `force_atol`, and its damage residual, `damage_rtol`; not resolved: parts that hang on a stiffness below `rtol` of the loaded one, increments whose tolerance is below rounding (the step fails; set `force_atol`), and errors in the smallest elements of a strongly graded mesh; `fallback` runs staggered passes after a failed coupled solve, before the step is cut) |
| `solver.mechanical.preconditioner` | value `block_jacobi_coarse` (block Jacobi with a coarse correction of the six rigid-body modes of every rank's piece, tisolvers `PieceDeflatedPreconditioner`; quasi-static and `implicit_dynamic` runs with a `parallel.decomposition` and a symmetric tangent; compared with one process on CPU ranks and on two and four GPUs, no timing recorded; see `../workflows/entrypoints.md`, "Implicit runs on several GPUs" and "What has run on several GPUs") |
| `solver.path` | value `arc_length` (load-path following with lambda driving the ramped displacements and the roller travel; quasi-static, stateless elastic bulk cards plus a cohesive card with optional viscosity, no damage, no restart; `solver.arc_length` is valid only with it and shares its status) |
| `solver.arc_length.time_per_length`, `solver.arc_length.eta_energy`, `solver.arc_length.time_per_energy` | Fixed start-control clock and viscous dissipation scale in joules (or pseudo-time per joule). |
| `solver.arc_length.control.type` | shares the status of `solver.path: arc_length` for `indirect` (default: `lambda_weight * dlambda + d(mean over plus - mean over minus of direction . u) = ds`, each node set through its mean, so the same weight suits a node pair and a whole interface; follows snap-backs while the measure grows), `load_factor` (`dlambda = ds`, plain load control with no node sets, direction or `lambda_weight`; a driven roller moves by `dlambda` times its travel; lambda only grows, so it stops at a limit point in lambda with `ds_below_min` or a failed corrector, and the error says so) and `spherical` (`|du|^2 + psi^2 dlambda^2 = ds^2`, `psi` from the first increment). Value `dissipation` is experimental on its own: it switches the path between a start control (`start`: `indirect`, the default, `load_factor` or `spherical`) and the energy the cohesive interface dissipates per step, by the ratio of dissipation to trapezoidal external work, `enter_ratio` / `exit_ratio` / `energy_floor_factor`; one bilinear or B-K cohesive interface with optional viscosity, no restart; config-to-manager tested on the two-block snap-back deck, no reference test; see `../document.md` |
| `solver.arc_length.line_search` | values `armijo` and `armijo_on_cycle` (backtracking of the bordered arc-length corrector on the residual and the constraint residual, each over its convergence tolerance, with a cycle detector that shortens the first trial when the undamped residual pattern repeats; tisolvers `CorrectorLineSearch` defaults; a search that runs out of backtracks fails the attempt as `line_search_failed`, cut back; `armijo_on_cycle` takes full steps until the detector first fires in an attempt and searches from then on; `off`, the default, takes every full Newton step). Experimental: checked on a one-unknown problem with a unilateral stop beside a softening spring and on the repository's path decks, see `../document.md` |
| `materials[].Law` | whole block (`type: Law`, a law with its own state from the ticonstit law registry, e.g. `Chaboche`, or from an installed `numerixweave-target/1` package; explicit central-difference dynamics, or implicit quasi-statics for a rate-independent law with a consistent tangent (`newton_krylov`, `gmres`, preconditioner `none` or `diagonal`, the full non-symmetric element tangent rebuilt at every Newton iteration, cut-back on a failed point; `cg`, `minres` and the other preconditioners refused by name), small strain, 3-D HEX8 with full integration or the HEX8 or 6-node wedge of an installed element table (`mesh.table_element`), one card, f64, isothermal; on explicit dynamics a step whose failed points all report status 1 is repeated with a smaller dt under `solver.time.cutback`; checkpoints hold the law's committed state under the law's name, version, layout and file hashes and the nodes and faces its boundary conditions and loads act on, and a restart under another is refused by name; every other route, constitutive block and Taylor-Quinney value is refused by name; the state is written by its declared names; config-to-manager tested against the ticonstit material-point driver on both routes, the quasi-static tangent against differences of the force and Newton's quadratic convergence, restarts against uninterrupted runs bit for bit on the CPU; see `../../../libs/ticonstit/user_laws.md`) |
| `mesh.element_type` | value `wedge6` (meshes of 6-node wedges only, with `mesh.table_element` naming an installed wedge table and `type: Law` cards; small strain, f64, explicit and quasi-static; the readers put the cells of `.inp`, `.msh`, `.vtk` and `.vtu` files in the table's node order and refuse inverted and degenerate elements by number; the explicit step uses `2 c / omega` of each free element; pressure on a face set of triangles, quadrilaterals or both (a face set satisfies a pressure load only), or on a node set whose faces are unambiguous, where every boundary face whose nodes are all in the set is loaded as for HEX8 (use a face set when the surface is not the whole of what its nodes enclose), following the deformation as on HEX8; VTU output with VTK cell type 13 in the order of the table's `vtk.permutation`; heat-flux and radiation loads, mixed meshes, contact, cohesive faces, damage, erosion, heating, phase field and decomposed runs are refused at validation; config-to-manager tested: patch test, zero modes, mass, tangent, convergence rates, a cantilever against HEX8, the material-point driver, pressure totals, uniform stress under pressure, momentum against impulse, and VTU files read back with meshio and pyvista; see `../../../libs/ticonstit/user_laws.md`) |
| `mesh.table_element` | whole field (an element from an installed `numerixweave-target/1` package, chosen by the name of its `numerixweave.elements` entry point, never a file; the table is hash-checked and checked statically before the run; only with `type: Law` cards (any other card refused by name), an 8-node hexahedron with its nodes in VTK order on `element_type: hex8` meshes; the table's stiffness rule integrates force and tangent, its mass rule the HRZ-lumped mass, and state is stored in the table's point order; config-to-manager tested: the example HEX8 table equals the class HEX8 in mass, force and tangent and on explicit, quasi-static and demo 31 runs; see `../../../libs/ticonstit/user_laws.md`) |
| `optimization.native_gtn_tangent_store` | whole field (classical GTN only: the total-Lagrangian tangent store uses the NW_Engine Mandel transform on every backend and dtype the engine provides; see below) |
| `optimization.native_generalized_gtn_lu` | whole field (generalized GTN only: the 9x9 LU of the local Newton and of the exact tangent uses the NW_Engine `solvers.lu_factor` / `solvers.lu_solve`; see below) |

With a decomposition, the launcher sets the rank count, device binding and rendezvous;
`python -m tifem.parallel` does the rest. A program of your own does it as follows.
Bind each CUDA rank before initializing Taichi with `default_fp=ti.f64`. Then call
`UnifiedSimManager(config=cfg).run()` on every rank. The manager opens the configured tidist
transport. Callers with an existing context can pass `context=ctx` and close it themselves. Rank 0
reads `mesh.file` and writes each rank's piece as arrays (`rank<k>/piece.npz`); a rank builds its
mesh from those arrays and reads no mesh file. Each rank writes its output to `output.directory/rank<k>/` (`k` zero-padded to four digits) with a partition shard
(`partition.npz`: global node and element IDs, owned-node mask); rank 0 writes
`shards_index.json`, `parallel.json` and the run's one `run_metadata.json` at the top of
`output.directory` (`tifem.parallel.output.write_run_metadata`, same keys as a serial run), and
every rank its `parallel_rank<k>.json`. A configured `debug.step_diagnostics_csv` or
`debug.solver_iteration_csv` keeps its file name and moves into `rank<k>/`, so each rank
writes its own rows to its own file. A
decomposed step reports rank-local errors on every rank as `ParallelFailure`, including the
original error message. An error on one rank inside a shared-node exchange is the exception:
its peers may already be waiting for its messages, so that rank prints the traceback and
aborts the job through the transport. So does an error on one rank inside an implicit solve. The
host-side modules `tifem.Mesh.partition`, `tifem.parallel.admission`, `tifem.parallel.checkpoint`,
`tifem.parallel.decomposition`, `tifem.parallel.local_mesh` and `tifem.parallel.output` are
experimental too.

The capability provider derives maturity from these markers: the `thermal_mcv`
workflow and the `phi_solver.type = hybrid` constraint entries carry maturity
`experimental`, and a workflow seed that selects a marked value also sets
`allow_experimental: true`. In the guided setup every other workflow sets it back to
`false`, so a document that selects another marked value needs the opt-in again.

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
  `solvers.lu_solve`, capabilities version 8 or later). The engine LU is already the
  default in f32 and f64 on x64, arm64 and CUDA (ticonstit `_LU_QUALIFIED`), so the switch
  changes the path only on another backend the engine provides it for. The generalized
  model's tangent store (the rotation and split of the phase-field consumer) has no engine
  path and is unchanged.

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
