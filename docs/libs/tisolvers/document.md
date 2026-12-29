# tisolvers Package Manual

Reference manual of the `tisolvers` package (`libs/tisolvers/src/tisolvers`):
its solver families, their contracts and their consumers in this repository.

## 1. Overview

`tisolvers` provides layout-aware iterative solvers over Taichi fields. It is a
library package, so it must not depend on any workspace member. Callers inject
matrix-free operators, preconditioners, residuals, objectives, and right-hand
sides at runtime.

Primary solver families:

- `tisolvers.linear`: CG/PCG, restarted GMRES with compatibility presets, flexible GMRES, BiCGSTAB,
  MINRES, and preconditioners.
- `tisolvers.nonlinear`: Newton-Krylov, L-BFGS, Fletcher-Reeves nonlinear
  conjugate gradient, Type-II Anderson mixing, and arc-length path following.
- `tisolvers.damage`: box-constrained phase-field damage solvers, including
  FISTA, PDAS-CG, PDAS-VI, hybrid solve orchestration, and diagnostics.
- `tisolvers.eigen`: matrix-free device-resident symmetric eigenpair solvers.
- `tisolvers.utils.layout`: shared scalar/vector/matrix grid layout descriptor.

## 2. Entry Points and Workflows

### Public imports

```python
from tisolvers.utils.layout import Layout
from tisolvers.linear import CGPCGSolver, IdentityPreconditioner

layout = Layout.scalar(ndim=1, dims=(128,))
solver = CGPCGSolver(layout)
solver.set_operator(apply_A)       # y = A x, caller supplied Taichi kernel
solver.set_preconditioner(IdentityPreconditioner())
solver.finalize()
info = solver.solve(b, x)
```

Subpackage `__all__` exports define the current public surface:

- `tisolvers.linear`: `LinearSolverBase`, `PreconditionerBase`,
  `IdentityPreconditioner`, `DiagonalPreconditioner`,
  `BlockJacobiPreconditioner`, `AdditiveSchwarzPreconditioner`,
  `CGPCGSolver`, `GMRESSolver`, `GMRESSolverFused`,
  `GMRESSolverFusedV2`, `FGMRESSolver`, `BiCGSTABSolver`, `MINRESSolver`,
  `SmoothedAggregationAMGPreconditioner`, `LayoutSpec`, plus the multigrid,
  smoothed-aggregation, Schwarz, deflation, Chebyshev and sparse-operator
  symbols listed in [Public API](api/public-api.md).
- `tisolvers.nonlinear`: `NonlinearBase`, `NonlinLayout`, `LBFGSAdapter`,
  `LBFGSBoxAdapter`, `NewtonKrylov`, `FRNCGOptimizer`, `AndersonMixer`,
  `AndersonProposal`, `ArcLengthSolver`, `StepController`,
  `IterationCountController`, `IterationRatioController`, and the `Mixed*`
  projected L-BFGS surface (`MixedProjectedLBFGS`, `MixedLBFGSHistory`,
  `MixedLBFGSSettings`, `MixedLBFGSResult`, `MixedLBFGSWork`,
  `MixedObjectiveEvaluation`, `TrialEvaluationFailure`).
- `tisolvers.damage`: `DamageLayout`, `ConstrainedDamageBase`,
  `FISTASolver`, `PDASCGSolver`, `PDASVISolver`, `HybridDamageSolver`,
  `KKTChecker`, `ActiveSetAnalyzer`, `print_solver_diagnostics`,
  `compare_solvers`.
- `tisolvers.eigen`: `LOBPCGSolver`, `BatchedLOBPCGSolver`,
  `ProjectedJacobi`, `BatchedProjectedJacobi`, `BlockOrthogonalizer`,
  `EigenLayout`, `EigenStatus`, `DeviceEigenResult`.

### Consumer propagation

`CGPCGSolver` is used by `NewtonKrylov._create_linear_solver`,
`PDASVISolver._create_inner_solver`, the `apps/tifem` solver contract tests and
the `apps/tifft` solver factory tests. `PDASVISolver` is used by
`apps/tifem/src/tifem/Sim_managers/factories/solver_factory.py` and tested in
`libs/tisolvers/tests/unit/damage/test_pdas.py`.

## 3. Architecture and Dataflow

```mermaid
flowchart TD
  Layout["Layout(ndim, dims, kind)"] --> Base["Linear/Nonlinear/Damage base"]
  Base --> Fields["Taichi FieldsBuilder workspace"]
  Caller["Caller operator/objective/RHS"] --> Base
  Base --> Solver["Concrete solver"]
  Solver --> Diagnostics["dict diagnostics / residuals / convergence flags"]
  Precond["PreconditionerBase"] --> Solver
```

The base classes follow the same pattern:

1. Store a `Layout`.
2. Create a `ti.FieldsBuilder`.
3. Place common reduction/work fields.
4. Call `allocate_workspace()` for subclass fields.
5. Accept caller-supplied operator/objective functions.
6. Execute `solve()` or `step()` and return diagnostics.

No solver owns physics. `tifem` and `tifft` adapt finite-element or FFT
operators into this callable interface.

## 4. Module Inventory

The source tree has 89 Python files.

| Area | Files | Current role |
|---|---:|---|
| `linear` | 32 | Krylov solvers, preconditioners, multigrid/AMG and Schwarz builders, deflation, and sparse operators. |
| `nonlinear` | 18 | Optimization and Newton-type nonlinear solvers, Anderson mixing, arc-length path following, and the projected energy solvers. |
| `damage` | 7 | Box-constrained damage solvers and diagnostics. |
| `eigen` | 10 | Matrix-free device-resident symmetric eigenpair solvers. |
| `utils` | 18 | Shared `Layout` descriptor, backend reduction dtype (`utils.backend`), the SNode-tree budget guard (`utils.snode_trees`), two-phase partials, energy-block vectors, signed compensated reduction, and `utils.reductions` (device arithmetic and compensated-reduction primitives: `finite` (and `finite_f32`, `finite_as`, `isnan_as`, exponent-bit tests that hold under fast math), `opaque` (and its `f32` form `opaque_f32`, `opaque_as`, `opaque_zero`), `kahan_add` (and the dtype-generic `kahan_add_as`), the guarded serialized bank fold `kahan_fold_into`, the guarded Neumaier step `neumaier_add_as` (used by `SignedCompensatedReduction`), `lanes_add`, `lanes_total`, `fast_math_enabled`, and the scalar CSR row gather `csr_row_dot` shared by the three multigrid/AMG/A1 SpMV kernels; moved from `eigen.block_ops`, which re-exports them) and `utils.spd_contract` (`SPDContract`, `SPDQualificationError`, `qualify_spd_action`, `attach_spd_preconditioner`, `DeclaredSPDAction`, `chebyshev_coefficients`; moved from `eigen.preconditioners` and `linear.chebyshev_semi_iteration`, which re-export them, so `linear` declares its contract without importing `eigen`) and `utils.csr_rowsums` (host `csr_abs_row_sums` for the Gershgorin bounds). |
| package root | 4 | Dependency probe, dot-call trace accessors, and the optional-SciPy import helper (`_optional.require_scipy`). |

Gershgorin row sums: the four setup-time Gershgorin bounds (multigrid V-cycle, smoothed-prolongator damping, supernode hierarchy, eigen preconditioner) share `utils.csr_rowsums.csr_abs_row_sums` but each keeps the summation method it always used (`add_at`, `add_at`, `bincount`, `reduceat`). The methods are not bitwise equal (`reduceat` sums long rows pairwise), and the V-cycle's `beta` is set from the `add_at` value, so they are deliberately not canonicalized.

## 5. Contracts and API

### Layout

`Layout(ndim, dims, kind, vec_dim=1, mat_dim=1)` describes Taichi field shape.
`kind` is `scalar`, `vector`, or `matrix`; `axes()` maps `ndim` to `ti.i`,
`ti.ij`, or `ti.ijk`; `total_dof()` counts scalar degrees of freedom.

### Linear solver contract

`LinearSolverBase(layout, dtype=ti.f64, reduction_mode="kahan", name=...)`
requires `reduction_mode` to be `pairwise` or `kahan`. `kahan` (the default)
is a two-phase reduction — a parallel phase writing per-partition partial
sums, then a serialized on-device compensated fold — and it governs both
`dot()` and CG's fused `x`/`r`/`||r||²` update. `pairwise` is the legacy
single-scalar `ti.atomic_add` accumulation, kept selectable; on CPU it is
both slower (every thread contends for one cache line) and less accurate (a
length-n summation chain). It exposes:

- `set_operator(A_apply)`: register matrix-free `y = A x`.
- `set_preconditioner(precond)`: optional `PreconditionerBase`.
- `build_field`, `place_fields`, `build_and_place`, `finalize`: workspace
  lifecycle. `place_fields` puts each field under its own dense node
  (structure of arrays: a pass over one vector reads only that vector's
  bytes), as siblings in the solver's one SNode tree (a `place_fields` call
  after `finalize` opens a new tree). Every solver base's work vectors are
  placed this way; the exception is `nonlinear/safeguarded_anderson.py`, which
  keeps its own placement.
- `solve(b, x, rtol=1e-8, atol=1e-12, maxiter=500)`: abstract in base,
  implemented by concrete solvers.

`PreconditionerBase.apply(z, r)` computes `z = M^{-1} r`. `apply_metric(mz, x)`
defaults to identity and is overridden by metric-aware preconditioners for
MINRES-style symmetric inner products. With exactly `IdentityPreconditioner`
(or `precond=None`) MINRES skips both copies and reads `r`, `Av` and `t`
directly; it also rotates its Lanczos pair and direction chain by reference
and folds the `x` update into the direction update, with the same bits on CPU
as the copying form (the direction value is rounded to the field dtype before
the `x` update, as a stored `w` would be).

### Nonlinear solver contract

`NonlinearBase` mirrors linear field management and adds:

- `set_objective(eval_objective, eval_gradient=None, use_ad=False)`.
- `solve(x, **kwargs) -> dict`.
- `step(x, g, f_val) -> dict`.

`reduction_mode` defaults to `kahan` here too, and `NewtonKrylov` forwards its
own mode to any inner Krylov solver it constructs — so setting `"pairwise"` on
the outer solver also puts the inner one back on the legacy path.

### Newton-Krylov finite-difference product

Without a user product `NewtonKrylov` forms `J v = (F(x + h v) - F(x)) / h` with the `F(x)`
it already holds, so a product costs one residual evaluation with every inner method (none
for `v = 0`, except in FGMRES's fixed schedule). `x` and `F` are saved before the evaluation
and restored after it, also when the residual raises. `solve_linearized` evaluates `F(x)`
once at entry.

The residual callback must be a function of `x` and of state the application committed. If it
changes application state, it restores that state, or sets it again at the start of every
call. The solver restores `x` and `F` only: after a product, what the callback left belongs
to the perturbed point, so a preconditioner, a `direction_observer` or the caller must not
read it as the state at `x`.

### Newton-Krylov restart escalation

Restarted GMRES can stagnate on an ill-conditioned Jacobian. `NewtonKrylov`
widens the inner solver's effective Arnoldi cycle (doubling, capped at the
solver's `max_restart`) through `escalate_restart()` on two triggers:

- **Forward escalation.** The inner solve returned `info == 1` (iteration
  budget exhausted) and its final linear residual `||F + J delta||` is still
  above `krylov_stall_ratio * ||F||` (default `0.5`; `None` disables it). The
  step is used as usual and the next Newton iteration runs with the wider
  cycle. With an exact Jacobian-vector product a GMRES iterate started from
  zero is a descent direction whenever it reduces the linear residual at all,
  so the line search accepts stalled directions and this is the trigger that
  normally fires.
- **Retry escalation.** The line search rejected the direction. The same
  linear system is re-solved with the wider cycle before the step is
  abandoned. The last residual evaluation before it was a rejected trial, so
  a user product that reads state left by that evaluation, such as a cached
  material tangent, needs `reevaluate_before_retry=True`: the residual is
  then evaluated at the base iterate again. Without it `F` is restored
  without an evaluation.

Escalation is **monotone within one `solve()`**: the widened restart
persists across its Newton iterations and is never narrowed again (there is
no de-escalation). It is **reset** to the base value at the start of the next
`solve()`, so a later load step starts from the configured restart. A caller
that runs one Newton iteration per `solve()` (`max_iters=1`) therefore never carries an
escalation into its next iteration. Only solvers
that expose `escalate_restart` (`GMRESSolver`, its presets, and `FGMRESSolver`) and have
headroom (`max_restart > restart`) can escalate; NK-built solvers get
`krylov_restart_max` as their ceiling, and an injected solver keeps its own.

Each Newton step's diagnostics (and its `linear_work` ledger) report
`restart_escalations` — widenings in that step, retry plus forward — and
`effective_restart`, the restart the inner solve behind the step's direction
ran with (`None` for a solver without one). The `linear_work` returned by
`solve()` sums `restart_escalations` and keeps the latest `effective_restart`.
Both keys are additive to the GMRES work counts below.
See lesson L382.

### Newton-Krylov residual round-off floor

An assembled residual `F_i = sum_e f^e_i - f_ext_i` is resolved in floating point only to
about `eps * a_i`, with `a_i = sum_e |f^e_i| + |f_ext_i|`: rounding in the sum and in each
term. A tolerance below that floor cannot be met. Newton then stops `stagnated` (a step
below the resolution of `x` that does not lower `||F||`), `failed` (a rejected line
search) or `max_iters` (steps that move `||F||` at random at the noise level).

The caller can register the scale `S = ||a||_2`, computed for the last residual over the
same entries as `||F||`, with `set_residual_scale(callback)`. The assembly is the
caller's, the test is the solver's. `solve()` then returns `status='converged_at_floor'`
when both hold for an iteration:

- it made no progress: its inner solve converged (`krylov_info == 0`) and
  `||F_new|| >= 0.5 ||F_old||` (stagnation and a rejected line search included);
- `||F|| <= C * eps * S`, with `C = residual_floor_factor` (constructor, default 64) and
  `eps` the spacing of the solver dtype at 1 (f64 `2**-52`, f32 `2**-23`).

Either test alone is not enough: a stall also happens above the floor, and `C eps S` is an
upper bound of the round-off, not a measurement of it. The result adds `reason`,
`residual_floor`, `residual_scale` and `residual_floor_factor`; `x` and `F` hold the last
accepted iterate and its residual. The status is distinct from `converged` so a caller can
count such solves. Without a registered scale (the default, or `set_residual_scale(None)`)
nothing changes. The floor test runs after the tolerance test and before the `stagnated`
and `failed` checks.

### Reduction workspace

`utils.partials.TwoPhasePartialsMixin` is the single owner of the two-phase
machinery inherited by all three bases: a bank of padded partial accumulators,
the compile-time arch-shaped slot mapping (contiguous chunks + one cache line
per slot on CPU, modulo on GPU), the compensated per-lane fold, and a batched
multi-lane fold for block reductions such as GMRES's Arnoldi column. Lanes are
independent accumulators — one per scalar a fused kernel emits (`_reduce_lane`
for one, `_reduce_lanes_into` for a whole block). Its module docstring carries
the accuracy model: each slot is an uncompensated chain of length `n/P`
(P chosen so `n/P <= ~1024`) and the cross-slot fold is compensated, so the
error bound is `O((n/P + P)·eps)` instead of `O(n·eps)`.

The compensation holds under Taichi's default `fast_math=True` too. Plain
Kahan code loses it there (LLVM folds `((t + y) - t) - y` to zero), so the
folds run the guarded step of `utils.reductions` (`kahan_add_as`; the shared
serialized fold `kahan_fold_into`, also used by
`utils.energy_block_ti._fold_sum` and `linear.fgmres._finish_column`; it runs
on one thread with the running sum and compensation in registers and stores
them once, like `_reduce_lanes_into`). The
mixin reads `fast_math` per construction (`_fold_guarded`); under fast math
the folds return the sequential Kahan result bitwise, as with fast math off,
and `fast_math=False` builds compile the unguarded original operations. See
lesson L396 and the fast-math section of
[device eigensolvers](device-eigensolvers.md).

**Every** reduction goes through this one workspace — the standalone `dot()`
(`_dot_partials`), the fused per-iteration kernels, and GMRES's Arnoldi block
dot. That is deliberate: the original `dot()` had its own shape, `P` work-items
each summing a contiguous chunk *serially*, which suits a CPU and starves a
GPU. It measured as the top kernel of a whole CUDA solve on an L4 and made the
two-phase default slower than the naive one there; the shared parallel form is
~2× faster on CPU as well. One shape, both architectures — the arch-dependence
belongs in the slot mapping, not in the loop structure.

### GMRES residual and work contract

GMRESSolver and FGMRESSolver preserve the sign of the rotated triangular
pivots and reject singular or nonfinite Arnoldi data before applying a Krylov
correction. Their returned residual is the last verified unpreconditioned norm
of the finite iterate. A nonfinite updated iterate returns failure with its
nonfinite norm rather than a stale finite value. Device-side finiteness tests
are IEEE exponent-bit tests (`utils.reductions.finite_as`), so they hold under
Taichi's default `fast_math=True` as well: a NaN or infinite right-hand side
returns `info=2` from `FGMRESSolver` in both settings (it returned `info=0`
under fast math before), see `tests/unit/linear/test_fgmres.py`.

Successful exits are decided from the freshly recomputed `b - A x` reduction.
The finite comparison is performed against the fixed initial threshold on the
device; only the scalar decision and norm cross to the host. Estimated Arnoldi
convergence that misses this certificate restarts from the true residual while
budget remains.

After every call, `solver.last_solve_diagnostics` separates
`arnoldi_operator_applications`, `true_residual_verification_applications`,
`estimated_pass_true_fail_events`, `residual_replacement_restarts`, and
`singular_pivot_rejections`, and records the final true residual and fixed
acceptance threshold. Newton-Krylov aggregates those counts across inner
retries and Newton iterations. See lesson L316.

### Damage solver contract

`ConstrainedDamageBase(layout, dtype=ti.f32, reduction_mode="kahan", name=...)`
solves box-constrained damage subproblems `lb <= d <= ub`, with `lb = d_old`
and `ub = 1` or a per-dof cap field. Damage solvers default to `ti.f32`, while
reductions use `ti.f64` accumulators (the field dtype on Metal and Vulkan) and
the two-phase mode. Public wiring:

- `set_operator(apply_A)`
- `set_rhs(rhs)`
- `apply_A(y, x)`
- `solve(d, d_old, **kwargs)` in subclasses

### Block-aware smoothed aggregation for elasticity

`tisolvers.linear.supernode_aggregation` builds a smoothed-aggregation
hierarchy for vector elasticity that keeps a block structure on every level.

The default `build_hierarchy`, used by `SmoothedAggregationAMGPreconditioner`,
also aggregates by node on every level. A coarse node is one aggregate and
holds one DOF per near-null-space mode (six in 3-D), so its blocks have a fixed
size. It differs from the supernode builder in three points:

- Nodes without a strong neighbour get no coarse DOF and are left to the
  smoother. Clamped nodes kept as identity rows are the usual case; as
  aggregates of their own they would reappear on every level.
- The fine level keeps the filtered prolongator smoothing with a Gershgorin
  `ρ`, which loses part of the rotation modes. Coarse levels use the unfiltered
  smoothing and the Lanczos `ρ` described below.
- The strength graph of every level comes from the Taichi block kernels.

Coarsening that ends above `max_coarse` logs a warning with the level sizes and
the reason. The V-cycle's dense coarse solve raises a `ValueError` naming the
level sizes when the coarsest level has more than 4000 unknowns
(`multigrid_vcycle.MAX_DENSE_COARSE_NDOF`).

The preconditioner refreshes its hierarchy numerically while the fine operator
keeps its sparsity pattern, and rebuilds it when the pattern changes. An
assembler whose entries can pass through zero (a cohesive element that opens
fully, for example) keeps the pattern by building the matrix from COO triplets
with `tisolvers.linear.constrain_coo`. It turns the constrained DOFs into
identity rows and columns on the triplets and drops nothing else, so zero
entries stay stored once the triplets are summed into CSR. The Galerkin
products keep exact zeros too (`galerkin_rap`), so with a fixed fine pattern
every coarse level keeps its pattern and a refresh updates the V-cycle in place.
Strength of connection treats a stored zero as no connection, so the levels
are the same up to rounding; `operator_complexity` counts the stored zeros.
The supernode hierarchy has no numeric refresh and drops them.

A numeric refresh can run on the device. `set_device_fine_source` takes the
fine values from an object that assembles them on the device
(`tisolvers.linear.device_fine` describes the protocol), and
`EngineSpGEMMNumericRefresh` computes the coarse operators with the NW_Engine
operation `sparse.spgemm_values_into` over plans built once per topology.
`engine_rap.refresh_path(dtype)` follows the native/reference rule of
`tisolvers._nw_engine`: the engine must describe the operation for the dtype
and backend, and the triple must be in `engine_rap.QUALIFIED` (CUDA f64). It
returns the reason when the answer is the reference, and
`set_path_override("reference")` forces the host refresh. A nonzero engine
status raises a `RuntimeError`. A topology the engine cannot take (a level
with an empty operand) is computed by `TaichiRAPNumericRefresh` instead, and
`last_fallback_reason` keeps the reason, logged once. tifem's `hp_multigrid`
makes this choice itself (option `refresh_route`).

The supernode builder works as follows:

- Each DOF belongs to a supernode. On the fine level that is its mesh node
  (`node_of_dof = dof // 3`). On a coarse level it is the aggregate whose QR
  produced it, with up to six coarse DOF.
- Strength of connection uses the Frobenius norms of the variable-size blocks.
  Supernodes `I` and `J` are strong when
  `‖A_IJ‖_F ≥ θ √(‖A_II‖_F ‖A_JJ‖_F)`.
- Aggregation is the library greedy two-pass `aggregate` on that graph.
- The tentative prolongator comes from a thin QR of the near-null block of
  each aggregate, cut to its numerical rank (`|R_kk| > 1e-10 max |R_kk|`).
- Prolongator smoothing is unfiltered:
  `P = (I − ω D⁻¹ A) T` with `ω = (4/3) / ρ`.
- `ρ` comes from `estimate_jacobi_lambda_max`, an upper estimate of
  `λ_max(D⁻¹A)`. It is the Lanczos Ritz value plus its residual bound, times
  1.01, capped by the Gershgorin bound. A Gershgorin `ρ` under-smooths the
  coarse levels, and the estimate must never fall below `λ_max`.
- The Galerkin product `A_c = Pᵀ A P` runs on the scipy-free Taichi SpGEMM.

```python
from tisolvers.linear import (
    build_supernode_vcycle_preconditioner, restrict_modes, rigid_body_modes_3d,
)
B = restrict_modes(rigid_body_modes_3d(xyz_all_nodes), free=free_dof)  # six modes
T = build_supernode_vcycle_preconditioner(K0_free, B, theta=0.12)
```

`rigid_body_modes_3d(coords, rotations=True)` returns `u = a + ω × x` with
coordinates centred on the centroid. The columns are `tx, ty, tz, rx, ry, rz`.
It is exported from `supernode_aggregation` as `rigid_body_modes`.

`restrict_modes(B, free=...)` applies the Dirichlet condition for an operator
that holds the free DOF only: it zeroes the clamped rows and drops them.
`restrict_modes(B, constrained=mask)` zeroes the clamped rows and keeps the
full size, for lifted boundary conditions. Setup is host-side numpy plus
Taichi. `apply` is the device V-cycle.

**SPD contract.** `MultigridVCyclePreconditioner.spd_contract`
returns `SPDContract(fixed, linear, symmetric, positive_definite)`, so
`tisolvers.eigen.preconditioners.qualify_spd_action` admits the cycle. The
contract holds only while all of the following are true:

- `num_pre == num_post`, with at least one sweep on a multilevel hierarchy.
- Every smoother is a `ChebyshevJacobi` whose `β` comes from a rigorous
  `λ_max` bound. The library factories set this and mark it with
  `lambda_max_is_upper_bound`.
- The coarsest solve is the symmetrised dense inverse.
- No fine-level selection mask is set.

Otherwise the property is `None` and the action is refused. A one-sided cycle,
for example `num_post` set to 0 after construction, is refused.

**Qualification evidence.** On the stiffness matrix K0 of a plate test problem
(43,662 free DOF, five cells), the qualified setting is `mgsn-6-t0.12` with six modes and θ = 0.12.
The results (Taichi CPU backend, f64; see
[Measured results](device-eigensolvers.md#measured-results) and
[`evidence/k0_preconditioner_qualification.json`](evidence/k0_preconditioner_qualification.json))
are:

- κ(T K0) = 12.9–15.5.
- 41–45 PCG iterations to 1e-10.
- Levels 43,662 → ~5,250 → 1,200 → 330–384, with operator complexity 1.31.
- 9.9 nominal matvec equivalents per application and 71 MB.
- Symmetry ≤ 2e-19, additivity ≤ 5e-15, repeats bitwise equal.

With six modes the default builder reached only κ ≈ 1e4; that was measured when
its coarse levels still aggregated scalar unknowns and has not been repeated
since. With three modes the supernode builder reaches κ ≈ 1.6e4.

This library builder reproduces the tool's p2o_off0 record:

- the same level sizes and nnz, 43,662 → 5,256 → 1,200 → 330;
- operator complexity 1.3051;
- κ = 13.028 against 13.028;
- 41/41/41 PCG iterations;
- admission by `qualify_spd_action`.

Setup takes about 7 s on `ti.cpu`, against 1.6–2.1 s for the SciPy reference
builder. Most of the gap is the Taichi SpGEMM and first-call kernel
compilation.

`block_chebyshev_smoother_factory` now computes its block-Gershgorin `β` on
the stored B×B blocks of `G^{-1/2} sym(A) G^{-1/2}`, in O(nnz). The former path
built a dense n×n matrix, about 15 GB at n = 43,662. The value equals the
dense formula to rounding. The bound runs in Taichi for every block size
(`sym_eig3` for B = 3 in f64, a fixed-sweep cyclic Jacobi otherwise). It reads
the fine level's `BSR3Operator` fields directly, uses `ti.ndarray` work buffers
that are freed on return, and reads back one scalar. Which other steps of the
SA setup run on the host is described in
[SA setup on device](design/sa-setup-on-device.md).

## 6. Class and Function Reference

| Symbol | Kind | Responsibility |
|---|---|---|
| `Layout` | dataclass | Shared scalar/vector/matrix grid layout. |
| `LinearSolverBase` | base class | Field lifecycle, operator/preconditioner wiring, reductions. |
| `CGPCGSolver` | linear solver | CG/PCG for SPD systems. |
| `GMRESSolver`, `GMRESSolverFused`, `GMRESSolverFusedV2`, `FGMRESSolver` | linear solvers | restarted GMRES with compatibility presets for nonsymmetric systems; `FGMRESSolver` is right-preconditioned flexible GMRES. |
| `BiCGSTABSolver` | linear solver | BiCGSTAB iterative solve. |
| `MINRESSolver` | linear solver | MINRES with metric-aware preconditioning support. |
| `IdentityPreconditioner`, `DiagonalPreconditioner`, `BlockJacobiPreconditioner`, `AdditiveSchwarzPreconditioner` | preconditioners | Apply inverse/metric approximations. |
| `SmoothedAggregationAMGPreconditioner` | preconditioner | One symmetric smoothed-aggregation AMG V-cycle per `apply`. |
| `build_supernode_hierarchy`, `build_supernode_vcycle_preconditioner` | AMG builders | Block-aware (supernode) smoothed aggregation for elasticity; symmetric V-cycle with the eigen SPD contract. |
| `rigid_body_modes_3d`, `restrict_modes`, `estimate_jacobi_lambda_max` | AMG helpers | Six-mode near-null space, Dirichlet restriction, upper `λ_max(D⁻¹A)` estimate. |
| `NonlinearBase` | base class | Objective/gradient wiring and nonlinear workspace. |
| `NewtonKrylov` | nonlinear solver | Newton iterations with Krylov linear inner solves. |
| `LBFGSAdapter` | nonlinear solver | L-BFGS style optimization adapter. |
| `FRNCGOptimizer` | nonlinear solver | Fletcher-Reeves nonlinear conjugate gradient. |
| `ConstrainedDamageBase` | base class | Box constraints, projection, diagnostics, damage workspace. |
| `FISTASolver` | damage solver | Accelerated projected first-order damage solve. |
| `PDASCGSolver`, `PDASVISolver` | damage solvers | Primal-dual active-set damage solves. |
| `HybridDamageSolver` | damage orchestration | Combines FISTA/PDAS-style pathways. |
| `KKTChecker`, `ActiveSetAnalyzer`, `ConvergenceMonitor` | diagnostics | KKT checks, active-set stats, convergence history. |

Root helper: `tisolvers.check_dependencies(strict=False)` checks for importable
`taichi` and `numpy`, warning or raising depending on `strict`.

## 7. Algorithm Boxes

### Layout-aware solver setup

```text
Input: Layout and dtype.
1. Validate reduction mode and layout kind.
2. Create a FieldsBuilder.
3. Place common reduction fields.
4. Build temporary fields matching Layout.kind.
5. Let subclass allocate solver-specific workspace.
6. Caller wires operator/objective/RHS.
7. finalize() places fields for Taichi kernels.
8. solve() updates caller-provided state and returns diagnostics.
```

### Constrained damage problem

Source docstring defines the target problem as:

```text
min_d 0.5 * d^T A d - b^T d  subject to  lb <= d <= ub
```

The source marks `A` as a matrix-free SPD operator, `lb = d_old` for
irreversibility, and `ub = 1` (or a per-dof cap field) for the damage bound. Specific FISTA
and PDAS update details should be read from their implementation files; this
manual does not invent derivations beyond the source.

## 8. Examples

Minimal linear solver shape:

```python
import taichi as ti
from tisolvers.linear import CGPCGSolver, IdentityPreconditioner
from tisolvers.utils.layout import Layout

ti.init(arch=ti.cpu, default_fp=ti.f64)
layout = Layout.scalar(ndim=1, dims=(16,))
solver = CGPCGSolver(layout)

# Define fields and an apply_A kernel in the caller.
# solver.set_operator(apply_A)
solver.set_preconditioner(IdentityPreconditioner())
solver.finalize()
# info = solver.solve(b, x)
```

The example is intentionally incomplete because `tisolvers` requires a caller
to provide physics-specific fields and kernels.

## 9. Glossary and Conventions

| Term | Code | Meaning |
|---|---|---|
| Layout | `Layout` | Grid axes plus unknown kind. |
| Operator | `A_apply`, `_apply_A` | Caller-supplied matrix-free action. |
| Preconditioner | `PreconditionerBase` | Object applying `M^{-1}` and optionally metric `M`. |
| Reduction mode | `pairwise`, `kahan` (linear-solver default) | Dot/norm accumulation strategy. |
| Damage lower bound | `d_old`, `lb` | Irreversibility bound. |
| Damage upper bound | `ub=1.0` | Physical bound in source docstring. |
| Diagnostics | `dict` outputs | Iterations, residuals, convergence and related metadata. |

## 10. Artifacts and File Formats

`tisolvers` does not own persistent file formats. Its artifacts are runtime
Taichi fields and Python diagnostic dictionaries. Tests and consuming apps may
write CSV or simulation outputs, but those formats belong to the caller.

## 11. Validation Map

| Target | Tests |
|---|---|
| Linear solvers and layouts | `libs/tisolvers/tests/unit/linear/test_linear_solver_base.py`, `test_gmres.py`, `libs/tisolvers/tests/unit/gpu/test_solver_backend_smoke.py`. |
| Preconditioners | `test_block_jacobi.py`, `test_additive_schwarz.py`, `integration/linear/test_additive_schwarz_pcg.py`. |
| Nonlinear solvers | `test_newton_krylov.py`, `test_lbfgs.py`, `test_fr_ncg.py`. |
| Damage solvers | `test_damage_solvers.py`, `test_damage_scalar_workspace.py`, `test_pdas.py`. |
| Consumers | `apps/tifem` solver contract/factory tests and `apps/tifft` solver factory tests. |

Recommended package command:

```bash
uv run pytest libs/tisolvers/tests -x
```

## 12. Stability and Dependency Policy

Public API is subpackage-exported symbols in `linear.__all__`,
`nonlinear.__all__`, `damage.__all__`, `eigen.__all__`, plus
`utils.layout.Layout` and `check_dependencies`.

Internal API includes leading-underscore kernels, temporary fields, builder
implementation details, and solver-specific work arrays.

Dependency invariant: `libs/tisolvers` must not import any workspace member,
including `ticonstit`. Constitutive behavior and application operators are
injected by callers.

The declared runtime dependency is `numpy`; the Taichi backend (NW_Engine,
`nw-engine`) is not declared and comes from the `numerixweave-engine` bundle
(`INV-DG-6`). SciPy is the optional extra
`nw-tisolvers[scipy]`, needed only by `TwoLevelSchwarzPreconditioner`,
`SparseA1Operator.assemble` and `tisolvers.nonlinear.lbfgsb_reference`; without
it they raise `ImportError` with the install command. `import tisolvers` needs
no SciPy.

## 13. Scope of this manual

Detailed per-iteration formulas of each concrete solver are not restated here
unless the source docstrings state them.
