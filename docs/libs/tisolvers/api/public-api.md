# tisolvers public API

The public solver surface is the exported subpackage API. See the package
manual for contracts and examples.

## Linear

| Symbol | Role |
|---|---|
| `LinearSolverBase` | Layout-aware field lifecycle and operator/preconditioner wiring |
| `PreconditionerBase` | Base preconditioner interface |
| `IdentityPreconditioner` | Identity preconditioner |
| `DiagonalPreconditioner` | Diagonal SPD preconditioner |
| `BlockJacobiPreconditioner` | Block Jacobi preconditioner |
| `AdditiveSchwarzPreconditioner` | Additive Schwarz preconditioner |
| `CGPCGSolver` | CG/PCG solver |
| `GMRESSolver`, `GMRESSolverFused`, `GMRESSolverFusedV2` | Restarted left-preconditioned GMRES. With `reorth=True`, `reorth_policy` selects selective (`dgks`) or unconditional (`always`) reorthogonalization. Both aliases default to unconditional reorthogonalization and restart 30. Fused defaults to `small_solve_backend="host"`, FusedV2 to `"auto"` (device where supported). |
| `FGMRESSolver` | Right-preconditioned flexible GMRES with device-resident iteration state; see [FGMRES](../fgmres.md) |
| `BiCGSTABSolver` | BiCGSTAB solver |
| `SparseDirectSolver` | Experimental sparse LU of an assembled CSR (CPU, one rank), same `solve` triple with a residual check; see [Sparse direct solve](../sparse_direct.md) |
| `MINRESSolver` | MINRES solver; after each `solve`, `last_rhs_norm` holds the `‖b‖` of its stopping rule (global on a distributed solve) |
| `SmoothedAggregationAMGPreconditioner` | Symmetric AMG V-cycle preconditioner |
| `MultigridVCyclePreconditioner` | Multigrid V-cycle over an AMG hierarchy |
| `build_vcycle_preconditioner` | V-cycle factory |
| `default_chebyshev_smoother_factory`, `block_chebyshev_smoother_factory` | Scalar/block smoother factories |
| `NpCSR`, `as_npcsr` | NumPy-backed CSR shim and coercion helper |
| `spgemm_csr`, `spgemm_product`, `galerkin_rap` | Sparse products and Galerkin coarsening |
| `AMGLevel`, `build_hierarchy`, `aggregate` | AMG hierarchy construction |
| `tentative_prolongator`, `tentative_prolongator_nullspace`, `smooth_prolongator` | Prolongation construction |
| `strength_of_connection`, `block_strength_of_connection` | Strength graphs |
| `rigid_body_modes`, `operator_complexity` | AMG nullspace/complexity helpers |
| `build_supernode_hierarchy`, `build_supernode_vcycle_preconditioner` | Block-aware (supernode) smoothed aggregation for elasticity; see [Package Manual](../document.md#block-aware-smoothed-aggregation-for-elasticity) |
| `supernode_strength_of_connection`, `supernode_tentative_prolongator`, `estimate_jacobi_lambda_max` | Supernode strength graph, rank-revealing tentative prolongator, upper `λ_max(D⁻¹A)` estimate |
| `rigid_body_modes_3d`, `restrict_modes` | Six rigid-body modes (`tx, ty, tz, rx, ry, rz`) and their Dirichlet restriction |
| `AdditiveSchwarzPartition`, `TwoLevelSchwarzPreconditioner` | Two-level Schwarz (`TwoLevelSchwarzPreconditioner` needs the `nw-tisolvers[scipy]` extra) |
| `BSR3Operator`, `scalar_csr_to_bsr_arrays` | 3×3 block sparse operator and conversion |
| `ChebyshevJacobi`, `BlockJacobiCholesky` | On-device smoothers |
| `SparseA1Operator`, `PRapCoarseOperator` | p-refinement fine/coarse operators (`SparseA1Operator.assemble` needs the `nw-tisolvers[scipy]` extra) |
| `PTransferRegistry`, `get_p_table`, `get_r_table`, `get_p_vector_form` | p-transfer registry |
| `LayoutSpec` | Solver field-layout description |
| `NumericRefreshBackend`, `HostScipyNumericRefresh`, `TaichiRAPNumericRefresh` | Numeric refresh interfaces |
| `PreconditionedChebyshevSemiIteration`, `chebyshev_coefficients` | Fixed-degree preconditioned Chebyshev polynomial action and its step/momentum coefficients |
| `SymmetricallyScaledPreconditioner` | `z = W P W r` with a voxel-wise weight `W` |
| `CoarseSpace`, `DeflatedPreconditioner`, `RitzCoarseSpaceBuilder` | Coarse-space deflation of a base preconditioner, with Ritz near-null vectors from a short Arnoldi run |
| `PieceCoarseSpace`, `PieceDeflatedPreconditioner` | Experimental: rigid-body modes of each rank's piece as a coarse correction for PCG on several ranks; see [Distributed reductions](../reduction-provider.md#coarse-correction-with-the-rigid-body-modes-of-each-piece) |
| `FixedMulticycle`, `CholeskyCoarseSolve` | Zero-start fixed odd multicycle (symmetric V-cycle) and an SPD-checked exact coarse inverse |
| `PackedTriangularBlockOperator`, `pack_triangles`, `BatchedBandOperator` | Dense lower-triangular `L Y` / `Lᵀ Y` actions on packed rows, and a batched `Lᵀ D_f L` operator sharing one `L` |

## Nonlinear

- `NonlinearBase`
- `NonlinLayout`
- `LBFGSAdapter`
- `LBFGSBoxAdapter`
- `MixedLBFGSHistory`
- `MixedLBFGSSettings`
- `MixedLBFGSResult`
- `MixedLBFGSWork`
- `MixedObjectiveEvaluation`
- `MixedProjectedLBFGS`
- `TrialEvaluationFailure`
- `NewtonKrylov`
- `FRNCGOptimizer`
- `AndersonMixer`, `AndersonProposal` — Type-II Anderson mixer on one or more
  compact scalar channels, and the diagnostics of one proposal
- `ArcLengthSolver` — Crisfield arc-length (Riks) path following of
  `R(u, λ) = 0` through limit points and snap-backs; matrix-free two-solve
  bordering on GMRES / FGMRES / BiCGSTAB, pluggable step control, limit-point
  and turning-point reports, opt-in per-step diagnostics (`history=`); one
  host read per corrector iteration. See [arc_length.md](../arc_length.md).
- `StepController`, `IterationCountController`, `IterationRatioController` —
  the arc-length step-control seam (`next_ds` / optional `cutback_ds` /
  optional `reject`) and its two built-in rules.
- `BlockField`, `BlockLayout`, `BlockVector`, `BlockOperator`, `BoundedBlockNewton`,
  `BlockNewtonSettings`, `BlockNewtonResult` — experimental: one Newton solve of several
  fields together, with bounds on some of them. See
  [block_newton.md](../block_newton.md).
- `BlockFallback`, `BlockFallbackReport` — experimental: staggered passes after a coupled solve
  that failed, and what they did. Also importable from `tisolvers.block_fallback` without Taichi.

The `Mixed*` surface is the opt-in projected energy solver. It
operates through `EnergyBlockVector`, stores secant pairs in the fixed mixed
metric, applies the current free-damage selector as a positive `Q H Q`
sandwich, and performs at most one projected-gradient restart. Applications
remain responsible for objective assembly, projection, transactional local
state, energy-resolution estimates, and the final physical certificate. Trial
failures retain the application's mandatory classification when no admissible
energy comparison exists. Work accounting counts every successful
gradient-producing evaluation, including valid Armijo rejections, separately
from invalid local trials. The problem declares worst-case certificate costs
for reservation, while its returned certificate must provide actual integer
`objective_evaluations` and `gradient_evaluations` within that reservation. A
repeat that fails local settlement counts an objective attempt but no completed
global gradient.

## Constrained damage

- `DamageLayout`
- `ConstrainedDamageBase`
- `FISTASolver`
- `PDASCGSolver`
- `PDASVISolver`
- `HybridDamageSolver`
- `KKTChecker`
- `ActiveSetAnalyzer`
- `print_solver_diagnostics`
- `compare_solvers`

## Eigensolvers

Matrix-free, device-resident symmetric eigenpair solvers; see
[device eigensolvers](../device-eigensolvers.md).

- `LOBPCGSolver`, `BatchedLOBPCGSolver`
- `ProjectedJacobi`, `BatchedProjectedJacobi`
- `BlockOrthogonalizer`
- `EigenLayout`, `EigenStatus`, `DeviceEigenResult`

## Utilities

- `tisolvers.utils.layout.Layout`
- `tisolvers.utils.collective`: `ReductionProvider`, `SERIAL_REDUCTIONS`,
  `DistributedReductionsUnsupported`, `CollectiveSpace`, `CollectiveFailure` (experimental;
  see [Distributed reductions](../reduction-provider.md))
- `Layout.from_components` and `tisolvers.utils.layout.float_dtype` (experimental)
- `tisolvers.utils.eig3.sym_eig3`
- `tisolvers.utils.native_field`: `copy`, `fill`, `scale`, `axpy`, `dot_into` (whole-field
  updates and a device-side dot with no host transfer). Each call runs the NW_Engine
  `ti.nw.linalg` operation for f32 and f64 fields on x64, arm64 and CUDA where the engine
  provides it, and the Taichi reference kernels otherwise. The native path takes dense fields
  only and raises for others. Copy, fill, scale and axpy give the same bits on both paths;
  `dot_into` agrees to rounding.
- `tisolvers.check_dependencies(strict=False)`
- `tisolvers.utils.snode_trees`: `snode_trees_in_use()` (SNode trees of the current Taichi
  program that a new tree cannot take), `snode_tree_budget(kind, phase="build")` (context
  manager or decorator that raises `SNodeTreeLimitError` before a build that would pass
  `SNODE_TREE_LIMIT` = 512 trees, bounded by the trees the last build and run of the same
  kind took, and warns with `SNodeTreeBudgetWarning` when the next one will not fit). The
  tifem, tifft and tipf managers guard their constructor and `run()` with it.

## Opt-in dot-call tracing

The package root also exposes:

```python
from tisolvers import get_dot_log, reset_dot_log
```

Set `TISOLVERS_DOT_TRACE=1` **before importing tisolvers** to collect
dot/norm call-site counts and timing from the linear and damage solver
funnels.

```python
from tisolvers import get_dot_log, reset_dot_log

reset_dot_log()
# run a solve
log = get_dot_log()
```

When the environment variable is unset, `get_dot_log()` returns an empty
mapping and the instrumentation is inactive.

The workspace command `tools/attribute_dot_calls.py` combines this log with
Taichi kernel-profiler data for ranked call-site attribution.
## Referenced CPU L-BFGS-B

`tisolvers.nonlinear.lbfgsb_reference.minimize_referenced_lbfgsb` runs genuine
SciPy L-BFGS-B with an optional, explicitly bounded sequence of objective-reference
restarts. A restart changes only the constant energy origin and discards the
optimizer history. It does not alter the gradient, admissible bounds, constitutive
equations, physical certificate, or accepted physical history. The default maximum
is three restarts. Iterations and objective callbacks share the original total
budget across all stages; certificate work is reserved and counted separately.
Each stage records its termination and certificate status. A failed certificate
is never converted into acceptance by optimizer success. Importing this module
needs the `nw-tisolvers[scipy]` extra.


### Bound energy trust region

`tisolvers.nonlinear.bound_trust_region` exposes `BoundTrustRegion`,
`TrustRegionSettings`, `TrustRegionResult`, and the qualified fixed
`IdentityPreconditioner`. The problem supplies mixed-vector allocation,
projection, frozen Hessian actions, free-face selectors, scalar box distances,
transactional objective differences and physical certificates. Solvers remain
independent of application and material packages.

Each trial starts with at most 20 feasible projected-Cauchy model trials, then
one free-face truncated PCG refinement (at most 60 HVPs), including the full
`g + H p_C` coupling. Nonpositive curvature is checked before division; both
feasible line endpoints are compared. The actual projected displacement defines
the model prediction. Acceptance uses positive resolved decrease and rho>=0.1;
radii shrink by 0.25 below rho=0.25, grow by 2 above rho=0.75 for near-boundary
steps, and remain in [1e-10,1]. Invalid trials count separately and never commit
physical history. Unqualified custom PCG inverses are rejected.

`constrained_curvature.dense_critical_cone` checks tiny independent orthonormal
CPU coordinates. `bounded_feasible_probes` consumes deterministic admissible
free/weak-bound vectors through scalar reductions. Both confirm detected
negative curvature with feasible energy trials. `stationary_unstable`,
`curvature_inconclusive`, and `no_negative_curvature_detected` are distinct;
none proves global stability. All methods in the CPU comparison use the same
no-escape policy. Curvature, certification, HVP and objective work are recorded
separately. The generic solver has 15 persistent mixed work vectors; CPU dense
curvature storage and evaluator snapshots are additional measured/deferred costs.
