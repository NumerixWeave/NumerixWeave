# tisolvers API Stability

## Public

- Symbols exported by `tisolvers.linear.__all__`, except `PieceCoarseSpace` and
  `PieceDeflatedPreconditioner`, which are Experimental (below)
- Symbols exported by `tisolvers.nonlinear.__all__`, except `PathRecorder`,
  `StepTransaction` and the block classes, which are Experimental (below)
- Symbols exported by `tisolvers.damage.__all__`
- Symbols exported by `tisolvers.eigen.__all__`
- `tisolvers.utils.layout.Layout`
- `tisolvers.check_dependencies`

## Semi-public

- Concrete solver diagnostics dictionaries.
- Preconditioner `assemble`, `apply_metric`, and `apply_and_rz` extension hooks.
- Solver factory expectations in consuming apps.

## Experimental

Library classes have no config of their own; these are experimental (no
admission-rule reference test, may change or be removed in any minor release
without a deprecation period; `INV-EXP-*` in `INVARIANTS.md`):

- `tisolvers.utils.collective` (`ReductionProvider`, `SERIAL_REDUCTIONS`, `provider_rank`,
  `DistributedReductionsUnsupported`) and the keyword-only `reductions=` parameter of the
  solver constructors — the seam that sums a distributed solve's inner products across
  ranks. Only `MINRESSolver` with the identity preconditioner accepts a provider spanning
  more than one rank through `reductions=`; every other solver refuses one there, and some
  take it through `space=` (below). See
  [Distributed reductions](../reduction-provider.md).
- Single-rank only: the eigen solvers (`LOBPCGSolver`, `BatchedLOBPCGSolver`,
  `ProjectedJacobi`, `BatchedProjectedJacobi`, `BlockOrthogonalizer`) and the nonlinear
  drivers `MixedProjectedLBFGS`, `ReducedSchurNewton`, `BorderedReducedSchurNewton` and
  `MonolithicBlockNewton` take neither `reductions=` nor `space=`. On fields split between
  ranks they return rank-local results without refusing; run them on one rank only. See
  [Single-rank-only classes](../reduction-provider.md#single-rank-only-classes).
- `tisolvers.utils.collective.CollectiveSpace` and `CollectiveFailure`: global dot, L2,
  infinity and checked norms, Gram matrices, weighted means and sizes over the entries a
  rank owns, through a `ReductionProvider`; the keyword-only `space=` parameter of
  `MINRESSolver`, `CGPCGSolver`, `BiCGSTABSolver`, `GMRESSolver`, `GMRESSolverFused`,
  `GMRESSolverFusedV2`, `FGMRESSolver`, `NewtonKrylov`, `FISTASolver`, `PDASCGSolver`,
  `PDASVISolver`, `HybridDamageSolver`, `FRNCGOptimizer`, `LBFGSAdapter`, `LBFGSBoxAdapter`,
  `AndersonMixer`, `TensorAndersonMixer` and
  `SafeguardedAndersonFixedPoint`, the `collective=` parameter of `TaichiEnergyBlockVector`
  with which `BoundTrustRegion` runs on several ranks, the `ROUTES_COLLECTIVE_SPACE`
  solver flag (linear, nonlinear and damage solvers), and the preconditioner flags
  `POINTWISE_APPLY` and `COLLECTIVE_APPLY` with `has_pointwise_apply` and
  `has_collective_apply` of `tisolvers.linear.base`, and `EXCHANGES_GHOSTS` with
  `exchanges_ghosts`;
  `CollectiveSpace.agree`, `CollectiveSpace.agree_values`, `CollectiveSpace.matches`,
  `CollectiveSpace.excludes_entries`
  and the solvers' solve-entry agreement `LinearSolverBase.agree_solve`.
- `tisolvers.linear.PieceCoarseSpace` and `PieceDeflatedPreconditioner`: the coarse
  correction with the rigid-body modes of each rank's piece. See
  [Coarse correction](../reduction-provider.md#coarse-correction-with-the-rigid-body-modes-of-each-piece).
- `NewtonKrylov`: the Newton agreement `NewtonKrylov.NEWTON_SIGNATURE` and the
  several-rank envelope `NewtonKrylov.SEVERAL_RANKS_ENVELOPE` (what is refused on more
  than one rank may be opened later). See
  [Newton-Krylov on a collective space](../reduction-provider.md#newton-krylov-on-a-collective-space).
- `Layout.from_components` and `tisolvers.utils.layout.float_dtype`, which build a
  `CollectiveSpace` layout and dtype from a storage shape, a component shape and a NumPy or
  Taichi float type.
- `tisolvers.nonlinear.CorrectorLineSearch` and `ArcLengthSolver(line_search=...)` with
  the record keys `line_search_backtracks`, `line_search_cycles`, `line_search_alphas`,
  `line_search_engaged_at`, `line_search_engaged_attempts` and the failure
  `line_search_failed` — backtracking of the bordered corrector on the scaled residual with a
  cycle detector; `engage` `"always"` or `"on_cycle"`. See
  [Arc length, corrector line search](../arc_length.md#corrector-line-search).
- `tisolvers.linear.SparseDirectSolver`, `SparseDirectBackend`, `TaichiLUBackend`, the
  `DIRECT_CERTIFIED` / `DIRECT_UNCERTIFIED` / `DIRECT_NO_SOLUTION` status values and
  `SparseDirectUnsupported` — sparse LU of an assembled CSR (Taichi `SparseSolver`,
  LU/AMD), CPU only and one rank. See [Sparse direct solve](../sparse_direct.md).
- `tisolvers.nonlinear.StepTransaction` and the keyword-only `transaction=` parameter of
  `ArcLengthSolver.step` and `ArcLengthSolver.solve` — the hooks (`begin`, optional `begin_attempt(ds)` before each predictor, `check`,
  `commit`, `rollback`) through which an application keeps state the solver does not own
  in step with accepted, refused and failed arc-length steps.
- `tisolvers.nonlinear.PathRecorder` — limit and turning points from the accepted step
  records of a path, for callers that drive `ArcLengthSolver.step` themselves.
- `tisolvers.nonlinear.BlockField`, `BlockLayout`, `BlockVector`, `BlockOperator`,
  `BoundedBlockNewton`, `BlockNewtonSettings` and `BlockNewtonResult` — one Newton solve of
  several fields together, with bounds on some of them; f64 and one rank. See
  [Block systems and bounded Newton](../block_newton.md).
- `tisolvers.nonlinear.BlockFallback`, `BlockFallbackReport` (also in `tisolvers.block_fallback`,
  which does not import Taichi) and the `fallback=` and `field_solver=` parameters of
  `BoundedBlockNewton`: staggered passes after a coupled solve that failed. See
  [Staggered fallback](../block_newton.md#staggered-fallback).

## Internal

- Leading-underscore kernels and helper fields.
- `ti.FieldsBuilder` placement details.
- Temporary work fields and reduction workspaces.

## Dependency Surface

`libs/tisolvers` declares one runtime dependency, `numpy`. It uses Taichi but
does not declare it (`INV-DG-6`): the Taichi backend, NW_Engine (`nw-engine`),
comes from the `numerixweave-engine` bundle.
SciPy is the optional extra `nw-tisolvers[scipy]`
(`pip install "nw-tisolvers[scipy]"`): `TwoLevelSchwarzPreconditioner` and
`SparseA1Operator.assemble` import it when they need it, and
`tisolvers.nonlinear.lbfgsb_reference` imports it at module import. Without
SciPy those raise `ImportError` naming the extra; `import tisolvers` works
without it. It must not import `ticonstit`, `tifem`, `tifft`, or any other
workspace member.
