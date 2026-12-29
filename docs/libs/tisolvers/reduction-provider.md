# Distributed reductions: the reduction provider

A Krylov solver run on one piece of a domain decomposition sees only the entries its rank
owns. Every inner product it forms is then a partial sum. The reduction provider is the
seam that turns those partial sums into global values, the same on every rank.

!!! warning "Experimental"
    The reduction provider and the `reductions=` parameter are in the Experimental tier
    ([stability](api/stability.md)): they may change or go in any minor release.

## The protocol

`tisolvers.utils.collective` defines the protocol and its serial identity:

```python
@runtime_checkable
class ReductionProvider(Protocol):
    def world_size(self) -> int: ...
    def sum_floats(self, values: tuple[float, ...]) -> tuple[float, ...]: ...
    def max_floats(self, values: tuple[float, ...]) -> tuple[float, ...]: ...
    def min_floats(self, values: tuple[float, ...]) -> tuple[float, ...]: ...
    def or_bits(self, value: int) -> int: ...
    def reduce_lanes(self, field, lanes: int, op: str) -> None: ...   # in place

SERIAL_REDUCTIONS: ReductionProvider   # one rank: returns its inputs, no-op on lanes
```

The contract:

- Every method except `world_size()` is a collective. Every rank calls it, in the same
  program order, with values of the same length.
- **Every result is bitwise identical on every rank.** The solver branches on these values
  (convergence, breakdown, non-finite checks); identical bits are what make every rank take
  the same branch. A plain floating-point Allreduce does not promise this. An allgather
  followed by the same fold, in rank order, on every rank does.
- With `world_size() == 1` every method is the identity. A solver does not call a one-rank
  provider at all, so the serial path keeps its exact host traffic and results.
- Floats are Python floats, reduced in float64.

The protocol has methods only: `typing.Protocol` data attributes are not seen by
`isinstance` on a runtime-checkable protocol.

### Optional: the device route

A provider may have two more methods. They are not part of the protocol, and a provider without them
is used through the host.

```python
def reduces_on_device(self) -> bool: ...                    # the same on every rank
def reduce_scalars(self, fields: tuple, op: str) -> None: ...   # 0-d fields, in place, one collective
```

`reduces_on_device()` says that `reduce_lanes` and `reduce_scalars` keep the values of Taichi fields
on the device, with the bits of the host methods. Then the solvers on a
[collective space](#solvers-on-a-collective-space) reduce what their kernels wrote where it is, and
the host reads only what it decides on. `CollectiveSpace.on_device` tells whether a space does so; it
needs reductions in f64. The number of reads per iteration, on more than one rank:

| Solver | Host reads per iteration | Collectives per iteration |
|---|---|---|
| CG | 1, `r.r` for the stopping test | 2 |
| PCG, pointwise preconditioner | 1 | 2 (`r.r` and `r.z` share one) |
| PCG, collective preconditioner | 1, beside those of the preconditioner | 3 |
| MINRES, BiCGSTAB | one per inner product: their coefficients are formed on the host | as many |
| GMRES, host small solve, `reorth_policy="always"` | 1, the new column of the Hessenberg matrix with its norm | as on the host route |
| GMRES, host small solve, `"dgks"` | 2, or 4 when the second projection runs | as on the host route |
| GMRES, device small solve | 1 status, or 2 when the second projection runs | as on the host route |
| FGMRES | none; with `host_stop_check` one status per restart block | as on the host route |
| FISTA | none; the residuals and counts at each convergence check | 1, the restart product; 2 or 3 more per check |
| Masked CG of PDAS-CG | 1, `r.r` with the breakdown flag | 2 |
| FR-NCG, L-BFGS | one per inner product and energy, with 2 inner products for each stored pair of L-BFGS; their coefficients are formed on the host | as many, but the three products of a new pair share one |
| Box L-BFGS | 2 for each stored pair, 1 for the descent test, 2 for each trial step, and 1 for the products of the new pair, the natural map, the largest step and the counts together | the same, but 3 in place of the last one: the products, the maxima and the counts |
| Anderson proposal, device small solve | 1, the report | 2; a mixer used on its own adds the agreement of each proposal |
| Anderson proposal, host small solve | the products of each window depth it tries, the flags and the norms | 1 per depth, and 3 more (1 for a tensor field) |
| Trust region | 1 per product, norm or finite test | 1 each; the values of the problem's callbacks go over the host |

Norms of `NewtonKrylov` are summed on the device and read once each, because the host decides on
them. The agreement at the start of a solve goes over the host. It also compares the route, so ranks
that differ in it fail there.

### Optional: the rank

`rank()` returns the number of this rank, from 0. It is not a collective and not part of the
protocol. On more than one rank `FISTASolver`, `PDASCGSolver` and `HybridDamageSolver` need it for
their pseudo-random vectors where the caller gives no `global_index`, and then refuse a provider
without it at construction (`DistributedReductionsUnsupported`).

## Who implements it

tisolvers never imports an implementation, and no implementation imports tisolvers
(`INV-DG-1`). `tidist.reductions.CommReductions` (`ctx.reductions` on a tidist context)
satisfies the protocol structurally. The application, which sees both libraries, injects
it:

```python
from tisolvers.linear import IdentityPreconditioner, LayoutSpec, MINRESSolver

layout = LayoutSpec(ndim=3, dims=owned_dims, kind="scalar")   # owned entries only
solver = MINRESSolver(layout, dtype=ti.f64, reductions=ctx.reductions)
solver.set_operator(apply_owned_rows)   # exchanges its own halo, writes owned rows of A x
info, iterations, residual = solver.solve(b_owned, x_owned, rtol=1e-8, atol=0.0)
```

`tests/cross_package/test_reduction_provider_conformance.py` checks that
`CommReductions` is an instance of the protocol, that every method signature matches, and
that a two-rank loopback MINRES solve matches the one-rank solve.

## Which solvers accept more than one rank

| Solver | `reductions` with `world_size() > 1` |
|---|---|
| `MINRESSolver` | Accepted, through `reductions=` or `space=`. Every reduction is a `dot` or `norm2` call. Only the identity preconditioner (`precond=None` or `IdentityPreconditioner()`): any other raises `DistributedReductionsUnsupported` at `solve`. |
| `CGPCGSolver`, `BiCGSTABSolver` | Accepted through `space=` only (see [Solvers on a collective space](#solvers-on-a-collective-space)); a multi-rank `reductions=` without a space is refused at construction. |
| `GMRESSolver`, `GMRESSolverFused`, `GMRESSolverFusedV2` | Accepted through `space=` only. `small_solve_backend="auto"` (the `GMRESSolverFusedV2` default) resolves to `"host"`; `"device"` runs the device small solve where Taichi supports it. A multi-rank `reductions=` without a space is refused at construction. |
| `FGMRESSolver` | Accepted through `space=` only, with the flexible preconditioner restricted to pointwise classes. A multi-rank `reductions=` without a space is refused at construction. |
| `NewtonKrylov` | Accepted through `space=` only, within a narrow envelope: `solve()`, and `solve_linearized()` with a user product, with an inner Krylov solver it builds on the same space, f64 throughout, no preconditioner, a pointwise one or a collective one that exchanges its ghosts; everything else is refused by name at the first agreement (see [Newton-Krylov on a collective space](#newton-krylov-on-a-collective-space)). A multi-rank `reductions=` without a space is refused at construction. |
| `FISTASolver`, `PDASCGSolver`, `PDASVISolver`, `HybridDamageSolver` | Accepted through `space=` only (see [Damage solvers on a collective space](#damage-solvers-on-a-collective-space)). A multi-rank `reductions=` without a space is refused at construction. |
| `FRNCGOptimizer`, `LBFGSAdapter`, `LBFGSBoxAdapter` | Accepted through `space=` only, L-BFGS with the host history (see [Energy minimisers on a collective space](#energy-minimisers-on-a-collective-space)). A multi-rank `reductions=` without a space is refused at construction. |
| `AndersonMixer`, `TensorAndersonMixer`, `SafeguardedAndersonFixedPoint` | Accepted through `space=` only (see [Anderson mixing on a collective space](#anderson-mixing-on-a-collective-space)); they take no `reductions=`. |
| `BoundTrustRegion` | Accepted through its vectors: `TaichiEnergyBlockVector(..., collective=space)` (see [Trust region on a collective space](#trust-region-on-a-collective-space)). `MixedProjectedLBFGS` refuses such vectors at construction. |
| `ArcLengthSolver` | Refused at construction (also given a `space=`). |

A refusal raises `tisolvers.utils.collective.DistributedReductionsUnsupported` (a
`NotImplementedError`) before any field is allocated. The refused routes have reduction
sites that do not go through the provider: fused update-and-norm kernels, device-resident
Gram-Schmidt lanes, the device history of L-BFGS. A rank-local value there would silently
give a wrong answer or let the ranks take different branches, so they fail closed until
their sites are routed. A provider spanning one rank is accepted by every solver.

Two further guards:

- **Subclasses opt in again.** Acceptance is read from the class attribute
  `ROUTES_DISTRIBUTED_REDUCTIONS` on the class itself, not inherited. A subclass of
  `MINRESSolver` that adds a reduction must route it and then set the attribute.
- **Outer solvers refuse a distributed inner solver.** `ArcLengthSolver`, and
  `PDASVISolver` and `NewtonKrylov` without a space, compute their own norms
  rank-locally, so they refuse an injected linear solver whose provider spans more than
  one rank. `NewtonKrylov` on a space of more than one rank refuses an injected (or
  later replaced) inner solver altogether. On a one-rank space an injected solver must
  be built on the same space instance, with one exception: when that space owns every
  stored entry (no box or mask), an inner solver without a space is accepted, since it
  reduces over the same entries (it must not span more ranks itself).

### Single-rank-only classes

These classes take neither `reductions=` nor `space=`, so they reduce over every entry
stored on the rank they run on. On fields split between ranks their dot products, norms
and projected matrices are rank-local and the result is wrong; because no provider reaches
them, they cannot detect this and do not refuse. Run them on one rank (one GPU) only:

- Eigen solvers: `LOBPCGSolver`, `BatchedLOBPCGSolver`, `ProjectedJacobi`,
  `BatchedProjectedJacobi`, `BlockOrthogonalizer`.
- Nonlinear drivers: `MixedProjectedLBFGS`, `ReducedSchurNewton`,
  `BorderedReducedSchurNewton`, `MonolithicBlockNewton` (its inner GMRES is built without
  a provider).
- Damage diagnostics: `KKTChecker`, `ActiveSetAnalyzer`. On several ranks use
  `kkt_diagnostics` of a damage solver built on a space.

## How MINRES uses it

`LinearSolverBase.dot` reduces `x:y` over the rank's entries into the device scalar
`dot_acc`, reads it back as a float and, with more than one rank, passes it through
`sum_floats`. `norm2` is the square root of that. `norm2_and_stopping` writes the reduced
value back into `dot_acc` before its device-side stopping decision. MINRES forms every
scalar of its recurrence from these calls (the initial residual and right-hand-side norms,
`r^T M^-1 r`, then two per iteration, plus a residual norm at each true-residual check), so
every rank holds the same scalars and returns the same `(info, iterations, residual)`.

Per iteration the distributed solve costs two host reductions, each one gather of one
float, on top of the operator's own halo exchange.

After a solve, `MINRESSolver.last_rhs_norm` holds the `‖b‖` that solve reduced for its
stopping rule, the same value on every rank. A caller that reports a relative residual reads
it instead of reducing `b` again. It is `None` before the first solve and after a solve that
returned before reducing `b` (no operator set, or a refused preconditioner).

## Solvers on a collective space

With `reductions=` a solver sums over every stored entry, so each rank must pass fields that
hold its owned entries only. A `CollectiveSpace` lifts that: built over the rank-local
storage with the rank's ownership (a box or a mask, from a tidist layout for instance), it
makes every inner product and norm count the owned entries once, so the solver fields may
hold ghost planes, replicated mesh nodes and padding.

```python
from tisolvers.linear import CGPCGSolver, DiagonalPreconditioner, LayoutSpec
from tisolvers.utils.collective import CollectiveSpace

layout = LayoutSpec(ndim=1, dims=(num_local_nodes,), kind="vector", vec_dim=3)
space = CollectiveSpace(layout, node_layout.owned_mask, ctx.reductions, dtype=ti.f64)
solver = CGPCGSolver(layout, space=space)       # the provider comes from the space
solver.set_operator(apply)   # refresh x's ghosts, add local partials, sum into owners
info, iterations, residual = solver.solve(b, x, precond=DiagonalPreconditioner(layout, d))
```

`MINRESSolver`, `CGPCGSolver`, `BiCGSTABSolver`, `GMRESSolver`, `GMRESSolverFused`,
`GMRESSolverFusedV2` and `FGMRESSolver` take a space. With one:

- Every scalar that a division, an update, a replacement or a stopping or breakdown test
  uses is a global reduction, read before it is used: CG/PCG's `p.Ap`, `r.r`, old and new
  `r.z` and the replacement norm and `r.z`; BiCGSTAB's `r_hat.r`, `r_hat.v`, `s.s`, `t.s`,
  `t.t` and the post-update `r.r`; GMRES's initial and true residual norms, `||b||`, each
  restart's `beta`, each Arnoldi column's block Gram coefficients (both projections) and its
  squared norms before and after the projection. Every rank issues the same sequence of
  collective calls and stops, breaks down, reorthogonalizes, restarts or replaces at the
  same iteration with the same values. A rank whose own share of a product vanishes (a
  right-hand side nonzero on one owner only) takes no decision of its own.
- CG, PCG and BiCGSTAB run their host recurrence with the unfused update kernels and never
  call `apply_and_rz`: the fused kernels and the device recurrence sum every stored entry
  and consume the sum before any provider could reduce it. `recurrence_backend="auto"`
  resolves to `"host"`; `"device"` and `enable_device_diagonal_pcg()` raise
  `DistributedReductionsUnsupported` (on more than one rank `"device"` is raised at the
  solve's agreement, on every rank). The space path therefore costs one gather of one
  float per inner product (per iteration CG two, PCG three, BiCGSTAB six, MINRES two).
  With a provider that reduces on the device, CG and PCG keep these scalars in fields instead
  and give the same iterates ([device route](#optional-the-device-route)).
- GMRES (`GMRESSolver`, `GMRESSolverFused`, `GMRESSolverFusedV2`) resolves
  `small_solve_backend="auto"` to `"host"` on every rank, whatever each rank's Taichi
  offers. `"device"` runs the device small solve where Taichi supports it; where it does
  not, the construction error is raised on one rank, and on more than one at the solve's
  agreement as `CollectiveFailure` on every rank. Each
  Arnoldi column reduces its block Gram lanes with `reduce_lanes` before any kernel
  subtracts them, and the squared norm after the projection with `sum_floats`. With
  `reorth=True, reorth_policy="dgks"` the incoming squared norm travels in the same lanes
  as the coefficients, so the test `||w_after|| < 0.7 ||w_before||` reads two global
  values: per column two collectives, four when the second projection runs. Without
  `reorth` two, with `reorth_policy="always"` (the default of both fused classes) three.
  With the host small solve the Givens QR, the back-substitution, the estimated and true
  residual tests and the restarts run on the host from these values. The device small
  solve makes the same collectives in the same order: the summed `||w_after||^2` is
  written back to the device, and its column kernel reads it and the summed
  `||w_before||^2` instead of folding this rank's partial lanes, so its DGKS test,
  breakdown and convergence status, Givens rotations and back-substitution are the same
  on every rank. Gram products and squared norms are formed in the reduction dtype, so f32
  fields neither round nor overflow a product before the f64 sum. The agreement also
  compares the restart length, `reorth`, the Gram-Schmidt variant and, where they are read
  (block Gram-Schmidt), `reorth_policy` (with `reorth`) and the small-solve backend: the
  two small solves round the Givens QR differently and may stop at different columns.
  `reduction_mode` and `GMRESSolverFused`'s `use_two_phase` are not compared for GMRES on
  a space, which always reduces through the partial lanes. Every solver class sends the
  same agreement length, so a GMRES rank facing a CG rank, or a `GMRESSolverFused` rank
  facing a `GMRESSolverFusedV2` or `GMRESSolver` rank with the same settings, fails with
  `CollectiveFailure` naming the solver class.
- FGMRES (`FGMRESSolver`) keeps its device-resident schedule: its kernels write partial
  lanes over owned entries only, and each lane set is summed over the ranks with
  `reduce_lanes` between the kernel that produces it and the kernel that reads it. Per
  solve one collective of three lanes (`||r_0||^2`, `||b||^2`, the non-finite count).
  Per Arnoldi column three: the first Gram-Schmidt coefficients with the incoming
  `||w||^2` (`j + 2` lanes), the second coefficients (`j + 1` lanes), then the squared
  norm after both passes (`sum_floats`, written back before the column kernel reads it).
  The happy-breakdown test `h_next <= 64 eps ||w||`, the Givens QR and the column's
  failure status therefore read global values, and every rank freezes the block at the
  same column. Per restart block two: the candidate accumulation tests only owned
  entries for non-finite values, and its failure flag is OR-ed over the ranks
  (`or_bits`) before the candidate is masked, applied, judged or committed; then the
  candidate's true residual and non-finite count (two lanes). A non-finite candidate on
  one rank is discarded on every rank and the solve returns `info=2` with the last
  verified iterate everywhere. Slots after a breakdown or after convergence with
  `host_stop_check=False` stay inactive but make the same collectives, so the count per
  block does not depend on the data. Products and squared norms are formed in the
  reduction dtype. The agreement also compares the restart length, `host_stop_check`
  (it decides whether the schedule stops at the first converged block) and whether a
  masked operator is set (it decides whether inactive slots call the operator, which
  matters to an operator that exchanges halos). `reduction_mode` and `max_restart` are
  not compared. The preconditioner may change from one application to the next, but it
  must then be a pointwise class (`POINTWISE_APPLY`) and its change must follow the count of
  active applications, which every rank sees alike, not rank-local data. The agreement
  checks only the class and its pointwise flag, so the caller must make the instances on
  the ranks advance identically: the same starting count, the same update rule and the
  same behaviour on inactive slots. A fixed collective preconditioner (`COLLECTIVE_APPLY`,
  below) is applied in inactive slots too. An inner Krylov solve as preconditioner, or any
  other class without a flag, is refused as for the other classes. The tests use CPU emulated ranks; what has run on GPUs is under
  [Runs on several GPUs](#runs-on-several-gpus).
- Each solve starts with one agreement collective (`agree_solve`, through
  `CollectiveSpace.agree`), before the first matvec: the ranks compare the solver class,
  the preconditioner class (none and exactly `IdentityPreconditioner` count as one),
  `rtol`, `atol`, `maxiter`, the replacement period, the reduction mode, whether an
  operator is set, the recurrence backend, Taichi's `default_fp` and the reduction dtype
  (`default_fp` is the precision of every `float` kernel argument, a tolerance included,
  so ranks that differ in it could stop at different points from the same inputs), and
  each rank's admission (a refused
  preconditioner, a `device` request, a space that does not match the solver's layout, a `b` or
  `x` of another shape, kind or dtype than the solver's, and on several ranks a `maxiter` or
  restart length that is not an integer or a tolerance that is not a real number).
  A mismatch or a local failure raises the same exception type on every rank
  (`DistributedReductionsUnsupported` for a refusal, `CollectiveFailure` otherwise), so
  no rank waits for a peer that left. On one rank the admission errors are raised
  locally, at construction where they are known there.
- The operator is the caller's to qualify: it writes the owned rows of `A x` and refreshes
  the ghost entries of `x` it reads, on every call; whatever it leaves in non-owned rows is
  never reduced.
- Where ownership matters (more than one rank, or a space whose ownership is a box or a
  mask) CG, PCG, BiCGSTAB, the GMRES classes and FGMRES accept only preconditioners that
  declare `POINTWISE_APPLY` (each owned point of `z` from the same point of `r`):
  `IdentityPreconditioner`, `DiagonalPreconditioner`, `BlockJacobiPreconditioner` and
  `BlockJacobiCholesky`. Their diagonal or blocks must be complete on owned points (summed
  over every contributing rank, for instance with a tidist assembly). On a space in which
  every stored entry is owned (`owned=None`, no ghosts) they also accept a preconditioner
  that declares `COLLECTIVE_APPLY`: its `apply` is a collective over the ranks of the space,
  reads owned entries only, completes `z` on every one of them, runs the same exchanges on
  every rank whatever the data, and is one fixed linear operator during a solve. The
  reference Green preconditioner of tifft on x slabs is one. A collective class that also
  declares `EXCHANGES_GHOSTS` was given the exchange of the storage and is accepted with
  ghosts too; see [Coarse correction](#coarse-correction-with-the-rigid-body-modes-of-each-piece).
  Every other
  preconditioner raises `DistributedReductionsUnsupported` at `solve`; the flags are read
  from the class itself, so a subclass declares them again. MINRES keeps its identity-only
  restriction: preconditioned MINRES also needs a metric action, and none is qualified
  across ranks.
- The space must match the solver's layout (dims, kind, component shape;
  `CollectiveSpace.matches`) and dtype, and a `reductions=` given with it must be the
  space's provider.

Without a space nothing changes: each solver runs exactly its present code path.

### Coarse correction with the rigid-body modes of each piece

Block Jacobi carries information over one layer of elements per iteration, so PCG on an
elastic body needs iterations in proportion to the number of elements along it.
`PieceDeflatedPreconditioner` adds a coarse correction `Q = Z (ZᵀAZ)⁻¹ Zᵀ` to a preconditioner
`P` that is qualified on several ranks. The columns of `Z` are the six rigid-body modes of
each rank's piece, divided at every node by the number of ranks that store it and zeroed on
constrained components.

```python
coarse = PieceCoarseSpace(
    apply_A=apply_A,             # the solver's operator
    make_field=make_field,       # a field of the solver's layout
    space=space, rank=rank,
    modes=rigid_body_modes(coords, n_nodes, 3),   # every stored node, ghosts included
    exchange=exchange,           # refresh(field), assemble(field); None on one rank
    selection=selection,         # 1 free, 0 constrained
)
precond = PieceDeflatedPreconditioner(block_jacobi, coarse=coarse, make_field=make_field)
precond.assemble()               # once per tangent, on every rank
solver.solve(b, x, precond=precond)
```

- `P + Q` is symmetric positive definite when `A` and `P` are, so it fits PCG. The hybrid form
  of `DeflatedPreconditioner` is not symmetric and is not offered on several ranks.
- `assemble` drops the columns that constraints leave empty, applies `A` once per kept column
  (up to six times the number of ranks) and inverts the small matrix on the host. Dependent
  columns count once. An operator that is not symmetric or not positive on the coarse space
  raises on every rank, and so does a base whose own `assemble` fails on one rank, or ranks with
  different bases or tolerances. An apply before a successful `assemble` raises. If no column is
  left, the preconditioner is `P`. A tangent that block
  Jacobi solves in fewer iterations than there are columns gains nothing.
- One apply costs six local inner products and six updates, one `refresh`, one `assemble` and
  one sum of six numbers per rank. A rank stores its six columns and three work vectors,
  216 bytes per node.
- `exchange.refresh(field)` overwrites ghosts with the owners' values; `exchange.assemble(field)`
  sums the copies of each node into every copy. Both get only `coarse.exchanged_field`. An
  exchange is needed on several ranks, and on one rank whose space excludes stored entries.

PCG iterations for a box of HEX8 elements clamped on one face, relative residual 1e-8, on CPU
emulated ranks (pieces from halving the box along the axes):

| Box | Block Jacobi, any rank count | with coarse, 1 rank | 2 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| 12 × 12 × 12 | 135 | 113 | 97 | 77 | 62 |
| 24 × 24 × 24 | 267 | 227 | 194 | 155 | 125 |
| 36 × 36 × 36 | 406 | 341 | 291 | 232 | 188 |
| 64 × 8 × 8 | 341 | 294 | 246 | 235 | 226 |

With `revision_provider=`, a callable whose value changes with the operator and is equal on every
rank, `assemble()` keeps the coarse inverse while the value stands and refreshes the base alone.

An operator that is not positive on the coarse space, such as the tangent of a softening body, has
no SPD correction: `PieceDeflatedPreconditioner` then applies its base alone until the next
operator and logs a warning. `PieceCoarseSpace.assemble()` itself raises.

Times have not been measured. tifem selects this preconditioner with
`solver.mechanical.preconditioner: block_jacobi_coarse`.

## Newton-Krylov on a collective space

```python
space = CollectiveSpace(layout, owned_box, ctx.reductions, dtype=ti.f64)
newton = NewtonKrylov(layout, method="fgmres", space=space)   # inner FGMRES on the same space
newton.set_residual(eval_residual)   # refreshes x's ghosts on every call, writes owned F
result = newton.solve(x, F, tol=1e-8)
```

`NewtonKrylov(..., space=)` takes every norm through the space (`dot`, `norm2`,
`norm2_checked`, `norm_inf` of `NonlinearBase`) and builds its inner solver on the same
space, so the inner solve follows the rules above.

**The envelope on more than one rank.** Only this is qualified
(`NewtonKrylov.SEVERAL_RANKS_ENVELOPE`):

- the entry points `solve()` and, with a user product, `solve_linearized()`;
- an inner solver built by `method`, any of `KRYLOV_METHODS`;
- the built-in finite-difference product (masked with FGMRES, unmasked with the others) or a
  user unmasked Jacobian-vector product (`jac_vec_product=` or
  `set_jacobian_vector_product(jvp)`);
- f64 for the dtype, Taichi's `default_fp` and the reduction dtype;
- the line search on or off, `ls_interp` either, `ls_nonmonotone_M=1`,
  `armijo_c1_adapt=False`; both `eta_choice` values; restart escalation, the stall ratio
  and the retry with a wider restart as they are;
- `set_residual_failure_flags` (an invalid residual raises `InvalidResidual`; with
  `retry_flagged_trials=True` a line-search trial is refused and shortened instead), with a user
  product only;
- `set_residual_scale` (a number);
- `set_tangent_assembler`, with the residual contract below;
- no preconditioner, or one whose class declares `POINTWISE_APPLY` (the diagonal and the two
  block-Jacobi classes) or `COLLECTIVE_APPLY` with `EXCHANGES_GHOSTS`
  (`PieceDeflatedPreconditioner`); with `"minres"` none. Its data must be complete on owned entries: every
  rank calls its `assemble()` at the same point, and an assembler that sums over the ranks does
  so there. It must not raise on one rank alone.

**Admission from the state the solve will use.** On a space of more than one rank every
`solve()` builds this rank's admission first, before `finalize()`, the inner solver's
`reset_effective_restart()` or any residual evaluation, from what the solve will actually
use, not from what was given at construction: the registered residual callback, the
`linear_solver` attribute as it is now, the inner solver's installed preconditioner and its
allocated restart and ceiling, and the current option values. The agreement then raises
`CollectiveFailure` on every rank, before any residual evaluation, if any rank's admission
failed. Building the admission never raises and makes no collective, and nothing a
caller passes (to the constructor, as an attribute, or to `solve()`: a wrong type, `None`,
NaN, an infinity, a string UTF-8 cannot encode) raises on one rank before the agreement:
the constructor keeps what it cannot use and allocates a stand-in (the space's layout and
dtype, `"kahan"`, a restart-2 GMRES), the admission names each such value (an integer
where `range` takes it, a real number where arithmetic does, a truth value `bool` can
give, failure flags that are 0-d integer fields within the space's slots), and once this
rank's admission has failed it sends a fixed signature of the same width.

**Refused by name.** Each of these, used on a space of more than one rank, is this rank's
admission error, with a message that names the option and says it is not qualified on
several ranks (a rank inside the envelope reads that a peer rank failed):

| Refused | Message names |
|---|---|
| a direct `step()` (not from `solve()`) | `a direct step()` |
| `solve_linearized` without a user product | `solve_linearized with the built-in finite-difference product` |
| an inner solver other than the instance built by `method` (injected at construction, or assigned to `linear_solver` later, even of the same class) | `an injected or replaced linear_solver` |
| the method-built inner solver moved to another space | `an inner solver on another space` |
| a preconditioner that declares neither `POINTWISE_APPLY` nor `COLLECTIVE_APPLY` with `EXCHANGES_GHOSTS` | `the preconditioner X, whose apply is neither pointwise nor exchanges its ghosts,` |
| a preconditioner with `method="minres"` | `method='minres' with the preconditioner X` |
| a preconditioner installed on the inner solver (`linear_solver.set_preconditioner`; exactly `IdentityPreconditioner`, which GMRES installs for none, counts as none) | `a preconditioner set on the inner solver` |
| failure flags with the built-in finite-difference product | `failure flags with the built-in finite-difference product` |
| a user masked product (`masked_apply`) | `masked_apply` |
| a `direction_observer` | `direction_observer` |
| `ls_nonmonotone_M > 1` | `ls_nonmonotone_M=3` (the value) |
| `armijo_c1_adapt=True` | `armijo_c1_adapt=True` |
| an f32 dtype, `default_fp` or reduction dtype | `dtype f32`, `default_fp f32`, `reduction dtype f32` |

**Invalid on several ranks.** In the same message, after `invalid:`: a residual callback
that is missing or not callable (`set_residual`), and a registered product, scale or
tangent assembler that is not callable; a `method` that is not one of `KRYLOV_METHODS`, or
that differs from the one the inner solver was built for; an `ls_interp` other than
`halving` or `quadratic` and an `eta_choice` other than `constant` or `eisenstat_walker`
(a serial solve falls back to halving or to Eisenstat-Walker; several ranks refuse them,
even when every rank passes the same string); a `krylov_stall_ratio` that is not finite and
non-negative (or `None`); a `residual_floor_factor` that is not finite and positive; a
restart pair outside `2 <= krylov_restart <= krylov_restart_max <= 100`. On more than one
rank the constructor no longer raises for the last four: it keeps the value (and builds a
GMRES of restart 2 in place of an unknown method or an invalid restart), so that every
rank reaches the agreement and raises there.

Each refusal is to be opened by the row that needs it, with its own multi-rank solve test.
A one-rank space (and the serial path) is not narrowed: there every option works as
without a space, the constructor validates as before and no provider call is made.

**Residual contract.** On a space, as in a serial solve (see
[Newton-Krylov finite-difference product](document.md#newton-krylov-finite-difference-product)),
the residual callback must be a function of `x` and of
state the application committed (for example the material state of the last converged load
step): every call, the perturbed evaluations of the finite-difference product and the
line-search trials included, computes `F(x)` from those alone, so no evaluation leaves
anything a later one reads. A finite-difference product makes one evaluation, on every rank
alike. A user product may read what the last evaluation left, such as
a cached tangent, only with `reevaluate_before_retry=True` (below). The residual must
refresh the ghost entries of `x` it reads on every call, perturbed evaluations included,
and write `F` on owned entries; whatever it leaves elsewhere is never reduced. The solver has no hook to undo an evaluation.

Within the envelope:

- `||F||`, `||delta||`, `||x||` (the step-resolution floor) and every line-search trial
  norm are global. The forcing term (constant and Eisenstat-Walker), the Armijo accept or
  backtrack, the null-direction and small-step branches, the retry with a wider restart
  after a rejected direction, the forward escalation after a stalled inner solve,
  divergence, convergence and `maxiter` are therefore decided from the same values on
  every rank, and `escalate_restart` / `reset_effective_restart` run on every rank
  together. The inner solve's `(info, iterations, residual)` is already the same on every
  rank.
- The finite-difference product reduces the owned `v.v`: the unmasked one through
  `norm2`; the masked one (FGMRES's fixed schedule) folds it into a one-entry lane that
  is summed over the ranks (`reduce_lanes`) before the kernel that forms the step reads
  it. That collective is made for every scheduled slot, active or not and whatever this
  rank's share (zero included), so every rank perturbs by the same step and takes the
  same zero-direction or non-finite branch. On a one-rank space there is no lane: the
  kernel reads the space's dot accumulator, so a space that owns every entry launches what
  a solve without a space launches for the step. With a borrowed ownership mask the dot
  runs the space's owned-entry kernel in place of the plain one (as many launches), and
  with a non-f64 dtype the default step counts the owned entries once (one launch and one
  host read, at the solver's first product; measured, CPU).
- Residual failure flags travel in the reduction of the norm they guard
  (`CollectiveSpace.norm_checked`, which needs `flags=len(flags)` slots), so an invalid
  residual on one rank raises the same `InvalidResidual` on every rank before any rank
  can act on it.
- After a rejected line search `F` is restored to `F(x)` from the inner right-hand side
  `-F(x)` (rank-local, exact, no collective) before the restart retry and when the search
  fails for good, as in a serial solve. With `reevaluate_before_retry=True` the residual is
  evaluated at `x` again before the retry instead, on every rank, with the collectives of
  one residual evaluation. It is for a user product that reads state left by the last
  evaluation, which is otherwise that of the rejected trial.
- The round-off scale of `set_residual_scale` is global: the number each rank's callback
  returns is taken as its owned `||a||`, and `S = m sqrt(sum_r (s_r / m)^2)` with `m` the
  global maximum (one maximum of two lanes, the value and an invalid indicator, then one
  sum), so a finite global scale above `sqrt(DBL_MAX)` keeps its floor; a negative or
  nonfinite value on any rank gives no floor on every rank. These two collectives are made
  only when a scale is registered (one more than the single sum of squares before).
- Each `solve` starts with one agreement (`CollectiveSpace.agree`, 39 fixed entries,
  `NewtonKrylov.NEWTON_SIGNATURE`), before the first residual evaluation. It compares the
  class, `method` and inner solver class, the line-search options, the forcing options,
  `krylov_maxiter`, the inner solver's allocated base restart and restart ceiling (read
  from the inner solver, not from `krylov_restart` / `krylov_restart_max`, which may have
  been changed since it was built), `krylov_stall_ratio`, the
  finite-difference step, whether a user product, a masked product,
  `reevaluate_before_retry`, a tangent assembler, a direction observer or a residual scale is set, both rebuild cadences, the class of the
  preconditioner the inner solves apply, `residual_floor_factor`, the number of failure flags and
  whether a flagged trial is retried, the iteration limit and
  tolerance, the dtype, Taichi's `default_fp` and the reduction dtype, the entry point and the
  `assemble_tangent` of `solve_linearized`; and each rank's
  admission error (a space that does not match the layout, a `reductions=` that is not its
  provider, an argument field of another shape, kind or dtype, and the refusals above). The inner solver then makes its own agreement at each
  inner solve. `solve_linearized` runs the same agreement, and so does
  a direct `step()`, which it refuses on more than one rank.

Not qualified or not changed: the residual callback, the tangent assembler and any user
Jacobian-vector product are the caller's to make collective-safe (they are called on every
rank at the same points). An invalid residual raises `InvalidResidual` on every rank
wherever it is met, except in a line-search trial with `retry_flagged_trials=True`: every rank then
clears its flags and shortens the step by `armijo_rho`. `NewtonKrylov` has no norm option: its
decisions use the 2-norm, and
`norm_inf` is qualified as a method. Reentry: `solve()` calls the instance attribute
`self.step` (an application may wrap it per instance, as TiFEM's strategies do; the
wrapper calls the original once) with a token set just around that call; the first `step`
under the token takes it. Any other call of `step`, `solve` or `solve_linearized` while the
solver runs, from a residual, product, assembler, observer or residual-scale callback,
raises `RuntimeError` before touching anything. The guard is rank-local: a callback that
reenters on some ranks only and does not catch the error leaves its peers in the next
collective. The tests use CPU emulated
ranks, among them a periodic stencil whose residual refreshes its ghosts through the world on
every evaluation. On GPUs see [Runs on several GPUs](#runs-on-several-gpus).

## Runs on several GPUs

What has run on a `CollectiveSpace` between NVIDIA A100 of one node, over tidist's `nccl` and
`nccl_native`:

| GPUs | Linear solvers | `NewtonKrylov` | Damage solvers, minimisers, mixers, trust region |
|---|---|---|---|
| 2 and 4 | CG, PCG, BiCGSTAB, MINRES, GMRES, `GMRESSolverFused`, FGMRES; diagonal and block Jacobi | with each of these methods, inside tifem | `FISTASolver`, `PDASCGSolver`, `PDASVISolver`, `HybridDamageSolver`; `FRNCGOptimizer`, `LBFGSAdapter`, `LBFGSBoxAdapter`; `AndersonMixer`, `SafeguardedAndersonFixedPoint`; `BoundTrustRegion` |

The damage solvers and the last three groups ran on small problems made for the test, not in an
application. The coarse correction (`PieceDeflatedPreconditioner`) ran inside tifem on
two and four GPUs.

## Damage solvers on a collective space

```python
space = CollectiveSpace(layout, owned_box, ctx.reductions, dtype=ti.f64)
solver = FISTASolver(layout, dtype=ti.f64, space=space)   # or PDASCGSolver, PDASVISolver, HybridDamageSolver
solver.set_operator(apply)   # refresh x's ghosts, complete A x on owned entries
solver.set_rhs(b)
result = solver.solve(d, d_old, lipschitz=None)
```

- Every norm, count, maximum and inner product covers the owned entries of all ranks once, and
  every decision is taken from these values: the Lipschitz estimate and the step size, the momentum
  restart, the size of the active-set change, the operator scale, the inner and outer stops, the test
  for non-finite input, and whether the hybrid runs its PDAS stage. A rank may own no free entry, or
  no entry at all.
- The start, the bounds, the load and the majorizer are read on owned entries only. What a solve
  leaves in the other entries of `d` is unspecified: refresh them before use.
- Each solve starts with an agreement. The ranks compare the solver class, the method called, the
  options of the solve, `default_fp`, the reduction dtype and route, and whether an operator and a
  load are set. A
  difference, or a wrong argument on one rank (an iteration budget that is not an integer, a field of
  another shape, kind, number of components or dtype), raises the same exception type on every rank before the first operator call.
  `verbose` is not compared and may differ, but must be a level on every rank.
- `kkt_diagnostics`, `projected_grad_norm`, `projected_grad_stats`, `count_constraint_violations`,
  `has_nonfinite_input`, `momentum_restart_dot`, `momentum_restart_fold`,
  `FISTASolver.estimate_lipschitz`, `PDASCGSolver.masked_dot` and `PDASCGSolver.solve_cg_masked` are
  collectives too. A call from outside a solve starts with the same agreement, on its own fields and
  options; inside a solve they add none. The plain `dot`, `norm2` and `read_delta_max` make no
  agreement: their caller must pass fields that fit.
- `PDASVISolver` builds its inner solver on the same space. An injected one must be on that same
  space instance; where the space has one rank and owns every entry it may also have no space. On
  several ranks its returned status and residual are compared after each inner solve, one more
  collective: a failure on one rank ends the solve on all of them. An exception that it raises on
  one rank only is not covered.
- The active set has one entry per component, so on a vector layout the components of one point are
  active or free independently, on one rank too.
- A one-rank space that owns every entry gives the bits of a solve without a space and never calls
  the provider. Ownership may be `None`, a full box or a NumPy mask without a zero. A Taichi mask
  field is read in every reduction, because it can change; f32 products are then formed in f64, and
  the last bits can differ.
- FISTA estimates the Lipschitz constant from a zero start with a pseudo-random vector, and PDAS-CG
  measures the operator scale with another one. Pass `global_index` to get the vectors of the serial
  solve: the index along the first axis of this rank's entry 0 where its entries follow each other in
  the serial field, or, for a 1-D layout, an i32 field with the index of every entry (global node
  numbers). Without it they are formed from the local index and the [rank](#optional-the-rank), so
  they depend on the partition: the scale decides which changes of the active set count, and the
  iteration count can differ from a serial solve, but not between the ranks.

TiFFT uses these solvers on x slabs (`parallel.decomposition: x_slab`, experimental). They are tested on
CPU emulated ranks in `libs/tisolvers/tests/integration/damage/test_damage_space_ranks.py` and on
CPU processes in `apps/tifft/tests/integration/parallel`: FISTA and PDAS-CG in
`test_x_slab_fista_damage.py`, PDAS-VI and the hybrid in `test_x_slab_bounded_damage.py`. Yarns with crack
planes and their fiber channels use them too (`test_x_slab_fibers.py`).

## Energy minimisers on a collective space

```python
space = CollectiveSpace(layout, owned_box, ctx.reductions, dtype=ti.f64)
solver = LBFGSBoxAdapter(layout, dtype=ti.f64, space=space)   # or LBFGSAdapter, FRNCGOptimizer
solver.set_objective(energy, gradient)
result = solver.solve(x, g, loss, lb)                         # lb for the box solver only
```

- The closures are the caller's. Both refresh the entries of `x` that the rank does not own.
  `energy` writes this rank's share of the energy into `loss[None]`, over what it owns; the solver
  sums the shares. `gradient` completes the gradient of the whole energy on the owned entries.
- Every inner product, the energy, the active count, the natural map and the largest step cover the
  owned entries of all ranks once. The descent test, the restart, the line search, the acceptance of
  a curvature pair and the stops are decided from these values, so all ranks take the same steps. A
  rank may own no entry. What a solve leaves in the other entries of `x` is unspecified.
- The history vectors of L-BFGS are split like `x`; its coefficients are the same on every rank.
  Where a space has several ranks, or excludes entries, `history_backend="auto"` is the host history
  and `"device"` raises `DistributedReductionsUnsupported`: the device folds cover one rank only.
- `use_ad=True` is refused there, because it differentiates one rank's share. A `step()` outside
  `solve()` is refused on several ranks.
- Each solve starts with the agreement of the damage solvers above. A wrong constructor argument on
  one of several ranks is kept for it, so every rank fails before the first evaluation. The fields
  must have the dims, the kind and the dtype of the solver; `loss` may be wider than the fields, but
  not narrower. This holds on every space, also on one rank that owns every entry, because a
  narrower field would round the solver's values without a message. `verbose` and `log_every` are
  not compared.
- The default restart period of FR-NCG counts the unknowns of all ranks.
- `LBFGSBoxAdapter.natural_map_residual` is a collective, which starts with the same
  agreement.
- A one-rank space that owns every entry gives the bits of a solve without a space and never calls
  the provider. Apart from its fields, nothing more is checked than without a space: `use_ad=True`
  and a direct `step()` work there.

TiFFT uses `LBFGSBoxAdapter` on x slabs (`phi_solver.type: lbfgs_b`); no application uses the other two
on more than one rank, and TiFEM refuses `lbfgs` and `fr_ncg`. They are tested on CPU emulated ranks in
`libs/tisolvers/tests/integration/nonlinear/test_minimiser_space_ranks.py`.

## Anderson mixing on a collective space

```python
space = CollectiveSpace(layout, owned_box, ctx.reductions, dtype=ti.f64)
mixer = AndersonMixer([layout], depth=3, space=space)     # several channels: one space per channel
solver = SafeguardedAndersonFixedPoint(dims, 3, space=tensor_space)   # a 3x3 matrix layout
```

- The Gram matrix, the right-hand side, the residual energies and the flag of a nonfinite entry are
  summed over the owned entries of all ranks in one collective. Each rank then solves the same small
  system, so all find the same rank, depth and coefficients. The weight of a channel is one over the
  number of entries that all ranks own; `channel_sizes=` is refused beside a space. A mask field that
  the space borrows is counted once, at the first proposal. A rank may own no entry of a channel.
- `observe`, `accept`, `reject`, `discard_latest_observation` and `reset` are local; every rank makes
  the same calls. A proposal starts with an agreement on the options, the number of observations and
  of retained pairs, the kind of bounds, and which channels share a space. A wrong argument on one
  rank, also of the constructor or of `observe`, raises there on every rank; so does a field of
  another dtype than the mixer's.
- `SafeguardedAndersonFixedPoint.solve` agrees once, before the first evaluation. It takes one verdict
  per trial: converged and admissible only if every rank says so, and not finite if one rank's
  residual norm is not. `evaluate` must return the residual norm of the whole problem; finite norms
  that differ between the ranks raise `CollectiveFailure` on all of them. The norm of a state that some
  rank does not admit is reported as NaN, because that rank need not hold the norm of the others. One
  rank that calls `notify_map_changed` restarts the window of every rank.
- Entries that a rank does not own are mixed from what it stored there. Refresh them before use.
- A one-rank space that owns every entry gives the bits of a run without a space and never calls the
  provider.

## Trust region on a collective space

`TaichiEnergyBlockVector` takes a `CollectiveSpace` of its scalar grid layout as `collective=` (its
`space=` is the metric). Its weighted sums and its total weight are each summed over the ranks before
the division, its block maxima and its tests for finite entries and valid bounds hold for all ranks,
and `project_damage` clips nothing on any rank when one of them finds a bad entry. The first reduction
of each vector compares the metric between the ranks and sums the weights. The projector is the
caller's collective.

`BoundTrustRegion` reads the space from the vectors that the problem's `vector_factory` returns. The
state must be a vector on the same `CollectiveSpace` object; another one, or none, is refused on every
rank. Each solve starts with an agreement on the settings. The problem's callbacks then follow these
rules:

- `box_step_limit` may return the limit of the rank's own entries, infinity for none. The smallest
  counts.
- The objective, `energy_change` and `energy_resolution` are of the whole problem. A value that is not
  finite on one rank is not finite on all; finite values that differ raise `CollectiveFailure` on
  every rank. So do curvature reports and certificates that differ in status or work.
- `evaluate`, `energy_change`, `energy_resolution` and the copy of a trial gradient may raise
  `TrialEvaluationFailure` or `FloatingPointError` on some ranks only, each after its own last
  collective. Every rank then does what a serial solve does. After a `TrialEvaluationFailure` the
  trial fails and the radius shrinks; a solve that ends for this reason has the status
  `"evaluation_failed"` if the ranks do not agree on one. A `FloatingPointError` on any rank ends the
  solve with the status `"nonfinite"`.
- Every other callback fails on all ranks or on none. `bounded_feasible_probes` and
  `select_curvature_escape` do not combine step limits or failures themselves, so give them a problem
  whose callbacks already return the same on every rank.

No application uses these routes on more than one rank yet. They are tested on CPU emulated ranks in
`libs/tisolvers/tests/integration/nonlinear/test_anderson_space_ranks.py` and
`test_trust_region_space_ranks.py`.

## Accuracy against a serial solve

The partial sums are folded in rank order, which differs from the serial summation order in
the last bits. A distributed solve is reproducible for a fixed rank count and partition but
is not bitwise equal to the serial solve. With a tight tolerance the solution agrees with
the serial one well inside f64 rtol 1e-10. Iteration counts usually agree; they may differ
by one when the residual estimate lands within rounding of the threshold, and by a few when
MINRES runs for nearly n iterations on a strongly indefinite operator (the Lanczos vectors
lose orthogonality and the last-bit differences grow).
`libs/tisolvers/tests/integration/linear/test_minres_split_ranks.py` shows both cases on
two and three emulated ranks.

A Newton-Krylov solve with the finite-difference product amplifies these last-bit
differences: each product divides the rounding of two residual evaluations by the step
(`1e-8` in f64), so its noise is about `eps / 1e-8 = 2e-8` of the residual's term
magnitudes, and the reductions that differ (the step's `||v||`, the Arnoldi dots) move that
noise. On the 24-unknown test problem the norms and inner residual estimates of a 1-rank
and a 4-rank solve differ by at most `9e-8 ||F_0||` absolute (`||F_0|| = 10.7`): `8e-4`
relative on an inner residual estimate of `4e-4`, up to `0.2` relative on one near the
noise. The serial solve against itself with `F` perturbed by one ulp differs as much or
more (`3e-3`, `0.9`). The iteration counts, backtracks and every other decision agree.
With an exact Jacobian-vector product the two runs agree to `1e-8` relative.
`libs/tisolvers/tests/integration/nonlinear/test_newton_krylov_space_ranks.py` checks both.
