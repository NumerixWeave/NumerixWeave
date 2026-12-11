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
| `MINRESSolver` | Accepted. Every reduction is a `dot` or `norm2` call. Only the identity preconditioner (`precond=None` or `IdentityPreconditioner()`): any other raises `DistributedReductionsUnsupported` at `solve`. |
| `CGPCGSolver`, `BiCGSTABSolver`, `GMRESSolver`, `GMRESSolverFused`, `GMRESSolverFusedV2`, `FGMRESSolver` | Refused at construction. |
| `FISTASolver`, `PDASCGSolver`, `PDASVISolver`, `HybridDamageSolver` | Refused at construction. |
| `NewtonKrylov`, `ArcLengthSolver`, `LBFGSAdapter`, `LBFGSBoxAdapter`, `FRNCGOptimizer` | Refused at construction. |

A refusal raises `tisolvers.utils.collective.DistributedReductionsUnsupported` (a
`NotImplementedError`) before any field is allocated. Each of these solvers has reduction
sites that do not go through the provider: fused update-and-norm kernels, device-resident
Gram-Schmidt lanes, damage and line-search lanes. A rank-local value there would silently
give a wrong answer or let the ranks take different branches, so they fail closed until
their sites are routed. A provider spanning one rank is accepted by every solver.

Two further guards:

- **Subclasses opt in again.** Acceptance is read from the class attribute
  `ROUTES_DISTRIBUTED_REDUCTIONS` on the class itself, not inherited. A subclass of
  `MINRESSolver` that adds a reduction must route it and then set the attribute.
- **Outer solvers refuse a distributed inner solver.** `NewtonKrylov`, `ArcLengthSolver`
  and `PDASVISolver` compute their own norms rank-locally, so they refuse an injected
  linear solver whose provider spans more than one rank.

Solvers outside this table (eigen solvers, the reduced-Schur and monolithic Newton drivers,
the mixed L-BFGS and trust-region drivers) take no `reductions` argument.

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
