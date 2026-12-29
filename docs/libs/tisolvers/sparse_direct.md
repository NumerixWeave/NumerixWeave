# Sparse direct solve

`SparseDirectSolver` (`tisolvers.linear`) solves `A x = b` by sparse LU of an assembled
matrix. It takes the same layouts, fields and `solve(b, x, ...)` call as the Krylov
solvers and returns the same `(info, iterations, residual)` triple.

!!! warning "Experimental"
    `SparseDirectSolver`, `SparseDirectBackend`, `TaichiLUBackend` and
    `SparseDirectUnsupported` are in the Experimental tier ([stability](api/stability.md)):
    they may change or go in any minor release. CPU only, one rank.

## When to use it

- Small systems (up to some tens of thousands of unknowns in 3-D), where one
  factorisation costs less than the Krylov iterations it replaces.
- Indefinite or badly conditioned tangents, for example after a load peak with a
  softening interface: LU pivots, so negative eigenvalues do not matter. CG and the
  SPD preconditioners do not apply there, and GMRES may stall.
- Several solves with one matrix: the arc-length corrector solves twice per iteration
  (residual and load direction) with the same tangent.

Do not use it for large 3-D meshes. Fill-in grows much faster than the number of
nonzeros: on a 3-D vector Laplacian (one arm64 macOS CPU) 3,993 unknowns factorise in
about 70 ms, 46,875 unknowns take 25 to 30 s. Memory grows with the fill in the same way.

## Usage

```python
import taichi as ti
from tisolvers.linear import LayoutSpec, SparseDirectSolver

ti.init(arch=ti.cpu, default_fp=ti.f64)
layout = LayoutSpec(ndim=1, dims=(nnodes,), kind="vector", vec_dim=3)
solver = SparseDirectSolver(
    layout,
    csr_provider=lambda: assemble_tangent_csr(),   # NpCSR or any CSR-like object
    revision_provider=lambda: tangent_revision,    # optional
)
solver.set_operator(apply_tangent)                 # the default check needs it
solver.factorize()                                 # once per new matrix (see below)
info, iterations, residual = solver.solve(b, x, rtol=1e-10, atol=0.0)
assert info == 0 and solver.last_solve_certified
```

### The matrix

The matrix comes from a zero-argument `csr_provider`, the protocol of
`SmoothedAggregationAMGPreconditioner`: it returns an `NpCSR`, any CSR-like object
(`indptr`, `indices`, `data`, `shape`; a SciPy CSR works, but tisolvers does not import
SciPy for it) or an assembled `SparseA1Operator`. `factorize(A)` also takes a matrix
directly. Each refresh copies the values it factorises, so the provider may reuse and
overwrite its buffers between refreshes. Dirichlet rows are used as the provider delivers them (identity rows and
columns from `constrain_coo` give `x = b` on the held DOFs).

DOF `k` of the matrix is component `c` of grid point `p` with `k = p * ncomp + c`, the
points in row-major order over `layout.dims`. For a vector layout over nodes this is the
node-major order of an FE tangent (`3 * node + c`); for every layout it is the order of
`field.to_numpy().reshape(-1)`.

### Analysis and refactorisation

The first `factorize()` analyses the pattern (AMD column ordering) and factorises; later
calls refactorise new values on that analysis. The pattern must stay the same: a
different one raises `ValueError` until `release()` drops the analysis. Entries stored
as zero count as pattern, so a value passing through zero does not change it.

### The refresh contract

The factors always belong to one known matrix; a solve never uses factors that are not
known to match the provider's current state:

- `factorize()` (alias `assemble()`, the per-Newton hook name of the preconditioners)
  first marks the current factors unusable, and publishes the new ones only when the
  whole refresh succeeded. If anything raises (the revision lookup, the provider, a size
  or pattern check, the backend), no factors are usable and the next `solve()` retries
  the refresh, raising again while the cause persists.
- `solve()` refreshes first when the solver is dirty (after `set_csr_provider()`,
  `invalidate()` or a refresh that raised) or when the `revision_provider` reports a new
  revision. The revision must change with every contribution to the matrix (bulk,
  interface, contact, boundary conditions); if it does not, do not pass one.
- Without a `revision_provider` the solver cannot see a new matrix: call `factorize()`
  once per new matrix, then `solve()` each right-hand side of it (the two solves of an
  arc-length corrector share one factorisation). A forgotten refresh is detected by the
  default operator check, which then reports `info = 5`; the matrix check cannot detect it.
- `factorize()` returns `False` when a value is not finite after the cast to the
  factorisation precision (an f64 `1e40` is infinite in f32) or LU reports failure (an
  exactly singular matrix, for example). `solve()` then returns `info = 2` until a later
  refresh succeeds. A bad value never raises.
- `is_factorized` is True only while the last refresh succeeded and nothing has marked the
  factors out of date since: it is False after `invalidate()` and `set_csr_provider()`. It
  does not call the `revision_provider`; a moved revision shows at the next refresh.

### Solve and the residual check

`solve(b, x, rtol=1e-8, atol=1e-12, maxiter=1, precond=None)` overwrites `x` (its start
value is ignored); `maxiter` and `precond` are accepted for compatibility and ignored.
`b` and `x` must match the layout (field kind, component count, shape) and have the
solver's dtype; anything else raises `ValueError` before any copy (mixed precision is not
supported). `b` and `x` must be different fields: `solve(b, b)` raises `ValueError` before
any refresh or copy, since the solution would overwrite `b` and the residual check would then
compare `x` with itself. A non-finite `b` is refused before the native solve. Success needs
`||b - A x|| <= max(atol, rtol ||b||)` for the caller's `b` and the `x` actually stored,
with `A` chosen by `residual_check`:

| `residual_check` | `A` in the check | Cost | Catches |
|---|---|---|---|
| `"operator"` (default) | the operator of `set_operator`; `solve()` raises without one | one operator application, two norms | a stale or wrong matrix, an inaccurate factorisation |
| `"matrix"` | a snapshot of the factorised CSR, on the host | two field copies, one host CSR product | an inaccurate factorisation (near-singular), not a stale matrix |
| `"none"` | none | finiteness of the solution | non-finite solution only; never certified |
| `"auto"` | `"operator"` if an operator is set at solve time, else `"matrix"` | | |

`residual_rtol` / `residual_atol` in the constructor replace the `rtol` / `atol` of the
call (useful when a caller passes Krylov tolerances tighter than its operator's accuracy,
for example a finite-difference Jacobian-vector product).

| `info` | Constant | Meaning | `x` |
|---|---|---|---|
| 0 | `DIRECT_CERTIFIED` | accepted (with `"none"`: finite, not checked) | the solution |
| 5 | `DIRECT_UNCERTIFIED` | residual check failed or was not finite | the direct solution, not certified |
| 2 | `DIRECT_NO_SOLUTION` | factorisation failed, or `b` or the solution not finite | untouched |

`info = 1` never occurs: Newton-Krylov reads it as an iteration cap and may still take
the step. `last_solve_certified` is True only after a checked, accepted solve, and the
class attribute `IS_DIRECT` is True, so an integration can reject every other outcome
before using the direction.

`iterations` is 1 when the backend solved and 0 otherwise. `last_solve_diagnostics` holds
the backend, the check used, `info`, `certified`, `residual`, `b_norm`, `threshold`,
`solve_seconds` and, for a refused right-hand side or solution, `failure`; the counters
`n_analyses`, `n_factorizations`, `n_failed_factorizations`, `n_skipped`, `n_solves` and
`last_factorize_seconds` are attributes.

### Precision, layouts, ranks and arches

- `dtype` `ti.f64` or `ti.f32`; the factorisation and both fields use it, whatever
  `default_fp` is (tested in both directions).
- Scalar, vector and matrix layouts on 1-, 2- and 3-D grids.
- One rank: a `reductions` provider with more than one rank, or any `space=`
  (a `CollectiveSpace`), raises `DistributedReductionsUnsupported`.
- The arch policy belongs to the backend: `"auto"` / `"taichi_lu"` raise
  `SparseDirectUnsupported` off CPU; a backend object is accepted on any arch and decides
  for itself.
- A solver belongs to the Taichi runtime it was built in. After `ti.reset()` or
  `ti.init()` (even on the same arch), `factorize()` and `solve()` raise `RuntimeError`
  before touching any cached field, array or factor; build a new solver.

## Inside NewtonKrylov and ArcLengthSolver

Both nonlinear solvers take a direct solver through `linear_solver=` (they cannot build one:
the matrix comes from the caller's CSR provider). `method="direct"` names it and is refused
without one. A solver is direct when its class sets `IS_DIRECT = True`.

```python
direct = SparseDirectSolver(layout, csr_provider=assemble_tangent_csr)
newton = NewtonKrylov(nonlin_layout, linear_solver=direct, method="direct")
newton.set_tangent_assembler(assemble_tangent)   # refreshes what the provider reads
```

- **One factorisation per tangent assembly.** `NewtonKrylov.step` calls `factorize()`
  right after the tangent assembler, at the `tangent_update_freq` gate (every Newton
  iteration by default; once per `solve()` with `per_step`, a chord method whose directions
  are still certified against the forcing term). `solve_linearized` refreshes too. In
  `ArcLengthSolver` the refresh is in the tangent assembly of each predictor and corrector
  iterate, so the residual solve `a = -K^-1 R` and the load-direction solve
  `b = -K^-1 dR/dlambda` share one factorisation. `direct_refreshes` counts the calls.
- **Any nonzero `info` is a failed inner solve.** Newton rejects the direction before the
  `direction_observer`, the line search and the update: the step record has `alpha = 0`,
  `zero_direction` and `direct_failure` (the `info`), and `solve()` returns `failed` with
  the reason "the direct inner solve failed (info=...)". The arc length treats it as
  `reject_inner_failures=True` does, whatever that flag says: a failed corrector solve
  ends the attempt before `a` or `b` is used (after a failed `a` the `b` solve is skipped)
  and the step is cut back; a failed predictor solve fails the step with the state
  untouched (a cut-back would repeat the same factorisation of the same state).
- **Tolerances.** The residual check runs at the tolerance of each solve: Newton's forcing
  term (`rtol=0`, `atol = eta ||F||`, the inexact-Newton condition), the arc length's
  `krylov_rtol` / `krylov_atol`. `residual_rtol` / `residual_atol` on the solver override
  them.
- **Refused or ignored.** A preconditioner (at construction, or assigned later and found
  at the next refresh) and `krylov_restart_max` are refused by name. `krylov_restart`,
  `krylov_maxiter`, `krylov_stall_ratio` and restart escalation do not apply (a direct
  solve never reports the iteration cap `info == 1`).
- The Krylov paths are unchanged bit for bit (checked against the previous commit on 11
  configurations of both solvers; two of them are pinned in
  `tests/unit/nonlinear/test_direct_inner.py`).

In tifem this is `solver.mechanical.linear_solver: direct` (experimental): the provider is
the constrained consistent tangent of the mechanical operator; see the tifem manual,
section 5.

## Inside BoundedBlockNewton, and its fallback

`BoundedBlockNewton` takes a direct solver for the matrix of several fields together and calls
`factorize()` once per iteration. The matrix is assembled for this call and at no other time. Its
diagonal also gives the weights that sort the bounded values into free and held ones. Whether a
state is accepted depends on its residual only, so the final state needs no matrix
([Method](block_newton.md#method)). A failed factorisation or a nonzero `info` ends the coupled
solve with the status `linear_solve`; an uncertified direction is never used.

`BoundedBlockNewton(..., fallback=BlockFallback(kind="staggered"))` says what happens then, and
after a line search without a decrease, iterates that lead nowhere, too many iterations or a
residual that is not finite. Passes that solve for one field at a time take over, and the coupled
solve goes on after them. The default, `kind="none"`, returns the failure.

- By default the passes use this same solver, pattern and analysis. The held fields get identity
  rows, so each iteration of a pass costs one factorisation of the full matrix. With `field_solver`
  every field has a direct solver of its own, and an iteration factorises the matrix of that field.
- A solution is accepted by the measure and the tolerances of the coupled system only.
- A singular matrix in the solve of one field ends the fallback with the name of that field.
- `NewtonKrylov` and `ArcLengthSolver` have no such option: they solve for one unknown field and
  have nothing to alternate.

See [Staggered fallback](block_newton.md#staggered-fallback) for the settings and the report.

## Backends

A backend is a `SparseDirectBackend`: `analyze(n, rows, cols, data)`, `factorize(data)`
returning success, an owned right-hand side `rhs` (a 1-D `ti.ndarray`) and `solve()`
returning a 1-D `ti.ndarray`. The solver keeps every check and the field copies; a
backend only factorises and solves; it receives values already cast to its `dtype` and
checked finite, and must have the solver's dtype. `backend=` takes `"auto"`, `"taichi_lu"` or a backend
object, so a CUDA backend (cuDSS, planned) plugs in without changing the solver's
interface.

`TaichiLUBackend` (`"taichi_lu"`) is `ti.linalg.SparseSolver(solver_type="LU",
ordering="AMD")`, Eigen's `SparseLU`. Facts it relies on (Taichi 1.7.4, checked on CPU):

- `factorize` on a new matrix with the analysed pattern and new values is exact (the
  unit tests compare with dense NumPy solves to `1e-10`; 30 refactorisations in a probe
  agreed to `1.1e-15`). The analysis is only the column ordering: Eigen redoes the
  symbolic LU (supernodes, row pivoting) in every `factorize`, so reusing the analysis
  saves little (analysis 3 ms, factorisation 72 ms at 3,993 unknowns).
- `info()` before the first `factorize`, and `solve` after a failed `factorize`, trip an
  Eigen assertion that aborts the Python process. The backend never makes either call.
- `SparseMatrix.build_from_ndarray` crashed the process (f64, and a second f32 build); the
  backend builds through `SparseMatrixBuilder` and one fill kernel. Explicit zeros stay
  stored.
- `solve` with a `ti.ndarray` right-hand side stays in Taichi memory (`solve_rf`); with a
  field or NumPy array it goes through NumPy.
- On CUDA, `"LDLT"` runs Cholesky, the matrix builder is f32 only, `"LU"` runs on the
  host, and `factorize` after a value change reuses stale data. That is why the backend
  refuses every non-CPU arch instead of falling through to it.
- Memory does not grow with refactorisations. Current RSS (not the peak), 3,993 unknowns,
  one solver, the provider overwriting its buffer with new values each time: 141 MB
  before the first factorisation, 203 MB after 20 warm-up refactorisations and solves,
  then 211 to 215 MB at every sample over 500 more (flat after the first 150). `release()`
  dropped it to 210 MB (the allocator keeps most freed pages), and a new analysis and
  factorisation brought it back to 211 MB.

### Starting afresh after a rejected solve

cuDSS can factorise an exactly singular matrix (a zero row) with status 0; its analysis then
holds a pivot matching built from those values, and refactorising a later regular matrix on
it can again report status 0 with a factor that does not solve. So whenever the solver
rejects a solve (`info` 2 after the native solve ran, or 5), `EngineDirectBackend` closes its
engine solver at the next factorisation and analyses the new values afresh
(`n_fresh_after_rejection` in `backend_diagnostics`). The factors stay usable for further
solves until then. The Taichi LU backend ignores the hint.

Newer engines (after the capability-49 wheel) return status 19 from `analyse`, `factorise`
or `refactorise` for a non-empty row of explicit zeros, without calling cuDSS; a 19 from
`analyse` leaves the engine solver unanalysed. The factorisation then fails (`factorize()`
is `False`, `solve()` gives `info = 2` with no native solve) and the next matrix is analysed
and factorised again. With either engine a zero row never gives a certified solve, and
Newton and arc length see a failed inner solve. A zero column is not detected by the engine
and has no handling here: its factorisation may succeed, and only the
residual check of the solve rejects the result.

### Device values

With the engine backend (`EngineDirectBackend`, cuDSS on CUDA) the matrix values can be
built on the device instead of by the CSR provider: `set_device_source(source)` takes an
object with `shape`, host int32 `indptr` / `indices` (sorted), `values` (a scalar f64
`ti.ndarray` of length nnz), `pattern_revision` and `refresh()`, the device fine source
protocol of `tisolvers.linear.device_fine` without the block part. Each `factorize()` calls
`source.refresh()` and the engine factorises `source.values` in place
(`analyze_device` / `factorize_device` on the backend): nothing is copied to or from the
host. The pattern is analysed once per `pattern_revision`, and a new revision is analysed
again. A `NonfiniteOperator` from the refresh, or a nonfinite value, makes `factorize()`
return `False`, as on the host route.

- The values array must not change between a factorisation and the last solve that uses it.
  Only `factorize()` refreshes the source, so give each solver its own source (tifem's
  `DeviceTangentAssembly.with_own_values()` shares one plan between Newton and the path
  solver this way).
- `b` and `x` go through the backend's two persistent ndarrays (one gather and one scatter
  kernel each solve). From engine capability version 49 the engine takes contiguous dense
  f64 fields too, and the solver passes `b` and `x` themselves for a 1-D scalar field of
  length `n` or a 1-D `Vector.field(3)` of `n / 3` points (read as its flat storage
  `3 * node + c`): no copy kernels (`last_solve_diagnostics["operands"]` is `"fields"`).
  Other layouts, older engines and a field the engine refuses keep the copies. On that route
  a failed native solve may have written `x` (`info = 2` all the same).
- The default `"operator"` check stays on the device; the `"matrix"` check copies the values
  to the host once per refresh, at its first solve.
- Refused by name: a backend that takes no device values (`taichi_lu`), an f32 solver, a
  source of another size; `factorize(A)` with an explicit matrix while a source is set.
- The values operand is an ndarray here. In tifem, `linear_solver: direct` on CUDA uses
  this route when the engine provides `sparse.assemble_csr_values_into`.

### Cost of a solve

Measured at 3,993 unknowns (77,319 nonzeros, vector layout, f64, CPU):

| Step | Time |
|---|---|
| build the Taichi matrix from the CSR (values upload, fill kernel, build) | 10 to 12 ms per factorisation |
| field to `ti.ndarray` (gather kernel) | 0.1 to 0.5 ms |
| triangular solves | 1.1 to 2.5 ms |
| `ti.ndarray` to field (scatter kernel) | 0.2 to 0.5 ms |
| `"matrix"` check (host CSR product) | 0.1 ms plus two host copies |

The two copies cost about as much as `field.to_numpy()` / `from_numpy()` and a fraction
of the solve; the right-hand side and the solution never pass through Python lists.
Ranges are from runs on an idle and on a loaded machine.
