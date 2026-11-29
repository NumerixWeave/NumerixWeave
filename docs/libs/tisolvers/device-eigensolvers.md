# Device symmetric eigenpairs

`tisolvers.eigen.LOBPCGSolver` computes a partial extreme spectrum of a fixed,
real symmetric operator in Euclidean scalar coordinates. It implements the
three-term block trial space `[X, W, P]` with on-device orthogonalization and
Rayleigh–Ritz extraction. The initial implementation supports f64. Figures
measured on the CPU and on an A100 are under
[Measured results](#measured-results).

The operator may use dense, sparse or matrix-free storage. Supply a device
callback `apply_A(out, inp)` acting on scalar Taichi fields of length N. The
callback must be fixed, linear and self-adjoint throughout a solve. Flatten
vector/tensor unknowns into orthonormal scalar coordinates explicitly. There
is no implicit weighted metric or complex support; a generalized problem
`A x = λ B x` with an explicit SPD `B` is opted into with `set_metric`
(see [Generalized metric](#generalized-metric)).
Operators that can act on several vectors at once should use the block
callback form described [below](#block-callbacks). Vector/matrix field
adapters remain future work.

```python
import taichi as ti
from tisolvers.eigen import LOBPCGSolver

ti.init(arch=ti.cpu, default_fp=ti.f64)  # development backend
n, b, k = 100, 4, 3
initial = ti.field(ti.f64, shape=(n, b))

@ti.kernel
def seed():
    for i, j in initial:
        initial[i, j] = ti.sin(ti.cast((i + 1) * (j + 2), ti.f64))

@ti.kernel
def apply_A(out: ti.template(), inp: ti.template()):
    for i in range(n):
        out[i] = (i + 1) * inp[i]

solver = LOBPCGSolver(n, nev=k, block_size=b, maxiter=100,
                     rtol=1e-8, atol=1e-10,
                     which="smallest_algebraic")
solver.set_operator(apply_A)
seed()
result = solver.solve_device(initial)
# Consume result.vectors / values / converged in your own device kernels.
report = solver.read_diagnostics()  # explicit host reporting boundary
```

`largest_algebraic` targets the opposite end, including on indefinite
operators. These choices mean algebraic order, not smallest/largest magnitude.
Result storage has working-block capacity b; consume only the first `nev`
columns. Small residuals certify proximity to some eigenvalues, not that the
initial block observed every desired extremal eigenspace.

The result attributes are field handles and do not export numerical state:
`vectors`, `values`, absolute `residuals`, `normalized_residuals`, per-column
`converged`, `converged_count`, `status`, `iterations`, `orthogonality` and
`b_orthogonality` (the same handle as `orthogonality` unless a metric is set).
Final residuals are recomputed with the declared original effective operator:

```text
||A_eff x - lambda x|| <= atol + rtol (||A_eff x|| + |lambda| ||x||)
```

Use a positive absolute tolerance when numerical zero modes matter.
`EigenStatus` distinguishes convergence, iteration exhaustion, rank breakdown,
invalid arithmetic and projected-solve failure. Read status and convergence
flags before treating the returned fields as certified eigenpairs. A zero
iteration budget still performs initialization and final certification.
Reading status through `read_diagnostics()` is an explicit host boundary;
perform it after the device interval, or consume `result.status` in a kernel.

**Projected symmetry gate.** Rayleigh–Ritz decomposes the projected matrix
`M = Uᵀ A U` with the device Jacobi solver. `M` is max-scaled and its
relative asymmetry `max |M_ij − M_ji| / max |M|` is measured. Above
`projected_symmetry_tolerance` the solve stops with `PROJECTED_FAILURE`. The
default, `None`, keeps the fixed gate of 1e-12 (`10 ×` the Jacobi tolerance).
Below the gate, Jacobi decomposes the symmetric part `(M + Mᵀ)/2` and certifies
its residual against that same symmetric part. A symmetric operator gives
asymmetry at rounding level (2e-16 on the dense unit case). An operator applied
in floating point with long cancelling sums can exceed 1e-12: an operator of
the form `Lᵀ D L` with a dense triangular `L` gave 5e-13 to 1.1e-12. Raise the knob only for asymmetry
that is rounding in a symmetric operator, never to admit a nonsymmetric one.

```python
solver = LOBPCGSolver(n, nev=1, block_size=4, projected_symmetry_tolerance=1e-10)
report = solver.read_diagnostics()
report["projected_asymmetry"]  # largest relative asymmetry of this solve
```

`read_diagnostics()["projected_asymmetry"]` is the largest relative asymmetry
measured during the last solve. It is zeroed at solve start and kept in
`solver.projected.asymmetry`. Read it to size the knob. A solve that failed on
the gate reports the asymmetry that tripped it.

Optional `set_projector(apply_Pi)` defines the effective problem
`A_eff = Pi A Pi` on the admissible subspace. Pi must be an orthogonal
projector in the declared coordinates. Excluding an invariant/null mode
preserves the other modes; arbitrary exclusions define a different problem.
`set_preconditioner(apply_M, spd=True)` requires the caller to qualify a fixed
SPD residual action. For a bare kernel the flag records a contract, not a
proof. An action that declares an `spd_contract`, or any object with a
`solve` method, is checked at the seam by `qualify_spd_action`: a solver
object (an inner Krylov solve, tolerance- or iteration-terminated) and a
declared indefinite, nonsymmetric, variable or nonlinear action are rejected
before registration. An indefinite operator inverse is not an SPD
preconditioner. The qualified actions below satisfy the contract by
construction.

The contract types (`SPDContract`, `SPDQualificationError`, `qualify_spd_action`,
`attach_spd_preconditioner`, `DeclaredSPDAction`) and `chebyshev_coefficients` are
defined in `tisolvers.utils.spd_contract`; `tisolvers.eigen.preconditioners` and
`tisolvers.linear.chebyshev_semi_iteration` re-export them, so every historical
import path is the same object. `linear` (the multigrid V-cycle) builds its
`SPDContract` from `utils`, so `linear` does not import `eigen`.

`gershgorin_upper_bound` sums each row with `np.add.reduceat` through
`utils.csr_rowsums.csr_abs_row_sums(method="reduceat")`. The other Gershgorin
bounds in `linear` use `np.add.at` or `np.bincount` (sequential sums); the three
are not bitwise equal and are intentionally not unified.

## Generalized metric

`set_metric(apply_B, *, block=False)` turns the solve into the symmetric
definite pencil `A x = λ B x`.

**Contract.** `B` must be fixed, linear, symmetric and positive definite for
the whole solve. It is declared in the same Euclidean scalar coordinates as
`A`. `apply_B` takes the operator callback forms, scalar `(out, inp)` or
block `(out, inp, columns)` (see [Block callbacks](#block-callbacks)). The
solver does **not** test that `B` is SPD. There is no device detector, and a
non-SPD `B` gives undefined results. Qualify `B` on the host before
registering it, for example by a Cholesky factorization of an assembled
matrix. The test suite's `_helpers/eigen_pencil.validate_spd_metric` does
this. Nonfinite `B` output is detected and gives status `NONFINITE`.

```python
solver = LOBPCGSolver(n, nev=1, block_size=2, maxiter=200, rtol=1e-9)
solver.set_operator(apply_K)               # A = K
solver.set_metric(apply_K0, block=True)    # B = K0, SPD, qualified on the host
solver.set_preconditioner(apply_T, spd=True)  # fixed SPD T ~ K0^-1, unchanged
result = solver.solve_device(start)
```

**What changes.**

- The trial block `S = [X, W, P]` is compressed to a B-orthonormal basis
  `U`, so Rayleigh–Ritz still solves the symmetric projected problem
  `(Uᵀ A U) y = θ y` with the same projected Jacobi solver.
- The solver keeps `B X`. The residual is `R = A X − B X Θ`.
- The preconditioner still acts on that residual, `W = T R`, and the `P`
  recurrence is unchanged. `B P` and `B W` are not kept: every compression
  takes a fresh B-image of its basis, so nothing else reads them.
- `vectors` are B-orthonormal: `Xᵀ B X = I`.

**Orthogonalization.** `BlockOrthogonalizer` runs in metric mode. It first
does the Euclidean two-pass compression (rank decided as before), then one
block application `B V` to the Euclidean basis `V`. A second two-pass
Gram–Schmidt sweep in the B-inner product follows, in place:

- dot products use the B-images of the accepted basis columns;
- the working column's image is carried through the same updates;
- the rank test is `‖q‖_B² = qᵀ (B q) > 10⁻²⁴ ‖v‖_B²`.

The Euclidean first stage bounds the cancellation of the B-sweep by
`sqrt(cond(B))`, so the carried images `B U` stay accurate. A single B-sweep
over the raw trial block would carry images with relative errors of up to
`1/rank_tolerance` on near-dependent columns. Both schedules support metric
mode, the batched `compress_device` and the serial reference. On the unit
inputs they agree on rank and give `‖Uᵀ B U − I‖_F ≤ 1e-13` for diagonal
and dense SPD `B`. `metric_count` counts B applications as scheduled column
actions, like the other counters:

- per iteration, one block of `3b` (one per trial column);
- per solve, another `3b` at initialization and `b` for the final `B X`;
- with a projector, `b` more after each projection (initialization and
  every iteration).

**Convergence and diagnostics.** The test stays per column, in the declared
Euclidean norm:

```text
||A x - θ B x||₂ <= atol + rtol (||A x||₂ + |θ| ||B x||₂)
```

`residuals` and `normalized_residuals` report these quantities. The final
certificate recomputes `A X` and `B X` with fresh applications.
`b_orthogonality` (field handle and `read_diagnostics()` entry) is
`max |Xᵀ B X − I|` over the working block. `CONVERGED` requires it below
1e-8, just as the Euclidean `orthogonality` gates the standard problem.
`orthogonality` is still reported. With a metric it measures `Xᵀ X`, which
is not expected to be the identity, so it is informational only.

**Converged is not "lowest".** `CONVERGED` certifies small residuals for
*some* pencil eigenpairs. It does not certify that they are the extreme
ones. A start block B-orthogonal to the lowest eigenvector, with no
preconditioner to reintroduce it, converges honestly to the next pairs. The
generalized-pencil integration tests exercise exactly that case. Whether the
pairs are extreme is a separate host acceptance step, for
example a Sylvester inertia count of `A − σ B` below `θ − δ`, with `δ` the
`B⁻¹`-norm residual.

**Projector restriction.** With a metric, a projector `Π` must be
**B-self-adjoint** (`Πᵀ B = B Π`). Only then is `Π A Π` restricted to
`range(Π)` a symmetric definite pencil with `B`. The metric is never
chained with `Π`, and `B X` is recomputed after each projection. One case
qualifies and is tested: a coordinate mask (`Π = diag(0/1)`) with a `B` that
does not couple masked and free coordinates, for example a diagonal `B` or a
`B` that is block-diagonal across the mask. Anything else is out of scope.
That includes a mean-removal projector with a non-scalar `B`, and the
K0-orthogonal projector `K0⁻¹ P G⁻¹ Pᵀ`, which would need a separate
metric-aware interface that the library does not have.

**Preconditioner.** Nothing changes in `set_preconditioner`. `T` is still a
fixed SPD linear action on the residual, now `A X − B X Θ`. For a pencil, a
`T ≈ B⁻¹`-type action is the natural choice.

**Storage.** The first `set_metric` allocates `B X`, the orthogonalizer's
`(N, 3b)` B-image block and working-column image, and the
`b_orthogonality` scalar: `4Nb + N + 1` f64 and one i32 entry. They are
reported as `allocation_manifest["metric_bytes"]` and included in the
floating-point, integer and total counts. Budget exhaustion raises
`MemoryError` and leaves the solver unchanged. A block metric shares the
`(N, 3b)` block input staging of the other block callbacks. Its output is
staged in `A U`, which is dead during compression.

**Specialization.** Without `set_metric` the solver runs exactly the
standard kernels: `B = I` is not a runtime branch. All result fields are
bitwise identical to the pre-metric solver on dense, CSR, block stencil,
projected, preconditioned, `b = 1` and exhausted cases. The metric path uses
separate kernels (`_extract_metric`, `_metric_residual_certificate`) and the
orthogonalizer's metric kernels.

### Final re-orthogonalization

`LOBPCGSolver(final_reorthogonalize=True)` (default `False`) adds one device
step after the last iteration and before the final `A X` / `B X`
applications: the returned block `X` is re-orthonormalized in the solve's
metric (B, or Euclidean without a metric) by the same two-pass Gram–Schmidt
kernels that compress the trial block every iteration, applied once more to
`[X | 0 | 0]` (order `b`). The B-orthonormality of a converged block is
otherwise whatever the last Rayleigh–Ritz left (`max |Xᵀ B X − I|` of
6e-12 to 1.2e-11 on generalized plate pencils, against a host
certificate at 1e-12); the polish brings it to rounding level (≤ 1e-13 in the
unit tests, 2e-16 on dense pencils). Everything stays on the device: no host
Gram, no `.to_numpy()` of the block.

What is recomputed afterwards: `A X` and `B X` with fresh applications (the
existing final applications), the eigenvalue estimates as Rayleigh quotients
`θ_j = (x_jᵀ A x_j) / (x_jᵀ B x_j)` of the new columns (two more tasks in the
final certificate kernel), and the final certificate itself: residuals
`A X − B X Θ`, `orthogonality`, `b_orthogonality`, `converged` and `status`.
Since Gram–Schmidt on a nearly B-orthonormal block is a near-identity
transform, the eigenvalues move by the orthogonality defect times the
spectral spread (6e-16 relative on the dense unit pencils). What is not
recomputed: `P`, `A P`, `W`, `R` of the last iteration, the iteration count
and the Ritz ordering (columns map one to one).

The block is replaced only when the compression keeps all `b` columns and
nothing nonfinite appears; otherwise `X` stays as the schedule returned it
and the plain result follows. A failed solve (status ≥ 3) feeds zeros and
skips. `read_diagnostics()["final_reorthogonalized"]` reports 1 (replaced),
0 (skipped) or `None` (step off). Cost: one compression (`1 + 3b` launches,
`2 + 21b` tasks on the fused CPU schedule, plus the metric stage and one
block `B V` application with a metric), the two-task commit and the two
Rayleigh tasks; `metric_count` gains `3b` scheduled column actions,
`operator_count` none. The flag is compile-time (`ti.static`): off, the
solver has exactly its previous fields (`allocation_manifest` differs only by
one i32 when on), launches and bitwise results.

## Residual preconditioners

`tisolvers.eigen.preconditioners` provides fixed SPD residual actions
`T ≈ A^-1` for LOBPCG. Each `apply(out, inp)` call stays on the device: it
launches kernels and the operator callback. It never reads numerical state
to the host. Install one with `attach_spd_preconditioner(solver, action)`.
That helper runs `qualify_spd_action` and then
`solver.set_preconditioner(action, spd=True)`.

```python
from tisolvers.eigen.preconditioners import (
    ChebyshevPreconditioner, JacobiPreconditioner,
    attach_spd_preconditioner, estimate_lambda_max,
)

jacobi = JacobiPreconditioner(diagonal)  # host array, finite and > 0
bound = estimate_lambda_max(apply_A, n, inner=jacobi)  # setup only
degree = 17                              # odd: see "Definiteness"
cheb = ChebyshevPreconditioner(apply_A, n, bound.upper / (10 * degree**2),
                               bound.upper, degree, inner=jacobi)
attach_spd_preconditioner(solver, cheb)
```

| Action | `T` | Operator applications per `apply` | Setup |
|---|---|---|---|
| `JacobiPreconditioner(diagonal)` | `D^-1` | 0 | upload `1/d` |
| `ChebyshevPreconditioner(apply_A, n, lam_lo, lam_hi, degree, inner=None, *, apply_A_block=None, block_columns=None)` | `p(M^-1 A) M^-1`, `M^-1` = identity or a qualified inner action | `degree - 1` of `A`, `degree` of `M^-1` | coefficients from the interval; spectral bound below |

**Block forms.** Both actions can be registered through the
[block seam](#block-callbacks) with `set_preconditioner(action, spd=True,
block=True)` or `attach_spd_preconditioner(solver, action, block=True)`.
The solver then calls `action.apply_block(out, inp, columns)` on its
`(N, 3b)` staging fields. The scalar `apply(out, inp)` is unchanged and is
what `block=False` registers.

- `JacobiPreconditioner.apply_block` scales the block in one launch.
- `ChebyshevPreconditioner` has a block form only when it is constructed with
  `block_columns=m`, where `m ≥ columns`. Use `m = 3b` for LOBPCG. It then
  allocates three `(N, m)` work blocks, four with a callback inner action. The
  recurrence runs once over the block. Each degree step uses one fused kernel,
  one residual kernel and the operator. The operator is `apply_A_block(out,
  inp, columns)` when given, otherwise `apply_A` column by column. A callback
  inner action uses its own block form when it has one.

Each column goes through the scalar recurrence. Per column, a block
application costs what `apply` costs, so `operator_applications_per_apply`
(`degree − 1`) still counts operator applications per column.

On a 40×40 SPD matrix with b = 1, 3 and 8 (all `3b` columns), the block and
per-column scalar results compare as follows. Jacobi is bitwise equal.
Chebyshev with the scalar-operator fallback is bitwise equal. Chebyshev with
a block operator kernel is within 6.9e-16 relative; that kernel is a separate
compilation, so its summation order is not pinned.

`qualify_spd_action(action, block=True)` returns `apply_block`. It refuses a
Chebyshev action built without `block_columns`. For a `DeclaredSPDAction`
around a caller's block kernel, it still returns that action's `apply`. The
SPD contract declarations are the same for both forms.

The Chebyshev action is the fixed Chebyshev semi-iteration for `A^-1` on
`[lam_lo, lam_hi]` with a zero initial iterate. It reuses
`tisolvers.linear.chebyshev_semi_iteration.chebyshev_coefficients`. The
coefficients depend only on the interval, never on the residual, so the
action is linear. It is also symmetric. A `JacobiPreconditioner` inner action
is fused into the recurrence kernel. Each degree step costs one fused kernel,
one `A` call and one residual-update kernel.

**Definiteness.** `T` is positive definite iff `p > 0` on the spectrum of
`M^-1 A`. That holds on all of `(0, lam_hi]` for any `0 < lam_lo < lam_hi`.
So `lam_lo` is only a tuning knob and need not bound `lambda_min`. Modes
below it are preconditioned more weakly, but never with the wrong sign.
`lam_hi` **must be an upper bound** of `lambda_max(M^-1 A)`. Beyond it, an
even degree gives `p <= 0` from `lam_lo + lam_hi` upward, and the action
becomes indefinite: it amplifies the missed modes with the wrong sign. An odd
degree keeps `p > 0` on `(0, inf)`, so an under-estimate costs efficiency
rather than definiteness. Prefer odd degrees.

**Bounding `lambda_max`.** `estimate_lambda_max(apply_A, n, inner=None,
steps=40, safety=1.1)` runs a device power iteration on `M^-1 A`. It records
the A-inner-product Rayleigh quotient `(Av)^T M^-1 (Av) / v^T A v`. That
quotient is a lower bound that rises monotonically toward `lambda_max`. The
estimator reads its history once at the end, which is a setup-time host
boundary. It returns `rayleigh`, `upper = safety * rayleigh`, the history and
the last relative change. Short runs under-estimate. A 5-step estimate was 15–26%
low on 3-D grids. After 40
steps the measured shortfall was at most 2.1%, so the default `safety=1.1`
covers it. The unit tests check this against exact `lambda_max` on 1-D and
3-D problems.
For an explicit matrix, `gershgorin_upper_bound(csr, inverse_diagonal)` gives
a rigorous bound for `D^-1 A`. A nonpositive curvature raises
`SPDQualificationError`.

**When to use which.** Jacobi is the zero-cost baseline. It suffices when
diagonal scaling removes most of the conditioning. Use Chebyshev with a
Jacobi inner action (`cheb-J`) for variable-coefficient diffusion or
frozen-tangent operators whose Jacobi-scaled condition number stays large.
Higher degrees cut outer iterations: each LOBPCG iteration carries
orthogonalization and Rayleigh–Ritz costs that dominate launch-bound runs. The
extra `b (degree - 1)` operator applications per iteration buy that
reduction.
On the exported benchmark matrices (diffusion, tangent and optimizer families,
N=128 to 2048) every `cheb-J` degree from 9 to 65 also used fewer total
operator applications than the Jacobi baseline. The cheapest degree in
applications grew with the problem: 17–33 at N=128 and 33–65 at N=512 and
N=2048. Chebyshev on `A` itself, with no inner action, helped much less on
these strongly variable diagonals and still failed diffusion N=2048.

**Rejected actions.** `qualify_spd_action` refuses undeclared callables,
solver objects, and actions that declare a non-fixed or nonlinear
`SPDContract`. It also refuses an indefinite or nonsymmetric one. An inner
Krylov solve is not a fixed SPD action. That holds even with a *fixed*
iteration count. CG's step lengths are quotients of the residual it is
handed. `k` steps therefore apply a polynomial that depends on the input:
the map is homogeneous but not additive. Freezing the step lengths recorded on one seed
gives a linear, symmetric map. That map was indefinite for
16 and 32 steps on the exported diffusion N=512, tangent N=512 and optimizer
N=128 matrices, and for 8 steps on the first two. Shift-invert
and exact inverses of indefinite operators are not SPD preconditioners. Using
either of these would make a different LOBPCG contract (flexible or
indefinite preconditioning), which is not implemented. Wrap a hand-written
kernel you have qualified in `DeclaredSPDAction` to admit it.
`probe_spd_action(action, n)` is a setup-time diagnostic on random vectors.
It checks repeatability, additivity, symmetry and positive Rayleigh
quotients. Passing it is necessary but not sufficient.

Restart and stagnation recovery are not part of this interface. They are
algorithmic changes that need dedicated numerical tests and separate review
(TODO, tracked under Priority 4 of the optimization to-do).

## Block callbacks

A scalar callback runs once per scheduled column, so the solver also launches
its own copy kernels once per column. Each of `set_operator`,
`set_preconditioner`, `set_projector` and `set_metric` accepts `block=True`. A block callback
then receives `(out, inp, columns)`:

- `out` and `inp` are solver-owned f64 fields of shape `(N, 3b)`.
- `columns` is a Python `int`, either `b` or `3b`.
- The callback must apply its action to columns `0..columns-1`. It may ignore
  later columns, and the solver never reads them.

Declare `columns: ti.template()`. That gives two specializations and no
per-launch argument upload. Declaring it `ti.i32` also works, but every launch
then uploads it.

Whichever form is registered, the solver keeps the scalar semantics:

- The first `columns` columns of `out` are zero on entry, so scatter/atomic-add
  operators may accumulate.
- Inputs are sanitized as before. Columns past the orthogonal basis rank and
  preconditioner columns that have already converged arrive as zeros. Every
  column arrives as zeros after a terminal status.
- Projection still defines `A_eff = Pi A Pi`. The solver applies Pi after every
  operator and preconditioner action, and projects iterates and search
  directions as before. Pi never follows a metric action.
- The solver rejects non-finite callback output with status `NONFINITE`.

Each role chooses its form independently. A scalar callback registered next to
a block callback is adapted column by column.

```python
@ti.kernel
def dense_block(out: ti.template(), inp: ti.template(), columns: ti.template()):
    for i, j in ti.ndrange(n, columns):
        value = ti.cast(0.0, ti.f64)
        for k in range(n):
            value += A[i, k] * inp[k, j]
        out[i, j] = value

@ti.kernel
def csr_block(out: ti.template(), inp: ti.template(), columns: ti.template()):
    for i, j in ti.ndrange(n, columns):
        value = ti.cast(0.0, ti.f64)
        for entry in range(indptr[i], indptr[i + 1]):
            value += data[entry] * inp[indices[entry], j]
        out[i, j] = value

@ti.kernel
def stencil_block(out: ti.template(), inp: ti.template(), columns: ti.template()):
    for i, j in ti.ndrange(n, columns):
        value = 2.0 * inp[i, j]
        if i > 0:
            value -= inp[i - 1, j]
        if i + 1 < n:
            value -= inp[i + 1, j]
        out[i, j] = value

solver.set_operator(csr_block, block=True)
```

Do not keep references to `out` or `inp`. They are solver staging fields and
are overwritten by the next application. With at least one block callback
registered, each application costs two solver launches plus the callbacks
(three if a projector follows an operator or preconditioner). The scalar path
costs `columns + 1` solver launches.

`operator_count`, `preconditioner_count`, `projector_count` and
`metric_count` count scheduled column actions, whichever form is registered. A block call over
`columns` columns adds `columns`, and the projection that follows an operator
or preconditioner adds `columns` to `projector_count`. The counts include
masked columns. They are not counts of Python calls or of useful applications.

Workspaces are allocated at construction and reused by subsequent solves.
`memory_budget_bytes` rejects insufficient capacity before numerical workspace
allocation; `allocation_manifest` and `memory_bytes` report storage. These
counts describe solver fields and exclude caller-owned operators/starts and
backend allocation overhead. Result handles are borrowed solver storage:
the next solve overwrites them. Initial vectors must not alias solver output.
Explicit per-solver release/SNode ownership is not yet provided; reuse is
supported within the surrounding Taichi runtime's allocation lifetime.
The baseline allocates 20 N-by-b f64 block equivalents plus dense algebra and
reduction scratch. Gram partials add `(3b)^2 ceil(N/256)` values, the
certificate partials `(3 + 2b) b ceil(N/256)` plus `3b ceil(N/256)` chunk
maxima, and the fused orthogonalization `(2 · 3b + 2) ceil(N/256)` (dot
partials, column maxima, two norm rows): storage has an O(Nb²/256) term as
block size varies. With c = 3b and K = ceil(N/256), the manifest counts
`20Nb + 5N + 4c² + cb + 9b + 3c + 6 + K(c² + (3 + 2b) b + 3b + 2c + 2)` f64
and `b + c + 13` i32 entries (rank, invalid, accepted and column of the
orthogonalizer, its `c` per-column flags, `metric_count` and the other
counters); a unit test checks it against the allocated fields, with and
without a metric. A metric adds `4Nb + 2N + 1` f64 and one i32 entry,
reported as `metric_bytes` (see
[Generalized metric](#generalized-metric)); without one, `metric_bytes` is 0.
Consult the exact manifest when selecting b, rather than relying on an O(Nb)
estimate. Registering the first block callback allocates one more `(N, 3b)`
f64 input staging block, `8 N 3b` bytes. It is reported as
`allocation_manifest["block_staging_bytes"]` and included in
`floating_point_bytes`, `total_bytes` and `memory_bytes`. The block output
reuses the `A U` image block, which is dead between the update and the next
basis application. If the staging block would exceed `memory_budget_bytes`,
registration raises `MemoryError` and leaves the callback unset. Scalar-only
solvers keep the formula above, with `block_staging_bytes` equal to 0.

The trial block is compressed by two-pass Gram–Schmidt with per-column
max-scaling and the rank test `||q|| > 1e-12 ||x||` after both passes. Each
pass is a batched classical step: all dot products against the current basis
are reduced together, folded once and subtracted once (CGS2), in one of two
task schedules of the same arithmetic, chosen when the orthogonalizer is built
(`BlockOrthogonalizer(fused=)`, `LOBPCGSolver(fused_orthogonalization=)`;
default: fused on the CPU, per-column kernels on CUDA). The fused schedule
(`compress_device_fused`) is one kernel of seven backend tasks per trial
column after a reset kernel of two (`1 + 3b` launches, `2 + 21b` tasks per
compression; the column index is a device counter, so no launch carries a
scalar argument) and is 1.5× faster on the CPU; the per-column schedule
(`compress_device_columns`, twenty tasks per column) is 2.6× faster on the
A100, because the fused reduction threads also carry the
deflation. Both are bit-for-bit equal under strict math and within 1e-13
relative under fast math. The original serial modified Gram–Schmidt schedule
(`6c² + 7c + 1` launches) remains as
`BlockOrthogonalizer.compress_device_reference`, the qualification
reference: all give identical rank decisions on the graded, clustered,
dependent, nonfinite and tolerance-edge unit inputs. The per-iteration task
budget of the whole solver and the A100 per-kernel measurement are under
[Measured results](#measured-results).

By default the launch schedule is fixed by metadata. Numerical state,
projected algebra, rank decisions and convergence stay in fields during
`solve_device`. Unmasked callbacks still execute after convergence with
sanitized inputs, so the scheduled launch cost is not eliminated by early
device convergence. A terminal status reached inside the loop is retained:
inactive iterations leave vectors, values, `iterations` and `status`
unchanged, and only the final original-operator certificate may revise
`CONVERGED` (to `MAXITER`). The result therefore does not depend on how much
budget remains after the terminal iteration.

`poll_interval=p` (default `None`) is an opt-in **contract change**, not a
transparent optimization. Before scheduled iterations 0, p, 2p, ... below
`maxiter`, the solver copies the scalar `status` to the host (one
synchronizing device-to-host read); once it is no longer `RUNNING`, the
remaining iterations are not launched and the final certificate follows at
once. Result fields are identical to the fixed schedule; the callback
counters, which count scheduled callbacks, fall accordingly.
`read_diagnostics()` also reports the host counters `scheduled_iterations`
and `status_polls`. No other host read occurs in the solve. Detection lags the
terminal iteration by at most p − 1 iterations, and an exhausted budget pays
ceil(`maxiter`/p) reads for no saving. Leave it unset for a strictly
device-resident interval, e.g. inside captured or asynchronous pipelines.

```python
solver = LOBPCGSolver(n, nev=k, block_size=b, maxiter=100, poll_interval=5)
```

Uploads, compilation and explicit reports are external boundaries. Python
access guards check this contract at runtime, but do not replace native CUDA
transfer traces, synchronization inspection, race checks or performance data.
One Python-level kernel call may contain several backend tasks.

## Fast math and compensated reductions

Taichi's `ti.init` compiles with `fast_math=True` by default. The eigen
package supports both settings, and its certificate accuracy is the same
under each. The reductions are the Gram and projected matrices, the
orthogonalization dots and norms, and the residual and orthogonality
certificates. Each is a compensated (Kahan) sum: 256-term chunk partials,
then a compensated fold over the chunks.

Fast math lets LLVM reassociate floating-point algebra. Plain Kahan code then
loses its compensation: `((t + y) − t) − y` folds to zero, and every sum
becomes a naive sum. `tests/unit/utils/test_reductions.py` runs the
library's reductions on adversarial inputs under both settings and compares
the results with `math.fsum`.

Before the guard, on N = 2²⁰ terms with fast math on:

- adversarial chunk sums were off by 1.4e-14 to 1.5e-14 relative (62–110 ulp);
- the residual norm was off by 7.1e-15;
- the orthogonality certificate read 1.8e-15 for a true defect of 1.4e-14;
- the optimized IR of `_sum_parts` had no `fsub` at all (three without fast
  math).

With fast math off, the results matched a host Kahan emulation bitwise.

**Guarded steps.** Each object records `fast_math` when it is constructed
(`BlockOrthogonalizer.guarded`). With fast math on, every compensated step
(`utils.reductions.kahan_add`, re-exported by `eigen.block_ops`) routes three
values through an integer OR with a runtime zero the compiler cannot prove (`opaque`): the new sum, the difference
`update − total` and the correction. Every remaining floating-point operation
then has opaque or multi-use operands, so nothing can be reassociated or
folded. The guard adds latency to every step. To hide it, the 256-term chunk
partials run 8 interleaved Kahan lanes, which are combined by a compensated
sum at the end of the chunk.

**Guarded deflation.** Reassociation also reaches plain subtraction chains.
The fused orthogonalization computes `q = x − Σ_k dots_k u_k` inside the same
loop body as the next pass's dot products; under fast math LLVM reassociated
that chain into `x − (Σ_k dots_k u_k)`, which is legal for it and harmless on
well-conditioned columns, but on a cluster of columns 1e-10 apart the two
orders differ at rounding level in a remainder that is itself 1e-10 of the
column, so the accepted basis moved by 1e-7 relative and the projector gap to
the serial reference went from 5e-11 to 1.1e-6. The twenty-task kernels only
escaped because their loop shape was not reassociated. `_deflate` therefore
passes every partial difference through `opaque` when the guard is on; the
fused and unfused schedules are then bit-for-bit equal under fast math on
the unit inputs as well.

After the guard, every kernel matches the Kahan emulation under both settings
(0 ulp from `fsum` on the `tail` and `tenths` inputs). On the N = 2048
diffusion and tangent fixtures (b = 4, Jacobi, 200 iterations), CPU wall was
1.01× and 0.94× of the unguarded kernels, on a heavily loaded host.
`fast_math=False` builds compile exactly the original single-lane kernels.

`tests/unit/eigen/test_orthogonalization.py` pins this behaviour under
the default fast math.

The shared phase-2 folds outside the eigen package run the same guarded step
(`utils.reductions.kahan_add_as`, with an `f32` form `opaque_f32` for the
Metal/Vulkan `f32` reduction banks): `utils.partials` `_reduce_lane` and
`_reduce_lanes_into`, `utils.energy_block_ti._fold_sum` and
`linear.fgmres._finish_column`, the last three through the one serialized
fold `utils.reductions.kahan_fold_into`. Each owner records `fast_math` at
construction (`_fold_guarded`). The runtime zero comes from a kernel argument
that is never negative (the lane, the column index or the lane count), never
from a loop index, whose range LLVM knows. These folds keep one sequential
chain (no interleaved lanes): under both settings they return the sequential
Kahan emulation bitwise, so fast-math and strict folds of the same bank agree.
Before the guard they returned (nearly) the naive sum under fast math, and
`_reduce_lanes_into` was only partly compensated at P = 128, where LLVM
vectorised the per-lane loops. Fast-math solver trajectories (CG, MINRES,
BiCGSTAB, the GMRES family, L-BFGS, the damage solvers) move at the ulp level
as a result; strict results are bitwise unchanged.
`tests/unit/utils/test_reductions.py` asserts both modes
(values before and after in
`docs/libs/tisolvers/evidence/shared_reductions_fold_baseline.json`) and
the same file pins the `f32` and `f64` steps
under fast math. `utils.signed_reduction.SignedCompensatedReduction` runs the
guarded Neumaier step `utils.reductions.neumaier_add_as` in both of its levels
(the per-group sums and the serialized fold of the group pairs): the sum, the
difference against it, the lost low part and the running correction pass
through `opaque`, the runtime zero coming from the length passed as a kernel
argument. Under fast math it returned 505 for a true sum of 675 before (the
`cancel` input) and 1 for 339 (the `alt` input, where Kahan fails too); it now
returns the two-level Neumaier emulation bitwise in both settings.
The same file runs it under both. The only
consumer, `tifft`'s device energy backend, still refuses `fast_math=True` on
its own; lifting that is an application decision.

NaN and infinity classification uses IEEE bit tests (`utils.reductions.finite`, re-exported by `eigen.block_ops`) and
is independent of this setting. That is the separate L392 fix, and it covers
classification only, not sum accuracy. The linear solvers use the same tests,
in the value's own precision (`finite_as(x, dtype)` and `isnan_as`, with an
`f32` form `finite_f32` for the Metal/Vulkan reduction dtype): `FGMRESSolver`
(every finiteness decision), the `GMRESSolverFusedV2` device back-solve and the
device stopping decision of `LinearSolverBase`. The idioms they replace fail
silently: under fast math LLVM folds `x == x` to true, and Taichi lowers
`x != x` and `x - x != 0` to ordered compares, false for NaN in every mode.
Before the change `FGMRESSolver.solve` with a NaN right-hand side returned
`info=0` under fast math (`info=2` with it off), and the fused back-solve
accepted a NaN or infinite `g` entry in both modes.
`tests/unit/linear/test_fgmres.py` and `tests/unit/linear/test_linear_solver_base.py` run these cases under both
settings.

Thick-restarted Lanczos, application adapters and integration, and
shift-invert are not part of this initial interface.

## Measured results

These figures come from fixed test problems. They show what the code reached
on those problems and are not guarantees for other operators or hardware.

**Backend tasks per iteration.** Counted with Taichi's kernel profiler on the
CPU as the difference between a solve with `maxiter` iterations and a
zero-iteration solve; the counts do not depend on the backend. With b = 4 and
a trial block of c = 12 columns, one iteration runs 103 tasks with the fused
orthogonalization (40 at b = 1, c = 3) and 260 with the per-column
orthogonalization, the CUDA default. The fused schedule uploads no scalar
kernel arguments and uses no f64 atomics.

**Orthogonalization schedules on the A100.** One A100-SXM4-40GB, CUDA,
`fast_math=False`, a stored factored operator (`L`, `D`, `Lᵀ`) of size
N = 12,312, b = 4, c = 12, all iterations active. Nsight GPU kernel durations
per iteration:

| | Per-column schedule | Fused schedule |
|---|---:|---:|
| orthogonalization, per column | ≈ 205 µs | ≈ 500 µs |
| operator | 2.42 ms | 2.36 ms |
| kernel launches per 100 iterations | 29,193 | 11,083 |

The fused path launched 62 % fewer kernels and still took 34 % more GPU time:
launches overlap kernel execution on this stack, so kernel duration, not the
launch count, sets the cost. On the same problem the two schedules gave the
same convergence decisions and iteration counts; the residual and
orthogonality certificates agreed to the 1e-16 level, not bitwise, because
the NVPTX backend contracts multiply-adds into FMAs depending on kernel
shape.

**Orthogonalization schedules on the CPU.** An Apple M-series CPU, 24
threads, Taichi CPU backend, `fast_math=False`, the same operator, b = 4,
median of three warm solves: the orthogonalization took 16.3 ms per iteration
with the fused schedule and 24.7 ms with the per-column schedule. Under
strict math the two schedules return bit-for-bit equal results on the CPU.

**Multigrid preconditioner on a plate stiffness matrix.** Five stiffness
matrices K0 of a clamped plate (43,662 free DOF, 2,313,900 nonzeros each),
Taichi CPU backend, f64, Apple M2 Ultra. A symmetric V-cycle on a
block-preserving smoothed-aggregation hierarchy with six rigid-body modes and
θ = 0.12 gives, on every matrix:

- κ(T K0) = 12.9–15.5, and 41–45 PCG iterations to a relative residual of
  1e-10;
- operator complexity 1.31, 9.9 nominal matvec equivalents per application,
  71 MB, 1.6–2.1 s setup;
- symmetry defect ≤ 2e-19, additivity defect ≤ 5e-15, repeated applications
  bitwise equal.

With the same six modes the default builder reaches κ ≈ 1e4, and with only
the three translations the block-preserving builder reaches κ ≈ 1.6e4.
`build_supernode_vcycle_preconditioner` reproduces the result on the first
matrix (κ = 13.0, 41 iterations). The per-matrix values are in
[`evidence/k0_preconditioner_qualification.json`](evidence/k0_preconditioner_qualification.json).
