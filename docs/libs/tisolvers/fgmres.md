# Flexible GMRES

`FGMRESSolver` is a real, restarted, right-preconditioned linear solver using
`tisolvers.linear.LinearSolverBase`, `LayoutSpec`, `FieldsBuilder`, and the
existing partitioned reduction buffers. It supports scalar, vector, and square
matrix fields on one-, two-, and three-dimensional grids. The operator belongs
to the caller; no constitutive or application imports enter the library.

## Algorithm

For a fixed operator `A` and a cycle starting at `x_s`, set
`r = b - A(x_s)` and `v_0 = r / ||r||`. Each useful Arnoldi step stores
`z_j = M_j(v_j)`, then orthogonalizes `A(z_j)` against `V` with two-pass classical
Gram–Schmidt (CGS2). Preconditioners may vary between iterations; the operator
and its physical state must remain fixed throughout a linear solve.

The Arnoldi relation is `A Z = V H`. Givens rotations solve the small least
squares problem; the update is **`x_candidate = x_s + Z y`**. Updating with `V y`
or applying the newest preconditioner to a combined basis vector is generally
incorrect when the preconditioner varies.

Triangular division preserves pivot signs. Relative pivot and breakdown tests
use the basis dtype epsilon and actual row/column scales, with no dimensional
unit floor. Numerical breakdown alone never certifies convergence.

## Usage and storage

```python
import taichi as ti
from tisolvers.linear import FGMRESSolver, LayoutSpec

ti.init(arch=ti.cpu, default_fp=ti.f64, fast_math=False)
# Use ti.cuda explicitly for a separately authorized CUDA execution.
layout = LayoutSpec(ndim=1, dims=(128,), kind="scalar")
solver = FGMRESSolver(layout, dtype=ti.f64, restart=20)
b = ti.field(dtype=ti.f64, shape=layout.dims)
x = ti.field(dtype=ti.f64, shape=layout.dims)

@ti.kernel
def identity(out: ti.template(), inp: ti.template()):
    for I in ti.grouped(out):
        out[I] = inp[I]

solver.set_operator(identity)
b.fill(1.0)
x.fill(0.0)
info, iterations, residual = solver.solve(b, x, maxiter=20)
assert info == 0
assert residual <= 1e-8 * (128 ** 0.5)
```

Library defaults are `restart=20`, `reduction_mode="kahan"`, `dtype=ti.f64`,
`host_stop_check=True`. `max_restart` is an allocation capacity, defaulting to
`restart`, with no fixed upper bound (a `restart` above 40 warns about the
quadratic orthogonalization cost); the restart-escalation hooks (`escalate_restart`,
`reset_effective_restart`) adjust the effective cycle length, and
`NewtonKrylov` and `ArcLengthSolver` drive them on inner stagnation (see
"Newton-Krylov restart escalation" in `document.md` and `arc_length.md`). `host_stop_check` is a constructor argument (not a
per-`solve()` one) that controls whether `solve()` reads the device "still
active" flag between restart blocks and stops launching further blocks once
it clears — see "Device residency and callbacks" below. An attached
preconditioner is used when `solve(precond=None)` is called. Use
`set_preconditioner(None)` to clear it explicitly.

`V` and `Z` have basis-leading dense storage, retaining the ordinary layout's
scalar/vector/matrix entry type. Large restart dimensions are not represented
as per-voxel `ti.Vector` values. Their combined storage is
`(2 * max_restart + 1) * layout.total_dof() * sizeof(dtype)` bytes, excluding
work fields and small-system buffers. For a 96-cubed mat3 f64 problem and
restart 20, the bases alone occupy approximately 2.43 GiB. Through
`tisolvers.nonlinear.NewtonKrylov(method="fgmres")` the allocation capacity is
`krylov_restart_max`, not the bare-solver `restart` default: NewtonKrylov's own
default `krylov_restart=30`, with no explicit `krylov_restart_max`, resolves
the ceiling to `max(krylov_restart, min(60, krylov_maxiter))` — 60 given the
`krylov_maxiter=100` default — so the bases there are `(2*60 + 1) = 121`
vectors, not 20.

## Certification and failure

At entry the solver fixes

```text
reference = max(norm(b - A(x_initial)), norm(b))
threshold = max(atol, rtol * reference)
```

Only a finite, fresh **unpreconditioned** residual can authorize success. It is
checked at restart boundaries, including the final partial block. The Givens
estimate does not accept a solution; it only ends the basis: once it meets the
threshold, the remaining slots of the block do no work. Further basis vectors
would be normalized rounding errors, and on a singular consistent system they
lie in the null space, where no residual shows them. A finite candidate that
does not pass becomes the next restart point. An invalid candidate or failed
triangular solve preserves the last verified solution and its matching norm.
The return tuple is `(info, useful_iterations, final_true_residual)`; normal
status codes are zero for convergence, one for iteration exhaustion, and two
for numerical failure. A NaN or infinite `rtol` or `atol` also returns two, with
`x` unchanged and the initial true residual, as `GMRESSolver` does; a negative
tolerance raises `ValueError`. A missing operator follows the existing library error
convention. See `last_solve_diagnostics` for the detailed stop reason and work.

`last_solve_diagnostics` is the exact terminal export: `info`, `iterations`,
`arnoldi_operator_applications`, `true_residual_verification_applications`,
`initial_true_residual`, `final_true_residual`, `acceptance_threshold`,
`scheduled_operator_calls`, `useful_operator_calls`, `restart_blocks`, and
`host_stop_check` (the constructor setting the solve ran with).
`true_residual_verification_applications` is
`useful_operator_calls - arnoldi_operator_applications`: the initial true
residual (one operator call) plus one verification per restart block whose
candidate was actually built — a frozen or failed block contributes none.

`tisolvers.nonlinear.NewtonKrylov` folds a subset of these into its per-Newton-step
`linear_work` record. Across every stagnation-recovery retry of one Newton
step it sums `arnoldi_operator_applications` and
`true_residual_verification_applications` — spelled exactly as `GMRESSolver`
spells them, alongside three GMRES-only counters FGMRES's export does not
carry (`estimated_pass_true_fail_events`, `residual_replacement_restarts`,
`singular_pivot_rejections`), which stay zero for an FGMRES inner solve — and
overwrites `final_true_residual` / `acceptance_threshold` with the latest
retry's values. `initial_true_residual` is exported but not folded into
`linear_work`. NewtonKrylov adds its own `restart_escalations` and
`effective_restart` keys to the same record.

## Device residency and callbacks

Within a restart block Python launches a fixed schedule of Arnoldi slots and
reads no device value; device flags alone control useful work, acceptance,
and failure. Between blocks, with the default `host_stop_check=True`, Python
reads one `i32` flag (`state[0]`, cleared on certified convergence and on
numerical failure) and stops launching further blocks once it reads clear —
`maxiter` is then an upper bound on the launched work, not a fixed cost.
`host_stop_check=False` removes that read entirely: Python launches the full
`maxiter` schedule regardless of device state, and the compact terminal
diagnostics export is the only device-to-host transfer of the whole solve.
Therefore launches can continue after device convergence, within the current
block by default and through the whole schedule when `host_stop_check=False`.
With an unmasked external FFT callback, even numerical work can continue for
that remainder. This cost must be measured; it is not a promised speedup.

`set_operator(apply_A, masked_apply=apply_A_masked)` optionally registers an
`(out, input, active)` callback whose `active` argument is a zero-dimensional
`ti.i32` field. Calling `set_operator` again without `masked_apply` clears the
previous masked callback. Preconditioners can override
`apply_masked(z, r, active)`. A kernel should read this flag inside its
parallel loop; Python must not inspect it.

Legacy callbacks remain usable with sanitized zero input during inactive
slots. They must be safe on zero input and have no persistent iteration-state
side effects. Stateful flexible preconditioners must honor the active flag.
The solver never assumes that setting an input to zero suppresses side effects.
Host setup and lazy preconditioner assembly must finish before the solve.

No host transfer guarantee can be made for an arbitrary user callback. Qualify
the complete callback chain, including an inner preconditioner solver. Required
FFT stream-ordering synchronization is different from copying numerical values
to the host and must not be removed without equivalent ordering.

## Fused execution

The CGS2 field passes are designed together:

1. Block projection products and initial operator-vector norm.
2. Device fold of the first projection.
3. First subtraction **and second projection products** in one traversal.
4. Device fold and accumulation of the second projection.
5. Second subtraction **and norm/finite checks** in one traversal.
6. Device norm fold, breakdown decision, and small QR work.
7. Normalization and next-basis storage.

Candidate accumulation includes finite checks; true-residual formation includes
norm accumulation. Required reduction dependencies retain global ordering.
A single decorated kernel can lower to several offloaded tasks: profile actual
launches, not just Python function calls.

For f32 fields, each updated vector is explicitly rounded to its stored dtype
before a fused dot or norm consumes it. Coefficients and reductions retain
`resolve_reduce_dtype` precision (f64 on CPU/CUDA; field dtype on Metal/Vulkan).
Nonfinite flags are explicit because max reductions alone can hide NaNs.

## Application selection and boundaries

- **tifft:** opt in with `solver.mechanical.linear_solver: fgmres` for the
  strain-Galerkin route. The displacement-JFFT CG restriction remains.
- **tifem:** opt in with `solver.mechanical.linear_solver: fgmres`; existing
  `nk_krylov_restart` values, including the default 30, are preserved. The
  multigrid preconditioner is permitted with FGMRES.
- **tipf:** select `solver.imex.linear: fgmres` — the IMEX route builds
  `FGMRESSolver` directly with the library's `restart=20` default — or
  `solver.implicit.krylov: fgmres`, which goes through
  `tisolvers.nonlinear.NewtonKrylov` and therefore gets NewtonKrylov's own
  `krylov_restart=30` default with a `krylov_restart_max` escalation ceiling
  of 60.

Existing solver defaults and PDAS choices are unchanged. Newton forcing and
line-search policy do not change. The FGMRES finite-difference JVP keeps
its direction norm and perturbation scale on device; the outer Newton
controller remains independently host-controlled.

## Qualification

Correctness checks include a non-proportional varying preconditioner, signed
pivots, independent true residuals, failure rollback, repeated solves, all
layout kinds, f32 rounding, and masked state preservation. The no-readback
contract needs runtime instrumentation as well as `tools/hd_scan.py`, whose
static analysis cannot prove transitive callback behavior.

Measure setup/JIT separately from warmed wall time, useful Arnoldi work,
verification work, masked/unavoidable callback work, workspace bytes, and
actual offloaded tasks. CPU qualification does not establish CUDA performance.

On a 64-dof 1-D finite-difference-Jacobian Newton probe (CPU, restart 30,
`krylov_maxiter=100`, `tol=1e-9`), the inner linear solve's residual-evaluation
count was 184 for GMRES, 612 for FGMRES with the default per-block host stop,
and 1926 for FGMRES with the fixed full schedule (`host_stop_check=False`).
The gap between 612 and 184 is block-granular certification: FGMRES only
certifies convergence at restart-block boundaries, so when GMRES would have
stopped at iteration 10 inside a block, FGMRES pays for the rest of that
30-slot block before its next certification point; a smaller restart tightens
this gap. These counts are from before the estimate ended the basis; a masked
operator now does no work in the rest of the block, an unmasked one is still
called there. The GMRES count was measured with two residual evaluations per
product; a product costs one.
