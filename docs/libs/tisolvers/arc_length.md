# Arc-length (Riks / Crisfield) path following

`tisolvers.nonlinear.ArcLengthSolver` traces the equilibrium path of a
one-parameter family of nonlinear systems `R(u, λ) = 0` through limit points
(snap-through, where `λ` reverses) and snap-backs (where the controlled
displacement reverses). Load control fails at the first, displacement control
at the second; the arc-length constraint fixes the step length along the path
instead and passes both.

The solver is physics-agnostic (`INV-DG-1`): it sees the residual and its two
derivative actions through callbacks and never imports a constitutive law or
an application. Applications consume it rather than carrying a continuation
loop of their own (`INV-IMP-4`).

## Problem statement, units, norms

| symbol | meaning | units |
|---|---|---|
| `u` | primary unknown, a Taichi field of the solver's `NonlinLayout` (scalar / vector / matrix elements on a 1-, 2- or 3-D grid) | the caller's (displacement, strain, ...) |
| `λ` | load factor, a 0-D device field `solver.lam` that residual kernels read as `lam[None]` | dimensionless |
| `R(u, λ)` | residual, written by the caller's kernel into the residual field | the caller's (force, stress, ...) |
| `ψ` | Crisfield scaling of `dλ` inside the constraint | `|u| / λ` |
| `ds` | arc length | `|u|` |

Every norm is the Euclidean norm over all layout elements (Frobenius inner
product for vector / matrix elements) through the two-phase Kahan reduction of
`NonlinearBase`. `tol` is absolute on `|R|`; `tol_constraint` is relative to
`ds²`.

Proportional loading is `R = F_int(u) − λ P` with `∂R/∂λ = −P`. Displacement
control is `R = F_int(u_free, λ d_pres)` with `λ` the controlled amplitude and
`∂R/∂λ = K_fp d_pres`.

## Algorithm

One step from a converged state `(u_n, λ_n)` with the Crisfield constraint on
the step increments `Δu = u − u_n`, `Δλ = λ − λ_n`:

```
g(Δu, Δλ) = |Δu|² + ψ² Δλ² − ds² = 0
```

**Predictor.** `predictor="tangent"` (default) solves one tangent system
`K b = −∂R/∂λ` and steps along `(b, 1)`:
`Δλ = s · ds / sqrt(|b|² + ψ²)`, `Δu = Δλ b`. The sign `s` follows the previous
converged increment, `s = sign(Δu_prev · b + ψ² Δλ_prev)`, so the path is never
retraced; the first step takes the caller's `direction`. `predictor="secant"`
rescales the previous converged increment to `ds` without a tangent solve; its
first step is still the tangent one.

**Corrector.** Newton on the bordered system

```
[ K        ∂R/∂λ ] [ δu ]   [ −R ]
[ ∂g/∂u    ∂g/∂λ ] [ δλ ] = [ −g ]
```

by the **two-solve (Batoz–Dhatt / Keller bordering) split**: on the same frozen
tangent the matrix-free Krylov solver computes `a = −K⁻¹ R` and
`b = −K⁻¹ ∂R/∂λ`; the bordered row becomes one scalar equation for `δλ`, and
`δu = a + δλ b`. `K` is never assembled; it acts through the Jacobian-vector
callback (or a forward finite difference of the residual). Two closures of the
scalar row are offered:

- `corrector="linearized"` (default): the consistently linearised constraint
  `2 Δu · (a + δλ b) + 2 ψ² Δλ δλ = −g` (Riks–Wempner / Ramm form), so the
  corrector is a true Newton iteration on the augmented system (quadratic
  convergence).
- `corrector="spherical"`: Crisfield's exact quadratic root with the angle
  criterion (the root whose updated increment makes the smaller angle with the
  current one); a negative discriminant falls back to the linearised row for
  that iteration and is counted in `spherical_fallbacks`.

Convergence: `|R| ≤ tol` and `|g| ≤ tol_constraint · ds²`.

**Step control.** The next arc length is chosen by a *step controller*
(`step_control=`), a small seam that works from the step record (host values
of the single per-iteration block read) and the current `ds` only:

| hook | when | default |
|---|---|---|
| `next_ds(record, ds) -> float` | after an accepted step; the driver clamps the answer to `[ds_min, ds_max]` | required |
| `cutback_ds(record, ds) -> float` | after a failed or rejected attempt | `ds · ds_shrink` |
| `reject(record) -> bool \| str` | on an otherwise converged attempt, before it is committed; truthy refuses it (a string is kept as the reason) and triggers a cut-back exactly like a corrector failure | never |

Two controllers are built in:

- `"iterations"` (default, `IterationCountController(target_corrector_iters,
  ds_growth, ds_shrink)`): `ds ← ds · ds_growth` when the step converged in
  fewer than `target_corrector_iters` iterations, unchanged otherwise.
- `"ratio"` (`IterationRatioController(target_corrector_iters, exponent=0.5,
  shrink_floor=0.5, growth_cap=2.0, ds_shrink)`): the Ramm / Crisfield
  iteration-ratio rule `ds ← ds · clip((n_target / n_used)^exponent,
  shrink_floor, growth_cap)` with `n_used = max(corrector_iters, 1)`; it also
  shrinks after a hard but converged step. The string form takes
  `target_corrector_iters` / `ds_shrink` from the solver with the default
  exponent, floor and cap; construct the object to set those.

A user controller is any object with `next_ds` (the other two hooks are
optional), or a plain callable `(record, ds) -> float`. The `reject` hook is
where an application criterion lives, for example a bound on the energy
increment per step or on the angle between consecutive increments, waived
below a minimum arc length. The record carries `ds`, `lam`, `dlam`, `u_norm`,
`du_norm`, `monitor` (if set), `turn_cos` (cosine of the angle between the
current and the previous converged increment in the `(Δu, ψ Δλ)` metric;
`None` on the first step), `corrector_iters` and `cutbacks`:

```python
class TurnBound:
    """Refuse a step whose increment turns by more than theta_max, unless ds is already small."""

    def __init__(self, theta_max, ds_waive):
        self.cos_min, self.ds_waive = math.cos(theta_max), ds_waive

    def next_ds(self, record, ds):
        return ds * 1.5

    def reject(self, record):
        tc = record["turn_cos"]
        return tc is not None and tc < self.cos_min and record["ds"] > self.ds_waive

solver = ArcLengthSolver(layout, step_control=TurnBound(0.2, ds_waive=1e-3))
```

A controller must not touch device fields: one that performs its own
device-to-host read breaks the transfer budget below. Its return values are
validated (`next_ds` finite and positive, `cutback_ds` strictly smaller than
`ds`), as are the constructor arguments of the built-in controllers.

A corrector that exceeds `max_corrector_iters`, meets a non-finite scalar or a
vanishing bordered pivot, or is refused by `reject`, restores the start state
and retries with the cut-back arc length, at most `max_cutbacks` times per step
and never below `ds_min`; exhausting either ends the solve with
`status="failed"` and the reason (`corrector_failed:<why>`,
`step_rejected:<reason>`, `ds_below_min`). The defaults are generic:
`ds_min = ds0 · ds_shrink^max_cutbacks` is the arc length the full cut-back
budget reaches from `ds0`, and `ds_max = 4 ds0` lets easy steps grow by at
most a factor of four over the caller's initial choice, keeping the chord
within the resolution `ds0` was chosen for. A study with its own policy sets
`ds_min` / `ds_max` and its own controller; nothing study-specific lives in
the library defaults.

**Limit points and turning points.** Because `b = −K⁻¹ ∂R/∂λ` reverses through
a fold of `K`, a sign reversal of the tangent predictor's `Δλ` between
consecutive steps is a sign change of `det K` along the path; the first
accepted state past the fold is reported in `limit_points` (the fold is
bracketed by it and the previous state). Independently, a sign reversal of the
converged `Δλ` is reported as a `"load"` turning point and, if a device
`monitor` of the state is registered (for example the controlled displacement),
a sign reversal of its increment as a `"displacement"` turning point
(snap-back).

**Linear solver.** `method="gmres"` (default), `"fgmres"` or `"bicgstab"` for
the nonsymmetric, indefinite tangents met past a limit point; `"cg"` only while
`K` is symmetric positive definite. The Krylov targets default to the library
tolerance policy, `rtol = 1e-10` for `f64` and `1e-5` for `f32`, with
`atol = 0` (no dimensional floor). A finite-difference Jacobian is only
accurate to about `finite_diff_epsilon` and is not exactly linear in `v`, so
with the FD fallback set `krylov_rtol` no tighter than that (`1e-6` in the
tests).

## Host ↔ device traffic

Every vector operation, inner product, the bordered scalars (`δλ`, `g`, the
pivot), the finite-difference scalings, the convergence flags and the per-step
diagnostics are computed on device into a 16-slot scalar block
`solver.sc`. The layer performs **one** device-to-host transfer per corrector
iteration — a single read of that block, which is the accept / continue /
cut-back decision Python control flow cannot avoid and the same budget
`NewtonKrylov` spends on its `||F||` check. The per-step history is filled
from that same read. Scalar inputs (`ds`, tolerances, `ψ`, `lam0`) travel as
kernel arguments. The inner Krylov solver keeps its own per-iteration
true-residual check; that is its contract, not this layer's.
`solver.host_transfers` and each record's `host_transfers` expose the count;
`tests/unit/nonlinear/test_arc_length.py::TestHostTransfers` pins it to
`corrector_iters + 1` per attempt, independent of problem size and Krylov work,
and the same with the `"ratio"` controller and with a user controller whose
`reject` hook fires (a refused attempt costs its own `corrector_iters + 1`,
the hook adds nothing).

The `history=` option of `solve` (`"summary"` default, `"full"`, `"none"`)
selects how much of each step record is *kept*; it changes no host ↔ device
traffic, because every record is filled from the same single read per
corrector iteration. The option only changes host memory. Step controllers,
`accept_callback` and `stop_callback` always receive the full record.

## API

```python
import taichi as ti
from tisolvers.nonlinear import ArcLengthSolver, NonlinLayout

layout = NonlinLayout(ndim=1, dims=(1,), kind="scalar")
solver = ArcLengthSolver(layout, method="gmres", psi=1.0)
u = solver.build_field("u")
R = solver.build_field("R")
solver.place_fields(u, R)
solver.finalize()
lam = solver.lam

@ti.kernel
def residual():            # R(u, lam) = 3u - u^3 - lam
    for i in u:
        R[i] = 3.0 * u[i] - u[i] ** 3 - lam[None]

@ti.kernel
def jvp(out: ti.template(), v: ti.template()):
    for i in u:
        out[i] = (3.0 - 3.0 * u[i] ** 2) * v[i]

@ti.kernel
def dR_dlam(out: ti.template()):
    for i in out:
        out[i] = -1.0

@ti.kernel
def monitor(out: ti.template()):
    out[None] = u[0]

solver.set_residual(residual)
solver.set_jacobian_vector_product(jvp)   # omit -> forward difference
solver.set_load_derivative(dR_dlam)       # omit -> forward difference in lam
solver.set_monitor(monitor)               # optional, enables snap-back reports
u.fill(0.0)
result = solver.solve(u, R, lam0=0.0, ds0=0.05, max_steps=200, lam_min=-1.0)
```

Wiring:

| method | signature | role |
|---|---|---|
| `set_residual` | `() -> None` | writes `R(u, λ)` at the current `u`, `lam[None]` |
| `set_jacobian_vector_product` | `(out, v) -> None` | `out = (∂R/∂u) v`; `None` restores the FD path |
| `set_load_derivative` | `(out) -> None` | `out = ∂R/∂λ`; `None` restores the FD path |
| `set_tangent_assembler` | `() -> None` | run once per corrector iteration before the two solves |
| `set_monitor` | `(out) -> None` | writes a scalar of the state into `out[None]` (device) |

Constructor knobs for step control: `step_control` (`"iterations"`, `"ratio"`,
a controller object or a callable), `target_corrector_iters`, `ds_growth`,
`ds_shrink`, `max_cutbacks`; the resolved controller is `solver.step_control`.
`IterationCountController`, `IterationRatioController` and the
`StepController` protocol are exported from `tisolvers.nonlinear`.

`solve(x, F, *, lam0, ds0, max_steps, tol, tol_constraint, lam_min, lam_max,
ds_min, ds_max, direction, accept_callback, stop_callback, history, verbose)`
returns:

| key | content |
|---|---|
| `status`, `reason` | `max_steps`, `lambda_bound`, `stopped` or `failed`, with the text reason (`corrector_failed:<why>`, `step_rejected:<reason>`, `ds_below_min`) |
| `n_steps`, `lam`, `ds` | accepted steps, final load factor, last arc length |
| `lam_history`, `u_norm_history`, `monitor_history` | per accepted step, kept in every `history` mode |
| `limit_points` | `[(step, λ)]` from the tangent-sign (det K) reversal |
| `turning_points` | `[{"step", "lam", "kind"}]`, `kind` in `load` / `displacement` |
| `history` | per-step records as selected by `history=` (below) |
| totals | `total_corrector_iters`, `total_krylov_iters`, `total_cutbacks`, `residual_evaluations`, `jvp_calls`, `load_derivative_calls`, `host_transfers`, identical in every mode |

| `history=` | record content |
|---|---|
| `"summary"` (default) | `step`, `accepted`, `lam`, `u_norm`, `ds`, `dlam`, `corrector_iters`, `cutbacks`, `limit_point`, `turning`, `host_transfers`; a failed step adds `failure` |
| `"full"` | the summary keys plus `du_norm`, `monitor`, `turn_cos`, `residual_norm`, `constraint_residual`, `corrector_residuals` (per corrector iteration), `krylov_iters`, `krylov_failures`, `tangent_sign`, `spherical_fallbacks`, `last_failure`, `dlam_pred` |
| `"none"` | no records (`history == []`); the scalar histories, limit / turning points and totals are kept |

`accept_callback(record)` runs after each accepted step with the full record
(the place to commit history variables); `stop_callback(record) -> bool` ends
the solve with `status="stopped"`. Stepping manually is possible through
`step(x, F, ds, ...)`, which always returns the full record and applies the
controller's `reject` / `cutback_ds` but not its `next_ds`.

## Relation to `BorderedReducedSchurNewton`

`tisolvers.nonlinear.reduced_schur.BorderedReducedSchurNewton` is also a
bordered continuation, but a specialised one: the load factor is freed on the
*reduced damage block* of a Schur-complement Newton and the scalar constraint is
the caller's (fracture-energy control). `ArcLengthSolver` is the general
path-following solver on the full unknown with Crisfield's arc-length
constraint, adaptive step control and limit-point reporting. The two share the
Keller-bordering idea and the matrix-free Krylov seam.

## Verification

`libs/tisolvers/tests/unit/nonlinear/test_arc_length.py`:

- the dimensionless shallow von Mises truss cubic `λ = 3u − u³`: the path lies
  on the curve to `rtol = 1e-10`, the limit point `(1, 2)` is detected from the
  tangent sign and bracketed by one chord, both correctors agree;
- the unit circle `u₁² + λ² = 1` coupled to `u₂ = u₁ λ` (nonsymmetric
  Jacobian): a full revolution through two load turns and two snap-backs with
  GMRES and BiCGSTAB, the secant predictor, and the fully matrix-free
  finite-difference path;
- the linear problem `K u = λ P`: constant `Δλ` increments and the exact
  linear solution to `rtol = 1e-10`, with the cylindrical (`ψ = 0`) variant;
- the `f64` / `f32` tolerance policy defaults, the converged residual bounds;
- step growth and cap, cut-back then recovery, failure with state restoration,
  `λ` bounds, direction, `stop_callback`, record keys, constructor and
  controller validation;
- the step controllers: `"iterations"` through the legacy knobs, the string
  and the object (identical `ds` sequences), `"ratio"` on the snap-through
  and on the circle against the closed-form rule, a plain callable, a user
  controller whose `reject` hook cuts back with its own factor and one that
  exhausts the cut-backs and restores the state, a rotation bound on
  `turn_cos`, and rejection of bad controller return values;
- the `history` modes: key sets per mode, identical totals and scalar
  histories across modes, the full record reaching the callbacks, and the
  failed-step record per mode;
- the host-transfer budget (one block read per corrector iteration), held
  also by the ratio controller and by a user controller whose reject hook
  fires.
