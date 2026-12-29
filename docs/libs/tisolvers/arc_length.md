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
vanishing bordered pivot, or is refused by an acceptance guard (below) or by
`reject`, restores the start state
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

**Acceptance guards.** A corrector can meet both tests (`|R| ≤ tol`, `|g| ≤
tol_constraint`) on another solution branch. The constraint fixes only one
combination of `Δu` and `Δλ`; under the linear constraint with a small `c_lam`
the load term can absorb a large backward move of the measure, so a step of
arc length `ds` lands arbitrarily far from the path. Three guards refuse such a
step; a refused step is cut back like a failed corrector, and its record names
the guard. Step growth and residual growth are on by default; measure reversal
is off by default (it was on, at 20, before): its margin over accepted steps
was only a factor of 6 (3.35 against 20) and it refuses steps that are
equilibrated, while the jump it was set for is also refused by step growth.
Each is a constructor option; a number enables it, `None` disables it.

| option (default) | refuses | record value | failure name |
|---|---|---|---|
| `max_step_growth` (`1e2`) | a converged attempt whose `\|Δu\| / ds` exceeds that many times the previous accepted step's | `step_growth` | `rejected:step_growth` |
| `max_measure_reversal` (`None`: off) | linear constraint with a field `c`: a converged attempt whose `c·Δu` runs against `ds` by more than that many arc lengths, `−c·Δu / ds` | `measure_reversal` | `rejected:measure_reversal` |
| `max_residual_growth` (`1e3`) | a corrector iterate whose `\|R\|` exceeds that many times `max(\|R₀\|, tol)`, `R₀` at the predictor | `residual_growth` (largest ratio of the attempt) | `residual_growth` |

`Δλ` is left out of the step growth: it passes through zero at every limit
point of the load, where a ratio that includes it is unbounded. The step growth
is compared only with a previous step taken under the same constraint, `c_lam`
and `ψ` (`None` in the record otherwise: the first step, the step after
`set_linear_constraint` or a change of `psi`). Under the spherical constraint it
is about 1 by construction. The guards are host arithmetic on the scalar block
the corrector already reads (`|R|²`, `g`, `Δλ`, `|Δu|²`) and on the step's host
parameters (`ds`, `c_lam`, `tol`) and the previous step's `ds` and `|Δu|`: no
kernel launch and no device-to-host read are added. With guards that do not
fire, every record and state is bit for bit what it was without them; a guard
that refuses an attempt which would have failed anyway changes only that
attempt's failure name and work counts.

The limits sit between the ratios of every accepted step in the repository's
arc-length tests and the jump of demo 29 (step 93, where the corrector
converged in 23 iterations on a stress-free state, the whole beam moved 8 mm
through the loading nose, at `λ = 1.76`; measured with the guards off):

| ratio | accepted steps, tests | accepted steps, demo 29 steps 0–92 | demo 29 step 93 |
|---|---|---|---|
| step growth | ≤ 1.91 | ≤ 1.53 | 4.9e4 |
| measure reversal | ≤ 3.35 (a test with `c_lam < 0`; else ≤ 8.4e-4) | ≤ −0.14 (never backward) | 98.6 |
| residual growth | ≤ 1.17 | ≤ 1.0 | 7.6e5 |

The tests column covers 1 677 accepted steps (1 570 with a step-growth
reference, 228 under a linear constraint with `c`) of the ten test files that
run the solver, including the snap-backs; no guard fires in them, and their
31 failed attempts fail as before. Demo 29's steps 0–92 keep their states bit
for bit; in its step 16 two diverging attempts (residual growth 5e5 and 2e9
by iteration 25) now stop after 2 and 7 iterations. With the guards the demo
refuses the jump, then stops at `λ = 0.264339` with `ds_below_min`; every
refusal there is by step growth (ratios 280 and 377; the measure reversal of
every converged attempt is negative), so the default without measure reversal
gives the same run.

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

**Krylov restart.** For `"gmres"` and `"fgmres"` the solver builds its inner
solver with cycle `krylov_restart` (default 30, no upper bound) and basis
capacity `krylov_restart_max` (default: equal to `krylov_restart`, so no
escalation). The basis holds `krylov_restart_max + 1` vectors of the unknown
field's size; FGMRES also keeps `krylov_restart_max` preconditioned vectors.
Past a limit point the tangent is indefinite and a short cycle can stagnate,
so with capacity to spare a tangent solve that ends `info == 1` (iteration
cap) is re-solved from zero with the cycle doubled (capped at the capacity)
until it converges or the capacity is reached. This uses the same
`escalate_restart()` hooks as `NewtonKrylov` (see "Newton-Krylov restart
escalation" in `document.md`), but the arc-length layer retries the same
solve at once instead of waiting for a line search. All attempts' iterations
count in `krylov_iters`. A solve still unconverged at the capacity counts in
`krylov_failures` as before (and fails the attempt under
`reject_inner_failures`). The wider cycle is kept for the rest of the run and
reset by `solve()`. `krylov_restart_max` is refused with `"bicgstab"`,
`"cg"` or a supplied `linear_solver`. The run result reports
`restart_escalations` and `effective_restart`.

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
| `set_linear_constraint` | `(c, c_lam=0.0)` | `c·Δu + c_lam Δλ = ds`; `(None, 0.0)` restores the spherical constraint |
| `set_trial_constraint` | `(provider, *, previous_measure, admissible, units)` | `M(u, λ) = ds` from a provider (above) |
| `secant_state` | `(x)` context manager | the continuing-secant prediction between steps; base restored on exit |

Constructor knobs for step control: `step_control` (`"iterations"`, `"ratio"`,
a controller object or a callable), `target_corrector_iters`, `ds_growth`,
`ds_shrink`, `max_cutbacks`; the resolved controller is `solver.step_control`.
Acceptance guards: `max_step_growth`, `max_measure_reversal`,
`max_residual_growth` (keyword-only; `None` disables; measure reversal is off by
default).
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
| totals | `total_corrector_iters`, `total_krylov_iters`, `total_cutbacks`, `residual_evaluations`, `jvp_calls`, `load_derivative_calls`, `host_transfers`, `restart_escalations`, `effective_restart`, identical in every mode |

| `history=` | record content |
|---|---|
| `"summary"` (default) | `step`, `accepted`, `lam`, `u_norm`, `ds`, `dlam`, `corrector_iters`, `cutbacks`, `limit_point`, `turning`, `host_transfers`; a failed step adds `failure` |
| `"full"` | the summary keys plus `du_norm`, `monitor`, `turn_cos`, `residual_norm`, `constraint_residual`, `corrector_residuals` (per corrector iteration), `krylov_iters`, `krylov_failures`, `tangent_sign`, `spherical_fallbacks`, `last_failure`, `dlam_pred`, and the guard ratios `step_growth`, `measure_reversal`, `residual_growth` |
| `"none"` | no records (`history == []`); the scalar histories, limit / turning points and totals are kept |

One step or solve runs at a time: `step()` and `solve()` called from a
callback of a running `step()` or `solve()` of the same solver (residual,
tangent, provider, controller hooks, transaction, accept / stop callbacks)
raise `RuntimeError` before touching any field, counter or history, so the
running step's rollback still returns to its own base.

`accept_callback(record)` runs after each accepted step with the full record
(the place to commit history variables); `stop_callback(record) -> bool` ends
the solve with `status="stopped"`. Stepping manually is possible through
`step(x, F, ds, ...)`, which always returns the full record and applies the
controller's `reject` / `cutback_ds` but not its `next_ds`.

## Trial constraint (provider)

`set_trial_constraint(provider, *, previous_measure=None, admissible=None,
units=None)` replaces the constraint by `M(u, λ) = ds`, where `M` is a
measure of the trial state relative to the last accepted (committed) state:
for example the energy a cohesive interface dissipates in the step. The
provider is a zero-arg callable evaluated at every corrector iterate, right
after the residual of that iterate, returning `(M, grad, dM_dlam)`: `M` and
`∂M/∂λ` as host numbers or 0-d fields of the reduction dtype (a field stays on
the device and adds no host read), and `grad = ∂M/∂u` as a field of the
solver's layout (prescribed entries are the provider's to fold). The
corrector solves the bordered row

$$
\nabla M\cdot(a+\delta\lambda\, b) + M_{,\lambda}\,\delta\lambda = ds - M,
\qquad a=-K^{-1}R,\; b=-K^{-1}\partial R/\partial\lambda,
$$

on the two-solve split of the iterate's tangent (one factorisation per
tangent with a direct inner solver), and converges on the **actual** `M`:
`|M − ds| ≤ tol_constraint |ds|` and `|R| ≤ tol`. An inexact gradient costs
iterations, not accuracy (the row converges linearly with factor
`1 − ∇M_true/∇M_given`). The pivot floor is relative to
`|∇M| |b| + |M_,λ|`.

Prediction is always the continuing secant: the last accepted increment
scaled by `ds / M_prev`, `M_prev` the measure the previous step reached under
the same provider, or `previous_measure` on the first step after a switch
(when it is `None`: scale 1 on the step's first attempt and `ds / ds_first`
on its cut-back retries, so a cut-back shrinks the prediction). At the accepted base a dissipation has a zero
gradient (frozen damage at the tie), so there is no tangent predictor; a step
under a trial constraint with no accepted increment before it fails at once
with `predictor_failed:trial_needs_secant`, untouched. `ds`, `ds_min`,
`ds_max` and the controller's arc lengths are in the provider's units; the
built-in controllers are ratio rules, so they carry over.

`with solver.secant_state(x):` puts the continuing-secant prediction into the
state between steps (`x += Δu_prev`, `λ += Δλ_prev`) and restores the base
bit for bit on exit, so a caller can ask a provider what the next step would
dissipate before it switches (anything derived from `λ`, such as prescribed
displacements, is the caller's to re-apply inside and after). It raises
inside a step and before the first accepted increment. It does not nest (a nested
probe raises: both would share the backup of the base), `step()` and `solve()`
raise inside it, and the base is restored also when the body raises.

The constraint changes only between steps: `set_trial_constraint`, and
`set_linear_constraint` while a trial constraint is set, raise inside
`step()` (the state is restored as for any exception). `set_linear_constraint`
leaves the trial constraint; `constraint_kind` is `"spherical"`, `"linear"`,
`"load"` or `"trial"`. A failed or refused trial step leaves the state and the
committed history at the base, so the caller can switch back and take a fresh
step from the same base.

Guards under a trial constraint: step growth compares `|Δu| / ds` with the
previous step taken under the same provider and `units` (none on the first
step after a switch; under `set_linear_constraint` re-set every step it never
compares, which is why a constraint whose weights change every step belongs
here); the measure reversal does not apply (`measure_reversal` is `None`:
`∇M·Δu` of a rotating gradient measures nothing finite, and the constraint
itself is the actual `M`); residual growth is unchanged; the provider's
optional `admissible(record)` runs after them on every converged attempt and
refuses it with the reason it returns (`rejected:<reason>`, cut back). The
accepted record carries `constraint_measure` (the `M` reached). tisolvers adds
nothing physics-specific: what is admissible (a positive load factor, a nose
still in contact) is the application's callback.

The unit problem (`tests/unit/nonlinear/test_arc_length_trial_constraint.py`)
is a unit-area bilinear interface (`K = 100`, `σ = 1`, `G = 0.5`) behind a
four-spring bar of total stiffness `k_b = 0.5`, below the softening slope
1.01, so the path snaps back from `λ = 2.01` to `λ = 1`. Indirect control on
the opening hands over to dissipation control once an accepted step
dissipates 5 % of its external work and the continuing secant predicts
dissipation (step 5, `ΔD/ΔW = 0.50`); 26 energy steps follow the snap-back
(`λ` 1.991 → 1.000) on the analytic path to 5e-14, each dissipating its
arc length; near full separation the target exceeds the remaining toughness,
the step exhausts its cut-backs and the path returns to indirect control from
the same base, ending at `D = G` to 1e-12. GMRES and the direct inner solver
give the same path (one factorisation per tangent assembly).

## Corrector line search

`ArcLengthSolver(line_search=CorrectorLineSearch(...))` globalises the bordered
corrector; `None` (the default) takes every full Newton step as before. The
search knows nothing of the physics: it sees the residual, the constraint
residual and their tolerances.

**Merit.** For the bordered unknown `z = (u, λ)` and `F(z) = (R, g)`,

    m(z) = sqrt( (|R| / tol)^2 + (g / g_tol)^2 ),   φ = m² / 2,

with `g_tol = tol_constraint · ds²` (spherical) or `tol_constraint · |ds|`
(linear, load and trial constraints): each component over its own convergence
tolerance, so both are dimensionless and `m ≲ 1` where the corrector converges.

**Why the bordered Newton step descends.** Keller's split computes
`δz = (a + δλ b, δλ)` with `K a = -R`, `K b = -∂R/∂λ` and `δλ` from the
linearised constraint row, i.e. `J δz = -F` for the bordered Jacobian `J`. For any
constant positive weights `W = diag(I/tol, 1/g_tol)`,
`∇φ · δz = (W F)ᵀ W J δz = -|W F|² = -2φ < 0`: a descent direction of the merit.
With an inexact inner solve, `K a = -R + r_a` and `K b = -∂R/∂λ + r_b` while the
scalar row is solved exactly, so `J δz = -F + (r_a + δλ r_b, 0)` and
`∇φ · δz = -|WF|² + Rᵀ(r_a + δλ r_b) / tol²`. That is still a descent while
`|r_a + δλ r_b| < |W F|² tol² / |R|`, e.g. whenever the combined inner residual
is below `|R|` (the Eisenstat-Walker condition); it can fail when a large load
correction `δλ` multiplies the residual of the load solve, or with the
finite-difference tangent far from its accuracy. A certified direct solve
(`DIRECT_CERTIFIED`) leaves only round-off. Crisfield's quadratic closure
(`corrector="spherical"`) does not solve the linearised row: its constraint part
adds `-(g / g_tol²)(|δu|² + ψ² δλ²)`, which is harmless once `g ≈ 0`.

**When it is not a descent direction** (an inexact or wrong tangent, or a switch
of a piecewise law crossed at every trial length), no length passes the test:
after `max_backtracks` the attempt fails as `line_search_failed`, is rolled back
like any corrector failure and cut back by the step controller. The test uses the
realised merit only; the quadratic model assumes `φ'(0) = -2φ` (no extra
Jacobian product is spent on the actual slope).

**Steps.** The full step `s = a + δλ b` is stored in place of `a`. A trial is
kept when `armijo_accepts` holds against the largest of the last
`nonmonotone_window` kept merits; otherwise the length becomes
`next_step_length` (safeguarded quadratic, or `rho · α`) and the iterate retreats
along `s` (`_k_retreat`). These rules are the ones `NewtonKrylov` uses
(`tisolvers/nonlinear/_line_search.py`). A trial whose residual is not finite is
shortened, not failed. A kept trial's measurement is the next iteration's, so an
iterate whose full step passes costs nothing extra; a full step goes through the
kernel used without a search (`_k_update`), so such a path is unchanged bit for bit.

**Cycle detector.** `CycleDetector` watches `|R|` at the predictor and at the
first trial of every iteration — the residual pattern of the undamped Newton
map. A value that matches one 2 to `cycle_window` entries back (`cycle_rtol`)
multiplies the first trial length of later iterations by `cycle_damping`,
whatever the decrease test says; an iteration whose first trial is kept divides
it again, up to 1. It catches a cycle of full steps and repeated overshoots into
the same state that backtracking alone would answer with steps of negligible
decrease.

**Engage.** `engage="always"` searches from the first iteration.
`engage="on_cycle"` takes full steps until the detector first fires in the
attempt, then searches: an attempt whose residuals never repeat is the attempt
without a search, bit for bit. Under the spherical and trial constraints
`"always"` refuses some full steps that the full corrector would have converged
from (the linearised closure leaves `|δu|² + ψ²δλ²` in `g`, large against
`g_tol`), so their steps differ though they stay on the path; under the linear
constraint the repository's paths are unchanged with either (see
`tests/unit/nonlinear/test_arc_length_line_search.py`).

**Cost.** One residual evaluation (plus one provider evaluation under a trial
constraint), one scalar-block read and one retreat kernel per backtrack; one
step-store kernel per iteration while searching. The record adds
`line_search_backtracks`, `line_search_cycles` (summed over the attempts of the
step), `line_search_alphas` and `line_search_engaged_at` of the last attempt and
`line_search_engaged_attempts`; the solver keeps running totals
`line_search_backtracks` and `line_search_cycles`.

**Example.** A soft spring beside a unilateral element that is open below `a`,
stiff (`K = 100`) from `a` to `b` and softening beyond, under
`Δu + 0.2 Δλ = 1` from `(0.5, 0.5)`: the full corrector alternates between
`u = 4/3` and `u = -0.05` (residuals 4.15, 8.3) and never visits the stiff piece
that holds the solution `u = 108/106`; with the search it converges there in five
iterations (three backtracks, one detected cycle) with GMRES, BiCGSTAB and the
direct solver.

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

`libs/tisolvers/tests/unit/nonlinear/test_arc_length_guards.py`: a two-unknown
problem with a primary branch and a detached, load-free branch on which the
linear constraint always has a solution (`_helpers/arc_length_problems.py::
two_branch`). Without guards a step through a steep part of the primary branch
converges on the detached branch with `λ` a thousand times too large; with the
defaults the solver cuts back and stays on the primary branch to `lam_max`.
Each guard alone refuses that jump in a layout of the problem it sees (and the
jump is accepted without it); a refusal with no cut-back left fails the step
with the guard's name; guards that do not fire leave every record of the
softening-spring snap-backs (linear and spherical constraint) bit for bit
equal to the unguarded run; the step growth is not compared across a change of
constraint or of `ψ`.
