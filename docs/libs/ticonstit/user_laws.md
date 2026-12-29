# Laws with their own state (experimental)

> **Experimental.** The interface below may change. Two solver routes run these laws, both
> tifem, small strain, full-integration HEX8, through a `type: Law` card
> ([below](#in-tifem-a-type-law-card)): explicit dynamics, and implicit quasi-statics for a
> rate-independent law with a consistent tangent. tifft and tipf cannot run them. The material-point
> driver of `ticonstit.user_law.driver` runs them on their own. Version 1 is small strain,
> isothermal and f64 only; laws built on the J2 return map also run at large strain on the
> material point ([Hencky route](#large-strain-the-hencky-route)).

A law under the `UserLaw_v1` contract declares its own state variables and reads its
parameters from runtime rows. One law ships: `Chaboche`, J2 plasticity with a Voce radius
and zero to four Armstrong-Frederick backstresses. Others can be
[installed as packages](#laws-from-installed-packages). It is a different object from the
`Chaboche` hardening carrier of the `plasticity` registry bucket.

## Description and resolution (before `ti.init()`)

```python
from ticonstit.registry import get_law

spec = get_law("Chaboche")
resolved = spec.resolve(
    {"E": 200.0e9, "nu": 0.3},                       # Elastic
    {"rho": 7850.0},                                 # Physical
    {                                                # Law.params
        "sigma0": 200.0e6, "Q": 100.0e6, "b": 10.0,
        "backstress": [{"C": 60.0e9, "gamma": 600.0}, {"C": 2.0e9, "gamma": 10.0}],
    },
    "f64",
)
```

`resolve` collects the problems it finds in the `Elastic`, `Physical` and `Law.params`
blocks and the precision, and raises them together in one `UserLawError` (`.errors`
lists them). A block that is not a mapping is reported without checking its contents.
The bulk and shear moduli derived from `E` and `nu`, and the wave speed, must be finite
and positive as well. `StateVar`, `Capabilities` and `StateLayout` raise their own
`UserLawError` when they are constructed. Numeric text such as `"200.0e9"`, which YAML produces for a number
without an exponent sign, is accepted. `Physical.taylor_quinney` is refused: version 1 has
no heating convention for kinematic hardening. `Physical.cp` is optional and unused, but
must be a number > 0 as in tifem. `f32` is refused.

The resolved law holds:

| Field | Content |
|---|---|
| `layout` | State variables in order, with offsets. Chaboche: `p`, then `X1` to `Xn` (1, 7, 13, 19 or 25 values) |
| `elastic_row` | `(K, G)` in Pa |
| `law_row`, `law_row_names` | Chaboche: `sigma0, Q, b, C1, gamma1, ...` |
| `capabilities` | kinematics `("small", "hencky")`, precisions `("f64",)`, tangent `consistent`, tangent symmetry `general`, not rate dependent |
| `structure` | The compile-time key: law, version, dtype, number of backstresses. Points with the same structure share kernels whatever their values |
| `wave_speed_bound` | `sqrt((K + 4G/3) / rho)` |
| `provenance` | `None` for shipped laws; for installed ones, [where the code came from](#what-is-recorded) |

`kinematics` always contains `"small"`: every law has the small-strain `update`.
`"hencky"` adds the [large-strain Hencky route](#large-strain-the-hencky-route); only
laws built on `J2KinematicLaw` declare it (`Chaboche` and `hardening/1` packages, not
`local_residual/1`). A route refuses a law that does not declare it.

Each state variable declares a shape, a kind, a frame and a transport. Allowed
combinations, with no defaults: a scalar is `invariant, none`; a spatial tensor
(backstress, plastic strain) is `spatial, corotate`; a material-frame tensor is
`material, none` or `material, law_owned`.

Chaboche parameter ranges: `E > 0`, `-1 < nu < 0.5`, `sigma0 > 0`, `Q >= 0`, `b >= 0`,
`C_i >= 0`, `gamma_i >= 0`. `gamma_i = 0` is Prager hardening. `backstress: []` is
isotropic hardening alone: the state is `p`, and the law row is `sigma0, Q, b`. The key
itself is required, so a card that forgets the backstresses is refused.

## Device interface

Conventions: Voigt order `(xx, yy, zz, xy, xz, yz)`, tensorial shear components, the
metric `diag(1, 1, 1, 2, 2, 2)` for contractions, stress in Pa. `X_i` is the deviatoric
backstress tensor, so in uniaxial tension `X_i,xx` is 2/3 of the axial backstress.

```python
from ticonstit.user_law.device import LawInput, LawResult, UserLaw  # after ti.init

LawInput  = struct(sigma_n: vec6, d_eps: vec6, dt: f64)
LawResult = struct(sigma: vec6, status: i32, iterations: i32, residual: f64,
                   delta_p: f64, d_eps_p: vec6, plastic_work: f64)

law = spec.build(resolved, ti.f64)          # after ti.init; a UserLaw
law.contract, law.resolved, law.wave_speed_bound, law.rho
result, state = law.update(inp, state_n, elastic_row, law_row)                  # ti.func
result, state, C_alg = law.update_with_tangent(inp, state_n, elastic_row, law_row)
result, state = law.correct_trial(stress_trial, state, dt, elastic_row, law_row)  # J2 laws
result, state, A = law.correct_trial_with_tangent(stress_trial, state, dt, elastic_row, law_row)
```

The structs belong to the contract, in `ticonstit.user_law.device`. A route that calls a
law imports them from there, never from a law's own module. `device` imports Taichi and is
meant to be imported after `ti.init()`; the host side (`ticonstit.user_law`, `resolve`)
does not import it. `build` returns a `UserLaw`: it carries `contract`, the `resolved`
description it was built from, and from that `wave_speed_bound` and `rho`, so a route
can size its state, fill its rows and estimate its stable step from the built object alone.

- `update` forms the trial stress `sigma_n + C : d_eps` and calls `correct_trial`.
- `status`: 0 converged, 1 retry, 2 domain error (a parameter out of range, `p < 0`, a
  [yield radius](#the-yield-radius) outside its conditions), 3 nonfinite input or result. On any nonzero status the outputs are finite, the state is
  the input state, the stress is the input stress and the plastic outputs are zero.
- `residual` is `|f| / max(q_trial, R_n)` at the last evaluated point of the scalar
  equation: on an elastic step, the yield excess `max(f(0), 0)` scaled the same way; on a
  converged plastic step, at the returned `delta_p`. After a failure it is the last value
  reached (zero if it was not finite) and carries no guarantee. `iterations` counts the
  evaluations of the scalar equation.
- `plastic_work` is the signed backward-Euler increment `sigma_{n+1} : d_eps_p` in J/m3. It
  can be negative on reversal.
- Neither function writes committed state: the caller commits the returned state.

### Consistent tangent

A law with `capabilities.tangent == "consistent"` defines `update_with_tangent`. It returns
the same result and state as `update` and `C_alg = d sigma_{n+1} / d(d_eps)`, a 6x6 f64
matrix:

- It is the exact derivative of the returned stress with respect to the strain increment,
  at fixed `sigma_n`, `state_n`, `dt` and rows.
- Raw tensorial Voigt components, like stress and strain. Column `j` is the stress change
  per unit change of strain component `j`; a shear column moves both off-diagonal entries,
  so an isotropic elastic shear entry is `2G`, not `G`.
- The virtual-work metric `M = diag(1, 1, 1, 2, 2, 2)` is not in `C_alg`. An assembler
  applies it once, as `delta_eps^T M C_alg d_eps`.
- `tangent_symmetry` describes `M C_alg`, the matrix of the bilinear form an assembler
  builds, not `C_alg` as stored. The elastic `C` is symmetric in both senses; a plastic
  tangent with a symmetric `M C_alg` is in general not a symmetric matrix itself.
  `"general"` means `M C_alg` can be non-symmetric for some inputs, not for all. Chaboche
  declares it. Its `M C_alg` is symmetric on elastic steps and whenever `Y` (below) is
  parallel to the flow direction or zero: radial paths, Prager hardening (every
  `gamma_i = 0`, so `Y = 0`) on any path, and steps from zero backstress. It can be
  non-symmetric only when `Y` has a part transverse to the flow direction. Backstresses
  with `gamma_i > 0` that are not parallel to the flow direction give such a part in
  general, but their weighted contributions to `Y` can cancel, and then `M C_alg` is
  symmetric although the backstresses are not parallel to the flow.
- On an elastic step `C_alg` is exactly the elastic `C`. A trial stress on the yield
  surface, within the elastic test's tolerance, is an elastic step, so the tangent there is
  `C`: the elastic branch, not the plastic one. On a failure the status is nonzero and
  `C_alg` is `C`, with nonfinite entries replaced by zero, so it is always finite.
- A converged plastic step whose derivative does not exist or cannot be formed (slope
  `D <= 0` at the root, or a nonfinite term) is returned by `update_with_tangent` as retry
  (status 1), with `sigma_n`, `state_n` and `C`. `update` keeps such a step as converged.
  `D <= 0` needs incoming backstresses beyond their saturation `C_i / gamma_i`; histories
  built by the law itself from zero keep `D >= 3G`.

`correct_trial_with_tangent` returns `A = d sigma / d sigma_trial` at a fixed incoming
state, and `C_alg = A C`. For a trial-stress change `T`, with the terms of the return map
below taken at the returned `x`:

```text
v  = dev(T)
dx = N : v / D
dN = (1/q) (3/2 w - N (N : w)),   w = v + Y dx
d sigma = T - 2 G (N dx + x dN)
```

`Y dx` is the change of `xi` through the factors `a_i`. It is what makes `M C_alg`
non-symmetric. `3/2 w` is the derivative of `N = 3 xi / (2q)` itself, and equals
`3/2 I_dev : w` for deviatoric backstresses. For a route that also differentiates the
incoming backstresses, the solve's terms are kept: `correct_trial_terms` returns the
result, the state and a `ReturnTerms` struct (`x`, `q`, `N`, `D`, `Y`, `a_i`, `G`).
`trial_derivative(terms, dT, dZ)` gives `d sigma` for a trial-stress change `dT` and
`dZ = sum a_i dX_i^n`. `trial_tangent(terms)` gives `A`. Neither solves again.
`correct_trial_terms` applies the same check as `update_with_tangent`: a step without a
derivative comes back as retry, with its terms marked not plastic.

`update_with_tangent` runs the same return map source as `update`, but it is compiled
together with the tangent, and with fast math the compiler may contract multiply-adds
differently. Measured on a nonproportional batch: status and iterations equal, stress and
state equal to about `2e-14` of their scale, not bit for bit. A route should evaluate its
residual and its tangent with one of the two consistently, or accept that difference. The
material-point driver commits the trial it accepted, so it never mixes them within a step.

### The yield radius

The J2 return map (`ticonstit.user_law.j2_kinematic.J2KinematicLaw`) takes its isotropic
yield radius from an object. `Chaboche` passes `VoceRadius`; another hardening curve needs
only another class:

```python
@ti.data_oriented
class SwiftRadius:
    @ti.func
    def radius(self, p, row):          # row = (sigma0, K, n, p0)
        base = p + row[3]
        power = base ** row[2]
        R = row[0] + row[1] * (power - row[3] ** row[2])
        dR = row[1] * row[2] * power / base
        return R, dR

law = J2KinematicLaw(n_back, radius=SwiftRadius(), n_radius=4)
```

- `p` is the equivalent plastic strain, `row` the vector of the radius's own parameters in
  order. `R` and `dR = dR/dp` are f64 in Pa. `dR` must be the exact derivative of `R`: it
  enters the Newton step and the consistent tangent.
- `n_radius` is the number of parameters; it may be left out when the object has
  `n_params`. The law row is the radius parameters, then `C_1, gamma_1, ..., C_n, gamma_n`.
  Values are read at run time, so new ones need no new kernel.
- An optional attribute `p_max` limits the range of `p`; without it, or with `None`, there
  is no limit.
- An optional `ti.func` `row_ok(row)` (absent or `None` if there is none) says whether the parameter values are admissible. The
  map itself checks `C_i >= 0` and `gamma_i >= 0` and that every value is finite; the range
  of the radius parameters is checked by `row_ok` or by the host description of the law.

For `0 <= p <= p_max` the radius must be continuous, with `R > 0` and `dR >= 0`, both
finite. The map tests this at every point it evaluates: at the incoming `p`, elastic
steps included, and at every iterate. These conditions hold for `update`, `correct_trial` and
the functions with a tangent alike:

| Found | Status |
|---|---|
| `R` or `dR` not finite | 3, as for every other nonfinite quantity |
| `R <= 0` or `dR < 0` | 2, domain error |
| `R` lower than at a smaller evaluated `p`, by more than `1e-8` of it | 2, domain error |
| incoming `p`, or the solution, above `p_max` | 2, domain error |

An iterate is tested even when the solution lies elsewhere, so a radius that falls anywhere
in the bracket can fail the step. `R` is also compared with its values at the incoming `p`
and at the ends of the bracket that were evaluated, so a downward jump across which `dR`
stays positive is found when points on both sides of it are evaluated. A fall that `R` has
made up again by the next evaluated point is not seen.

The map never evaluates the radius above `p_max`, so what it would return there has no
effect. When the bracket reaches further, the first evaluation is at `p_max`; if the
solution lies below, the solve goes on inside the shortened bracket. The radius must
therefore meet the conditions at `p_max` itself: one that is bad only there can fail a step
whose solution lies far below. A step may end on `p_max`.

For `VoceRadius` these tests are not compiled in, unless it has a `p_max` or the instance
replaces `radius` or `row_ok`; subclasses are tested like any other radius. Its `row_ok` (`sigma0 > 0`, `Q >= 0`,
`b >= 0`) already implies `R > 0` and `dR >= 0`, and leaving them out keeps the results of
`Chaboche` independent of them. A `Q b` large enough to overflow the slope is still solved
by bisection there.

### Tensor operations

`ticonstit.user_law.ops` holds the operations device code of a law may call:
`trace(a)`, `dev(a)`, `ddot(a, b)`, `q_mises(a)`, `iso_stress(eps, el)`, `iso_tangent(el)`,
`dev_projector()` and `dyad(a, b)`. `el` is `(K, G)`; `dyad(a, b)` is the 6x6 matrix
`a b^T M` that maps `e` to `a (b : e)`. They use the conventions above. Import the module
after `ti.init()`.

### Return map

With `x = delta_p`, `a_i = 1 / (1 + gamma_i x)`, `xi = s_trial - sum a_i X_i^n`,
`q = sqrt(3/2 xi : xi)`, `N = 3 xi / (2 q)`, `Y = sum gamma_i a_i^2 X_i^n`:

```text
f(x) = q - 3 G x - x sum(C_i a_i) - R(p_n + x) = 0
D    = 3 G + sum(C_i a_i^2) + R' - N : Y            (f' = -D)
X_i  = a_i (X_i^n + 2/3 C_i x N),    sigma = sigma_trial - 2 G x N
```

Derived quantities (deviator, norms, radius, bracket) are screened for finiteness first,
then the elastic test. Newton runs inside the bracket
`[0, (q(s_trial) + sum q(X_i^n)) / (3 G)]`; every evaluated point narrows it by the sign of
`f`. The midpoint is taken when a Newton step leaves the bracket, when the residual did not
halve, when `D <= 0`, or when `xi` has no direction at that point. A point converges when
`|f|` is below `1e-12` times the stress scale or below the round-off bound of evaluating `f`
(an estimate: 64 machine epsilons times the sum of the magnitudes of its terms; forming
`xi` from large opposing terms can lose more). A nonfinite `D` only rules out the Newton
step. Retry is returned when the bracket collapses without convergence, when 60
evaluations are used (never more: a collapsed bracket gets its last evaluation only within
the budget), when the final state has no direction, or when the rebuilt stress and
backstresses miss the yield surface by more than `1e-8` of the radius: the correction was
lost to cancellation against a trial stress about a million times the radius or more. Norms use components scaled by their largest magnitude, and `1 - exp(-b p)`
uses a series for small `b p`. `N` is formed as `1.5 * (xi / q)`, which cannot overflow,
and the slope `Q b exp(-b p)` is zero where the exponential underflows.

## Material-point driver

```python
import taichi as ti
from ticonstit.user_law.driver import (
    MaterialPoints, run_strain_path, run_mixed_path,
    run_uniaxial_stress, run_uniaxial_stress_controlled, piecewise_linear,
)

ti.init(arch=ti.cpu, default_fp=ti.f64)
path = run_uniaxial_stress(resolved, [1.0e-4] * 100)  # axial strain increments
path.stress[:, 0], path.state_var("p"), path.state_var("X1")
```

- `run_strain_path`: every strain component prescribed.
- `run_mixed_path`: chosen components follow a stress target. Their strain increments
  are solved by Newton with step halving. The Jacobian is the law's `C_alg` when the law
  declares a consistent tangent, otherwise a forward difference. A forward difference
  assumes the stress is piecewise smooth in the strain increment, so a law with jumps or
  flat stretches may not converge. `jacobian="law"` or `"fd"` forces one;
  `PathResult.jacobian` records which was used, and `PathResult.solver_residuals` the
  largest controlled-stress residual of each iteration. The tolerance is relative to the
  controlled targets and the computed stresses; targets of strain-controlled components
  are ignored. Residual norms are scaled, so stresses near the f64 limits neither overflow
  nor underflow. A trial point the law rejects halves the step like one that does not
  descend. A failed line search or iteration budget raises `MaterialPointFailure`.
- `run_uniaxial_stress` solves the five lateral components so their stresses vanish. This
  is true uniaxial stress: with the card above, first yield is at 200 MPa. Prescribing
  only the axial strain with zero lateral strains (uniaxial strain) yields at 350 MPa.
- `MaterialPoints` holds a batch with per-point rows. `evaluate` returns the trial result;
  `step` commits it for all points together, and only when every point converged.
  `evaluate(d_eps, tangent=True)` also returns `C_alg` per point (`StepResult.tangent`,
  `(n, 6, 6)`). `set_rows` and `set_all_rows` change the values without compiling a new
  kernel.
- `commit_row(last_trial_row())` copies the trial of point 0 to every point without
  evaluating again. It serves the path functions, whose batch holds point 0 and its
  difference probes, and raises `ValueError` on any other batch, for a trial that was
  never evaluated, did not converge at point 0, or was evaluated before a reset, a change
  of state or rows, or a commit. Use `step` on your own batches.
- The path functions keep one compiled batch per law structure and batch size for the
  lifetime of the Taichi runtime, and reset its rows and state on each call; two path
  calls must not run at the same time.

The path functions raise `MaterialPointFailure` when the law fails; nothing is committed
for that step.

## Large strain: the Hencky route

`ticonstit.user_law.hencky.HenckyJ2Kinematic` wraps a built `J2KinematicLaw` (`Chaboche`,
or a `hardening/1` law with the radius of an installed package) and runs its return map
at large strain. Its `ti.func` `step(F, F_t, b_e, state, dt, elastic_row, law_row)`
returns `(P, tau, b_e, state, result)`: the first Piola and Kirchhoff stresses (3x3, Pa),
the new elastic left Cauchy-Green tensor `b_e`, the new state and the law's `LawResult`
(`sigma` is the Kirchhoff stress in Voigt form, `d_eps_p` the increment of the spatial
logarithmic plastic strain). Rows and state are those of the small-strain route.

```text
F_d    = F F_t^-1
b_tr   = F_d b_e F_d^T
tau_tr = K tr(e) I + 2 G dev(e),             e = ln(b_tr) / 2
Q      = R R_t^T,                            R = F U^-1,  U^-1 = exp(-ln(F^T F) / 2)
                                             then R <- (R + R^-T) / 2 once
X_i    = Q X_i Q^T                           (p unchanged)
tau, d_eps_p, p, X_i = correct_trial(tau_tr, (p, X_i))
ln b_e = ln b_tr - 2 d_eps_p,  b_e = exp(ln b_e),  P = tau F^-T
```

**Per reference volume.** On this route the return map works on the Kirchhoff stress
`tau = J sigma`, `J = det F`. The moduli `K` and `G`, the yield radius `R(p)`, the
backstresses `X_i` and the plastic work are therefore per reference volume (Kirchhoff
quantities), not per current volume: the yield condition reads `q(dev tau - sum X_i) = R`
with `q` the von Mises norm, in Cauchy stress `q(dev sigma - sum X_i / J) = R / J`. Plastic flow keeps the volume, so `J` differs
from 1 only by the elastic volume change, about `1e-3` for metals.

The return map is the one of the small-strain route, unchanged, applied to the Kirchhoff
stress. `step_terms` also returns what a consistent tangent of this route will need: the
return map's `ReturnTerms` (from `correct_trial_terms`), `b_tr`, `Q`, the trial stress
and `F^-1`. There is no tangent yet.

**Which rotation carries the backstress.** `Q` is the relative rotation of the polar
frames of `F` and `F_t`. It keeps the size of every `X_i`, and the rotations of successive
steps compose exactly to `R R_0^T`. A rigid rotation of any angle, in one step or in many,
therefore turns `b_e`, the `X_i` and `tau` exactly and leaves `p` alone, and a rotation
superposed on a whole path turns every result. The rotation of the increment `F_d` alone
tends to the Jaumann rate. With Prager hardening (`C = 2 GPa`, `gamma = 0`, constant
`R = 200 MPa`) in simple shear to a shear of 5, the Jaumann form reverses the shear stress
(about -519 MPa); the polar form reaches +2000 MPa without reversal. Pushing `X_i` forward
with `F_d` would change its size without plastic flow.

**`N` is not coaxial with `b_tr`.** With backstresses, the flow direction `N` of the
shifted stress `dev(tau) - sum X_i` does not share the eigenvectors of `b_tr`. The update
`ln b_e = ln b_tr - 2 d_eps_p` is then an additive correction of the spatial logarithmic
elastic strain, not the update of a particular plastic deformation gradient `F_p`. The
anisotropic criteria of the Hencky brick accept the same model. For metals, where elastic
strains are small, the difference from an `F_p`-based update is small.

**Round-off.** `b_tr` and the new `b_e` are symmetrised, and transported backstresses are
made deviatoric, so neither the symmetry of `b_e` nor the trace of `X_i` drifts over many
steps. The one Newton step of the polar iteration makes `R` orthogonal to round-off, so
the size of every `X_i` does not drift either: over 100,000 rigid rotation steps of 1e-6
rad of an elastic state with backstresses, the size changed by 4e-12 at stretches 1, 10
and 50 (without that step, by 5e-11, 7e-8 and 2e-5). With `F == F_t` bit for bit, no
transport is done (`F` is still tested as below, since `P` needs its inverse), and a step
without plastic flow keeps `b_tr` itself as the new `b_e`: `b_e` and the state come back
bit for bit. Plastic flow keeps the volume: `det b_e = (det F)^2` from `b_e = I`.

**Up to which stretch.** `F^T F` and `b_tr` square the stretches, and the eigensolvers
resolve an eigenvalue only to about eps times the largest one: the smallest eigenvalue
carries a relative error of about eps times the square of the ratio `r` of the largest to
the smallest principal stretch. The route measures that loss and refuses the step with a
domain error instead of returning a wrong result. It compares `tr ln b_tr` with `2 ln det
F - 2 ln det F_t + ln det b_e`, and `sum ln lambda_k(F^T F)` with `2 ln det F`, each
determinant formed from its own matrix; either difference above `1e-8` is a domain
error. `1e-8` in the trial logarithm is a Kirchhoff stress error below about `1.5 K 1e-8`
(2.5 kPa for steel, 1e-5 of its yield stress); the measured differences are 1e-15 at `r
= 1`, 2e-12 at `r = 100` and 1e-9 at `r = 2500`. For the polar decomposition it is the
limit up to which the one Newton step leaves `R` orthogonal to round-off; the direction
of `R` is far more accurate (3e-11 at the limit). With random rotations every step passes
up to `r = 4e3`, the outcome depends on the rounding up to a few times `1e4`, and the next
small step after an accepted one may be refused (a step that
passes is as accurate as above), and from about `3e4` on nearly every step is refused.
`r` is that of the step for the trial logarithm and that of `F` and `F_t` for the polar
decomposition. In practice:

- the stretch ratio of the total deformation is limited: `r = 4e3` is an isochoric
  stretch `diag(s, 1/s, 1)` to `s = 63`, a uniaxial stretch to 250 and a simple shear to
  a shear of 63; somewhat beyond, a step may be refused (a uniaxial path towards 5000
  stopped between 520 and 690);
- the steps of an elastic-plastic path are far smaller than that, so the trial logarithm
  is no limit there. One step from the start to `diag(s, 1/s, 1)` gave the stress to 450
  Pa or better up to `s = 100`, and was refused from `s = 300`, with or without a
  superposed rotation.

The rebuild `exp(ln b_tr - 2 d_eps_p)` can lose information too: the entries of the new
`b_e` carry the rounding of its largest eigenvalue, so a much smaller one is lost. This
needs a huge elastic strain, for example from a backstress far above the moduli. A rebuilt
`b_e` with an entry above `1e15`, not positive definite, or with `ln det b_e` further than
`1e-8` from `2 ln det F - 2 ln det F_t + ln det b_e` of the start is a domain error.

**Failures.** Nonfinite input (`F`, `F_t`, `b_e`, state, rows, `dt`) gives status
nonfinite; finiteness is read from the exponent bits, so fast math cannot hide a NaN.
`det F` or `det F_t` outside `[1e-8, 1e8]`, an entry of `F`, `F_t` or `b_e` above `1e15`
(the limits of the Hencky brick), a finite state, row or `dt` value above `1e300` (the
arithmetic bound of the route), a `b_e` that is not positive definite, a failed
log-volume test or an unusable rebuilt `b_e` (see above) gives a domain error. A failure
of the return map keeps its status. On every failure `P` and `tau` are zero, the incoming
`b_e` and state come back bit for bit whatever their size, only NaN and infinity are
replaced (`b_e` by the identity, a state entry by zero), and no output is nonfinite.

**Plastic work.** `result.plastic_work` is `tau_{n+1} : d_eps_p`, per reference volume,
in J/m3. It is the work of the Kirchhoff stress on the plastic increment, not the
dissipated work: with backstresses part of it is stored in the backstresses and given
back on reversal, so it can be negative. Heat generation needs `(dev tau - sum X_i) :
d_eps_p` and the law's own split.

**Spectral functions.** `ln`, `exp` and the eigen-decomposition of `F^T F` take the path
`tensor_spectral` selects when the kernel is compiled, as in the Hencky brick. Both paths
compute in f64 under `default_fp=ti.f32` too. The reference eigensolver treats a matrix
whose deviator, scaled to unit entries, has a norm below `1e-12` as isotropic (the
engine's solver resolves it down to 8 eps); on the reference path a deviatoric elastic
strain of `b_tr` below about `1e-12` is therefore lost, a stress below `2 G 1e-12` (0.2 Pa
for steel).

**Limits.** Isotropic constant elasticity, rate independent, f64, material point only:
no consistent tangent and no tifem route yet (tifem refuses a `type: Law` card at large
strain). `tangent: "consistent"` in the capabilities concerns the small-strain route
(`update_with_tangent`); this route has none. The stretch ratio is limited as above. The
check command `python -m ticonstit.user_law.check` runs the small-strain route only and
does not test this one. The kernels are large: compile them with Taichi's CFG optimizer
off (`cfg_optimization=False`), as the Hencky route of tifem requires; with it on, the
first compile takes several times longer.

### Driver

```python
from ticonstit.user_law.driver import (
    HenckyPoints, run_deformation_path, run_mixed_deformation_path,
    run_uniaxial_stress_hencky,
)

F = np.tile(np.eye(3), (500, 1, 1))
F[:, 0, 1] = np.linspace(0.01, 5.0, 500)          # simple shear to 5
path = run_deformation_path(resolved, F)
path.tau[-1, 0, 1], path.state_var("p")[-1]
```

- `run_deformation_path`: `F` at the end of every step, from `F = I`.
- `run_mixed_deformation_path(resolved, F_path, free, measure)`: the components of `F`
  marked in the `(3, 3)` mask `free` are found so that the same components of the first
  Piola stress (`measure="pk1"`) or of the Cauchy stress (`"cauchy"`) are zero. With
  `"cauchy"`, `(i, j)` and `(j, i)` cannot both be free, and the zero is solved on the
  Kirchhoff component `tau_ij = J sigma_ij`: a Cauchy residual also falls when the
  volume grows, which would let a solve inflate the point instead of finding the root.
  Newton with a forward-difference Jacobian and step halving. The residual of the base point is tested
  before its difference probes are needed, and a probe that leaves the domain of the law
  (a radius limited to `p_max`, for example) is turned, then shortened. The tolerance is
  the larger of `rtol` times a Kirchhoff stress scale (committed and current Kirchhoff
  stress, `G` times the change of `F`; per reference volume, so it does not shrink when
  the volume grows) and a round-off floor `16 eps (K + 4 G / 3) max(1, max |F_ij|)`, so a
  stretch of `1.0000001` converges in Pa and in MPa alike. With `"pk1"` the residual of a
  free diagonal component is `F_ii P_ii`, which also goes to zero with `F_ii`; a step is
  accepted only when the prescribed stress itself (`P_ij` or `sigma_ij`) is within the
  tolerance too, for `P_ii` multiplied by `max(1, |F^-T e_i|)`, the factor from Kirchhoff
  to Piola traction. When no root is found the call
  raises `MaterialPointFailure` with the last residual; it never returns an unconverged
  step.
- `run_uniaxial_stress_hencky(resolved, stretches)`: `F_11` prescribed, `F_22` and `F_33`
  from zero lateral stress.
- `HenckyPoints` holds a batch (committed `F`, `b_e`, Kirchhoff stress and state per
  point). `evaluate(F)` returns the trial result, `step(F)` commits it for all points
  together and only when every point converged; a rejected step leaves every committed
  value as it was. `set_rows` and `set_all_rows` change values without a new kernel.
  `commit_row` follows the rules of the small-strain batch. The path functions keep one
  compiled batch per law structure and spectral path; two path calls must not run at the
  same time.
- `HenckyPoints` (every law of the batch), `set_rows`, `set_all_rows`, the path functions
  and `HenckyJ2Kinematic` (the declaration of the law it wraps, when the law was built
  from a resolved description) refuse a law whose `kinematics` lacks `"hencky"`
  (`UserLawError`).

### Verification

`tests/unit/user_law/test_chaboche_hencky.py`, against an independent numpy code (scipy
polar decomposition, `eigh` logarithm and exponential, the full-system backward-Euler
return map of the small-strain reference):

| Check | Result |
|---|---|
| Rigid rotation after plastic preload, 90 to 400 degrees, four axes, 1 and 40 steps | `b_e`, `X_i`, `tau` rotate to round-off, `p` bit for bit |
| Rotation superposed on a whole path | Results rotate, `p` to 1e-12 |
| Simple shear to 5, reference card | `tau_12 = 346.313 MPa`, `p = 2.88380` (extrapolated), first order |
| Simple shear to 5, Prager, `C = 2 GPa`, `R = 200 MPa` | `tau_12 = 2000.02 MPa`, `p = 2.83756` (extrapolated), no reversal, first order |
| Small-strain limit | The difference from the small-strain route falls linearly with the strain |
| No backstresses | Equals `HenckyAssociativePlasticity` with J2 and Voce hardening to 1e-10 |
| Volume, symmetry, trace | `det b_e = (det F)^2`, `b_e` exactly symmetric, `tr X_i` at round-off over 400 cyclic steps |
| Uniaxial stress, tension to a stretch of 1.3 and cyclic | Equals the numpy reference |
| Uniaxial stress to stretches of 3 and 10, first Piola and Cauchy control | Both equal the numpy reference, lateral stretches to 1e-11 |
| Uniaxial stress, stretch `1.0000001`, card in Pa and in MPa | `F_22 = lambda^-nu` to 1e-14 |
| Uniaxial stress towards a stretch of 5000 | Raises at an axial stretch of 400 to 700, with the status |
| A probe beyond `p_max` of the radius | Turned; the solve converges just below `p_max` |
| One step to `Q diag(s, 1/s, 1) Q'`, `s` from 1 to 1e5 | Accurate to 2 kPa up to `s = 60` at least, refused from `s = 1000` at the latest; never wrong |
| Rigid rotation of an elastic state at those stretches | Rotates exactly, or refused |
| 100,000 rotation steps of 1e-6 rad at stretches 1, 10 and 50 | Size of `X_i` to 1e-9 (measured 4e-12) |
| `default_fp=ti.f32`, native and reference spectral paths | Equal to the f64 run to 1e-13; a hold at the same `F` changes nothing |
| Failures | Incoming history bit for bit (finite values of any size), no nonfinite output, other points unaffected |

The extrapolated values come from runs with 800 to 6400 steps (reference card) and 400
to 3200 steps (Prager); the change halves with each halving of the step.

## Laws from installed packages

A hardening law can come from a Python package written by a generator such as MechDSL or by
hand, in the file format `numerixweave-target/1`. The package holds the yield radius `R(p)`
and its derivative; NumerixWeave adds the return map, the consistent tangent and zero to four
backstresses, as for `Chaboche`.

```bash
python -m ticonstit.user_law.check ./my_laws   # a package folder, before installing
pip install ./my_laws                          # unpacked in a folder, never from a zip path
python -m ticonstit.user_law.check my-laws     # an installed distribution
python -m ticonstit.user_law.check --list      # installed laws; for a refused one, why
```

```yaml
Law:
  name: SwiftJ2
  params:
    sigma0: 200.0e6
    K: 500.0e6
    n: 0.3
    p0: 1.0e-3
    backstress: [{C: 60.0e9, gamma: 600.0}]   # 0 to 4 entries, required as for Chaboche
```

`examples/constit/05_law_package` is a complete package to copy, with the steps from the
formula to a run. It needs no generator.

> **An installed law is trusted code.** It is a Python package and runs with your rights when
> a run builds it. The checks below find mistakes; they are no protection against a package
> that means harm. Install laws only from sources you trust.

### How a law is found

- The argument of the check is a folder when it contains a path separator or is `.`, and
  otherwise only if no distribution has that name.
- A distribution names its laws by entry points of the group `numerixweave.laws`; the value is
  the top-level package that holds `nw_target.json`. Only installed laws can be named, never a
  file. Editable installs work.
- `ticonstit.registry.get_law(name)` returns a registered law first, then an installed one.
  `list_law_names()` lists both. Finding a law reads installed metadata and files; no code of
  the package runs before the law is built, after `ti.init()`.
- The manifest, the hashes and the device file of a law are checked once per process, before
  its first use (`ticonstit.user_law.target_package`). The checked bytes stay in memory and are
  what runs, also for kernels compiled later: a file that changes meanwhile has no effect on
  the process, and the recorded hashes are those of the code that ran.
- A law is refused, with a message that names the distribution and every problem, when its
  package fails the check, when two installed distributions offer the same name, when one folder
  records two versions of the distribution, or when the name is one of NumerixWeave's own
  (upper and lower case count as equal). `register_law` warns when it hides an installed law. Other laws are not affected, not even others of the same
  package, unless the fault lies in the package as a whole.
- `hardening/1` and `local_residual/1` items can be run (see below). `element/1` items are
  elements, not laws: a card that names one as a law is told so. They are chosen in tifem by
  `mesh.table_element` ([below](#elements-element1)).
- A package installed while a process runs is seen after `ticonstit.user_law.packages.refresh()`.
- The capability service starts a run with the same Python interpreter but, on Linux and macOS,
  with `HOME` as its only environment variable, set to an empty folder of the run. The run sees a
  law installed in the environment of that interpreter. It does not see one that the service finds
  through `PYTHONPATH` or the user site folder (`pip install --user`): validation accepts the card
  and the run stops with "is not a registered law".

The manifest gives the parameters with units, ranges and defaults; a card that breaks them is
refused with all problems together. The law row is the parameters in the order of the manifest,
then `C1, gamma1, ...`. The state is `p, X1, ...`. A parameter cannot be called `backstress`,
`p` or `X1` to `X4`. Beyond `p_max` of the manifest a step ends with a domain error. Kernels are
never shared between packages, versions or changed files: all of these are in `structure`.

### Laws as local equations: `local_residual/1`

A `local_residual/1` item states the equations of one step and NumerixWeave solves them. The
device class has `trial`, `guess`, `bounds`, `residual`, `jacobian`, `finish` and
`tangent_parts` (contract section 6). `ticonstit.user_law.local_residual.LocalResidualLaw` wraps
it with the `update` and `update_with_tangent` of every `UserLaw_v1` law:

1. `trial` gives a stress and `active`. With `active == 0` the step is elastic: the result is
   that stress, the old state and the elastic tangent, and nothing else is called.
2. Otherwise `r(x) = 0` is solved by Newton from `guess`, strictly inside the box of `bounds`,
   until the Euclidean norm of `r` is at most 1e-12. Each Newton step is halved until it stays
   inside the box (60 halvings at most), then until the residual decreases (10 more at most);
   50 iterations at most.
3. The Jacobian at the solution is factored (rows scaled, partial pivoting); a singular one
   fails the step. `finish` gives stress, state and the plastic outputs, and
   `C = s_eps - s_x J^-1 r_eps` the consistent tangent.

| Status | When |
|---|---|
| 3 nonfinite | an input, the residual, the Jacobian, a result of `finish` or the tangent is not finite |
| 1 retry | the iteration limit, a guess outside the bounds, no step that stays inside them or that decreases the residual, a singular Jacobian |
| 2 domain error | `finish` says so; 2 and 3 from `finish` pass through |

On a nonzero status the step returns `sigma_n`, the input state, no plastic increment and the
elastic tangent; tifem's Law integrator then refuses the step as for any law, and the state is
committed only for accepted steps. The card holds the item's parameters (no `backstress`); the
state is that of the manifest, scalars invariant and tensors spatial.

With two or more unknowns and NW_Engine from capabilities version 80 on, the engine solves the
equations (`ti.nw.solvers.local_newton_tangent`, and `local_newton` for a step without tangent).
With one unknown, or an older engine, NumerixWeave's own loop does. Both stop at the same
tolerance and agree to 1e-12 in the tests. `ticonstit._nw_engine.set_path_override("reference")`
switches this and every other engine operation off, for a comparison. In a step without tangent
the engine does not report a Jacobian that is singular only at the solution.

The capabilities of the manifest are honoured by tifem: `stiffer_than_elastic: true` is refused
on explicit dynamics, whose stable step comes from the elastic wave speed, and
`rate_dependent: true` on quasi-statics, which step with `dt = 1`.

Two examples beside the check's fixtures (`tests/_fixtures/target_v1/good`) are Chaboche with
two backstresses written with one unknown, `delta_p` (`chaboche_residual`), and with seven,
stress and multiplier (`j2_stress_residual`). Both equal the hand-written `Chaboche` to 1e-10 in
stress, state and tangent.

Eliminate every unknown that has an explicit formula. On an A100, with 400,000 points, the
example with one unknown costs the same per step as the hand-written law; the one with seven
costs about three times as much and takes about three times as long to compile. A 6 x 6 matrix product such as
`dyad(N, N) @ dev_projector()` in device code alone can take seconds to compile in Taichi;
writing its entries out compiles much faster.

### What is recorded

`resolved.provenance`, and `laws[].provenance` in tifem's `run_metadata.json`, hold: target and
revision of the file format, kind, name and version of the item, its licence, name and version
of the distribution and of the generator, and the SHA-256 of the manifest and of every file the
law uses.

### What the check proves

The static part reads the files. It also requires that every parameter takes at least two
different values besides 0 and 1 over the reference cases, for both law kinds. The device part
compiles each law on the CPU in two processes and takes one to a few minutes per law. For a
`hardening/1` law:

| Check | Limit |
|---|---|
| `R` and `dR` against the reference file | 1e-10 |
| `dR` against central differences of `R`, away from kinks: between the reference points, and for 300 random parameter sets | 1e-6 |
| `R` on 10,000 points from 0 to `p_max` never falls and rises as `dR` says, for the reference cases and 60 random parameter sets | 1e-10 of `R`, 1e-6 of `dR` |
| `R > 0`, `dR >= 0`, all finite, and a converged step, for 10,000 random parameter sets, `p` and strain increments | all |
| tangent of the full update against central differences, 0 and 2 backstresses | 1e-6 |
| rotated input gives rotated stress and state | 1e-10 |
| the same result with `default_fp` f32 and f64 | 1e-12 |
| new parameter values compile no new kernel | exact |
| compile time | reported |

Limits are relative, `|a - b| <= limit (scale + max(|a|, |b|))`. The scale is the initial yield
radius of the case for `R` and `dR`, the current one for stresses, 1 for `p` and `G` for
tangents; `R` and `dR` in the comparison of precisions have none. Random parameters without two
bounds lie within two decades of the reference values. The exit code is 0 when nothing failed,
else 1. Items of a kind that cannot be run yet are reported as "static check only", which is no
failure.

For a `local_residual/1` law:

| Check | Limit |
|---|---|
| every reference path from its start converges | all |
| stress, state and tangent along the paths against the reference file | 1e-10 |
| `guess` strictly inside `bounds` at the start of every active step of the file | all |
| `jacobian` against central differences of `residual`, at the solution and beside it | 1e-6 |
| `r_eps`, `s_x` and `s_eps` against central differences of `residual` and of the stress of `finish` | 1e-6 |
| tangent of the full update against central differences, at every active step whose neighbours stay active | 1e-6 |
| the same result with `default_fp` f32 and f64 | 1e-12 |
| compile time | reported |

Not checked for this kind:

- that `J` is regular on the box of `bounds`. The generator proves it symbolically; a singular
  `J` met during a run fails the step with status 1.
- `delta_p` and `d_eps_p` of `finish`. The contract does not say that the elasticity of a
  plastic step is `iso_tangent(el)`, so `d_eps_p = de - C_el^-1 (sigma - sn)` holds only for
  some laws and is not tested; `delta_p` has no reference either.
- that new parameter values compile no new kernel: the check passes the parameters to its
  kernels as arrays, so it could not show a recompile.
- random parameters and inputs, rotated input, and a dense grid.

Derivatives are compared at the start of the steps that the reference file gives, with
Richardson extrapolation of two difference steps; a point whose estimate is not small enough
does not count, and at least 80 % of the points must count. The scale of `jacobian` and `r_eps`
is the largest entry of the row, of `s_x` the largest entry, of `s_eps` and the tangent `G`, of
stresses the largest reference stress and of state values with units Pa the same, otherwise 1.

The check samples. A package that passes agreed with its own formula at the points and
parameters tested, not everywhere: an error in a very narrow range of `p` or of a parameter,
between the sampled points, can pass. The reference values come from the same author as the
code, so the check does not show either that the formula is the right physics, that its
parameters fit a material, or that a law is adequate outside the tested range.

### Elements: `element/1`

An element is a table, no code: node coordinates, the monomial basis of its shape functions,
a stiffness rule and a mass rule with their points, weights, `N` and `dN`, faces, edges and
the node orders of VTK and Abaqus (contract section 7). A distribution names its elements by
entry points of the group `numerixweave.elements`.

```python
from ticonstit.user_law.element_table import ElementTable
from ticonstit.user_law.packages import installed_element

table = installed_element("hex8_table")      # None when no distribution offers it
table.stiffness.points, table.stiffness.weights, table.stiffness.N, table.stiffness.dN
table.mass.points                            # the mass rule, in its own order
table.shape_functions(points)                # N and dN anywhere, rebuilt from the basis
ElementTable.from_file("hex8_table.json")    # for tests and tools; a card never names a file
```

- The table is read, hash-checked and checked statically once per process, as a law is; a
  table that fails is refused with every problem, each naming its key
  (`table.rules.stiffness.dN: dN[3][2][1] = 0.5 differs from the basis value ...`). Nothing of
  the package is ever executed.
- The check rebuilds every listed `N` and `dN` from `node_coords` and `basis` and compares
  them to 1e-12. It also compares basis, faces, edges and node orders with the known cell, the
  rules' weights, points and exactness, and assembles the element on a distorted sample:
  positive Jacobian at every point, positive HRZ lumped mass and exactly six rigid-body modes
  of the stiffness. The sample uses `N` and `dN` rebuilt from the basis, as the element does,
  so a listed `1e-16` where the basis gives `0` cannot hide a node without mass. An element has no code to compile, so the check command reports it with
  `no code, nothing to run` after that static check, and `--list` shows each installed element
  as usable or refused.
- The element loop uses `N` and `dN` rebuilt from the basis at the rule's points, not the
  listed values, which only had to agree with them to 1e-12. The order of the points is part
  of the element: state is stored in that order.
- The arrays of a table are read-only and the file hashes of its provenance cannot be
  changed: an installed table is checked once and shared by every lookup.
- `ElementTable` needs no Taichi.

## In tifem: a `type: Law` card

```yaml
allow_experimental: true
materials:
  - id: 0
    regions: [0]
    type: Law
    Physical: {rho: 7850.0}
    Elastic: {E: 200.0e9, nu: 0.3}
    Law:
      name: Chaboche
      params:
        sigma0: 200.0e6
        Q: 100.0e6
        b: 10.0
        backstress: [{C: 60.0e9, gamma: 600.0}, {C: 2.0e9, gamma: 10.0}]
output:
  fields: [stress, strain, p, X1, X2]
```

- Validation resolves the card against the registered spec and reports every problem
  together, each with its path (`materials[id=0]: Law.params.sigma0 must be > 0; ...`).
  The card needs `Elastic` (isotropic `E`, `nu`) and a density (`Physical.rho`); every
  other constitutive block, yield scatter and `Physical.taylor_quinney` are refused beside
  it.
- The routes: explicit central-difference dynamics or implicit quasi-statics
  ([below](#implicit-quasi-statics)), `formulation: small_strain`, 3-D full-integration
  HEX8 or an installed element ([below](#on-an-installed-element)), f64, one Law card,
  isothermal, no hourglass control or F-bar. Implicit dynamics,
  total or updated Lagrangian, other elements, f32,
  several cards, thermal coupling, phase field, damage, EOS, erosion, eigenstrains,
  orientation, contact, cohesive blocks, composite boxels, element dump and multi-GPU runs
  are each refused at validation by name.
- Settings the explicit route would ignore or misuse are refused too: a `dt` that is not a
  finite number > 0 (or `auto`), a time integrator other than central differences
  (`explicit_newmark` with `explicit_gamma: 0.5` is the same), Rayleigh damping, adaptive
  stepping, `after_ramp: contact`, and `output.fields` names the route cannot write (the error
  lists those it can). A time-varying value of a prescribed condition or a pressure load
  has the same check: tabular values need rows that are finite `[time, value]` pairs with
  times that do not decrease, cyclic values a finite frequency > 0 and a finite amplitude.
  A material, Dirichlet or load region the mesh does not have is refused when the mesh is
  read.
- The card is built by its spec (`spec.build`) and runs on its own integrator
  (`UserLawIntegrator`); it never reaches the J2 (`EVP_Uni`) or elastic integrators. Its
  grouping signature is the law name and its structure.
- The integrator owns, at every Gauss point, the committed and trial values of the law
  state (allocated from the resolved layout and set to its declared initial values), the
  stress and the total strain. A force evaluation reads committed values only and writes
  trial values only, so evaluating it again gives the same bits; the accepted step copies
  trial to committed as a whole.
- The lumped mass uses `Physical.rho`, the stable step the resolved `wave_speed_bound`. The
  largest stable Courant number of the mesh is measured at the start with the law's `E` and
  `nu`, so a mesh one element wide needs no smaller `solver.time.cfl_factor`.
- On the explicit route a displacement prescribed as nonzero at t = 0 loads the start
  acceleration; the law takes it as one strain increment in the first step, so a large one
  can yield there.
- On the explicit route a nonzero status at any point, in a step or in the
  start-acceleration evaluation, stops the run before anything is committed; the error names
  the first failed element and point, the status, the iterations and the residual. One
  exception: with `solver.time.cutback.enabled` (the default), a step whose failed points all
  report status 1 (retry) is repeated from its start with `dt * factor`, as often as
  `max_cuts` and `dt_min` allow; the next step takes the normal dt again. Status 2 or 3 at
  any point stops the run at once, also when other points ask for a retry (the message then
  names a point that stops it), and so does an exhausted budget
  (`CutbackBudgetExhausted`, naming the element and point). A repeated attempt starts from
  the state the first attempt started from: the law's committed values are never touched by
  an attempt; the prescribed displacements and velocities take back the values the attempt
  started from, out of the start-of-step copies the boundary update keeps for its rates (so a
  constant condition later in the configuration that holds a DOF at the start of the run
  still holds it at the start of a repeated first step); the release masks, the load
  amplitudes and the landing on ramp ends or the end time are rebuilt or redone. No field is
  copied for this per step: the rollback rebuilds what an attempt changed from the time, the
  start-of-step copies and the committed values. A run without failures gives the same bits
  as without cut-back; per step it adds a host-side check of the `after_ramp: release`
  conditions and no device work, and a step whose release falls inside it copies each
  affected mask to the host once more for the rollback, however many conditions share it. The start acceleration
  has no smaller step and stops on any nonzero status.
- Checkpoints (`restart.checkpoint_frequency`, `restart.restart_from`) hold the law's
  committed state, stress and strain at every point (`user_law_state`, `user_law_stress`,
  `user_law_strain` in `fields.npz`). After a load the trial state and the point stress and
  strain equal the committed values and the status fields are clear, so a restarted run
  ends with the bits of the uninterrupted one (tested on both routes on HEX8, the table HEX8
  and wedges, on explicit dynamics and quasi-statics under a follower pressure on wedges, and
  on quasi-statics while the cut-back holds a shorter step). The checkpoint's identity
  records the law under `user_law`: contract, name, version, precision, the state layout
  (name, kind, shape, frame and transport of each variable, in order) and, for an installed
  law, its distribution and the SHA-256 of every file it uses. It also records, under
  `boundary_bindings`, what each boundary condition and load acts on as the run resolved it:
  the field, components and node ids of every Dirichlet entry, the node ids of every nodal
  load and the faces of every pressure in the order the load uses them (as digests); a node
  set that keeps its name and changes its members is refused, the message naming the
  condition or load. A restart under another law, version, layout or precision, or with a
  changed file of the package, is refused before anything is loaded, and the message says
  what differs; a changed parameter or modulus is refused through the constitutive hash of
  the material cards. A Law run restores only from a checkpoint of layout version 2, which
  records all this. The loaded state must be finite, and a checkpoint whose state is not
  finite is not written (the run stops with an error, the earlier checkpoints stay). On the
  explicit route a prescribed displacement or velocity that varies in time is evaluated again
  at the checkpoint's time after the load, so the first step after a restart moves the
  prescribed nodes as the uninterrupted run did (ramps, the shorter steps that land on their
  ends, and `after_ramp: release` included). With `output.mode: time_interval` the restarted
  run writes at the times the uninterrupted run would have written.
- A run restarted into the same `output.directory` keeps the steps written before the
  checkpoint and writes those after it again. A run that does not restart clears a VTU folder
  that holds an earlier run's output, except its own files and the folder
  `restart.checkpoint_directory` names.
- `solver.time.dt`, `n_steps` and `total` may change at a restart; they are not part of the
  compared identity (a changed `dt` logs a warning). On quasi-statics the step ends lie on the
  grid of the new `total` and `n_steps` from the checkpoint's time on, and the run ends on
  `total`: changing `n_steps` from 4 to 8 after 2 steps of `total: 1` gives the ends 0.625,
  0.75, 0.875 and 1. A checkpoint between two times of the new grid takes a shorter first step
  onto it. On the explicit route a smaller `dt` or `cfl_factor` lowers the checkpoint's base
  step and a larger one does not raise it; the run ends on the new `total`, or after `n_steps`
  steps counted from the start of the first run if that comes first. The bits of the uninterrupted run need
  unchanged settings.
- A law shipped with ticonstit is identified by its `name` and `version` only: a change to
  its update that keeps the version restarts old checkpoints without notice. Change the
  version of a shipped law whenever its results change. An installed law is also identified
  by the hashes of its files. A checkpoint records the installed version of nw-ticonstit
  beside its identity (`provenance` in `metadata.json`); a restart under another version
  logs a warning and goes on.
- The elastic and law rows are fields: `UserLawIntegrator.set_rows(resolved)` with a law of
  the same structure changes the values without compiling a new kernel. Before the
  strategy's initialization any value may change. After it (the lumped mass is assembled and
  the stable step chosen) a change of density, or a value that raises the wave speed, the bulk
  or the shear modulus above the one the step was chosen with, is refused; hardening values
  change freely. A checkpoint is not written while the elastic row, the law row or the
  density differ from those of the configuration (a restart resolves them from the
  configuration again): the save raises an error that names the rows.
- `output.fields` takes the state variable names the law declares (`p`, `X1`, ...): the
  committed state, `(elements, points)` or `(elements, points, 6)`.
  The equivalent plastic strain of `Chaboche` is written only as `p`: a Law run has no
  `PEEQ` field, so the name `peeq` that tifem's J2 routes and the demo V&V checks use is not
  available (it is refused at validation). Postprocessing that looks for `peeq` must read `p`.
  `run_metadata.json` lists each law's name, version, contract and resolved parameters, and
  for an installed law its [provenance](#what-is-recorded).
- `Law.name` is a registered or an [installed](#laws-from-installed-packages) law. A card that
  names an installed law whose package has a fault is refused at validation, with every
  problem of the package.

### Implicit quasi-statics

`physics.mechanics.analysis_type: quasi_static` with a Law card runs the Newton-Krylov load
stepping of tifem with the law's consistent tangent:

```yaml
solver:
  time: {total: 8.0, dt: 0.1, n_steps: 80}
  mechanical:
    type: newton_krylov
    linear_solver: gmres
    preconditioner: diagonal   # or none
```

- The law must declare `tangent: "consistent"` and must not be rate dependent (the route
  runs every step with `dt = 1.0`); a law that does not is refused at validation by name.
  `Chaboche` qualifies.
- At every Newton iteration (`tangent_update_freq: per_newton`, or `every_N_iters:1`,
  which the solver reads the same way; other cadences are refused) a point kernel evaluates `update_with_tangent` at the current displacement from the
  committed values and keeps `C_alg`; an element kernel assembles the full element
  tangent `sum B^T M C_alg B dV` (24 x 24 on HEX8), both triangles, since `C_alg` is in
  general not symmetric. The tangent evaluation writes no trial stress, strain or state.
- Linear solver: `gmres` only. `cg` and `minres` assume a symmetric tangent and are refused
  with that reason (also when left at the default `cg`); the other Krylov solvers and
  `direct` are refused as not tested with this route. Preconditioner: `none` or
  `diagonal`; `block_jacobi`, `additive_schwarz` and `hp_multigrid` are refused by name.
  `solver.mechanical.type` must be `newton_krylov`. `line_search: strong_wolfe` is
  refused (Newton-Krylov runs a backtracking Armijo search for it), and so is
  `residual_floor_factor` (it accepts a step above the requested tolerance).
- `solver.mechanical.rtol`, `atol`, `stagger_tol`, `armijo_c1_min` and
  `solver.time.cutback.dt_min` and `growth` must be finite. The step grid must end on
  `total`: `total` finite and > 0, and either `n_steps >= 1` (it overrides `dt`, as on
  every route) or a number `dt` with `total / dt` within 1e-9 of a step of a whole number
  `N >= 1`; four ulp of `total / dt` are allowed on top for the rounding of the ratio,
  which exceeds 1e-9 above about a million steps. The run takes exactly that count, with
  the step `total / N`, and its last step ends on `total`.
- Both evaluation kernels check every point: a law that reports success with a nonfinite
  stress, state or (in the tangent evaluation) tangent, or a nonfinite strain, gets
  status 3 (nonfinite) and raises the failure flag before anything is accepted. On the
  explicit route the force kernel does not have this check: compiled into it, the check
  changes the last bits of the explicit results.
- A nonzero status at any point, in a residual or a tangent evaluation, in the load
  predictor or in a Newton iteration, fails the step; so does a Newton solve that does not
  converge (a stagnated solve too). Nothing of a failed step is committed. With
  `solver.time.cutback` enabled (the default) the step is retried from the committed
  values with a smaller increment; with it off the displacement, point stress, strain and
  trial state are put back to the start of the step and the run stops. The error names
  the first failed element and point and the status; a failure seen only by the tangent
  evaluation is named as such ("failed in the tangent evaluation at element ...").
- The committed values change only when a step converges, by one law update from the
  committed values of the previous step with the converged strain: Newton iterations,
  the load predictor and rejected attempts leave no trace in the history.
- `output.fields` takes `displacement`, `stress`, `strain` and the law's state names;
  `velocity` and `acceleration` are refused. Adaptive stepping and `dt: auto` without
  `n_steps` are refused, with everything the explicit route refuses that applies here.
  Checkpoints and restarts work as on the explicit route.
- Explicit runs allocate no tangent storage. The test reproduces the stress and `p` of one
  point of a stored explicit run to 1e-12 relative; it does not show bit identity on
  another machine.

Demo: `examples/fem/demos/31_chaboche_cyclic_cube` (one HEX8: cyclic uniaxial strain on the
explicit route, `config.yaml`, and cyclic strain-controlled uniaxial stress on the
quasi-static route, `config_quasi_static.yaml`; each compared with the material-point
driver).

### On an installed element

```yaml
allow_experimental: true
mesh:
  file: cube.inp
  element_type: hex8
  table_element: hex8_table   # the name of a numerixweave.elements entry point
```

- `mesh.table_element` names an installed element; a path or a file name is refused. It is
  experimental and needs `allow_experimental: true`. Unset, the built-in element of
  `element_type` runs, as before.
- Only with `type: Law` cards: any other card is refused by name, because the other
  integrators have no loop over a table. An unknown name is refused with the list of installed
  elements; a refused table with its package's problems.
- The mesh readers and the output keep the node order of the files, which is VTK's, for
  hexahedra. A table is therefore admitted as an 8-node hexahedron on `element_type: hex8`
  meshes, with its nodes in VTK order (`vtk.permutation` the identity), or as a 6-node wedge
  on `element_type: wedge6` meshes ([below](#on-a-wedge)). Other cells are refused until the
  readers and the output know them for a table element.
- The Law integrator takes node and point counts from the element. The table's stiffness rule
  integrates the force and the tangent, its mass rule the HRZ-lumped mass, with `N` and `dN`
  rebuilt from the basis at those points; the stable step is estimated with the same rules.
- Stress, strain and law state are stored and written in the table's point order. The example
  `hex8_table` lists the 2x2x2 Gauss points with `xi` varying fastest, the built-in HEX8 with
  `zeta` varying fastest, so point `g` of one is not point `g` of the other.
- VTU output records the table's stiffness rule (points, weights, `N`, `dN`, the last two
  for the nodes in the order of the written connectivity) under `quadrature` in the
  dump's `manifest.json`, and `tifem-to-vtu` uses it: SPR recovery, the Green-Lagrange
  strain and the places of the point cloud follow the table's points, in its order and for
  any number of points. Dumps without `quadrature` use the built-in rule, as before.
- `run_metadata.json` records the element under `table_element`: name, version, cell, node and
  point counts, the SHA-256 of the table file and the package's provenance. Law cards refuse
  checkpoints; for every other configuration the unset key leaves the checkpoint hashes as
  they were before it existed.

### On a wedge

```yaml
allow_experimental: true
mesh:
  file: part.inp          # .inp or .msh
  element_type: wedge6    # experimental
  table_element: wedge6   # an installed table whose cell is the 6-node wedge
boundary_conditions:
  loads:
    - {type: pressure, region: top, value: 1.0e6}   # a face set or a node set
```

- `element_type: wedge6` needs `mesh.table_element` naming an installed wedge table; a wedge
  table with any other `element_type`, and `wedge6` with a table of another cell, are refused.
  Both are experimental. The default integration is the table's (`full`).
- The mesh holds wedges only. meshio 5.3 gives the wedges of `.inp` and `.msh` (2.2 and 4.1)
  files in the Abaqus order (base counter-clockwise seen from the top), whatever order the
  file has; this is pinned per format by a test. The regions of the Law card are Abaqus
  element sets or Gmsh physical volumes, named or not (`gmsh:physical:<tag>`), with IDs from
  their names, others in the order in which `$PhysicalNames` lists them (the same in 2.2 and
  4.1); `gmsh:bounding_entities` is no set. The capability inspection reports the same IDs.
  `.vtk` and `.vtu` files carry no element sets and are refused at validation. The reader
  then puts each cell in the table's node order, matched by the reference coordinates of the
  nodes, so a table with its nodes in any order gets them right. Other formats are refused
  before reading.
- Inverted elements (`det J < 0`) and degenerate ones (`det J` at most 1e-10 times the cube of
  the longest edge) anywhere in the element are refused, numbered from 0 in file order. The
  smallest `det J` is exact: at a fixed height it is linear over the triangle, so it lies on a
  vertical edge, where it is a quadratic in `zeta`. Only the columns of each row move: element numbers and node, element and side sets
  stay. A side set with triangles and quadrilaterals is kept per face type.
- The explicit step uses for each element `h_e = 2 c / omega_e` of the free element with its
  HRZ-lumped mass and table stiffness, the larger value over the two ends of the Poisson range
  at a fixed P-wave modulus, which bounds every Poisson ratio between them. The step is then
  `min(cfl_factor, 0.9 r) h_min / c`, with `r` the measured Courant number of the assembled
  mesh, as for HEX8. An element whose node count has no known length raises.
- A pressure load, explicit or quasi-static, names a face set of the file (`S3` and `S4`
  elements of an `.inp` file, triangles and quadrilaterals of a physical surface group of a
  `.msh` file, or both) or a node set. A physical group of Gmsh 4.1 without a name is the set
  `gmsh:physical:<tag>`; Gmsh 2.2 names its groups by number unless `$PhysicalNames` gives
  them a name. A face set satisfies a pressure load only: a Dirichlet condition or another
  load on the same name needs a node set and is refused otherwise. The node order of the file's faces is not used: each face is looked up among the
  faces of the table (`faces.tri3`, `faces.quad4`) by its nodes, and takes the order of the
  one wedge it bounds, whose faces the table lists counter-clockwise seen from outside, so a
  positive pressure pushes into the body. A face of no wedge, an inner face of two wedges and
  a face listed twice are refused by name. On a node set every boundary face whose nodes
  are all in the set is loaded, as for HEX8, so a set may load more faces than were meant
  (the strips of a surface and the faces between them, say); use a face set whenever the
  surface is not the whole of what its nodes enclose. A node set is refused when no such
  face exists, when a node of the set lies on none of them, and when the faces are
  ambiguous: a selected face with every corner on a crease of the selection (two selected
  faces whose normals differ by more than 45 degrees), as when the set holds two sides of a
  block that meet at an edge. The check cannot tell intent in general, so name a face set
  then too. The
  case check of the capability tools reports the same refusals before a run. The load
  follows the deformation, as the HEX8 pressure does: it acts on the current faces, also
  in small strain. A triangle takes `-p A / 3` at each node (its centroid rule, exact since
  the normal of a flat triangle is constant); a quadrilateral uses 2 x 2 Gauss points, exact
  for every bilinear face, flat or warped, since `N_a (x_xi x x_eta)` is of degree 2 in each
  variable. Quasi-statics get the consistent load tangent from the same rules (its diagonal
  is zero).
- Output in both formats. The VTU dump writes VTK cell type 13 (`VTK_WEDGE`) with each
  cell's nodes in the order of the table's `vtk.permutation` (position `i` holds the table's
  node `permutation[i]`), and records the table's point rule (`quadrature`: points, weights,
  `N` and `dN` for the nodes in the order of the written connectivity), which `tifem-to-vtu`
  uses for SPR, the point cloud and the cell averages. Each field records whether it lives
  at the nodes, the elements or the points (`location` in the step's `meta.json`), and the
  converter and the run summary place it by that record. The cell average of a point field
  is its volume average over the element, each point weighed by its weight times `|det J|`
  on the undeformed mesh; the run summary averages over the body the same way.
- The tables hold VTK's wedge order from VTK 9.7 on, which is Abaqus's: the right-hand normal
  of the triangle `0, 1, 2` points towards the other triangle, and the permutation of the
  example table is the identity. Before 9.7 VTK took the first triangle the other way round
  (`[0, 2, 1, 3, 5, 4]` from the Abaqus order). A file carries no mark of the order and no
  reader converts it. Programs built on VTK 9.6 or older, and meshio 5.3, therefore see the
  wedges of these files with negative volumes and inward faces; values at the nodes and in
  the cells are not affected. The check of a table refuses the old order.
- Refused at validation, each with its own message: any card other than Law; heat-flux and
  radiation loads (they read hexahedron faces); mixed meshes; contact and rollers;
  cohesive and pre-crack blocks; damage and erosion; heating and phase field; decomposed runs;
  element dumps; reduced integration, hourglass control and F-bar; the
  total-Lagrangian formulation; f32. Nodal tractions and body forces run.

## Verification

`libs/ticonstit/tests/unit/user_law/` checks the law against independent numpy references
(`tests/_helpers/chaboche_reference.py`) and closed forms: elastic shear, the hydrostatic
step, first yield in uniaxial stress and strain, the monotonic curve and reverse yield,
equal backward-Euler increments, the stabilised symmetric cycle, ratchetting, the Prager
limit, agreement with the Voce J2 route when every `C_i` is zero, one to four backstresses
on a nonproportional path, failure handling and kernel reuse.
`test_chaboche_tangent.py` checks `C_alg` against fourth-order central differences of
`update`, and against an independent 3x3-tensor code that differentiates the full
backward-Euler system by complex step (`tests/_helpers/chaboche_tangent_reference.py`). The
cases are monotonic loading, reversal, nonproportional loading with preload for one to four
backstresses, Prager, `C_i = 0`, a large step and a step that only just yields. With every
`C_i = 0` it equals `j2_consistent_tangent` of the Voce J2 route. `test_radius.py` runs a
hand-written Swift radius with 0, 1, 2 and 4 backstresses against the same references (stress,
state, tangent), breaks each run-time condition of the radius in every function of the map,
and runs `Chaboche` without backstresses; `test_ops.py` checks the tensor operations.
`test_packages.py` installs packages into temporary folders: discovery, refusals, no package
code before `build`, provenance, and a Voce radius from a package against `Chaboche` (1e-10 in
stress, state and tangent). `test_check_command.py` runs the check on good and broken packages
and installs the template outside the repository.
`test_chaboche_tangent.py` also checks the
symmetry of `M C_alg` (non-symmetric on nonproportional paths, symmetric on radial ones),
the quadratic convergence of Newton on a stress-controlled point, and that the elastic,
on-surface and failure cases return `C`.

`apps/tifem/tests/integration/manager/test_user_law_explicit.py` runs the tifem route
through the manager and the explicit strategy: a HEX8 under homogeneous cyclic strain equals
the material-point driver, a card with every `C_i = 0` equals the Voce J2 explicit route,
the internal force of a distorted patch equals an independent NumPy assembly from the point
stresses, a repeated force evaluation is bitwise identical and commits nothing, a failed
point stops the step (and the start acceleration) before the commit and is named, new rows
reuse the compiled kernels, and a free bar keeps its momentum to round-off and, below
yield, the scheme's energy. `apps/tifem/tests/unit/config/test_user_law_card.py` and
`apps/tifem/tests/unit/factories/test_user_law_route.py` check the card, its refusals
and its routing.

`apps/tifem/tests/integration/manager/test_user_law_restart.py` stops runs at a checkpoint
and restarts them; every restarted run ends with the bytes of the uninterrupted run on a
Mac's CPU, in the nodal fields, the point stress and strain and the law's committed and
trial state. Right after a load every field the checkpoint restores, the trial state, the
point stress and strain and the status have the bytes they had at the save. Covered:
explicit and quasi-static Chaboche on a cyclic path with the checkpoint inside plastic flow
after a reversal, two restarts in a row and a restart from an older checkpoint; the
installed one-unknown Chaboche (`local_residual/1`) on both routes; the table HEX8 on both
routes; wedges under a follower pressure on both routes; a quasi-static checkpoint written
while the cut-back holds a shorter step; a law that declares rate dependence (explicit); a
velocity ramp with `after_ramp: release`, restarted at the steps that land on its ends,
inside it and after the release; a restarted run with `output.mode: time_interval` writes
at the steps of the uninterrupted run. A checkpoint of another law, another version,
another layout, a changed package file, a changed parameter, a nonfinite or a missing state
field, layout version 1, or a node set with one node fewer under the same name (for a
prescribed displacement and for a pressure) is refused by name, with the live state
unchanged; another nw-ticonstit version logs a warning and restarts. A checkpoint is not
written after `set_rows` changed the law row or the density, nor with a nonfinite state,
which leaves the earlier checkpoints as they were. The production identity of a Law card
has the entries of an elastic card's with the same values outside the material, plus
`user_law` and `boundary_bindings`. For the explicit retry a test law reports status 1
above a strain increment or a step size: the run equals bitwise a run that took the same
short steps without failing, also when the failed attempt crossed a release time or landed
on a ramp end that the short step does not reach, and when a constant condition after a ramp
holds the DOFs at the start of a repeated first step (displacement and velocity);
`max_cuts` and `dt_min` are kept and the message names element and point; status 2 and 3,
also beside points of status 1, and status 1 without cut-back, stop the run at once with the
committed values unchanged; two releasing conditions that share a mask copy it once; a run
without a failed step has the same bits with and without cut-back.

`apps/tifem/tests/integration/manager/test_user_law_quasi_static.py` runs the quasi-static
route. Outside the failure tests every step it runs must converge. In the cyclic
uniaxial comparison, the quadratic-convergence run, the one-update-per-step run and the
cut-back runs (the run that is cut back, not its reference), every step is also checked
against the Newton tolerance: the residual the solver reports, and an independent NumPy
assembly of the accepted point stresses over the free degrees of freedom (with 64 eps of
the absolute force allowed for its own round-off). The other runs check convergence
only. Full runs through `manager.run()` with `total / dt` of 0.3 / 0.1, 0.7 / 0.1 and
1 / (1/93), and with `n_steps: 5` beside `dt: 0.1`, take 3, 7, 93 and 5 steps, the last
ending on `total` exactly. Measured on a Mac's CPU (f64):

| Check | Result |
|---|---|
| assembled `K v` against fourth-order central differences of the assembled internal force, 2 x 2 x 2 distorted elements, every point loading plastically after tension then shear, all degrees of freedom | 2.4e-12 relative (test bound 1e-9); `b . K a` and `a . K b` differ by 2.4e-3 relative |
| one HEX8 under cyclic uniaxial stress (three symmetry planes, axial strain +-0.4 %, two reversals) against `run_uniaxial_stress`, preconditioner `diagonal` and `none` | stress 3.4e-11, `p` 1.3e-12, backstress 1.9e-12 with either (test bound 1e-9) |
| Newton on the distorted block in four steps, no load predictor or line search | 4 or 5 iterations per step; order of the last pair of residuals above the round-off floor (64 eps of the absolute internal force) 1.82, 2.00, 1.95, 1.97 (test bound 1.8) |
| every `C_i = 0`, and `backstress: []`, against the Voce J2 quasi-static route, same mesh and path | displacement 3.6e-12, stress 2.8e-12 (test bound 1e-8) |
| a point that fails inside a step (a test law refusing large plastic increments), a failure injected in the load predictor, and a Newton solve reported stagnated: cut-back from the committed values, against half the step from the start | one failed attempt each, committed values unchanged by it; state, stress, strain and displacement within 2e-15 (test bound 1e-10) |
| the same failures, a tangent-only failure and nonfinite results with the cut-back off | the run stops; committed values, displacement, point stress, strain and trial state equal those at the start of the step; the error names element, point and status |
| a law reporting success with a NaN stress, state or tangent, and a NaN displacement | status 3 at the points, flag raised by the force or the tangent evaluation as applicable |
| committed values after steps of five Newton iterations against one law update from the previous committed values, with the strain increment rebuilt from the displacements in NumPy | 4.6e-15; committed strain against the NumPy strain 8.9e-16 (test bounds 1e-10 and 1e-12) |

The file also checks every refusal by its message, and that an explicit run reproduces the
stress and `p` of one point of a stored run to 1e-12 relative and allocates no tangent
storage.

`libs/ticonstit/tests/unit/user_law/test_element_table.py` reads the example tables, rebuilds
their values from the basis, and refuses a wrong gradient, a wrong basis, a missing or unknown
key, unreadable bytes, a changed file, a reserved name. The tifem tests take the example
`hex8_table` (the class HEX8's nodes and 2x2x2 rule, its points in another order) and compare
it with the class HEX8 after mapping its points to the class's. Measured on a Mac's CPU (f64):

| Check | Result |
|---|---|
| point tables `N`, `dN`, points and weights; `N` and `dN` at 16 random points and the nodes; Jacobians on a distorted element (`unit/elements/test_table_element.py`) | equal to 1e-15 (test bound) |
| HRZ lumped mass and internal force on a distorted 2 x 2 x 1 patch with plastic and elastic points (`test_table_element_explicit.py`) | 1.9e-16 and 2.0e-16 relative (test bound 1e-13) |
| element tangents in a nonproportional plastic state, 2 x 2 x 2 distorted elements, and the elastic tangent (`test_table_element_quasi_static.py`) | 3.5e-16 and 2.2e-16 (test bound 1e-12); six zero-energy modes per element |
| explicit cyclic run on the distorted patch, 300 steps | displacement 2.1e-16, stress 7.8e-16, `p` 1.3e-15 (test bound 1e-12) |
| quasi-static nonproportional run on the distorted block, free middle nodes, 6 steps | displacement 2.1e-16, stress 6.0e-16, `p` 4.3e-16 (test bound 1e-10) |
| demo 31, explicit (800 steps) and quasi-static (80 steps), final state and every written step | explicit identical; quasi-static displacement 3.1e-15, stress 5.8e-16, written steps 9.8e-16 (test bound 1e-12) |

`unit/config/test_user_law_card.py` checks each refusal of `mesh.table_element` by its message,
and `unit/io/test_checkpoint_restart.py` that a configuration without the key keeps the
checkpoint hashes it had before the key existed.

The wedge tests use the example `wedge6` table (Abaqus node order, a 3 x 2 point rule for mass
and stiffness), which equals an independent closed-form evaluation and passes the static check.
`apps/tifem/tests/unit/mesh/test_wedge_mesh_files.py` writes files of known geometry by hand
in each format and checks the order, the sets and the refusals;
`unit/config/test_wedge_config.py` checks every refusal by its message;
`unit/time_integration/test_wedge_stable_length.py` and
`integration/manager/test_wedge_explicit.py` check the step against the exact limit of an
independent dense assembly; `integration/manager/test_wedge_quasi_static.py` runs the
remaining checks. Measured on a Mac's CPU (f64):

| Check | Result |
|---|---|
| step at `cfl_factor: 1` against the exact `2 / omega_max` of the assembled mesh, 3 x 3 x 2 bricks of regular, flat (1:10), tall (10:1), sheared, small-angle (about 9 degrees) and distorted wedges, `nu` 0, 0.3, 0.45 | length alone 0.6381 to 0.9865; the step the strategy takes 0.6706 to 0.8920 (test bound below 1) |
| measured Courant number of the assembled mesh against the exact one, same meshes | 0.9895 to 0.9911 of it, never above (test bound 0.97 to 1) |
| free-element bound of the device kernel against the largest element eigenvalue | at or above it, within the test bound of 5 % |
| lumped mass against `rho V` and against an independent HRZ lumping per node, distorted mesh | 5.3e-16 (test bound 1e-13) |
| free bar of 16 wedges, 400 steps | momentum 6.5e-16 and 1.0e-15; energy drift below yield 9.1e-15 (test bounds 1e-12, 1e-10); with plastic flow the energy never rises by more than 7.8e-16 |
| explicit cyclic homogeneous strain, one distorted wedge and a distorted 2 x 2 x 1 mesh, against `run_strain_path` | stress 4.1e-14, `p` 7.8e-15, backstress 4.0e-16 (test bound 1e-9) |
| patch test, distorted 3 x 3 x 3 bricks: linear displacement everywhere; and solved from the boundary values | strain and stress 2.2e-15, inner force 1.0e-15; solved: displacement 2.1e-15, strain 1.5e-14, stress 1.5e-14 (test bound 1e-12) |
| elastic tangent of distorted elements against a NumPy integration; zero modes | 1.3e-15; six zero eigenvalues up to 4.1e-16 of the largest entry, the seventh at least 7.1e-2 |
| `K v` against fourth-order central differences of the internal force, distorted 2 x 2 x 2 bricks, every point loading plastically after tension then shear | 1.8e-12 (test bound 1e-9); `b . K a` and `a . K b` differ by 1.0e-3 |
| quasi-static cyclic uniaxial stress, one wedge (slanted face free) and 2 x 2 x 2 bricks, against `run_uniaxial_stress` | stress 4.5e-11, `p` 3.2e-12, backstress 3.1e-12 at most (test bound 1e-9) |
| smooth elastic solution `u = eps L grad(phi)`, `phi` harmonic, largest strain 1e-3, on a smoothly distorted cube, n = 2, 4, 8, 16 | L2 rates 1.85, 1.93, 1.98; energy rates 1.01, 1.01, 1.00 |
| cantilever 10:1, wedges and HEX8 on the same nodes, 1 to 8 elements through the height | tip deflections extrapolate to -2.0048e-5 and -2.0043e-5 m (gap 2.2e-4, test bound 1e-3); Euler-Bernoulli -2.0000e-5 m, exceeded by 0.24 % and 0.22 % (test bound 0.77 %, Timoshenko's shear share) |

Pressure and output on wedges: `unit/bc_loads/test_wedge_face_pressure.py` checks the face
lookup, the refusals and the load against an independent NumPy evaluation of area vectors;
`integration/manager/test_wedge_pressure.py` runs it through the manager;
`integration/manager/test_wedge_vtu_output.py` reads the written files back with meshio and
pyvista, for the example table and for the same wedge numbered from another corner (so its
`vtk.permutation` differs); `capabilities/test_wedge_capabilities.py` checks the case check,
the mesh inspection and the run summary. Measured on a Mac's CPU (f64):

| Check | Result |
|---|---|
| total force and moment about a point against `-p` times the area vectors and their moments, distorted 3 x 2 x 2 bricks: triangles, quadrilaterals (two sides) and a mixed set of three sides | force 9.9e-18, 6.0e-16, 4.2e-16; moment 1.6e-16, 1.9e-16, 5.5e-16 (test bound 1e-12) |
| faces written in reverse and rotated order in the file | the same nodal forces (test bound 1e-15) |
| closed surface (all six sides) under uniform pressure | force 5.0e-17, moment 6.9e-18 of the sums (test bound 1e-14) |
| load tangent against central differences of the force, distorted and displaced | 1.1e-12 (test bound 1e-8); its diagonal is zero |
| quasi-static 2 x 2 x 2 distorted block, pressure on a face set at the top (written reversed), a face set at the bottom and a node set on a side, 2 steps | stress uniform to 1.4e-11 and equal to the homogeneous follower solution to 1.5e-11 (test bound 1e-10); a load on the reference area would be off by 1.0e-4 |
| explicit free body, mixed face set of three sides, ramped pressure, 200 steps, largest displacement 0.21 of a brick edge | momentum against the trapezoidal impulse of the current area vectors 3.6e-15 (test bound 1e-12) |
| dump and conversion of distorted wedges, both tables | VTK type 13, all volumes positive, summing to the body's; meshio gives back the Abaqus connectivity exactly; points at their integration points; a linear point field recovered by SPR at every node of two wedges or more to 9.5e-7 (single precision dump; test bound 1e-5) |
| quasi-static patch test from a config file, default output, both tables | displacement exact to single precision; uniform stress in the VTU against `C : eps` 3.0e-8 (test bound 2e-6) |
| explicit plastic bar from a config file, default output, both tables | `p` far from uniform; the dumped `p` and the VTU cell average equal the values in memory to single precision |
| run summary of distorted wedges with one value per wedge | volume average against exact volumes 7.7e-9 (test bound 1e-6, single precision); the plain mean differs |
| run summary of a quasi-static wedge run under pressure on three sides | volume, element count; mean stress -9.996e7 Pa for a pressure of 1e8 Pa (the follower load on the shrunk faces; test bound 1e-3) |
