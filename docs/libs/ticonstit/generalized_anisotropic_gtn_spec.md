# Generalized anisotropic GTN — specification

Status: **normative specification** of the generalized anisotropic GTN model.
Every clause is normative unless it is explicitly marked *note*. The
implementation lives in `ticonstit.GTN`:

| Part of the specification | Module |
|---|---|
| Potential and its partials | `GTN/generalized_anisotropic.py` |
| Full stress-space return | `GTN/generalized_stress_return.py` |
| Implicit-function tangent | `GTN/generalized_tangent.py` |
| Tangent-free (explicit) path | `GTN/generalized_explicit.py` |
| Phase-field composition | `GTN/generalized_phase_field.py` |
| Palettes and orientation | `GTN/generalized_palette.py` |

Six choices of this specification differ from the classical `GTN_Uni` closure
and are stated where they apply:

- **A.** The zero-rate trial gate `S_trial = R H(0) Q = static_yield`
  ([§ 4.3](#43-elastic-trial-strength-defect-a-resolution)).
- **B.** The earliest-crossing forward march
  ([§ 10.5](#105-physical-void-failure-earliest-crossing-localization-defect-b-resolution)).
- **C.** The stress-nucleation term `B max(D, 0)`, additive to the untouched
  `isnuc`/`chi_max` gate ([§ 5.2](#52-residuals)).
- **D.** The failure target `fstar_fail`, with the probe's own `f` committed;
  pinning to `ff` and deletion are application-owned
  ([§ 10.5](#105-physical-void-failure-earliest-crossing-localization-defect-b-resolution)).
- **E.** The 64-eps porosity band as a second, reported projection
  ([§ 5.5](#55-newton-iteration)).
- **F.** Localization is also entered after a non-converged full step
  ([§ 10.5](#105-physical-void-failure-earliest-crossing-localization-defect-b-resolution)).

The oracle is
`libs/ticonstit/tests/unit/gtn/test_generalized_gtn_spec_oracle.py`; the device
implementation is held to it by
`libs/ticonstit/tests/unit/gtn/test_generalized_stress_return.py`.

## 1. Scope and non-goals

In scope: a porous (Gurson–Tvergaard–Needleman) potential whose matrix
equivalent stress is an arbitrary registered, pressure-insensitive,
possibly asymmetric anisotropic criterion (Hill48, Yld2004-18p,
Yld2011-27p, Nixon J2–J3, ...), integrated by a **full six-stress
coupled return** with porosity, nucleation, Nahshon–Hutchinson (NH) shear
damage, a separable rate/temperature hardening carrier, coefficient-knot
splitting, physical void failure, and an exact algorithmic tangent.

Non-goals:

- The optimized J2 GTN fast path (`ticonstit/GTN_Uni.py`, Aravas
  two-scalar unknowns, radial reconstruction) is unchanged and is **not**
  reused for anisotropic flow. No J2 radial return, no Aravas
  `(dEp, dEq)` reduction, no renamed scalar invariant.
- The ordinary associative anisotropic block
  (`bricks/anisotropic_plasticity.py`) is not made secretly porous.
- No temperature update inside the core return: the core is isothermal and the
  registered brick applies the adiabatic rise after it ([§ 4.4](#44-plastic-work)).
- No element deletion (application-owned; the core only reports failure).
- No new material family, no application constitutive logic, no edits to
  generated laws.

## 2. Conventions

### 2.1 Voigt order and metric

All stresses and strains are **raw tensorial Voigt** six-vectors in the
order `(xx, yy, zz, xy, xz, yz)`; shear strain slots hold the tensor
component `eps_xy`, never the engineering `gamma_xy = 2 eps_xy`.

```
G = diag(1, 1, 1, 2, 2, 2)
a : b = a^T G b                 (full tensor double contraction)
delta = (1, 1, 1, 0, 0, 0)^T    (raw vector of the identity tensor)
m     = delta / 3
P     = I6 - delta delta^T / 3  (deviatoric projector, raw coordinates)
```

`G P = P^T G`, so `s : x = s^T G x` for any deviator `s`.

### 2.2 Pressure convention

```
p = tr(sigma) / 3 = m^T sigma          (tension positive)
s = P sigma = sigma - p delta          (deviator)
q_VM = sqrt( (3/2) s^T G s )           (von Mises equivalent stress)
J2 = (1/2) s^T G s,  J3 = det(s_3x3)
```

This is the only canonical convention. The compression-positive alias
`p_c = -p` may appear only if *every* dependent quantity (the `cosh`
argument, `Phi_p`, `dp/dsigma = m^T`, the stress-nucleation argument
`S + p`, the return signs, and the phase-field tension test) is transformed
together. A partial substitution is forbidden (oracle mutation
`partial_p_minus_mean`).

### 2.3 Elastic operator (Pattern-1 to raw)

The configured `C_voigt` is the unrotated **material-frame Pattern-1**
(engineering-shear) stiffness: `sigma_raw = C_voigt eps_eng` with
`eps_eng = G eps_raw`. At construction the material block forms the
raw (Pattern-2) operator once:

```
C_raw = C_voigt G          (doubles the three shear columns)
```

**Single source.** `C_raw` is obtained exactly once from
`bricks.anisotropic_plasticity.build_raw_voigt_elastic_matrix(elastic)`,
which consumes the elastic carrier's `raw_voigt_matrix()` and checks
`G`-metric symmetry and positive definiteness of `G C_raw`. The Pattern-1
lift `C_voigt G` happens inside that carrier's `raw_voigt_matrix()` and
nowhere else; the generalized block never multiplies by `G` again.

Every trial-stress, residual, Jacobian and tangent equation below uses
`C_raw`. `C_voigt @ eps_raw` is forbidden (oracle mutation
`direct_pattern1_contraction`).

### 2.4 Criterion contract

The matrix criterion is evaluated in the material frame on the signed
stress:

```
(q, n, Hn, q_alpha, n_alpha) = criterion.value_grad_hess(sigma, alpha, params)
```

- `q(sigma, alpha) >= 0`, positively homogeneous of degree one in `sigma`
  (`q = 0` only at the apex, which is detected from the returned `q`; there
  the returned `n` and `Hn` are discarded, [§ 7.4](#74-one-sided-semismooth-points-and-tangent_ok)),
  pressure-insensitive: `q(sigma + c delta) = q(sigma)`.
- `n` is the **tensor gradient**: `dq = n : dsigma = n^T G dsigma`, i.e.
  `n_i = (1/G_ii) dq/dsigma_i`. Euler: `sigma : n = q`. Pressure
  insensitivity: `delta^T n = 0`.
- `Hn` (the criterion output named `H` in the brick contract; renamed here
  to avoid a clash with the rate factor) has columns
  `Hn[:, j] = dn/dsigma_j` with respect to **raw** stress coordinates. It is
  generally not symmetric (`G Hn` is), and it must **never** be
  post-symmetrized (oracle mutation `hessian_symmetrization`).
- `q_alpha = dq/dalpha`, `n_alpha = dn/dalpha` (non-zero only for
  criteria with `alpha`-dependent coefficients; frozen to one segment, see
  [§ 8](#8-coefficient-knot-splitting-nixon-policy)).
- Name mapping to `criteria/base.CriterionDeviceContract`
  (`value_grad_hess_returns = (q, n, H_ss, q_p, n_p)`): `Hn = H_ss`,
  `q_alpha = q_p`, `n_alpha = n_p`.
- Trait `squared_form: bool = False` (new; `CriterionTraits` bools carry no
  `has_` prefix: `pressure_insensitive`, `associative`, `evolving`,
  `asymmetric`). `True` declares that `q^2` is smooth at `q = 0` and that
  the criterion provides `g2 = d(q^2)/dsigma` (tensor gradient) and
  `H2 = dg2/dsigma_raw`; used only at the apex ([§ 7.4](#74-one-sided-semismooth-points-and-tangent_ok)).

Strength differential is intrinsic to the signed stress supplied to an
asymmetric criterion. No absolute value, tension/compression averaging,
J2 substitution or separate sign branch is permitted (oracle mutations
`removed_strength_differential` — the averaging applied inside the
criterion evaluation of the return — and `j2_replacement`).

### 2.5 Frames and ownership

The criterion and the generalized GTN core operate in the **material
frame**. The application orientation owner pulls the global stress and
strain increment into the material frame exactly once, calls the core with
material-frame `C_raw`, and pushes stress and tangent action back exactly
once. Raw stress and raw strain components rotate with the same 6x6 matrix
`T(Rot)` (both are tensor components), so `C_raw' = T C_raw T^-1`.
Neither core nor consumer rotates or bakes the configured stiffness;
orientation is not constitutive state (oracle mutations `double_rotation`:
the consumer pulls back twice; `embedded_rotation`: the core holds a
pre-rotated `C_raw`/criterion while the consumer also pulls back).

For finite strain the consumer supplies the corotated (objective) Cauchy
stress and strain increment in that frame; the phase-field split acts on the
spatial Cauchy/Kirchhoff stress before any PK2 pull-back ([§ 9](#9-phase-field-composition-order)).

## 3. Potential and parameters

### 3.1 Potential

With matrix equivalent stress `q`, mean stress `p`, matrix strength `S`
([§ 4](#4-matrix-strength)) and true porosity `f`:

```
fstar = fstar(f)                      (§ 3.2)
a     = 3 q2 p / (2 S)
Phi(q, p, S, f) = (q/S)^2 + 2 q1 fstar cosh(a) - (1 + q3 fstar^2),   q3 = q1^2
```

`q3 = q1^2` is frozen. An explicitly configured `q3` must satisfy
`|q3 - q1^2| <= 1e-12 max(1, q1^2)`, otherwise configuration is rejected;
an inconsistent `q3` is never consumed (oracle mutations `q3_not_q1sq`,
`q3_validation`). This preserves `Phi(0, 0, S, f) = -(1 - q1 fstar)^2`,
which vanishes at the coalescence endpoint `fstar_u = 1/q1`.

### 3.2 Effective porosity

```
fstar_u = 1/q1
Xk      = (fstar_u - fc) / (ff - fc)        (precomputed from the same
                                              per-material/palette tuple as
                                              q1, fc, ff)

f <= fc :  fstar = f,                  fstar' = 1
f >  fc :  fstar = fc + Xk (f - fc),   fstar' = Xk
fstar'' = 0 on both branches
```

The branch test is the strict `f > fc` of `GTN/fstar_models.py`. The
accelerated branch applies to every **live** candidate `f > fc`, including
a Newton candidate that overshoots `ff`; it is not silently capped. Then
`fstar(ff) = fstar_u` and `Xk > 0` because `1/q1 > fc` is required. The
value is continuous at `fc`; the derivative is one-sided there
([§ 7.4](#74-one-sided-semismooth-points-and-tangent_ok)). An already failed
state executes no return and reports its committed `fstar`, which is within
`tol_f` of `fstar_fail` (possibly slightly below it,
[§ 10.5](#105-physical-void-failure-earliest-crossing-localization-defect-b-resolution)).

### 3.3 First and second partials

With `ch = cosh(a)`, `sh = sinh(a)` and `fstar' = dfstar/df`:

| Partial | Formula |
|---|---|
| `Phi_q` | `2 q / S^2` |
| `Phi_p` | `3 q1 q2 fstar sh / S` |
| `Phi_S` | `-2 q^2 / S^3 - 2 q1 fstar a sh / S` |
| `Phi_f` | `(2 q1 ch - 2 q1^2 fstar) fstar'` |
| `Phi_qq` | `2 / S^2` |
| `Phi_qp` | `0` |
| `Phi_qS` | `-4 q / S^3` |
| `Phi_qf` | `0` |
| `Phi_pp` | `(9/2) q1 q2^2 fstar ch / S^2` |
| `Phi_pS` | `-3 q1 q2 fstar (a ch + sh) / S^2` |
| `Phi_pf` | `3 q1 q2 fstar' sh / S` |
| `Phi_SS` | `6 q^2 / S^4 + 2 q1 fstar (a^2 ch + 2 a sh) / S^2` |
| `Phi_Sf` | `-2 q1 fstar' a sh / S` |
| `Phi_ff` | `-2 q1^2 fstar'^2` |

`q2 = 0` gives `Phi_p = Phi_pp = Phi_pS = Phi_pf = 0`: hydrostatic
associated flow vanishes.

### 3.4 Cosh guard

`|a| <= a_max = 0.9 ln(max_float)` of the active dtype (`a_max ~ 638.8`
in f64, `~ 79.8` in f32) is an admissibility bound, not a clamp: a candidate
with `fstar > 0` and `|a| > a_max` is inadmissible (the globalization must
reject it), and a step that cannot stay inside the band is a numerical
failure. When `fstar = 0` the `cosh` term is multiplied by zero and the
check is skipped. No clamped value or clamped derivative is ever used
inside the generalized return.

*Note:* the existing hooks (`GTN/porous_potential.py`, `COSH_ARG_MAX = 200`)
clamp the argument and expose only first partials (`Phi`, `dPhi`); the
generalized potential (`GTN/generalized_anisotropic.py`) does not reuse them
and provides the § 3.3 second partials without the clamp.

## 4. Matrix strength

### 4.1 Separable carrier contract

```
S(alpha, alphadot, T, w_s) = R(alpha, w_s) H(alphadot) Q(T)
```

The hardening carrier's `eval_components(alpha, alphadot, T, w_s)` returns
`(R, H, Q, R_alpha, H_alphadot, Q_T)`, and the strength is formed in the
fixed product order `S = (R * H) * Q` (the order of `static_yield`), so the
two paths below agree bit for bit. The phase-field strength scale `w_s`
enters only through the existing `yield_scale` argument of `R`. The core step is
isothermal: `T = T_n` throughout and the core returns `T_(n+1) = T_n`; the
registered brick may then apply the adiabatic rise of [§ 4.4](#44-plastic-work),
whose softening acts on the next step (one-step lag).

`H` is floored and its derivative is the derivative of the floored law
(as for the Nixon criterion, issue #760):

```
H(alphadot)          = (max(alphadot, rate_floor) / edot0)^m
H_alphadot(alphadot) = 0                          if alphadot <  rate_floor
                     = m H(alphadot) / alphadot   if alphadot >= rate_floor
                                                  (right derivative at equality)
m = 0  =>  H == 1, H_alphadot == 0
```

The power-law form above is the rate factor of the Voce, PowerLawModel and
PowerLawSimp carriers (`GeneralizedPowerLawHardening`, default
`rate_floor = 1e-12 edot0`). Any other separable carrier is adapted through its
own `eval_components` (`GeneralizedCarrierHardening`): `H` and `H_alphadot` are the
carrier's own, evaluated at `max(alphadot, rate_floor)`, with `H_alphadot = 0`
below the floor and the right derivative at it. Johnson–Cook
(`H = 1 + C ln(alphadot/edot0)`) uses `rate_floor = edot0`: no rate effect below
the reference rate, so `H >= 1` and `H(0) = 1`; in a palette each Johnson–Cook
row has its own `edot0` as floor. Construction refuses a carrier, and a palette a
row, whose `H(rate_floor)` is not finite and positive.

### 4.2 Plastic candidate

For a plastic piece of duration `dt_k` starting at `alpha_0`:

```
alpha    = alpha_0 + Delta_alpha
alphadot = Delta_alpha / dt_k
S        = R(alpha, w_s) H(alphadot) Q(T_n)
S_alpha  = R_alpha H Q                     (explicit alpha, rate held)
S_r      = R H_alphadot Q                  (d S / d alphadot)
S_alpha_total = dS/dDelta_alpha = S_alpha + S_r / dt_k
```

For an unsplit step `dt_k = dt` and `S_alpha_total = R_alpha H Q + R H_alphadot Q / dt`.

### 4.3 Elastic-trial strength (defect A resolution)

The elastic trial uses the **zero-increment flow resistance**, which is the
hardening carrier's `static_yield`:

```
S_trial = R(alpha_n, w_s) H(0) Q(T_n) = S(alpha_n, alphadot = 0, T_n, w_s)
        = hardening.static_yield(alpha_n, T_n, w_s)[0]
```

where `H(0) = (rate_floor / edot0)^m` is the clamped rate factor at zero
plastic rate. Elastic success commits `alphadot_(n+1) = 0`. The next step
reconstructs the committed old strength by the mandatory rule

```
S_n = hardening.static_yield(alpha_n, T_n, w_s)[0]     if alphadot_n <= rate_floor
S_n = (R(alpha_n, w_s) * H(alphadot_n)) * Q(T_n)       otherwise (eval_components)
```

so after an elastic step `S_n` is the very `static_yield` value that
classified that step.

**Invariant (normative, elastic steps):** *after an elastic step, the
`chi_(n+1) = S_trial + p_trial` recorded for the peak detector equals the
`S_n + p_n` reconstructed at the next step*, for fixed `(T, w_s)`. With the
rule above this holds by construction; an implementation must additionally
keep `static_yield` and the `eval_components` product `(R H(0)) Q`
bitwise equal (the oracle checks the two code paths against each other for
`H(0) < 1`, `m = 0`, and `rate_floor = edot0` with `m > 0`).

Because `H` is floored, `S(alpha_n, alphadot, ...) = S_trial` for every
`0 <= alphadot <= rate_floor`, so the gate is the `lambda -> 0+` limit of
the plastic branch and the multiplier is continuous at first yield.

KKT meaning for the two admissible carrier classes:

- `H(0) = 1` (`m = 0`, or `rate_floor = edot0` with any `m`): the gate is
  `Phi(q, p, R Q, f) <= 0`; with `m > 0` the plastic branch is still
  rate-dependent above the floor.
- `H(0) < 1` (`m > 0`, `rate_floor < edot0`): consistency-viscoplastic
  matrix; the elastic domain is the *zero-rate* surface
  `Phi(q, p, R H(0) Q, f) <= 0`, smaller than the reference-rate surface
  `R Q`. A trial between the two surfaces is plastic; its return finds a
  positive rate whose overstress `H(alphadot) > H(0)` restores `Phi = 0`.
  Using `R Q` for the gate would commit elastic states outside the
  zero-rate surface (oracle mutation `reference_rate_gate`).
- `H(0) > 1` (`rate_floor > edot0`) is admissible by the same rule.

### 4.4 Plastic work

```
Delta W_p = sigma : Delta eps_p = (1 - f) S Delta_alpha >= 0     (per piece)
W_(n+1)   = W_n + sum_pieces (1 - f_k) S_k Delta_alpha_k         (on success only)
```

Dissipation: `psi = sigma : N = Phi_q q + Phi_p p` with `Phi_q q = 2 q^2/S^2 >= 0`
and `Phi_p p = 3 q1 q2 fstar sinh(a) p / S >= 0` (`sinh(a)` has the sign of
`p`). On the surface with `q1 fstar < 1`, `psi > 0` (the only `psi = 0` point,
`q = p = 0`, has `Phi = -(1 - q1 fstar)^2 < 0`). Hence `R_W = 0` gives
`Delta_alpha = lambda psi / ((1 - f) S) > 0` whenever `lambda > 0`, and
`Delta W_p >= 0`.

**Adiabatic heating (registered brick).** With Taylor–Quinney fraction `QT > 0`,
dense matrix density `rho` and specific heat `cp`, the brick
`GeneralizedAnisotropicGTNBehaviour` updates the temperature after every
converged return that advances the point (plastic success and the
physical-failure commit of [§ 10.5](#105-physical-void-failure-earliest-crossing-localization-defect-b-resolution)):

```
T_(n+1) = T_n + QT Delta W_p / ((1 - f_(n+1)) rho cp)
```

The heat capacity per unit volume of the porous point is `(1 - f) rho cp`, and the
macroscopic work is `(1 - f) S Delta_alpha`, so for an unsplit step (one piece, whose
work is weighted by `f_(n+1)`) the rise is exactly the matrix work over the matrix
heat capacity, `QT S Delta_alpha / (rho cp)`. For a knot-split step the pieces'
works are weighted by their own end porosities and the sum is divided by
`1 - f_(n+1)`. `S` is evaluated at `T_n` (one-step lag, as the classical explicit
GTN route does). An elastic step has `Delta W_p = 0`. Numerical failure and an
already failed point leave `T` and `W` unchanged. With `QT = 0` the update is
compiled out; otherwise the factor `QT/(rho cp)` is read per card from the
palette payload. Heating is refused together with stress nucleation (per card): the
[§ 10.0](#100-state-and-inputs) peak detector compares `chi = S + p` across steps at a
fixed temperature.

## 5. Full stress-space associated return

### 5.1 Flow rule and unknowns

```
N = dPhi/dsigma (tensor gradient) = Phi_q n + Phi_p m
Delta eps_p = lambda N,   lambda >= 0
z = [sigma_1..sigma_6, lambda, Delta_alpha, f]        (9 unknowns)
```

### 5.2 Residuals

Piece data: `sigma_trial`, `alpha_0`, `f_0`, `chi_0`, `dt_k`, `isnuc_n`
(for an unsplit step `sigma_trial = sigma_n + C_raw Delta eps`,
`alpha_0 = alpha_n`, `f_0 = f_n`, `chi_0 = S_n + p_n`, `dt_k = dt`).
Auxiliaries:

```
psi = sigma : N = sigma^T G N          (contracted through G)
tau = tr(N)     = delta^T N
Z   = s : N     = s^T G N
w   = 1 - xi^2,  xi = 27 J3 / (2 q_VM^3)
omega = w / q_VM
u   = S + p,   D = u - chi_0,   D+ = max(D, 0)
```

Residuals:

```
R_sigma = sigma - sigma_trial + C_raw (lambda N)                 (6)
R_Phi   = Phi(q, p, S, f)                                        (1)
R_W     = (1 - f) S Delta_alpha - lambda psi                     (1)
R_f     = f - f_0
          - (1 - f) lambda tau                (growth)
          - A(alpha) Delta_alpha              (strain nucleation)
          - B(u, isnuc_n) D+                  (stress nucleation)
          - k_w f lambda omega Z              (NH shear)          (1)
```

`D+` cuts a negative stress-nucleation driver at zero. This is additive to
the peak detector of [§ 10.0](#100-state-and-inputs) (`isnuc`/`chi_max`),
which is untouched; it is not a replacement of the gate by `max(0, Delta chi)`.
With `D > 0` the term is `B D`; with `D <= 0` it and all its derivatives are
zero (one-sided derivative at `D = 0`), and `tangent_ok = 0` when
`isnuc_n = 1`, `f_N_stress > 0` and `|D| <= tol_R sigma_ref` (the kink is
within the solve tolerance). A signed driver would let `f` decrease, and at
`f = 0` produce a negative porosity (oracle mutation `signed_stress_nucleation`).

The classical `GTN_Uni` law cuts the same way but carries the running maximum
itself: its increment is `B(u) max(u - chi_eff, 0)` with
`chi_eff = max(chi_n, S_n + p_n)`, `chi_n` the carried maximum of `S + p`
(`GTNInput.chi_n`, returned as `GTNOutput.chi`) and `S_n` the zero-rate
start-of-step flow stress. It has no lagged gate: nucleation resumes in the
step where `u` first exceeds the previous maximum, while the generalized family
waits for `isnuc_n = 1` (one step later) and measures `D` from `S_n + p_n`.
On the Implicit map `u = sigbar(eps_M0 + d eps_M) + p` at the end of the step,
`B` is evaluated there, and the local Newton carries the term and its slope;
on the rate-tangent map `B` is evaluated at the trial state and the cut uses
the end-of-step `u`. `isnuc = 0` still switches a point off.

Measured comparison (`tests/integration/gtn/test_classical_vs_generalized_stress_nucleation.py`,
isotropic limit, `q2 = 0`, no strain law): on monotonic paths the two families nucleate
the same porosity; neither removes porosity or nucleates below the previous maximum.
After an unload the generalized family misses `B(u) (u - chi_max)` of the crossing step,
bounded by `B du` of one step, so the gap halves with the step but is not monotone in
it (it depends on where the old maximum falls inside the crossing step). After an
*elastic* unload the driver returns to the old maximum at a step boundary to round-off,
and the lag is all or nothing: if the last elastic step lands a round-off above
`chi_max`, `isnuc` is set in time and the families agree; if it lands a round-off below,
the generalized family loses the whole first plastic step (4.9 % of `f_N` on the
coarsest step tried). The classical law has no such sensitivity. In both families the
increment is added only in plastic steps; an elastic step raises the running maximum
without nucleating.

Oracle identities (not implementation shortcuts): `psi = Phi_q q + Phi_p p`
and, because `delta^T n = 0`, `tau = Phi_p`. The implementation contracts
through `G`; it does not substitute the identities.

The matrix work closure `R_W` is independent of the multiplier because
porous hydrostatic flow makes macroscopic plastic flow differ from matrix
equivalent plastic strain. With `f = 0` and no coupling it reduces to
ordinary associative plasticity ([§ 11](#11-required-degenerate-limits)).

### 5.3 Trial and Kuhn–Tucker selection

```
sigma_trial = sigma_n + C_raw Delta eps
Phi_trial   = Phi(q(sigma_trial, alpha_n), m^T sigma_trial, S_trial, f_n)
KKT:  Phi <= tol_Phi,  lambda >= 0,  lambda Phi = 0
```

- `Phi_trial <= tol_Phi`: elastic ([§ 10.1](#101-elastic-success)).
- `Phi_trial > tol_Phi`: plastic solve. It may commit only with
  `lambda > 0`, `Delta_alpha > 0`, `|R_Phi| <= tol_R`, every other scaled
  residual and bound satisfied. A plastic solution with `lambda <= 0`
  (complementarity violated), or an elastic classification outside the
  surface, is a numerical failure (oracle mutation `omitted_kkt`).

`tol_Phi` defaults to `tol_R` ([§ 5.5](#55-newton-iteration)).

### 5.4 Matrix, nucleation and shear functions

```
A(alpha)  = f_N_strain / (s_N_strain sqrt(2 pi)) exp(-(alpha - eps_N)^2 / (2 s_N_strain^2))
A'(alpha) = -(alpha - eps_N) / s_N_strain^2 A
B(u)      = isnuc_n f_N_stress / (s_N_stress sqrt(2 pi)) exp(-(u - sig_N)^2 / (2 s_N_stress^2))
B'(u)     = -(u - sig_N) / s_N_stress^2 B           (dB/dS = dB/dp = B')
```

Strain-nucleation parameters (`f_N_strain`, `s_N_strain`, `eps_N`;
dimensionless) and stress-nucleation parameters (`f_N_stress`,
`s_N_stress`, `sig_N`; `s_N_stress`, `sig_N` in stress units) are
distinct in name and units. Every nucleation function is evaluated at the
**end state** (`alpha = alpha_0 + Delta_alpha`, candidate `S`, candidate
`p`): lagging `A`, `B` or `S`, or replacing backward Euler by exact Gaussian
integration, is forbidden (oracle mutations `lagged_strain_nucleation`,
`lagged_B`, `lagged_S`; the last is the optimized path's lagged `sigbar`).

Palette-key mapping to the optimized `GTN_Uni` (`_GTN_PARAM_NAMES` =
`q1, q2, q3, fc, ff, xk, fstar_fail, f_N, s_N, eps_N, sig_N, f_N_stress,
s_N_stress`, plus the per-GP `f_N_strain`/`f_N_stress` overrides):
`f_N_strain` <- `f_N` (or per-GP `f_N_strain`), `s_N_strain` <- `s_N`,
`eps_N` <- `eps_N`, `f_N_stress` <- `f_N_stress` (or per-GP `f_N_stress`),
`s_N_stress` <- `s_N_stress`, `sig_N` <- `sig_N`. `GTN_Uni` runs stress
nucleation only when `sig_N` is given, and then with its own `f_N_stress`
and `s_N_stress`; `NucleationBundle.both` takes those two as required
keyword arguments. Both optimized maps drive stress nucleation by
`d(sigbar + p)` above the running maximum, cut at zero (see § 5.2).
`fstar_fail` maps one to one to `GTN_Uni`'s `fstar_fail`
column, with the same default `0.9/q1` (§ 10.0, § 10.5).
The Gaussian exponent floor `-350` of `GTN/nucleation_models.py` is an
explicitly frozen clamp: below it the value is `prefactor exp(-350)` and
the derivative formula above is evaluated with that clamped value.

NH shear uses the J2 `q_VM` and `J3` of the Cauchy deviator, never the
anisotropic `q`. At `q_VM <= 32 eps_dtype S` the shear term is defined as
zero ([§ 7.4](#74-one-sided-semismooth-points-and-tangent_ok)).

### 5.5 Newton iteration

**Normative** (what a committed plastic state must satisfy):

- Scaled residuals: `sigma_ref = max(||sigma_trial||_inf, S_trial)`,
  `eps_ref = max(||Delta eps||_inf, Delta_alpha, eps_dtype)`;
  `r = (||R_sigma||_inf / sigma_ref, |R_Phi|, |R_W| / (sigma_ref eps_ref), |R_f|)`.
- Converged when `max(r) <= tol_R`, `tol_R = max(configured, 64 eps_dtype)`
  (default configured `1e-10` in f64).
- Admissible iterate: finite, `S > 0`, `-band_f <= f < 1` with
  `band_f = 64 eps_dtype max(1, f_0)`, `lambda >= 0`, `Delta_alpha >= 0`,
  and the cosh band of [§ 3.4](#34-cosh-guard). The porosity band exists
  because with `f_0 = 0` and no nucleation the exact solution is `f = 0` and
  a Newton update can land at `-O(eps)`. A converged `f` in `[-band_f, 0)`
  is committed as `f = 0` **and reported** with `porosity_projected = 1`;
  the plastic-work update uses the projected value. A converged
  `f < -band_f` is a numerical failure (never clamped; oracle mutations
  `silent_porosity_clamp` and a `1e-10` band). This is the only porosity
  projection; the physical-failure commit of
  [§ 10.5](#105-physical-void-failure-earliest-crossing-localization-defect-b-resolution)
  keeps the probe's own converged `f`.
- Iteration cap (default `50`); exhaustion or the absence of an admissible
  step is a numerical failure. The committed state is the converged
  iterate, never the last iterate of a non-converged loop.

**Reference globalization (non-normative; convergence is a property of the
production return, `GTN/generalized_stress_return.py`).** Any
globalization is permitted if it commits a state passing the normative
checks above. The oracle uses:

- Seed `z0 = (sigma_trial, 0, 0, f_0)`; step `J dz = -R` with the exact `J`
  of [§ 6](#6-exact-jacobian).
- Backtracking on `M(z) = ||r||_2^2` with step lengths
  `t = 1, 1/2, ..., 2^-30`, accepting the first admissible candidate with
  `M(z + t dz) <= (1 - 2e-4 t) M(z)`.

*Note (oracle finding):* this reference converges on every reference case
(at most 8 iterations) but **fails** on the card `m = 0.05`,
`rate_floor/edot0 = 1e-4`, `dt edot0 = 1e-3`, about 10 % overstress over
`S_trial`; the oracle pins it as a strict `xfail`
(`test_strong_rate_sensitivity_large_overstress_converges`), and the production
return converges on the same card with a second seed
(`test_strong_rate_card_converges_with_second_seed` in
`test_generalized_stress_return.py`).
The residual is very steep near the floor, not singular: `H_alphadot = 0`
below the floor, so the first Newton step (from `Delta_alpha = 0`) ignores
rate sensitivity and overshoots; just above the floor the slope
`m H / alphadot` is huge, the next step overshoots back, and the iteration
cycles. A log-rate unknown or a seed at `Delta_alpha = rate_floor dt` are
candidate remedies. The same trial converges with `dt edot0 = 1` or
`m = 0.02`.

## 6. Exact Jacobian

### 6.1 Primitive derivatives

Unknown-independent shorthand: `K = C_raw`, `alpha = alpha_0 + Delta_alpha`.
Derivatives of `N` with respect to its explicit arguments (`S` and `f`
held where not differentiated):

```
N_sigma = Phi_q Hn + Phi_qq n n^T G + Phi_pp m m^T          (6x6)
          (the general form adds Phi_qp (n m^T + m n^T G); Phi_qp = 0)
N_alpha = Phi_q n_alpha + Phi_qq q_alpha n                  (criterion alpha only)
N_S     = Phi_qS n + Phi_pS m
N_f     = Phi_pf m                                          (Phi_qf = 0)
```

Contractions (row vectors are written as `x^T`):

```
Phi_sigma = N^T G
psi_sigma = N^T G + sigma^T G N_sigma,  psi_alpha = sigma^T G N_alpha,
psi_S = sigma^T G N_S,                  psi_f = sigma^T G N_f
tau_sigma = delta^T N_sigma,  tau_alpha = delta^T N_alpha,
tau_S = delta^T N_S,          tau_f = delta^T N_f
Z_sigma = N^T G P + s^T G N_sigma,      Z_alpha = s^T G N_alpha,
Z_S = s^T G N_S,                        Z_f = s^T G N_f
qVM_sigma = (3 / (2 q_VM)) s^T G
J3_sigma  = t^T G,   t = raw( dev(s s) ) = raw(s s) - (2/3) J2 delta
xi_sigma  = (27/2) (J3_sigma / q_VM^3 - 3 J3 qVM_sigma / q_VM^4)
w_sigma   = -2 xi xi_sigma
omega_sigma = w_sigma / q_VM - w qVM_sigma / q_VM^2
```

The total `Delta_alpha` derivative of any function of `(alpha, S)` is
`d/dDelta_alpha = d/dalpha + S_alpha_total d/dS`. For the stress-nucleation
term define `Bd = B' D + B` and `Bc = B` if `D > 0`, else `Bd = Bc = 0`.

### 6.2 Blocks of `J = dR/dz`

| Row \ column | `sigma` (1x6 or 6x6) | `lambda` | `Delta_alpha` | `f` |
|---|---|---|---|---|
| `R_sigma` | `I6 + lambda K N_sigma` | `K N` | `lambda K (N_alpha + S_alpha_total N_S)` | `lambda K N_f` |
| `R_Phi` | `N^T G` | `0` | `Phi_q q_alpha + Phi_S S_alpha_total` | `Phi_f` |
| `R_W` | `-lambda psi_sigma` | `-psi` | `(1-f)(S + Delta_alpha S_alpha_total) - lambda (psi_alpha + S_alpha_total psi_S)` | `-S Delta_alpha - lambda psi_f` |
| `R_f` | `-(1-f) lambda tau_sigma - Bd m^T - k_w f lambda (Z omega_sigma + omega Z_sigma)` | `-(1-f) tau - k_w f omega Z` | `-(1-f) lambda (tau_alpha + S_alpha_total tau_S) - (A + A' Delta_alpha) - Bd S_alpha_total - k_w f lambda omega (Z_alpha + S_alpha_total Z_S)` | `1 + lambda tau - (1-f) lambda tau_f - k_w lambda omega Z - k_w f lambda omega Z_f` |

Every block is required: dropping the rate part `S_r / dt_k` of
`S_alpha_total` (oracle mutation `missing_rate_derivative`), symmetrizing
`Hn`, or omitting a nucleation/shear block produces a Jacobian that
disagrees with finite differences.

### 6.3 Explicit partials with respect to piece data

Needed by the tangent ([§ 7](#7-algorithmic-tangent)) and knot composition.
With `Delta_alpha` held fixed:

```
dR/dsigma_trial = [-I6; 0; 0; 0]
dR/dalpha_0     = column of § 6.2 "Delta_alpha" with S_alpha_total -> S_alpha
                  and the explicit-Delta_alpha terms removed:
   R_sigma: lambda K (N_alpha + S_alpha N_S)
   R_Phi:   Phi_q q_alpha + Phi_S S_alpha
   R_W:     (1-f) Delta_alpha S_alpha - lambda (psi_alpha + S_alpha psi_S)
   R_f:     -(1-f) lambda (tau_alpha + S_alpha tau_S) - A' Delta_alpha
            - Bd S_alpha - k_w f lambda omega (Z_alpha + S_alpha Z_S)
dR/df_0   = [0; 0; 0; -1]
dR/dchi_0 = [0; 0; 0; +Bc]
dR/ddt_k  = (dR/dS) S_dt,   S_dt = -S_r Delta_alpha / dt_k^2, with
   dR/dS = [lambda K N_S; Phi_S; (1-f) Delta_alpha - lambda psi_S;
            -(1-f) lambda tau_S - Bd - k_w f lambda omega Z_S]
```

## 7. Algorithmic tangent

### 7.1 Unsplit step

`Delta eps` enters only through `sigma_trial`, so at a converged plastic
state

```
J dz/dDelta_eps = [C_raw; 0; 0; 0]            (9x6 right-hand side)
Cep = dsigma_(n+1)/dDelta_eps = rows 1..6 of dz/dDelta_eps
```

The successful return's final Jacobian (or its factorization) is reused; a
second return solely for tangent extraction is forbidden (oracle mutation
`tangent_replay`, detected by counting local returns). `Cep` is
generally **unsymmetric** (also in the `G` metric: `G Cep != (G Cep)^T`).
A metric symmetrization may exist only as a separately named
approximation, never as the exact output (oracle mutation
`symmetrized_cep`). Elastic success returns `Cep = C_raw`.

History (`alpha_n`, `f_n`, `chi_0`, `isnuc_n`, `T_n`, `w_s`), the active set
and the frozen coefficient segment are held fixed during the mechanical
tangent.

### 7.2 Knot-split step (composed sensitivity)

For pieces `k = 1..P` with cumulative consumed fractions
`0 = w_0 < w_1 < ... < w_P = 1`, `Delta w_k = w_k - w_(k-1)`,
`dt_k = Delta w_k dt`, `sigma_trial,k = sigma_(k-1) + Delta w_k C_raw Delta eps`.
Piece history `y_(k-1) = (sigma, alpha, f, chi)` with `chi_k = S_k + p_k`
(the piece's converged strength at its local rate). With `x = Delta eps`,
`dR/dy_(k-1) dy_(k-1)/dx` expands with the § 6.3 partials as
`[-I6; 0; 0; 0] dsigma_(k-1) + (dR/dalpha_0) dalpha_(k-1) + (dR/df_0) df_(k-1) + (dR/dchi_0) dchi_(k-1)`
(`y_0` is committed history, so `dy_0/dx = 0` and `dw_0 = 0`), and
`dR/dDelta_alpha` below is the total `Delta_alpha` column of `J_k`:

- Remainder piece (unknowns `z_k`):
  `J_k dz_k/dx = -( dR/dy_(k-1) dy_(k-1)/dx + dR/dw_(k-1) dw_(k-1)/dx - Delta w_k [C_raw; 0; 0; 0] )`.
- Landing piece on knot `kappa_k` (unknowns `zhat_k = (sigma, lambda, w_k, f)`,
  `Delta_alpha_k = kappa_k - alpha_(k-1)` pinned): `Jhat_k` is `J_k` with
  its `Delta_alpha` column replaced by `dR/dw_k`, and
  `Jhat_k dzhat_k/dx = -( dR/dy_(k-1) dy_(k-1)/dx - (dR/dDelta_alpha) dalpha_(k-1)/dx + dR/dw_(k-1) dw_(k-1)/dx - Delta w_k [C_raw; 0; 0; 0] )`.
- Fraction partials: `dR/dw_k = dR/dsigma_trial C_raw Delta eps + dR/ddt_k dt`,
  `dR/dw_(k-1) = -dR/dw_k`.
- History propagation: `dsigma_k = dsigma`, `df_k = df`,
  `dalpha_k = dalpha_(k-1) + dDelta_alpha_k` (zero for a landing),
  `dchi_k = S_alpha dalpha_k + (S_r / dt_k)(dDelta_alpha_k - (Delta_alpha_k / Delta w_k)(dw_k - dw_(k-1))) + m^T dsigma_k`.

`Cep = dsigma_P/dx`. The final local tangent alone ("last-local tangent")
is forbidden. The composed tangent is not major-symmetric.

### 7.3 Tangent-free path

The tangent-free (explicit-global) path may succeed without forming `Hn`,
`J` or `Cep`; it reports `tangent_ok = 0` and a zero tangent and is
otherwise bound by every residual, bound and failure clause.

### 7.4 One-sided, semismooth points and `tangent_ok`

| Point | Frozen rule |
|---|---|
| `f = fc` | Branch fixed by strict `f > fc`; derivative of the active (left) branch. `tangent_ok = 1`. |
| Criterion coefficient knot | Segment of the forward ceiling ([§ 8](#8-coefficient-knot-splitting-nixon-policy)); derivative on that frozen segment. A skipped crossing sets `tangent_ok = 0`. |
| Rate floor `alphadot = rate_floor` | Right derivative (`H_alphadot = m H / alphadot`). |
| Stress-nucleation loading gate | `isnuc_n` is history, held fixed; no derivative of the gate. |
| PF `p = 0` | Tension branch (`p >= 0`, `damage_coupling.tension_weight`) and its one-sided derivative. |
| `q_VM <= 32 eps S`, `k_w > 0` | Shear term zero; `tangent_ok = 0`. (`k_w = 0`: term absent, tangent unaffected.) |
| Apex `q <= 32 eps S` | `q` is evaluated and detects the apex; the returned `n` and `Hn` are discarded; `N = Phi_p m` and `N_sigma = Phi_pp m m^T` (all `n`-terms zero), `N_alpha = 0`, `N_S = Phi_pS m`. With `squared_form = True` ([§ 2.4](#24-criterion-contract)) use instead `Phi_q n = g2 / S^2` and `Phi_q Hn + Phi_qq n n^T G = H2 / S^2` (`g2 = 2 q n`, `H2 = 2 (n n^T G + q Hn)` away from the apex), `tangent_ok = 1`. Otherwise `tangent_ok = 0`. |
| Stress-nucleation kink `D = 0` | `D+` derivative of the `D <= 0` side (zero); `tangent_ok = 0` when `isnuc_n = 1`, `f_N_stress > 0`, `|D| <= tol_R sigma_ref` ([§ 5.2](#52-residuals)). |
| `|a|` at the cosh band, Gaussian floor | [§ 3.4](#34-cosh-guard) (inadmissible) and [§ 5.4](#54-matrix-nucleation-and-shear-functions) (frozen clamp derivative). |
| Physical failure, numerical failure, singular final `J` | `tangent_ok = 0`, zero tangent; a singular final `J` on a tangent request is a numerical failure. |

Consumer policy for `converged = 1`, `tangent_ok = 0`: the consumer falls back
to `C_raw` (pushed to the spatial frame) as the material tangent and records
`tangent_ok` per point (`GTN/generalized_tangent.py`).

## 8. Coefficient-knot splitting (Nixon policy)

For any criterion declaring piecewise `alpha`/`peeq` coefficients, a step
that crosses a coefficient knot first attempts to land on the smallest knot
strictly above committed `alpha`. The segment is selected by the forward
ceiling, so a step starting exactly at a knot uses the segment ahead rather
than the left segment already traversed. A fractional piece consuming `w`
of the whole step uses both `Delta eps_piece = w Delta eps` and
`dt_piece = w dt`; its local matrix rate is
`Delta alpha_piece / dt_piece`. The same time scaling applies to every
fractional failure-localization probe. The returned whole-step rate is
`sum(Delta alpha_piece) / dt`.

**Landing algorithm** (mirrors `AssociativeAnisotropicPlasticityBlock._knot_split_result`
in `bricks/anisotropic_plasticity.py`). The criterion supplies
`peeq_segment_ceiling`, `next_peeq_knot` and
`value_grad_hess_frozen_segment(sigma, peeq, active_peeq, params)`. The
landing fraction solves `g(w) = Delta_alpha(w) - (kappa - alpha_(k-1)) = 0`;
`g(w_(k-1)) < 0` (no plastic increment) and the whole-remainder probe that
detected the crossing supplies `g >= 0`, so the search starts from a sign
change. Each probe is a full nine-variable return on the frozen segment with
`Delta eps_piece = (w - w_(k-1)) Delta eps`, `dt_piece = (w - w_(k-1)) dt`.
The search is a bracketed **safeguarded Newton** on `w` with slope
`dDelta_alpha/dw` taken from the probe's own converged `J` (one extra solve
with right-hand side `-dR/dw`, no replayed return); the bisection midpoint is
the fallback and is forced whenever the previous probe failed to halve the
bracket. Acceptance: `|g| <= knot_landing_tolerance(dtype) |target|`
(`max(rel_tol + abs_tol, tol_floor)`, the return's own tolerance), polished
to `knot_landing_refinement(dtype)` (`min(1024 eps, tolerance)`) while the
residual still improves; probe budget `knot_landing_probe_budget(dtype)`
(140 in f64). On acceptance `alpha` is snapped to `kappa`. The monolithic
`Jhat` system of [§ 7.2](#72-knot-split-step-composed-sensitivity) is used
only for the composed tangent, not for the search.

Each successful landing and final remainder owns a separate bounded
nine-variable return on one frozen coefficient slope; no residual or
tangent spans two slopes. The complete tangent composes every substep
sensitivity, including the state-dependent landing fraction
([§ 7.2](#72-knot-split-step-composed-sensitivity)), instead of returning
only the final local tangent. Above the final knot, select the finite
post-final constant branch.

A trial gate that is discontinuous with the plastic branch can make the
landing equation discontinuous: if the target knot increment is below the
finite plastic jump, no fraction has a root. (*Note:* with the
zero-increment gate of [§ 4.3](#43-elastic-trial-strength-defect-a-resolution)
and a floored `H`, `Delta alpha(w)` is continuous at first yield, so this
case is not expected for Nixon; the detector is retained for any carrier or
criterion that still produces a jump.) Detect that no-root case before
commit using the frozen bounded diagnostics: either
`landing_residual > 16 |d(Delta alpha)/dw| bracket_width`, or
`bracket_width <= 16 eps max(1, |w_hi|)`. Then commit no artificial
landing, advance the ceiling to the segment containing the actual
post-jump state, and integrate the remainder there. Report additive
`knot_skips` and `knot_probes` (an unreported skip is oracle mutation
`unreported_skip`); set `tangent_ok = 0` for a skipped crossing
because the committed map is discontinuous at the land/skip threshold.
This is the accepted, observable no-root limitation, not silent success.
Exhausting declared segment/landing bounds outside this detected case is a
fail-atomic numerical failure.

Within one step the stress-nucleation gate `isnuc_n` is held for all
pieces; each piece's old strength is the previous piece's converged
`chi_(k-1) = S_(k-1) + p_(k-1)` (local rate), so the nucleation increments
telescope inside the step. Consequence: they do **not** telescope across the
boundary of a knot-split step, because the committed `chi_(n+1)`
([§ 10.2](#102-plastic-success)) and the next step's `S_n` use the
whole-step rate. The mismatch is bounded by
`R Q |H(alphadot_last piece) - H(alphadot_whole step)|`; it vanishes for
`m = 0` and for unsplit steps.

## 9. Phase-field composition order

Generalized GTN follows the reusable PF brick contract
(`bricks/damage_coupling.py`), not the optimized legacy ordering:

1. The external owner obtains committed-old-step `w_s` and `w_t`.
2. `w_s` scales the yield/flow resistance supplied to the generalized core
   (the `yield_scale` argument of `R`).
3. The material-frame Cauchy GTN return updates matrix history and porosity
   from its pre-output-split mechanical stress.
4. The consumer pushes the result to the spatial frame exactly once.
5. Apply `w_s` to deviatoric stress and `w_t` only to tensile hydrostatic
   stress (`p >= 0`); compression remains intact:
   `sigma_out = w_s s + w_h p delta`, `w_h = w_t` if `p >= 0` else `1`.
6. Degrade the spatial tangent consistently before any PK2 pull-back. The
   exact split-consistent tangent is
   `C_out = (w_s I6 + (w_h - w_s) delta delta^T / 3) Cep`.
7. Commit PF history/damage only after the mechanical solve.

No same-step feedback, double degradation (applying the output split to an
already split stress, or scaling the flow resistance twice), or degradation
after the PK2 pull-back is permitted (oracle mutations
`double_degradation`, `split_after_pk2`, `split_stress_as_history`). The stored committed stress
`sigma_n` that enters the next return is the **pre-split** mechanical
stress.

*Limitation:* the existing
`damage_coupling.degrade_tangent_full` uses `C_vol = K_el delta delta^T`,
which equals the exact form above only when `delta^T Cep = 3 K_el delta^T`.
That holds for isotropic elasticity with a deviatoric plastic correction; it
fails for anisotropic elasticity and for porous (volumetric) plastic flow.
The generalized phase-field composition (`GTN/generalized_phase_field.py`)
uses the exact chain-rule form.

## 10. State, bounds and failure semantics

### 10.0 State and inputs

Persistent history: `alpha` (matrix equivalent plastic strain), `f` (true
porosity), `alphadot`, `T`, `W`, `chi_max`, `isnuc`, and a distinct
`material_failed` flag. Spatial (pre-split) stress is consumer-owned.
Orientation, multiplier, increments, normals, Jacobians, tangent and
palette indices are not history. Initialization: `alpha = alphadot = W = 0`,
`f = f_init` (configured initial porosity), `T = T_init`, `isnuc = 0`,
`chi_max = S(0, 0, T_init, w_s,init) + p_init` (zero-rate strength of the
initial state at the actual initial `w_s`, plus its initial mean stress),
`material_failed = 0`.

Admissible inputs (checked at configuration or entry; violation is a
fail-loud rejection): all finite; `dt > 0`; `S > 0`; `alpha >= 0`;
`0 <= f < 1`; `q1 > 0`; `q2 >= 0`; `0 <= fc < ff < 1`; `1/q1 > fc`
(so `Xk > 0`); the named failure parameter `fstar_fail` (default
`0.9/q1`, the same default as `GTN_Uni`'s palette column
`fstar_fail = FSAFE/q1`, `GTN_Uni.py:146` and `:593`) with
`fstar(fc) = fc < fstar_fail < fstar_u = 1/q1` (when `0.9/q1 <= fc` the
default is invalid and `fstar_fail` must be configured explicitly); `f_N_strain >= 0`, `f_N_stress >= 0`; enabled-channel
widths `s_N_strain > 0`, `s_N_stress > 0`; finite means `eps_N`, `sig_N`;
`k_w >= 0`; explicit `q3` equal to `q1^2` within `1e-12 max(1, q1^2)`.
At commit: `lambda >= 0`, `Delta_alpha >= 0`.

The stress-nucleation history contract:

```
chi           = S + p
isnuc_(n+1)   = 1 if chi_(n+1) > chi_max_n else 0
chi_max_(n+1) = max(chi_max_n, chi_(n+1))
```

The gate/peak update happens only after a successful commit, so a newly
detected peak activates stress nucleation on the **next** step (oracle
mutation `same_step_peak_gate`). The gate is never replaced by
`max(0, Delta chi)`; the separate `D+` cut of [§ 5.2](#52-residuals) only
prevents a negative nucleation increment. `chi` uses the step's `w_s`;
`chi_max` is not rescaled when `w_s` changes.

### 10.1 Elastic success

`lambda = 0`, zero increments; `alpha`, `f`, `T`, `W` unchanged;
`alphadot_(n+1) = 0`; `chi_(n+1) = S_trial + p_trial` updates
`chi_max`/`isnuc`; `Cep = C_raw`; `converged = 1`, `tangent_ok = 1`.

### 10.2 Plastic success

Every scaled residual ([§ 5.5](#55-newton-iteration)), bound and
active-set check passes within the iteration/substep limits (there is no
separate increment-norm criterion). Commit
`alpha_(n+1) = alpha_n + sum Delta_alpha_k`, `f_(n+1)` (with
`porosity_projected`), `W_(n+1)`, `alphadot_(n+1) = sum(Delta_alpha_k) / dt`;
keep `T` in the core (the brick applies [§ 4.4](#44-plastic-work) heating); update `chi_max`/`isnuc` from `chi_(n+1) = S_n' + p_(n+1)`, where
`S_n'` is the § 4.3 reconstruction rule applied to
`(alpha_(n+1), alphadot_(n+1))` (for an unsplit step with
`alphadot_(n+1) > rate_floor` it is the converged `S`).

### 10.3 Numerical failure (atomic)

Return the last committed pre-step stress and history (including old
`alphadot`, `chi_max`, `isnuc`, `T`, `W`), zero increments and zero tangent,
`converged = 0`, `tangent_ok = 0`, a fail-loud status. A singular final
Jacobian on a tangent request follows the same contract. Committing the last
iterate of a non-converged loop is forbidden (oracle mutation
`last_iterate_commit`).

### 10.4 Already failed state

A state with `material_failed = 1` executes no return: it returns its
committed boundary stress/history and `fstar`, `converged = 1`,
`material_failed = 1`, `tangent_ok = 0`, zero tangent, until the
application deletes the element.

### 10.5 Physical void failure: earliest-crossing localization (defect B resolution)

The physical-failure target is the configured **effective** porosity
`fstar_fail` ([§ 10.0](#100-state-and-inputs)), not the coalescence
endpoint `fstar_u = 1/q1`. Because `fstar_fail < fstar_u`, the boundary
state carries finite stress and a finite multiplier.

Entry check: a state with `material_failed = 0` must satisfy
`fstar(f_n) < fstar_fail`; otherwise the input is inadmissible (fail-loud).

Trigger (either): (i) a **converged** full increment with
`fstar(f(1)) >= fstar_fail`; or (ii) a full increment that does **not**
converge (deviation F: a step that jumps past coalescence cannot converge,
and the explicit path, `GTN/generalized_explicit.py`, has no cutback). Define

```
g(beta) = fstar(f(beta)) - fstar_fail
```

where `f(beta)` is the porosity of a **probe**: the complete constitutive
step (including knot splitting) restarted from the same committed old state
with `Delta eps_probe = beta Delta eps` and `dt_probe = beta dt`.
`g(0) = fstar(f_n) - fstar_fail < 0` needs no probe; in case (i) `g(1)` is
the triggering full step, in case (ii) the probe at `beta_K = 1` is the
failed full step.

1. **Forward march.** Over the ordered partition
   `0 = beta_0 < beta_1 < ... < beta_K = 1` (`K` configured, default `8`,
   uniform `beta_i = i/K` by default; a geometric refinement is allowed if
   it is ordered and fixed before the march), evaluate probes in increasing
   order `i = 1, 2, ...`. The march stops at the first crossing. A probe
   that does not converge before a crossing has been found ends the march
   as a numerical failure (atomic rollback,
   [§ 10.3](#103-numerical-failure-atomic)); so does a march without any
   converged `g < 0` -> `g >= 0` pair. A non-converging full step that never
   reaches `fstar_fail` (for example the strong-rate card of § 5.5) is
   therefore still a numerical failure, after up to `K - 1` extra probes.
2. **First crossing cell.** The **first** interval `[beta_i, beta_(i+1)]`
   whose converged probes satisfy `g(beta_i) < 0 <= g(beta_(i+1))`
   becomes the bracket; the march stops there.
3. **Bisection.** Safeguarded (midpoint, always interior) bisection on that
   bracket, every probe restarted from the committed old state, maintaining
   `g(beta_lo) < 0 <= g(beta_hi)`. With dtype epsilon `eps` and the
   configuration keys `failure_residual_tol` (default `10 tol_R`) and
   `failure_fraction_tol` (default `1e-8`):
   `tol_f = max(failure_residual_tol max(1, Xk), 32 eps max(1, fstar_fail))`,
   `tol_beta = max(failure_fraction_tol, 32 eps)`. Accept only when
   `|g(beta_best)| <= tol_f` and
   `beta_hi - beta_lo <= tol_beta max(1, |beta_hi|)`, where `beta_best` is
   the converged probe of smallest `|g|` **among the probes in the selected
   cell** (its two endpoints and the bisection probes inside it; probes of
   later cells and the triggering full step are excluded). Iteration cap
   default `64`; exhaustion is a numerical failure. The `max(1, Xk)`
   factor exists because a probe converged to `tol_R` carries an `f` error
   of order `tol_R`, which the accelerated branch `fstar' = Xk` amplifies in
   `g`. Without it, `tol_f` would sit below the probe noise whenever
   `Xk > 10`. A non-converged bisection probe is a numerical failure (atomic rollback, as in step 1).

Guarantee: the committed crossing is the earliest crossing resolvable at
partition resolution `1/K`. A crossing-and-recrossing entirely inside one
partition cell (`g` positive only on a sub-interval of a cell whose
endpoints are both negative) is not detected; that is the accepted,
documented limitation, bounded by `K` (increasing `K` shrinks it).
Excursions above `fstar_fail` inside a step whose full increment ends with
`g(1) < 0` are not detected either.

Commit: the converged boundary probe `beta_best` with **its own converged
`f`** (no projection; `fstar(f)` is within `tol_f` of `fstar_fail`), its
boundary stress and matrix history (`alpha = alpha_n + Delta_alpha_probe`),
`alphadot = Delta_alpha_probe / (beta_best dt)`,
`W = W_n + Delta W_p(beta_best probe)`, `T = T_n` (unchanged),
`chi_max` and `isnuc` **unchanged** at their committed-old values (no peak
update on a failure commit), `converged = 1`, `material_failed = 1`,
`tangent_ok = 0`, zero tangent. The overshooting full candidate is never
committed. The only failure threshold is the configured `fstar_fail`:
any other threshold (a hidden `0.9`/`0.99` factor, a true-porosity `ff`
test, a post-hoc clamp, or a zero-stress substitution) is forbidden (oracle
mutation `undeclared_failure_threshold`).

Application-owned and outside this specification: pinning a failed point's porosity to
`ff`, and element deletion. The existing convention is `GTN_Uni` V-6
(#537): the application trigger `f* >= 0.99 fstar_fail` read through
`GTN_Uni.fstar_fail_elem`, then masked-zero rates for the vanished point,
`VolFrc` pinned to `ff`, and a linear nodal-force ramp
(`FE_integrator_Disp_GTN.Force_update`, `ramp_window`).

**Ordering with the application trigger.** For the generalized family,
deletion is keyed on the core's `material_failed` flag, never on an
application porosity test. Two reasons. First, a `0.99 fstar_fail` trigger
fires below the core's target, so the application would delete points the
core is still integrating, and the core's localized boundary state would
never be reached. Second, a `>= fstar_fail` trigger can miss committed
boundaries, because the committed `fstar` may sit up to `tol_f` below
`fstar_fail`. The V-6 factor `0.99` belongs to the optimized path only.

*Note:* `fstar_fail` must stay strictly below `fstar_u`. With `q3 = q1^2`,
`Phi(q, p, S, fstar = fstar_u) = (q/S)^2 + 2 (cosh(a) - 1)` vanishes only at
`sigma = 0`, so as `fstar -> fstar_u` the multiplier `lambda` is unbounded
(`tau = Phi_p -> 0` while `tr(Delta eps_p)` stays finite) and a return
cannot converge to the endpoint.

The oracle's real-probe case uses `fstar_fail = 0.6`, `q1 = 1.5` and
`Xk = 7.38`, with every return converged only to `tol_R = 1e-10` and the
default tolerances (`tol_f = 7.38e-9`, `tol_beta = 1e-8`):

- Converged full step: acceptance after 24 bisections and 29 probes, with
  `|g| = 1.28e-10` and at most 27 Newton iterations per probe. The boundary
  stress is `27.7` MPa and `lambda = 37`.
- Non-converged full step (twice the increment, case ii): acceptance after
  24 bisections and 27 probes, with `|g| = 1.93e-9` and at most 33 Newton
  iterations per probe.

## 11. Required degenerate limits

| Limit | Required result |
|---|---|
| `f = 0`, zero nucleation, `k_w = 0` | Ordinary associative anisotropic return: `q = S`, `Delta eps_p = Delta_alpha n`, `lambda = S Delta_alpha / 2`. |
| J2 criterion, isotropic `C` | The full return reproduces a radial deviator `s ∥ s_trial`. Equality with optimized `GTN_Uni` is required only on the subset where both discrete closures coincide: `h = 0`, `m = 0` (no hardening or rate change, so the optimized path's lagged `sigbar` equals the end-state `S`), `f` constant because `q2 = 0` or `f = 0` with nucleation off, and
`k_w = 0`. Outside that subset (the lagged-`sigbar` difference) the comparison with `GTN_Uni` (`tests/integration/gtn/test_generalized_gtn_vs_gtn_uni.py`) is a `dt`-convergence comparison, not equality. |
| `k_w = 0` | NH term removed exactly. |
| `f_N_strain = f_N_stress = 0` | Nucleation removed exactly. |
| `q2 = 0`, `k_w = 0` | `Phi_p = 0`, `tau = 0`: no growth, `f = f_0` without nucleation (with `k_w > 0` NH shear still changes `f`). |
| `p = 0` paired tension/compression | `Phi(+p) = Phi(-p)`, `tau(+p) = -tau(-p)`; growth sign follows `p`. |
| `f` either side of `fc` | `fstar' = 1` and `Xk`. |
| Fixed nontrivial rotation | Rotating loading and material together gives identical `f`, `alpha` and rotated stress. |
| Asymmetric criterion | Tension and compression yield differ as the signed criterion dictates; knot splitting per § 8. |
| Apex `q = 0` | § 7.4 squared-form rule or `tangent_ok = 0`. |

## 12. Acceptance checks and mutations

The oracle (`libs/ticonstit/tests/unit/gtn/test_generalized_gtn_spec_oracle.py`,
pure NumPy + SymPy, no production import) checks the clauses above.

**Independent checks** (a second construction, not a transcription):

- `Phi` partials against SymPy and central differences on both `fstar`
  branches;
- the residual and every block of `J = dR/dz` against a SymPy system in which
  `N` is the symbolic gradient of `Phi` (not `Phi_q n + Phi_p m`) and `J` is
  differentiated symbolically; `J` also against central differences;
- the same SymPy comparison at a `D < 0` stress-nucleation state, where
  SymPy writes `D+` as `Piecewise((D, D > 0), (0, True))` (derivative zero
  for `D <= 0`, matching § 6.2);
- Newton roots of the SymPy residual against the tabulated-Jacobian roots;
- `Cep` (unsplit and the composed two-piece knot split of § 7.2) and the PF
  split tangent against central differences of the fully re-integrated step;
- the § 6.3 piece-data partials, criterion gradient/Hessian and the
  Pattern-1 lift against central differences or a fourth-order tensor
  construction.

**Internal-consistency checks only** (the oracle re-implements the spec
text, so they confirm self-consistency, not truth): the NumPy residual
transcription, the Newton driver (shared by both roots), and the step,
knot-landing, PF, failure-localization and commit drivers.

Knot landing: the oracle exercises the bracket + safeguarded-Newton
landing search of § 8 only on a scalar synthetic `Delta_alpha(w)`. On the
GTN knot case it solves the landing root directly with the monolithic `Jhat`
system. That system has the same root, so the composed tangent is verified,
but the oracle does not exercise the search itself on a full return.

Covered clauses: KKT selection, work identity and dissipation sign,
term-by-term porosity balance, hardening/rate/work closure, the defect-A
invariant (`H(0) < 1`, `m = 0`, `rate_floor = edot0` with `m > 0`, two code
paths), the defect-B forward march (nonmonotone `g`, geometric partition,
no probe beyond the selected cell, bounded-by-`K` limitation, non-converged
probe, a real GTN probe with the § 10.5 commit clause at `tol_R`-converged
probes and default tolerances, a non-converged full step that still
localizes (deviation F), and the entry check),
fraction-scaled time, knot segment selection and landing diagnostics,
stress-nucleation lag, `D+` cut and peak history, atomic failure, porosity
projection flag, pressure sign, strength differential, rotation
equivariance, PF order, and the degenerate limits of § 11. The strong-rate
card of § 5.5 is a strict `xfail` in the oracle.

**Deliberate mutations.** Rows marked *structural* are detected by a
discrete check (a count, a flag, a raised error, or an algebraic identity);
they have no numeric margin. All other rows state their margin.

| Mutation | Detection |
|---|---|
| partial `p = -mean` | `G N` vs FD gradient of `Phi` off by more than `1e-6` rel |
| direct Pattern-1 contraction | *structural* (matrix level): `C_voigt eps_raw` differs from tensor `C:eps` |
| omitted `G`, half / double shear factor (in `psi`, `Phi_sigma`, `Z`, `n`) | `Phi_sigma` row vs FD `> 1e-2` and `> 1e4 x` the correct row's error; `psi` identity off `> 1e-3` |
| Hessian symmetrization | Jacobian vs FD, `> 100 x` the correct error |
| J2/radial replacement, removed strength differential | solved stress or `f` off `> 1e-6` rel and true residual `> 1e4 x` oracle tol |
| missing hardening/rate derivative block | `Delta_alpha` column vs FD, `> 100 x` |
| omitted KKT complementarity | converged `lambda < 0` on an elastic trial |
| wrong `S + p` loading, same-step peak gate, lagged `A`, lagged `B`, lagged `S` | solved state off `> 1e-6` rel; same-step gate adds a stress term `> 1e-6` |
| signed (uncut) stress nucleation | void-free point driven to `f = B D < -1e-4`: numerical failure |
| full-step `dt` in a fractional piece | `Delta_alpha` off `> 1e-6` rel |
| skipped knot landing, last-local tangent | stress off `> 1e-5`; tangent off `> 1e-4` (vs `1e-9` composed) |
| false no-root skip (margin 0), unreported skip | *structural*: a reachable root (10x inside the detector margin) is classified as skipped; `knot_skips`/`tangent_ok` are not `(1, 0)` |
| left-segment start at an exact knot | wrong segment index/ceiling |
| tangent replay | *structural*: two local returns instead of one |
| exact-tangent symmetrization | vs FD `> 100 x` the exact tangent's error |
| double PF degradation, split stored as history | `> 0.2`, `> 1e-2` rel |
| split after PK2 pull-back | *structural* (algebraic non-commutation, `> 1e-3` rel) |
| double rotation, embedded rotation | rotated stress off `> 1e-2` rel |
| last-iterate commit | committed residual `> 1e3 tol_R` |
| silent porosity clamp, `1e-10` band | *structural* at helper level (`f = -5e-11`, `> 1e3 band_f`, is accepted); in `integrate_step` a real `z8 < 0` state is reported with `porosity_projected = 1`, and the clamp leaves it at `0` (unconditional) |
| undeclared failure threshold (`0.9 fstar_fail` instead of the configured value) | failure flagged at `fstar < fstar_fail`; committed `fstar` off `> 0.01 fstar_fail` |
| plain (non-marching) bracket, `beta_best` outside the cell | later root (`|Delta beta| > 0.5`) committed |
| reference-rate (`R Q`) trial gate | elastic commit with `Phi > 1e-2` at the zero-rate strength |
| decreasing `Xk`, negative nucleation amplitudes, explicit `q3 != q1^2`, `fstar_fail` outside `(fc, 1/q1)` | *structural*: the validator raises the named error and the mutated validator accepts |

**Not covered by the oracle** (they belong to the tests of the named module):
knot splits with more than one landing or a detected skip on a full GTN return,
and the strong-rate globalization card (`generalized_stress_return`); the
stress-nucleation kink `tangent_ok` rule on a constructed `D = 0` state and the
consumer `tangent_ok = 0` policy (`generalized_tangent`); the tangent-free path
(`generalized_explicit`); the finite-strain PF/PK2 path in a consumer and the
exact split tangent (`generalized_phase_field`); orientation palettes
(`generalized_palette`); the cosh band and Gaussian clamp, the `squared_form`
trait on real criteria, and Taichi dtype/backends (`generalized_anisotropic`
onward); the optimized `GTN_Uni` J2 comparison
(`test_generalized_gtn_vs_gtn_uni.py`).
