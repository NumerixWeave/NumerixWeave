# Hourglass control for the reduced-integration HEX8

The one-point HEX8 (`mesh.element_type: hex8`, `mesh.integration: reduced`) evaluates its
strain at the element centre only. Its strain operator has 18 null directions: the six
rigid-body motions and twelve spurious *hourglass* modes. A mesh of such elements assembles
a rank-deficient tangent whose near-null space grows with refinement (issue #533). Diagonal
preconditioned CG tolerates it; a direct or coarse-grid solve does not.

Since issue #533 the HEX8 default is full 2x2x2 integration (see
[Configuration](#configuration)); the one-point element is an explicit choice. This page
describes its stabilised form, selected by `mesh.hourglass_control: deviatoric_fluctuation`. The design follows the owner's decision
record *Hourglass control for reduced integration HEX8* (13 October 2026, status proposed):
elastic, affine-consistent stiffness stabilisation with a mean-gradient baseline, force and
tangent derived from one discrete energy. It covers isotropic linear elasticity on the
small-strain and St Venant-Kirchhoff total-Lagrangian routes (quasi-static and dynamic), and
small-strain J2 power-law plasticity with an elastic stabilisation (quasi-static), and
explicit total-Lagrangian Johnson-Cook plasticity with phase-field damage with a
state-scaled incremental stabilisation (issue #976).

## Formulation

All quantities are per element, on the reference geometry, with node-major dofs `3a + i`
and tensorial-Voigt strain `(xx, yy, zz, xy, xz, yz)`. `M = diag(1, 1, 1, 2, 2, 2)` is the
Voigt work metric, and the 2x2x2 Gauss rule (points `g`, weights `w_g`) is used for every
geometric integral.

**Mean-gradient baseline.** The stabilised route replaces the centre-point gradient with the
uniform-strain mean gradient:

```
V0      = sum_g w_g det J_g
gbar_a  = (1/V0) sum_g w_g det J_g grad N_a(g)
eps_bar = Bbar u                   (Bbar built from gbar_a)
f_0     = V0 Bbar^T M C eps_bar,   K_0 = V0 Bbar^T M C Bbar
```

The 2x2x2 rule integrates `det J` and `det J grad N_a` exactly on a trilinear cell, so
`sum_a gbar_a = 0` and `sum_a X_a (x) gbar_a = I` hold to round-off. On a parallelepiped the
mean gradient equals the centre gradient; on a distorted cell it does not, and only the mean
gradient passes the patch test. The legacy `reduced` route keeps its centre-point gradient.

**Non-affine modes.** With `T = [1, X, Y, Z]` (8 x 4, centred and scaled), `H` (8 x 4) is an
orthonormal basis of `ker(T^T)` from an SVD, and `Q = H (x) I3` (24 x 12). `Q^T u` vanishes
for every affine nodal field `u_a = c + L X_a`; the stabilisation depends on `Q` only through
the projector `Q Q^T`, so the basis choice does not matter.

**Stabilisation energy.** With `C_dev = 2 mu (I - m m^T / 3)`, the tensorial-Voigt form of
`C_dev : eps = 2 mu dev(eps)`:

```
D_g  = (B_g - Bbar) Q                              (6 x 12)
A    = sum_g D_g^T (M C_dev) D_g w_g det J_g        (12 x 12, force/length)
Pi_h = 1/2 u^T K_h u,   f_h = K_h u,   K_h = Q A Q^T
K    = K_0 + K_h
```

The coefficient is one and there is no tuning knob. The shear modulus `mu` is read from the
bound ticonstit law (`Constit.StressModel.elastic.mu`); tifem does not re-derive it.

**Properties.**

- Since `B_g - Bbar` annihilates affine fields and `sum_g w_g det J_g (B_g - Bbar) = 0`,
  `K_0 + K_h` equals selective reduced integration: the eight-point deviatoric stiffness plus
  the mean-gradient volumetric stiffness. The tests use this identity as an independent
  oracle.
- If `A` is positive definite, `null(K_h)` is the affine fields, and the affine fields in
  `null(K_0)` are the rigid motions (for positive-definite `C`). The stabilised element
  therefore has exactly six zero-energy modes. The precomputation checks
  `lambda_min(A) / lambda_max(A) > 1e-8` and the sign of `det J` at the eight points per
  element, and refuses the mesh otherwise; it never lifts an eigenvalue.
- The deviatoric choice keeps the bulk modulus out of the stabilisation, so the stabilised
  element does not lock volumetrically. It inherits the shear locking of full deviatoric
  integration in coarse slender bending; that is an accuracy property, not a reason to scale
  the coefficient.

## Total-Lagrangian route (objective stabilisation)

A constant reference `K_h u` is not objective: a superposed rigid rotation of a deformed
element changes the hourglass amplitudes `Q^T u` and produces spurious energy and force. The
TL route instead measures the non-affine amplitudes in the frame of the element's mean
rotation, following the uniform-deformation-gradient hexahedron of Bonet and Bhargava.

**Base element.** The mean deformation gradient `Fbar = I + sum_a u_a (x) gbar_a` equals
`(1/V0) int F dV` exactly. The base one-point element is the St Venant-Kirchhoff response
at `Fbar`: `E = (Fbar^T Fbar - I)/2`, `S = C E`, with the production TL assembly
(`_tl_internal_force` and `_tl_accumulate_tangent`) applied to the mean-gradient operators
`Bbar`, `Bbar_NL(u)`, `Gbar` over `V0`.

**Stabilisation energy.** Let `Fbar = R Ubar` be the polar decomposition. With
`P_k = sum_a H_ak u_a` (the current amplitude of mode `k`, a 3-vector; `H^T X = 0`, so
positions and displacements give the same `P_k`) and `A_kl` the 3x3 blocks of `A`:

```
qhat_k = R^T P_k                       (amplitude rotated back to the reference frame)
g_k    = sum_l A_kl qhat_l
Pi_h   = 1/2 sum_k qhat_k . g_k
```

For `x -> Q x + c` with `Q` a proper rotation, `Fbar -> Q Fbar`, `R -> Q R` and
`P_k -> Q P_k` (`sum_a H_ak = 0` removes `c`), so `qhat_k` and `Pi_h` are unchanged. An affine
field gives `P_k = 0` and no energy. At `u -> 0`, `R -> I` and the route reduces to the
small-strain `K_h`.

**Force.** With `dR = R hat(omega)`, `omega` the material spin, the polar identity
`skew(R^T dFbar) = hat(Z omega)/2` with `Z = tr(Ubar) I - Ubar` gives
`omega = 2 Z^-1 axial(skew(R^T dFbar))`. Then `dqhat_k = R^T dP_k - omega x qhat_k` and

```
s   = sum_k qhat_k x g_k
n   = Z^-1 s
f_a = R ( sum_k H_ak g_k - n x gbar_a )
```

The second term is the reaction of the rotation to the hourglass amplitudes. It vanishes
when `s = 0`. `Z` is positive definite for any positive-definite `Ubar`.

**Tangent.** `K_h(u)` is the derivative of `f`, column by column (direction `du`):

```
B      = R^T dFbar,   omega = 2 Z^-1 axial(skew B)
dqhat_k = R^T dP_k - omega x qhat_k,   dg_k = sum_l A_kl dqhat_l
dUbar  = B - hat(omega) Ubar,   dZ = tr(dUbar) I - dUbar
ds     = sum_k (dqhat_k x g_k + qhat_k x dg_k),   dn = Z^-1 (ds - dZ n)
df_a   = R ( omega x b_a + sum_k H_ak dg_k - dn x gbar_a ),   b_a = sum_k H_ak g_k - n x gbar_a
```

It is the Hessian of `Pi_h`, so it is symmetric. The kernel evaluates it as 24 directional
derivatives per element in registers, inside the same element loop as the base
`_tl_accumulate_tangent`, and adds it to `Sim.Ktangent` once per element. No per-element
dense hourglass field is stored.

**Polar decomposition.** `R` comes from the scaled Newton iteration
`R <- (gamma R + R^-T / gamma)/2`, `gamma = sqrt(|R^-1| / |R|)` (Higham), run for a fixed
number of iterations that reaches f64 round-off for the stretches of interest. A mean
deformation with `det Fbar <= 1e-10` has no proper rotation. Its element force is set to NaN,
so the nonlinear solve rejects the iterate instead of continuing with an arbitrary frame, and
the event is counted in the element's `det(F)` counter (`Element.check_detF_warnings`).

**Tangent modes.** With `geometric_stiffness: true` (default) the full tangent is assembled.
With `geometric_stiffness: false` the base element omits its initial-stress term; the
stabilisation tangent stays consistent. This is an approximate tangent mode, and the
configuration warns about it.

## Dynamics

**Implicit (Newmark).** The implicit-dynamic residual is `f_int(u) + M a(u) - f_ext` and its
tangent `K + M / (beta dt^2)`, with `f_int` and `K` from the same integrator calls as the
quasi-static route, so the stabilisation enters both without extra wiring. The mass is the
integrator's one-point HRZ lumped mass (`rho |det J(0)|` per element node).

**Explicit (central difference).** The stabilisation enters through `Calc_Inner_Force`. The
stable step adds the stabilised element bound to the P-wave CFL:

```
omega_e^2 = lambda_max(K_0,e + K_h,e) / m_e      (reference state, m_e = rho |det J(0)|)
dt = min( cfl_factor * h_min / c_p ,  cfl_factor * 2 / max_e omega_e )
```

By Irons' theorem `max_e omega_e` bounds the assembled lumped system's largest frequency, so
`2 / max_e omega_e` is a stable central-difference step. The P-wave estimate alone is not:
on the 4 x 1 x 1 test cantilever it gives `dt * omega_max = 2.22 > 2`. The bound is computed
once at setup on the host (`hex8_stabilised_max_frequency_squared`, C from the ticonstit host
twin `hooke_stress_host`) and stored on the integrator; under TL it uses the reference
stiffness.

**Energy accounting.** `hourglass_energies()` reports the base strain energy and `Pi_h`
separately. For the linear route the central-difference scheme conserves
`1/2 v^T M v + E_base + Pi_h - dt^2/8 a^T M a` exactly, and that is the work balance checked:
after a tip impulse it equals the impulse's kinetic energy to round-off. No viscous hourglass
damping is added.

## Small-strain J2 plasticity (elastic stabilisation)

On the plastic integrator (`FE_integrator_Disp_Plastic`, small-strain route) the one-point
element splits the response in two:

```
eps_bar  = Bbar u                         (mean-gradient strain, one return-map point)
sigma    = CPP(eps_bar - eps_bar_n, sigma_n, peeq_n)    (ticonstit Closest_Point_Projection)
f        = V0 Bbar^T sigma  +  K_h u
K        = V0 Bbar^T M C_alg Bbar  +  K_h       (C_alg = get_Cep_cpp_alg at the same point)
```

The return map, its history (`Stress0`, `PEEQ0`, archived only at a converged step) and its
algorithmic tangent are the constitutive ones, evaluated at the mean-gradient strain; tifem
adds nothing to them. The stabilisation is the elastic `K_h` above, built from the shear
modulus of the bound elastic law. It is stateless in `u`: trial evaluations, rejected
iterates and unloading leave it unchanged, and `Pi_h = 1/2 u^T K_h u` at every state.

**This is an approximation, stated as such.** A plastically consistent stabilisation would
scale the fluctuation stiffness with the current deviatoric tangent (the decision record's
state-dependent extension). With the elastic coefficient the hourglass modes stay as stiff as
in the elastic element while the mean response softens, so in a yielded state the
stabilised element is stiffer than selective integration of the elastoplastic law in the
non-affine modes; the error vanishes for affine fields (patch test) and grows with the
non-affine content of the plastic flow. The pair `(f, K)` is still exactly consistent, so
Newton converges quadratically.

Quasi-static only: the return map receives the strain increment with `Sim.dt = 1`, which
`QuasiStaticStrategy` enforces before every residual and tangent evaluation. The plastic
small-strain tangent is state dependent, so the strategy forces the operator to rebuild it at
every Newton iterate (lesson L491; before that fix every plastic small-strain route reused
its first tangent).

**Total-Lagrangian plasticity is refused.** The corotational (Hughes-Winget) and
finite-strain TL plastic routes assemble their tangent through `_tl_store_cmat_kernel` /
`_tl_contract_kernel`, whose midpoint tangent is itself not the derivative of the force.
The stabilisation is not wired into these corotational TL plastic passes, and plastic
dynamics is not qualified with it, so `SimConfig` and the integrator both refuse the
combination.

## Explicit TL Johnson-Cook with phase field (state-scaled stabilisation)

Issue #976. On the explicit total-Lagrangian phase-field route (`MechanicalVPFIntegrator`, the
fem/12-type impact configurations) the one-point element follows the material state: the
stabilisation stiffness softens with plastic flow and degrades with the damage of the
deviator.

**Base element.** As on the elastic route, the single return-map point uses the mean
gradient: `Fbar = I + U^T gbar`, the mid-configuration spatial gradient `gbar Fmid^-1`
(`Fmid` at `(U_n + U_n+1) / 2`) enters the unchanged Hughes-Winget kinematics and the
effective-stress return (`Closest_Point_Projection_eff`, or `CPP_EOS_eff` with an EOS), and
`Bbar`, `Bbar_NL` and `V0` assemble the force. The return map, its history and the phase-field
drive accumulation are those of the route; for affine fields the element is exact (patch
test). `det Fbar` is the element `v / V0`, so the integrator's `_volumetric_J` seam passes it
unchanged to every volume reader (the EOS pressure `J_np1`, the EOS energy path integral
`ln J_n`, `ln J_n+1` and the drive accumulator's `J`, and the phase-field spall drive's
`ln J`, read through `MechanicalVPFIntegrator.tl_volume_ratio`). One-point + hourglass control and full
integration + F-bar (`mesh.volumetric: fbar`, [fbar-hex8.md](fbar-hex8.md)) are separate
compile-time paths; the integrator refuses both together.

**Stiffness scale.** Per element and step, `s = omega_dev * r_ep`, applied to the elastic `A`:

- `r_ep = tr(C_alg,dev) / tr(C_el,dev)` in `[0, 1]`, the mean eigenvalue of the step's
  effective algorithmic deviatoric tangent relative to `2 mu` (ticonstit
  `EVP_Uni.deviatoric_tangent_shear_ratio`, the same tangent as `get_Cep_cpp_alg`). It is
  exactly 1 in an elastic step; in J2 flow the base is scaled by
  `beta = vm / (vm + 3 mu dlambda)` and the flow-normal direction by the rank-1 term, so
  `beta - 0.2 <= r_ep < beta` for non-negative hardening. An isotropic scale is used because
  the hourglass fluctuation is not aligned with the flow normal.
- `omega_dev` is the factor the return applies to the deviator, including the deviatoric spall
  closure (ticonstit `PFDamageCoupling.deviatoric_factor`), so a closed spall crack keeps its
  hourglass stiffness and an open one loses it with the deviator. The closure is tested at the
  mean stress the return tests it at: with linear bulk the isochoric return keeps the trial
  mean, the end mean of the effective stress; with an EOS, `-p_eos(1/J_n+1 - 1, E_n)` at the
  start-of-step internal energy (ticonstit `EVP_Uni.eos_closure_mean_stress`, which
  `CPP_EOS_eff` uses itself), not the end mean, which carries `E_n+1`. `r_ep` is the same with
  an EOS: the EOS return has the same radial deviatoric return.

**Incremental, energy-safe update.** A total form `f = s A qhat` would inject energy whenever
`s` grows (elastic unloading after flow, a spall crack closing). The element instead carries
its corotated generalised force `g` (4 x 3) and `s`, archived at every accepted step:

```
c        = min(1, s_n+1 / s_n)                          (soften: scale g; stiffen: keep it)
g_n+1    = c g_n + s_n+1 A (qhat_n+1 - qhat_n)
f_a      = R ( sum_k H_ak g_k - n x gbar_a ),   n = Z^-1 sum_k qhat_k x g_k
```

`f` is the force conjugate to `g` through `dqhat` (the TL force above with `g` in place of
`A qhat`): objective, free of net force and moment. With `E_h = 1/2 g . (s A)^-1 g`, a change
of `s` at fixed amplitudes takes `E_h` to `E_h min(s_n, s_n+1) / max(s_n, s_n+1) <= E_h`, and
the step adds the trapezoidal work `1/2 (c g_n + g_n+1) . dqhat`. Hence `W_h = E_h + D_h` with
`D_h` non-decreasing: the stabilisation never returns more work than it received. Damage
enters once per change of `s`, never once per step, so nothing compounds (lesson
L20261105-hgh1). Since `s <= 1`, the reference element frequency bound stays a stable step.
With an EOS that owns the pressure, the bound's bulk modulus is the larger of the elastic one
and the EOS reference `rho0 C0^2`, as in the P-wave CFL.
`hourglass_energy_balance()` returns `(E_h, W_h, D_h)` per element and
`hourglass_stiffness_scale()` the last `s`; `hourglass_energies()` reports `E_h` in its second
column (the first is NaN on this route). The explicit strategies commit the state when they
archive the step.

No tangent is assembled on this route (explicit only).

## Configuration

```yaml
mesh:
  element_type: hex8
  hourglass_control: deviatoric_fluctuation  # default: none
  # integration: reduced                     # implied when hourglass_control is set
```

| `integration` | `hourglass_control` | Behaviour |
|---|---|---|
| omitted or `full` (default) | `none` (default) | 2x2x2 Gauss HEX8: rank-sufficient tangent on every route; volumetric locking near incompressibility. |
| omitted or `reduced` | `deviatoric_fluctuation` | Mean-gradient one-point HEX8 plus `K_h`, as above. |
| `reduced` | `none` | Legacy one-point HEX8, **unstabilised**: rank deficient, centre-point gradient. Explicit opt-in only. |
| `full` | `deviatoric_fluctuation` | Refused (would double-count the deviatoric stiffness). |

**Default (issue #533).** Before the public beta, a HEX8 mesh without an `integration` key
ran the unstabilised one-point element. It now runs full 2x2x2 integration, so a
configuration that sets nothing gets a well-posed element. Full integration was chosen over a
stabilised default because the stabilisation's envelope (below) excludes most production
routes (updated Lagrangian, thermal, phase-field and GTN damage, EOS, several materials, TL
plasticity, plastic dynamics, f32): a stabilised default would either refuse those
configurations or switch element silently by material. Full integration is wired on every
integrator. Its costs are eight Gauss points per element (eight times the constitutive
updates and history storage) and volumetric locking for near-incompressible response; at
`nu = 0.4999` a full-integration cantilever keeps 22 % of its `nu = 0.3` deflection where the
stabilised element keeps 97 % (`test_hex8_hourglass_bending.py`). Inside the envelope,
`hourglass_control: deviatoric_fluctuation` is the recommended choice for near-incompressible
elasticity and small-strain J2 plasticity. A configuration that relied on the old default and
must reproduce earlier numbers sets `integration: reduced` explicitly.

`SimConfig` refuses `deviatoric_fluctuation` before a run unless every condition holds:

- `element_type: hex8` with `integration: reduced` (a `full` or `hex8_full` selection would
  double-count the deviatoric stiffness) and no `cohesive_block`;
- `physics.mechanics.formulation: small_strain` or `total_lagrangian` (the latter warns that
  `geometric_stiffness: false` gives an approximate tangent);
- no enabled `physics.thermal` (the thermal PDE); `physics.damage` only as phase field on the
  explicit route below (GTN is refused);
- exactly one material with `Elastic.model: isotropic`, and either
  - no `HyperElastic`, `GTN`, `EOS`, `PF_model`, `Cohesive`, `Behaviour`, `Criterion` or
    `orientation` block and
    - `type: Elastic` without `Plastic` (any `formulation` above, any `analysis_type`), or
    - `type: PowerLawSimp` or `PowerLawModel` with a `Plastic` block, on
      `formulation: small_strain` with `analysis_type: quasi_static` only; or
  - `type: JohnsonCook` with `Plastic` and `PF_model` (spall, ASB or coupled, either
    deviatoric spall closure), `physics.damage.model: phase_field`, on
    `formulation: total_lagrangian` with `analysis_type: explicit_dynamic`, with or without an
    `EOS` block (the return then takes its pressure from the EOS), and no `HyperElastic`,
    `GTN`, `Cohesive`, `Behaviour`, `Criterion` or `orientation` block;
- `optimization.ti_type: f64`.

The route matrix in `tests/unit/config/test_hourglass_control_schema.py`
(`test_route_acceptance_matrix`) lists which combinations are accepted and which refused:

| Route | Accepted |
|---|---|
| Elastic, small strain: quasi-static, implicit dynamic, explicit dynamic | yes |
| Elastic, total Lagrangian: quasi-static, implicit dynamic, explicit dynamic | yes |
| J2 power law, small strain, quasi-static | yes |
| J2 power law, small strain, implicit or explicit dynamic | no |
| J2 power law, total Lagrangian (any analysis) | no |
| Johnson-Cook + phase field, total Lagrangian, explicit dynamic, with or without EOS | yes |
| Johnson-Cook + phase field with GTN, thermal PDE, several materials, f32, small strain, implicit / quasi-static or F-bar | no |
| Johnson-Cook without phase field | no |
| Any other material type, or extra model blocks | no |

At build time the operator factory also refuses a bound law that is not
`ticonstit` `ElasticIsotropic`, a strain convention other than tensorial (`is_eng = 2`), and
any cell that fails the geometry checks above.

## Elements and routes covered

Only the linear 8-node hexahedron with one-point integration, through the elastic mechanical
integrator (`FE_integrator_Disp_Elastic`) on its small-strain route and its constant-`C`
St Venant-Kirchhoff total-Lagrangian route, and through the plastic integrator
(`FE_integrator_Disp_Plastic`) on its ungrouped small-strain return-map route, and through
the explicit phase-field mechanical integrator (`FE_integrator_Disp_VPF`) on its TL
corotational route. The element-level apply lives in `FE_integrators/_hourglass_assembly.py`
(`HourglassAssemblerMixin`). The integrators also refuse the unsupported routes themselves
(`_hourglass_route_error`; the VPF one refuses small strain, F-bar, the composition seam,
laws without `deviatoric_tangent_shear_ratio` and EOS laws without `eos_closure_mean_stress`), so a configuration that bypasses
`SimConfig` fails at build time. The oriented, field and history elastic TL routes, the
grouped, EOS-composed and TL plastic routes, HEX20, tetrahedra, cohesive elements, the
implicit phase-field and GTN integrators and the thermal/phase-field scalar equations are
unchanged.

The factors `H` and `A` are precomputed once per element on the host
(`tifem.Elements.hex8_hourglass`); `K_h` itself is never stored. `Calc_Inner_Force` applies
`f_h = Q A Q^T u_e` once per element as three contractions (`q = H^T U`, `p = A q`,
`f = H P`), and `get_E_tangent` forms the 24 x 24 block `Q A Q^T` in registers from `H` and
`A` and adds it to the element tangent once per element. `Sim.Ktangent`, `Sim.GlobalDiag`,
the block-Jacobi blocks, `Mat_Vec_Ku` and the assembled CSR / hp_multigrid operator therefore
all carry the same operator. `Sim.Stress` / `Sim.Strain` hold the mean-point values
`C eps_bar` and `eps_bar`, not a reconstruction of the non-uniform deviatoric stress.
`MechanicalIntegrator.hourglass_energies()` returns the per-element base energy
`1/2 V0 eps_bar^T M C eps_bar` and stabilisation energy `Pi_h` (through the same factor
apply) separately; on the plastic route the base column is NaN (the stored energy is path
dependent and not tracked there). They are not yet written by the output pipeline.

### Factored stabilisation tangent (experimental)

```yaml
allow_experimental: true
mesh:
  element_type: hex8
  hourglass_control: deviatoric_fluctuation
  hourglass_tangent: factored   # default: assembled
```

With `assembled` (the default) `K_h` is folded into the element tangent `Sim.Ktangent`. With
`factored` it stays out of that field and is applied matrix-free as `H (A (H^T u))` on top of
the bulk product. The operator equals the assembled one to round-off, not bit for bit. Every
consumer of the tangent takes its `K_h` part from the factors:

| Consumer | How it receives `K_h` |
|---|---|
| Operator application (`Mat_Vec_Ku`) | factored product added to the bulk product |
| `preconditioner: diagonal` (`Sim.GlobalDiag`) | diagonal of `K_h` added at each assembly |
| `preconditioner: block_jacobi` | nodal 3x3 blocks of `K_h` added to the scatter |
| `preconditioner: hp_multigrid` (global CSR matrix) | dense `K_h` formed on the host and added to the element matrices |

Code that reads `Sim.Ktangent` directly sees the bulk part only; the integrator's
`hourglass_element_stiffness()` returns the missing `K_h`.

`factored` is an experimental option (`../api/stability.md`). `SimConfig` accepts it only with
the top-level `allow_experimental: true`, `hourglass_control` set, `formulation: small_strain`,
a `type: Elastic` material and a quasi-static or implicit dynamic analysis. The
total-Lagrangian tangent depends on the element rotation and stays assembled, the plastic
integrator assembles `K_h`, and explicit dynamics applies no tangent; these are refused.

**Status: not qualified as a default.** Measured on a GB10 in f64 for one tangent assembly
followed by K applications, as the time of the factored form over the assembled form:

| Backend | Elements | K = 1 | K = 10 | K = 50 |
|---|---|---|---|---|
| CUDA | 4,096 | 0.25 | 0.41 | 0.77 |
| CUDA | 262,144 | 0.54 | 0.78 | 1.04 |
| CPU | 4,096 | 0.23 | 0.72 | 1.26 |
| CPU | 262,144 | 0.23 | 0.68 | 1.17 |

It is faster when a tangent is applied a few times and slower when it is applied many times.
The first launch is slower (1.87 s against 1.51 s on CUDA). The small-strain operator
assembles its tangent once and reuses it until the stiffness changes, so the number of
applications per assembly is large and the factored form is expected to be slower on this
route. Before it can become a default it needs the measured
number of Krylov applications per tangent assembly on real decks, and the total-Lagrangian
route.

### Storage and cost

Per element, in doubles, on top of the element tangent `Sim.Ktangent` (24 x 24) that every
route already stores:

| Field | Shape | Doubles |
|---|---|---|
| `H` | 8 x 4 | 32 |
| `A`, packed upper triangle | 78 | 78 |
| mean gradients | 8 x 3 | 24 |
| volume `V0` | 1 | 1 |
| energy diagnostics (base, `Pi_h`) | 2 | 2 |
| **total** | | **137** |

The incremental explicit phase-field route adds `g` (12), `s` (1) and `(E_h, W_h)` (2), current
and archived: 30 doubles per element.

Storing `K_h` as a dense 24 x 24 block instead would take 576 + 24 + 1 + 2 = 603 doubles per
element. The factor apply costs 96 + 144 + 96 = 336 multiply-adds per element and force
evaluation, against 576 for a dense `K_h u`. Forming the dense block for the tangent costs
576 x 16 multiply-adds per element, once per tangent assembly (once per solve on this
constant-stiffness route).

## Verification

| Case | Test |
|---|---|
| Host gradients match the Taichi `get_dN`; node order and `rank(T) = 4` | `tests/unit/elements/test_hex8_hourglass_stiffness.py` |
| Unstabilised element: 18 nulls; stabilised: exactly 6, all rigid (cube, aspect-ratio sweep, distorted cells) | same |
| The 12 spurious directions of the base operator, found independently, each carry positive stabilisation energy | same |
| No force or energy on translations, infinitesimal rotations and the six constant-strain fields | same |
| `K_0 + K_h` equals selective deviatoric integration; result independent of the basis `Q` | same |
| Mean volume and gradients against a 4x4x4 oracle on warped cells; inverted and degenerate cells refused | same |
| Taichi element tangent equals the host `K_0 + K_h`; matrix-free `Mat_Vec_Ku` equals the assembled matrix | `tests/integration/elements/test_hex8_hourglass_assembly.py` |
| Central finite differences of the internal force against the tangent, and of the energy against the force, over a step sweep | same |
| Multi-element distorted patch: an affine field leaves no interior nodal force and no stabilisation energy | same |
| Cantilever bending converges toward the refined full-integration answer; no volumetric locking at `nu = 0.4999` | `tests/integration/elements/test_hex8_hourglass_bending.py` |
| Manager-level quasi-static solve matches a direct solve of the assembled operator | same |
| #533 constrained-block spectrum: `4n - 1` near-null modes unstabilised, none stabilised | `tests/regression/hpmg/test_issue533_hex8_hourglass_spectrum.py` |
| TL: small-strain limit equals `K_0 + K_h`; kernel `Pi_h` equals a scipy-polar host oracle | `tests/integration/elements/test_hex8_hourglass_total_lagrangian.py` |
| TL: energies invariant, forces covariant, tangent `K -> Q K Q^T` under a finite rotation plus translation, for undeformed and predeformed non-affine states | same |
| TL: affine finite deformation (stretch, shear, rotation) leaves no interior force or stabilisation energy and uniform `E`, `sigma` | same |
| TL: symmetric tangent; FD force/tangent and energy/force converge at second order to round-off | same |
| TL: trapezoidal work along a path converges at second order to the stored energy | same |
| TL: `det Fbar <= 0` yields a non-finite force, a counted `det(F)` event and NaN `Pi_h`; a large-deflection `solve_static` converges | same |
| Explicit: dt within the stabilised element bound; after a tip impulse the discrete energy (kinetic + base + `Pi_h` - dt^2/8 a.M.a) equals the impulse work over 400 steps; both energies exercised | `tests/integration/time_integration/test_hex8_hourglass_dynamics.py` |
| Implicit: free vibration in the first mode of `(K_0 + K_h, M)` follows `cos(n omega_h dt)` with `tan(omega_h dt / 2) = omega dt / 2`; stabilised `omega_1` below full integration | same |
| Plastic: in a yielded state (shear 10x yield plus non-affine noise) FD of the force converge to the tangent | `tests/integration/elements/test_hex8_hourglass_plasticity.py` |
| Plastic: a trial evaluation at another state leaves the force unchanged; `Pi_h = 1/2 u^T K_h u` in a plastic state | same |
| Plastic: load / unload / reload cycle converges in at most 8 Newton iterations per step, unloads elastically, `PEEQ` never decreases, `Pi_h` stays `1/2 u^T K_h u`, no node passes the tip deflection | same |
| Plastic: the same cycle without control drifts in hourglass modes past twice the tip deflection | same |
| Plastic: #533 spectrum on a block yielded at 8x the yield strain: `4n - 1` near-null modes unstabilised, none stabilised | `tests/regression/hpmg/test_issue533_hex8_hourglass_spectrum.py` |
| Plastic integrator route gate: only the ungrouped small-strain route accepts the control (TL, grouped, EOS, finite-strain state refused) | `tests/integration/elements/test_hex8_hourglass_plasticity.py` |
| Quasi-static plastic Newton rebuilds the tangent at every iterate (L491) | `tests/integration/manager/test_quasi_static_plastic_tangent_refresh.py` |
| Explicit TL JC + PF: affine finite deformation (rotation, shear, stretch) on a distorted block, elastic and yielded: no interior force, no hourglass work, uniform stress and `PEEQ` | `tests/integration/time_integration/test_hex8_hourglass_explicit_vpf.py` |
| Explicit TL JC + PF: each of the 12 modes stores `1/2 s qhat.A.qhat` (host polar oracle); `s = 1` elastic, `beta - 0.2 <= s < beta` in JC flow, and damaged `s` scales by the return's own deviatoric degradation (closure: tension below compression) | same |
| Explicit TL JC + PF: elastic and plastic free vibration: the internal work never goes negative (no kinetic-energy growth), the kernel's `E_h` equals the host `1/2 g.(sA)^-1 g` and the nodal work of the hourglass forces never falls below it | same |
| Explicit TL JC + PF: frozen spall damage with `mean_stress_unilateral` and a breathing mode: `s` toggles with the mean-stress sign, `W_h = E_h + D_h`, `D_h` non-decreasing | same |
| fem/12-like 3 x 3 x 30 bar, 200 m/s off-axis impact, reduced + stabilised against full integration: arrival and peak stress agree; full integration's point stresses spread by GPa inside an element and the impact zone dilates (`ln J` 0.19), the stabilised `ln J` stays below `peak / K` (0.023); hourglass work 0.3 % of the impact energy | `tests/regression/test_hex8_hourglass_vpf_bar.py` |
| fem/12-like free bar with a Grueneisen EOS, 400 m/s off-axis velocity jump, reduced + stabilised against full + F-bar: momentum conserved, internal work never negative, `W_h = E_h + D_h`; the mean effective stress is `-p_eos` at the element `J` of the mean gradient; on elastic steps `s` equals the EOS return's deviator factor (closure at the EOS mean stress), on plastic steps it never exceeds it; impact-zone peak pressure within 3 %, peak-pressure map and layer histories within 12 % / 15 % (rel. L2) | `tests/regression/test_hex8_hourglass_vpf_eos_bar.py` |
| Configuration acceptance, every refusal above and the route matrix | `tests/unit/config/test_hourglass_control_schema.py` |

All tests run on CPU in f64.

## Outside this increment

These items from the decision record are open:

- **Dynamics on TL and with viscous control.** Dynamics is verified on the small-strain route;
  TL dynamics uses the same force and tangent calls but has no dedicated dynamic test, and its
  stable-step bound uses the reference stiffness. Viscous hourglass damping is not provided.
- **GPU and f32.** The kernels are backend-agnostic but uncertified off CPU/f64; `f32`
  configurations are refused.
- **Plasticity beyond the explicit PF route.** The state-scaled stabilisation exists on the
  explicit TL phase-field route only; TL plasticity without phase field,
  implicit plastic dynamics and the grouped plastic routes remain refused, as does an EOS
  outside the explicit phase-field route, where an EOS is supported.
- **Other materials.** Anisotropy, GTN damage and FE² need the extension contracts of the
  decision record (frame handling, state-dependent derivatives, failure semantics).
- **Remaining accuracy and performance gates.** Torsion, systematic distortion sweeps,
  output wiring of the energies and the preprocessing/solve timing comparison.
