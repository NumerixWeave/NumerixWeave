# Thermal expansion (eigenstrains)

tifem removes stress-free strains from the kinematics before every constitutive law, through
`ticonstit.eig_strain` (library page: `docs/libs/ticonstit/eigenstrains.md`). Thermal expansion is
the only eigenstrain today; the switch is a list so moisture swelling or phase-change strain can
join it.

## Switching it on

```yaml
physics:
  mechanics:
    eigenstrains: [thermal]          # default []: no eigenstrain, whatever the cards say
  thermal:
    enabled: true                    # the nodal temperature drives; rate-form plastic cards may
                                     # run with false (adiabatic drive, see below)
    coupling: staggered

materials:
  - id: 0
    Thermal:
      thermal_expansion: 12.0e-6     # alpha [1/K], isotropic
      stress_free_temperature: 293.15  # [K], no default
      # or, orthotropic along the card's orientation axes (exclusive with thermal_expansion):
      # thermal_expansion: 0.0
      # thermal_expansion_principal: [1.0e-5, 2.5e-5, 4.0e-6]
```

- `stress_free_temperature` [K] is the temperature at which the card is stress-free. It has no
  default and is required on every card with nonzero expansion when `thermal` is listed. It is
  **not** `T_ref`, which is the Johnson–Cook / Voce thermal-softening reference.
- Without `eigenstrains: [thermal]` nothing in tifem reads `thermal_expansion` (no route passes
  a temperature increment to a return map or an EOS), so it has no mechanical effect; the build
  warns (`UnreadThermalExpansionWarning`) when a card sets it with the thermal PDE enabled.
  `stress_free_temperature` / `thermal_expansion_principal` are refused without the switch.
- Negative coefficients (contraction on heating) are accepted on both keys; non-finite ones are
  refused.
- A card with zero expansion contributes nothing and compiles to the same kernels as before.

## What the law receives

Units: strain dimensionless, temperature K, $\alpha$ 1/K. Voigt order `(xx, yy, zz, xy, xz, yz)`,
raw tensorial shear.

| Route | Mechanical quantity |
|---|---|
| Elastic, small strain | $\varepsilon - \varepsilon^*(T)$ |
| Elastic, Total Lagrangian (SVK, stateless hyperelastic, anisotropic `eval_pk2`) | $F_\text{mech} = F\,F^{*-1}(T)$, $F^* = \exp\varepsilon^*$; PK2 and tangent pulled back: $S = \det F^*\,F^{*-1} S_\text{mech} F^{*-T}$ |
| Rate-form plastic, small strain and corotational TL | $D - [\varepsilon^*(T) - \varepsilon^*(T_c)]/\Delta t$, $T_c$ = committed `EigTemp0` |

`Sim.Strain` keeps the total strain (small strain) or the total Green–Lagrange strain (TL), so
free expansion shows $\varepsilon = \alpha\Delta T$. `Sim.Stress` is the Cauchy stress, which on the
TL routes equals the law's Cauchy stress at $F_\text{mech}$.

**Tangent.** On small strain an eigenstrain has no displacement derivative and the tangent is
unchanged. On TL the material tangent is the law's tangent at $F_\text{mech}$ pushed through
$G = F^{*-1}$: $\mathbb{C}_{IJKL} = \det F^*\,G_{Ii}G_{Jj}G_{Kk}G_{Ll}\,\mathbb{C}_{\text{mech},ijkl}$
(about $e^{-\alpha\Delta T}\mathbb{C}_\text{mech}$ for isotropic expansion), and the geometric
stiffness uses the pulled-back $S$. A finite-difference check of the assembled tangent against
the internal force covers the small-strain, SVK, anisotropic `eval_pk2` and Neo-Hookean routes
and the small-strain rate form. The corotational TL rate-form tangent of the default
`tl_tangent: symmetric` (and of `exact`) is not the exact derivative of its force with or
without an eigenstrain (relative mismatch 4.9e-5 in the test); its check is that the
eigenstrain increment leaves that mismatch unchanged. `tl_tangent: consistent` is the exact
derivative, eigenstrain increment included (see below).

**Frames.** Orthotropic coefficients are principal values in the card's material frame. The
small-strain and TL total forms and the small-strain rate form rotate them with the element
orientation `R_palette[orient_id[e]]` (identity without an `orientation` block). The
corotational (Hughes–Winget) plastic route carries the material rotation of each Gauss point,
$Q_n$ (`EigRot0`), like the stress: $Q_{n+1} = R_{1/2}R_{1/2}Q_n$ from the element orientation,
with $R_{1/2}$ the half-step rotation the stress update uses. Its return map receives
$D_\text{mid}$, the rate on the midpoint configuration, unrotated, together with the carried
stress rotated to the midpoint, $R_{1/2}\sigma_n R_{1/2}^T$. The material frame of that
configuration is $R_{1/2}Q_n$, and the eigenstrain increment is expressed there, so the
mechanical rate $D - \dot\varepsilon^*$ and the carried stress are in one frame.

Both a freely expanding body under a superposed rigid rotation and a body whose shape is held
while it rotates converge at second order in the step. Measured on the NumPy reference that
`test_eigenstrain_corotational_orthotropic.py` pins the route to (1 rad about $(1,2,3)$,
orthotropic $\alpha\,\Delta T$ up to $9\times10^{-3}$, 20 to 320 steps): free body
$|\sigma|/(2G\varepsilon^*_\text{max})$ from $5.6\times10^{-4}$ to $2.2\times10^{-6}$, held
shape relative stress error from $5.6\times10^{-5}$ to $2.2\times10^{-7}$, both order 2.00.

**Tangent of the corotational route.** The `symmetric` and `exact` tangents omit the
displacement derivative of $R_{1/2}$ in the rotated stress carry. An orthotropic increment
expressed in $R_{1/2}Q_n$ also depends on the displacement through $R_{1/2}$, and they omit
that term as well (no new approximate term is added). The finite-difference mismatch measured
under a 0.2 rad spin increment, with and without the orthotropic increment, is listed in
`test_eigenstrain_corotational_orthotropic.py`. `tl_tangent: consistent` keeps every one of
these terms. The increment in the midpoint frame is $\Delta\varepsilon^*_m = R_{1/2}XR_{1/2}^T$
with $X = Q_n\,\Delta d\,Q_n^T$ fixed during the step, so its variation is
$w\,\Delta\varepsilon^*_m - \Delta\varepsilon^*_m\,w$ with $w = \delta R_{1/2}R_{1/2}^T$, and the
law's strain argument varies as
$\delta E - (w\,\Delta\varepsilon^*_m - \Delta\varepsilon^*_m\,w)$. An isotropic increment commutes
with $w$ and adds nothing. The carried frame $R_{1/2}R_{1/2}Q_n$ is state for the next step
and has no derivative in the current one. `test_consistent_tl_tangent_eigenstrain.py` compares
the assembled tangent with central differences of the force for both kinds of expansion, in
the elastic range and past yield.

## Which temperature the mechanics sees

The current temperature $T$ is the nodal `Sim.Temperature` interpolated to the Gauss point with
the element shape functions, as it stands when the mechanical pass runs. A time-dependent
temperature condition only rewrites its constraint value at the start of a step;
`Sim.Temperature` takes the new value in the thermal solve, not before.

- Quasi-static stagger: mechanics runs **before** the thermal solve of the same pass, so pass 1
  of a step sees the previous step's converged field everywhere (prescribed nodes included) and
  pass $k$ sees the thermal solution of pass $k-1$. At stagger convergence the last mechanical
  pass saw $T^{(k-1)}$, within the thermal stagger tolerance of the final $T^{(k)}$. The stagger
  stops on the relative change
  $\lVert T^{(k)} - T^{(k-1)}\rVert / \max(\lVert T^{(k)}\rVert, 1\,\text{K}\sqrt{n})$
  (nodal L2 norms, $n$ nodes) below `solver.thermal.stagger_tol` (default `1e-6`), together
  with the displacement and phase-field checks; `solver.thermal.rtol` is only the linear
  solve's tolerance. The displacement check is relative too:
  $\lVert u^{(k)} - u^{(k-1)}\rVert / \max(\lVert u^{(k)}\rVert, 10^{-6} D\sqrt{n})$
  below `solver.mechanical.stagger_tol` (default `1e-6`), with $D$ the diagonal of the
  reference bounding box of the mesh. Both measures are dimensionless, so they do not depend on
  the unit system or the mesh size. The displacement floor is the norm of a field that moves
  every node by $10^{-6} D$ (a microstrain over the body): a body at rest converges on the
  first check instead of comparing round-off with round-off, and below that size the check
  becomes absolute, at $10^{-6} D$ times the tolerance per node. A large prescribed rigid
  motion enters $\lVert u\rVert$ and loosens the check in absolute terms; tighten the
  tolerance for such loading. The phase-field check stays an
  absolute L2 change (the field lies in $[0, 1]$) against `solver.damage.stagger_tol`, and
  `solver.damage.max_stagger` caps the passes (10 without a `solver.damage` block). A step
  that runs out of passes follows `solver.thermal.on_stagger_failure`. Under `raise` (default)
  the step fails: it is rolled back to the last accepted state and retried with a smaller dt
  (`solver.time.cutback`), and the run stops with `CutbackBudgetExhausted` when the cuts are used
  up. With `solver.time.cutback.enabled: false` the run stops at once. The message names the pass
  count and each field change against its tolerance. `accept_last` keeps the last pass, commits it
  like a converged step (stress, strain, plastic state, eigenstrain start temperature, phase
  field and drive history advance), logs a warning and reports the step as not converged. The
  displacement check is this route's mechanical convergence test (one linear solve per pass), so
  an accepted step is not in equilibrium to `solver.mechanical.stagger_tol`. The first
  pass compares with the step start, so with `max_stagger: 1` any step in which a field moves is
  unconverged. A pass whose mechanical or phase-field linear solve failed never
  counts as converged; if it is the last one, the step is cut under either policy. With
  the cut-back off, `raise` stops the run and `accept_last` goes on without committing the step.
  A failed thermal solve, a failed direct mechanical solve, a failed local return and a
  non-finite field also cut the step. Every sub-step is one backward-Euler step with its own dt
  from the last accepted temperature, so the plastic heat of a rejected trial does not count. For the mechanical solve the message names
  the solver, the preconditioner, the iterations, the residual and its tolerance: raise
  `solver.mechanical.nk_krylov_maxiter` (500 iterations when the deck does not set it) or use a
  stronger `solver.mechanical.preconditioner`, for example `hp_multigrid` on a large mesh. The
  thermal solve follows `solver.thermal.preconditioner`,
  `rtol` and `maxiter`; with the cut-back off the run stops when it fails.
- `implicit_dynamic` (elastic and rate-form routes): one mechanical solve per step, before the
  thermal step, so the mechanics of step $n$ sees the temperature at the end of step $n-1$.
  Under a prescribed ramp the thermal stress lags the temperature by one step.

**Without the thermal PDE** (`physics.thermal.enabled: false`, rate-form plastic cards only,
quasi-static, implicit dynamic or explicit dynamic; any other configuration is a config error or
a refusal naming the route): $T$ is the adiabatic Gauss-point temperature accepted at the end of
the previous step, i.e. the plastic-work heating up to then. On the implicit routes that is the
committed `El_Temp0`; the current iterate `El_Temp` moves with the plastic multiplier inside the
return map, and reading it would couple the eigenstrain to the multiplier within the step and add
a tangent term, so it is not read. Explicit dynamics has no `El_Temp0`: its return map runs once
per step on the live state, so at the start of step $n$ the live `El_Temp` holds the heating
accepted up to step $n-1$. The integrator reads it at each Gauss point before the return map of
that point overwrites it, and records that value (not the heated one) in `EigTemp`. Both
analyses therefore have the same one-step lag, which converges to the un-lagged result at first
order in the step. With the thermal PDE on, the conducted temperature drives (it already
receives the plastic heat source), so heat is not counted twice.

Under explicit dynamics an initial temperature different from `stress_free_temperature` enters
as a step load at $t = 0$ (the whole initial eigenstrain in the first step's return map), which
excites the waves a sudden temperature jump would. The eigenstrain does not change the stiffness
or the density, so the stable time step is unchanged; the deformed-mesh CFL check reads the
displaced positions, which include the expansion as any other motion.

The adiabatic temperature starts at `physics.thermal.initial_temperature` (or a card's own
`Thermal.initial_temperature`), which is read even though the thermal PDE is disabled. When it
differs from a card's `stress_free_temperature`, that card takes the initial eigenstrain on the
first step, as below. The build logs one line (INFO, `tifem.Sim_managers.factories.
operator_factory`) stating the start temperature and each card's stress-free temperature.

Total forms read only $T$. Rate forms also read the **committed start temperature** $T_c$, the
per-Gauss-point field `EigTemp0`: the temperature at which the mechanics evaluated the
eigenstrain in the last accepted state. Every residual writes the $T$ it used into `EigTemp`;
step acceptance copies `EigTemp` into `EigTemp0`, like `Stress` into `Stress0`. A further
stagger pass, a rejected step or a cut-back retry commits nothing: the increment
$\varepsilon^*(T) - \varepsilon^*(T_c)$ is always rebuilt from the committed stress and the
committed temperature. So the rate form carries exactly $\varepsilon^*(T_\text{last used}) -
\varepsilon^*(T_\text{sf})$ in its stress increments, the same eigenstrain as the total forms,
with no per-step loss.

`EigTemp0` starts at the card's `stress_free_temperature`, at every Gauss point of that card.
A body whose initial temperature differs from it receives its **initial eigenstrain on the
first step**, through the return map: yield is respected and equilibrium is solved (no stress
field is pre-seeded). Each Gauss point reads its own interpolated temperature and starts from
its own card's stress-free temperature.

## State fields and restart

| Field | Where | Allocated | Committed | Rolled back | Checkpointed |
|---|---|---|---|---|---|
| `EigTemp`, `EigTemp0` [K] | Gauss point, global storage (element id), also under compact plastic storage | rate-form plastic route, `eigenstrains` lists `thermal`: quasi-static or implicit dynamic, or explicit dynamic with the thermal PDE off | step acceptance (`EigTemp` -> `EigTemp0`; on explicit dynamics every accepted step) | with the old-state pairs on a cut-back; in the grouped explicit trial snapshot | yes (registry field), restored bit for bit |
| `EigRot`, `EigRot0` (3x3) | Gauss point, global storage | as above, on the TL formulation with a card whose principal coefficients differ (`predicates.uses_rate_form_eigenstrain_rotation`) | step acceptance (`EigRot = R_half R_half EigRot0` written by every residual) | with the old-state pairs | yes, restored bit for bit |

A restart restores `EigTemp0` (and `EigRot0`) with the stress, so the continuation forms the same increments
as the uninterrupted run.

## Equation of state

On every route that applies an eigenstrain the pressure never comes from a card's `EOS` block:
the volumetric response is the elastic bulk modulus (the build logs that the route does not
consume the EOS block for the stress). A card with an `EOS` block therefore takes the **full**
eigenstrain, removed from the kinematics the bulk modulus acts on, and its stress is exactly
that of the same card without the block. On these routes the EOS block does not carry the
thermal volume change; the elastic bulk modulus does.

One read of the EOS exists in the code, as a damage drive rather than a stress. On the
degraded-elastic phase-field route a spall drive with `eos_energy: cold` evaluates the tensile
cold energy $K_\text{vol}(\ln J + 1/J - 1)$ (zero in compression; $K_\text{vol}$ the volumetric
modulus of the spall calibration) at the **mechanical** volume strain:
$\operatorname{tr}(\varepsilon - \varepsilon^*)$ on small strain, $\ln J - \operatorname{tr}
\varepsilon^*$ on TL. No configuration reaches it with an eigenstrain today: an `EOS` block
requires a `Plastic` block, and a plastic card with a phase field selects the plastic
phase-field route, which refuses eigenstrains (`test_eigenstrain_phase_field_stress.py` pins
both refusals).

The library's deviatoric mode (`EigenstrainBundle(..., "deviatoric")`, which leaves the volume
change to a law that takes the pressure from the total volume) is kept for a route that really
evaluates the EOS. The only such route, the explicit phase-field (VPF) mechanics, refuses
eigenstrains: its pressure comes from the EOS, whose energy and temperature dependence already
carries the thermal pressure, so an added eigenstrain would count it twice. Any integrator that
composes the EOS pressure refuses an eigenstrain at binding until that pairing is designed. The
explicit rate-form plastic route does not evaluate the EOS (it logs that the block is unused),
so an EOS card there takes the full eigenstrain like on the implicit routes.

## Routes

| Route | Status | Temperature the mechanics sees | Reference test |
|---|---|---|---|
| Elastic small strain, constant stiffness (single) | wired, quasi-static and implicit dynamic | $T^{(k-1)}$ / previous step | `test_eigenstrain_elastic_routes.py` (closed forms, rotated orthotropic expansion, tangent), `_elastic_variants.py` (conduction, implicit-dynamic lag) |
| Elastic small strain, `Elastic.model: field` | wired, quasi-static | $T^{(k-1)}$ | `test_eigenstrain_elastic_variants.py` |
| Elastic TL, St. Venant-Kirchhoff (single) | wired, quasi-static and implicit dynamic | $T^{(k-1)}$ / previous step | `test_eigenstrain_elastic_routes.py` (closed forms, rotated orthotropic expansion, tangent), `_elastic_variants.py` |
| Elastic TL, anisotropic `eval_pk2` and Neo-Hookean (single) | wired, quasi-static | $T^{(k-1)}$ | `test_eigenstrain_stateless_tl.py` |
| Grouped constant elastic (small strain, SVK) | wired, quasi-static; small strain also implicit dynamic | $T^{(k-1)}$ / previous step | `test_eigenstrain_grouped_routes.py`, `_elastic_variants.py` |
| Grouped oriented elastic, grouped stateless hyperelastic | wired, quasi-static | $T^{(k-1)}$ | `test_eigenstrain_grouped_routes.py` |
| Rate-form plastic, small strain and corotational TL (single and grouped) | wired, quasi-static and implicit dynamic | $T^{(k-1)}$ / previous step, from committed `EigTemp0` | `test_eigenstrain_rate_form_closed_forms.py`, `_rate_form_start_temperature.py` |
| Rate-form with `stress_free_temperature` ≠ initial temperature | wired (initial eigenstrain on the first step, through the return map) | as the route | `test_eigenstrain_rate_form_start_temperature.py` (free, clamped, yielding against a 1-D return map, grouped over two ramp steps with an EOS owner) |
| Per-card initial temperatures with thermal expansion | refused (the component factory takes per-card initial temperatures on a mechanical route only on the checked grouped mechanics–Fourier step, which does not carry thermal expansion yet; the operator factory checks again) | — | `test_eigenstrain_grouped_routes.py` |
| Orthotropic expansion on the corotational TL rate form (single and grouped) | wired, quasi-static and implicit dynamic | as the route; increment in $R_{1/2}Q_n$, frame carried as $R_{1/2}R_{1/2}Q_n$ | `test_eigenstrain_corotational_orthotropic.py` (free expansion under rigid rotation, grouped held shape under rotation, no rotation, restart, cut-back, tangent), `_corotational_convergence.py` (single-card free and held shape against the NumPy update, second order) |
| Card with an `EOS` block on a wired route | wired, full eigenstrain (the elastic bulk modulus carries the volume) | as the route | `test_eigenstrain_rate_form_closed_forms.py` (EOS card equals the EOS-free card bit for bit, and the closed form), `_rate_form_start_temperature.py` (grouped EOS owner) |
| Integrator that takes the pressure from the EOS (VPF) | refused | — | `test_eigenstrain_binding_guards.py`; the VPF route is also refused by name under explicit dynamics (EOS thermal pressure would be counted twice) |
| Degraded-elastic phase field (small strain, SVK; spall and ASB history) | wired, quasi-static | $T^{(k-1)}$; the PF drive reads `eps - eps*` (small strain) or `ln J - tr eps*` (TL) after the pass's mechanical solve, and the history commits only the accepted step's last pass | `test_eigenstrain_phase_field_drive.py` |
| Degraded-elastic phase field under `implicit_dynamic` | refused | not checked | `test_eigenstrain_phase_field_drive.py` |
| Rate-form plastic without the thermal PDE (adiabatic drive), single and grouped | wired, quasi-static and implicit dynamic | committed `El_Temp0` (previous step's heating) | `test_eigenstrain_adiabatic_drive.py` |
| Rate-form plastic under `explicit_dynamic`, thermal PDE off (adiabatic drive), small strain and corotational TL, single and grouped | wired | live `El_Temp` read before the step's return map (previous step's heating), increment from committed `EigTemp0` | `test_eigenstrain_explicit_adiabatic.py` (prescribed motion against lagged NumPy return maps per step, grouped with owner swap, initial step load, orthotropic TL under rigid rotation, restart, switch off on the single card) |
| Elastic routes without the thermal PDE | config error / refused | no adiabatic temperature | `test_eigenstrain_schema.py` |
| `explicit_dynamic` with the thermal PDE on (staggered explicit thermo-mechanics) | refused (the explicit stagger neither commits `EigTemp0` nor passes the conducted temperature to the explicit return map) | — | `test_eigenstrain_explicit_adiabatic.py` |
| `explicit_dynamic` VPF phase field and grouped explicit spall (EOS pressure), explicit GTN and generalized GTN, grouped phase field, elastic routes, mesh-selected mixed elements, finite-strain behaviour | refused, each with its reason | — | `test_eigenstrain_explicit_adiabatic.py` |
| GTN and generalized GTN, degraded-plastic phase field, registered finite-strain behaviour (isothermal), mesh-selected mixed elements, grouped phase-field / partial-spall / GTN / finite-strain-state routes | refused | — | `test_eigenstrain_phase_field_stress.py` (PF-plastic) |
| Partial thermal support (thermal PDE on some domains only) | refused | — | — |
| Elastic: one-point HEX8 hourglass control, finite-strain history laws (`LogStrainHill`, `LogStrainJ2`), `Elastic.model: field` under TL | refused at binding | — | — |
| Plastic: hourglass control | refused at binding | — | — |
| One integrator shared by cards with different eigenstrains | refused | the integrator binds one coupling | — |

The binding fails closed: an integrator without `bind_eigenstrain`, groups whose parameter rows
name no configured card, and execution groups that do not map onto the material groups raise
instead of dropping the eigenstrain.

## Verification

`apps/tifem/tests/integration/thermal/test_eigenstrain_*.py` (f64, rtol 1e-10 against closed
forms or NumPy references): free expansion, fully clamped ($-3K\alpha\Delta T$, TL from
$F_\text{mech} = e^{-\alpha\Delta T}I$) and uniaxially clamped ($-E\alpha\Delta T$) bars on each wired
route; two-card grouped bars with distinct coefficients, stress-free temperatures and (elastic
routes) stiffness or law, checked per owner with an owner-swap guard; rotated orthotropic
expansion against NumPy; the tangent finite-difference checks; a conduction-driven temperature
field in the quasi-static stagger; the one-step lag under implicit dynamics; and the refusals.
On the degraded-elastic phase-field route `test_eigenstrain_phase_field_drive.py` checks that a
free bar cooled from, or started 100 K below, its stress-free temperature (the cases whose
unsolved state is tensile) keeps a zero history (below $K/2\,(3\cdot10^{-9}\alpha\,|\Delta T|)^2$)
on both formulations, that a clamped bar cooled by $\Delta T$ takes the tensile drive
$K/2\,(3\alpha\Delta T)^2$ (zero when heated, checked on the heated bars of
`test_eigenstrain_phase_field_stress.py`), that
a principal-triple expansion matches NumPy on the spall and ASB drives, and that under
conduction the history is the running maximum of the drive recomputed from the converged strain
and Gauss-point temperature.
`test_eigenstrain_phase_field_stress.py` checks `Sim.Stress` on that route (laterally free bars
on both formulations, a rotated orthotropic card on both). `test_eigenstrain_free_dofs.py` solves
for free lateral displacements on the corotational orthotropic route against a step-by-step NumPy
equilibrium. `test_eigenstrain_corotational_convergence.py` refines exact rotating motions and
checks the documented second order for both free expansion and held shape.
`test_eigenstrain_adiabatic_drive.py` also covers the adiabatic drive under restart,
cut-back (quasi-static and implicit dynamic), TL implicit dynamics, grouped TL and an EOS card
(the cut-back of quasi-static runs with the thermal PDE on, which use the stagger, is tested in
`test_step_cutback_rollback.py`);
`test_eigenstrain_compact_storage.py` the adiabatic drive under compact plastic storage;
`test_eigenstrain_rate_form_closed_forms.py` the rate-form closed forms, EOS cards and
small-strain orthotropic expansion on the single, grouped and implicit-dynamic rate-form routes,
and the tangent; `test_eigenstrain_more_refusals.py`
the partial thermal support, hourglass control on the adiabatic rate form, and
`Elastic.model: field` under TL.
`apps/tifem/tests/unit/config/test_eigenstrain_schema.py` covers the configuration errors and
`apps/tifem/tests/unit/manager/test_eigenstrain_binding_guards.py` the fail-closed binding.
