# ticonstit Stability Policy

## Public Surfaces

These are intended consumer entry points:

- `ticonstit.Mat_Obj_builder.build_material` / `.build_materials` — the unified,
  registry-dispatched entry (issue #538) that the `build_*_objects` shims below
  dispatch through
- `ticonstit.Mat_Obj_builder.build_material_objects`
- `ticonstit.Mat_Obj_builder.build_hyperelastic_objects`
- `ticonstit.Thermal.ThermalBase`
- `ticonstit.Thermal.FourierConduction`
- `ticonstit.Thermal.RadiationProperties`
- `ticonstit.Microstructure.protocols`
- `ticonstit.Microstructure.multiphase.KKSCouplingPhysics`
- `ticonstit.Microstructure.multiphase.KKSMultiphase`

Changing these requires checking their TiFEM, TiFFT, and TiPF consumers and
running the targeted tests of each.

## Semi-Public Surfaces

These are used by package tests or advanced consumers, but are more sensitive
to implementation details:

- `EVP_Uni.constitutive_model`
- `ElastoViscoPlastic_Single.constitutive_model` (compatibility shim over `EVP_Uni` kept during the deprecation window)
- `PFF.UniPF_Frac`
- `PFF.SEdecomposition`
- `PFF.decomposition_adapter`
- `Stress_models.*` (`Stress_models.PlasticityModels.JohnsonCook`, registry name
  `JohnsonCook`, is a deprecated alias of the generated `JohnsonCookGenerated` for one minor
  release; it warns with `DeprecationWarning` and gives the same results)
- `EOS.EOS_functions`

## Internal or Experimental Surfaces

- Generated thermodynamics modules are owned by the generator and should not be
  hand-edited.
- Historical review/plan documents are not API guidance.

## Experimental

Library classes have no config of their own. The classes below are
experimental: no admission-rule reference test backs them and they may change
or be removed in any minor release without a deprecation period
(`INV-EXP-*` in `INVARIANTS.md`). An application config path that selects one is
marked experimental and needs `allow_experimental: true`.

| Class or function | Selected by |
|---|---|
| `ticonstit.PFF.FiberModalAmorDamage` (fiber rupture on the modal-Amor split) | tifft `materials[].PF_model` with `modal_amor` and `params.yarn_cohesive.fiber_rupture` |
| `ticonstit.PFF.elastic_damage_point.ElasticDamagePoint` (stress and crack drive of a damaged elastic point with every first derivative) | tifem `physics.coupling_mode: monolithic` |
| `ticonstit.user_law`: laws with their own state, laws from installed packages (`packages`) and the check command (`check`) | tifem `materials[].Law` |
| Viscous branch of `ticonstit.Cohesive.CohesiveLaw` (`eta_visc > 0`, Duvaut-Lions), including incremental dissipation (`dissipation`, `dissipation_at`) and the relaxation split (`dissipation_split`, `dissipation_split_at`) | tifem `materials[].Cohesive.eta_visc` (quasi-static route without the thermal PDE only). The split is a library operation. |
| Crack-normal spall split in `ticonstit.bricks.damage_coupling` (`CRACK_NORMAL_SPALL_CLOSURES`, `spall_closure_crack_normal`, `degrade_stress_crack_normal`) | tifem `materials[].PF_model.deviatoric_spall_closure: crack_normal` |

## Breaking-Change Guidance

- Preserve `ticonstit.*` imports.
- Preserve tensorial Voigt (`is_eng=2`) unless the FE assembly contract changes
  at the same time.
- Preserve material builder dict keys or provide a compatibility adapter.
- Before changing a public symbol, find its direct consumers in the apps and
  update them in the same change.

## Anisotropic-Criteria Contracts

The `criteria/` anisotropic yield criteria (`Yld2004Criterion`,
`Yld2011Criterion`, and the Nixon J2–J3 criterion) and their legacy consumers
(`Stress_models.HillPlasticity`) carry four contracts a consumer must respect.

### Provisional-CPU Yld backend defaults

The default derivative backends are
`Yld2004Criterion.derivative_backend = "analytic_grad_numeric_hess"` and
`Yld2011Criterion.derivative_backend = "source_analytic"`.

**Why Yld2004 does not default to `source_numeric`.** `source_numeric` is the
*less* robust of the two Yld2004 backends at unit-scale materials. The
accuracy of its finite-difference gradient is set by `SIGMA_REF`, so at
unit-scale materials the step floors at `h/|tau| ~ 1.3e-3` and the gradient
carries ~`1e-6` relative error (against ~`1e-10` at MPa/Pa scale, same code).
Against a return-map Jacobian conditioned at ~`1.9e11` the FD *Hessian* floors
the scaled residual near `1.78e-12`, above a `2e-14` convergence bar: the line
search collapses. In a 48-cell stability matrix of plastic Yld2004 states no
cell converged with `source_numeric` at that bar and 36 with the bar raised to
the residual floor; with the analytic gradient all 48 converge. Yld2011 passed
on all 48 because it already used an analytic gradient.

`source_numeric` remains supported as an explicit request, and is still the
right choice when an independent FD cross-check is what you want. It is not
the right default.

The **relative-throughput** comparison of the backends is CPU-only. The Yld
kernels compile and pass their tests on CUDA and x64:
`test_yld2004.py`, `test_yld2011.py` and `test_yld_derivatives.py`. Their
GPU *throughput*, however, has not been benchmarked. Metal failed the default
f32 *value* kernel with `cannot extract entry point function from shader
library`, and Vulkan has not been run.

Do not treat these defaults as GPU-selected. GPU benchmarking and
re-selection is tracked in issue #752; SI-scale correctness must be part of
that decision. The Metal compile failure that blocks the GPU matrix is tracked
in issue #751. The `fast_math` / `ti.math.isnan` NaN-poison path of the Nixon
criterion has not been verified on a GPU backend: `fast_math` can fold
`ti.math.isnan` on CUDA/Vulkan f32 paths, so it must either be exercised per
backend and dtype or be replaced by a fold-proof bitwise test.

### D2 — Material-frame / orientation contract

Anisotropic criterion **coefficients live in the material frame** and the
criterion evaluates in raw tensorial Voigt storage
(`[xx, yy, zz, xy, xz, yz]`) in those material axes. The criterion object
itself is **stateless with respect to orientation**: `criteria/base.py` declares
`orientation_owner = "outside_material_frame_criterion"` and the type validator
*forbids* any `orientation` / `orientation_matrix` / `rotation_matrix` attribute
on a criterion class. The block seam likewise rejects unsupported orientation
behaviour (`bricks/anisotropic_plasticity.py`).

**Who rotates:** the *consumer* owns the global↔material rotation, not the
criterion. `Stress_models/HillPlasticity.py` is the reference: it builds a
`_pullback` and `_pushforward` matrix from a fixed rotation, pulls stress/strain
back into the material frame before evaluating the criterion
(`sigma_material = self._pullback @ sigma`), and pushes the returned flow
direction forward (`self._pushforward @ normal_material`).

This is correct only for a **fixed, immutable orientation** (the small-strain
material-frame setting). There is no orientation *evolution*: reusing
this seam in a finite-rotation workflow requires the consumer to own stress
rotation and evolving material axes explicitly — the criterion will otherwise be
evaluated in the wrong frame while still returning numerically plausible values.

### D3 — Legacy hardening adapter is rate- and temperature-blind

`Stress_models/HillPlasticity.py`'s `_LegacyHardeningAdapter` adapts legacy
`get_R` / `get_dR` hardening onto the generic block, but its `eval_components`
**ignores its `edot` (rate) and `temperature` arguments** — it calls only
`get_R(peeq, yield_scale)` and `get_dR(peeq, yield_scale)`. The delegating
`stress_update` correspondingly passes fixed `dt = 1` and `temperature = 0`
into `AssociativeAnisotropicPlasticityBlock.update(...)`.

The adapter is therefore valid **only for rate-independent, isothermal
hardening**, even though the generic factory/block interface suggests a broader
constitutive scope. The `dt` and `temperature` values are synthesized, not
physical. Wiring real timestep and temperature state through the legacy
interface (or constraining/validating the adapter to rate-independent isothermal
laws loudly) is not done: do not rely on rate or thermal sensitivity through
this adapter.

### D4 — Yld exponent admissibility survives dtype narrowing

`Yld2004Params` and `Yld2011Params` require a finite host exponent greater than
one. Constructing either criterion also checks the exponent after conversion to
the selected Taichi dtype: it must remain finite and strictly greater than one.
For example, `1.00000001` is valid as a Python float but rounds to exactly `1`
in `float32`, so an `f32` criterion rejects it. Use `f64` or choose an exponent
with a margin that survives the selected precision.
