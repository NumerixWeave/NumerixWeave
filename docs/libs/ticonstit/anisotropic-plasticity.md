# Anisotropic plasticity

`ticonstit` owns criteria, constitutive integration, local solves and algorithmic
tangents. Applications own assembly, fields, committed history, loading and I/O;
they consume registered behaviours rather than implementing constitutive logic.
Behaviour and Criterion are component selections, not new material families.

## Coordinates and criterion contract

All stresses and strains use raw tensorial Voigt order **[xx, yy, zz, xy, xz, yz]**.
Shear strain entries are tensor components, not engineering shear strains. With
`G = diag(1, 1, 1, 2, 2, 2)`, tensor contraction is `a.T @ G @ b`.
A criterion returns tensor gradient `n = G^-1 dq/dsigma_raw`; its Hessian
`H_ss[i,j] = dn_i/dsigma_raw[j]` uses raw columns. Thus `G @ H_ss` has the
symmetry expected of a scalar Hessian; do not symmetrize `H_ss` itself.
`q_p` and `n_p` mean explicit derivatives in accumulated plastic strain at fixed
stress. The exact host/device declarations are in
[criteria/base.py](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/src/ticonstit/criteria/base.py).

The material-frame criterion owns no orientation. If `R` maps material to spatial
coordinates, the external consumer pulls a stress by `R.T @ sigma @ R` once,
integrates in the material frame and pushes the result by `R @ sigma @ R.T`
once. Parameter-row IDs and orientation IDs remain independent. See
[orientation.py](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/src/ticonstit/orientation.py) and
[the spatial GTN consumer](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/src/ticonstit/GTN/generalized_phase_field.py).
For Hencky anisotropy, a superposed spatial rotation requires co-rotating the
external anisotropy axes; rotating `F` alone is not an anisotropic objectivity test.

The following contract inventory is readable YAML. Its entries restate source
declarations (`CRITERION_DEVICE_CONTRACT`, the behaviour signature fields, the
EVP default bricks and the generalized GTN state fields); no test reads this
block, so compare it with the source when one of them changes:

```yaml
raw_voigt_order: [xx, yy, zz, xy, xz, yz]
criterion_returns:
  value_returns: [q]
  value_grad_returns: [q, n, q_p]
  value_grad_hess_returns: [q, n, H_ss, q_p, n_p]
orientation_owner: outside_material_frame_criterion
signature_fields:
  - strain_formulation
  - criterion_class
  - hardening_class
  - elastic_class
  - phase_field_mode
  - eos_mode
  - integration_algorithm
  - dtype
evp_defaults:
  j2: J2RadialReturn
  hill48: AssociativeAnisotropicPlasticity
  yld2004_18p: AssociativeAnisotropicPlasticity
  yld2011_27p: AssociativeAnisotropicPlasticity
  nixon_j2j3: AssociativeAnisotropicPlasticity
gtn_state_fields: [alpha, f, alphadot, T, W, chi_max, isnuc, material_failed]
qualification:
  full_cuda: met
```

## Criteria and parameter data

| Criterion.model | Material-frame criterion | Parameter representation |
|---|---|---|
| `j2` | `J2Criterion` | Pressure-insensitive isotropic reference |
| `hill48` | `Hill48Criterion` | Positive `(F, G, H, L, M, N)` coefficients |
| `yld2004_18p` | `Yld2004Criterion` | Two source transformations and exponent |
| `yld2011_27p` | `Yld2011Criterion` | Three source transformations and exponent |
| `nixon_j2j3` | `NixonCriterion` | Evolving, asymmetric coefficients through `NixonParams` |

These are exported classes in [criteria/__init__.py](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/src/ticonstit/criteria/__init__.py).
The immutable `CRITERION_TABLE` contains deferred specs; exporting a concrete class
is distinct from binding a spec with `bind_criterion`.

For Hill48,

\[
q^2=F(\sigma_{yy}-\sigma_{zz})^2+G(\sigma_{zz}-\sigma_{xx})^2
 +H(\sigma_{xx}-\sigma_{yy})^2
 +2N\sigma_{xy}^2+2M\sigma_{xz}^2+2L\sigma_{yz}^2.
\]

The shear mapping is `N -> xy`, `M -> xz`, `L -> yz`. Physical Yld source
coefficients map `c44 -> xy`, `c55 -> xz`, `c66 -> yz` before storage. These
mappings must not be swapped. [Hill48 source](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/src/ticonstit/criteria/hill48.py)
and [palette schemas](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/src/ticonstit/constitutive_palette.py)
define them. Nixon interpolation data do not have a built-in flat schema; use an
explicit schema appropriate to the carrier rather than assuming the Yld layout.

## Registered behaviours and construction

| Behaviour.model | Contract | Constitutive task |
|---|---|---|
| `J2RadialReturn` | `EVPBehaviour_v1` | Optimized small-strain J2 return |
| `AssociativeAnisotropicPlasticity` | `EVPBehaviour_v1` | Generic associative small-strain return |
| `HenckyAssociativePlasticity` | `FiniteStrainBehaviour_v1` | History-dependent finite-strain Hencky integration |
| `GeneralizedAnisotropicGTN` | `SpatialPorousBehaviour_v1` | Spatial Cauchy porous return with external orientation and fixed old damage |

The [behaviour factory](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/src/ticonstit/bricks/behaviour_factory.py)
resolves the brick registry and validates contracts and component compatibility
before construction. An absent small-strain Behaviour uses the defaults above;
explicit incompatible pairs fail on the host. The spatial porous path requires
explicit `Behaviour.model: GeneralizedAnisotropicGTN` and mode `implicit` or
`explicit`. Generalized GTN does not replace the legacy default GTN behaviour.

Use [build_material/build_materials](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/src/ticonstit/Mat_Obj_builder.py)
for normalized material construction. A critical boundary: `_build_evp` validates
selection but retains its legacy `EVP_Uni.constitutive_model` wiring; selection
alone does not compose an anisotropic brick. Direct small-strain composition uses
`build_evp_behaviour`; application adapters consume the appropriate registered
brick. The finite-strain and spatial porous factory entries are
`build_finite_strain_behaviour` and `build_spatial_porous_behaviour`.

## Integration and tangents

The [small-strain block](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/src/ticonstit/bricks/anisotropic_plasticity.py)
solves for six stresses and a nonnegative multiplier increment `dlam`:

\[
R_\sigma=\sigma-\sigma_{trial}+\Delta\lambda Cn=0,\qquad
R_f=q(\sigma,p_n+\Delta\lambda)-S(p_n+\Delta\lambda,\Delta\lambda/\Delta t,T)=0.
\]

It uses bounded Newton/backtracking, dtype-aware tolerances, hardening derivatives
and optional substepping. Evolving-criterion knots freeze each segment and land
before continuing. Stress-only and tangent entries have different work needs;
tangent factors must correspond to the converged state. Diagnostic results carry
`converged`; consumers must reject failed updates rather than commit trial history.

The [Hencky block](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/src/ticonstit/bricks/hencky_anisotropic.py)
uses trial Kirchhoff stress and elastic left Cauchy–Green history. Its state entries
`eval_pk1_state`/`eval_pk2_state` expose stress-measure-specific tangents; the
compatibility `eval_pk1`/`eval_pk2` surface returns `(stress, tangent, be_new, ep_new)`.
Diagnostic entries expose failure information. Do not reinterpret `dP/dF` as a
raw small-strain `Cep`. The shared spectral helpers evaluate in f64 even for an
f32 program; an f32 interface is not proof of a wholly f32 spectral implementation.

The [generalized GTN specification](generalized_anisotropic_gtn_spec.md)
and [potential source](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/src/ticonstit/GTN/generalized_anisotropic.py)
define tension-positive `p = tr(sigma)/3` and

\[
\Phi=(q/S)^2+2q_1f^*\cosh(3q_2p/(2S))-(1+q_1^2(f^*)^2),\quad
f^*=\begin{cases}f&f\le f_c,\\f_c+x_k(f-f_c)&f>f_c,\end{cases}
\quad x_k=(1/q_1-f_c)/(f_f-f_c).
\]

The live effective porosity is not capped. `GeneralizedGTNParams` validates cards
and rejects unknown mapping keys, including derived `xk`. Criteria must be
pressure-insensitive, associative and degree-one homogeneous; `squared_form=True`
is currently rejected. Criterion/potential dtypes must agree; the bare J2 carrier
without `float_ti` is restricted to f64 in this potential.

[GeneralizedGTNReturn](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/src/ticonstit/GTN/generalized_stress_return.py)
uses a bounded coupled stress/scalar return, knot landing and physical-failure
localization. Numerical failure rolls the update back atomically; localized
physical failure is a separate committed boundary state. Temperature is held at
old-state `T` during integration. Check `converged`, `material_failed`, status and
`tangent_ok` independently.

[GeneralizedGTNTangentReturn](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/src/ticonstit/GTN/generalized_tangent.py)
composes exact sensitivities through every committed knot piece without replaying
the return. The exact raw tangent can be unsymmetric; do not symmetrize it.
`Cep` is zero when `tangent_ok == 0`; the named `material_tangent` policy supplies
the specified elastic fallback at eligible converged semismooth points. Singular
required tangent factors reject the update. [GeneralizedGTNExplicit](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/src/ticonstit/GTN/generalized_explicit.py)
returns zero tangents and `tangent_ok == 0`, while retaining local Newton and
localization work. Explicit global integration is not a Hessian-free local solve.

[GeneralizedGTNPhaseField](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/src/ticonstit/GTN/generalized_phase_field.py)
keeps damage at committed old-step values, stores spatial pre-output-split
`sigma_pre`, and returns degraded assembly stress `sigma`. Commit `sigma_pre`
and the scalar mechanical history after a converged update; never feed degraded
`sigma` back as persistent stress. Its fixed-damage tangent applies the left
chain rule `L @ Cep`, then the requested stress-measure pullback.

The registered brick builds its hardening through `spatial_porous_hardening`:
Voce, PowerLawModel and PowerLawSimp keep `GeneralizedPowerLawHardening`;
Johnson–Cook uses `GeneralizedCarrierHardening`, which evaluates the carrier's
own logarithmic rate factor with the rate floor at the reference rate `edot0`
(no rate effect below it, so the factor never drops below one). With
`Thermal.QT_factor > 0` the brick raises the temperature after each converged
advancing return by `QT dW / ((1 - f) rho cp)`, the matrix work over the
matrix heat capacity, evaluated with the start-of-step temperature (spec § 4.4);
heating with stress nucleation is refused.

## Palettes and compilation

`ConstitutiveSignature` groups by the eight fields in the inventory, excluding
parameter values and orientation. `ConstitutiveParamPalette` stores criterion
rows; `FullConstitutiveParamPalette` composes parameter blocks. Select the
criterion class at compile time and gather row data at runtime.
[GeneralizedGTNPalette](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/src/ticonstit/GTN/generalized_palette.py)
provides independent GTN, criterion, hardening and orientation row IDs with
host validation before device upload. `gather` returns the GTN row and a payload
with the criterion row, the hardening row and its rate floor, the raw Voigt
elastic matrix and the heating factor `QT/(rho cp)` (the last two are columns of
the GTN row). `GeneralizedGTNPalette.from_cards` builds one from
`GeneralizedGTNCard` host cards. Its `GeneralizedHill48PaletteCriterion` uses a
metric-aware Hill-to-J2 transform; the shipping `Hill48Criterion` and the Yld
criteria use their own rows. The hardening rows come from
`GeneralizedPowerLawHardening` (Voce, PowerLawModel, PowerLawSimp) or from
`GeneralizedCarrierHardening` over Johnson–Cook, whose rate floor is each row's
`edot0`.

The registered generalized GTN brick runs its core in this payload mode and owns
a palette over its own card (`palette`, read by `gather()`); `update` and
`update_p` take the gathered `(payload, row)` and `initial_peak` the payload, and
`make_palette(cards)` builds a palette over other cards for the same compiled
brick. Every material value of the card (GTN values, criterion row, hardening
values, elastic constants, `QT`) is then field data, so a new card reuses the
compiled update kernel. Whether heating is compiled in stays a construction
switch (`QT_factor > 0`); a carrier other than the four typed laws keeps its
values compiled in. The card structure is compiled in too: the zero entries of
the constructor's elastic matrix (`GeneralizedGTNReturn.elastic_pattern`) and
whether strain nucleation, stress nucleation and shear damage are present. A
palette refuses a card that needs an entry or a term the compiled brick leaves
out.

Parameter values are read at run time on the criteria-only routes, so a new card
reuses the compiled kernels (a hit in Taichi's offline cache):

- `Hill48Criterion`, `Yld2004Criterion` and `Yld2011Criterion` read their
  parameters from the `params` argument of `value`, `value_grad` and
  `value_grad_hess`: a vector in the `CRITERION_PARAM_SCHEMAS` layout (Hill48:
  `F, G, H, L, M, N`; Yld: the exponent, then the 18 or 27 coefficients in
  source order). The Yld2011 normalization is derived from that exponent on the
  device. `make_param_type` returns the vector type, `param_row` the host row
  of the constructor card and `encode_palette_row` validates a row.
  `make_criterion_param_field` allocates the one-row field a holder passes.
- `HenckyAssociativePlasticityBlock` and `AssociativeAnisotropicPlasticityBlock`
  each own that field (`criterion_params`, re-carded by
  `set_criterion_params`); a caller passes `block.criterion_params[None]`, and
  the scalar placeholder `0.0` selects the same row. The elastic matrices live
  in 0-D fields (`set_elastic_constants` on the Hencky block). The hardening of
  a typed law (`JohnsonCook`, `PowerLawModel`, `PowerLawSimp`,
  `VoceHardeningModel`) is evaluated through `eval_components_params` from a
  one-row field (`set_hardening_constants`); a carrier with `runtime_twin()`
  runs as its field-backed twin. Every other hardening law stays baked into the
  kernel (`hardening_kind == "baked"`), as do the Nixon criterion and Nixon
  rate hardening. The former Hencky options `runtime_constants` and
  `runtime_hardening` are refused.
- The fields belong to the Taichi runtime: build the criterion holders after
  `ti.init` and again after `ti.reset`. Mesh size, field shapes and the
  compile-time switches (criterion and law class, stress measure, dtype, loop
  bounds) stay part of the kernel cache key.

[First run and the kernel cache](../performance/kernel_cache.md) lists what
compiles on a first run, what compiles again and the cache size cap.

## Executable evidence and qualification limits

The links below identify actual executable tests, not a promise that every
registered Cartesian product, dtype, backend or application has passed.

| Demonstrated scope | Executable evidence |
|---|---|
| Direct small-strain J2/Hill brick dispatch and rejection | [behaviour harness](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/tests/integration/constitutive_harness/test_anisotropic_behaviours.py) |
| Hencky J2/Hill PK1/PK2, independent reference and co-rotated frame checks | [finite-strain harness](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/tests/integration/constitutive_harness/test_finite_strain_anisotropic.py) |
| Generalized GTN implicit tangent and knot sensitivity | [exact tangent](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/tests/integration/gtn/test_generalized_exact_tangent.py) |
| Generalized GTN explicit stress and failure semantics | [explicit return](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/tests/integration/gtn/test_generalized_explicit_return.py) |
| Fixed-old-damage output split, orientation and PK2 | [phase-field composition](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/tests/integration/gtn/test_generalized_gtn_phase_field.py) |
| Independent four-ID Hill/Voce palettes, selected floors and f32 device roots | [palettes](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/tests/integration/palettes/test_generalized_gtn_palette.py) |
| Registered generalized GTN construction and failure contracts | [builder integration](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/tests/integration/builder/test_generalized_gtn_builder.py) |

CUDA qualification is met: the anisotropic, Yld, Hill48 and generalized GTN test
files run green on CUDA in the release gate. The two CUDA failures of issue #909
(a Hessian assertion and a native abort) are fixed and the issue is closed. This
statement covers CUDA and CPU; it does not certify Metal or Vulkan.
A material-point example is
`examples/constit/04_anisotropic_material_point.py`.

## Generated provenance

Consult the [carrier manifest](https://github.com/NumerixWeave/NumerixWeave/blob/main/libs/ticonstit/src/ticonstit/generated/_manifest.json)
for `source_hash` and `generated_by`, and
[constitutive codegen](constitutive_codegen.md) for the regeneration workflow.
Machine-generated artifacts identify `mechdsl-lawgen`; hand-authored compatibility
carriers carry `HAND-AUTHORED TRANSITIONAL CARRIER` and must not claim to be emitted.
Change generator inputs/emitter, regenerate and verify rather than hand-editing
generated artifacts. The GTN palette hardening adapter is explicitly transitional.
