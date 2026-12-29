# ticonstit Package Manual

Reference manual of the `ticonstit` package (`libs/ticonstit/src/ticonstit`):
its modules, contracts and algorithms, and how `apps/tifem`, `apps/tifft` and
`apps/tipf` consume it.

## 1. Overview

`ticonstit` is the material-law layer of NumerixWeave. It provides Taichi-ready
objects for point-wise constitutive evaluation:

- small-strain isotropic or anisotropic elasticity;
- J2 elasto-viscoplastic stress updates with Johnson-Cook, power-law, Voce,
  or no-op elastic plasticity carriers;
- optional Gruneisen EOS pressure coupling;
- optional phase-field-fracture damage carriers and energy decompositions;
- compressible Neo-Hookean hyperelasticity;
- thermal material property carriers for conduction and radiation;
- microstructure phase-field protocol surfaces and KKS coupling physics.

The library deliberately stops at constitutive physics. Consumers allocate
fields, own grids/meshes, decide time integration, assemble residuals/tangents,
and inject `ticonstit` objects into their kernels.

## 2. Entry Points

### Package-level

`ticonstit.check_dependencies(strict=False)` checks for importable `taichi` and
`numpy` and returns `True`/`False`, raising only when `strict=True`.

The package `__init__.py` does not re-export the full API. Import concrete
entry points from their modules.

### Material builders

The unified entry (issue #538) is
`ticonstit.Mat_Obj_builder.build_material(m, *, family=None, is_eng=2,
Stress_Update_Flag="Closest_Point_Projection", Use_Is=False, ti_type=ti.f64)`:
one material dict → its family's native constitutive object. Routing is
explicit-with-inferred-fallback: the `family=` kwarg wins, then an optional
`"family"` key in the dict, then block-presence inference (`GTN:` → gtn,
`Cohesive:` → cohesive, `HyperElastic:` → hyperelastic, else evp). The plural
companion `build_materials(materials, *, family=None, ...)` returns
`{material_id: obj}` and routes mixed-family lists per material.

Families live in a module-level registry: adding a new constitutive family is
one `register_family(FamilyBuilder(name, detect, build))` call — not a new
top-level function. `register_family` refuses duplicate names, so a later
registration can never hijack a shipping family. This family registry is
separate from `ticonstit.registry` (the law-class registry): inside the
evp/gtn families the matrix law named by `m["type"]` still resolves through
`registry.get("plasticity", ...)`, which is how MechDSL-generated laws
flow through the unified entry with no builder edit.

The four legacy entry points are thin compatibility shims over
`build_material`:

`build_material_objects(materials, is_eng=2,
Stress_Update_Flag="Closest_Point_Projection", Use_Is=False, ti_type=ti.f64)`
returns `{material_id: constitutive_model}` for small-strain mechanical
materials, with deliberately restricted routing (GTN, else EVP). It instantiates
`ticonstit.EVP_Uni.constitutive_model` directly. The legacy
`ElastoViscoPlastic_Single` module remains available only as a compatibility
shim for direct importers during the deprecation window.

`build_gtn_objects(materials, ...)` requires a `GTN:` block on every material;
`build_cohesive_objects(materials, ti_type=ti.f64)` returns `CohesiveLaw`
objects; `build_hyperelastic_objects(materials)` returns
`{material_id: <finite-strain law>}` for materials declaring
`HyperElastic: {model: ..., ...}` (no `ti_type` parameter — the finite-strain
law constructors take no dtype).

### Direct solver/model surfaces

- `EVP_Uni.constitutive_model` is the newer dataclass-based stress-update
  surface. It exposes `Stress_Update(inp) -> StressUpdateOutput` and is now the
  builder-backed small-strain EVP object returned by
  `build_material_objects(...)`.
- `ElastoViscoPlastic_Single.constitutive_model` remains as a compatibility
  import path preserving tuple-returning stress update methods for the
  deprecation window.
- `HyperElastic.HyperElasticNeoHookean` evaluates total-Lagrangian
  compressible Neo-Hookean energy, second Piola stress, and tangent.
- `PFF.UniPF_Frac` evaluates unified damage functions, phase-field weak-form
  coefficients, and degradation.
- `Microstructure.multiphase.KKSCouplingPhysics` and `KKSMultiphase` expose
  discretization-free KKS point physics.
- `Thermal.ThermalBase`, `Thermal.FourierConduction`, and
  `Thermal.RadiationProperties` are thermal property carriers.

## 3. Consumer Propagation

The application material factories
(`apps/tifem/src/tifem/Sim_managers/factories/material_factory.py` and
`apps/tifft/src/tifft/Sim_managers/factories/material_factory.py`) call
`build_materials` and `build_material`. The `build_*_objects` shims have no
caller in the applications.

`tifem` partitions `MaterialConfig` three ways. Hyperelastic inputs go to
`build_materials(..., family="hyperelastic")`; cohesive-zone inputs go to
`build_materials(..., family="cohesive")` (with `ti_type` forwarded); the
remaining materials go to `build_materials` and are routed by family
inference.

`tifft` normalizes typed material configs into the builder dict shape and calls
`build_material` or `build_materials`.

`tipf` consumes the microstructure side: `apps/tipf/src/tipf/Models` imports
`AnisotropyKernel`, `IsotropicAnisotropy`, and `KKSCouplingPhysics`. The
consumer supplies grid gradient/divergence callables; `ticonstit` never imports
`tipf`.

## 4. Module Inventory

### Root mechanical modules

| Module | Status | Description | Rationale |
|---|---:|---|---|
| `Mat_Obj_builder.py` | active | Family-registry-dispatched dict-to-object factory (`build_material`/`build_materials`, #538) for EVP, GTN, cohesive, and hyperelastic objects incl. PFF/EOS wiring; legacy `build_*_objects` kept as shims. | Keeps app config translation outside solvers while preserving runtime injection; one registry entry per new family. |
| `MechBase.py` | active | Shared tensorial-Voigt helpers, elastic predictor, von Mises metric, principal values, rotations. | Centralizes work-conjugate Voigt conventions and tangent metric logic. |
| `ElastoViscoPlastic_Single.py` | active compatibility | Stable legacy import path preserving tuple-returning `Cut_Plane_Visco`, `Closest_Point_Projection`, `CPP_EOS`, and tangent aliasing. | Temporary compatibility surface retained for direct importers until final removal. |
| `EVP_Uni.py` | active core surface | Dataclass input/output wrapper around the same stress-update families. | Direct builder target and the long-term public implementation. |
| `GTN_Uni.py` | active | Gurson-Tvergaard-Needleman porous plasticity integrator (`GTN_Update_Flag` `"Implicit"` or `"Rate_Tangent"`) and its parameter palette `GTNParamPalette`. | Builder target for GTN cards (`build_gtn_objects`). |
| `GTN/` | active | Hook objects used by `GTN_Uni` (effective porosity, nucleation, porous potential, void growth) and the generalized anisotropic GTN return. | Keeps the GTN ingredients replaceable without touching the integrator. |
| `HyperElastic.py` | active | Compressible Neo-Hookean model with NumPy and Taichi stress/tangent methods. | Hyperelastic materials use a separate finite-strain API from the small-strain EVP object. |

### Stress model modules

| Module | Description | Rationale |
|---|---|---|
| `Stress_models/SM_factory.py` | `StressModel` composes elastic, thermal, plastic, optional PFF, optional EOS. | Gives the stress updater one object with `elastic`, `thermal`, `plastic`, `PF_model`, `EOS`, and plasticity method aliases. |
| `ElasticIsotropic.py` | Builds isotropic stiffness from `E`, `nu`, `rho`. | Standard small-strain material carrier. |
| `ElasticAnisotropic.py` | Validates/rotates a 6x6 stiffness matrix and converts between tensorial/engineering matrices. | Allows externally supplied anisotropic stiffness without app-side tensor algebra. |
| `ElasticField.py` | `ElasticField`: a stateless law holding a `ti.Matrix.field(6, 6, shape=(n_elem, n_gp))` stiffness, filled from numpy (`set_C_voigt` Pattern-1, `set_C_mandel` with an explicit shear order) and refillable without re-JIT; kernel entries `eval_pk2_gp(F, element, gp) -> (S, ∂S/∂E Pattern-2)` (finite strain) and `get_Lmat_gp(element, gp) -> C` (small strain, Pattern-2: `σ_v = C @ ε_v` with tensorial Voigt ε, the `is_eng=2` convention). Helpers `mandel_to_voigt_pattern1` / `voigt_pattern1_to_mandel`. | Per-integration-point frozen stiffness (e.g. sampled damaged fields) for the tifem TL and small-strain routes; no index-free `eval_pk2` / `get_Lmat`, so it cannot be consumed without its indices. |
| `ThermalIsotropic.py` | Constant thermal expansion, heat capacity, Taylor-Quinney factor, conductivity. | Single-material thermal data used by mechanical heat coupling. |
| `PlasticityModels.py` | Johnson-Cook, power-law, simplified power-law, Voce, and `PureElastic`. | All plasticity carriers expose the same `eval_components(peeq, edot, T)` contract. |

### PFF and EOS modules

| Module | Description | Rationale |
|---|---|---|
| `PFF/UniPF_Frac.py` | Unified fracture/damage characteristic functions, degradation, gamma density, phase coefficients. | One damage carrier can represent AT1/AT2/CZM-like forms via parameters. |
| `PFF/SEdecomposition.py` | Volumetric/deviatoric and spectral energy decompositions. | Supplies crack-driving and non-driving energy splits. |
| `PFF/decomposition_adapter.py` | `ASB`, `SPALL`, `COUPLED` adapters selecting deviatoric or tensile-volumetric drive. | Makes all PFF models bind to a uniform `psi_drive(K, mu, state, J, history)`. |
| `EOS/EOS_functions.py` | Gruneisen EOS pressure object. | Supplies hydrostatic pressure for EOS-coupled CPP. |

### Thermal modules

| Module | Description | Rationale |
|---|---|---|
| `Thermal/ThermalBase.py` | Per-phase constant thermal properties and device getters. | Common API for heat-transfer material properties. |
| `Thermal/FourierConduction.py` | Temperature-dependent conductivity and volumetric heat-capacity tables with device interpolation. | Lets consumers keep table lookup inside Taichi kernels. |
| `Thermal/RadiationProperties.py` | Per-face emissivity, ambient temperature, view factor, flux and tangent. | Boundary-condition property carrier for Stefan-Boltzmann radiation. |

### Microstructure modules

| Module | Status | Description |
|---|---:|---|
| `Microstructure/protocols.py` | active | Runtime-checkable protocol surfaces for phase-field models. |
| `Microstructure/anisotropy/base.py` | active | `AnisotropyKernel` strategy contract. |
| `Microstructure/anisotropy/isotropic.py` | active | Identity anisotropy. |
| `Microstructure/anisotropy/cubic.py` | active | Cubic-symmetry anisotropy hooks with consumer-bound fields. |
| `Microstructure/multiphase/kks_coupling.py` | active | KKS equilibrium, Newton partitioning, free energy, driving force, anisotropy helpers. |
| `Microstructure/multiphase/kks.py` | active | `KKSMultiphase` protocol wrapper delegating to `KKSCouplingPhysics`. |
| `Microstructure/multiphase/mobility.py` | active mixin | Steinbach-style mobility correction. |
| `Microstructure/multiphase/gibbs_simplex.py` | active mixin | 3-phase and N-phase Gibbs-simplex projection. |
| `Microstructure/multiphase/antitrapping.py` | active mixin | Pairwise anti-trapping current. |
| `allen_cahn.py`, `cahn_hilliard.py`, `nestler.py`, `steinbach.py`, `wbm.py` | protocol stubs | Constructors work; public methods raise `NotImplementedError`. |
| `Microstructure/thermodynamics/generators/dilute.py` | active generator | SymPy code generator for dilute thermodynamics. |
| `Microstructure/thermodynamics/generated/*` | generated | Do not hand-edit; excluded from member ruff config. |
| `Microstructure/thermodynamics/pycalphad_bridge.py` | bridge/stub | Bridge layer for thermodynamics generation. |

## 5. Relationships Between Modules

```mermaid
flowchart TD
  tifem["apps/tifem MaterialFactory"] --> builder["Mat_Obj_builder"]
  tifft["apps/tifft MaterialFactory"] --> builder
  builder --> sm["StressModel"]
  sm --> elastic["ElasticIsotropic or ElasticAnisotropic"]
  sm --> thermal["ThermalIsotropic"]
  sm --> plastic["PlasticityModels"]
  sm --> eos["EOS_functions (optional)"]
  sm --> pff["UniPF_Frac (optional)"]
  pff --> adapter["ASB/SPALL/COUPLED"]
  adapter --> sedecomp["StrainEnergyDecomposition"]
  builder --> evp_single["EVP_Uni.constitutive_model"]
  builder --> hyper["HyperElasticNeoHookean"]
  tipf["apps/tipf"] --> kks["KKSCouplingPhysics and KKSMultiphase"]
  kks --> mixins["mobility, simplex, anti-trapping"]
  kks --> aniso["Isotropic/Cubic anisotropy"]
```

The mechanical builder relationship is object composition: `StressModel`
contains the elastic/thermal/plastic/EOS/PFF objects, and the EVP
constitutive object contains the `StressModel`. The phase-field-fracture
relationship is an adapter relationship: `UniPF_Frac` does not decide whether
the input state is stress or strain; `ASB`, `SPALL`, or `COUPLED` supplies that
interpretation.

## 6. Contracts and API Invariants

### Library boundary

- `libs/ticonstit` must not import any workspace member.
- App consumers must inject `ticonstit` objects into their own kernels.
- Meshes, grids, global fields, time loops, file formats, and residual assembly
  are not `ticonstit` responsibilities.

### Taichi lifecycle

- Consumers should initialize Taichi before constructing and using
  data-oriented models in kernels.
- `ti_type` is forwarded through constructors; most mechanical defaults use
  `ti.f64`.
- Several APIs are `@ti.func` and must be called inside Taichi kernels or other
  Taichi functions.

### Mechanical convention

- `MechBase` accepts only `is_eng=2`.
- Voigt storage order is `[11, 22, 33, 12, 13, 23]`.
- The double-contraction metric is
  `G = diag(1, 1, 1, 2, 2, 2)`.
- Tangent comments in `EVP_Uni` and `ElastoViscoPlastic_Single` intentionally
  preserve metric-consistent rank-1 forms; do not simplify them by assuming
  Euclidean symmetry.

### Material dict contract for `build_material_objects`

Each material dict needs:

```python
{
    "id": 0,
    "type": "Elastic" | "JohnsonCook" | "VoceHardening" | "PowerLawModel" | "PowerLawSimp",
    "Elastic": {"model": "isotropic", "E": ..., "nu": ..., "rho": ...},
    "Thermal": {"specific_heat": ..., "QT_factor": ..., "thermal_expansion": ..., "k": ...},
    "Plastic": {...},
}
```

Optional blocks:

- `Elastic: {"model": "anisotropic", "C_voigt": [[...]], "R": [[...]]}`
- `Elastic: {"model": "field", "C_voigt": [[...]]}` (initial uniform fill;
  optional `n_elem`, `n_gp` allocate immediately, otherwise the app calls
  `ElasticField.allocate(n_elem, n_gp)`). The EVP wrapper then exposes
  `eval_pk2_gp(F, element, gp)`, `get_Lmat_gp(element, gp)` and
  `_has_gp_elastic_eval_pk2 = True`.
- `EOS: {"eos_type": "Gruneisen", "params": {...}}`
- `PF_model: {"pf_type": "asb" | "spall" | "coupled", "params": {...}}`, with an
  optional `deviatoric_spall_closure` (`"none"` default, `"mean_stress_unilateral"`, or the
  experimental `"crack_normal"`; the former name `"amor_tension"` is a deprecated alias of
  `"mean_stress_unilateral"`; see the closest-point projection below)

For `type: "Elastic"`, the builder injects empty `Plastic` and `Thermal`
defaults on a shallow copy if those blocks are missing.

### Plasticity carrier contract

Every plasticity carrier exposes:

```python
get_R(peeq)
get_dR(peeq)
get_H(edot)
get_dH(edot)
get_Q(T)
get_dQ(T)
eval_components(peeq, edot, T) -> (R, rate, thermal, dR, drate, dthermal)
```

`PureElastic` implements the same surface with a sentinel yield stress `1e30`
and zero hardening/rate derivatives.

Rate factors follow one rule, with $x = \dot\varepsilon/\dot\varepsilon_0$:

| Carrier | $H(\dot\varepsilon)$ | $dH/d\dot\varepsilon$ |
|---|---|---|
| `JohnsonCook`, `JohnsonCookGenerated` | $1 + C\ln(1 + x)$ | $C/\big(\dot\varepsilon_0(1 + x)\big)$ |
| `PowerLawModel`, `VoceHardeningModel`, `SwiftVoce` (with `edot0`, `m`) | $(1 + x)^m$ | $m(1 + x)^{m-1}/\dot\varepsilon_0$ |

Each factor is 1 at $\dot\varepsilon = 0$, never below 1, smooth for $\dot\varepsilon \ge 0$
with a finite slope there, and tends to the classical $1 + C\ln x$ or $x^m$ for $x \gg 1$.
At the reference rate the Johnson-Cook factor is $C\ln 2$ above the classical one (3.5 % for
$C = 0.05$); the static strength $R(p)\,Q(T)$ is unchanged. The classical forms floored at
1 have a kink at $\dot\varepsilon = \dot\varepsilon_0$, where the radial return's first
Newton step from a zero increment overshoots the root and its line search cannot return at
explicit time steps. `EVP_Uni` still clamps every carrier's factor to $[1, 10^8]$, which only
acts on laws outside this rule (Nixon's power law, user laws).

## 7. Algorithmic Boxes

The boxes below describe code that exists now. They are not textbook
derivations unless explicitly stated by source comments.

### Material builder

$$
\begin{aligned}
\textbf{input: }& \{m_i\}_{i=1}^{n},\; \text{flag},\; \text{dtype} \\
\textbf{for each }m_i:&\\
& p_i \leftarrow \text{MODEL\_TABLE}[m_i[\text{type}]] \\
& e_i \leftarrow
  \begin{cases}
  \text{ElasticIsotropic}, & m_i[\text{Elastic}].\text{model}=\text{isotropic}\\
  \text{ElasticAnisotropic}, & m_i[\text{Elastic}].\text{model}=\text{anisotropic}\\
  \text{ElasticField}, & m_i[\text{Elastic}].\text{model}=\text{field}
  \end{cases}\\
& q_i \leftarrow \text{optional EOS object}\\
& d_i \leftarrow \text{optional PFF object list}\\
& S_i \leftarrow \text{StressModel}(m_i,e_i,\text{ThermalIsotropic},p_i,d_i,q_i)\\
& C_i \leftarrow \text{EVP\_Uni.constitutive\_model}(S_i,\text{flag})\\
\textbf{return }& \{m_i[\text{id}] : C_i\}
\end{aligned}
$$

### Cut-plane viscoplastic update

Implemented in both `EVP_Uni._Cut_Plane_Visco_impl` and the legacy single
object.

$$
\begin{aligned}
\sigma^{tr} &= \sigma_n + C:D\Delta t,\\
s^{tr} &= \operatorname{dev}(\sigma^{tr}),\\
\sigma_{vm}^{tr}, n &= \operatorname{vm\_and\_normal}(s^{tr}),\\
f &= \sigma_{vm}^{tr} - R(p_n)Q(T_n).
\end{aligned}
$$

If `f` is below tolerance, the step is elastic. Otherwise Newton updates
`dlambda >= 0` using the residual recomputed from
`sigma = sigma_tr - dlambda C n`. The output updates
`p_{n+1}=p_n+dlambda`, `edot=dlambda/dt`, stress, temperature, and plastic
strain increment.

### Closest-point projection

Implemented in `EVP_Uni._Closest_Point_Projection_impl` and the legacy single
object.

$$
\begin{aligned}
w_s &= g_\text{ASB}(d_s)\quad \text{if ASB is active, else }1,\\
w_t &= g_\text{spall}(d_t)\quad \text{if spall is active, else }1,\\
w_s &\leftarrow w_s\,\bigl(w_t H^+ + H^-\bigr),\qquad H^+ = [\,h^{tr} \ge 0\,],\ H^- = 1-H^+,\\
g(\Delta\lambda) &=
\sigma_{vm}^{tr} - 3\mu\Delta\lambda
- R(p_n+\Delta\lambda)Q(T_n)H(\Delta\lambda/\Delta t).
\end{aligned}
$$

The return is effective-stress plasticity (Zhang 2023 Eqs. 24/28/32): the trial
is built from the EFFECTIVE stress of the previous step, the yield is undegraded,
and the damage degrades the result once, $s = w_s\,s_\text{eff}$ and a tensile
mean stress $h = w_t\,h_\text{eff}$, so the physical flow stress is $w_s R$.
The output `stress` is the degraded stress, `stress_eff` the effective one the
caller carries into the next step (`Closest_Point_Projection_eff` returns both);
`VM` and the adiabatic heating use the physical stress. The tangents scale the
effective consistent tangent the same way. The solver applies Newton correction
with a backtracking line search and clamps rate multipliers to `[0.01, 10]`.

The third line is the opt-in deviatoric spall closure `mean_stress_unilateral` (default
`"none"`; formerly `amor_tension`, still accepted with a `DeprecationWarning`): an open spall
crack (trial mean stress $h^{tr} \ge 0$) also loses its deviatoric stress (hence its physical
flow stress), a closed one keeps it completely. It is not the Amor split: Amor keeps the
deviator degraded under compression and switches on $\operatorname{tr}\varepsilon$, and the
spall drive it pairs with carries no deviatoric energy. It is a replaceable `@ti.func`
(`ticonstit.bricks.damage_coupling.DEVIATORIC_SPALL_CLOSURES`, selected with
`deviatoric_spall_closure=`); `"none"` keeps $w_s$ unchanged. It is off in the
coupled mode with an ASB model, where $w_s = g_\text{ASB}(d_\text{comb})$
already carries the spall damage. The tangents, the GTN return and the
`PFDamageCoupling` brick apply the same closure on the same mean-stress sign
(the EOS return tests $-p_\text{eos}$ at the start-of-step energy).

`"crack_normal"` is an **experimental**, opt-in alternative (not calibrated): the caller
passes $d_t = 0$ to the return map and degrades its spatial stress afterwards with a fixed
smeared crack, `degrade_stress_crack_normal`: an open crack of unit normal $n$
($s_{nn} = n\cdot\sigma\cdot n > 0$) keeps $w_t$ of its normal traction,
$\sigma_d = \sigma - (1 - w_t)\,s_{nn}/(\lambda + 2\mu)\,(\lambda I + 2\mu\, n\otimes n)$,
and every other stiffness; a closed one is intact. The normal is the maximum principal
direction of the effective stress, frozen once $d_t \ge$ `CRACK_NORMAL_FREEZE_DAMAGE`
(`crack_normal_update`); `degrade_tangent_crack_normal` is the exact derivative at fixed $n$.
Isotropic linear elasticity only. In tifem only the explicit phase-field route carries it
(`deviatoric_spall_closure: crack_normal`, per-GP `CrackN`), without hourglass control or an EOS.

### EOS-coupled closest-point projection

Implemented in `EVP_Uni._CPP_EOS_impl` and the legacy single object.

$$
\begin{aligned}
C_\text{dev} &= C - K_\text{el} v\otimes v,\qquad
v=[1,1,1,0,0,0]^T,\\
\Delta \ln J &= \Delta t\,\operatorname{tr}(D)
  + 3\alpha_T\Delta T \quad \text{if }D\text{ excludes thermal strain},\\
J_{n+1} &= J_n \exp(\Delta \ln J),\\
\mu_J &= J_{n+1}^{-1}-1,\\
p_\text{eos} &= \text{EOS.get\_pressure}(\mu_J,e_{n+1}),\\
\sigma_{n+1} &= w_s s_{n+1} - p_\text{phys} I.
\end{aligned}
$$

The plastic multiplier solve is the same radial-return scalar problem as CPP.
The hydrostatic stress is supplied by EOS pressure, not by the elastic bulk
part.

### Hyperelastic Neo-Hookean

`HyperElasticNeoHookean` uses `C = F^T F`, `J = sqrt(det(C))`, and

$$
W(C)=\frac{\mu}{2}\left(J^{-2/3}\operatorname{tr}C-3\right)
     +\frac{\kappa}{2}(J-1)^2.
$$

The stress method returns second Piola stress:

$$
S = \mu J^{-2/3}\left(I-\frac{\operatorname{tr}C}{3}C^{-1}\right)
    + \kappa(J-1)J C^{-1}.
$$

The tangent is computed by explicit loops over the fourth-order derivative and
then mapped to Voigt with shear-column scaling compatible with `is_eng=2`.

### Cohesive incremental dissipation

`CohesiveLaw.dissipation(inp, start_n, start_s) -> CohesiveDissipation` (`m`,
`dm_dn`, `dm_ds`, `damage_out`, `dm_dstart_n`, `dm_dstart_s`) returns the energy
per unit area that the damage of a trial opening dissipates from the committed
damage `inp.damage_in` for the bilinear and B-K laws. `start_n` and `start_s` are
the normal opening and shear magnitude at the last commit (the step start); only
the viscous law reads them, and the caller keeps them as history (tifem's
`CohesiveInterface` stores them per point as `opening_n`, `opening_s`). The
derivatives have units of traction in the local normal and effective shear
directions, with respect to the trial opening (`dm_dn`, `dm_ds`) and the start
opening (`dm_dstart_*`, zero without viscosity). The returned damage matches
`update` for the same input. Use `dissipation_at(inp, start_n, start_s, point)`
with the seven parameters of `update_at` for regional data. Viscosity stays on
the law. Before 0.20 the call was `dissipation(inp)`.

**Rate-independent law**

Damage dissipates `Y dd` with `Y = 1/2 (K_n <dn>+^2 + K_s ds^2)`. On the
softening line at fixed mixity `Y dd = 1/2 K_eff rho delta_m0 d delta_m`, so a
step from `d_0` dissipates

$$
m = \tfrac12 K_{\rm eff}\,\rho\,\delta_{m0}\,\big(\min(\delta_m,\delta_{mf})-\delta_{ma}\big),
\qquad \delta_{ma}=\delta_{m0}\,\frac{\rho}{\rho-d_0},
$$

which equals `sqrt(Y_a Y_1) (d_1 - d_0)` and is exact for any step at fixed
mixity, onset and saturation inside the step included. The backward-endpoint
rule `Y_1 (d_1 - d_0)` costs the same and is first order: on the 280 J/m^2
mode-I interface of the tests it misses `G_Ic` by 11 % with 40 steps to the
final opening and by 0.66 % with 640 (trapezoid in `d`: 1.0 % and 0.004 %).
Under mixity rotating inside a step the rule evaluates the step at the trial
mixity and converges at first order. The derivative is exact on the loading
branch at fixed `d_0`; it is zero wherever the damage is frozen, and one side
is returned on the switches. Near pure mode I the B-K term makes the slope in
the shear opening go as `delta_s^(2 bk_eta - 1)`; `delta_s` is a magnitude, so
the value at `delta_s = 0` is the `delta_s -> 0+` limit: 0 for `bk_eta > 1/2`,
finite and not zero at `bk_eta = 1/2` (returned at `delta_s = 0` and at any tiny
positive `B`), unbounded below 1/2. A brittle mixity (`r_f <= 1`) dissipates
`1/2 K_eff delta_m0^2 (1 - d_0)`.

**Experimental viscous law**

Use the same time increment and viscosity as in the traction update.
With `w = dt / (eta + dt)` and `h_1 = d_ri(trial) - d_0`, backward Euler
advances damage by `w h_1`. Let `h_0 = max(d_trial(start), d_0) - d_0` be
the lead of the target over the damage at the start opening and
`r = min(h_0, h_1)` the part of it that relaxes in the step. The lag `r`
relaxes while the driving force moves from `Y_0` (start) to `Y_1` (trial);
the rest of the target change follows the softening envelope. Both parts
scale with `w`, so their damage sums to `w h_1`:

$$
m = w\left[\big((1-\theta)Y_0 + \theta Y_1\big)\,r + m_{\rm ri}(d_0 + r)\right],
\qquad \theta = \frac{1}{\kappa} - \frac{1}{e^{\kappa}-1},\quad \kappa = \frac{dt}{\eta}.
$$

`m_ri(s)` is the rate-independent integral above at the trial mixity, from
damage `s`. `theta` is the mean time within the step of a relaxation that
decays like `exp(-kappa t)`: 1/2 for short steps, about `1/kappa` for long
ones. It is computed from its ten-term Bernoulli series below `kappa = 1`,
from the closed form up to 60 and as `1/kappa` above, within a few ulp in
`f64` over the whole range.

- Exact: a held opening books `Y (d_1 - d_0)`, the drop of the stored
  energy, for any step.
- Second order in the discrete work balance of the backward-Euler update.
  On an open interface the endpoint traction trapezoid less the change of
  stored energy over a step is exactly `1/2 delta_0^T K delta_1 (d_1 - d_0)`.
  The booked work equals it at a held opening and on a fixed-mixity step
  from an envelope start without lag. Elsewhere the balance does not
  telescope exactly: on a smooth path, as `dt` tends to zero at fixed `eta`,
  the defect is `O(dt^3)` per step and `O(dt^2)` in sum. The unit tests
  show ratio 4.00 per halving for a point held past the failure opening,
  and order 2.0 on a ramp, a rotating mixity and a load-hold-unload path.
  Against the continuous Duvaut-Lions integral of `Y dd` the error stays
  first order, because the backward-Euler damage update is first order.
- Rate-independent limit: with a consistent start (`h_0 = 0`, as every
  rate-independent history leaves it) `m = w m_ri(d_0)`, which tends to the
  integral above as viscosity tends to zero, steps across onset and
  saturation included. One step from the undamaged state to full separation
  books `w G_c(B) <= G_c(B)` in pure and mixed mode.
- Changing mixity: the envelope share is integrated at the trial mixity
  `B_1` from `s = d_0 + r`, so its mean driving force lies between
  `Y_a(B_1, s)` (where that envelope reaches `s`) and `Y_1`. A step whose
  mixity swings toward a weaker envelope can book it below every Y on the
  straight opening path. Since `Y_0 <= Y_a(B_0, s)`, the shortfall below
  `min(Y_0, Y_1)` is at most `Y_a(B_0, s) - Y_a(B_1, s)`: zero at fixed
  mixity, and the endpoint-mixity error of the rate-independent rule scaled
  by `w`. On the stored states of the demo 30 drop the shortfall is zero at
  H, and at H/4 it reaches a mean of 0.9999 of `min(Y_0, Y_1)` at 8 points.
- `m >= 0`, and along a loading ray at fixed history and step it does not
  decrease. At zero time increment the result and gradients vanish.
- Not improved: a step in which the opening crosses onset or the failure
  opening is booked along the envelope, which is exact only at `w = 1`;
  such steps stay first order in their own error and dominate at coarse
  steps (`dt / eta` of 5 to 20 in the measured drop). Over a viscous
  history the converged dissipation exceeds `G_c` while the damage still
  lags past the failure opening.

Before 0.20 the rule was `m = w(1-w) Y_1 h_1 + w^2 m_ri(d_0)`, first order in
the discrete balance, with a defect of order `dt / eta` even at a held opening.

The gradient holds time and history fixed. With the start fixed it is
`w (theta h_0 grad Y_1 + grad m_ri(d_0 + h_0))` for `h_1 > h_0`, and
`w (theta h_1 grad Y_1 + Ybar grad h_1)` otherwise, `Ybar` the weighted
driving force; `grad h_1` uses the damage derivative of the traction
tangent, both mixity-dependent openings included. The start derivative is
`w (1 - theta) r grad Y_0`, plus `w (Ybar - Y_a) grad h_0` for `h_1 > h_0`
with `Y_a` the envelope driving force at damage `d_0 + h_0`. One side is
returned at `h_1 = h_0` and on the other switches.

**Separating relaxation from opening changes**

`law.dissipation_split(inp, start_n, start_s)` takes the trial input and
the committed normal opening and shear magnitude in the local frame.
`law.dissipation_split_at(inp, start_n, start_s, point)` uses the same
seven regional parameters for both evaluations. A point lagging its target
can dissipate even at the step-start opening.

For fixed committed damage, time increment and viscosity, let `M(x)` be
the discrete work per unit area returned by `dissipation`. The split
compares two backward-Euler trials from that same committed state.

| Result | Work `m` | Trial gradient `(dm_dn, dm_ds)` |
| --- | --- | --- |
| `total` | `M(trial)` | `grad M(trial)` |
| `relaxation` | `M(start)` | zero |
| `driven` | `M(trial) - M(start)` | `grad M(trial)` |

Both trials use the same start opening, so `M(start)` is the held work
`w Y(start) h_0`. Only `total.damage_out` advances history. The fields
`drelaxation_dstart_n` and `drelaxation_dstart_s` give the derivatives of the
held work with respect to the start opening. The driven contribution's start
derivatives are `total.dm_dstart_*` less these.

Backward Euler fixes the damage update. The choice to subtract a held trial
using the same work quadrature defines this split. The exact stored-energy
drop at fixed opening, `Y(start) Δd`, is what the held trial books.
Using the same rule twice gives exactly zero driven work on
a hold and can give negative driven work on unloading. The two
terms sum to the full discrete work at each point and over any sequence
of accepted steps. Use the total for energy accounting. On a smooth path
at fixed positive viscosity, the driven term is generally of order
`dt²` per step, so its sum tends to zero under refinement. A positive
target for the driven term excludes pure relaxation but does not
guarantee a positive load increment.

For an integrated constraint with changing surface area, subtracting
the two integrated measures requires `J_trial M(trial) - J_start M(start)`
at each quadrature point. The start term is fixed, so differentiate the
full trial term, including its area and frame. Multiplying `driven.m` by
`J_trial` instead weights both contributions by the trial area.

**Admissibility**

`require_incremental_dissipation(law)` accepts either branch and refuses
`Chen2021Law`, `VariationalInterfaceLaw`, `PlaneLaw` and a B-K law
with `bk_eta <= 0.5` and `G_Ic != G_IIc` (`dissipation_point_problem` names the
reason): below 1/2 the slope is unbounded, and at exactly 1/2 the one-sided slope
`c` holds in every shear direction, so `m ~ m0 + c |delta_s|` is a cone at
`delta_s = 0` with no single gradient (the assembled row there is zero while `m`
changes to first order). With `G_Ic == G_IIc` the toughness derivative is zero
for any `bk_eta`.

### Phase-field fracture coefficients

`UniPF_Frac` defines

$$
\alpha(d)=\xi d+(1-\xi)d^2,\qquad
\omega(d)=\frac{(1-d)^m}{(1-d)^m+a_1 d(1+a_2d+a_3d^2)}.
$$

The degradation used by mechanical stress updates is

$$
g(d)=\kappa+(1-\kappa)\omega(d).
$$

Weak-form coefficients:

$$
a_0=\frac{G_c}{c_\alpha\ell}\alpha'(d),\qquad
k_0=\frac{2G_c\ell}{c_\alpha},\qquad
s_0=g'(d)H=(1-\kappa)\,\omega'(d)H.
$$

The drive term is the derivative of the degradation the mechanics actually
applies, not of $\omega$ alone, so the coupled staggered system stays
variational. $\kappa$ is a per-family quantity and is therefore an explicit
argument of `phase_coeffs_local` / `local_energy_density_local` /
`phase_tangent_coeffs_local*` (exactly as it already was of
`degradation_local`): bulk domains pass `Params.kappa`, the smeared-cohesive,
yarn and fiber-plane families pass the interface residual
$\kappa_\Gamma=\kappa/\beta$. The stored history $H$ is always the
UNDEGRADED driving energy.

### KKS multiphase point update

`KKSMultiphase.phi_rate` delegates to `KKSCouplingPhysics`:

$$
\dot\phi_{\alpha\beta}
=-\frac{M_{\alpha\beta}}{N\epsilon}
\left[
\frac{\delta F}{\delta\phi_\alpha}
-\frac{\delta F}{\delta\phi_\beta}
+ P(\phi_\alpha,\phi_\beta)\Delta f_{\alpha\beta}
\right],
$$

where

$$
P(\phi_\alpha,\phi_\beta)=
\frac{8N}{\pi}(\phi_\alpha+\phi_\beta)\sqrt{\phi_\alpha\phi_\beta}.
$$

The KKS concentration partitioner `Newton(...)` is currently the built-in
binary-dilute 3-phase / 1-species form. Consumers needing other chemistry must
inject a custom driving-force function or call lower-level coupling methods.

### Fourier table lookup

`FourierConduction._interp_table` clamps outside the table range and otherwise
uses piecewise-linear interpolation:

$$
v(T)=v_i+\frac{T-T_i}{T_{i+1}-T_i}(v_{i+1}-v_i),
\qquad T_i\le T<T_{i+1}.
$$

### Radiation flux

`RadiationProperties` implements

$$
q_\text{rad}=\epsilon\sigma F(T_s^4-T_\infty^4),\qquad
\frac{\partial q}{\partial T_s}=4\epsilon\sigma F T_s^3.
$$

### GTN rate update

GTN stress integration is `GTN_Uni.constitutive_model`, built from a GTN card by
`build_gtn_objects`. `GTN_Update_Flag` selects the `"Implicit"` return map or
the `"Rate_Tangent"` update.

The implicit (Aravas) return solves `R1 = dEp dPhi/dq - dEq dPhi/dp = 0` and
`R2 = Phi = 0` in the volumetric and deviatoric increments `(dEp, dEq)`, with the
matrix flow stress at the end of the step,
`sigma_bar = R(eps_M0 + d eps_M) H(d eps_M / dt) Q(T)` (`H` and `Q` with a rate-dependent
matrix, `do_rate=1`; `T` at the start of the step). The matrix strain increment is fixed by
the work closure `(1 - f0) d eps_M sigma_bar = p dEp + q dEq`. The return solves that closure
at every iterate ([below](#the-matrix-work-of-a-step)) and its Newton matrix is the exact Jacobian of
`(R1, R2)`, including the term `d sigma_bar / d(d eps_M) = R' H Q + R H'(edot) Q / dt`. Its
second part grows as `1/dt`, so a return that lags the rate by one iterate, or leaves this
term out of its Jacobian, stops converging at explicit time steps. The consistent tangent
differentiates the same system. The return stops when `|R2| < tol_res` and `R1` is small against its own two
terms (relative `100 tol_res`, at most `1e-4` in f64 and `1e-3` in f32). It also stops after
a Newton increment below `tol_inc` that is not larger than the previous one, provided both
residuals of the state it led to are small against their own terms (relative `1e-4` in f64,
`1e-3` in f32). `R1` has the unit strain/stress, so it is never compared with an absolute
number, and the line search multiplies it by the flow stress: a model in MPa and the same
model in Pa take the same iterates. All returned values belong to one state.

The argument of the hyperbolic functions, `3 q2 p / (2 sigma_bar)`, is limited to 200 in f64
and to 39.9 in f32, so that `cosh` and the products of two of them stay finite. Below the
limit nothing changes. Beyond it the yield function no longer grows with the pressure; the
von Mises stress of a point without porosity is still returned to the flow stress.

Without voids the return is the backward-Euler J2 return; with a rate-independent matrix its
stress on a proportional path does not depend on the number of steps. With voids the error is
of first order in the step size: the closure and the void growth use the porosity `f0` of the
step start, and the strain nucleation takes its rate at `eps_M0`. This does not hold for a step
that jumps over a drop of the strength (below): its matrix strain does not go to zero with the
step, so the error of these start-of-step values and of the plastic heat stays. The one-shot
`"Rate_Tangent"` update with `theta = 0` is explicit in the flow stress as well.

<a id="the-matrix-work-of-a-step"></a>
**The matrix work of a step.** The closure asks for the strain increment `x` at which the work
`x sigma_bar(x)` equals the plastic work of the iterate. Flow stress, slope and strain are always
those of one evaluation of the law, whose residual is below `1e-14` of the work in f64 and `1e-6` in
f32. Where the rounding of the law does not allow that (a strength that is a small difference of
large terms), `x` lies between two neighbouring values with residuals of opposite sign.

- *The work rises for certain*: Voce, Johnson-Cook, power-law and Swift-Voce matrices with hardening
  parameters and rate exponents that are not negative, and the Nixon rate law. There is one solution,
  and an explicit step takes two evaluations of the law per iterate.
- *Tables*: the pieces are walked from the start of the step, so the solution is that of the first
  rising branch.
- *Any other law* (a negative `Q_inf` or `K`, Zerilli-Armstrong, a law of your own, also one derived from
  a law above): the work is followed from small increments that double, which takes more evaluations.
  A dip between two of them is not seen. A solution with less than half of the largest strength
  met on the way is therefore not accepted.

"Not solved" means that the matrix has no strength, that its work turns down before it reaches the
one asked for, or that the step loses more than half of the strength. The Newton iteration of the return
then ends. Where the search below is compiled it looks for the state; otherwise the return is not
converged. On `explicit_dynamic` the point repeats the step in smaller sub-steps, and the run stops if
none succeeds. On the implicit routes the step is cut back (`solver.time.cutback`) or the run stops.

Newton can end without a solution, or on a wrong root of the two equations: a negative
deviatoric increment, a negative `q`, a porosity below 0, or a matrix strain that falls. It can
also end on a right root that is not the state of the step, where the matrix softens steeply and
the equations have several. The return then finds the state by bracketing. It follows the matrix
strain increment `x` from 0. At a given `x` the flow stress is known, so the stress and the
plastic increments follow from the trial stress, and their plastic work supplies a matrix strain
`X(x)`. The state is the first `x` with `x = X(x)`. The search takes over:

- after a Newton iteration without a solution or with a wrong root, for example where a matrix
  hardens from almost no strength;
- from the start, where the matrix may soften so steeply within reach of the step that several
  states exist. Only tables are examined for this, piece by piece. Newton comes first for every
  other law, so for a law of your own that drops steeply the state may not be the first one.

Elsewhere the Newton iterates and the results are those of Newton alone. A search costs about ten
times a Newton return, so points of a steep table under pressure take longer. `search` in the
output struct is 1 for a state found by the search and 2 for one behind a drop of the strength.

The search needs the cosh potential and Gurson void growth, and it doubles the time to compile the
return. The constructor argument `state_search` says whether it is there. The default `None`
compiles it for a table with a steep falling piece, for a law of a type the library does not know
or with a falling strength, and for an initial strength below `2e-4` of `3 mu`. It is left out for
power-law, Johnson-Cook and Voce matrices and for rising tables. There a step that Newton does not
solve, or solves on a wrong root, is not converged and has to be cut. That
happens in large steps at high mean stress, in 2 to 3 % of random steps up to 1 % strain and 16 % of
steps up to 5 %. `state_search=True` avoids it. A model without the search refuses a step within reach of a steep
piece of its table. The tangent of a return that is not converged is the elastic stiffness.

**Which state a softening matrix takes.** `x - X(x)` rises from the start of the step, and the
state follows a growing load continuously, as long as the matrix softens less steeply than the
stress unloads elastically: `-d sigma_bar / dx < 3 mu` in shear, and less than that under
pressure, where the elastic volume change adds to the unloading. The state is then unique for a
held porosity. A steeper piece ends that path. The point carries the load up to the largest one of
the branch before the piece. Beyond that load no state is connected to the start; the return takes
the first one behind the drop, so the stress jumps down. The parts of a steep piece are finite: a
load within about 1e-3 of the largest one may already get the state behind the drop.

A return reports `converged = 0` where no state exists or none is found: the matrix has no
strength at the start of the step (at the melting temperature) or loses it before a state is
reached, or the porosity of the state is above `ff`. No porosity above `ff` is
accepted, however small the excess: where `ff` is close to `fc`, the yield surface changes
much over a small change of porosity. For the same reason `ff` must exceed `fc` by at least 4
units in the last place of the float type. The shared `simulation_failed_flag` is not raised for a
wrong root or a porosity above `ff`. The caller has to read `converged` and cut the increment.
`failure` in the output struct holds the reason, and `GTN_Uni.RETURN_FAILURES` has the text of
each value.

**Coalesced points.** A point is coalesced when its effective porosity `f*` has reached the
failure value `0.9/q1` (`1/q1` would be full loss of strength). The constructor argument
`coalesced_response` of the implicit return says what such a point does:

- `"frozen"` (default): it takes no more plastic flow, returns the elastic trial stress and
  raises `simulation_failed_flag`. The caller has to remove the point; the explicit route of
  TiFEM does so with a force ramp. Without that its stress grows without bound.
- `"limit_surface"`: it keeps flowing on the yield surface with `f*` held at `0.9/q1`. That
  surface leaves a small rest strength, `q <= 0.1 sigma_bar` and
  `|p| <= 0.07 sigma_bar / q2`, for every `q1`. Its porosity no longer changes. A point that reaches the
  limit within a step ends on the same surface, so the stress has no jump there, and the
  tangents are those of this surface. No failure flag is raised. TiFEM selects this for
  quasi-static and implicit runs. It needs the implicit return, the Tvergaard `f*` and no
  phase field.

With `"limit_surface"` the rest strength then goes to almost nothing. The matrix flow stress is
multiplied by

`g = max(1 - e / coalescence_drop_strain, g_min)`

in the yield function and in the work closure alike. `e` is the sum of
`sqrt(dEq^2 + 2/9 dEp^2)` over the steps that start on the limit surface, and
`coalescence_drop_strain` is a constructor argument (default 0.05). `g_min` is `1e-5` in f64,
which leaves a shear strength of `1e-6 sigma_bar`. In f32 it is `1e-3` (`1e-4 sigma_bar`),
because the round-off of the trial stress is larger than the smaller value.

- A step uses the `g` of its start. The matrix still hardens within the step: the flow stress
  that `g` multiplies is that of the end of the step, and the tangent holds its slope. Only the
  drop lags the strain, by one step: the error is of first order in the step size. The step in
  which a point coalesces has `g = 1`.
- The caller stores `e`: `inp.coalesced_strain` is the value at the start of the step and
  `out.coalesced_strain` the one at its end. Unloading does not restore strength.
- The consistent tangent of a plastic step on the limit surface gets `1e-6` of the elastic
  stiffness added, so that an element of such points is not singular. The stress does not
  contain it, and `implicit_update_jacobians` returns the derivatives without it
  (`limit_surface_tangent_floor` gives the term).
- The work per unit volume after coalescence depends on the drop strain, not on the element
  size, so the energy of a crack depends on the mesh.

The rate-tangent update:

1. builds metric-dependent elastic stiffness;
2. computes deviatoric stress and hydrostatic stress;
3. evaluates matrix flow strength, Gurson derivatives, and void nucleation
   rates;
4. forms Peirce-style tangent-modulus parameters;
5. computes stress rate, plastic strain rate, temperature rate, flow-stress
   rate, and void-fraction rate;
6. updates state and caps void fraction at `ff`.

On the palette path (`GTNParamPalette`) the GTN values, the isotropic elastic
constants, the heating values and the hardening row of the four typed laws are
read from the palette row at run time (`param_row_names` lists the layout), and
`ff_elem(elem)` gives the per-element coalescence cap.

## 8. How Consumers Get Solver Objects

These are object-construction examples only. They are not simulations.

### Elastic-only EVP object

```python
from ticonstit.Mat_Obj_builder import build_material_objects

materials = [{
    "id": 0,
    "type": "Elastic",
    "Elastic": {"model": "isotropic", "E": 210e9, "nu": 0.3, "rho": 7800.0},
}]

objects = build_material_objects(materials, is_eng=2)
cm = objects[0]
```

The consumer supplies strain-rate increments, stress state, equivalent plastic
strain, temperature, and `dt` inside its Taichi kernels.

### J2 plasticity object

```python
from ticonstit.Mat_Obj_builder import build_material_objects

materials = [{
    "id": 1,
    "type": "PowerLawSimp",
    "Elastic": {"model": "isotropic", "E": 210e9, "nu": 0.3, "rho": 7800.0},
    "Thermal": {"specific_heat": 500.0, "QT_factor": 0.9,
                "thermal_expansion": 1.2e-5, "k": 45.0},
    "Plastic": {"sigma0": 400e6, "K": 800e6, "n": 0.25, "p0": 1e-4},
}]

objects = build_material_objects(
    materials,
    is_eng=2,
    Stress_Update_Flag="Closest_Point_Projection",
)
cm = objects[1]
```

The consumer must store/update stress, `peeq`, temperature, and convergence
flags. The builder-backed object is now `EVP_Uni.constitutive_model`, which
still exposes the legacy tuple-returning convenience wrappers alongside the
dataclass-based `Stress_Update(inp)` surface.

### EOS-coupled plasticity object

```python
materials[0]["EOS"] = {
    "eos_type": "Gruneisen",
    "params": {"rho0": 7800.0, "C0": 5000.0, "S1": 1.5, "Gamma0": 2.0},
}
objects = build_material_objects(materials, is_eng=2)
cm = objects[1]
```

The consumer additionally supplies `Jn`, internal energy, and temperature
increment. The material object's stress update will dispatch to EOS-coupled
CPP when EOS is present.

### PFF-coupled object

```python
materials[0]["PF_model"] = {
    "pf_type": "coupled",
    "params": {
        "asb": {"Gc": 1.0, "ell": 0.01, "kappa": 1e-6, "xi": 1.0, "a1": 2.0, "a2": -0.5},
        "spall": {"Gc": 1.0, "ell": 0.01, "kappa": 1e-6, "xi": 1.0, "a1": 2.0, "a2": -0.5},
    },
}
objects = build_material_objects(materials, is_eng=2)
cm = objects[1]
```

The consumer supplies damage variables `d_s` and/or `d_t`, history fields, and
phase-field equation assembly. `ticonstit` supplies degradation and local
coefficients only.

### Hyperelastic object

```python
from ticonstit.Mat_Obj_builder import build_hyperelastic_objects

objects = build_hyperelastic_objects([{
    "id": 2,
    "HyperElastic": {"model": "neo_hookean", "mu": 80e6, "kappa": 160e6},
}])
he = objects[2]
```

The consumer supplies deformation gradients `F` and decides how stress/tangent
enter its finite-strain residual.

### Thermal conduction object

```python
from ticonstit.Thermal.FourierConduction import FourierConduction

thermal = FourierConduction(nphases=2, max_table_entries=8)
thermal.set_properties_from_dict(0, {"k": 45.0, "rho": 7800.0, "Cp": 500.0})
thermal.set_properties_from_dict(1, {
    "k": {"T": [300.0, 600.0], "values": [40.0, 35.0]},
    "rho": 7800.0,
    "Cp": 520.0,
})
```

The consumer supplies material ids and temperatures inside heat-transfer
kernels.

### Radiation object

```python
from ticonstit.Thermal.RadiationProperties import RadiationProperties

radiation = RadiationProperties(n_faces=128)
radiation.set_uniform_properties(emissivity=0.8, T_ambient=293.15)
```

The consumer supplies face ids and surface temperatures.

### KKS microstructure object

```python
from ticonstit.Microstructure.multiphase.kks import KKSMultiphase
from ticonstit.Microstructure.multiphase.kks_coupling import KKSCouplingPhysics

# gradient and divergence must be @ti.func callables supplied by the app.
coupling = KKSCouplingPhysics(
    Driving_force_function=None,
    gradient=gradient,
    divergence=divergence,
    nphases=3,
    n_species=1,
    k_ij=k_ij,
    omega_ij=omega_ij,
    M_ij=M_ij,
    D_alpha_ij=D_alpha_ij,
    slope_alpha_i=slope_alpha_i,
    Tm_pure=Tm_pure,
    eps=eps,
    Mobility_correction_phases_ij=mobility_flags,
    Antitrapping_correction_phases_ij=antitrapping_flags,
    dims=2,
    dtype=ti.f64,
    R=R,
    Vm=Vm,
    max_iter=20,
    tol_norm=1e-10,
    tol_res=1e-10,
)
model = KKSMultiphase(coupling)
```

The consumer owns fields, stencils, time stepping, and projection ordering.

## 9. API Reference

### Builders

| Symbol | Signature | Return |
|---|---|---|
| `build_material` | `(m, *, family=None, is_eng=2, Stress_Update_Flag="Closest_Point_Projection", Use_Is=False, ti_type=ti.f64)` | one family-native constitutive object |
| `build_materials` | `(materials, *, family=None, …same)` | `dict[id, object]` (mixed families ok) |
| `register_family` | `(builder: FamilyBuilder, *, detect_before=None)` | `None`; raises on duplicate name |
| `list_families` | `()` | `list[str]` |
| `build_material_objects` (shim) | `(materials, is_eng=2, Stress_Update_Flag="Closest_Point_Projection", Use_Is=False, ti_type=ti.f64)` | `dict[int, constitutive_model]` |
| `build_gtn_objects` (shim) | `(materials, is_eng=2, Use_Is=False, ti_type=ti.f64)` | `dict[int, GTN_Uni.constitutive_model]` |
| `build_cohesive_objects` (shim) | `(materials, ti_type=ti.f64)` | `dict[int, CohesiveLaw]` |
| `build_hyperelastic_objects` (shim) | `(materials)` | `dict[int, <finite-strain law>]` |

### Stress update data API

| Symbol | Kind | Notes |
|---|---|---|
| `EVP_Uni.StressUpdateInput` | `ti.dataclass` | Required mechanical fields plus optional PF/EOS and solver controls. |
| `EVP_Uni.StressUpdateOutput` | `ti.dataclass` | Stress, `peeq`, `edot`, temperature, VM stress, plastic increment, EOS energy data, convergence flag. |
| `make_stress_update_input` | `@ti.func` | Mechanical defaults only. |
| `make_stress_update_input_with_pf` | `@ti.func` | Adds `d_s`, `d_t`. |
| `make_stress_update_input_with_eos` | `@ti.func` | Adds `Jn`, internal energy, `dT`. |
| `EVP_Uni.constitutive_model.Stress_Update` | `@ti.func` | Dataclass dispatch API. |

### Plasticity carriers

| Class | Parameters |
|---|---|
| `JohnsonCookGenerated` (`generated.plasticity.JohnsonCook`) | `A`, `B`, `n_JC`, `C_JC`, `edot_ref`, `m_JC`, `T_ref`, `T_melt` |
| `JohnsonCook` (deprecated alias of `JohnsonCookGenerated`) | `A`, `B`, `n`, `C`, `edot0`, `m`, `T_ref`, `T_melt` |
| `PowerLawModel` | `sigma0`, `eps0`, `n`, `edot0`, `m`, `k`, `T_melt` |
| `PowerLawSimp` | `sigma0`, `K`, `n`, optional `p0` |
| `VoceHardeningModel` | `sigma0`, `Q_inf`, `b`, `edot0`, `m`, `alpha`, `T_ref` |
| `PureElastic` | optional ignored dict; uses sentinel yield stress |

### Elastic, thermal, EOS, PFF

| Class | Main methods |
|---|---|
| `ElasticIsotropic` | `get_Lmat(is_eng)` |
| `ElasticAnisotropic` | `get_Lmat(is_eng)` |
| `ThermalIsotropic` | `get_conductivity(T)`, `get_specific_heat(T)`, `get_alpha_T()`, `get_QT()` |
| `EOS_functions` | `get_pressure(mu, internal_energy)` after construction |
| `UniPF_Frac` | `alpha`, `omega`, `degradation`, `gamma_density`, `phase_coeffs`, `compute_c_alpha` |
| `StrainEnergyDecomposition` | volumetric/deviatoric/spectral energy and stress helpers |
| `ASB`, `SPALL`, `COUPLED` | `psi_drive(K, mu, state, J, history)` |

### Thermal package

| Class | Main methods |
|---|---|
| `ThermalBase` | `set_properties`, `set_properties_from_dict`, device getters, `get_properties_numpy` |
| `FourierConduction` | table setters, interpolating `get_conductivity`, `get_heat_capacity` |
| `RadiationProperties` | property setters, `radiation_flux`, `radiation_linearized_coeff`, `radiation_flux_and_deriv` |

### Microstructure package

| Class/function | Status |
|---|---|
| `PFModelBase`, `NonConservedPFModel`, `ConservedPFModel`, `MultiphaseNonConservedPF`, `BinaryNonConservedPF`, `ConcentrationCouplingMixin` | protocols |
| `AnisotropyKernel`, `IsotropicAnisotropy`, `CubicAnisotropy` | active |
| `KKSCouplingPhysics`, `KKSMultiphase` | active |
| `M_weighted_gibbs_simplex_3phases` | active `@ti.func` helper |
| `AllenCahnModel`, `CahnHilliardModel`, `NestlerModel`, `SteinbachModel`, `WBMModel` | protocol stubs; methods raise `NotImplementedError` |

## 10. Validation Map

Current ticonstit tests cover:

- EOS pressure construction and GPU backend smoke paths.
- EVP stress update dataclasses and convergence metadata.
- metric-symmetric consistent tangent behavior.
- isotropic and anisotropic elasticity routes.
- hyperelastic energy/stress/tangent behavior.
- pure-elastic material routing.
- plasticity carrier behavior.
- PFF characteristic functions, strain-energy decomposition, and adapters.
- microstructure protocols and protocol stubs.
- thermal base/conduction/radiation property carriers.
- math utilities and MechBase rotation helpers.

Recommended package check:

```bash
uv run pytest libs/ticonstit/tests -x
```

For docs-only edits, the package tests are not required to establish behavior,
but they are the regression suite behind this documentation.
