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
hardening of the matrix flow stress lagged at the start-of-step matrix strain
`eps_M0`. With a rate-dependent matrix (`do_rate=1`) the flow stress also depends
on the matrix rate, `sigma_bar = R(eps_M0) H(d eps_M / dt) Q(T)`, and the matrix
strain increment is fixed by the work closure
`(1 - f0) d eps_M sigma_bar = p dEp + q dEq`. The return solves that closure at
every iterate (a bracketed scalar Newton, monotone because `H` is non-decreasing)
and its Newton matrix is the exact Jacobian of `(R1, R2)`, including the term
`d sigma_bar / d(d eps_M) = R H'(edot) Q / dt`. That term grows as `1/dt`, so a
return that lags the rate by one iterate, or leaves this term out of its Jacobian,
stops converging at explicit time steps. The consistent tangent differentiates the
same system. The return stops on `|R1|, |R2| < tol_res`, or on a Newton increment
below `tol_inc` that is not larger than the previous one.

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
