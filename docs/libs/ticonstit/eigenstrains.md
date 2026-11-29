# Eigenstrains (`ticonstit.eig_strain`)

An **eigenstrain** is a stress-free strain: the strain a material point takes when nothing
holds it back. Thermal expansion is the first one in the library; moisture swelling and
phase-transformation strain have the same structure and are meant to be added beside it.

## Principle

An eigenstrain never enters a constitutive law. It changes the kinematic quantity the law
receives, and the law stays unchanged. That is why one eigenstrain works with every model
in the library (small-strain elasticity, hyperelasticity, rate-form plasticity, GTN, ...):

| Kinematics the caller uses | What the law receives |
|---|---|
| Small strain, total | $\varepsilon_\text{mech} = \varepsilon - \sum_k \varepsilon^*_k(x_k)$ |
| Small strain, increment | $\Delta\varepsilon_\text{mech} = \Delta\varepsilon - \sum_k \big[\varepsilon^*_k(x_{k,1}) - \varepsilon^*_k(x_{k,0})\big]$ |
| Rate form (hypoelastic, Hughes–Winget) | $D_\text{mech} = D - \sum_k \big[\varepsilon^*_k(x_{k,1}) - \varepsilon^*_k(x_{k,0})\big] / \Delta t$ |
| Finite strain, total | $F = F_\text{mech}\,F^*$, so $F_\text{mech} = F\,F^{*-1}$, with $F^* = \exp\big(\sum_k \varepsilon^*_k\big)$ |

$x_k$ is the scalar **driver** of contribution $k$ (temperature now; moisture concentration or
phase fraction later), at the start ($x_{k,0}$) and end ($x_{k,1}$) of the step.

In finite strain the eigenstrain is read as a logarithmic (Hencky) strain, so
$F^* = \exp(\varepsilon^*)$ is symmetric and $\det F^* = \exp(\operatorname{tr}\varepsilon^*)$. To first
order the multiplicative form is the additive one; the gap is second order in $\varepsilon^*$
(the tests check that it shrinks by four when the temperature change halves).

## Thermal expansion

`ThermalExpansion` has constant principal coefficients $\alpha_i$ [1/K] along the material axes:

$$
\varepsilon^*(T) = Q\,\operatorname{diag}\big(\alpha_i\,(T - T_\text{sf})\big)\,Q^T,
\qquad
F^*(T) = Q\,\operatorname{diag}\big(e^{\alpha_i (T - T_\text{sf})}\big)\,Q^T .
$$

- **Isotropic:** `ThermalExpansion.isotropic(alpha, T_sf)`, $\varepsilon^* = \alpha (T - T_\text{sf}) I$.
  Three equal principal values are also treated as isotropic.
- **Orthotropic:** `ThermalExpansion.orthotropic((a1, a2, a3), T_sf)`.
- **From a material card:** `ThermalExpansion.from_material_card(card["Thermal"], T_sf=None)`
  reads `thermal_expansion` (scalar, the key `ThermalIsotropic` already reads) or
  `thermal_expansion_principal` (three values), and the stress-free temperature from
  `stress_free_temperature` or the argument.

**Stress-free temperature $T_\text{sf}$.** This is a separate parameter. It is *not* the
`T_ref` of the Johnson–Cook or Voce laws, which is the reference of thermal softening. There is
no default: it must be on the card or passed in (typically the initial temperature).

**Temperature-dependent $\alpha$** is not implemented, but it fits the same interface. In
secant form, $\varepsilon^*_i = \alpha_{s,i}(T)\,(T - T_\text{sf})$ with $\alpha_s$ referred to
$T_\text{sf}$. In tangent form, $\varepsilon^*_i = \int_{T_\text{sf}}^{T} \alpha_{t,i}\,dT$.
Either way, compute increments as differences of that state function, never as
$\alpha_t(T_\text{mid})\,\Delta T$. Otherwise a temperature cycle leaves a residual strain and
the rate and total forms drift apart.

## Conventions, frames and units

- Strain is dimensionless. Temperature is in K, $\alpha$ in 1/K, $D$ in 1/s and $\Delta t$ in s.
- Voigt vectors are **raw tensorial** `(xx, yy, zz, xy, xz, yz)` with unscaled shear
  ($\varepsilon_{xy}$, not $\gamma_{xy}$). This is the convention of `MechBase` (`is_eng = 2`),
  of the stress updates and of `bricks/eos_coupling`.
- `Q` maps material-frame components to the frame of the kinematic quantity:
  $A_\text{work} = Q A_\text{mat} Q^T$. Choose it by kinematic form:
    - Small strain and Total Lagrangian: `Q = R`, the material→global orientation of
      `OrientationPalette`. $F^*$ acts on the reference configuration, so it is expressed in
      the reference frame, as in `OrientedModel`.
    - Rate form with a rotating frame (Hughes–Winget). $Q_n$ is the material→spatial rotation
      at $t_n$, carried like the stress: the update
      $\sigma_{n+1} = R_{1/2}(R_{1/2}\sigma_n R_{1/2}^T + \Delta\sigma)R_{1/2}^T$ carries a
      material tensor $Q_n A Q_n^T$ to $Q_{n+1} A Q_{n+1}^T$ with
      $Q_{n+1} = R_{1/2} R_{1/2} Q_n$, $Q_0 = R$ (`EigenstrainCoupling.advance_rate_frame`).
      The increment must be in the frame of the $D\,\Delta t$ the law receives. tifem's
      `TLCorotated` passes $D_\text{mid}$ (the rate on the midpoint configuration) unrotated,
      next to the carried stress rotated to the midpoint, $R_{1/2}\sigma_n R_{1/2}^T$; their
      material frame is the midpoint one, `Q = R_half @ Q_n` (`EigenstrainCoupling.rate_frame`).
      The update is then second order in the step, for a freely expanding rotating body and
      for one whose shape is held while it rotates. Rotating $D_\text{mid}$ by $R_{1/2}$ once
      more would need `Q = R_half @ R_half @ Q_n` and makes the stress update first order
      whenever spin and stretch do not commute.
- An isotropic eigenstrain never reads `Q`, and its increment has no displacement derivative.
  For an orthotropic eigenstrain in a rotating frame, $R_{1/2}$ depends on the velocity gradient.
  The increment rotated by $R_{1/2}$ therefore contributes to a consistent tangent.

## The pieces

| Object | Role |
|---|---|
| `PrincipalEigenstrain` (`base.py`) | Base for eigenstrains that are diagonal in the material frame. A subclass gives the per-axis law, and the base builds the tensors, the closed-form $F^*$ and $F^{*-1}$, and the NumPy twins. |
| `validate_eigenstrain_type` | Checks a class before use: a `driver` name, the device contract, `@ti.func` methods with the right parameters, and plain host twins. |
| `ThermalExpansion` (`thermal.py`) | Thermal contribution, driver `"temperature"`. |
| `EigenstrainBundle` (`bundle.py`) | Sum of contributions unrolled at compile time. Modes are `"total"` and `"deviatoric"`. Each driver may appear once. |
| `ZeroEigenstrain` | The empty bundle. |
| `EigenstrainCoupling` (`coupling.py`) | The adapter a caller runs just before its stress update. |

Device methods of a contribution, each with a NumPy twin named `<name>_np`:

```text
strain(x, Q)        -> 3x3   eps*(x)
increment(x0, x1, Q)-> 3x3   eps*(x1) - eps*(x0)   (increments telescope to the total)
derivative(x, Q)    -> 3x3   d eps*/dx             (for monolithic thermo-mechanical tangents)
stretch(x, Q)       -> 3x3   F*   = exp(eps*)
stretch_inv(x, Q)   -> 3x3   F*^-1
```

The coupling takes driver *vectors* of length `coupling.n_slots`, where slot `k` is
`coupling.drivers[k]`:

```python
@ti.func
def gp_update(...):
    x0 = ti.Vector([T_n])      # (temperature,)
    x1 = ti.Vector([T_np1])
    eps_mech = cp.small_strain(eps, x1, R)                 # small strain, total
    D_mech = cp.rate_of_deformation(Dv, x0, x1, dt, Q)     # rate form
    F_mech = cp.deformation_gradient(F, x1, R)             # finite strain, total
```

### Finite strain: back to the reference configuration

A law called with $F_\text{mech}$ returns its PK2 stress $S_\text{mech}$ and tangent
$\partial S_\text{mech}/\partial E_\text{mech}$ on the stress-free intermediate configuration.
A Total Lagrangian caller assembles over the reference configuration and needs, with
$G = F^{*-1}$ (symmetric):

$$
S = \det F^*\; G\,S_\text{mech}\,G,
\qquad
\mathbb{C}_{IJKL} = \det F^*\; G_{Ii} G_{Jj} G_{Kk} G_{Ll}\, \mathbb{C}_{\text{mech},ijkl} .
$$

These follow from $W(E) = \det F^*\, W_\text{mech}(E_\text{mech})$ with
$E_\text{mech} = G\,(E - E^*)\,G$. The Cauchy stress of $(F, S)$ is the law's Cauchy stress of
$(F_\text{mech}, S_\text{mech})$. `EigenstrainCoupling.pk2_from_mechanical` and
`pk2_tangent_from_mechanical` (Pattern-2 Voigt tangent, shear columns doubled) do this, and
`log_volume_ratio(ln J, x, Q)` returns $\ln\det F_\text{mech} = \ln J - \operatorname{tr}\varepsilon^*$
for drives that read the volume change. Using $S_\text{mech}$ directly in a reference-configuration
assembly is wrong by $\det F^*\,F^{*-2}$, about $1 + \alpha\Delta T$ for isotropic expansion.

## Activation is explicit

The apps decide per simulation which eigenstrains are on, for example
`physics.mechanics.eigenstrains: [thermal]`, which defaults to empty. A nonzero coefficient on
the card does not switch anything on. With nothing configured, the app builds
`EigenstrainCoupling.none()`. Every method is then guarded by `ti.static` on a Python bool, so
it returns its input unchanged and compiles to the same IR as a kernel without the call.

## Equation of state: no double counting

A law that owns the volumetric response (an EOS taking the pressure from the total volume ratio
and the internal energy) gets the coupling with `deviatoric_only=True`, so only
$\operatorname{dev}\varepsilon^*$ is removed and $F^* = \exp(\operatorname{dev}\varepsilon^*)$ is
isochoric. The caller then passes that law the total volumetric deformation and no thermal volume
term: for `EVP_Uni`, `dT = 0` (or `D_is_mech = 0`), since with `D_is_mech = 1` it adds
$3\alpha\,\Delta T$ to $d\ln J$ and the thermal volume would be counted twice. A law whose pressure
comes from an elastic bulk modulus does not own the volume and needs the total mode; in
deviatoric mode its thermal volume change would be lost. Isotropic thermal expansion is dropped
at construction in deviatoric mode and contributes exactly zero.
`strain_parts` / `increment_parts` still return the volumetric and deviatoric parts of the full
eigenstrain, for a caller that needs the volumetric part elsewhere.

## Adding an eigenstrain: moisture swelling

Moisture swelling has the same three forms with a different driver and coefficient. The driver
is the moisture concentration $c$ (mass fraction, or whatever unit the diffusion solve uses).
The coefficients are principal swelling coefficients $\beta_i$ [1/unit of $c$], and the
reference is the stress-free concentration $c_0$:

```python
@ti.data_oriented
class MoistureSwelling(PrincipalEigenstrain):
    driver = "moisture"

    def __init__(self, betas, c0, ti_type=ti.f64):
        self.beta = tuple(float(b) for b in betas)
        self._init_principal(isotropic=len(set(self.beta)) == 1, reference=c0, ti_type=ti_type)

    @ti.func
    def _axis_strain(self, c):            # e_i = beta_i (c - c0)
        return ti.Vector([self.beta[0], self.beta[1], self.beta[2]]) * (c - self.reference)

    @ti.func
    def _axis_increment(self, c0, c1):    # difference of the state function
        return ti.Vector([self.beta[0], self.beta[1], self.beta[2]]) * (c1 - c0)

    @ti.func
    def _axis_derivative(self, c):
        return ti.Vector([self.beta[0], self.beta[1], self.beta[2]])

    # ...and the NumPy twins _axis_strain_np, _axis_increment_np, _axis_derivative_np
```

`EigenstrainBundle([thermal, MoistureSwelling(...)])` then has drivers
`("temperature", "moisture")`. If the two principal frames do not coincide, the bundle combines
them as $F^* = \exp(\varepsilon^*_\text{th} + \varepsilon^*_\text{sw})$ by scaling and squaring.
An eigenstrain that is not diagonal in the material frame implements the five device methods
directly and passes `validate_eigenstrain_type`.

## Verification

`libs/ticonstit/tests/unit/eig_strain/` covers:

- every device method against its NumPy twin, for isotropic and orthotropic contributions in
  four orientations;
- sums of increments reproducing the total, $F^* F^{*-1} = I$ and
  $\det F^* = e^{\operatorname{tr}(\alpha)\Delta T}$;
- the driver derivative against central differences;
- the deviatoric mode;
- bitwise identity of the zero bundle;
- non-coaxial contributions;
- the second-order agreement between the multiplicative and additive forms;
- the finite-strain pull-back: stress and tangent against central differences of the stored
  energy, and the Cauchy stress against the law's own (`test_eig_strain_finite_strain_pullback.py`).

`libs/ticonstit/tests/integration/eig_strain/` feeds the mechanical quantity to
`ElasticIsotropic`, `HyperElasticNeoHookean` and the `EVP_Uni` J2 update, isotropic and rotated
orthotropic. It checks zero stress under free expansion and the analytic stress under full
constraint: $\sigma = -E\alpha\Delta T$ for a clamped bar, $\sigma = -3K\alpha\Delta T\,I$ for a
fixed block, and the Neo-Hookean closed form at $F_\text{mech} = e^{-\alpha\Delta T} I$.
