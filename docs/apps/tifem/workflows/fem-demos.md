# FEM Demo Reference

This page is the reference for the featured FEM demos: an honest capability
map, then the continuum / FEM foundations and the constitutive / fracture /
thermal physics stated **once**, then each demo (10–23).

> **Flowtraces.** Per-demo call-trace pages are not part of the published
> documentation; `nw-flowtrace` (see its CLI page) produces a demo's call trace
> locally.

> **Demos retired from the current release.** Demos 03 and 13–18 are
> not validated for this release and `tools/run_all_demos.py` skips them; the
> reason for each is in `examples/retired_demos.toml` and in the demo's
> README. Their sections below describe the intended physics, not a validated
> result.

It is source-derived from the checked-in demo YAML, demo READMEs, the
`ticonstit` / `tifem` source, and the flowtrace artifacts regenerated on
2026-06-12. Source line numbers quoted from those traces may have moved since;
use current source symbols when following a call. It separates three things
that are easy to blur:

- **Configured path**: what the checked-in YAML selects.
- **Equations**: the continuum, constitutive, and phase-field equations
  exercised by that path.
- **Algorithm**: the solver/update sequence the TiFEM strategy runs.

> **Meshes are generated.** The repository ships no demo mesh for demos 00–05, 04b,
> 10–21 and `demo_RMT`; demos 22–24 keep their small hand-made meshes. Each demo's `run.py` builds its mesh on first use, and
> `python tools/gen_all_meshes.py` builds the set listed in `examples/meshes.json`
> (see the tools command reference). The mesh names below are the generated files.
> tifem reads a relative `mesh.file` against the working directory; each demo's
> `run.py` below resolves it against the demo folder first, so the commands work from
> the repository root. A relative `output.directory` resolves against the working
> directory, except in demos 25 and 26, which write under their own folder.

Several demos come in **small-strain / total-Lagrangian pairs**
(13↔16, 14↔17, 15↔18): the same case, swapping only the kinematics.

---

# Part 0 — Overview &amp; capabilities

Scope: this guide covers the three members that drive the FEM demos —
`libs/ticonstit` (constitutive), `libs/tisolvers` (solvers), and `apps/tifem`
(finite elements). `apps/tipf` (Alpha) and `apps/tifft`
(FFT-Galerkin) are deliberately out of scope.

!!! success "Scope &amp; honesty"
    Everything below is grounded in checked-in source. Where a capability is
    partial, experimental, or a documented generalization that is not yet in
    the shipped integrator, it is flagged as such — this is a capability map,
    not a sales sheet.

## What the framework actually does

| Area | Capabilities (source-grounded) | Module |
|---|---|---|
| Elasticity | linear isotropic; Neo-Hookean hyperelastic; anisotropic (experimental) | `ticonstit` |
| Plasticity | J2 power-law (2 variants); Johnson–Cook (rate + thermal); elasto-viscoplastic (EVP); closest-point return mapping with consistent tangent | `ticonstit` |
| Equation of state | Mie–Grüneisen volumetric EOS | `ticonstit` |
| Fracture | unified phase-field (AT1 / AT2 / cohesive PF-CZM); spall + ASB drivers; coupled spall+ASB; Zhang-spall normalization; FFT / Gaussian / voxel seeding | `ticonstit` |
| Thermal | Fourier conduction (T-dependent k); Stefan–Boltzmann radiation; Taylor–Quinney adiabatic heating; coupled thermo-mechanics | `ticonstit` / `tifem` |
| Linear solvers | CG / PCG, BiCGSTAB, GMRES, MINRES — all matrix-free; block-Jacobi &amp; additive-Schwarz preconditioners | `tisolvers` |
| Nonlinear / constrained | Newton–Krylov (mechanics); bound-constrained damage: FISTA, PDAS+CG, hybrid. The library's L-BFGS and Fletcher–Reeves NCG minimise an energy and are refused for tifem mechanics | `tisolvers` |
| FEM framework | quasi-static / implicit-dynamic (Newmark) / explicit-dynamic (central difference); small-strain &amp; total-Lagrangian; Dirichlet / traction / radiation BCs; VTU / VTI / PVD / NPZ output | `tifem` |

One `UnifiedSimManager` + one `config.yaml` exposes every row above; the demos
differ only in which rows they switch on. Element families: **HEX8, HEX20,
Tet4, Tet10**.

!!! warning "Known gaps (stated up front)"
    - **GTN porous damage** is shipped (integrator
      `FE_integrator_Disp_GTN.py`, demos 04 / 04b, regression tests). The
      Peirce–Needleman rate tangent (`update_flag: rate_tangent`) is admitted
      with `analysis_type: explicit_dynamic` only; quasi-static and
      implicit-dynamic runs are refused with it and use the implicit Aravas
      return map (`update_flag: implicit`). Under a Newton solve the rate
      tangent's plastic strain and void fraction do not converge with the load
      step. Demo 04b's recorded results predate this and must be regenerated.
    - **Updated-Lagrangian** is a placeholder; the shipped finite-strain path
      is total-Lagrangian.
    - **Contact is a frictionless rigid wall only.** A velocity Dirichlet BC
      with `after_ramp: contact` becomes a rigid wall at the end of its ramp
      (explicit dynamics only); there is no body-to-body contact. Other
      loading is via Dirichlet / traction / radiation BCs.
    - The **MCV hyperbolic heat equation** ships as the experimental
      `solver.thermal.type: implicit_mcv`; every thermal material needs
      `Thermal.tau_relaxation`, and all active domains must share one value
      (#1000). It runs thermal-only or with dynamics and is refused with
      quasi-static mechanics. The default conduction model is Fourier (parabolic).

## The demo matrix

| # | Case | Analysis | Kinematics | Damage | Damage solver |
|---:|---|---|---|---|---|
| **10** | power-law plasticity | quasi-static | TL | — | Newton–Krylov |
| **11** | EVP + thermo + radiation | implicit dyn. | TL | — | Newton–Krylov |
| **12** | Johnson–Cook + coupled PFF | explicit dyn. | TL | coupled (spall+ASB) | FISTA |
| **13** | power-law + volumetric PFF | quasi-static | **small-strain** | spall | FISTA |
| **16** | power-law + volumetric PFF | quasi-static | **TL** | spall | FISTA |
| **14** | JC + seeded penny crack | explicit dyn. | **small-strain** | spall (seeded) | history |
| **17** | JC + seeded penny crack | explicit dyn. | **TL** | spall (seeded) | history |
| **15** | two ring cracks, shear+tension | quasi-static | **small-strain** | spall (2 seeds) | history |
| **18** | two ring cracks, shear+tension | quasi-static | **TL** | spall (2 seeds) | history |
| **19** | tube with crack (Taylor) | explicit dyn. | TL | spall | FISTA |
| **20** | spall plate impact | explicit dyn. | TL | spall | **forward-Euler** |
| **21** | expanding shell, coupled | explicit dyn. | TL | coupled (spall+ASB) | **forward-Euler** |
| **22** | orthotropic ply orientation | quasi-static | TL | — | Newton–Krylov |
| **23** | oriented HGO hyperelastic | quasi-static | TL | — | Newton–Krylov |
| **25** | Zhang 2023 Fig. 6 plate-impact spall (Mie–Grüneisen) | explicit dyn. | TL | spall | **forward-Euler** |
| **26** | Zhang 2023 expanding shell, two-stage pressure (Mie–Grüneisen) | explicit dyn. | TL | coupled (spall+ASB) | **forward-Euler** |

---

# Part I — Continuum &amp; FEM foundations

## Kinematics in full &amp; mid-rotation objectivity

Small-strain demos (13, 14, 15) use the linearized strain on the current
configuration; the total-Lagrangian demos measure strain in the reference
configuration, objective under large rotation with no co-rotational frame on
the kinematics themselves:

$$
\mathbf{F}=\mathbf{I}+\partial\mathbf{u}/\partial\mathbf{X},\quad
J=\det\mathbf{F},\quad
\mathbf{C}=\mathbf{F}^{\top}\mathbf{F},\quad
\mathbf{b}=\mathbf{F}\mathbf{F}^{\top},
$$

$$
\mathbf{E}=\tfrac12(\mathbf{C}-\mathbf{I})
=\tfrac12\big(\nabla\mathbf{u}+\nabla\mathbf{u}^{\top}+\nabla\mathbf{u}^{\top}\nabla\mathbf{u}\big),
\qquad
\boldsymbol{\varepsilon}=\tfrac12(\nabla\mathbf{u}+\nabla\mathbf{u}^{\top}).
$$

The last quadratic term in $\mathbf{E}$ is the geometric nonlinearity.
`Element_class_TL.get_DefGrad` / `get_E` compute these (and flag $\det\mathbf{F}\le0$).

For rate-dependent constitutive updates the total-Lagrangian path is
integrated **objectively** with a Hughes–Winget mid-frame rotation (the
mid-rotation treatment of Wriggers and Hughes): the velocity gradient is
evaluated at the mid configuration, the stress and rate of deformation are
rotated into that frame, the constitutive law is integrated there, then the
result is rotated back and pulled back to the second Piola–Kirchhoff stress:

$$
\mathbf{F}=\mathbf{R}\mathbf{U},\quad \mathbf{L}=\nabla\mathbf{v},\quad
\mathbf{R}^{n+\frac12}=\Big(\mathbf{I}-\tfrac{\Delta t}{2}\mathbf{W}\Big)^{-1}
\Big(\mathbf{I}+\tfrac{\Delta t}{2}\mathbf{W}\Big),\quad \mathbf{W}=\operatorname{skew}\mathbf{L},
$$

$$
\boldsymbol{\sigma}^{n+1}=\mathbf{R}^{n+\frac12}\boldsymbol{\sigma}^{n+1}_{\text{mid}}\mathbf{R}^{n+\frac12\top},
\qquad
\mathbf{S}=J\,\mathbf{F}^{-1}\boldsymbol{\sigma}\,\mathbf{F}^{-\top}.
$$

`Kinematics.TLCorotated` implements the polar decomposition + Hughes–Winget
update and the pull-back.

## The two sources of nonlinearity

The discrete equilibrium problem is
$\mathbf{r}(\mathbf{u})=\mathbf{f}_{\text{int}}(\mathbf{u})-\mathbf{f}_{\text{ext}}=\mathbf{0}$.
Two independent mechanisms make $\mathbf{r}$ nonlinear in $\mathbf{u}$:

- **Geometric nonlinearity** (total-Lagrangian only): $\mathbf{F}=\mathbf{I}+\nabla\mathbf{u}$
  and $\mathbf{E}=\tfrac12(\mathbf{F}^{\top}\mathbf{F}-\mathbf{I})$ are nonlinear
  in $\mathbf{u}$; the strain–displacement operator gains a displacement-dependent
  part $\mathbf{B}_{NL}(\mathbf{u})$ (`get_BNL`), and the pull-back carries
  $\mathbf{F}^{-1}$.
- **Material nonlinearity**: the constitutive map
  $\boldsymbol{\sigma}(\boldsymbol{\varepsilon})$ is nonlinear once the yield
  surface is crossed — `Closest_Point_Projection` solves $f(\Delta p)=0$ for the
  plastic multiplier at each Gauss point.
- The small-strain path has **no** geometric nonlinearity
  ($\boldsymbol{\varepsilon}=\mathbf{B}\mathbf{u}$ is linear, stress is Cauchy);
  its only nonlinearity is material.

## Weak form, linearization &amp; the consistent tangent

The principle of virtual work in the reference configuration and its
directional (Gâteaux) derivative give the Newton system; the linearization
splits cleanly into a material and a geometric stiffness:

$$
\delta W=\int_{\Omega_0}\mathbf{S}:\delta\mathbf{E}\,dV-\delta W_{\text{ext}}=0,
$$

$$
\Delta(\delta W)=\int_{\Omega_0}\!\Big(\delta\mathbf{E}:\mathbb{C}:\Delta\mathbf{E}
+\mathbf{S}:\Delta(\delta\mathbf{E})\Big)dV
=\delta\mathbf{u}^{\top}\big(\mathbf{K}_{\text{mat}}+\mathbf{K}_{\text{geo}}\big)\Delta\mathbf{u},
$$

$$
\mathbf{K}\,\delta\mathbf{u}=-\mathbf{r}(\mathbf{u}),\qquad
\mathbb{C}=\partial\mathbf{S}/\partial\mathbf{E}.
$$

The consistent (algorithmic) tangent $\mathbb{C}$ is differentiated *through*
the return-map update, including the plastic-corrector shrink factor, then
rotated from the mid frame and pulled back to the material frame
(`get_Cep_cpp_alg` → `update_Cep_from_MID` → `push_spatial_c_to_material_C`).
It is what preserves Newton's quadratic convergence.

## The discretized form

Isoparametric interpolation $\mathbf{u}_h=\sum_a N_a\mathbf{u}_a$ turns the
weak form into Gauss-point sums, assembled per element on the reference
volume, with the Voigt metric $\mathbf{G}=\operatorname{diag}(1,1,1,2,2,2)$
keeping the shear slots work-conjugate under collapsed Voigt storage:

$$
\mathbf{f}_{\text{int}}=\sum_g(\mathbf{B}+\mathbf{B}_{NL})^{\top}(\mathbf{G}\,\mathbf{S}_v)\,w_g|\mathbf{J}_\xi|,
$$

$$
\mathbf{K}_{\text{mat}}=\sum_g(\mathbf{B}+\mathbf{B}_{NL})^{\top}(\mathbf{G}\,\mathbb{C})(\mathbf{B}+\mathbf{B}_{NL})\,w_g|\mathbf{J}_\xi|,
$$

$$
\mathbf{K}_{\text{geo}}=\sum_g\mathbf{G}_\nabla^{\top}\,\hat{\mathbf{S}}\,\mathbf{G}_\nabla\,w_g|\mathbf{J}_\xi|,
\qquad \hat{\mathbf{S}}=\operatorname{blkdiag}(\mathbf{S},\mathbf{S},\mathbf{S}).
$$

`_tl_internal_force` / `_tl_material_tangent` / `_tl_geometric_tangent`
assemble these; `_tl_total_tangent` forms $\mathbf{K}=\mathbf{K}_{\text{mat}}+\mathbf{K}_{\text{geo}}$
and compiles the geometric term away entirely when `geometric_stiffness: false`.
The small-strain path uses only the linear $\mathbf{B}$ and never assembles
$\mathbf{K}_{\text{geo}}$.

### Linearising the corotational (Hughes–Winget) residual

The corotational plastic route (`FE_integrator_Disp_Plastic`) does not
differentiate a hyperelastic $\mathbf{S}(\mathbf{E})$: its residual carries a
Cauchy stress integrated in the mid frame and pulled back with the end
$\mathbf{F}$. With $\mathbf{u}_n$ fixed, $\Delta\mathbf{H}=\mathbf{F}-\mathbf{F}_n$
and $\mathbf{F}_m=\mathbf{F}_n+\tfrac12\Delta\mathbf{H}$,

$$
\Delta\boldsymbol{\varepsilon}=\operatorname{sym}\big(\Delta\mathbf{H}\,\mathbf{F}_m^{-1}\big),\quad
\boldsymbol{\sigma}=\mathbf{R}_{\frac12}\,\mathrm{CPP}\big(\boldsymbol{\sigma}_n,\Delta\boldsymbol{\varepsilon}\big)\,\mathbf{R}_{\frac12}^{\top},\quad
\mathbf{S}=J\,\mathbf{F}^{-1}\boldsymbol{\sigma}\,\mathbf{F}^{-\top},
$$

(mid-frame rotations of $\boldsymbol{\sigma}_n$ and $\Delta\boldsymbol{\varepsilon}$ omitted).
Its exact variation along $\delta\mathbf{F}$, with $\mathbf{l}=\delta\mathbf{F}\,\mathbf{F}^{-1}$, is

$$
\delta\mathbf{S}=J\,\mathbf{F}^{-1}\big[\,\delta\boldsymbol{\sigma}
+\boldsymbol{\sigma}\operatorname{tr}\mathbf{l}-\mathbf{l}\,\boldsymbol{\sigma}-\boldsymbol{\sigma}\,\mathbf{l}^{\top}\big]\mathbf{F}^{-\top},
\qquad \delta\mathbf{P}=\delta\mathbf{F}\,\mathbf{S}+\mathbf{F}\,\delta\mathbf{S}.
$$

$\mathbf{K}_{\text{mat}}$ carries $\delta\boldsymbol{\sigma}=\mathbf{c}:\operatorname{sym}\mathbf{l}$ and
$\mathbf{K}_{\text{geo}}$ carries $\delta\mathbf{F}\,\mathbf{S}$. What remains splits into three terms:

1. **Midpoint kinematics.** Exactly,
   $\delta(\Delta\mathbf{H}\mathbf{F}_m^{-1})=\mathbf{F}_n\mathbf{F}_m^{-1}\,\delta\mathbf{F}\,\mathbf{F}_m^{-1}$,
   whereas $\mathbf{K}_{\text{mat}}$ uses $\delta\mathbf{F}\,\mathbf{F}^{-1}$. To first order in the step the
   two differ by the commutator $\tfrac12[\mathbf{g},\mathbf{a}]$ with
   $\mathbf{g}=\delta\mathbf{F}\mathbf{F}_n^{-1}$ and $\mathbf{a}=\Delta\mathbf{H}\mathbf{F}_n^{-1}$. Its symmetric part
   vanishes when $\mathbf{g}$ and $\mathbf{a}$ are both symmetric, so the
   $(\mathbf{I}+\mathbf{H}/2)^{-1}$ factor adds no first-order term on a stretch. On the uniaxial probe
   $\mathbf{H}=\varepsilon\,\mathbf{e}_z\otimes\mathbf{e}_z$ the two rates are
   $\varepsilon/(1+\varepsilon/2)^2$ and $\varepsilon/(1+\varepsilon)$, equal to $O(\varepsilon^2)$.
   The midpoint strain $\varepsilon/(1+\varepsilon/2)$ is what the residual integrates, but its
   derivative is not what the tangent misses. The commutator is non-zero only when the step or the
   variation carries spin, so it belongs with item 2.
2. **Spin.** The variation of $\mathbf{R}_{\frac12}$ (#333) and the skew part
   $\boldsymbol{\Omega}=\operatorname{skew}(\mathbf{F}^{\top}\delta\mathbf{F})$ of the bracket above cancel
   for a superposed rigid rotation. They have to be added together. Neither is assembled.
3. **Pull-back at fixed $\boldsymbol{\sigma}$** (stretch part). This is the missing first-order term:
   $$
   \delta\mathbf{S}_\sigma=\mathbf{S}\,(\mathbf{C}^{-1}\!:\delta\mathbf{E})
   -\mathbf{C}^{-1}\delta\mathbf{E}\,\mathbf{S}-\mathbf{S}\,\delta\mathbf{E}\,\mathbf{C}^{-1}.
   $$
   It scales with $|\boldsymbol{\sigma}|$, so its size relative to $\mathbf{c}:\delta\boldsymbol{\varepsilon}$ is
   $O(\varepsilon)$. On the uniaxial probe (isotropic elastic, zero archive) the bracket gives
   $\sigma_{xx}\varepsilon$ laterally and $-\sigma_{zz}\varepsilon$ axially once
   $\mathbf{K}_{\text{geo}}$ is included. That is a relative gap of $1.0\,\varepsilon$ in the nodal
   forces. Without $\mathbf{K}_{\text{geo}}$ only the lateral term is left, $0.5\,\varepsilon$; this is
   the number #929 measured, because that probe assembled $\mathbf{K}$ before the residual and so read a
   zero $\mathbf{S}$.

`TLCorotated.pullback_stress_modulus` adds item 3 to the material modulus
$\mathbb{C}$, so it costs no extra accumulation kernel. It is compiled in under
`geometric_stiffness: true`, together with $\mathbf{K}_{\text{geo}}$: the two are the
initial-stress pair, and either one alone is no closer to the residual (on the probe, item 3
without $\mathbf{K}_{\text{geo}}$ gives $0.87\,\varepsilon$ instead of $0.5\,\varepsilon$). The implicit
phase-field plastic route adds the symmetric part of the same modulus, built from its degraded
$\mathbf{S}$. It reads $\mathbf{S}$ from the
last residual, as $\mathbf{K}_{\text{geo}}$ does. Every tangent consumer therefore evaluates the
residual at the assembly displacement first: Newton–Krylov before it rebuilds the tangent, the
quasi-static load predictor at $\mathbf{u}_n$, and the quasi-static thermo-mechanical stagger
at its iterate.

The $-\mathbf{C}^{-1}\delta\mathbf{E}\,\mathbf{S}-\mathbf{S}\,\delta\mathbf{E}\,\mathbf{C}^{-1}$ part is
major-symmetric. $\mathbf{S}\otimes\mathbf{C}^{-1}$ is not, because a hypoelastic Cauchy update is not
the gradient of a potential. To support symmetric Krylov solvers, the default
assembles the symmetric part $\tfrac12(\mathbf{S}\otimes\mathbf{C}^{-1}+\mathbf{C}^{-1}\otimes\mathbf{S})$.
That leaves part of the gap. The config key `physics.mechanics.tl_tangent: exact` assembles the
unsymmetric stretch pull-back term. On this corotational route, `exact` still omits the
Hughes–Winget rotation derivative and the full midpoint-kinematic derivative; it is not
the Jacobian of the complete discrete stress update. The operator factory sets the pre-JIT flag
`MechanicalIntegrator._tl_tangent_symmetric = False` from it. The schema then requires a
nonsymmetric Krylov solver (`solver.mechanical.linear_solver: gmres`, `gmres_fused`, `fgmres` or
`bicgstab`); see `MechanicsConfig.tl_tangent` in the config notes of `docs/apps/tifem/document.md`.
`physics.mechanics.tl_tangent: consistent` assembles the Jacobian of the complete discrete
update instead. With $\mathbf{F}_m=\tfrac12(\mathbf{F}_n+\mathbf{F})$,
$\mathbf{H}=(\mathbf{F}-\mathbf{F}_n)\mathbf{F}_m^{-1}$, $\mathbf{E}=\operatorname{sym}\mathbf{H}$,
$\boldsymbol\Omega=\operatorname{skew}\mathbf{H}$ and the half-step rotation
$\mathbf{R}=\mathbf{A}^{-1}(\mathbf{I}+\boldsymbol\Omega/4)$, $\mathbf{A}=\mathbf{I}-\boldsymbol\Omega/4$,
the residual evaluates
$\hat{\boldsymbol\sigma}=\mathcal{U}(\mathbf{R}\boldsymbol\sigma_n\mathbf{R}^T,\ \mathbf{E}-\mathbf{R}\mathbf{X}\mathbf{R}^T)$
($\mathbf{E}$ is the midpoint increment, not rotated; $\mathbf{X}$ is the thermal eigenstrain
increment in the committed material frame, zero without `eigenstrains`),
$\boldsymbol\sigma=\mathbf{R}\hat{\boldsymbol\sigma}\mathbf{R}^T$ and
$\mathbf{P}=J\boldsymbol\sigma\mathbf{F}^{-T}$, and for a variation $\delta\mathbf{F}$ at fixed accepted state

$$
\begin{aligned}
\delta\mathbf{H} &= (\mathbf{I}-\tfrac12\mathbf{H})\,\delta\mathbf{F}\,\mathbf{F}_m^{-1}, \qquad
\delta\mathbf{R} = \mathbf{A}^{-1}\,\tfrac14\operatorname{skew}(\delta\mathbf{H})\,(\mathbf{I}+\mathbf{R}),\qquad
\mathbf{w} = \delta\mathbf{R}\,\mathbf{R}^T,\\
\delta\hat{\boldsymbol\sigma} &= \mathcal{U}_\sigma : [\mathbf{w},\,\mathbf{R}\boldsymbol\sigma_n\mathbf{R}^T]
 + \mathcal{U}_\varepsilon : \big(\operatorname{sym}\delta\mathbf{H} - [\mathbf{w},\,\mathbf{R}\mathbf{X}\mathbf{R}^T]\big),\\
\delta\boldsymbol\sigma &= [\mathbf{w},\,\boldsymbol\sigma] + \mathbf{R}\,\delta\hat{\boldsymbol\sigma}\,\mathbf{R}^T,\\
\delta\mathbf{P} &= J\,[\delta\boldsymbol\sigma + \operatorname{tr}(\mathbf{F}^{-1}\delta\mathbf{F})\,\boldsymbol\sigma]\,\mathbf{F}^{-T}
 - \mathbf{P}\,\delta\mathbf{F}^T\mathbf{F}^{-T}.
\end{aligned}
$$

$\mathcal{U}_\sigma$ and $\mathcal{U}_\varepsilon$ are the Jacobians of the closest-point update in its carried
stress and strain increment (`ticonstit` `cpp_update_jacobians`: the accepted branch, the
return map's own hardening slope, the incoming temperature), and
$[\mathbf{a},\mathbf{b}]=\mathbf{a}\mathbf{b}-\mathbf{b}\mathbf{a}$. The rotation terms act on the
finite $\boldsymbol\sigma_n$, $\boldsymbol\sigma$ and eigenstrain increment of the step, so they do not vanish at a
converged iterate; the last one is zero for an isotropic expansion. $\delta\mathbf{P}$ holds the initial-stress stiffness; the tangent is
$\nabla N^T(\partial\mathbf{P}/\partial\mathbf{F})\nabla N$ with nothing added, built from the archived state
without reading the last residual's stress, at 81 stored values per Gauss point.

Measured against central differences of the assembled internal force (2x2x2 HEX8, rotated
and prestressed accepted state, plastic step with a 0.1 rad rotation, f64): `symmetric` stays at 4e-3 to 6e-3 for every perturbation size (`exact` above 1e-3);
`consistent` falls as $h^2$ to 1e-10 with
the local return converged to 1e-13, and to 1e-9 – 1e-6 at the default local tolerance of
1e-6, which is the residual the return map stops at. The assembly uses only the element's
shape-function gradients and Gauss rule, so it carries over to the tetrahedra: on a cube cell
cut into six Tet4 or Tet10 elements, with plastic steps at 0.1 and 0.5 rad of spin, the
plateau is 4e-11 to 8e-10 (Tet4) and 8e-11 to 7e-10 (Tet10), with the same $h^2$ descent. The tangent is unsymmetric and can be indefinite; it is not made CG-safe.

Newton on a clamped 3x3x3 HEX8 cube sheared by 12 % and stretched by 3.6 % in three
quasi-static steps (maximum PEEQ 0.093), same GMRES and diagonal preconditioner for all:

| `tl_tangent` | Newton iterations per step | Krylov iterations per step | residual after each iteration, step 1 [N] |
|---|---|---|---|
| `consistent` | 4 / 3 / 3 | 297 / 289 / 331 | $2.3\cdot10^{3},\ 8.0,\ 1.2\cdot10^{-4},\ 2.9\cdot10^{-10}$ (quadratic) |
| `exact` | 5 / 4 / 4 | 487 / 486 / 512 | $2.3\cdot10^{3},\ 8.6,\ 6.4\cdot10^{-3},\ 9.4\cdot10^{-6},\ 1.6\cdot10^{-8}$ (linear, factor about $10^{-3}$) |
| `symmetric` | 5 / 5 / 5 | 470 / 568 / 605 | $2.4\cdot10^{3},\ 32,\ 8.7\cdot10^{-2},\ 1.0\cdot10^{-3},\ 4.2\cdot10^{-6}$ (linear, factor about $10^{-2}$) |

The error of the older tangents is of order $\sigma/2\mu$ plus the strain increment of the
step and the square of its spin (an orthotropic thermal eigenstrain increment adds its own
size), so their linear convergence is already fast: a factor $10^{-3}$ to $10^{-2}$ per
iteration here. `consistent` saves about one Newton iteration in five and a third of the
Krylov iterations on this problem, and converges quadratically, which matters when the
tolerance is tight; it does not rescue a step that fails for another reason (an inconsistent
dynamic start, a load step too large for the return map).

The implicit phase-field plastic route (`disp_pf`, staggered phase field) uses the same chain at
fixed phase field. The law carries the effective stress $\bar{\boldsymbol\sigma}$ and the force uses
the degraded one, $\boldsymbol\sigma = w_s\,\bar{\mathbf{s}} + c\,\bar h\,\mathbf{I}$ with
$c = w_t[\bar h\ge 0] + [\bar h<0]$, where $\bar{\mathbf{s}}$ and $\bar h$ are the deviator and
mean of the returned effective stress, $w_s$ is the (closure-adjusted) deviatoric weight and $w_t$
the tension weight. With $\mathcal{J}=\partial\bar{\boldsymbol\sigma}/\partial\mathrm{Tr}$ the
undamaged Jacobian, the Jacobians of $\boldsymbol\sigma$ are
$\mathcal{U}_\sigma=(w_s\mathbb{P}_\text{dev}+c\,\mathbb{P}_\text{vol})\mathcal{J}+\tfrac13 w_s'\,\bar{\mathbf{s}}\otimes\mathbf{1}$
and $\mathcal{U}_\varepsilon=\mathcal{U}_\sigma:\mathbb{C}$, with $w_s'$ the registered slope of the
deviatoric spall closure (zero for the shipped, piecewise constant closures; a closure without a
slope is refused). The carried effective stress is rotated into $\mathbf{R}\bar{\boldsymbol\sigma}_n\mathbf{R}^T$
and the degraded end stress is rotated out; the Heaviside switches give the Jacobian of the branch
taken. This is the Jacobian of the mechanical residual at fixed $\phi$, not the derivative with
respect to $\phi$, and eigenstrains are not wired on this route. Library Jacobians match central
differences of `Closest_Point_Projection_eff` to 2.4e-10 (carried stress) and 1.2e-10 (strain
increment); the assembled tangent matches central differences of the force at a fixed non-uniform nodal
phase field to 1.8e-10 to 6.9e-10 (HEX8 and HEX20, each coupling, tension and compression), where
the default tangent of that integrator stops at 5.8e-3. On a sheared 3x3x3 cube with a
heterogeneous phase field (0.1 to 0.5) the residual norms of the first step are
$1.5\cdot10^{3},\ 4.1,\ 2.2\cdot10^{-4},\ 3.5\cdot10^{-10}$; the default tangent needs 5 or 6
iterations per solve at a contraction of about 0.01.

The implicit classical GTN route (`damage.model: gtn`, implicit return map) uses the same chain
with the Jacobians of the porous return. The return solves
$R_1=\Delta E_p\,\partial_q\Phi-\Delta E_q\,\partial_p\Phi=0$, $R_2=\Phi=0$ for the volumetric
and deviatoric plastic increments, with $p=p_{tr}-K\Delta E_p$, $q=q_{tr}-3\mu\Delta E_q$, the
matrix flow stress at the matrix strain and rate of the end of the step, and the porosity
$f=f_n+(1-f_n)\Delta E_p+A\,\Delta\varepsilon_M+B(u)\max(u-\chi,0)$ (growth, strain nucleation,
stress nucleation). The stress $\boldsymbol\sigma=(q/q_{tr})\,\mathbf{S}_{tr}+p\,\mathbf{I}$
is differentiated by the implicit-function theorem on the converged system, at fixed
start-of-step porosity, matrix strain, temperature and nucleation maximum; the equation that
fixes the matrix strain increment, and with it the flow stress, is part of that system. The
carried stress acts through the trial stress and, with stress nucleation, through its mean in
the nucleation threshold, so the law returns both Jacobians itself
(`GTN_Uni.constitutive_model.implicit_update_jacobians`). Elastic points return the
trial stress and are differentiated as such. A coalesced point flows on the surface of its limit
porosity at the strength it has at the start of the step (`GTN.coalescence_drop_strain`) and is
differentiated on that surface; the assembled tangent adds $10^{-6}$ of the elastic stiffness
there. The derivative is exact up to the residual the
local return stops at: with the default local tolerance ($10^{-6}$ on the yield function) the
assembled tangent matches central differences to about $5\cdot10^{-7}$, with the return
converged to round-off to $6\cdot10^{-10}$. The tolerance is set per material by
`GTN.local_tol_res` (residual and yield function) and `GTN.local_tol_inc` (Newton increment);
the tests use $10^{-13}$ and $10^{-16}$. Library Jacobians match central
differences of `Stress_Update` to 5.1e-10 (carried stress) and 6.1e-10 (strain increment) over
porosities from dilute to the coalescence band, tension and compression, rate-dependent
matrix, stress nucleation and phase-field degradation; the assembled tangent matches central
differences of the force to 5.2e-11 to 8.4e-10 (HEX8 and HEX20, non-uniform porosity), where
the default tangent of that integrator stops at 8.6e-3 to 1.9e-2. On a sheared 3x3x3 cube with
a non-uniform porosity (0.01 to 0.06) the residual norms of the first step are
$3.9\cdot10^{4},\ 1.0\cdot10^{4},\ 3.8\cdot10^{2},\ 4.4,\ 9.9\cdot10^{-4},\ 9.7\cdot10^{-11}$;
the default tangent needs 11 to 17 iterations per solve at a contraction of 0.1 to 0.4.

Measured on the single-HEX8 probe
(`test_plasticity_consistency.py`), as $|\mathrm{d}\mathbf{r}/\mathrm{d}h-\mathbf{K}\mathbf{U}|/|\mathbf{K}\mathbf{U}|$:

| base state (uniaxial $\varepsilon_z$) | before, $\mathbf{K}$ before residual | before, Newton order | symmetric (default) | exact |
|---|---|---|---|---|
| elastic, $10^{-5}$ to $10^{-3}$ | $0.500\,\varepsilon$ | $1.00\,\varepsilon$ | $0.362\,\varepsilon$ | $0.25\,\varepsilon^2$ |
| $1.5\times$ yield | $0.574\,\varepsilon$ | $1.07\,\varepsilon$ | $0.357\,\varepsilon$ | $5\times10^{-4}\,\varepsilon$ |
| $3\times$ yield | $0.680\,\varepsilon$ | $1.02\,\varepsilon$ | $0.203\,\varepsilon$ | $9\times10^{-4}\,\varepsilon$ |

(PowerLawSimp; PowerLawModel agrees to 0.01.) The yielded rows also improve with the exact
stretch term. These probes support the algorithmic return-map tangent (`get_Cep_cpp_alg`)
on the sampled loading paths; they do not establish a consistent full corotational Jacobian. The larger yielded gaps before the fix came from this same
pull-back term, which is bigger relative to the softer plastic response.

## Algorithms 1–5 — assembly, Newton–Krylov, CG, return map, explicit step

```text
Algorithm 1 — element internal force & tangent (per element e)
  f_e <- 0, K_e <- 0
  for each Gauss point g:
      B, B_NL, w_g, |J| <- shape derivatives at xi_g
      sigma, C <- ConstitutiveUpdate(B u_e)        # return map (Alg. 4)
      f_e += (B + B_NL)^T G S_v        w_g |J|
      K_e += (B + B_NL)^T (G C)(B + B_NL) w_g |J| + K_geo
  scatter f_e -> f_int                              # matrix-free: K kept per element
```

```text
Algorithm 2 — Newton-Krylov load step (quasi-static)
  u <- u_prev
  repeat
      r <- f_int(u) - f_ext                         # assemble residual (Alg. 1)
      if ||r|| <= r_tol ||r_0|| + a_tol:  break
      solve K du = -r                               # inner PCG, matrix-free (Alg. 3)
      alpha <- Armijo line search (c1 = 1e-4, rho = 0.5);  u <- u + alpha du
```

```text
Algorithm 3 — preconditioned CG (solve K x = b, K·v matrix-free)
  r <- b - K x;  z <- M^-1 r;  p <- z
  repeat
      q <- K . p                                    # Taichi kernel, K never assembled
      alpha <- (r^T z)/(p^T q);  x += alpha p;  r -= alpha q
      if ||r|| <= tol:  break;  update beta, p
```

```text
Algorithm 4 — closest-point projection (J2 / Johnson-Cook return map)
  sigma_tr <- sigma_n + C : d_eps;  s <- dev sigma_tr
  f <- ||s|| - sqrt(2/3) sigma_y(p_n);  if f <= 0:  elastic, return
  dp <- 0
  repeat  (local Newton)
      R  <- ||s|| - 2 mu dp - sqrt(2/3) sigma_y(p_n + dp, dp_rate, T)
      dp <- dp + R / (2 mu + sqrt(2/3) sigma_y')
  sigma <- sigma_tr - 2 mu dp s/||s||;  p <- p_n + dp
```

```text
Algorithm 5 — explicit central-difference step (lumped mass)
  v^{n+1/2} <- v^{n-1/2} + dt a^n
  u^{n+1}   <- u^n + dt v^{n+1/2}     ; apply velocity BCs
  sigma     <- ConstitutiveUpdate (mid-frame, Alg. 4); f_int <- assemble
  a^{n+1}   <- M^-1 (f_ext - f_int)                # M lumped — no linear solve
  dt <= cfl * h_min / c,  c = sqrt((K + 4/3 mu)/rho)
  # rho comes from MaterialConfig.Physical.rho (tifem); Elastic.rho is a mirror
```

---

# Part II — Constitutive, fracture &amp; thermal physics

## Plasticity, hardening &amp; adiabatic heating

The shifted power law keeps $dR/dp$ finite at $p=0$; Johnson–Cook multiplies
strain hardening by rate sensitivity and thermal softening:

$$
R(p)=\sigma_0+K\big[(p+p_0)^n-p_0^n\big]\quad(\text{power-law J2}),
$$

$$
\sigma_y=\big(A+B\,p^{\,n}\big)\big(1+C\ln(1+\dot p^{*})\big)\big(1-\theta^{\,m}\big),
\qquad \dot p^{*}=\dot p/\dot\varepsilon_0,
\qquad \theta=\frac{T-T_{\text{ref}}}{T_{\text{melt}}-T_{\text{ref}}}\quad(\text{Johnson-Cook}),
$$

$$
T\mathrel{+}=\chi\,\frac{\Delta W_p}{\rho\,C_p},\quad \chi=0.9\qquad(\text{Taylor-Quinney, locally adiabatic}).
$$

In **tifem** YAML the material properties $\rho$, $C_p$, and $\chi$ are owned
by the optional `Physical: {rho, cp, taylor_quinney}` block on each material
card. Legacy `Elastic.rho` / `Thermal.specific_heat` / `Thermal.QT_factor`
remain accepted as write-only mirrors (back-filled into `Physical` at load).
Demo 12 is the adiabatic canary: `physics.thermal` is off, yet `Physical.cp`
(or a `Thermal.specific_heat` mirror) is still required so plastic work does
not divide by zero. This syntax is **tifem-only** — do not copy a `Physical:`
block into `examples/fft/**` or `examples/pf/**` (those apps forbid the key).

On the explicit finite-strain path these are integrated objectively in the
Hughes–Winget mid frame; the quasi-static path additionally returns the
consistent tangent $\mathbb{C}_{ep}$.

## Mie–Grüneisen equation of state

The Zhang demos (25, 26) take the pressure from a volumetric EOS (Zhang 2023
eqs. 29–30), with the reference bulk tangent feeding the Zhang phase-field
normalizer:

$$
p=\rho_0 C_0^2\,\mu\,\beta(\mu)+(\Gamma_0+a\,\mu)\,E+p_{\text{shift}},\quad
\beta=\frac{1+(1-\Gamma_0/2)\mu-(a/2)\mu^2}{\left[1-(S_1-1)\mu\right]^2}\ (\mu>0),\ 1\ (\mu\le0),
\qquad K_{\text{vol}}^{\text{EOS}}=\rho_0 C_0^2,
$$

with $\mu=\rho/\rho_0-1=1/J-1$ and $E$ the internal energy per reference volume
(the dissipated plastic work the degraded deviator does,
$\chi\int J\,\omega_s\,\sigma_{y,\text{eff}}\,d\bar\varepsilon^p$; the shear drive keeps the
undegraded work $\int J\,\sigma_{y,\text{eff}}\,d\bar\varepsilon^p$ as its own history).
On the explicit phase-field route the return map (ticonstit `CPP_EOS_eff`)
returns $\sigma=\omega_s s-[\omega_t H(-p)+H(p)]\,p\,I$ (eqs. 31–32): the
tensile pressure is degraded by the spall factor, the compressive one is not.
Other routes ignore an EOS block (with a warning) and use the elastic bulk
modulus; demos 20 and 21 run without an EOS.

## One phase-field equation — AT1, AT2 &amp; PF-CZM as special cases

The fracture model is a **single** unified variational phase field
(`UniPF_Frac`). AT1, AT2, and the cohesive PF-CZM are **not** separate code
paths — they are parameter choices of the same geometric function $\alpha(d)$
and degradation $\omega(d)$, normalized into the same kernel *before* any
element loop runs:

$$
\gamma(d,\nabla d)=\frac{G_c}{c_\alpha}\Big(\frac{\alpha(d)}{\ell}+\ell\,|\nabla d|^2\Big),
\qquad c_\alpha=4\!\int_0^1\!\sqrt{\alpha(\beta)}\,d\beta,
$$

$$
\alpha(d)=\xi\,d+(1-\xi)\,d^2,\qquad
\omega(d)=\frac{(1-d)^m}{(1-d)^m+a_1 d\,(1+a_2 d+a_3 d^2)},\qquad
g(d)=\kappa+(1-\kappa)\,\omega(d),
$$

$$
R^d_i=\int_\Omega\Big[(a_0+s_0)N_i+k_0\nabla d\cdot\nabla N_i\Big]dV,\quad
a_0=\frac{G_c}{c_\alpha\ell}\alpha'(d),\;\;k_0=\frac{2G_c\ell}{c_\alpha},\;\;s_0=\omega'(d)H.
$$

Choosing $\alpha(d)$ — i.e. choosing $\xi$ — selects the model. The Zhang spall
row is verified from `normalize_pf_params._normalize_zhang_spall`; AT1 / AT2
follow directly from the definition of $\alpha$:

| Model | $\alpha(d)$ | $\xi$ | $m$ | $a_1$ | $a_2$ | $c_\alpha$ | Character |
|---|---|---|---|---|---|---|---|
| **AT2** | $d^2$ | $0$ | $2$ | $2$ | $-0.5$ | $2$ | no elastic stage; damage from first load |
| **AT1** | $d$ | $1$ | $2$ | $2$ | $-0.5$ | $8/3$ | linear dissipation; elastic threshold before damage |
| **PF-CZM** (Zhang) | $2d-d^2$ | $2$ | $2.5$ | $a_t$ | $0.1748$ | $\pi$ | cohesive: bounded peak stress, length-insensitive |

The same `alpha` / `omega` code evaluates all three; only $(\xi,m,a_1,a_2,a_3,c_\alpha)$
change. The cohesive calibration maps user $\{G_f,f_t,b,K_{\text{vol}}\}$ to the
canonical set:

$$
\ell_{ch}=K_{\text{vol}}\frac{G_f}{f_t^2},\qquad a_t=\frac{4\,\ell_{ch}}{\pi\,b}.
$$

!!! warning "A note on the ξ convention"
    In this `ticonstit` kernel $\alpha(d)=\xi d+(1-\xi)d^2$, so $\xi=0$ is AT2
    and $\xi=1$ is AT1 — read straight off $\alpha$. `ticonstit`, `tifem` and
    `tifft` share this convention: $\xi=0$ is AT2, $\xi=1$ is AT1 and $\xi=2$ is
    PF-CZM. With $m=2$, the AT1 and AT2 rows above use $a_1=2$, $a_2=-0.5$,
    $a_3=0$, which is the quadratic degradation $\omega=(1-d)^2$.

## Drivers, coupling &amp; the three damage solvers

The driving energy $H$ is the irreversible history. Spall is the tensile
volumetric energy; ASB (adiabatic shear band) is the deviatoric energy.
Coupled demos carry both and combine the damage:

$$
\mathcal{H}_{\text{spall}}=\max\!\big(\tfrac12 K\langle\operatorname{tr}\boldsymbol{\varepsilon}\rangle_+^2,\mathcal{H}_{\text{old}}\big),
\qquad
\mathcal{H}_{\text{ASB}}=\max\!\big(\tfrac{\boldsymbol{\sigma}'\!:\boldsymbol{\sigma}'}{4\mu},\mathcal{H}_{\text{old}}\big),
$$

$$
d=1-(1-d_t)(1-d_s)\;(\texttt{pf\_coupling=coupled}),\qquad d^{n+1}=\min(\max(d^{n+1},d^n),1).
$$

The phase field is advanced one of three ways — a single config key picks
which:

$$
\textbf{history:}\;\mathbf{K}_\phi\,\delta\boldsymbol{\phi}=-\mathbf{R}\;(\text{one linear solve, }H\text{ frozen}),
$$

$$
\textbf{damage\_solver:}\;\min_{0\le d\le1}\Pi(d)\;\text{via FISTA (box-constrained, monotone)},
$$

$$
\textbf{explicit:}\;\phi^{n+1}=\phi^{n}-\Delta t\,\frac{R}{M_\phi},\quad M_\phi=\!\int\!\eta\,N\,d\Omega.
$$

`history` keeps the history drive $\mathcal{H}$. With `phi_solver.type: cg` it takes
the unconstrained linear increment (`_pf_helper._linear_history_pf_solve`), cheapest but
only sound for AT2 ($\xi=0$, convex, $d<1$ for finite $\mathcal{H}$): the strategy then
enforces only $d\ge d^n$, so an AT1 increment below threshold is unbounded below and a
PF-CZM increment (non-convex, $\alpha''<0$, indefinite $\mathbf{K}_\phi$) is unbounded
above. `SimConfig` warns for that combination. With a box type (`fista`, `pdas_cg`,
`pdas_vi`, `hybrid`) the same increment is solved by the tisolvers box solver on
$[d^n,1]$ (`solve_phase_field`'s constrained path), still with the history drive; the
seeded demos 14, 15, 17, 18 and the demo-12 refined seeded variants use `fista`.
`damage_solver` (`tisolvers/damage/fista.py`) uses the instantaneous drive with the same
box and is the route of demo 19; `explicit` forward-Euler (demos 20, 21) needs a viscous
regularizer $\eta$ and a CFL-style damage step.

`phi_solver.rtol` / `maxiter` reach the solve (FISTA `rtol` / `max_iter` above its 1e-6
absolute floor; the inner Krylov tolerance and budget of PDAS-CG, PDAS-VI and hybrid; the CG
of the linear history increment). A box solve that does not converge is retried once from the
iterate it started from, with twice the budget (and, for FISTA, a fresh 50-iteration
Lipschitz estimate), and stops the run with `PhaseFieldSolveError` if the retry fails too.
When `max_stagger` iterations leave the stagger residual `max|phi_k - phi_(k-1)|` above
`stagger_tol`, `solver.damage.on_stagger_failure` decides: `accept_best` (default) keeps the
iterate with the smallest residual (explicit dynamics re-runs its mechanical pass;
quasi-static keeps the last iterate), `accept_last` the last one, `raise` stops the run; every
unconverged step is logged with its residuals, explicit runs write the accepted one to the
`stagger_residual` column of `step_diagnostics.csv` and count the failures at the end. A kept
step is committed like a converged one: the phase-field lower bound, the crack-driving history
and the plastic state advance to it, so damage does not decrease on the next step. It is still
reported as not converged. Quasi-static keeps a step only when its mechanical solves
converged. With `max_stagger: 1` the single pass is kept and committed whatever the policy, on
both routes.

```text
Algorithm 6 — FISTA box-constrained damage (min Π(d), 0 ≤ d ≤ 1)
  d^0 <- d_n;  y <- d^0;  t <- 1
  for k = 1, 2, ...
      d^k <- clip( y - (1/L) grad Pi(y), 0, 1 )       # projected gradient
      t'  <- (1 + sqrt(1 + 4 t^2)) / 2
      y   <- d^k + (t - 1)/t' (d^k - d^{k-1});  t <- t'
      if ||d^k - d^{k-1}|| <= tol:  break
  d <- max(d^k, d_n)                                   # irreversibility
```

```text
Algorithm 7 — explicit forward-Euler phase field (per driver)
  R <- PF_R()                                          # residual into Force_phi
  for each node n:
      phi_n <- phi_n - dt R_n / M_phi_n                # M_phi = integral(eta N) lumped
      phi_n <- min(max(phi_n, phi_n_old), 1)           # irreversible, clamped
```

Pre-existing flaws enter through `initial_damage`: an analytic disc / curved
band, or an axis-aligned sphere / ellipsoid / superellipsoid pore, is relaxed
to a near-equilibrium profile of the material's own PF family (AT1, AT2 or PF-CZM;
FFT or Gaussian) and seeded
into $\phi$, $\phi_0$ **and** the Gauss-point history, so it does not heal once
the solver starts. A list of seeds is combined by voxel-wise maximum.

## Heat transfer — conduction, radiation &amp; the hyperbolic (MCV) generalization

Demos 05 (quench block) and 11 solve a genuine heat equation rather
than the locally-adiabatic shortcut. The shipped conduction model is **Fourier
(parabolic)** with a temperature-dependent conductivity, a plastic-work source,
and a Stefan–Boltzmann radiation sink:

$$
\rho C_p\,\dot T=\nabla\!\cdot(k\nabla T)+\chi\,\boldsymbol{\sigma}\!:\!\dot{\boldsymbol{\varepsilon}}^p
-\varepsilon_r\sigma_{SB}\big(T^4-T_\infty^4\big)\qquad(\text{Fourier — implemented}).
$$

How the plastic-work source reaches the nodes: the plastic integrators (`Disp_Plastic`,
`Disp_PF_Plastic`, `Disp_VPF`, `Disp_GTN`) write the step's Taylor-Quinney power density
$Q=\rho C_p\,\Delta T_{gp}/\Delta t=\chi\,\boldsymbol\sigma:\Delta\boldsymbol\varepsilon^p/\Delta t$
into the Gauss-point field `Heat_Source` (`PlasticHeatSourceMixin`), with $\Delta T_{gp}$ the
`El_Temp` increment of the return map; the thermal integrator applies it as the consistent load
$f_a=\sum_{gp}N_a Q\,w\,\det J_0$. With thermal physics on, the staggered strategy resets
`El_Temp` to the interpolated nodal temperature at every accepted step (and at the start), so the
return map starts from the conducted temperature and the heat is counted once. An insulated block
under uniform plastic flow then heats at every node by exactly the adiabatic increment
(`apps/tifem/tests/integration/thermal/test_plastic_heat_source.py`). `RadiationBC` returns the
heat *input* $-q_{rad}A$ in the residual convention $R=KT-Q-f_{ext}$; its face areas default to
1 m², so call `compute_face_areas(position)` after `set_bc_from_surface`.

!!! warning "MCV hyperbolic heat — experimental"
    The Maxwell–Cattaneo–Vernotte (MCV) model replaces the instantaneous
    Fourier flux with a relaxed flux carrying a finite thermal relaxation time
    $\tau_q$, giving a **hyperbolic** heat equation with a finite thermal-wave
    speed (no infinite signal speed). tifem ships it as the experimental
    `solver.thermal.type: implicit_mcv` (Newmark in time, `mcv_beta` /
    `mcv_gamma`, with $2\beta\ge\gamma\ge1/2$ enforced). Every active thermal
    material needs `Thermal.tau_relaxation`, and all active domains must share
    one value: unequal relaxation times are refused (#1000). Quasi-static
    mechanics refuses it, because that stagger steps the temperature by backward
    Euler; use it thermal-only or with dynamics. No demo here uses
    it; the demos run the Fourier model above, its $\tau_q\to0$ limit.

    $$
    \tau_q\,\dot{\mathbf{q}}+\mathbf{q}=-k\nabla T
    \;\Longrightarrow\;
    \tau_q\,\rho C_p\,\ddot T+\rho C_p\,\dot T=\nabla\!\cdot(k\nabla T)+\dots,
    \qquad c_{\text{th}}=\sqrt{k/(\rho C_p\,\tau_q)}.
    $$

## Beyond the deck — capabilities present but not shown in 10–23

The codebase exercises more than the fourteen featured demos. These examples and
models exist in-tree; they are listed so this reference is an honest map of the
whole capability set, not only the deck.

| Capability | Where it lives | Status |
|---|---|---|
| elastic smoke / linear-elastic verification | `examples/fem/demos/00_*` | shipped |
| Taylor impact (no fracture) | `examples/fem/demos/01_*` | shipped |
| plate with a hole (stress concentration) | `examples/fem/demos/02_*` | shipped |
| notched-bar phase-field fracture | `examples/fem/demos/03_*` | retired |
| GTN porous-plasticity round bar (explicit + quasi-static) | `examples/fem/demos/04_gtn_round_bar` · `examples/fem/demos/04b_gtn_round_bar_quasistatic` · `ticonstit` GTN | shipped |
| quench block (transient thermo-mechanics) | `examples/fem/demos/05_*` | shipped (Fourier) |
| cohesive-interface (traction–separation) | `examples/fem/demos/24_cohesive_interface` · `ticonstit` CohesiveLaw | shipped |
| rigid rollers, arc-length path following, pre-cracked cohesive interfaces (laminate delamination tests) | `examples/fem/demos/29_ilss_short_beam` · `examples/fem/demos/30_curved_beam_four_point` | experimental (`allow_experimental: true`) |
| a law with its own state (`type: Law`, Chaboche kinematic hardening), cyclic, checked against the material-point driver | `examples/fem/demos/31_chaboche_cyclic_cube` · `ticonstit.user_law` | experimental (`allow_experimental: true`) |
| Neo-Hookean hyperelasticity | `ticonstit` elasticity | shipped |
| implicit-dynamic Newmark integration | `tifem` strategies | shipped (demo 11 here) |
| MINRES / BiCGSTAB / GMRES, PDAS+CG damage | `tisolvers` | shipped |

---

# Part III — The demos

## Flowtrace Index

The HTML flowtraces are being regenerated and are not in this release; the
table lists the trace kind each demo gets. They are source-derived: config facts plus a static/runtime
call-trace (`nw_flowtrace`), specialized from each demo's config
(`analysis_type`, `formulation`, `solver_approach`) and resolved against the
tifem source. The fracture/thermal demos (10–21) were regenerated on
2026-06-12 with the corrected resolver (zero symbol mis-resolutions); the two
anisotropic-orientation demos (22–23) were added with JARVIS-backed hybrid
traces (static graph + runtime construction/initialize overlay).

| Demo | Demo directory | Config documented | Flowtrace |
|---:|---|---|---|
| 10 | `examples/fem/demos/10_qs_tl_powerlaw_plastic` | `config.yaml` | hybrid (regenerating) |
| 11 | `examples/fem/demos/11_impdyn_tl_evp_thermorad` | `config.yaml` | hybrid (regenerating) |
| 12 | `examples/fem/demos/12_expdyn_tl_jc_coupled_pff` | `config.yaml` | hybrid (regenerating) |
| 13 | `examples/fem/demos/13_qs_tl_powerlaw_volumetric_pff` | `config.yaml` | hybrid (regenerating) |
| 14 | `examples/fem/demos/14_expdyn_jc_pff_seeded_penny` | `config.yaml` | hybrid (regenerating) |
| 15 | `examples/fem/demos/15_qs_two_ring_cracks_shear_tension` | `config.yaml` | hybrid (regenerating) |
| 16 | `examples/fem/demos/16_qs_tl_powerlaw_volumetric_pff` | `config.yaml` | hybrid (regenerating) |
| 17 | `examples/fem/demos/17_expdyn_jc_pff_seeded_penny` | `config.yaml` | hybrid (regenerating) |
| 18 | `examples/fem/demos/18_qs_two_ring_cracks_shear_tension` | `config.yaml` | hybrid (regenerating) |
| 19 | `examples/fem/demos/19_tube_with_crack` | `sim_taylorA1_orient_axial.yaml` plus suite YAMLs | hybrid (regenerating) |
| 20 | `examples/fem/demos/20_spall_plate_impact_explicit` | `config.yaml` | AST source (regenerating) |
| 21 | `examples/fem/demos/21_expanding_shell_coupled` | `config.yaml` | hybrid (regenerating) |
| 22 | `examples/fem/demos/22_layered_ply_orientation` | `config.yaml` | hybrid (regenerating) |
| 23 | `examples/fem/demos/23_oriented_fibre_hgo` | `config.yaml` | hybrid (regenerating) |
| 25 | `examples/fem/demos/25_zhang2023_plate_impact_spall` | `config.yaml`, `config_ss304l.yaml` | — (not generated yet) |
| 26 | `examples/fem/demos/26_zhang2023_expanding_shell` | `config.yaml` (quick), `config_2d.yaml`, `config_3d.yaml`, `config_3d_ranks.yaml` (several GPUs, experimental) | — (not generated yet) |
| 27 | `examples/fem/demos/27_composite_boxel_perfect_bond` | `config.yaml` | — (not generated yet) |
| 28 | `examples/fem/demos/28_composite_boxel_chen_interface` (experimental, see [composite boxels](composite-boxel-interface.md)) | `config.yaml` | — (not generated yet) |
| 29 | `examples/fem/demos/29_ilss_short_beam` (experimental) | `config.yaml`, `config_indirect.yaml`, `config_precrack.yaml` | — (not generated yet) |
| 30 | `examples/fem/demos/30_curved_beam_four_point` (experimental) | `config.yaml`, `config_indirect.yaml`, `config_precrack.yaml` | — (not generated yet) |
| 31 | `examples/fem/demos/31_chaboche_cyclic_cube` (experimental) | `config.yaml`, `config_quasi_static.yaml` | — (not generated yet) |

The per-demo chapters below follow the guide's pairing order so the
small-strain / total-Lagrangian companions sit together.

## Demo 10 — Quasi-Static TL Power-Law Plasticity

**Kinematics**: total-Lagrangian.
**Source**: `examples/fem/demos/10_qs_tl_powerlaw_plastic/config.yaml`.

A block pulled in tension, the steady way:

- **3D implicit quasi-static** — no inertia, equilibrium solved every load
  step.
- **Power-law isotropic hardening** (mild steel), rate- and
  temperature-independent.
- **Newton–Krylov** outer / matrix-free **CG + Jacobi** inner, Armijo line
  search.
- The simplest full nonlinear loop in the suite — the template the others
  specialize.

Configured path: HEX8 `block.inp`; `formulation: total_lagrangian`,
`analysis_type: quasi_static`; `PowerLawSimp` ($\sigma_0=250$, $K=500$ MPa,
$n=0.25$); bottom fixed in `z`, top ramped to `5.0e-4` m (2 % nominal strain on the 25 mm cube); CG +
diagonal preconditioner, Armijo. Algorithm: Part I Algorithm 2 (Newton–Krylov)
with Algorithm 1 (assembly) and Algorithm 4 (return map).

```bash
TI_BACKEND=cpu uv run python examples/fem/demos/10_qs_tl_powerlaw_plastic/run.py
```

## Demo 11 — Implicit-Dynamic EVP + Thermo + Radiation

**Kinematics**: total-Lagrangian.
**Source**: `examples/fem/demos/11_impdyn_tl_evp_thermorad/config.yaml`.

Rate-dependent flow with a fully-coupled thermal field:

- **Implicit dynamic** (Newmark) — inertia retained, large stable time steps.
- **Elasto-viscoplastic** constitutive flow (rate-dependent yield).
- **Fully-coupled thermo-mechanics** with a **radiation** sink — not the
  locally-adiabatic shortcut.
- Exercises the Fourier thermal integrator + the implicit-dynamic strategy
  path.

Equation — a solved heat equation (Fourier):

$$
\rho C_p\dot T=\nabla\!\cdot(k\nabla T)+\chi\,\boldsymbol{\sigma}\!:\!\dot{\boldsymbol{\varepsilon}}^p-\varepsilon_r\sigma_{SB}(T^4-T_\infty^4).
$$

Configured path: `implicit_dynamic` (average acceleration, beta = 1/4 and gamma = 1/2,
inertia + thermal); `EVP` material; coupled conduction + radiation field. An undamped
Newmark step needs a consistent start: `config.yaml` ramps the pulled face up from rest
over the first 10 steps, and `config_initial_velocity.yaml` keeps a linear ramp from
`t = 0` and starts the block with the matching stretching rate
(`boundary_conditions.initial_velocity` with a `gradient`). A linear ramp from rest with
gamma = 1/2 makes the face velocity alternate 0 / 2v and triggers an
`InconsistentImplicitStartWarning` at setup (see the demo README). Each start also ships
with dissipative Newmark (beta = 0.3025, gamma = 0.6): `config_dissipative.yaml` and
`config_initial_velocity_dissipative.yaml`. Average acceleration leaves an undamped lateral
ringing once the block yields; the dissipative step damps it at first-order accuracy (the
demo README compares the four runs; a generalized-alpha integrator is tracked in #1005).

```bash
TI_BACKEND=cpu uv run python examples/fem/demos/11_impdyn_tl_evp_thermorad/run.py
TI_BACKEND=cpu uv run python examples/fem/demos/11_impdyn_tl_evp_thermorad/run.py \
  examples/fem/demos/11_impdyn_tl_evp_thermorad/config_initial_velocity.yaml
TI_BACKEND=cpu uv run python examples/fem/demos/11_impdyn_tl_evp_thermorad/run.py \
  examples/fem/demos/11_impdyn_tl_evp_thermorad/config_dissipative.yaml
TI_BACKEND=cpu uv run python examples/fem/demos/11_impdyn_tl_evp_thermorad/run.py \
  examples/fem/demos/11_impdyn_tl_evp_thermorad/config_initial_velocity_dissipative.yaml
```

## Demo 12 — Explicit-Dynamic Johnson–Cook + Coupled PFF

**Kinematics**: total-Lagrangian.
**Source**: `examples/fem/demos/12_expdyn_tl_jc_coupled_pff/config.yaml`.

High-rate impact with competing failure modes (spall + ASB):

- **Explicit central-difference** dynamics, CFL-bound step.
- **Johnson–Cook** rate/temperature viscoplasticity + **locally adiabatic**
  heating.
- **Coupled phase-field fracture**: a spall (tensile) and an ASB (shear)
  driver in parallel.
- **FISTA** box-constrained damage solve, staggered with the mechanical step.

Equation — two crack drivers, one field:

$$
\mathcal{H}_{\text{spall}}=\max(\tfrac12K\langle\operatorname{tr}\boldsymbol{\varepsilon}\rangle_+^2,\mathcal{H}_{\text{old}}),\;\;
\mathcal{H}_{\text{ASB}}=\max(\tfrac{\boldsymbol{\sigma}'\!:\boldsymbol{\sigma}'}{4\mu},\mathcal{H}_{\text{old}}).
$$

Configured path: HEX8 `impact_bar.inp`; `johnson_cook` (4340: $A=792$, $B=510$
MPa, $n=0.26$); `pf_type: coupled`, `solver_approach: damage_solver`, AT2,
$\ell=0.5$ mm; initial `v_z=-200 m/s`, cosine-ramp brake, `cfl=0.6`. Algorithm:
Part I Algorithm 5 + Algorithm 6 over the two drivers.

```bash
TI_BACKEND=cuda uv run python examples/fem/demos/12_expdyn_tl_jc_coupled_pff/run.py
```

The shipped config couples this with element erosion (`mode: delete`) and an
`after_ramp: contact` rigid wall; with ASB `Gc = 1.1e4` J/m^2 the band forms at 5.55 us
(`eps_p` 0.29-0.31 in the impact layer; damage starts at 3.50 us, measured 2026-12-25). Its
energy ledger closes to round-off once the wall's impact loss `E_wall` (13.9 J of the 196 J
impact) is booked; numbers and the choice of `Gc` are in the demo README.

Validation: `apps/tifem/tests/regression/test_demo12_coupled.py`.

## Demo 13 — QS Power-Law + Volumetric PFF (small-strain)

**Kinematics**: small-strain · pairs with **demo 16**.
**Source**: `examples/fem/demos/13_qs_tl_powerlaw_volumetric_pff/config.yaml`.

- **Quasi-static** power-law J2 plasticity + **spall** phase-field fracture.
- **small-strain** kinematics — the linearized companion to demo 16.
- **damage_solver** (FISTA) box-constrained PF solve, `max_stagger: 10`.
- Pairs with **demo 16**: identical case, total-Lagrangian kinematics.

Configured path: HEX8 `notched_bar.inp`; small-strain quasi-static;
`PowerLawSimp`; single spall field, `solver_approach: damage_solver`; bottom
clamped, top ramped in `y` to `1.0e-5`. Algorithm: Algorithm 2 + Algorithm 6.

```bash
TI_BACKEND=cpu uv run python examples/fem/demos/13_qs_tl_powerlaw_volumetric_pff/run.py
```

## Demo 16 — QS Power-Law + Volumetric PFF (total-Lagrangian)

**Kinematics**: total-Lagrangian · pairs with **demo 13**.
**Source**: `examples/fem/demos/16_qs_tl_powerlaw_volumetric_pff/config.yaml`.

- Same quasi-static power-law + spall-PFF case as **demo 13**.
- **total-Lagrangian** kinematics with `geometric_stiffness: true`
  (corotational, Green–Lagrange strain, $K=K_{mat}+K_{geo}$).
- Use this vs demo 13 to isolate finite-rotation kinematics on the same crack
  problem.
- **damage_solver** (FISTA), `max_stagger: 10`.

Configured path: HEX8 `notched_bar.inp`; true TL quasi-static; `PowerLawSimp`;
spall-only, `solver_approach: damage_solver`; same pull family as demo 13.

```bash
TI_BACKEND=cpu uv run python examples/fem/demos/16_qs_tl_powerlaw_volumetric_pff/run.py
```

## Demo 14 — Seeded Penny Crack in an Impact Bar (small-strain)

**Kinematics**: small-strain · pairs with **demo 17**.
**Source**: `examples/fem/demos/14_expdyn_jc_pff_seeded_penny/config.yaml`.

`initial_damage` as a first-class input:

- Same impact as demo 12, but the bar starts **already cracked**.
- **initial_damage** seeds a PF-CZM penny crack (the material's `zhang_spall_pfczm`
  family) at midspan, normal +z.
- The seeder fills `Phi`, `Phi0` and the GP `History` with its committed copy
  `History0` — irreversible from $t=0$.
- **history** drive with the FISTA box solve (`phi_solver.type: fista`); pairs with
  **demo 17** (TL).

Equation — a relaxed crack, not a painted band:
$d(\mathbf{x})=d_0\exp(-r^2/2\ell_0^2)$, $H_{\text{node}}\ge H_{\text{seed}}$.
Configured path: HEX8 `impact_bar.inp`; small-strain explicit dynamics;
Johnson-Cook; spall-only, `solver_approach: history`; penny seed $r=1.5$ mm,
normal +z; initial `v_z=-200 m/s`.

```bash
TI_BACKEND=cuda uv run python examples/fem/demos/14_expdyn_jc_pff_seeded_penny/run.py
```

## Demo 17 — Seeded Penny Crack in an Impact Bar (total-Lagrangian)

**Kinematics**: total-Lagrangian · pairs with **demo 14**.
**Source**: `examples/fem/demos/17_expdyn_jc_pff_seeded_penny/config.yaml`.

- Identical seeded-penny impact as **demo 14**, with **total-Lagrangian**
  kinematics.
- Isolates how finite rotation reshapes the opening of a pre-existing flaw
  under impact.
- **history** drive with the FISTA box solve, explicit dynamics, Zhang spall PF-CZM.

Configured path: HEX8 `impact_bar.inp`; true TL explicit dynamics;
Johnson-Cook; spall-only Zhang PF-CZM, `solver_approach: history`; penny seed
$r=1.5$ mm, normal +z; initial `v_z=-250 m/s`.

```bash
TI_BACKEND=cuda uv run python examples/fem/demos/17_expdyn_jc_pff_seeded_penny/run.py
```

## Demo 15 — Two Ring Cracks, Shear + Tension (small-strain)

**Kinematics**: small-strain · pairs with **demo 18**.
**Source**: `examples/fem/demos/15_qs_two_ring_cracks_shear_tension/config.yaml`.

Composing multiple seeds under mixed-mode loading:

- **Two** full-ring curved-band seeds (`use_anisotropic_metric: false`, radius
  5 mm, AT1 like the material) on perpendicular ($x$= and $y$=const) planes; the
  32^3 mesh resolves them (`ell0/h = 1.28`, nodal peak 0.99 d0). tifem refuses a
  pattern seed with `ell0/h < 1` or a family other than the material's; `h` is
  the node spacing along the seed normal (penny, ring) or the longest element
  edge (other patterns), so a stretched element cannot pass on its short edges.
- Top face driven in **u_z tension + u_x shear** — each front feels a
  different mode mix.
- `initial_damage` is a **list**; the adapter takes the voxel-wise max.
- Quasi-static, spall PFF, **history** solver; pairs with **demo 18** (TL).

Equation — flaw networks compose by max:
$d_{\text{node}}=\max_k d^{(k)}$, $H_{\text{node}}=\max_k H^{(k)}$. Configured
path: HEX8 `cube_n32.inp` (32^3, `gen_mesh.py`); small-strain quasi-static, f64;
`PowerLawSimp`; AT1 (`xi = 1`, `ell = 1 mm`); 2 full rings normals +x/+y; `sym_z` clamped, top face tension (~0.5%) + shear (~0.25%).

```bash
TI_BACKEND=cpu uv run python examples/fem/demos/15_qs_two_ring_cracks_shear_tension/run.py
```

## Demo 18 — Two Ring Cracks, Shear + Tension (total-Lagrangian)

**Kinematics**: total-Lagrangian · pairs with **demo 15**.
**Source**: `examples/fem/demos/18_qs_two_ring_cracks_shear_tension/config.yaml`.

- Same two-seed mixed-mode case as **demo 15**, with **total-Lagrangian**
  kinematics (`geometric_stiffness: true`).
- Mixed-mode (tension + shear) loading is two ramp BCs on the same face.
- Quasi-static, spall PFF, **history** solver; checked-in YAML runs `f64`.

Configured path: HEX8 `cube_n32.inp` (demo 15's mesh); true TL quasi-static; `PowerLawSimp`;
spall-only history; same two seeds as demo 15.

```bash
TI_BACKEND=cpu uv run python examples/fem/demos/18_qs_two_ring_cracks_shear_tension/run.py
```

## Demo 19 — Tube with a Crack (Taylor impact)

**Kinematics**: total-Lagrangian.
**Source**: `examples/fem/demos/19_tube_with_crack/*.yaml` (default
`sim_taylorA1_orient_axial.yaml`).

Total-Lagrangian explicit dynamics + JC + PF-CZM spall:

- **Explicit dynamic** Taylor-style impact of a cracked tube (bore-swept mesh
  suite).
- Johnson–Cook viscoplastic **closest-point projection** on the TL stress
  path.
- PF-CZM (Zhang) **spall** phase field driven by the irreversible history $H$; the
  penny seed is PF-CZM too, with `ell0` = the material's `b` = 0.5 mm.
- **damage_solver** (FISTA) — the README warns against the unconstrained path
  here, since the cohesive PF-CZM tangent can be indefinite under high driving
  force.

Equation: $\mathbf{S}=J\,\mathbf{F}^{-1}\boldsymbol{\sigma}\,\mathbf{F}^{-\top}$,
$H^{n+1}=\max(\psi^+,H^n)$. Configured path: polar HEX8 tube meshes
(`taylor_tube_bore25/30/42.inp`); TL explicit dynamics; Johnson-Cook (4340);
spall-only Zhang PF-CZM, `solver_approach: damage_solver`; config-only penny
defect; A1 initial `v_z=-250 m/s`. The A and B studies vary defect orientation,
location, and wall thickness.

```bash
TI_BACKEND=cuda uv run python examples/fem/demos/19_tube_with_crack/run.py
```

## Demo 20 — Spall Plate Impact (explicit forward-Euler PFF)

**Kinematics**: total-Lagrangian · pairs with **demo 21**.
**Source**: `examples/fem/demos/20_spall_plate_impact_explicit/config.yaml`.

Single-field spall via nodal forward-Euler damage:

- Plate-impact spall (Zhang 2021 OFHC) with `solver_approach: explicit`.
- **Forward-Euler nodal damage**: no inner PF solve — a lumped damage-mass and
  a viscous step.
- Symmetric-impact **V/2 velocity pulse**, lateral roller confinement
  (uniaxial strain).
- Pairs with **demo 21**: single-field spall vs coupled spall+ASB.

Equation — damage as an explicit field:

$$
\phi^{n+1}=\phi^{n}-\Delta t\,\frac{R}{M_\phi},\quad M_\phi=\!\int\!\eta\,\frac{G_c}{c_\alpha b}\,N\,d\Omega,\quad \Delta t\le\frac{\eta\,h^2}{12\,b^2}.
$$

Configured path: HEX8 `ofhc_plate_10mm.inp` (CI test swaps a hermetic mesh); TL
explicit dynamics; OFHC copper — Johnson-Cook with the elastic bulk modulus (no
EOS; `volumetric_tangent: elastic_bulk`; the EOS version is demo 25);
single-field Zhang spall PF-CZM, `solver_approach: explicit`, lumped
`Mass_phi`, viscous $\eta$, no `solver.damage` block; V/2 = 100 m/s tabular
pulse for `2.54 us` (flyer t_f = L/2), lateral rollers (uniaxial strain). Algorithm: Algorithm 5 + Algorithm 7.

```bash
TI_BACKEND=cuda uv run python examples/fem/demos/20_spall_plate_impact_explicit/run.py
```

Validation: `apps/tifem/tests/regression/test_demo20_spall_explicit.py`.

## Demo 21 — Expanding Shell, Coupled Spall + ASB

**Kinematics**: total-Lagrangian · pairs with **demo 20**.
**Source**: `examples/fem/demos/21_expanding_shell_coupled/config.yaml`.

Coupled forward-Euler dual-damage (SS304L):

- SS304L expanding-shell with **coupled** spall + ASB,
  `solver_approach: explicit`.
- Two forward-Euler sweeps (SPALL + SHEAR) with the cross-coupling residual.
- **pf_coupling** selects decoupled (2023 Eq.14) vs coupled (Eq.11, combined
  $d$) in the shared residual.
- **Seeded yield-strength scatter** nucleates ASB bands; genuine 3D mesh + V/2
  pulse.
- Elastic bulk modulus (no EOS) and the elastic deviatoric ASB drive
  (`asb.drive: {elastic: true, plastic: false}`); the paper's EOS shell with the
  plastic-work ASB drive is demo 26.

Equation — spall and ASB, coupled in the residual:

$$
\eta_t\dot d_t=2b_t^2\Delta d_t-(1-d_s)\omega'_t(d)H_t-\alpha'_t(d_t),\qquad d=1-(1-d_t)(1-d_s).
$$

The default decoupled mode keeps the residual byte-identical to the
single-driver form. Configured path: TL explicit dynamics, genuine 3D mesh;
SS304L + seeded yield scatter; coupled (spall+ASB), `solver_approach: explicit`,
`pf_coupling: decoupled|coupled`, dual `Mass_phi` / `Mass_phi_shear`; V/2 pulse.

```bash
TI_BACKEND=cuda uv run python examples/fem/demos/21_expanding_shell_coupled/run.py
```

## Demo 25 — Zhang 2023 Fig. 6: Plate-Impact Spall with the Mie–Grüneisen EOS

**Kinematics**: total-Lagrangian · pairs with **demo 26**.
**Source**: `examples/fem/demos/25_zhang2023_plate_impact_spall/config.yaml`.

The paper's spall verification (§4.2): OFHC copper, experiment A3 of Zhang
2021b (flyer 0.42 mm at 246 m/s onto a 0.82 mm target, tied, uniaxial strain),
Mie–Grüneisen pressure, Johnson–Cook without thermal softening, Zhang PF-CZM
spall driven by the tensile energy of the full EOS pressure
(`drive: {eos_energy: full}`), forward-Euler damage. `run.py` records the
free-surface velocity; `postprocess.py` compares it with the paper's
characteristic values (plateau V, pullback of the measured 1.3 GPa spall
strength, spall plane at t_f from the free face). `config_ss304l.yaml` runs
Table 1 SS304L in the same configuration.

```bash
uv run python examples/fem/demos/25_zhang2023_plate_impact_spall/run.py
uv run python examples/fem/demos/25_zhang2023_plate_impact_spall/postprocess.py
```

Validation: `apps/tifem/tests/regression/test_demo25_zhang2023_plate_impact.py`.

## Demo 26 — Zhang 2023 §4.3: Expanding SS304L Shell, Coupled Spall + ASB

**Kinematics**: total-Lagrangian · pairs with **demo 25**.
**Source**: `examples/fem/demos/26_zhang2023_expanding_shell/config_2d.yaml`.

Quarter ring (R_i = 1.75 mm, R_o = 2.5 mm) under the two-stage square-wave
inner pressure of Fig. 8 (a follower `pressure` load, `type: tabular`),
Table 1 SS304L, coupled spall + ASB with the combined damage
$d=1-(1-d_t)(1-d_s)$ (`pf_coupling: coupled`), the paper's drives (ASB:
elastic + full plastic work; spall: full EOS energy), a uniform per-element
yield multiplier U[0.8, 1.2] (`yield_scatter_halfwidth: 0.2`). `config.yaml`
is a quick 2-D run (h = 25 µm), `config_2d.yaml` the paper's 2-D resolution
(h = 5 µm), `config_3d.yaml` a 1 mm high 3-D shell to 4 µs (Fig. 10)
at h = 10 µm. The 2-D runs stop at 4.5 µs (Fig. 11's last slice): past ~4.7 µs
the fully damaged fragments invert, and these two configs do not enable
phase-field element erosion (see the demo README for the eroding variants). The
second-stage pressure p2 is not in the paper; 1.3 GPa is inferred from Table 2's
R_f (demo README). `postprocess.py` maps the cracks (d > 0.9 removed), counts the
ASBs per quarter and reads the outer-surface pullback and bifurcation times.

```bash
uv run python examples/fem/demos/26_zhang2023_expanding_shell/run.py
TI_BACKEND=cuda uv run python examples/fem/demos/26_zhang2023_expanding_shell/run.py \
  examples/fem/demos/26_zhang2023_expanding_shell/config_2d.yaml
```

Validation: `apps/tifem/tests/regression/test_demo26_zhang2023_expanding_shell.py`.

## Demo 29 — Short-Beam Interlaminar Shear, Rigid Rollers and Arc Length

**Kinematics**: total-Lagrangian · pairs with **demo 30**.
**Source**: `examples/fem/demos/29_ilss_short_beam/config.yaml`.

A unidirectional laminate in ASTM D2344 proportions (thickness 4 mm, span 16 mm,
768 HEX8) in 3-point bending: one orthotropic elastic card, a cohesive `bk`
interface at the midplane (`mesh.cohesive_block`), a loading nose and two
supports as rigid frictionless rollers (`contact.rollers`), and arc-length path
following (`solver.path: arc_length`) with dissipation control
(`control.type: dissipation`: a start control until the interface dissipates,
then the dissipated energy) and the sparse direct solve, to trace the
snap-back after the peak down to 80 % of the peak load. The start control as
written is the mean slip of the two halves over the midplane; `run.py --control`
replaces it by roller displacement control (`load_factor`) or by the slip at
the beam ends (see the demo README). `config_indirect.yaml` keeps the slip
control alone; it stalls at the peak. `config_precrack.yaml` starts with part
of the midplane delaminated (`mesh.precrack_block`). All configs set
`allow_experimental: true`. `gen_mesh.py` builds the split mesh with
`tiprpo.pre.mesh`; `--interfaces all` puts a cohesive interface between every
pair of plies. `postprocess.py` compares the initial stiffness with a
Timoshenko beam (laminate shear modulus), checks the onset of interface damage
against the interface law, reports the short-beam strength
0.75 P_max/(b h) beside the interface shear strength, and checks that the
load drop was traced.

```bash
uv run python examples/fem/demos/29_ilss_short_beam/run.py
uv run python examples/fem/demos/29_ilss_short_beam/run.py \
  examples/fem/demos/29_ilss_short_beam/config_precrack.yaml
uv run python examples/fem/demos/29_ilss_short_beam/run.py --control roller_travel
uv run python examples/fem/demos/29_ilss_short_beam/postprocess.py
```

## Demo 30 — Curved Laminate in 4-Point Bending, Delamination in the Bend

**Kinematics**: total-Lagrangian · pairs with **demo 29**.
**Source**: `examples/fem/demos/30_curved_beam_four_point/config.yaml`.

A 90° curved unidirectional laminate with two straight legs (inner radius
6.4 mm, thickness 4 mm, 1664 HEX8) opened by four rigid rollers in the style of
ASTM D6415. The material frame of the single orthotropic card follows the bend
through `orientation.palette` (one rotation per mesh region), all seven ply
interfaces carry cohesive elements, and the path follows dissipation control
(a start control until the interfaces dissipate, then the dissipated energy)
with the sparse direct solve; GMRES with the diagonal preconditioner does not
get past zero load on this specimen (README, Cost). The start control as
written is the mean opening of the interfaces over the bend; `run.py --control`
replaces it by roller displacement control or by the thickness change at the
apex. `config_indirect.yaml` keeps the opening control alone.
`config_precrack.yaml` starts with one interface delaminated around the apex.
All configs set `allow_experimental: true`.
`postprocess.py` forms the moment per unit width from the roller forces,
compares the radial stress through the thickness at the apex with Lekhnitskii's
closed form for a cylindrically orthotropic curved beam (peak and its radius),
checks the moment at the first interface damage against the interface normal
strength, reports the peak load, and checks that the load drop was traced.

```bash
uv run python examples/fem/demos/30_curved_beam_four_point/run.py
uv run python examples/fem/demos/30_curved_beam_four_point/run.py \
  examples/fem/demos/30_curved_beam_four_point/config_precrack.yaml
uv run python examples/fem/demos/30_curved_beam_four_point/run.py --control roller_travel
uv run python examples/fem/demos/30_curved_beam_four_point/postprocess.py
```

## Demo 22 — Layered-Ply Orthotropic Elastic, Per-Ply Orientation

**Kinematics**: total-Lagrangian · pairs with **demo 23** (HGO fibre variant).
**Source**: `examples/fem/demos/22_layered_ply_orientation/config.yaml`.

A 4-ply laminate block (10 mm × 10 mm × 4 mm, 16 HEX8) demonstrating the
anisotropic orientation route: a **single orthotropic material**
shared across all four plies, with a **palette of ply angles** assigned per
element via `orient_id`.

- **`type: Elastic`, `model: anisotropic`** — orthotropic stiffness from a
  `C_voigt` 6×6 tensor in the material frame (carbon/epoxy UD ply: E₁=140 GPa,
  E₂=E₃=9 GPa, G₁₂=G₁₃=4.5 GPa, G₂₃=3.0 GPa).
- **`orientation.palette`** — four rotations about Z (0° / 45° / 90° / −45°) in
  the `axis_angle` input form; index 0 is the required identity.
- **`orientation.assignments`** — mesh ELSETs 1–4 map to palette indices 0–3,
  one ply each.
- **Branch-free per-element orient-in / orient-out** — the TL integrator reads
  `R = R_palette[orient_id[e]]` per element, with no conditional branch on
  orientation in the hot loop.

Equation — rotate-in / evaluate-in-material-frame / rotate-out:

$$
\mathbf{F}_{\text{mat}}=\mathbf{R}^{\top}\mathbf{F}\,\mathbf{R},\qquad
(\mathbf{S}_{\text{mat}},\mathbb{C}_{\text{mat}})=\texttt{eval\_pk2}(\mathbf{F}_{\text{mat}}),\qquad
\mathbf{S}=\mathbf{R}\,\mathbf{S}_{\text{mat}}\mathbf{R}^{\top}.
$$

Under uniaxial X-stretch all fibres lie in the X–Y plane, so each ply's fibre
angle is visible: the 0° ply (fibre ‖ X) is stiffest, the 90° ply (fibre ‖ Y)
softest, and the σ_xx ratio between them is ≈ 16:1. Configured path: TL
quasi-static, 5 Newton–Krylov steps (CG + diagonal), left face clamped in X.

```bash
TI_BACKEND=cpu uv run python examples/fem/demos/22_layered_ply_orientation/run.py
```

## Demo 23 — Oriented HGO Fibre-Reinforced Hyperelastic Block

**Kinematics**: total-Lagrangian · pairs with **demo 22** (orthotropic-elastic variant).
**Source**: `examples/fem/demos/23_oriented_fibre_hgo/config.yaml`.

A single-material HGO (Holzapfel–Gasser–Ogden) fibre-reinforced hyperelastic
block under off-axis in-plane tension — the same oriented TL route as
demo 22, with a finite-strain constitutive law.

- **`type: HyperElastic`, `model: hgo`** — a Neo-Hookean matrix plus one
  **tension-only** exponential fibre family (μ=1e5, κ=5e5, k₁=2e4 Pa, k₂=5).
- **Oriented fibre** — `a0=[1,0,0]` in the material frame; the palette rotates
  it by `Rz(30°)` so the global fibre direction is `a≈[0.866, 0.5, 0]`.
- **`orientation.assignments`** — the whole block (region 0) → `orient_id=1`.

Equation — HGO strain energy:

$$
W=\tfrac{\mu}{2}(I_1-3)+\tfrac{\kappa}{2}(J-1)^2
+\frac{k_1}{2k_2}\Big(e^{\,k_2\langle I_4-1\rangle_+^{2}}-1\Big).
$$

The fibre sits at 30° to the stretch axis, so X-stretch puts it in tension
($I_4>1$ from step 1) and generates an off-axis shear coupling $\sigma_{xy}\neq
0$ — the clean signatures of oriented anisotropy. Configured path: TL
quasi-static, 5 Newton–Krylov steps (CG + diagonal), ~0.05 % stretch.

```bash
TI_BACKEND=cpu uv run python examples/fem/demos/23_oriented_fibre_hgo/run.py
```

---

# Part IV — Choosing a path

What each config axis controls:

| Config key | Controls | Options seen here |
|---|---|---|
| `analysis_type` | strategy class / time integration | quasi_static · implicit_dynamic · explicit_dynamic |
| `formulation` | kinematics | small_strain · total_lagrangian |
| `materials[].type` | constitutive law | Elastic · PowerLawSimp · PowerLawModel · JohnsonCook · VoceHardening · HyperElastic · Cohesive (GTN is a `GTN` block on a plastic card) |
| `damage.pf_type` | crack driver(s) | spall · coupled (spall+ASB) |
| `damage.solver_approach` | how the phase field advances | history · damage_solver (FISTA) · explicit (forward-Euler) |
| `initial_damage` | pre-existing flaws | penny · cylinder_conic · curved_band · sphere · ellipsoid · superellipsoid · list (max-combine) |

Takeaways — one config surface, the whole suite:

- Every demo is the **same UnifiedSimManager** driven by a different
  `config.yaml`; the flow traces differ only at the routing decisions.
- The **small-strain / TL pairs** (13↔16, 14↔17, 15↔18) isolate kinematics on
  an otherwise identical case.
- AT1 / AT2 / PF-CZM are **one** phase-field kernel selected by $\alpha(d)$;
  damage advances three ways (history / FISTA / forward-Euler), each one key.
- Part I/II are the contract — the equations, the consistent tangent, the
  unified fracture law; Part III's traces are the implementation that honours
  it.
