# Phase-field families (`PFParams.model`)

`materials[].PF_model.params.model` selects how the phase-field coefficients of one damage driver
are built. tifem does not compute them: the material factory dumps the card and
`ticonstit.PFF.normalize_pf_params` turns it into the `UniPF_Frac` argpack. The same normaliser
serves tifft, so a preset means the same coefficients in both apps.

## Presets

All presets use the `UniPF_Frac` functions

- crack function `alpha(d) = xi d + (1 - xi) d^2`, normalised by `c_alpha`,
- degradation `g(d) = kappa + (1 - kappa) omega(d)`,
  `omega = (1-d)^m / ((1-d)^m + a1 d (1 + a2 d + a3 d^2))`,
- local residual `a0 + s0 = Gc/(c_alpha ell) alpha'(d) + (1 - kappa) omega'(d) H`,
  gradient coefficient `2 Gc ell / c_alpha`.

| `model` | inputs | `xi` | `m` | `a1` | `a2` | `a3` | `c_alpha` | status |
|---|---|---|---|---|---|---|---|---|
| `canonical` | `Gc`, `ell`, raw `xi`, `m`, `a1`-`a3`, `c_alpha` | 0, 1 or 2 (required) | raw (absent: 2) | raw (required) | raw (required) | raw (absent: 0) | raw (0: computed from `xi`) | stable |
| `at2_miehe` | `Gc`, `ell` | 0 | 2 | 2 | -1/2 | 0 | 2 | stable |
| `wu_pfczm` | `Gc`, `ell`, `ft`, `softening` | 2 | by softening | `4 E Gc/(pi ell ft^2)` | by softening | by softening | `pi` | stable |
| `zhang_spall_pfczm` | `Gf`, `ft`, `b`, `volumetric_tangent` | 2 | 2.5 | `4 K_vol Gf/(pi b ft^2)` | 0.1748 | 0 | `pi` | stable |

`wu_pfczm` softening laws: `linear` (default; `m = 2`, `a2 = -1/2`, `a3 = 0`), `exponential`
(`m = 2.5`, `a2 = 2^(5/3) - 3`, `a3 = 0`), `cornelissen` (`m = 2`, `a2 = 1.3868`,
`a3 = 0.6567`). With `a2 = -1/2, a3 = 0` the rational degradation of `at2_miehe` reduces to
`(1 - d)^2` exactly. `zhang_spall_pfczm` is Wu's exponential PF-CZM calibrated with the
volumetric modulus (`l_ch = K_vol Gf / ft^2`) instead of `E`.

`canonical` is a coefficient pass-through and selects no law, so a `canonical` card must state
`xi`, `a1` and `a2`; only `m = 2` and `a3 = 0` are filled in. A card meaning one of the classical
laws states its coefficients:

| law | card |
|---|---|
| AT1 (`alpha = d`, `omega = (1-d)^2`) | `model: canonical`, `xi: 1`, `m: 2`, `a1: 2`, `a2: -0.5`, `a3: 0` (there is no AT1 preset) |
| AT2 (`alpha = d^2`, `omega = (1-d)^2`) | `model: at2_miehe`, or `canonical` with `xi: 0` and the same `m`, `a1`, `a2`, `a3` and `c_alpha: 2` |
| Wu PF-CZM | `model: wu_pfczm` |
| Zhang 2023 spall PF-CZM | `model: zhang_spall_pfczm` |

Rules the schema enforces:

- `xi` is one of {0, 1, 2}. A preset fixes it (`at2_miehe` 0, `wu_pfczm` and
  `zhang_spall_pfczm` 2); setting another value is an error.
- A preset derives `m`, `a1`-`a3` and `c_alpha`; setting any of them with a preset is an error,
  because the normaliser would otherwise overwrite them silently. A dumped preset card omits
  them, so it parses again.
- `ft` belongs to `wu_pfczm` and `zhang_spall_pfczm`; `softening` to `wu_pfczm`; `Gf`, `b` and
  `volumetric_tangent` to `zhang_spall_pfczm`.
- `eta_d` (default `1e-6`) is not a viscosity: no solver applies it, and it does not change a
  result. It only matters for route admission: the grouped and partial spall history routes accept
  an AT2 card only with `eta_d: 0`. Damage viscosity is `physics.damage.pf_viscosity`.
- `wu_pfczm` needs the scalar `E` of an isotropic `Elastic` block; an anisotropic or field
  stiffness has none and is refused.
- A `canonical` card (also one without a `model` key, each driver of a coupled card, and in tifft
  `composite_boxel.pf`) that leaves out `xi`, `a1` or `a2` fails validation. The message says
  that `canonical` selects no law, gives the quadratic set for `(1-d)^2` and names the presets.
  `ticonstit.PFF.normalize_pf_params` raises the same error for a direct Python caller.

### Onset-convexity floor (every law of the family)

The local energy of one damage driver is `f(d; H) = c alpha(d) + H omega(d)` with
`c = Gc/(c_alpha ell)` and the drive `H`. From the definitions, `omega'(0) = -a1` and
`omega''(0) = 2 a1 (a1 - m - a2)` (`a3` does not enter either). Damage starts where
`f'(0; H) = 0`, at `H_c = xi c/a1`, and the curvature there is

`f''(0; H_c) = 2c (1 - xi + xi (a1 - m - a2))`.

If it is negative, the local energy is concave at damage onset: once the drive reaches `H_c`
the damage jumps from 0 to a finite value instead of growing continuously. Requiring
`f''(0; H_c) >= 0` gives, for `xi > 0`, the floor `a1 >= m + a2 + 1 - 1/xi`:

| crack function | `xi` | onset drive `H_c` | floor on `a1` | quadratic set `(2, 2, -1/2, 0)` |
|---|---|---|---|---|
| AT2, `alpha = d^2` | 0 | `0` (no threshold) | none (see below) | admissible, `f''(0; 0) = 2c` |
| AT1, `alpha = d` | 1 | `c/a1` | `m + a2` | admissible, `f''(0; H_c) = c` |
| PF-CZM, `alpha = 2d - d^2` | 2 | `2c/a1` | `m + a2 + 1/2` | admissible, `f''(0; H_c) = 0` (on the floor) |

The quadratic set `(m, a1, a2, a3) = (2, 2, -1/2, 0)`, i.e. `omega = (1-d)^2`, meets the floor
for every crack function. The schemas admit only `xi` in {0, 1, 2}; the formula holds for any
`xi` in (0, 2]. `(m, a1, a2) = (2, 1, 0)` is below the AT1 floor 2.

`xi = 0` has no onset floor: damage starts at `H = 0+`, where `f''(0; 0) = 2c > 0` for any
`a1`. For `a1 < m + a2`, convexity at `d = 0` is lost at `H* = c/(a1 (m + a2 - a1))`, but by
then the damage is already positive, so that alone is not a jump. What matters is the
homogeneous path `H(d) = -c alpha'(d)/omega'(d)`: `f''(d; H(d)) >= 0` exactly where `H(d)`
does not decrease, and where it turns down the damage jumps. The check samples the path on
`0 < d <= 0.99` and warns (it is not an error) when `H(d)` decreases. `(2, 1, 0)` and demo 26's `(2, 0.8, -1/2)` do not jump; `a1 = 0.2` with `m = 2`, `a2 = 0` jumps
at `d = 0.27`.

Each driver is checked on its own law: both drivers of a coupled card, and in tifft also
`composite_boxel.pf`. A block below its floor fails `SimConfig` validation; the message names
the material and driver, the law (`xi`, `m`, `a1`-`a3`, which of them are defaults), the
floor and `H_c`. For a `canonical` card the remedy is coefficients that meet the floor (for
example the quadratic set); for a PF-CZM preset it is a smaller length scale (below). The
top-level `allow_pfczm_nonconvex_onset: true` turns the error into a warning for every law of
the family, `canonical` cards included, despite the PF-CZM name; the run then records
`"allow_pfczm_nonconvex_onset": true` in `run_metadata.json` in the output directory. The
switch is not an experimental-option opt-in and is independent of `allow_experimental`.
Warnings are `ticonstit.PFF.normalize_pf_params.PFCZMLengthScaleWarning` (a `UserWarning`, used
for every law despite its name), at most one per material and check. `smeared_cohesive` (tifft)
is not checked: its pair boxels compute their own `a1(x)`.

### Length-scale rules of the PF-CZM presets

`wu_pfczm` and `zhang_spall_pfczm` calibrate `a1 = 4 l_ch/(pi b)` (`b` is `ell` for `wu_pfczm`,
`b` for `zhang_spall_pfczm`; `l_ch = E Gc/ft^2`, respectively `K_vol Gf/ft^2`). A large `b`
makes `a1` small. Three rules apply; the messages name the material, the driver, `a1` with
`l_ch` and `b`, and the limit.

1. **Onset-convexity floor, `a1 >= m + a2 + 1/2` (an error).** The `xi = 2` row above: with
   `c = Gc/(pi b)`, damage starts at `H_c = 2 Gc/(pi b a1)` and
   `f''(0; H_c) = 2 Gc/(pi b) (2 (a1 - m - a2) - 1)`. Below the floor the result is not the
   cohesive law the preset names. Validation fails, naming the largest admissible
   `b = 4 l_ch/(pi a1_min)`; the override applies as above.
2. **Advisory, `b <= l_ch/4` (a warning).** When the floor holds but `b > l_ch/4`
   (`a1 < 16/pi`, about 5.09). Published PF-CZM results use `b` between about 0.1 and 0.38 of
   `l_ch`; length-scale insensitivity is not established for a larger `b`.
3. **Resolution, `h <= b/5` (a warning).** Checked when the manager reads the mesh: `h` is the
   smallest element characteristic length of the material's elements (`V / A_max`, halved on
   HEX20 and TET10, the measure of the explicit CFL estimate). The papers use `h` between `b/5`
   and `b/10`. The check is necessary, not sufficient: a graded mesh can be coarse where the
   crack runs while its finest element passes.

| law | `m` | `a2` | floor `a1 >=` | `b_max / l_ch` |
|---|---|---|---|---|
| `wu_pfczm` `linear` | 2 | -1/2 | 2 | 0.637 |
| `wu_pfczm` `exponential` | 2.5 | `2^(5/3) - 3` | 3.175 | 0.401 |
| `wu_pfczm` `cornelissen` | 2 | 1.3868 | 3.887 | 0.328 |
| `zhang_spall_pfczm` | 2.5 | 0.1748 | 3.175 | 0.401 |

Wu and Nguyen, "A length scale insensitive phase-field damage model for brittle fracture",
J. Mech. Phys. Solids 119 (2018) 20-42, eq. (2.39), give `a1 >= 3/2` (`b <= 8 l_ch/(3 pi)`) for
the convexity of the degradation function of the linear law; the floor is stricter because the
crack geometric function `alpha = 2d - d^2` is concave, and for the linear law it is `a1 = 2`,
the case `omega = (1-d)^2` (Wu, J. Mech. Phys. Solids 103 (2017) 72-99, Remark 3.4, where the
localization band keeps a constant width).

The moduli are those the build calibrates with: `E` and `K = E/(3(1-2nu))` of the isotropic
`Elastic` block, and for `zhang_spall_pfczm` the EOS tangent `rho0 C0^2` unless
`volumetric_tangent: elastic_bulk` or the card is a GTN card. The floor and the advisory are
`SimConfig` checks (a `MaterialConfig` validated alone is not checked); the data and messages
come from `ticonstit.PFF.normalize_pf_params.pf_onset_convexity` (with `pfczm_length_scale`
for the presets) and `pfczm_resolution_message`.

Because `xi` is fixed by the preset, everything that reads `xi` sees the right family: the
`history` + `phi_solver.type: cg` warning (AT1 and PF-CZM can leave [0, 1] in the linear
increment; use `fista`, `pdas_cg`, `pdas_vi` or `hybrid`), the initial-damage family check
and the forward-Euler reaction floor.

## Routes

The presets only change `UniPF_Frac.Params`, which every phase-field route reads through the same
builder (`ticonstit.Mat_Obj_builder._build_pf_models`):

| route | integrator | preset check |
|---|---|---|
| quasi-static, degraded elastic (`disp_pf`), history or damage-solver stagger | `FE_integrator_Disp_PF_Elastic.MechanicalPFIntegrator` | references below |
| quasi-static, plastic (`disp_pf`) | `FE_integrator_Disp_PF_Plastic.MechanicalPFIntegrator` | bit-identical to the hand-set `canonical` card |
| explicit dynamics, forward-Euler damage (`vpf`) | `MechanicalVPFIntegrator` + `ViscoplasticPFIntegrator` | bit-identical to the hand-set `canonical` card |
| J2 / Johnson-Cook / power-law and coupled ASB + spall cards | `EVP_Uni.constitutive_model` | builder coefficients checked |
| generalized GTN | `_build_generalized_gtn` (same `_build_pf_models`) | not exercised here |
| HEX8 and HEX20 | element-agnostic PF kernels | — |

## Verification

`apps/tifem/tests/integration/pff/test_pf_family_references.py`:

- `at2_miehe`: a homogeneous cube in hydrostatic tension at `nu = 1/3` (`K = E`), where the spall
  drive `K/2 <tr eps>+^2` is the whole elastic energy. The response is the 1-D AT2 bar: peak mean
  stress `(9/16) sqrt(E Gc/(3 ell))` at `tr eps = sqrt(Gc/(3 E ell))`, and the whole curve
  against a NumPy integration of the irreversible homogeneous AT2 evolution (relative tolerance
  `1e-6`).
- `wu_pfczm` (linear): a bar in simple shear, a 1-D problem with modulus `mu` (the ASB drive
  `s:s/(4 mu)` is the whole elastic energy), for two values of `ell` at `h = ell/10`.
  Damage starts at `H = ft^2/(2 E)`, i.e. at the shear stress `ft sqrt(mu/E)`: the last
  undamaged load step lies at or below it and the first damaged one within 0.1 % above it
  (the bracket is the root mean square of the two element stresses around the nodal phase
  field, since a small self-equilibrated nodal force pair raises one element by 1 % to fix
  where the crack starts). A fully broken band (a displacement jump of `2 w_c` across one
  element, `w_c = 2 Gc / tau_c`) has the crack functional `Gc (1 + h/(pi ell))`, `Gc` for the
  band plus the broken element itself, to 0.6 % at both `ell`.
- Gap: no test integrates the end work over a full softening run of the bar (dissipated work
  = `Gc` along the path). The alternate-minimisation stagger needs several hundred passes per
  step on the softening branch, which is too slow for the suite; the band-energy check above
  covers the fully broken state only.

`apps/tifem/tests/integration/pff/test_pf_family_route_equivalence.py` checks that a preset card
runs bit-identically to the `canonical` card with the derived coefficients on the explicit
forward-Euler and the implicit plastic routes (an equivalence check, not a reference).

## Differences from tifft

tifem and tifft share the normaliser and the spelling of `model`, `xi`, `ft` and `softening`.
tifem keeps `zhang_spall_pfczm` (with `Gf`, `b`) and does not have tifft's `smeared_cohesive`
or `ell_axes`.

## Tension/compression splits (experimental)

`PF_model.pf_type` selects the drive, `PF_model.mechanical_degradation` what the damage degrades:

| value | drive `psi+` (`pf_type`) | stress (`mechanical_degradation`) |
|---|---|---|
| `spectral` (Miehe) | `lam/2 <tr eps>+^2 + mu sum <eps_a>+^2` | `g sigma+ + sigma-` from the principal strains |
| `modal_amor` | energy of the open stiffness modes | traceful modes degraded when open, traceless always; Amor on an isotropic stiffness |

Both are experimental (schema markers on `pf_type`, `mechanical_degradation`,
`physics.damage.pf_type` and `params.dev_degradation_beta`; see `../api/stability.md`): the config
needs the top-level `allow_experimental: true`, and a run that uses them warns once and lists
them in `run_metadata.json`. Rules:

- `modal_amor` is a matched pair: `pf_type` and `mechanical_degradation` both `modal_amor`, so
  drive and stress come from one decomposition (`sigma = d psi / d eps`). tifft's
  `allow_split_mismatch` escape is deliberately not offered: a mismatched pair breaks that
  identity and has never been used.
- `pf_type: spectral` with `mechanical_degradation: isotropic` is the hybrid formulation
  (spectral drive, `g C` stress), as in tifft.
- `params.dev_degradation_beta` (modal-Amor pair only) degrades the traceless modes with
  `g_dev = kappa + (1 - kappa) omega^beta` from the same phase field; the drive then weights the
  traceless energy by `omega_dev'/omega'` at the current damage (lagged within a phase solve).
- `physics.damage.pf_type` must name the same drive (or be absent); the splits use the spall
  channel (one damage field).
- The split takes no `drive` block.

Implemented envelope: quasi-static, `small_strain`, `type: Elastic` with an isotropic `Elastic`
block, f64, no eigenstrain, on the degraded-elastic phase-field integrator
(`FE_integrator_Disp_PF_Elastic`, any element type including HEX8 and HEX20), with the
`history` or `damage_solver` stagger. Refused: total- or updated-Lagrangian kinematics, explicit
and implicit dynamics (explicit VPF), plastic, GTN, EOS, hyperelastic, anisotropic or oriented
materials, and `pf_type: coupled`. Since tifem's anisotropic `Elastic` is total-Lagrangian only,
the anisotropic modal-Amor split (supported in tifft) is not reachable in tifem.

The splits also run on several ranks; see `entrypoints.md`, "Fracture on several GPUs".

Verification (`apps/tifem/tests/integration/pff/test_pf_split_references.py`): Gauss-point
stress, element tangent and drive against NumPy implementations of Amor and Miehe written from
the textbook energies (tension-, compression- and shear-dominated strains, with and without
`dev_degradation_beta`, and a heterogeneous random state), and a staggered hydrostatic-tension
run against the homogeneous AT2 curve. The anisotropic modal split is covered at point level by
ticonstit (`libs/ticonstit/tests/unit/pff/test_modal_amor_split.py`,
`test_modal_amor_split_degradation.py`, `test_elastic_spectral_damage.py`).

### Not Amor: `deviatoric_spall_closure: mean_stress_unilateral`

The `mean_stress_unilateral` closure (formerly `amor_tension`, still accepted as a deprecated
alias that is stored and dumped under the new name; plastic routes only: ticonstit `EVP_Uni` /
`GTN_Uni` return maps) is not the Amor split. With one spall field it gives `sigma = wt sigma_eff` in tension and
`sigma = sigma_eff` in compression (`bricks/damage_coupling.py`: `ws (wt Ht + Hp)` on the deviator,
`wt Ht + Hp` on the mean stress), switching on the trial mean stress; Amor keeps the deviator
degraded in compression, `sigma = g 2 mu e + K <tr eps>- I`, and switches on `tr eps`. The spall
drive is `K/2 <tr eps>+^2` without the deviatoric energy that Amor's `psi+` carries. In short:
it restores the deviator fully in compression, switches on the trial mean stress, and has no
deviatoric term in the drive. The degraded-elastic route has no return map, so the schema
refuses the closure there (a config without a `Plastic` card or GTN damage); use the
`modal_amor` or `spectral` split instead.

## Discrete energy, residual and tangent (tifem)

Within one phase-field solve the drive `H_g` is frozen at the Gauss points (read at the
mechanical damage `Phi`). The residual `PF_R` is then the exact gradient of one discrete
energy and the tangent `PF_K` its Hessian, for every law of the family:

    E(phi) = sum_e sum_g w_g Vol0_g [ f_g(phi) + (k0 / 2) |grad phi(X_g)|^2 ],
    f(d; H) = Gc/(c_alpha ell) alpha(d) + (1 - kappa) omega(d) H,   k0 = 2 Gc ell / c_alpha.

- HEX8, Tet4, Tet10 (consistent quadrature): `f_g = f(phi(x_g); H_g)`, so
  `R_i = sum_g w_g Vol0_g N_i f'(d_g) + k0 (B^T grad phi)_i` and
  `K_ij = sum_g w_g Vol0_g N_i N_j f''(d_g) + k0 (B^T B)_ij`.
- HEX20 (reaction at the nodes): serendipity HEX20 has `int N_i dV < 0` at its corners, so the
  consistent reaction load `int a0 N_i dV` (`a0 > 0` for AT1 and PF-CZM) would push the corner
  nodes into damage at zero drive under the `d >= 0` box. HEX20 uses
  `f_g = sum_i W_gi f(phi_i; H_g)` with the positive HRZ weights `W_gi = N_i^2 / sum_j N_j^2`.
  With `m_i = sum_g w_g Vol0_g W_gi > 0` and `Hbar_i = sum_g w_g Vol0_g W_gi H_g`:
  `R_i = m_i Gc/(c_alpha ell) alpha'(phi_i) + (1 - kappa) omega'(phi_i) Hbar_i + k0 (B^T grad phi)_i`
  and the reaction part of `K` is diagonal,
  `K_ii += m_i Gc/(c_alpha ell) alpha''(phi_i) + (1 - kappa) omega''(phi_i) Hbar_i`.
  The gradient term stays consistent.
- The phase field lives on the reference configuration: `X` are the reference positions
  (`get_el_pos`, never updated), gradients are taken with respect to `X`, and `Vol0` is
  `det J` of the reference map, in `PF_R`, `PF_K` and `E` alike.
- Combined dual-damage coupling evaluates `omega` at `d_c = 1 - (1 - d)(1 - d_o)` and scales
  `s0` by `(1 - d_o)` (`(1 - d_o)^2` in the tangent), at the Gauss points or, on HEX20, at the
  nodes.

`K` takes `alpha''` and `omega''` from `UniPF_Frac` (`ddalpha`, `ddomega`), not from a difference
quotient, so it is the Hessian to round-off for PF-CZM too. The unit test
`apps/tifem/tests/unit/pff/test_pf_reaction_lumping_hex20.py` checks `R` against difference
quotients of `E`, and `K` against those of `R`, on distorted elements of every type for AT1, AT2
and PF-CZM.
