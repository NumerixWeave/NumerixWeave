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
| `canonical` | `Gc`, `ell`, raw `xi`, `m`, `a1`-`a3`, `c_alpha` | 0, 1 or 2 | raw | raw (absent: 1) | raw (absent: 0) | raw (absent: 0) | raw (0: computed from `xi`) | stable |
| `at2_miehe` | `Gc`, `ell` | 0 | 2 | 2 | -1/2 | 0 | 2 | stable |
| `wu_pfczm` | `Gc`, `ell`, `ft`, `softening` | 2 | by softening | `4 E Gc/(pi ell ft^2)` | by softening | by softening | `pi` | stable |
| `zhang_spall_pfczm` | `Gf`, `ft`, `b`, `volumetric_tangent` | 2 | 2.5 | `4 K_vol Gf/(pi b ft^2)` | 0.1748 | 0 | `pi` | stable |

`wu_pfczm` softening laws: `linear` (default; `m = 2`, `a2 = -1/2`, `a3 = 0`), `exponential`
(`m = 2.5`, `a2 = 2^(5/3) - 3`, `a3 = 0`), `cornelissen` (`m = 2`, `a2 = 1.3868`,
`a3 = 0.6567`). With `a2 = -1/2, a3 = 0` the rational degradation of `at2_miehe` reduces to
`(1 - d)^2` exactly. `zhang_spall_pfczm` is Wu's exponential PF-CZM calibrated with the
volumetric modulus (`l_ch = K_vol Gf / ft^2`) instead of `E`.

Rules the schema enforces:

- `xi` is one of {0, 1, 2}. A preset fixes it (`at2_miehe` 0, `wu_pfczm` and
  `zhang_spall_pfczm` 2); setting another value is an error.
- A preset derives `m`, `a1`-`a3` and `c_alpha`; setting any of them with a preset is an error,
  because the normaliser would otherwise overwrite them silently. A dumped preset card omits
  them, so it parses again.
- `ft` belongs to `wu_pfczm` and `zhang_spall_pfczm`; `softening` to `wu_pfczm`; `Gf`, `b` and
  `volumetric_tangent` to `zhang_spall_pfczm`.
- `wu_pfczm` needs the scalar `E` of an isotropic `Elastic` block; an anisotropic or field
  stiffness has none and is refused.
- `canonical` without `a1` normalises to `a1 = 1`, so `xi = 1` alone is not the quadratic AT1
  law (`(1-d)^2` needs `a1 = 2`, `a2 = -1/2`).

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
