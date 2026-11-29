# EOS internal energy and the spall drive's EOS energy

Two knobs on the explicit VPF route carry "EOS energy" in their name. They are independent.

| | `materials[].EOS.energy` | `PF_model...spall.drive.eos_energy` |
|---|---|---|
| values | `plastic_work` (default), `full` | `full` (default with plasticity), `cold` (default without plasticity; without an EOS the drive is the elastic `K/2 <ln J>+^2`) |
| what it sets | the internal energy `E` (per reference volume) the Mie-Grüneisen pressure `p(chi, E)` reads | the tensile volumetric energy `psi+_vol` the spall phase field is driven by |
| where | ticonstit `EVP_Uni._CPP_EOS_eff_impl` (`CPP_EOS_eff` / `CPP_EOS_eff_full`) | ticonstit `PFDrive`, accumulated by tifem `PFDriveAccumulatorMixin` |
| stored in | `Sim.E_int_eos` | `Sim.psi_vol_eos_full` (`full`); closed form (`cold`) |

## `EOS.energy`

The return computes the pressure from the kinematic `J_n+1` (`chi = 1/J_n+1 - 1`) and
`E_n+1`:

* `plastic_work`: `E_n+1 = E_n + dQ` with `dQ = chi_TQ J_n+1 ws sigma_y,eff d eps_p`, the
  dissipated part of the plastic work the carried deviator `ws s_eff` actually does
  (`chi_TQ` is `Physical.taylor_quinney`, `ws` the deviatoric degradation after the spall
  closure, 1 on an intact point). On an elastic path `E` does not change. A sheared-out point
  (`ws -> kappa`) flows almost for free and is barely heated: heating it by the undegraded work
  would add energy no work supplied, and `E` feeds the compressive pressure, which is never
  degraded, so a hot damaged point would push itself open.
* `full`: `E` also takes the volumetric work `-p dJ` (per reference volume, `dV/V0 = dJ`) of
  the pressure the material actually carries, trapezoidal:

  ```
  E_n+1 = E_n + dQ - 1/2 (p^c_n + p^c_n+1) (J_n+1 - J_n)
  p^c   = wt p  in tension (p < 0),   p  in compression
  p_n   = p(1/J_n - 1, E_n),   p_n+1 = A(chi_n+1) + Gamma(chi_n+1) E_n+1
  A = p(chi, 0),  Gamma = Gamma0 + a chi
  ```

  This is the stress convention of the return: the spall degradation `wt(d_t)` scales the
  tensile pressure and never the compressive one, and both trapezoid ends use this step's `wt`.
  `E` is therefore the first-law state of the damaged material: it changes only by the work
  actually done on the point and the heat dissipated in it, so a closed volumetric cycle at
  fixed damage returns `E` to its start, and a spalled point pulled in tension gains only `wt`
  of the intact tensile work.

  Because `p_n+1` depends on `E_n+1`, the update is implicit. The Mie-Grüneisen pressure is
  affine in `E`, so each pressure branch (`c = wt` in tension, `c = 1` in compression) has a
  closed form (`EOS_functions.full_energy_update`):

  ```
  E_c = (E_n + dQ - 1/2 (p^c_n + c A_n+1) dJ) / (1 + 1/2 c Gamma_n+1 dJ)
  ```

  The end pressure of either branch is `(A + Gamma R) / (1 + c Gamma dJ / 2)` with
  `R = E_n + dQ - p^c_n dJ / 2`, so while the denominators are positive (they are for every
  `c` in `[0, 1]` once the `c = 1` one is) both branches give the same sign: exactly one branch
  is consistent with its own sign assumption, and at `A + Gamma R = 0` both are, with the same
  `E`. The update keeps the compression branch when its pressure is `>= 0`, else the tension
  branch when its pressure is `<= 0`, and otherwise (a nonpositive denominator, or round-off at
  `p ~ 0`) takes the end pressure as zero, `E = -A / Gamma`. An intact point (`wt = 1`) and a
  step that stays in compression are bit-identical to the undegraded update. Across a sign
  change in one step the trapezoid uses the start pressure on its own branch and the end
  pressure on its own, with no sub-step at `p = 0`.

  `J_n` comes through the same volumetric seam as `J_n+1` (`_volumetric_J`: the GP `det F`,
  `J_bar` under F-bar, the element mean on the one-point HEX8).

`El_Temp` heats by the same degraded plastic work (`chi_TQ ws s_eff : d eps_p` per current
volume) in both modes, so the Johnson-Cook thermal softening does not change with `EOS.energy`.
The PF shear drive does not read `E`: its plastic term is the undegraded work
`W_p_dev = int J sigma_y,eff d eps_p` (`ticonstit.PFF.pf_drive.plastic_work_dev_increment`), a
history of its own in `Sim.W_p_dev`, so the shear damage never throttles its own drive. `full`
is accepted on the explicit VPF route only; other routes do not consume the EOS and refuse it
(`_check_eos_energy_route` at operator construction, and the drive accumulator's binding).

### One energy on every route

`Sim.E_int_eos` is the one internal energy per GP; the spall drive (`drive.eos_energy: full`)
reads it and never keeps its own.

* Explicit VPF route: the mechanics carries the EOS, so the EOS return writes `E_int_eos`
  before the drive increment reads it (`EOS.energy` as above).
* Implicit plastic PF route: the mechanics does not carry the EOS, and tifem's
  `PFDriveAccumulatorMixin` builds `E_int_eos` from its archive `E_int_eos0` by the same rule
  as `EOS.energy: plastic_work`: `chi J ws sigma_y,eff d eps_p` per reference volume, with `ws`
  after the spall closure evaluated at the mechanics' effective mean stress and `J = exp(ln J)`
  of the step's end (`exp(tr eps)` on small strain). For the same strain and damage history
  the two routes give the same `E` wherever the two closures see the same sign of the mean
  stress (the implicit closure reads the elastic `K tr eps`, the EOS return the EOS pressure at
  the start-of-step energy). The accumulator refuses what this rule does not cover:
  `EOS.energy: full`, plastic flow with a volumetric part, and an EOS drive on a live-state route
  without the EOS stress.

## Two-owner explicit full-energy fixtures

The grouped explicit total-Lagrangian VPF route supports two distinct linear-Hugoniot
Gruneisen cards with common reference density and sound speed. Both owners share one
isotropic Johnson–Cook matrix, the physical card, and the explicit Zhang spall law.
The checked route uses f64 global storage and standard full-integration 3D HEX8.
Energy and stress start at zero. Each owner advances its internal energy and tensile
drive from its own EOS and the shared strategy restores state after a rejected attempt.
The constitutive return rejects nonpositive or nonfinite active compression and
energy denominators before publishing that owner's state.

The prescribed dilatational and yielded uniaxial fixtures check separate pressure and
energy histories, assembly, and a checkpoint read with reordered owners. The yielded
fixture also checks the plastic heat balance and retry. These fixture cases leave
authored unequal initial energy, free-wave response, implicit full-energy EOS, and
GPU execution unqualified.

## `drive.eos_energy`

Unset, it resolves in ticonstit `resolve_pf_drive_spec`: `full` when the material also has
plasticity (every tifem EOS material carries a `Plastic` block, so this is the tifem default),
`cold` otherwise. An explicit value always wins. Plastic heating raises the Grüneisen thermal
pressure, so a heated point sits at `J > 1` with `p >= 0`; `cold`, a function of `J` alone,
reads that dilatation as tensile energy (on fem/01's heated rim 9 MJ/m³ where `full` gives
0.9 MJ/m³, lesson L20261107-tkzt). `full` needs a mechanics route that accumulates the path
integral: the explicit VPF route and the implicit plastic PF route do; any other route refuses
it at operator construction (`eos_energy: cold` is the way out).

* `cold`: `psi+_vol = K_vol (ln J + 1/J - 1)` for `J > 1`, the tensile cold curve at the
  calibration modulus; it does not read `E`.
* `full`: the path integral `psi+_vol = -int H(-p) p d ln J` of the full EOS pressure (Zhang 2023
  eq. 19), midpoint in `ln J` with the end-of-step `E` (`EOS_functions.tensile_energy_increment`).
  (Zhang 2023 numbering: eq. 18 is the split `psi = psi+_vol + psi-_vol + psi_dev`, eq. 19 the
  integrals `psi±_vol = -int H(∓p) p dV/V` and `psi_dev = int s : d eps`.)

The two interact only through `p(chi, E)`: with `drive.eos_energy: full`, `EOS.energy: full`
changes the energy at which the drive evaluates its pressure, hence the spall drive; with
`cold` (or the elastic drive) the drive does not depend on `EOS.energy`, which then changes
only the pressure, hence the stress and the wave. The drive always integrates the intact
(undegraded) tensile pressure law, evaluated at the actual `E` of the damaged point. On a spalled
point in tension that `E` is lower than the intact material's would be (the point did only `wt`
of the tensile work), so the thermal pressure is lower and the tensile drive slightly larger:
at fixed `d_t = 0.99` (SS304L, material point in uniaxial strain) the drive is 0.6 % above the
value with the intact tensile work in `E` at `J = 1.01`, for elastic and plastic paths and
after a compression to `J = 0.9`, and 0.3 % at `J = 1.005` after a compression to `J = 0.97`;
the change grows with the tensile strain.

Tests: `libs/ticonstit/tests/integration/evp/test_cpp_eos_eff_energy.py` (closed-form
compression energy, the implicit trapezoid and its second-order convergence, `plastic_work`
unchanged); `libs/ticonstit/tests/integration/evp/test_cpp_eos_eff_full_carried_pressure.py`
(`full` with spall damage: a closed tension cycle balances the carried-pressure work, steps
across `p = 0` in both directions, `wt = 1` and compression unchanged, the branch selection);
`libs/ticonstit/tests/integration/evp/test_cpp_eos_eff_first_law.py` (heating by the degraded
work, the shear drive's undegraded increment, a closed strain cycle at `d_s = 0.99` that
dissipates); `apps/tifem/tests/integration/pff/test_eos_energy_route_equivalence.py` (the
implicit route's `E_int_eos` equals the EOS return's for the same history, and the binding's
refusals); `apps/tifem/tests/integration/pff/test_eos_damaged_layer_patch.py` (a hot,
sheared-out HEX8 layer under explicit dynamics stays bounded).
