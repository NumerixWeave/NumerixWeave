# F-bar for the fully integrated HEX8

The fully integrated HEX8 (`mesh.element_type: hex8`, `mesh.integration: full`, 2x2x2 Gauss)
gives every Gauss point its own volume change `J = det F`. Under near-incompressible response
(isochoric plastic flow, `nu -> 0.5`) the eight GP dilatations cannot all follow a
divergence-free motion, so the element locks and the per-GP pressure checkerboards. On the
explicit impact demo `fem/12` the checkerboarded tension drives spurious spall in the
compressive impact zone.

`mesh.volumetric: fbar` replaces each GP's volume change by one element dilatation `J_bar`
(de Souza Neto, Peric, Dutko and Owen 1996):

```yaml
mesh:
  element_type: hex8
  integration: full
  volumetric: fbar          # default: standard
  fbar_jbar: centroid       # or volume_average (default: centroid)
```

## Formulation

At every GP `F_bar = (J_bar / J)^(1/3) F`, so `det F_bar = J_bar` and the isochoric part is
the GP's own. `fbar_jbar` picks `J_bar`:

- `centroid`: `J_bar = det F(xi = 0)`;
- `volume_average`: `J_bar = v / V0 = sum_g w_g J0_g J_g / sum_g w_g J0_g`.

**Rate seen by the return.** The explicit VPF return is corotational (Hughes-Winget mid-point
rate `D`, rotation `R_half`). From `F_bar`,
`L_bar = L + (1/3)(tr D_bar - tr D) I`, so the spin and `R_half` are unchanged and

```
D_bar = dev D + (1/3) tr D_bar I,   tr D_bar = d ln J_bar / dt = sum_a g_bar_a . v_a
```

in the same mid configuration as `D`, with `g_bar_a` the element dilatation gradient
(`grad_x N_a(0)` for the centroid, the current-volume mean of `grad_x N_a` for the average).
ticonstit's `Closest_Point_Projection_eff` / `CPP_EOS_eff` receive `D_bar`. The return
still starts from the archived effective stress and degrades once (lesson L20261105-hgh1).

**Volume readers.** Everything that reads the volume ratio reads `J_bar`
(`MechanicalVPFIntegrator._volumetric_J`, plus the spall drive):

| Site | standard | fbar |
|---|---|---|
| EOS pressure `CPP_EOS_eff(..., J_np1)` | `det F` | `J_bar(n+1)` |
| EOS energy path integral (`eos_energy: full`) | `ln det F` at n, n+1 | `ln J_bar` at n, n+1 |
| drive accumulator `J` (`W_p_dev`, `W_p_vol_tensile`) | `det F` | `J_bar(n+1)` |
| spall drive strain (`K/2 <ln J>+^2`, `eos_energy: cold`) | `ln det F` | `ln J_bar` |
| hypo-elastic pressure rate | `tr D` | `tr D_bar` |
| `Sim.Strain` (Green-Lagrange output) | `E(F)` | `E(F_bar)` |

**Internal force.** The variationally consistent force, with `P_bar = J_bar sigma F_bar^-T`
and `delta F_bar = (J_bar/J)^(1/3) [delta F + (1/3)(delta J_bar/J_bar - delta J/J) F]`, is

```
P_bar : delta F_bar = J_bar [ s : grad_x delta u + p delta J_bar / J_bar ]
f_a = sum_g w_g J0_g J_bar s_g grad_x N_a(g)  +  [ sum_g w_g J0_g J_bar p_g ] g_bar_a
```

(`s = dev sigma`, `p = tr sigma / 3`, all at `u_(n+1)`). The per-GP pressures reach the
nodes only through their element resultant on `g_bar`, so a pressure checkerboard cannot
load the mesh. For a homogeneous deformation `J_bar = J`, `g_bar = grad_x N` and the sum is
the standard `(B + B_NL)^T S` (patch test, with the caveat under "Known limitation" for
`centroid`). Assembly is in the integrator float type (f64).

## Envelope

Accepted: `hex8` + `full`, `formulation: total_lagrangian`, `analysis_type: explicit_dynamic`
with phase-field damage enabled (the `MechanicalVPFIntegrator` route; any `pf_type`, EOS
optional), `optimization.ti_type: f64`.

Refused by `SimConfig` with a reason:

- other elements (`hex20`, `tet4`, `tet10`), `integration: reduced` (with or without
  `hourglass_control`), a `cohesive_block`;
- `formulation: small_strain` (its `tr eps` drive and `exp(tr eps)` EOS are not routed);
- `quasi_static` and `implicit_dynamic`: the F-bar tangent is non-symmetric, so an implicit
  route needs that tangent and a GMRES Newton-Krylov solve; neither is wired;
- explicit dynamics without phase field (the explicit plastic route has no F-bar), GTN;
- `ti_type: f32`; `fbar_jbar` without `volumetric: fbar`.

## Verification

`apps/tifem/tests/integration/pff/test_fbar_hex8.py` (one pytest process for tifem):

- patch test on a distorted 2x2x2 block (a single interior node) under a uniform yielding `F`
  (with and without EOS): both `J_bar` choices reproduce the standard force, stress, strain
  and PEEQ to rounding and leave interior nodes unloaded. This holds for `volume_average` on
  any mesh and for `centroid` on meshes of parallelepipeds; see "Known limitation" below;
- random displacement field: uniform per-element GP pressure, `det(2E + I)^(1/2) = J_bar`,
  and the assembled force equal to an independent numpy evaluation with a finite-difference
  `d ln J_bar / du`;
- plane-strain thick cylinder (b/a = 2), static by Newton on the explicit internal force:
  elastic `nu = 0.4999` bore pressure standard 13.3x Lame, F-bar within 1e-4 of Lame; J2
  perfectly plastic at 5 % bore strain, standard +11.6 % above the Mises limit pressure,
  F-bar within 0.03 %;
- free elastic vibration (`nu = 0.45`): kinetic energy plus internal work stays within 2 % of
  its initial value with no growth, every mode;
- impact bar (JC, -200 m/s onto a wall): F-bar's per-element GP pressure is uniform to
  rounding where the standard element checkerboards.

`apps/tifem/tests/unit/config/test_fbar_schema.py` covers the knob and each refusal.

## Notes

F-bar removes the pressure checkerboard, not the kinematic one: GP-level volume oscillations
with zero element dilatation are resisted by the deviatoric stiffness only, and their per-GP
`ln det F` spread is somewhat larger than with the standard element. The spread is not
harmless: the corotational return takes each point's rate of deformation from that point's
own mid-step Jacobian (only its trace is replaced by the element's), and the internal force
uses the point's `F^-1`. Both blow up as the point's `det F` goes to zero. A live point with
`det F <= 0` (at the end of the step or at the mid-step configuration) is skipped, and the run
stops with an error naming the element, the point and its `det F`, unless
`damage.erosion.min_jacobian` erodes the element at the end of that step.
`Sim.Strain` stores `E(F_bar)`, so post-processing that needs the per-GP `det F` must
recompute it from the displacements.

## Known limitation

With `fbar_jbar: centroid` (the default) the element passes the patch test only on meshes
whose cells are parallelepipeds. On a distorted mesh the centroid dilatation gradient is not
the mean of `grad_x N`, so a uniform state leaves a residual force at interior nodes. On a
3x3x3 block with moved interior nodes the largest interior residual is 4.8e-3 of the largest
nodal force, against round-off (7e-16) for `volume_average`. The 2x2x2 block of the test
above has one interior node, where the error cancels. On distorted meshes prefer
`fbar_jbar: volume_average`; box meshes are unaffected.

Of the shipped demos, FEM demos 01 and 12 use `centroid`. Demo 12's box mesh is
unaffected. On the Taylor-impact mesh of demo 01 the residual cancels at interior nodes and
is 4.4e-3 at surface nodes.

## Limits

With a phase field that degrades the deviatoric stiffness (the ASB driver of the coupled
spall + shear model), the Gauss-point dilatation modes at constant element dilatation lose
the only resistance they have as the shear damage approaches 1. In the 3-D expanding shell
(demo 26, `config_3d_fbar.yaml`) single points at the inner-surface roots of the shear bands
collapsed and inverted (point `det F` down to -1.85, alternating inside the element) while
the element dilatation stayed at 1.00; their plastic strain ran away (41 against 3 to 5
elsewhere) and the run stalled at 1.84 us. On that route F-bar needs
`damage.erosion.min_jacobian`; the one-point HEX8 with `mesh.hourglass_control` is the tested
choice for demo 26.
