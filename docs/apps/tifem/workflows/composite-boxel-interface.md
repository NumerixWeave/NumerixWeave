# Composite boxels with a Chen (2021) cohesive interface

> **Experimental.** The `composite_boxel` block needs `allow_experimental: true`; a run that
> uses it warns once and records it in `run_metadata.json`. It may change in any minor release
> (see [API stability](../api/stability.md)).

A *composite boxel* is a voxel HEX8 element cut by one plane between two phases. tifem runs it
with ticonstit's surface-jump laminate (`ticonstit.CompositeLocalCZM_ti.LocalCZMDeviceSolver`):
at every Gauss point the element strain `eps_bar` is split into the two phase strains and a
displacement jump `s` on the plane,

    eps_bar = f_plus eps_plus + f_minus eps_minus + a_Gamma sym(s (x) n),
    (sigma_plus - sigma_minus) n = 0,   sigma_plus n = t(s, z_n),

where `a_Gamma = A_cut / V_element` (1/m) is the cut area density and `t` is the frictionless
Chen (2021) traction-separation law at the committed interface damage `z_n`. The element
stress is the volume average `f_plus sigma_plus + f_minus sigma_minus`; the consistent tangent
is ticonstit's condensed `C_alg`. Pure elements keep their phase's elastic card. tifem gathers
the strains, launches the solve and assembles force and tangent; it holds no constitutive code.

The perfect-bond limit of the same laminate (no interface compliance, no damage) is demo 27,
which fills `Elastic.model: field` instead.

## Chen (2021) law

Per interface: normal and shear strengths `t0n`, `t0t` (Pa), fracture energies `GIc`, `GIIc`
(J/m²) and a shape parameter `eta_shape` in (0, 1):

- stiffness `K = t0² / (2 (1 - eta_shape) Gc)` per mode, onset `s0 = t0 / K`, full separation
  `sc = 2 Gc / t0`;
- opening measure `q = sqrt((<s_n>/s0n)² + (s_t/s0t)²)`; damage `z = max(z_n, (q - 1) / (eta q))`
  once `q > 1`, so under one mode the envelope softens linearly from `t0` at `s0` to 0 at `sc`;
- tension and shear are degraded by `(1 - z)`; compression keeps the full normal stiffness;
- unloading follows the secant to the origin, and `z` never decreases.

The tangent of the softening branch is unsymmetric, so the Newton-Krylov inner solver must be
`gmres`, `gmres_fused`, `fgmres` or `bicgstab`.

## Inputs

1. A fine phase-label image (phases 0–3) and tiprpo's writers:
   `tiprpo.pre.microstructure.composite_boxel_mesh.composite_boxel_hex8_mesh` gives the voxel HEX8
   mesh (one element per block of fine voxels; regions are the runtime ids: pure phase `p` is
   region `p`, the pair `(i, j)` is region `4 + pair code`, three or more phases region `10`) and
   the per-element geometry (`kind`, plus fraction, ComBoNormal normal, `a_gamma`).
   `write_voxel_hex8_mesh` and `write_composite_boxel_geometry` write them.
2. One isotropic `Elastic` card per phase, claiming that phase's region.
3. The `composite_boxel` block:

```yaml
allow_experimental: true
materials:
  - {id: 0, regions: [0], type: Elastic, Elastic: {E: 100.0e9, nu: 0.3, rho: 2000.0}}
  - {id: 1, regions: [1], type: Elastic, Elastic: {E: 40.0e9, nu: 0.25, rho: 1500.0}}
composite_boxel:
  geometry: meshes/geometry.npz      # relative to the working directory, like mesh.file
  interface:                         # tifft's composite_boxel.interface card
    model: chen2021
    t0n: 30.0e6
    t0t: 40.0e6
    GIc: 100.0
    GIIc: 150.0
    eta_shape: 0.99                  # default
    mu_interface: 0.0                # default; must be 0 (frictionless)
    residual: nonlinear              # default; tifft's condensed_linear is refused
    bulk_coupling: none              # default; constituent_degradation is refused
solver:
  mechanical: {type: newton_krylov, linear_solver: gmres}
```

The `interface` keys, types and defaults are those of tifft's `composite_boxel.interface`
block, so one card runs in both apps. `geometry` is tifem's own key.

## Scope and refusals

Quasi-static, small strain, full-integration 3-D HEX8, f64. Refused with the reason in the
message: dynamics, finite strain, other element types or reduced integration, f32, bulk damage
(phase field, erosion, GTN), thermal or eigenstrains, symmetric Krylov solvers, inelastic or
anisotropic phase cards, a card claiming a pair region, `condensed_linear`,
`constituent_degradation`, and the `block_jacobi`, `additive_schwarz` and `hp_multigrid`
preconditioners (built for a symmetric positive definite operator; use `diagonal`, whose
composite-boxel contribution is `|K_ii|`, or `none`); at build time a missing geometry file, a
geometry file that does not match the mesh (element count, any element's region, an element
size other than the scaled mesh's, or an element away from the grid cell its id names), a mesh
with more than one element block, compact field storage, elements with three or more phases, a
pair element with a phase fraction below 1e-3, and a pair whose phase has no card.

Supported and tested: the schema-default Newton-Krylov settings (Armijo line search,
Eisenstat-Walker forcing term) and `tangent_update_freq: per_step`, several pairs of phases
with tiprpo's `pairs` override of the plus side, nodal `traction` and `body_force` loads, and
`output.format: vtu` (the interface fields become cell averages and Gauss-point clouds). Checkpoints can be written, but a restart is refused
because the interface damage is not in the checkpoint.

### Limits

- **Stress locking.** The interface lives inside the elements, and an element's strain field
  cannot separate the two sides of a plane that is oblique to it. After full separation of an
  oblique plane the cut elements keep carrying the stress components parallel to the plane:
  demo 28 still carries 10.9 to 13.4 MPa mean axial stress at z = 1 everywhere, rising at 16.6 %
  of the intact stiffness on reloading, with internal stresses above the interface strengths.
  Results after separation of an oblique plane are therefore not a physical crack response. A
  plane normal to the load (aligned with element faces in the stacking direction) separates
  completely: the stress drops to zero and the dissipated energy equals `A_cut Gc`.
- A step whose global Newton fails is handled by the usual step-failure rules of the
  quasi-static strategy (`solver.time.cutback`); without cutback the run stops with the error.

## State, transaction and outputs

The interface state lives at the eight Gauss points of every pair element. Each local solve
starts from the committed damage and jump and never writes them; they change only when a load
step converges. A rejected Newton trial therefore leaves nothing behind, and with
`solver.time.cutback` the step is retried with a smaller increment. A Gauss point whose local
Newton fails raises a device flag that the strategy reads with the residual norm, which rolls
the step back.

Output fields (`output.fields`): `interface_z` `(n_elem, 8)`, `interface_s` and
`interface_traction` `(n_elem, 8, 3)` (global frame; m and Pa), zero on elements without an
interface, next to the usual `stress` and `strain`.

## Verification

- Material point: one oblique-cut element under a homogeneous strain path into softening,
  unload and reload matches ticonstit's host oracle (stress 7.5e-15, damage 3.3e-16, tangent
  1.5e-15 relative); the element tangent matches central differences of the force (3.0e-10).
- Laminate column, plane normal to the bar: a never-opening interface reproduces the
  perfect-bond laminate (1.1e-11, the interface compliance `1 / (K Phi)`) and the closed form
  with that compliance (1.1e-15); mode I and mode II paths through softening, unloading and
  reloading follow the serial-laminate closed form to 1e-14 of the strength.
- Energy balance: a plane normal to the bar loaded in mode I to complete separation
  dissipates `A_cut Gc` (8.9e-16 relative).
- Newton converges quadratically on a mixed-mode interface (orders 1.9 after the first
  iterate of the step that crosses the strength).
- tifem's Gauss-point strains run through tifft's local-CZM record from a cold start give
  tifem's stress and damage: both apps parse the card into the same law, and the local
  solution does not depend on the warm start along this path.
- Against a tifft FFT solve (`UnifiedSimManager`, rotated scheme with native Nyquist handling,
  CPU f64) of the same laminate with the same card, loading three steps past the peak and
  unloading three steps: the homogenised stress, damage and opening agree to 1e-14 to 1e-13 at
  every step (bound 1e-10, the local-solve tolerance). For a laminate whose plane is normal to the stacking direction the
  FEM-against-FFT discretisation error is zero, so this checks the implementation, not a
  discretisation (tifft 0.2.1 or later: earlier releases did not commit the interface damage
  of a deck without bulk damage, which healed on unloading). An oblique plane is not covered.

Tests: `apps/tifem/tests/integration/elements/test_composite_boxel_material_point.py`,
`apps/tifem/tests/integration/manager/test_composite_boxel_route.py`,
`apps/tifem/tests/integration/manager/test_composite_boxel_geometry_binding.py`,
`apps/tifem/tests/unit/config/test_composite_boxel_config.py`,
`tests/cross_package/test_composite_boxel_tifem_tifft_local_record.py`,
`tests/cross_package/test_composite_boxel_tifem_tifft_fft_laminate.py`.

## Demo

`examples/fem/demos/28_composite_boxel_chen_interface`: an 8 x 2 x 2 mm two-phase bar cut by an
oblique plane, pulled past the interface strength, unloaded and reloaded.
