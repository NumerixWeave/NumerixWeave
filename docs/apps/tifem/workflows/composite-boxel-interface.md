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
   `write_voxel_hex8_mesh` and `write_composite_boxel_geometry` write them. For more than four
   materials, or plies of one material that touch, label bodies instead (see
   [Bodies and more than four materials](#plies-of-one-material-bodies)): the regions then
   follow the file's pair table.
2. One `Elastic` card per phase, claiming that phase's region: isotropic, or anisotropic
   (`model: anisotropic`, `C_voigt` in the material frame) with at most one `orientation`
   palette entry, the phase's fixed rotation (see [Anisotropic phases](#anisotropic-phases)).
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

### One card per pair of phases

With three or more phases, `interface` may instead be a list of cards, each with the keys above
plus `pair`: an unordered pair of phase ids (`[0, 2]` and `[2, 0]` name the same pair, the one
whose pair code tiprpo writes; region `4 + pair code` in a version-1 file), or `default` for
every pair the list does not name.

```yaml
composite_boxel:
  geometry: meshes/geometry.npz
  interface:
    - {pair: [0, 1], t0n: 30.0e6, t0t: 30.0e6, GIc: 100.0, GIIc: 100.0}
    - {pair: [1, 2], t0n: 45.0e6, t0t: 45.0e6, GIc: 200.0, GIIc: 200.0}
    - {pair: default, t0n: 60.0e6, t0t: 60.0e6, GIc: 300.0, GIIc: 300.0}   # optional
```

Each pair element runs with its own pair's card (the strengths, fracture energies, stiffness
and the local-solve tolerance `1e-10 min(t0n, t0t)` all follow it). A pair listed twice (in
either order), a second `default`, or a pair naming a phase id outside `0..32766` (tiprpo's
`MAX_PHASES`) fails validation (`[p, p]` is valid: the interfaces between touching bodies of phase `p`, see
[Plies of one material](#plies-of-one-material-bodies)). A pair present in the geometry file with neither its own card nor a `default` is
refused when the run is built, with the pair named, and so is a listed pair that no element of
the geometry joins (a card that would silently go unused usually hides a typo; an unused
`default` card is accepted). A single card is the same as a list holding
only a `default` card with the same keys, bitwise. tifft's `composite_boxel.interface` takes
the same list (experimental there too, with one `residual` and `bulk_coupling` for all cards),
but not yet `bodies` or `[p, p]`.

### Anisotropic phases

A phase may be anisotropic with one fixed orientation, for example the plies of a laminate:

```yaml
materials:
  - id: 0
    regions: [0]
    type: Elastic
    Elastic: {model: anisotropic, C_voigt: [[...6 rows...]], rho: 1600.0}   # material frame
  - id: 1
    regions: [1]
    type: Elastic
    Elastic: {model: anisotropic, C_voigt: [[...same rows...]], rho: 1600.0}
    orientation: {palette: [{input_form: axis_angle, axis: [0, 0, 1], angle: 1.5707963267948966}]}
```

Convention: `R` maps material to global coordinates; its columns are the material axes in the
global frame (`ticonstit.orientation`), so the global stiffness is
`C_ijkl = R_ia R_jb R_kc R_ld C^mat_abcd`. This is the convention of tifem's oriented
total-Lagrangian route (`S = R S_mat R^T`). Euler angles (`euler_xyz`) are extrinsic x-y-z,
`R = Rz Ry Rx`; `axis_angle`, `quaternion`, `two_vectors` and `explicit_R` give the same
matrix. Without `orientation` the rotation is the identity. The rotation is applied once, when
the run is built, by ticonstit's `ElasticAnisotropic` law; the pure elements of the phase use its
small-strain stiffness and the pair elements its 4-tensor, so both see the same rotated
stiffness. `C_voigt` is the tensorial (Pattern-1) Voigt matrix in the order 11 22 33 12 13 23.

Outside composite boxels `Elastic.model: anisotropic` still needs
`formulation: total_lagrangian`. One orientation per phase covers plies with uniform fibre
directions; an orientation that varies from element to element inside one phase is not
supported.

### Plies of one material: bodies

A phase is a material: one stiffness and one orientation. Two touching plies of the same
material, a `[0/0]` block, are one phase, so a phase-label image has no boundary between them,
and phase labels stop at four materials. Label bodies instead: tiprpo's
`composite_boxel_hex8_mesh(labels, block, h, body_phase=[...])` takes an image of body (ply) ids
`0..n-1` and the phase of each body, any number of phases (up to `MAX_PHASES = 32767`), and
writes geometry format version 2. Two touching bodies meet at the pair element of their phase
pair, also when both are of one phase `p` (`[p, p]`). The file's pair table lists the phase
pairs that occur, and the regions follow from it: pure phase `p` is region `p`, three or more
bodies region `n_phases`, pair code `k` region `n_phases + 1 + k`. Each pair element records its
two bodies. Cards are still one per phase (region `p` covers every body of phase `p`); a card
claiming a pair region or the multiphase region of the file is refused at build.

```python
from tiprpo.pre.microstructure.composite_boxel_mesh import (
    composite_boxel_hex8_mesh, write_composite_boxel_geometry)
from tiprpo.pre.mesh.voxel_hex8 import write_voxel_hex8_mesh

# [0/0/90/90]: bodies 0..3, phases 0 (fibre along y) and 1 (fibre along z)
mesh, geom = composite_boxel_hex8_mesh(labels, block, h, body_phase=[0, 0, 1, 1])
write_voxel_hex8_mesh("meshes/specimen.inp", mesh)
write_composite_boxel_geometry("meshes/geometry.npz", geom)
```

```yaml
composite_boxel:
  geometry: meshes/geometry.npz
  interface:
    - {bodies: [0, 1], t0n: 30.0e6, t0t: 30.0e6, GIc: 300.0, GIIc: 300.0}  # this interface only
    - {pair: [0, 1], t0n: 45.0e6, t0t: 45.0e6, GIc: 200.0, GIIc: 200.0}    # any 0|1 interface
    - {pair: [1, 1], t0n: 60.0e6, t0t: 60.0e6, GIc: 300.0, GIIc: 300.0}    # between plies of phase 1
    - {pair: default, t0n: 60.0e6, t0t: 60.0e6, GIc: 300.0, GIIc: 300.0}   # optional
```

An interface takes the card of its body pair (`bodies`, unordered), else of its phase pair
(`pair`, `[p, p]` included), else `default`. A card has exactly one of `bodies` and `pair`. A
listed body pair that no pair element joins is refused at build with the present body pairs
named, and a `bodies` card with a version-1 geometry is refused. Pair elements of one pair code
and one resolved card form one pair group: with phase-pair cards a laminate has one
group per phase pair that occurs (at most `M (M + 1) / 2` for `M` materials, whatever the
number of plies); each body pair with a card of its own adds one. All groups run in one
integrator whose kernels compile once, so the group count costs little build time (see
[Cost per pair group](#cost-per-pair-group)). A single card, or cards keyed by `pair` only, give the same results as the
alternating-label deck below.

Without body labels, the same `[0/0]` interface can be written by giving the two plies two
phase ids with identical cards (labels alternating along the stack, two ids per material
orientation). This needs no body labels and gives the same results (tested bit for bit), but
spends phase ids twice as fast and keys every such interface by the same phase pair.

Geometry limits (tiprpo refuses or cannot see them): each pair element holds one boundary; an
element crossed by two boundaries (a ply thinner than the element, `0|1|0`) is refused at mesh
writing, and an element holding three bodies is multiphase, which this route refuses. A ply
boundary that lies on an element face makes no pair element: the two plies would be perfectly
bonded. tiprpo refuses that at mesh writing, naming the body pair, unless
`allow_face_bonds=True` (or a list of body pairs) says the bond is intended; shift the image so
that every boundary cuts an element (for plies a whole number of elements thick, by half an
element). Phase-label (version-1) images are not checked.

## Scope and refusals

Quasi-static, small strain, full-integration 3-D HEX8, f64. Refused with the reason in the
message: dynamics, finite strain, other element types or reduced integration, f32, bulk damage
(phase field, erosion, GTN), thermal or eigenstrains, symmetric Krylov solvers, inelastic phase cards,
an `orientation` with more than one palette entry, on an isotropic card or assigning regions the
card does not claim, `condensed_linear`,
`constituent_degradation`, and the `block_jacobi`, `additive_schwarz` and `hp_multigrid`
preconditioners (built for a symmetric positive definite operator; use `diagonal`, whose
composite-boxel contribution is `|K_ii|`, or `none`); at build time a missing geometry file, a
geometry file that does not match the mesh (element count, any element's region, an element
size other than the scaled mesh's, or an element away from the grid cell its id names), a mesh
with more than one element block, compact field storage, a card claiming a pair region or the
multiphase region of the geometry file (version 1: `4`-`9` and `10`; version 2: `n_phases` and
above), elements with three or more phases, a
pair element with a phase fraction below 1e-3, a pair whose phase has no card, an interface
with no card (named by its body pair with body labels), a listed pair or body pair that no
element joins, and `bodies` cards with a geometry that has no body labels.

Supported and tested: the schema-default Newton-Krylov settings (Armijo line search,
Eisenstat-Walker forcing term) and `tangent_update_freq: per_step`, several pairs of phases
with tiprpo's `pairs` override of the plus side, one interface card per pair (each pair peaks
at its own strength and dissipates its own fracture energy), nodal `traction` and `body_force` loads, and
`output.format: vtu` (the interface fields become cell averages and Gauss-point clouds). Checkpoints hold the
committed interface state, so a run restarts from them (see below).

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

### Cost per pair group

All pair groups (a group is one pair code and one resolved card) share one integrator. Its
points are ordered group by group, and every point carries its group index. The local solver
(ticonstit 0.19) reads the group's two phase stiffnesses, its Chen parameters, its residual
tolerance and its residual scale from per-group tables at that index. The ten interface kernels
(the surface-jump Newton, its tangent and block assembly in ticonstit; the force, stiffness,
gather, commit and failure-flag kernels in tifem) therefore compile once, whatever the number of
groups. Failure flags, failure messages, outputs and checkpoint arrays stay per group.

All pure elements share one elastic integrator in the same way. Its stiffness is a row of a
per-card table: an anisotropic card's Pattern-2 stiffness, or an isotropic group's stiffness.
Every element carries its card id, so the elastic force and stiffness kernels also compile
once, whatever the number of phases. The generic elastic integrator of the other routes is
unchanged.

With one group, the interface kernels take the constants as launch arguments, as before 0.19.
With several groups, the constants come from table loads. The results changed as follows:

- Sharing the interface kernels: equal bit for bit, except in entries that are zero up to
  round-off. There, stress and interface traction differ by at most 5e-31 of the largest value.
- Sharing the elastic kernels: the elastic stiffness is loaded instead of folded in at compile
  time, which moves the last bits. Displacement moved by at most 4e-16 relative and stress by
  at most 9e-15. Damage stayed bitwise, and the one-group column (isotropic phases) stayed
  bitwise in every output.

Measured on a CPU (Apple arm64, Taichi 1.7.4, `offline_cache` empty, a 24-element 12-ply column,
4 steps) in one sitting, the three versions alternating. Other jobs were running; the 1-minute
load was 6 to 23 across the runs:

| Groups | Cold first launch: per-group kernels / shared interface / shared interface and elastic | Step | Peak memory |
|---:|---:|---:|---:|
| 1 | 104 s / 101 s / 91 s | 0.04 / 0.11 / 0.05 s | 729 / 740 / 729 MB |
| 5 | 390 s / 129 s / 90 s | 0.54 / 0.32 / 0.22 s | 894 / 761 / 738 MB |
| 11 | 910 s / 211 s / 100 s | 1.17 / 0.40 / 0.47 s | 1145 / 798 / 738 MB |

The offline cache removes most of the rest on later runs of the same deck. The table below
compares shared interface kernels alone with shared interface and elastic kernels (3 steps for
the 8-material laminate, 4 steps for the 11-group column; 1-minute load 5 to 23):

| Case | Cold run | Warm run |
|---|---:|---:|
| 8 materials, one card (11 groups, 7 anisotropic phases) | 199 s / 88 s | 10.5 s / 5.9 s |
| 11 groups, a card per interface | 201 s / 92 s | 11.1 s / 5.4 s |

Before any sharing, the 8-material laminate took 1288 s cold and 38 s warm.
The cache key includes the field layout, so a second manager in one Taichi program compiles
again.

## State, transaction and outputs

The interface state lives at the eight Gauss points of every pair element. Each local solve
starts from the committed damage and jump and never writes them; they change only when a load
step converges. A rejected Newton trial therefore leaves nothing behind, and with
`solver.time.cutback` the step is retried with a smaller increment. A Gauss point whose local
Newton fails raises a device flag that the strategy reads with the residual norm, which rolls
the step back.

Checkpoints (`restart.checkpoint_frequency`) save, for every pair group, the committed
interface damage and local unknowns at each Gauss point
(`composite_interface_pair_<name>_z` / `_q`, in the group's element order; `<name>` is
`<i>_<j>`, the sorted phases, followed by `_bodies_<a>_<b>`, the group's first body pair, when
body cards split a phase pair over several groups), and record per group the element ids, the
geometry the local solve reads and a fingerprint of the resolved Chen card, per phase
fingerprints of the elastic card and the orientation, and with body labels the same per body
pair. A restart continues bit for bit; one whose pair elements, geometry, Chen card, phase
stiffness or orientation differ from the checkpoint's is refused with the body pair, pair or
phase named (for example `Checkpoint composite-boxel mismatch: pair [1, 2]: the Chen interface
card differs`, or `body pair [0, 1]: ...`).

A pair group's local-failure flag is `composite_local_failure_region_<region>` without body
labels and `composite_local_failure_pair_<name>` with them; the failure message names the
region and, with body labels, the body pairs whose local solve failed.

Output fields (`output.fields`): `interface_z` `(n_elem, 8)`, `interface_s` and
`interface_traction` `(n_elem, 8, 3)` (global frame; m and Pa), zero on elements without an
interface, and `interface_body_plus` / `interface_body_minus` `(n_elem, 8)`, the plus and minus
body of each pair element (its phases without body labels; `-1` elsewhere), next to the usual
`stress` and `strain`.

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
- Plies of one material. ticonstit's local solve with the same stiffness on both sides is the
  bulk and the interface in series: below onset it matches `(K + a_gamma A) s = (C : eps) . n`
  (isotropic and a rotated transversely isotropic stiffness, any volume fraction), and in
  softening the two bulk strains stay equal and the traction is `sigma . n`. A `[0/0]` column
  peaks at the card strength, follows the series closed form through softening, unloading and
  reloading (1e-9 of the strength), and dissipates `Gc` at full separation (1e-9), both as two
  phase ids with identical cards and as two bodies of one phase; the two decks agree bit for
  bit. A `[0/0/90/90]` laminate of transversely isotropic plies with a body-pair card, a
  phase-pair card and the default runs three pair groups; the weakest interface peaks at its
  strength and softens on its envelope while the other two stay at `sigma / K` of their own
  cards, and the lateral stress of each ply follows its fibre direction.

Tests: `apps/tifem/tests/integration/elements/test_composite_boxel_material_point.py`,
`apps/tifem/tests/integration/manager/test_composite_boxel_route.py`,
`apps/tifem/tests/integration/manager/test_composite_boxel_geometry_binding.py`,
`apps/tifem/tests/unit/config/test_composite_boxel_config.py`,
`tests/cross_package/test_composite_boxel_tifem_tifft_local_record.py`,
`tests/cross_package/test_composite_boxel_tifem_tifft_fft_laminate.py`,
`apps/tifem/tests/integration/manager/test_composite_boxel_like_plies.py`,
`apps/tifem/tests/integration/manager/test_composite_boxel_bodies.py`,
`libs/ticonstit/tests/composite_boxel/test_identical_constituents.py`.

## Demo

`examples/fem/demos/28_composite_boxel_chen_interface`: an 8 x 2 x 2 mm two-phase bar cut by an
oblique plane, pulled past the interface strength, unloaded and reloaded.
