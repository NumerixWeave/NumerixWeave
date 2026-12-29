# Cohesive interfaces: blocks, pre-cracks and regions

A zero-thickness cohesive interface bonds two coincident face sets of the mesh. tifem builds
one `CohesiveInterface` element over all of its faces and evaluates the ticonstit
`CohesiveLaw` (bilinear or Benzeggagh-Kenane mixed mode) at every integration point; the law
lives in ticonstit and tifem only assembles force and tangent.

Three keys of the `mesh` block describe the interface (two more choose how its tangent is kept
and which tangent it is, see [Symmetric or exact tangent](#symmetric-or-exact-tangent)):

| Key | What it holds |
|---|---|
| `mesh.cohesive_block` | the intact faces: face sets `<name>` (lower side) and `<name>_top` (upper side), paired row by row |
| `mesh.precrack_block` (experimental) | faces that start fully failed, authored the same way; they join the intact faces in the one element |
| `mesh.cohesive_regions` (experimental) | parts of the interface with other law parameters or a start damage |

The law is the first `type: Cohesive` material card of the deck. Its viscosity `eta_visc`
(experimental) and its law kind (`law: bilinear | bk`) hold for the whole interface.

Each integration point keeps its damage, its largest opening and, since ticonstit 0.20, its
local normal opening and shear magnitude at the last accepted step. The viscous dissipation
(as `solver.arc_length.control.type: dissipation` measures it) starts each step from that
opening. Checkpoints carry all four, and a checkpoint written before 0.20 does not load: the
restart names the missing history instead of reading it, and the run has to start again from the
beginning.

## Pre-cracked faces

The faces of `mesh.precrack_block` start with damage 1 at every integration point: no shear,
no tension, and the undamaged normal penalty in compression, so the two sides cannot pass
through each other. Damage never decreases, so they stay failed. Demo 29
(`config_precrack.yaml`) and demo 30 use it.

## Regions

`mesh.cohesive_regions` is a list of regions. Each has a `name`, exactly one selector and
exactly one effect:

```yaml
allow_experimental: true
mesh:
  cohesive_block: COH
  cohesive_regions:
    - name: weak_left              # 0.1 % weaker interface over the left half
      box: {min: [-1.0, -1.0, -1.0], max: [0.0, 1.0, 1.0]}
      scale: {strength: 0.999, toughness: 0.998}
    - name: resin_pocket           # another law of the same family
      sphere: {center: [4.0e-3, 0.0, 0.0], radius: 1.0e-3}
      law: {law: bk, sigma_n: 20.0e6, sigma_s: 40.0e6, G_Ic: 150.0, G_IIc: 500.0,
            K_n: 1.0e14, K_s: 1.0e14, bk_eta: 1.45}
    - name: kissing_bond           # partly damaged from the start
      element_set: COH_FLAW
      initial_damage: 0.5
    - name: delamination           # debonded from the start, as precrack_block
      node_set: delam_nodes
      initial_damage: 1.0
```

### Selectors

| Selector | An interface element is in the region when |
|---|---|
| `element_set: <face set>` | its lower face or its upper face, as a set of nodes, is a face of that face set of the mesh |
| `node_set: <node set>` | every node of its lower face, or every node of its upper face, is in that node set |
| `box: {min: [x, y, z], max: [x, y, z]}` | its centroid lies in the axis-aligned box, boundary included |
| `sphere: {center: [x, y, z], radius: r}` | its centroid lies in the ball, boundary included |

The centroid is the mean of the reference coordinates of all the element's nodes (both
faces), in mesh units after `mesh.scale_factor`. Membership is per element, not per
integration point: an element is wholly in a region or wholly out of it.

A region that selects no element is an error, and so is a set name the mesh does not have;
the message names the region and the key, for example
`mesh.cohesive_regions[0] ('weak_left').box selects no element of the cohesive interface`.

### Effects

- `scale`: factors on the parameters of the interface law. `strength`, `toughness` and
  `stiffness` scale both modes (`sigma_n` and `sigma_s`, `G_Ic` and `G_IIc`, `K_n` and
  `K_s`); `sigma_n`, `sigma_s`, `G_Ic`, `G_IIc`, `K_n` and `K_s` scale one parameter. A group
  and one of its modes may not both be given. Factors are positive.
- `law`: a full replacement card (the keys of `materials[].Cohesive`). It must keep the law
  family: the same `law` kind and the same `eta_visc` as the interface law; strengths,
  toughnesses, stiffnesses and `bk_eta` may differ.
- `initial_damage`: the damage the region starts with, in [0, 1], at every integration point
  of its elements. The point starts on the secant `(1 - d) K`; compression keeps the
  undamaged normal penalty; it damages further where the opening's own damage exceeds `d`.
  `1` is debonded.

Scaled and replacement parameters are checked like a material card: a non-positive value is
refused, and a set of parameters without a softening branch at some mode mix, or with a
softening ratio too large for the dtype, warns.

### Overlaps

Two regions that set law parameters (`scale`, `law`) may not share an element, and neither
may two regions that set `initial_damage`; the refusal names both regions. There is
therefore no order rule to remember: where a value comes from is never ambiguous. A parameter
region and a damage region set different things and may overlap, for example a debonded spot
inside a weak zone. A damage region may not select faces of `mesh.precrack_block`: they start
failed already.

### Regions and the pre-crack block

`initial_damage: 1` and `mesh.precrack_block` are the same mechanism: both call
`CohesiveInterface.seed_damage`, which writes the damage into the committed and the trial
history before the first step. The difference is only how the faces are named: the pre-crack
block is a face-set pair of its own, appended after the intact faces in the element, while a
region selects faces that are part of `mesh.cohesive_block` (or of the pre-crack block, for a
parameter region). With the same faces in the same row order the two give the same result
to the last bit (tested on a two-column deck through compression and opening). When the
pre-crack faces sit at the end of the element and the region's faces in the middle, the
element rows are assembled in another order, and the results are expected to agree to
round-off only (that case is not tested).

### How the parameters reach the solve

With any `scale` or `law` region, the element holds one parameter vector per element (the
seven values of `CohesiveLaw.POINT_PARAMS`; elements outside every parameter region carry the
law's own) and calls `CohesiveLaw.update_at` and `secant_stiffness_at` with it. The residual,
the assembled and the matrix-free tangent, the secant preconditioner moduli, the matrix the
direct solver factorises and the arc-length path all read those kernels, so they all see the
regional parameters. One kernel serves every region: the regions add no compilation. Without
a parameter region the element keeps calling `CohesiveLaw.update` and results are bit for
bit those of a deck without `mesh.cohesive_regions`.

## Symmetric or exact tangent

`mesh.cohesive_tangent_variant` chooses the interface tangent of an implicit run:

| Value | Tangent |
|---|---|
| `symmetric` (default) | the symmetric part `(D + D^T) / 2` of the law's derivative `D = dT/d(opening)` |
| `exact` (experimental) | `D` itself |

The law computes `D` in closed form. In mixed mode, while the damage grows, it is not symmetric:
opening and shear change the traction of the other direction by different amounts. With the
symmetric part Newton's method then gains only a fixed factor per iteration. The equations are
the same with both values, and in the tests and the V&V case below the solutions agreed. In pure
mode I, and while no damage grows, the two are the same.

With `exact` the residual fell about quadratically near the solution on the small tests. That is
an observation, not a guarantee, and it needs a tangent rebuilt at every iteration
(`tangent_update_freq: per_newton`, the default): with `per_step` or `every_N_iters` the matrix
is frozen in between and Newton converges linearly with either value. Neither value holds the
change of the interface's frame and area with the displacement. That part is of the order of the
traction over the size of a face, small against the interface stiffness at small rotations, and
it can limit the last iterations.

```yaml
allow_experimental: true
mesh:
  cohesive_block: COH
  cohesive_tangent_variant: exact
solver:
  mechanical:
    type: newton_krylov
    linear_solver: direct
    preconditioner: none
```

| `linear_solver` | `preconditioner` | Not with |
|---|---|---|
| `direct` | `none` | what the direct solver refuses itself (plastic bulk cards, f32, ...) |
| `gmres`, `fgmres`, `bicgstab` | `none`, `diagonal`, `block_jacobi` | |
| `gmres_fused` | `none`, `diagonal`, `block_jacobi` | `solver.path: arc_length`, implicit rollers |

Where the symmetric part is far from `D`, Newton's method can also fail: on a small test that
snaps back in mixed mode, the arc-length corrector gets past the peak in 2 to 4 iterations per
step with `exact` and does not converge with `symmetric`.

For thin beams, such as delamination specimens, use the direct solver: in the mixed-mode V&V case
on a 0.5 mm mesh, `gmres` with the diagonal preconditioner did not converge in the first load step
with either value.

Both values work with both storage forms of `mesh.cohesive_tangent`, both law kinds, viscosity,
pre-cracked faces, regions, the thermal and the phase-field stagger, and `solver.path:
arc_length`.

Near pure opening the coupling of opening and shear goes to zero with the shear, as long as
`bk_eta` is above 0.5 (always for `law: bilinear`), and `exact` keeps it for any shear opening
that is not zero. For `bk_eta` of 0.5 or less it does not go to zero, and below 0.5 it grows
without bound, so the law has no derivative at pure mode I. There `exact` drops the coupling
where the shear opening is below 1e-9 of the total opening, as `symmetric` always does: such an
opening is round-off, and its direction would be arbitrary.

`exact` is refused at validation, by name, where the matrix must be symmetric or where an
unsymmetric one is not qualified:

- `linear_solver: cg` (the default) and `minres`;
- `preconditioner: hp_multigrid` and `additive_schwarz`. Block Jacobi is admitted: its blocks
  come from the secant stiffness of the interface, which this key does not change;
- implicit and explicit dynamics (`analysis_type` other than `quasi_static`);
- runs on several GPUs (`parallel.decomposition`), which take no cohesive elements at all;
- a deck without a cohesive interface.

In one V&V case (mixed mode, 9,123 nodes, one GB10 GPU that was shared) the direct solver took
2,095 s against 20,774 s with `cg` (8 minutes of it paused), both with the symmetric tangent. In
the same case, with the direct solver, `exact` took 240 s, and about 2.5 Newton iterations per
step instead of about 72 over the later 160 of its 400 steps, where the interface softens most
(2.0 instead of 13 over the 120 steps before them).

A checkpoint does not record the choice, since the committed state does not depend on it: a run
may be restarted with the other value.

## Limits

- One law family per interface: the law kind and the viscosity are compiled into the kernels.
- Membership is per element, by centroid or by whole faces; a region boundary that cuts an
  element does not split it.
- A checkpoint stores the damage, not the regions: a restart rebuilds the parameters from the
  deck it is given. The checkpoint identity records the resolved parameter table (digest) and
  the rows of every region by name, so a restart under other resolved regions (other values,
  other rows, a renamed, added or removed region) is refused before any field is loaded.
- `mesh.cohesive_regions` is experimental: it needs `allow_experimental: true` and may change
  in any minor release.
