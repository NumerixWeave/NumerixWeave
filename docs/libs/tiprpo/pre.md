# `tiprpo.pre` — preprocessing API

`tiprpo.pre` is the curated public surface for seeders, microstructure
generators, and mesh helpers. Import public symbols from this package-level
namespace; the implementation subpackages
(`tiprpo.pre.damage_seeding`, `tiprpo.pre.microstructure`, `tiprpo.pre.mesh`)
remain importable for compatibility but their internal layout is **not** part
of the supported API and may change without a major version bump.

```python
import tiprpo.pre as pre  # curated namespace — use this in first-party code
```

## Public surface

This is the complete, authoritative list of `tiprpo.pre` public names. It
must match `tiprpo.pre.__all__`. No test checks this list, so update it
by hand whenever `__all__` changes.

<!-- api:pre:all -->
```python
from tiprpo.pre import (
    # Analytic damage patterns and PF-CZM / PF-AT FFT equilibrium seeders
    DamagePattern,
    DamagePatterns3D,
    damage_profile,
    PFCZMSeederFFT,
    PFCZMSeedingResult,
    PFAT1SeederFFT,
    PFAT1SeedingResult,
    PFAT2SeederFFT,
    PFAT2SeedingResult,
    PF_PatternSeeder,
    PatternRunResult,
    # Gaussian-blob (Taichi) seeding
    DamageSeeder,
    UniformNodeGrid,
    seed_damage_with_gaussians,
    poisson_disk_3d,
    draw_gaussians_with_poisson,
    # Microstructure generation and schemas
    MicrostructureConfig,
    RandomSpheresParams,
    VoxelFileParams,
    OrderParameterVoxelParams,
    CompositeBoxelBundleParams,
    FinePhaseLabels,
    PairResultEntry,
    random_spheres,
    voxel_file,
    voxel_file_spacing,
    order_parameter_voxel,
    # Mesh topology and quadrature helpers
    MeshTopology,
    QuadratureTable,
    # Time-varying load values
    evaluate_time_varying,
)
```
<!-- api:pre:all:end -->

## Time-varying load values

`tiprpo.pre.evaluate_time_varying(kind, t, *, start, end, t_start, t_end, frequency,
amplitude, table)` (module `tiprpo.pre.loading`) returns the scalar load value at time `t`.
It is pure Python (no Taichi) and is the single evaluator behind tifft's
`loading.components[].value` and tifem's boundary-condition values.

| `kind` | value |
|---|---|
| `ramp` | linear from `start` to `end` over `[t_start, t_end]`, held outside; a zero-length ramp steps at `t_start` |
| `cosine_ramp` | `start + (end − start)(1 − cos πs)/2`, `s` the ramp fraction |
| `cyclic` | `amplitude · sin(2π · frequency · t)`; `start`/`end` unused |
| `tabular` | piecewise linear through `[[t0, v0], …]`, end values held; at a shared knot the earlier interval is used; empty table → `0` |

## Damage seeding — patterns and PF-CZM equilibrium

Closed-form 3D crack shapes relaxed against a phase-field cohesive-zone
balance on a local FFT grid. The seed-generation workflow, governing
equations, and worked examples live in the
[damage-seeding guide](damage_seeding/DOCS.md).

| Symbol | Role |
|---|---|
| `DamagePattern` | Container `(name, eval, grad)` for one analytic damage profile. |
| `DamagePatterns3D` | Factory for the built-in penny / conic-cylinder / curved-band shapes. |
| `damage_profile` | Signed-distance → damage mapping (`gaussian` / `exp` / `tanh`). |
| `PFCZMSeederFFT` | FFT PF-CZM equilibrium seeder (history inversion + optional relaxation). |
| `PFCZMSeedingResult` | Result dataclass: `d_points`, `H_points`, residuals, quality flags. |
| `PFAT1SeederFFT`, `PFAT2SeederFFT` | AT1 / AT2 degradation-family seeder variants. |
| `PFAT1SeedingResult`, `PFAT2SeedingResult` | Result dataclasses for the AT1 / AT2 seeders. |
| `PF_PatternSeeder` | Glue with `run_penny` / `run_cylinder_conic` / `run_curved_band`. |
| `PatternRunResult` | `(pattern_name, result)` returned by the pattern seeder. |

## Gaussian-blob seeding (Taichi)

Anisotropic Gaussian defects painted onto an unstructured node field with a
bucket-grid acceleration structure and Poisson-disk centre sampling.

| Symbol | Role |
|---|---|
| `DamageSeeder` | Taichi GPU/CPU Gaussian-blob seeder (mutates a `ti.field` in place). |
| `UniformNodeGrid` | Bucket-grid acceleration structure for blob accumulation. |
| `seed_damage_with_gaussians` | One-shot helper: build grid, load blobs, accumulate. |
| `poisson_disk_3d` | Bridson 3D Poisson-disk sampler for blob centres. |
| `draw_gaussians_with_poisson` | Poisson centres + uniformly-drawn per-blob parameters. |

## Microstructure generation and schemas

| Symbol | Role |
|---|---|
| `MicrostructureConfig` | Discriminated-union config for a microstructure source. |
| `RandomSpheresParams` | Parameters for the random-spheres generator. |
| `VoxelFileParams` | Parameters for the voxel-file ingest path. |
| `OrderParameterVoxelParams` | Parameters for order-parameter voxelisation. |
| `CompositeBoxelBundleParams` | Parameters for a four-phase pairwise composite-boxel bundle. |
| `FinePhaseLabels` | Fine four-phase label image used as the exact-fraction source of a bundle. |
| `PairResultEntry` | One pairwise ComBoNormal HDF5 file plus its declared binary orientation. |
| `random_spheres` | Generate a random-spheres voxel microstructure. |
| `voxel_file` | Load a microstructure from a voxel file. |
| `voxel_file_spacing` | The optional advisory `spacing` `(dx, dy, dz)` of a voxel `.npz`, or `None`. |
| `order_parameter_voxel` | Voxelise an order-parameter field. |

Microstructure generation is a Python API only. No capability provider exposes
a generation operation: the former `microstructure.random_spheres.generate`
operation in the tipf provider was removed because no tipf config field
consumes a generated microstructure, and a tiprpo-owned provider would break
`INV-DG-1`. The tipf provider keeps the read-only `resource.microstructure.inspect`
operation for handoff archives. tifft's `microstructure: {type: random_spheres}`
block calls `random_spheres` at run time.

## Mesh topology and quadrature helpers

| Symbol | Role |
|---|---|
| `MeshTopology` | Element/node topology description for FEM meshes. |
| `QuadratureTable` | Quadrature-rule table keyed by element type and order. |

## Composite-boxel HEX8 meshes (experimental)

Experimental (`INV-EXP-6`): these may change or go away in any minor release.
They are not in the curated `tiprpo.pre` namespace; import them from their
modules.

| Symbol | Role |
|---|---|
| `tiprpo.pre.mesh.voxel_hex8.voxel_hex8_mesh` | One HEX8 element per voxel of an xyz label array; label = region cell set (integer name); node and quad face sets `left`/`right` (x), `front`/`back` (y), `bottom`/`top` (z). |
| `tiprpo.pre.mesh.voxel_hex8.write_voxel_hex8_mesh` | meshio writer; `.inp` (Abaqus) keeps the node sets tifem BCs read. |
| `tiprpo.pre.microstructure.composite_boxel_geometry` | Coarse-grains a fine 4-phase label image into elements: kind, runtime material id (pure `p`, pair `4..9`, multiphase `10`), pair code, plus fraction `c_plus`, ComBoNormal normal (out of the plus phase), `a_gamma = A_cut / V_elem`. With `body_phase=` the labels are body (ply) ids, `body_phase[b]` the phase of body `b`, and the phases any number; see below. |
| `tiprpo.pre.microstructure.composite_boxel_hex8_mesh` | The mesh and the geometry in one call (same `body_phase=`, `allow_face_bonds=`). |
| `write_composite_boxel_geometry` / `load_composite_boxel_geometry` | Per-element NPZ (row = element id) and its validating reader; format version 1 from phase labels, 2 from body labels. |
| `CompositeBoxelGeometry.pair_region` / `multiphase_region` / `phase_pair` / `pair_code_of_region` / `phase_fraction_matrix` | Region and pair numbering and dense phase fractions of either version. |
| `composite_boxel_mesh.MAX_PHASES` / `MAX_BODY_ID` | Hard limits of version 2 (`32767` phases: ids fit int16; body ids int32). |

Element `e` is block `(ix, iy, iz)` with `e = ix + nx (iy + ny iz)`, which is
also the row order of tifem's `ICON` for a single HEX8 block. Normals default
to free faces (`periodic_normals=False`): the periodic Laplacian stencil reads
a phase change across a specimen as an interface at its faces and tilts the
normals of cut elements there by tens of degrees. `supervoxelize_image_torch`
takes the same choice as `periodic=` (default `True`, unchanged for tifft).
Coordinates are written as given; tifem multiplies them by
`mesh.scale_factor` (default `1.0`; set `1e-3` for coordinates in mm).

**Bodies and N phases (format version 2).** A phase is a material (stiffness and orientation);
a body is a geometric region, typically a ply. Label the image with body ids `0..n-1` and pass
`body_phase` (the phase of each body). There are `n_phases = max(body_phase) + 1` phases, any
number up to `MAX_PHASES = 32767`. An element holding one body is pure, two bodies a pair
element, three or more multiphase. Two touching bodies meet at the pair element of their phase
pair, also when both are of one phase (the plies of a `[0/0]` block). The phase pairs that
occur form the file's pair table, sorted, same-phase pairs included:
`pair_plus_phase[k]` / `pair_minus_phase[k]` give the plus and minus phase of pair code `k`.
Runtime ids (mesh regions) follow from the table: pure phase `p` is region `p`, multiphase is
`n_phases`, pair code `k` is `n_phases + 1 + k`; read them with `pair_region(k)` and
`multiphase_region`, which also answer for version 1. The plus body of a two-phase pair is the
body of the plus phase (the lower phase id unless `pairs` says otherwise), of a same-phase pair
the lower body id.

The version-2 file stores `n_phases`, the pair table, `pair_code` as int32 (`-1` for none),
`body` (pure elements), `body_plus` / `body_minus` (pair elements; `-1` elsewhere),
`body_phase`, `face_bonds` (below), and the phase fractions sparsely, one row per element
(`phase_fraction_offsets` (n + 1) int64, `phase_fraction_phase` int32, `phase_fraction_value`):
a pure element holds one entry, a pair element one or two. `phase_fraction_matrix()` expands
them. The loader checks the table, the regions, the fractions and the bodies against each
other. Hard limits, refused by name: `n_phases <= MAX_PHASES = 2**15 - 1` (phase ids fit int16,
so even the full pair table numbers its regions within int32) and body ids
`<= MAX_BODY_ID = 2**31 - 2` (int32). Phase labels without `body_phase` stay at most 4 (version
1); pass `body_phase=range(n)` to use phase labels with more phases. Without `body_phase`
nothing changes: the file is version 1, byte for byte as before. The pairwise HDF5 bundle
(`assemble_composite_boxel_bundle`, tifft) does not read body labels yet.

**One boundary per element.** A pair element holds one cut plane. Each of its two sides must
be one 6-connected piece of the block's fine voxels; a block where a side falls in two pieces
(`0|1|0`: a ply thinner than the element, or two boundaries in one element) is refused with
the block named, in both versions. Refine the block or move the boundaries.

**Boundaries on element faces (version 2).** A boundary that lies exactly on an element face
makes no pair element: both neighbours hold one body each, and the two bodies would be
perfectly bonded with no interface. With body labels this is detected (two different bodies
touching across a face where neither element holds the other body; multiphase elements are
skipped; with `periodic_normals=True` the wrap faces count too) and refused, naming the body
pair, its phases, the number of element faces and the first two elements. Move the boundary
into the elements (for plies a whole number of elements thick, shift the image by half an
element), or opt in with `allow_face_bonds=True` (every body pair) or a list of body pairs when
a perfect bond is intended; a listed pair that does not touch on a face is refused as stale.
The allowed pairs that touch are recorded in the file as `face_bonds` (m, 2). Refusal is the
default because the silent perfect bond removes the interface that body labels exist to model,
and a warning is easily lost in batch runs. Version 1 (phase labels) is not checked.

## Injection boundary

`tiprpo` is a dependency leaf (`INV-DG-1`): it does **not** import `ticonstit`
or `tisolvers` at runtime. The PF-CZM / PF-AT seeders equilibrate a seed
either with their built-in explicit FFT relaxation or through a constrained
solver that an **application** constructs and injects across the
`ConstrainedRelaxationSolver` protocol. The `tisolvers` FISTA/PDAS bridge used
by the demos is application-layer wiring, not a `tiprpo` dependency. See the
[phase-field contracts](contracts.md) page for the injection protocol, the
canonical constitutive-data seam, and worked application wiring.

## Compatibility aliases

`tiprpo.order_parameter_voxel` (top-level) remains available for one minor
version as a `DeprecationWarning`-backed alias of
`tiprpo.pre.order_parameter_voxel`; import it from `tiprpo.pre` in new code.
