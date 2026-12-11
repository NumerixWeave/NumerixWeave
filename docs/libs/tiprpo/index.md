# tiprpo

<img src="assets/logo.webp" alt="tiPRPO logo" class="nw-pkg-logo">

`tiprpo` is NumerixWeave's shared preprocessing and postprocessing library.
It owns mesh/voxel/microstructure inputs, damage-seeding utilities, output
management, binary staging, manifests, and VTI/VTU/NPZ output used by
`tifem`, `tifft`, and `tipf`.

## Dependency boundary

`tiprpo` is a workspace dependency leaf. It never imports another
NumerixWeave member.

Runtime dependencies declared by the package are:

- NumPy
- Pydantic
- PyVista
- VTK
- SciPy

`tiprpo` uses Taichi but does not declare it (`INV-DG-6`): the Taichi backend,
NW_Engine (`nw-engine`), comes from the `numerixweave-engine` bundle.

Optional extras:

| Extra | Adds |
|---|---|
| `viz` | Plotly; retains compatibility with earlier VTK-centric installs |
| `ml` | Torch |
| `mesh` | meshio |
| `notebooks` | ipykernel |
| `full` | all optional groups |

## Public API

Import through the two curated package-level namespaces:

- [`tiprpo.pre`](pre.md) — damage seeders, microstructure generation,
  schemas, mesh topology, and quadrature helpers.
- [`tiprpo.post`](post.md) — output management, binary dumps, manifests,
  VTI/VTU/NPZ writers, assemblers, and SPR recovery.

Implementation-module paths remain available where needed for compatibility,
but are not the preferred stable surface.

`tiprpo.order_parameter_voxel` remains a deprecation-warning-backed alias of
`tiprpo.pre.order_parameter_voxel` for the current compatibility window.

## Injection boundary

Damage-seeding exchanges canonical data and protocols. Applications may
construct a constitutive object with `ticonstit` or a constrained solver
with `tisolvers`, then inject it into `tiprpo`. The library itself does not
gain those workspace dependencies.

- [Phase-field contracts](contracts.md)
- [Damage-seeding guide](damage_seeding/DOCS.md)

## Backends

On Apple Metal tiprpo is **experimental and f32 only** (damage seeding and the voxel `Output` averages are covered by the Metal smoke lane). The beta's macOS arm64 NW_Engine wheel is CPU only, so Metal is not available with it. See [backend and precision support](../backend_support.md).
