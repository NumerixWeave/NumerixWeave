# tiprpo — pre/post-processing for NumerixWeave

`tiprpo` (**PR**eprocessing + **PO**stprocessing) is the shared library that
owns the mesh/voxel/microstructure preprocessing and the output-management /
binary-dump / VTU/VTI/NPZ postprocessing surfaces consumed by the `tifem`,
`tifft`, and `tipf` apps in the NumerixWeave monorepo.

Pure leaf per `INV-DG-1` — runtime deps are `numpy`, `pydantic`,
`pyvista`, `vtk` and `scipy`, with the optional extras `viz` (`vtk`,
`plotly`), `ml` (`torch`), `mesh` (`meshio`), `notebooks` (`ipykernel`) and
`full` (all of them). No back-imports to any other workspace member. It uses
Taichi but does not declare it (`INV-DG-6`): the Taichi backend, NW_Engine
(`nw-engine`), comes from the `numerixweave-engine` bundle.

## Public API

The supported surface is organised by workflow into two curated,
package-level namespaces. Import from these, not from implementation-module
paths.

### `tiprpo.pre` — preprocessing

```python
from tiprpo.pre import (
    # Analytic damage patterns and PF-CZM / PF-AT FFT equilibrium seeders
    DamagePattern, DamagePatterns3D, damage_profile,
    PFCZMSeederFFT, PFCZMSeedingResult,
    PFAT1SeederFFT, PFAT1SeedingResult,
    PFAT2SeederFFT, PFAT2SeedingResult,
    PF_PatternSeeder, PatternRunResult,
    # Gaussian-blob (Taichi) seeding
    DamageSeeder, UniformNodeGrid, seed_damage_with_gaussians,
    poisson_disk_3d, draw_gaussians_with_poisson,
    # Microstructure generation and schemas
    MicrostructureConfig, RandomSpheresParams, VoxelFileParams,
    OrderParameterVoxelParams, CompositeBoxelBundleParams,
    FinePhaseLabels, PairResultEntry,
    random_spheres, voxel_file, voxel_file_spacing, order_parameter_voxel,
    # Mesh topology and quadrature helpers
    MeshTopology, QuadratureTable,
    # Time-varying load values
    evaluate_time_varying,
)
```

### `tiprpo.post` — postprocessing

```python
from tiprpo.post import (
    # Output management and asynchronous binary dumps
    Output, FastDumpManager, VoxelFieldDumper,
    # Manifests
    ManifestEntry, ManifestFormat, MeshManifest, VoxelManifest,
    # Voxel / ImageData output
    VTIWriter, VTIAssembler, NPZWriter, vti_writer,
    # Mesh / FEM-connectivity output
    VTUWriter, VTUAssembler, vtu_writer, SPRRecovery, SPRMethod,
)
```

`Output` is the output manager (class `Output`, defined in the
`tiprpo.post.output_manager` module; it is distinct from and unrelated to
tifem's cadence wrapper `OutputManager`). The
`tiprpo.post.vtu_writer` / `tiprpo.post.vti_writer` module handles are kept as
documented format-choice shortcuts (VTU = mesh/FEM connectivity, VTI =
voxel/ImageData). `tiprpo.order_parameter_voxel` (top-level) remains a
`DeprecationWarning`-backed alias of `tiprpo.pre.order_parameter_voxel` for
one minor version; the `tifem.IOPost.*` shims preserve legacy import paths for
downstream callers.

## Phase-field contracts and the injection boundary

Damage-seeding exposes dependency-free canonical constitutive data and a
matrix-free constrained-solver protocol. An application owns any integration
with `ticonstit` or `tisolvers`; the `tisolvers` bridge used by the demos is
application-layer wiring, **not** a `tiprpo` dependency. `tiprpo` neither
imports nor reimplements a solver algorithm — it supplies the seed cap, the
matrix-free operator seam, and the scalar-bound substitution, and an
application injects the solver across the `ConstrainedRelaxationSolver`
protocol.

See the [phase-field contract guide](https://github.com/NumerixWeave/NumerixWeave/blob/main/docs/libs/tiprpo/contracts.md) for
the supported seams and application wiring, and the
[damage-seeding guide](https://github.com/NumerixWeave/NumerixWeave/blob/main/docs/libs/tiprpo/damage_seeding/DOCS.md) for the
seed-generation workflows and the config-driven explicit ⇄ implicit
equilibrium swap.

## Documentation

`tiprpo` is a first-class member of the NumerixWeave MkDocs site (Libraries →
tiPRPO, between tiSolvers and tiDist). Build the docs from the repo root:

```bash
uv run --group docs mkdocs build -f mkdocs.yml
```

The per-package config is `docs/libs/tiprpo/mkdocs.yml`; the pages
(overview, `tiprpo.pre` API, `tiprpo.post` API, damage-seeding guide, and
phase-field contracts) live under `docs/libs/tiprpo/`.

## Install

In the NumerixWeave workspace, `tiprpo` is resolved by `uv sync`:

```bash
uv sync --all-packages
uv run python -c "import tiprpo"
```

## Testing

```bash
# One pytest invocation per member (see CONTRIBUTING.md, "Run the tests").
uv run --group docs pytest libs/tiprpo/tests -q
```

The `--group docs` group provisions `mkdocs` for the docs-build integration
tests; the rest of the suite runs without it.
