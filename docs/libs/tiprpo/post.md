# `tiprpo.post` — postprocessing API

`tiprpo.post` is the curated public surface for output management, binary
dumps, manifests, and VTU/VTI/NPZ writers consumed by the `tifem`, `tifft`,
and `tipf` apps. Import public symbols from this package-level namespace;
implementation modules (`tiprpo.post.mesh.*`, `tiprpo.post.voxel.*`,
`tiprpo.post.manifest`, …) are not part of the supported API surface.

```python
import tiprpo.post as post  # curated namespace — use this in first-party code
```

The `tiprpo.post.vtu_writer` and `tiprpo.post.vti_writer` module handles are
retained as documented **format-choice** shortcuts: VTU for mesh / FEM
connectivity output, VTI for dense voxel / ImageData output.

## Public surface

This is the complete, authoritative list of `tiprpo.post` public names. It
must match `tiprpo.post.__all__`. No test checks this list, so update it
by hand whenever `__all__` changes.

<!-- api:post:all -->
```python
from tiprpo.post import (
    # Output management and asynchronous binary dumps
    Output,
    FastDumpManager,
    VoxelFieldDumper,
    # Manifests
    ManifestEntry,
    ManifestFormat,
    MeshManifest,
    VoxelManifest,
    # Voxel / ImageData output
    VTIWriter,
    VTIAssembler,
    NPZWriter,
    vti_writer,
    # Mesh / FEM-connectivity output
    VTUWriter,
    VTUAssembler,
    vtu_writer,
    SPRRecovery,
    SPRMethod,
)
```
<!-- api:post:all:end -->

## Output management and binary dumps

| Symbol | Role |
|---|---|
| `Output` | Output manager (class `Output`, module `tiprpo.post.output_manager`; unrelated to tifem's cadence wrapper `tifem.Sim_managers.strategies.base.OutputManager`). |
| `FastDumpManager` | Asynchronous staged binary-dump manager for hot loops. |
| `VoxelFieldDumper` | Streams dense voxel fields, one raw `.bin` per field per step (native dtype) plus a `meta.json` that marks the step complete; optional `blosc-zstd` compression on the worker thread. |

## Manifests

| Symbol | Role |
|---|---|
| `ManifestEntry` | Single manifest record (path, kind, metadata). |
| `ManifestFormat` | Enumeration of supported manifest formats. |
| `MeshManifest` | Manifest for a mesh / unstructured-grid output series. |
| `VoxelManifest` | Manifest for a voxel / ImageData output series. |

## Voxel / ImageData output (VTI, NPZ)

| Symbol | Role |
|---|---|
| `VTIWriter` | VTI (`.vti`) serialiser for dense voxel / ImageData grids. |
| `VTIAssembler` | Assembles staged voxel chunks into a VTI dataset. |
| `NPZWriter` | NumPy `.npz` writer for scripting-friendly output. |
| `vti_writer` | Module alias — voxel / ImageData format-choice shortcut. |

## Mesh / FEM-connectivity output (VTU, SPR)

| Symbol | Role |
|---|---|
| `VTUWriter` | VTU/PVD serialiser for unstructured FEM meshes. |
| `VTUAssembler` | Assembles staged mesh chunks into a VTU dataset. |
| `vtu_writer` | Module alias — mesh / FEM-connectivity format-choice shortcut. |
| `SPRRecovery` | Superconvergent patch recovery of nodal fields. |
| `SPRMethod` | Enumeration selecting the SPR recovery method. |

`VTUAssembler(SPR_order=...)` sets the order of the SPR fit, `"Linear"` (default) or
`"Quadratic"`. Where the integration points around a node do not determine the quadratic fit,
as on the surface of a regular HEX8 mesh, the linear fit is used; where they do not determine
that either, the weighted mean of the points.

## Leaf boundary

`tiprpo.post` depends only on `numpy`, `pyvista`/`vtk`, and (optionally)
`meshio` — never on another workspace member (`INV-DG-1`). Apps import this
curated namespace; the `tifem.IOPost.*` shims preserve legacy import paths for
downstream callers without re-exposing implementation-module layout.
