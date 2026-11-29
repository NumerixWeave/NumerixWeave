"""Postprocessing API (lazy); ``vtu_writer`` is mesh/FEM, ``vti_writer`` voxel/ImageData."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from tiprpo.post.mesh import vtu_writer
from tiprpo.post.voxel import vti_writer

# Prefix the writer modules' __doc__ with the format choice, shown by `pydoc tiprpo.post`.
vtu_writer.__doc__ = (
    "mesh / FEM connectivity output — VTU/PVD serialiser for unstructured FEM meshes.\n\n"
    + (vtu_writer.__doc__ or "")
)
vti_writer.__doc__ = (
    "voxel / ImageData output — VTI serialiser for dense voxel / ImageData grids.\n\n"
    + (vti_writer.__doc__ or "")
)

__all__ = [
    "FastDumpManager",
    "ManifestEntry",
    "ManifestFormat",
    "MeshManifest",
    "NPZWriter",
    "Output",
    "SPRMethod",
    "SPRRecovery",
    "VTIAssembler",
    "VTIWriter",
    "VTUAssembler",
    "VTUWriter",
    "VoxelFieldDumper",
    "VoxelManifest",
    "vti_writer",
    "vtu_writer",
]

_EXPORTS = {
    "FastDumpManager": ("tiprpo.post.fast_dump", "FastDumpManager"),
    "ManifestEntry": ("tiprpo.post.manifest", "ManifestEntry"),
    "ManifestFormat": ("tiprpo.post.manifest", "ManifestFormat"),
    "MeshManifest": ("tiprpo.post.manifest", "MeshManifest"),
    "NPZWriter": ("tiprpo.post.voxel.npz_writer", "NPZWriter"),
    "Output": ("tiprpo.post.output_manager", "Output"),
    "SPRMethod": ("tiprpo.post.mesh.spr_recovery", "SPRMethod"),
    "SPRRecovery": ("tiprpo.post.mesh.spr_recovery", "SPRRecovery"),
    "VTIAssembler": ("tiprpo.post.voxel.vti_assembler", "VTIAssembler"),
    "VTIWriter": ("tiprpo.post.voxel.vti_writer", "VTIWriter"),
    "VTUAssembler": ("tiprpo.post.mesh.vtu_assembler", "VTUAssembler"),
    "VTUWriter": ("tiprpo.post.mesh.vtu_writer", "VTUWriter"),
    "VoxelFieldDumper": ("tiprpo.post.fast_dump", "VoxelFieldDumper"),
    "VoxelManifest": ("tiprpo.post.manifest", "VoxelManifest"),
}


def __getattr__(name: str) -> Any:
    """Lazily resolve writer and manifest symbols from their implementation modules."""
    try:
        module_name, exported_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), exported_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Expose the documented API to interactive inspection."""
    return sorted([*globals(), *__all__])
