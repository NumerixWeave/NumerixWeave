"""Step→file manifest shared by mesh (VTU) and voxel (VTI/NPZ) writers.

:class:`MeshManifest` and :class:`VoxelManifest` index ``ManifestEntry`` rows
only; connectivity and ``origin/spacing/dims`` live in the per-step files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ManifestFormat = Literal["vtu", "vti", "npz"]


class ManifestEntry(BaseModel):
    """One step→file row; ``time`` becomes the ``.pvd`` ``timestep`` attribute."""

    model_config = ConfigDict(frozen=True)

    step: int
    time: float
    file: Path
    format: ManifestFormat


class _BaseManifest(BaseModel):
    """Step→file core shared by both manifest flavours."""

    model_config = ConfigDict(frozen=False)

    entries: list[ManifestEntry] = Field(default_factory=list)

    def filter_by_format(self, fmt: ManifestFormat) -> list[ManifestEntry]:
        """Return entries whose ``format`` matches ``fmt`` (preserving order)."""
        return [e for e in self.entries if e.format == fmt]


class MeshManifest(_BaseManifest):
    """Manifest for mesh runs (one ``.vtu`` per step)."""

    kind: Literal["mesh"] = "mesh"


class VoxelManifest(_BaseManifest):
    """Manifest for voxel runs (one ``.vti``/``.npz`` per step)."""

    kind: Literal["voxel"] = "voxel"


__all__ = [
    "ManifestEntry",
    "ManifestFormat",
    "MeshManifest",
    "VoxelManifest",
]
