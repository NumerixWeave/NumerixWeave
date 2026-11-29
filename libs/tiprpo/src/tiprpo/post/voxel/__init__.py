"""Dense-voxel output writers: :class:`VTIWriter`, :class:`VTIAssembler`, :class:`NPZWriter`."""

from __future__ import annotations

from tiprpo.post.voxel.npz_writer import NPZWriter
from tiprpo.post.voxel.vti_assembler import VTIAssembler
from tiprpo.post.voxel.vti_writer import VTIWriter

__all__ = [
    "NPZWriter",
    "VTIAssembler",
    "VTIWriter",
]
