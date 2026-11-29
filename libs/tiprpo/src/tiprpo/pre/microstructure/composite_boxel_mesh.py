"""Composite-boxel HEX8 mesh and per-element interface geometry from a fine label image.

Entry points: :func:`composite_boxel_geometry` (classify each coarse block of an
xyz label image, fit the pair interface normal with ComBoNormal and measure the
cut area density), :func:`composite_boxel_hex8_mesh` (the same plus the voxel
HEX8 mesh, one element per block), :func:`write_composite_boxel_geometry` /
:func:`load_composite_boxel_geometry` (the per-element NPZ).

Element ids follow :mod:`tiprpo.pre.mesh.voxel_hex8`: block ``(ix, iy, iz)`` is
element ``ix + nx * (iy + ny * iz)``. Pair codes, runtime material ids and kinds
are the ones of :mod:`tiprpo.pre.microstructure.composite_boxel_bundle`
(pure phase ``p`` -> ``p``; unordered pair -> ``4 + pair code``; three or more
phases -> ``10``). For each pair the plus phase is the lower phase id unless
``pairs`` says otherwise; ``c_plus`` is the plus fraction and the normal points
out of the plus phase. ``a_gamma = A_cut / V_elem`` (1/length) is the exact area
of the plane that cuts ``c_plus`` off the element box along that normal.

Normals default to non-periodic (free faces): a meshed specimen has free
surfaces, and the periodic stencil would read a phase change across the box as
an interface at the faces. Pass ``periodic_normals=True`` for an RVE.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tiprpo.pre.mesh.voxel_hex8 import VoxelHexMesh, voxel_hex8_mesh
from tiprpo.pre.microstructure.composite_boxel_bundle import (
    KIND_MULTIPHASE,
    KIND_PAIR,
    KIND_PURE,
    MULTIPHASE_RUNTIME,
    PAIR_CODE,
    PAIR_CODE_NONE,
    PAIR_RUNTIME,
    UNORDERED_PAIRS,
)
from tiprpo.pre.microstructure.interface_area import plane_box_cut

__all__ = [
    "GEOMETRY_SCHEMA_VERSION",
    "CompositeBoxelGeometry",
    "composite_boxel_geometry",
    "composite_boxel_hex8_mesh",
    "load_composite_boxel_geometry",
    "write_composite_boxel_geometry",
]

GEOMETRY_SCHEMA_VERSION = 1
N_PHASES = 4

_PER_ELEMENT_KEYS = (
    "elem_id",
    "mat_id",
    "kind",
    "pair_code",
    "c_plus",
    "normal",
    "a_gamma",
    "phase_fractions",
)


@dataclass(frozen=True)
class CompositeBoxelGeometry:
    """Per-element composite-boxel geometry (all elements, element-id order).

    Pure and multiphase elements carry ``pair_code = 255`` and zero ``c_plus``,
    ``normal`` and ``a_gamma``. ``pair_plus_phase[code]`` / ``pair_minus_phase[code]``
    give the plus/minus phase of each pair code (-1 for a pair that never occurs).
    """

    elem_id: np.ndarray  # (n_elem,) int64
    mat_id: np.ndarray  # (n_elem,) int32 runtime material id
    kind: np.ndarray  # (n_elem,) uint8: 0 pure, 1 pair, 2 multiphase
    pair_code: np.ndarray  # (n_elem,) uint8
    c_plus: np.ndarray  # (n_elem,) float64
    normal: np.ndarray  # (n_elem, 3) float64, unit, out of the plus phase
    a_gamma: np.ndarray  # (n_elem,) float64, 1/length
    phase_fractions: np.ndarray  # (n_elem, 4) float64
    pair_plus_phase: np.ndarray  # (6,) int32
    pair_minus_phase: np.ndarray  # (6,) int32
    shape_xyz: tuple[int, int, int]
    element_size_xyz: tuple[float, float, float]
    block_shape: tuple[int, int, int]
    periodic_normals: bool

    @property
    def n_elem(self) -> int:
        return int(self.elem_id.shape[0])

    def grid(self, name: str) -> np.ndarray:
        """Per-element array ``name`` reshaped to the ``(nx, ny, nz[, ...])`` block grid."""
        arr = np.asarray(getattr(self, name))
        nx, ny, nz = self.shape_xyz
        return arr.reshape((nx, ny, nz, *arr.shape[1:]), order="F")

    def pair_elements(self, code: int) -> np.ndarray:
        """Element ids of pair code ``code`` (ascending)."""
        return self.elem_id[(self.kind == KIND_PAIR) & (self.pair_code == int(code))]


def _as_triple(value, name: str, cast) -> tuple:
    arr = np.asarray(value).reshape(-1)
    if arr.shape == (1,):
        arr = np.repeat(arr, 3)
    if arr.shape != (3,):
        raise ValueError(f"{name} must be a scalar or a 3-sequence; got {value!r}")
    return tuple(cast(v) for v in arr)


def _resolve_pairs(pairs: Sequence[Sequence[int]] | None) -> dict[tuple[int, int], tuple[int, int]]:
    """Unordered pair -> (plus, minus); defaults to plus = lower phase id."""
    resolved = {pair: (pair[0], pair[1]) for pair in UNORDERED_PAIRS}
    for entry in pairs or ():
        plus, minus = (int(v) for v in entry)
        if plus == minus or not (0 <= plus < N_PHASES and 0 <= minus < N_PHASES):
            raise ValueError(f"pair ({plus}, {minus}) must name two distinct phases in 0..3")
        resolved[(min(plus, minus), max(plus, minus))] = (plus, minus)
    return resolved


def composite_boxel_geometry(
    labels_xyz: np.ndarray,
    block_shape: Sequence[int] | int,
    element_size: Sequence[float] | float,
    *,
    pairs: Sequence[Sequence[int]] | None = None,
    periodic_normals: bool = False,
) -> CompositeBoxelGeometry:
    """Classify the blocks of a fine phase-label image and fit each pair element's plane.

    ``labels_xyz`` holds phase ids 0..3 on the fine grid; ``block_shape`` fine voxels
    per element (must divide the image); ``element_size`` the element edge lengths.
    Raises if a pair element ends up with no fitted normal or a zero cut area.
    ComBoNormal needs at least 3 fine voxels per block edge to tell an axis-aligned
    plane from the in-plane directions (the two interface layers of a step span one
    voxel); 4 or more is the practical minimum.
    """
    labels = np.asarray(labels_xyz)
    if labels.ndim != 3:
        raise ValueError(f"labels_xyz must be 3-D (x, y, z); got shape {labels.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels_xyz must be an integer array of phase ids")
    if labels.size == 0 or labels.min() < 0 or labels.max() >= N_PHASES:
        raise ValueError("labels_xyz must hold phase ids in 0..3")
    block = _as_triple(block_shape, "block_shape", int)
    if min(block) < 1:
        raise ValueError(f"block_shape entries must be >= 1; got {block}")
    h = _as_triple(element_size, "element_size", float)
    if not all(np.isfinite(v) and v > 0.0 for v in h):
        raise ValueError(f"element_size must be finite and positive; got {h}")
    fx, fy, fz = labels.shape
    bx, by, bz = block
    if fx % bx or fy % by or fz % bz:
        raise ValueError(f"image shape {labels.shape} is not divisible by block_shape {block}")
    nx, ny, nz = fx // bx, fy // by, fz // bz
    n_block = bx * by * bz

    blocks = labels.reshape(nx, bx, ny, by, nz, bz)
    counts = np.stack(
        [np.sum(blocks == p, axis=(1, 3, 5), dtype=np.int64) for p in range(N_PHASES)], axis=-1
    )
    n_active = (counts > 0).sum(axis=-1)
    fractions = counts.astype(np.float64) / float(n_block)

    grid = (nx, ny, nz)
    mat_id = np.zeros(grid, dtype=np.int32)
    kind = np.full(grid, KIND_PURE, dtype=np.uint8)
    pair_code = np.full(grid, PAIR_CODE_NONE, dtype=np.uint8)
    c_plus = np.zeros(grid, dtype=np.float64)
    normal = np.zeros((*grid, 3), dtype=np.float64)
    a_gamma = np.zeros(grid, dtype=np.float64)

    pure = n_active == 1
    mat_id[pure] = np.argmax(counts, axis=-1)[pure]
    multi = n_active >= 3
    kind[multi] = KIND_MULTIPHASE
    mat_id[multi] = MULTIPHASE_RUNTIME

    orientation = _resolve_pairs(pairs)
    plus_of = np.full(len(UNORDERED_PAIRS), -1, dtype=np.int32)
    minus_of = np.full(len(UNORDERED_PAIRS), -1, dtype=np.int32)
    v_elem = float(h[0] * h[1] * h[2])
    fine_l_zyx = (h[2] / bz, h[1] / by, h[0] / bx)
    domain_zyx = (nz * h[2], ny * h[1], nx * h[0])

    for pair in UNORDERED_PAIRS:
        i, j = pair
        mask = (n_active == 2) & (counts[..., i] > 0) & (counts[..., j] > 0)
        if not np.any(mask):
            continue
        plus, minus = orientation[pair]
        code = PAIR_CODE[pair]
        plus_of[code], minus_of[code] = plus, minus
        kind[mask] = KIND_PAIR
        mat_id[mask] = PAIR_RUNTIME[pair]
        pair_code[mask] = code
        c_plus[mask] = fractions[..., plus][mask]
        normal[mask] = _pair_normals(
            labels == plus, mask, block, fine_l_zyx, domain_zyx, periodic_normals
        )
        coords = np.argwhere(mask)
        n_sel = normal[mask]
        norms = np.linalg.norm(n_sel, axis=1)
        if np.any(norms < 0.5):
            bad = coords[int(np.argmin(norms))]
            raise ValueError(
                f"pair {{{plus}, {minus}}} element at block xyz {tuple(int(v) for v in bad)} "
                "has no fitted interface normal (no interface voxels inside the block)"
            )
        area, _offset = plane_box_cut(c_plus[mask], n_sel, h)
        if np.any(area <= 0.0):
            bad = coords[int(np.argmin(area))]
            raise ValueError(
                f"pair {{{plus}, {minus}}} element at block xyz {tuple(int(v) for v in bad)} "
                "has a zero interface cut area"
            )
        a_gamma[mask] = area / v_elem

    def flat(arr):
        return np.ascontiguousarray(arr.reshape((nx * ny * nz, *arr.shape[3:]), order="F"))

    n_elem = nx * ny * nz
    return CompositeBoxelGeometry(
        elem_id=np.arange(n_elem, dtype=np.int64),
        mat_id=flat(mat_id),
        kind=flat(kind),
        pair_code=flat(pair_code),
        c_plus=flat(c_plus),
        normal=flat(normal),
        a_gamma=flat(a_gamma),
        phase_fractions=flat(fractions),
        pair_plus_phase=plus_of,
        pair_minus_phase=minus_of,
        shape_xyz=grid,
        element_size_xyz=h,
        block_shape=block,
        periodic_normals=bool(periodic_normals),
    )


def _pair_normals(
    plus_xyz: np.ndarray,
    mask: np.ndarray,
    block: tuple[int, int, int],
    fine_l_zyx: tuple[float, float, float],
    domain_zyx: tuple[float, float, float],
    periodic: bool,
) -> np.ndarray:
    """ComBoNormal least-squares normals (xyz, out of plus) of the masked blocks."""
    from tiprpo.pre.microstructure.combo_normal_torch import (
        _require_torch,
        interface_strength_torch,
        supervoxel_normal_torch,
    )

    torch = _require_torch()
    img_zyx = torch.from_numpy(np.ascontiguousarray(plus_xyz.transpose(2, 1, 0)))
    iface = interface_strength_torch(img_zyx, domain_zyx, periodic=periodic, dtype=torch.float64)
    bx, by, bz = block
    out = []
    for ix, iy, iz in np.argwhere(mask):
        z0, y0, x0 = iz * bz, iy * by, ix * bx
        sub = (slice(z0, z0 + bz), slice(y0, y0 + by), slice(x0, x0 + bx))
        n, _classic = supervoxel_normal_torch(img_zyx[sub], iface[sub], fine_l_zyx)
        out.append(n.detach().cpu().numpy())
    return np.asarray(out, dtype=np.float64).reshape(-1, 3)


def composite_boxel_hex8_mesh(
    labels_xyz: np.ndarray,
    block_shape: Sequence[int] | int,
    element_size: Sequence[float] | float,
    *,
    origin: Sequence[float] = (0.0, 0.0, 0.0),
    pairs: Sequence[Sequence[int]] | None = None,
    periodic_normals: bool = False,
) -> tuple[VoxelHexMesh, CompositeBoxelGeometry]:
    """Return the voxel HEX8 mesh (regions = runtime material ids) and its geometry."""
    geom = composite_boxel_geometry(
        labels_xyz,
        block_shape,
        element_size,
        pairs=pairs,
        periodic_normals=periodic_normals,
    )
    mesh = voxel_hex8_mesh(geom.grid("mat_id"), geom.element_size_xyz, origin=origin)
    return mesh, geom


def write_composite_boxel_geometry(path: str | Path, geom: CompositeBoxelGeometry) -> Path:
    """Write the per-element geometry NPZ (uncompressed).

    Per-element keys (row = element id): ``elem_id``, ``mat_id``, ``kind``,
    ``pair_code``, ``c_plus``, ``normal`` (n, 3), ``a_gamma``, ``phase_fractions``
    (n, 4). Global keys: ``schema_version``, ``pair_plus_phase`` / ``pair_minus_phase``
    (6,), ``shape_xyz``, ``element_size_xyz``, ``block_shape``, ``periodic_normals``.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        schema_version=np.int64(GEOMETRY_SCHEMA_VERSION),
        elem_id=geom.elem_id,
        mat_id=geom.mat_id,
        kind=geom.kind,
        pair_code=geom.pair_code,
        c_plus=geom.c_plus,
        normal=geom.normal,
        a_gamma=geom.a_gamma,
        phase_fractions=geom.phase_fractions,
        pair_plus_phase=geom.pair_plus_phase,
        pair_minus_phase=geom.pair_minus_phase,
        shape_xyz=np.asarray(geom.shape_xyz, dtype=np.int64),
        element_size_xyz=np.asarray(geom.element_size_xyz, dtype=np.float64),
        block_shape=np.asarray(geom.block_shape, dtype=np.int64),
        periodic_normals=np.bool_(geom.periodic_normals),
    )
    return out


def load_composite_boxel_geometry(path: str | Path) -> CompositeBoxelGeometry:
    """Read and validate a geometry NPZ written by :func:`write_composite_boxel_geometry`."""
    src = Path(path)
    with np.load(src) as data:
        missing = [k for k in ("schema_version", *_PER_ELEMENT_KEYS) if k not in data.files]
        if missing:
            raise ValueError(f"{src}: composite-boxel geometry is missing {missing}")
        version = int(data["schema_version"])
        if version != GEOMETRY_SCHEMA_VERSION:
            raise ValueError(
                f"{src}: geometry schema_version {version} != {GEOMETRY_SCHEMA_VERSION}"
            )
        arrays = {k: np.asarray(data[k]) for k in data.files}
    n = int(arrays["elem_id"].shape[0])
    if not np.array_equal(arrays["elem_id"], np.arange(n)):
        raise ValueError(f"{src}: elem_id must be 0..n-1 in order")
    for key in _PER_ELEMENT_KEYS:
        if arrays[key].shape[0] != n:
            raise ValueError(f"{src}: {key} has {arrays[key].shape[0]} rows, expected {n}")
    pair = arrays["kind"] == KIND_PAIR
    if np.any(arrays["pair_code"][pair] >= len(UNORDERED_PAIRS)):
        raise ValueError(f"{src}: a pair element has an invalid pair_code")
    if np.any(arrays["a_gamma"][pair] <= 0.0):
        raise ValueError(f"{src}: a pair element has a non-positive a_gamma")
    c = arrays["c_plus"][pair]
    if np.any((c <= 0.0) | (c >= 1.0)):
        raise ValueError(f"{src}: pair element c_plus must lie strictly inside (0, 1)")
    norms = np.linalg.norm(arrays["normal"][pair], axis=1)
    if np.any(np.abs(norms - 1.0) > 1.0e-10):
        raise ValueError(f"{src}: pair element normals must be unit vectors")
    return CompositeBoxelGeometry(
        elem_id=arrays["elem_id"].astype(np.int64),
        mat_id=arrays["mat_id"].astype(np.int32),
        kind=arrays["kind"].astype(np.uint8),
        pair_code=arrays["pair_code"].astype(np.uint8),
        c_plus=arrays["c_plus"].astype(np.float64),
        normal=arrays["normal"].astype(np.float64),
        a_gamma=arrays["a_gamma"].astype(np.float64),
        phase_fractions=arrays["phase_fractions"].astype(np.float64),
        pair_plus_phase=arrays["pair_plus_phase"].astype(np.int32),
        pair_minus_phase=arrays["pair_minus_phase"].astype(np.int32),
        shape_xyz=tuple(int(v) for v in arrays["shape_xyz"]),
        element_size_xyz=tuple(float(v) for v in arrays["element_size_xyz"]),
        block_shape=tuple(int(v) for v in arrays["block_shape"]),
        periodic_normals=bool(arrays["periodic_normals"]),
    )
