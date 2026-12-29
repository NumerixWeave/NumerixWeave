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

Bodies and N phases (format version 2). With ``body_phase`` the labels are body ids (plies)
and ``body_phase[b]`` is the phase (the material card) of body ``b``; there are
``n_phases = max(body_phase) + 1`` phases, any number up to :data:`MAX_PHASES`. An element is
classified by the bodies it holds: one body is pure, two bodies a pair element, three or more
multiphase. A pair element joins two bodies of two phases, or of one phase (two touching plies
of one material). The pairs of phases that occur form the file's pair table
(``pair_plus_phase[k]``, ``pair_minus_phase[k]``, sorted by the unordered pair, same-phase pairs
included): the pair code of an element is its row. Runtime ids (mesh regions) follow from the
table: pure phase ``p`` is ``p``, multiphase is ``n_phases``, pair code ``k`` is
``n_phases + 1 + k``. The plus body of a two-phase pair is the body of the plus phase (the lower
phase id unless ``pairs`` says otherwise), of a same-phase pair the lower body id. Phase
fractions are stored sparsely (compressed rows: ``phase_fraction_offsets``,
``phase_fraction_phase``, ``phase_fraction_value``). Each pair element records its two bodies
(``body_plus`` / ``body_minus``) and each pure element its body. Hard limits, refused by name:
``n_phases <= MAX_PHASES = 32767`` (phase ids fit int16, so every pair code and runtime id fits
int32 whatever pairs occur) and body ids ``<= MAX_BODY_ID = 2**31 - 2`` (int32). Without
``body_phase`` the labels are phase ids 0..3 and the file is version 1, unchanged.

One boundary per element: the two sides of a pair element must each be one connected piece
of the block (6-connectivity of its fine voxels). A block where a side falls in two pieces
(``0|1|0``: a ply thinner than the element, or two boundaries in one element) has no single
cut plane and is refused, in both versions.

Boundaries on element faces (version 2). Two different bodies that touch across an element
face where neither element holds the other body make no pair element: the boundary lies
exactly on the face and the two bodies would be perfectly bonded, with no interface. That is
refused, naming the body pair and the two elements, unless ``allow_face_bonds`` opts in (``True``
for every body pair, or a list of body pairs); the allowed pairs found are recorded in
``face_bonds``. Version 1 (phase labels) does not check this.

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
    "BODY_GEOMETRY_SCHEMA_VERSION",
    "GEOMETRY_SCHEMA_VERSION",
    "MAX_BODY_ID",
    "MAX_PHASES",
    "CompositeBoxelGeometry",
    "composite_boxel_geometry",
    "composite_boxel_hex8_mesh",
    "load_composite_boxel_geometry",
    "write_composite_boxel_geometry",
]

#: Version of a geometry file written from phase labels.
GEOMETRY_SCHEMA_VERSION = 1
#: Version of a geometry file written from body labels (``body_phase``), with N phases.
BODY_GEOMETRY_SCHEMA_VERSION = 2
#: Phases of a version-1 (phase-label) geometry.
N_PHASES = 4
#: Most phases of a version-2 geometry: phase ids fit int16, so the pair codes and runtime ids
#: of even the full pair table (``n (n + 1) / 2`` pairs) fit int32.
MAX_PHASES = 2**15 - 1
#: Largest body id (int32; -1 marks "no body").
MAX_BODY_ID = 2**31 - 2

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
_BODY_ELEMENT_KEYS = ("body", "body_plus", "body_minus")
_V2_ELEMENT_KEYS = ("elem_id", "mat_id", "kind", "pair_code", "c_plus", "normal", "a_gamma")
_V2_GLOBAL_KEYS = (
    "n_phases",
    "pair_plus_phase",
    "pair_minus_phase",
    "phase_fraction_offsets",
    "phase_fraction_phase",
    "phase_fraction_value",
    "body_phase",
    "face_bonds",
)


@dataclass(frozen=True)
class CompositeBoxelGeometry:
    """Per-element composite-boxel geometry (all elements, element-id order).

    Pure and multiphase elements carry no pair code (``255`` in version 1, ``-1`` in version 2)
    and zero ``c_plus``, ``normal`` and ``a_gamma``. ``pair_plus_phase[code]`` /
    ``pair_minus_phase[code]`` give the plus/minus phase of each pair code: the 6 fixed codes
    in version 1 (-1 for a pair that never occurs), the pair table of the pairs that occur in
    version 2. Version 1 holds dense ``phase_fractions`` (n, 4); version 2 holds ``n_phases``,
    sparse fractions (``fraction_offsets`` / ``fraction_phase`` / ``fraction_value``), the body
    arrays (``body`` of a pure element, ``body_plus`` / ``body_minus`` of a pair element, -1
    elsewhere; ``body_phase[b]`` the phase of body ``b``) and ``face_bonds``, the body pairs
    allowed to touch on element faces that do touch there. Use :meth:`pair_region`,
    :meth:`multiphase_region` and :meth:`phase_fraction_matrix` for either version.
    """

    elem_id: np.ndarray  # (n_elem,) int64
    mat_id: np.ndarray  # (n_elem,) int32 runtime material id
    kind: np.ndarray  # (n_elem,) uint8: 0 pure, 1 pair, 2 multiphase
    pair_code: np.ndarray  # (n_elem,) uint8 (v1) or int32 (v2)
    c_plus: np.ndarray  # (n_elem,) float64
    normal: np.ndarray  # (n_elem, 3) float64, unit, out of the plus phase
    a_gamma: np.ndarray  # (n_elem,) float64, 1/length
    phase_fractions: np.ndarray | None  # (n_elem, 4) float64 in version 1, None in version 2
    pair_plus_phase: np.ndarray  # (6,) or (n_pairs,) int32
    pair_minus_phase: np.ndarray  # (6,) or (n_pairs,) int32
    shape_xyz: tuple[int, int, int]
    element_size_xyz: tuple[float, float, float]
    block_shape: tuple[int, int, int]
    periodic_normals: bool
    body: np.ndarray | None = None  # (n_elem,) int32
    body_plus: np.ndarray | None = None  # (n_elem,) int32
    body_minus: np.ndarray | None = None  # (n_elem,) int32
    body_phase: np.ndarray | None = None  # (n_body,) int32
    n_phases: int | None = None
    fraction_offsets: np.ndarray | None = None  # (n_elem + 1,) int64
    fraction_phase: np.ndarray | None = None  # (nnz,) int32
    fraction_value: np.ndarray | None = None  # (nnz,) float64
    face_bonds: np.ndarray | None = None  # (m, 2) int32 sorted body pairs

    @property
    def n_elem(self) -> int:
        return int(self.elem_id.shape[0])

    @property
    def schema_version(self) -> int:
        """1 for phase labels, 2 for body labels."""
        return GEOMETRY_SCHEMA_VERSION if self.body_phase is None else BODY_GEOMETRY_SCHEMA_VERSION

    def grid(self, name: str) -> np.ndarray:
        """Per-element array ``name`` reshaped to the ``(nx, ny, nz[, ...])`` block grid."""
        arr = np.asarray(getattr(self, name))
        nx, ny, nz = self.shape_xyz
        return arr.reshape((nx, ny, nz, *arr.shape[1:]), order="F")

    @property
    def phase_count(self) -> int:
        """Number of phase ids: 4 in version 1, ``n_phases`` in version 2."""
        return N_PHASES if self.n_phases is None else int(self.n_phases)

    @property
    def multiphase_region(self) -> int:
        """Runtime id of the elements with three or more phases (bodies)."""
        return MULTIPHASE_RUNTIME if self.n_phases is None else int(self.n_phases)

    @property
    def n_pair_codes(self) -> int:
        return len(self.pair_plus_phase)

    def pair_region(self, code: int) -> int:
        """Runtime id (mesh region) of pair code ``code``."""
        if self.n_phases is None:
            return int(PAIR_RUNTIME[UNORDERED_PAIRS[int(code)]])
        return int(self.n_phases) + 1 + int(code)

    def pair_code_of_region(self, region: int) -> int | None:
        """Pair code whose runtime id is ``region``; ``None`` for a pure or multiphase id."""
        region = int(region)
        if self.n_phases is None:
            code = region - 4
            return code if 0 <= code < len(UNORDERED_PAIRS) else None
        code = region - int(self.n_phases) - 1
        return code if 0 <= code < self.n_pair_codes else None

    def pair_regions(self) -> tuple[int, ...]:
        """Runtime ids of the pair codes of this geometry (all codes)."""
        return tuple(self.pair_region(code) for code in range(self.n_pair_codes))

    def phase_pair(self, code: int) -> tuple[int, int]:
        """Sorted phase pair of pair code ``code`` (``(p, p)`` for a same-phase pair)."""
        if self.n_phases is None:
            return UNORDERED_PAIRS[int(code)]
        a, b = int(self.pair_plus_phase[code]), int(self.pair_minus_phase[code])
        return (a, b) if a <= b else (b, a)

    def phase_fraction_matrix(self) -> np.ndarray:
        """Dense ``(n_elem, phase_count)`` phase fractions (expands version 2's sparse rows)."""
        if self.n_phases is None:
            return np.asarray(self.phase_fractions)
        out = np.zeros((self.n_elem, self.phase_count), dtype=np.float64)
        rows = np.repeat(np.arange(self.n_elem), np.diff(self.fraction_offsets))
        out[rows, self.fraction_phase] = self.fraction_value
        return out

    def pair_elements(self, code: int) -> np.ndarray:
        """Element ids of pair code ``code`` (ascending)."""
        return self.elem_id[(self.kind == KIND_PAIR) & (self.pair_code == int(code))]

    def body_pairs(self) -> tuple[tuple[int, int], ...]:
        """Sorted unordered body pairs of the pair elements (empty in version 1)."""
        if self.body_phase is None:
            return ()
        pair = self.kind == KIND_PAIR
        lo = np.minimum(self.body_plus[pair], self.body_minus[pair])
        hi = np.maximum(self.body_plus[pair], self.body_minus[pair])
        return tuple(sorted({(int(a), int(b)) for a, b in zip(lo, hi, strict=True)}))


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


def _resolve_body_phase(body_phase, labels: np.ndarray) -> np.ndarray:
    phases = np.asarray(body_phase)
    if phases.ndim != 1 or phases.size == 0 or not np.issubdtype(phases.dtype, np.integer):
        raise ValueError(
            "body_phase must be a non-empty 1-D sequence of integer phase ids (one per body)"
        )
    if phases.min() < 0 or phases.max() >= MAX_PHASES:
        raise ValueError(
            f"body_phase entries must be phase ids in 0..{MAX_PHASES - 1} (MAX_PHASES = "
            f"{MAX_PHASES}: phase ids fit int16); got min {int(phases.min())}, max "
            f"{int(phases.max())}"
        )
    if labels.max() > MAX_BODY_ID:
        raise ValueError(
            f"the label image holds body {int(labels.max())}; body ids must be at most "
            f"MAX_BODY_ID = {MAX_BODY_ID} (int32)"
        )
    if labels.max() >= phases.size:
        raise ValueError(
            f"the label image holds body {int(labels.max())} but body_phase gives phases for "
            f"bodies 0..{phases.size - 1} only"
        )
    return phases.astype(np.int32)


def _block_view(labels: np.ndarray, block: tuple[int, int, int]) -> np.ndarray:
    """``(nx, ny, nz, bx, by, bz)`` view of the fine image, one block per element."""
    fx, fy, fz = labels.shape
    bx, by, bz = block
    blocks = labels.reshape(fx // bx, bx, fy // by, by, fz // bz, bz)
    return blocks.transpose(0, 2, 4, 1, 3, 5)


def _piece_counts(inside: np.ndarray) -> np.ndarray:
    """Number of 6-connected pieces of ``True`` voxels in each block of ``(k, bx, by, bz)``."""
    k = inside.shape[0]
    if k == 0:
        return np.zeros(0, dtype=np.int64)
    big = np.iinfo(np.int64).max
    ids = np.arange(inside.size, dtype=np.int64).reshape(inside.shape)
    lab = np.where(inside, ids, big)
    while True:
        new = lab.copy()
        for axis in (1, 2, 3):
            for shift in (1, -1):
                rolled = np.roll(lab, shift, axis=axis)
                edge = [slice(None)] * 4
                edge[axis] = 0 if shift == 1 else -1
                rolled[tuple(edge)] = big  # no wrap across the block
                new = np.where(inside, np.minimum(new, rolled), big)
        if np.array_equal(new, lab):
            break
        lab = new
    roots = inside & (lab == ids)
    return roots.reshape(k, -1).sum(axis=1)


def _check_one_boundary(
    plus_xyz: np.ndarray,
    minus_xyz: np.ndarray,
    mask: np.ndarray,
    block: tuple[int, int, int],
    name: str,
) -> None:
    """Refuse a masked block whose plus or minus side is not one connected piece."""
    coords = np.argwhere(mask)
    if not coords.size:
        return
    plus = _block_view(plus_xyz, block)[mask]
    minus = _block_view(minus_xyz, block)[mask]
    pieces = np.maximum(_piece_counts(plus), _piece_counts(minus))
    bad = np.flatnonzero(pieces > 1)
    if bad.size:
        first = coords[int(bad[0])]
        raise ValueError(
            f"{name} element at block xyz {tuple(int(v) for v in first)} is crossed by more than "
            f"one boundary: a side of it falls in {int(pieces[bad[0]])} separate pieces "
            f"({bad.size} such element(s)). A pair element holds one cut plane; a ply thinner "
            "than the element, or two boundaries in one element, needs a finer block (smaller "
            "elements) or boundaries moved so that each cut element holds one."
        )


def composite_boxel_geometry(
    labels_xyz: np.ndarray,
    block_shape: Sequence[int] | int,
    element_size: Sequence[float] | float,
    *,
    pairs: Sequence[Sequence[int]] | None = None,
    periodic_normals: bool = False,
    body_phase: Sequence[int] | None = None,
    allow_face_bonds: bool | Sequence[Sequence[int]] = False,
) -> CompositeBoxelGeometry:
    """Classify the blocks of a fine label image and fit each pair element's plane.

    ``labels_xyz`` holds phase ids 0..3 on the fine grid, or body ids with ``body_phase``
    (the phase of each body, any number of phases; format version 2, see the module
    docstring); ``block_shape`` fine voxels per element (must divide the image);
    ``element_size`` the element edge lengths. ``pairs`` sets the plus phase of a pair of
    phases. ``allow_face_bonds`` (version 2) allows bodies to touch on element faces, perfectly
    bonded: ``True`` for every body pair or a list of body pairs. Raises if a pair element is
    crossed by more than one boundary, ends up with no fitted normal or a zero cut area, or
    (version 2) two bodies touch on an element face without that opt-in.
    ComBoNormal needs at least 3 fine voxels per block edge to tell an axis-aligned
    plane from the in-plane directions (the two interface layers of a step span one
    voxel); 4 or more is the practical minimum.
    """
    labels = np.asarray(labels_xyz)
    if labels.ndim != 3:
        raise ValueError(f"labels_xyz must be 3-D (x, y, z); got shape {labels.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels_xyz must be an integer array of phase ids")
    if body_phase is None:
        if labels.size == 0 or labels.min() < 0 or labels.max() >= N_PHASES:
            raise ValueError(
                "labels_xyz must hold phase ids in 0..3; for more phases pass body_phase "
                "(format version 2; body_phase=range(n) when the labels are phase ids)"
            )
        if allow_face_bonds is not False:
            raise ValueError("allow_face_bonds needs body labels (body_phase)")
    elif labels.size == 0 or labels.min() < 0:
        raise ValueError("labels_xyz must hold body ids >= 0")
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
    if body_phase is not None:
        return _body_geometry(
            labels,
            _resolve_body_phase(body_phase, labels),
            block,
            h,
            pairs=pairs,
            periodic_normals=periodic_normals,
            allow_face_bonds=allow_face_bonds,
        )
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
        _check_one_boundary(
            labels == plus, labels == minus, mask, block, f"pair {{{plus}, {minus}}}"
        )
        code = PAIR_CODE[pair]
        plus_of[code], minus_of[code] = plus, minus
        kind[mask] = KIND_PAIR
        mat_id[mask] = PAIR_RUNTIME[pair]
        pair_code[mask] = code
        c_plus[mask] = fractions[..., plus][mask]
        normal[mask] = _pair_normals(
            labels == plus, mask, block, fine_l_zyx, domain_zyx, periodic_normals
        )
        a_gamma[mask] = _cut_area_density(
            c_plus[mask], normal[mask], mask, h, v_elem, f"pair {{{plus}, {minus}}}"
        )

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


def _cut_area_density(c_sel, n_sel, mask, h, v_elem, name) -> np.ndarray:
    """``a_gamma`` of the masked elements; refuses a missing normal or a zero cut area."""
    coords = np.argwhere(mask)
    norms = np.linalg.norm(n_sel, axis=1)
    if np.any(norms < 0.5):
        bad = coords[int(np.argmin(norms))]
        raise ValueError(
            f"{name} element at block xyz {tuple(int(v) for v in bad)} "
            "has no fitted interface normal (no interface voxels inside the block)"
        )
    area, _offset = plane_box_cut(c_sel, n_sel, h)
    if np.any(area <= 0.0):
        bad = coords[int(np.argmin(area))]
        raise ValueError(
            f"{name} element at block xyz {tuple(int(v) for v in bad)} has a zero interface cut area"
        )
    return area / v_elem


def _resolve_pairs_n(
    pairs: Sequence[Sequence[int]] | None, n_phases: int
) -> dict[tuple[int, int], tuple[int, int]]:
    """Version 2: unordered phase pair -> (plus, minus) for the pairs ``pairs`` orients."""
    resolved: dict[tuple[int, int], tuple[int, int]] = {}
    for entry in pairs or ():
        plus, minus = (int(v) for v in entry)
        if plus == minus or not (0 <= plus < n_phases and 0 <= minus < n_phases):
            raise ValueError(
                f"pair ({plus}, {minus}) must name two distinct phases in 0..{n_phases - 1} "
                "(the phases of body_phase)"
            )
        resolved[(min(plus, minus), max(plus, minus))] = (plus, minus)
    return resolved


def _sparse_fractions(
    phase_labels: np.ndarray, block: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compressed rows of the phase fractions of each block (element-id order, phases sorted)."""
    view = _block_view(phase_labels, block)
    nx, ny, nz = view.shape[:3]
    n_block = int(np.prod(view.shape[3:]))
    rows = view.reshape(nx, ny, nz, n_block)
    rows = np.sort(rows.reshape(nx * ny * nz, n_block, order="F"), axis=1)
    start = np.ones(rows.shape, dtype=bool)
    start[:, 1:] = rows[:, 1:] != rows[:, :-1]
    flat_start = np.flatnonzero(start.reshape(-1))
    ends = np.append(flat_start[1:], rows.size)
    value = (ends - flat_start).astype(np.float64) / float(n_block)
    phase = rows.reshape(-1)[flat_start].astype(np.int32)
    offsets = np.zeros(rows.shape[0] + 1, dtype=np.int64)
    np.cumsum(start.sum(axis=1), out=offsets[1:])
    return offsets, phase, value


def _face_contacts(
    labels: np.ndarray,
    block: tuple[int, int, int],
    held: tuple[np.ndarray, np.ndarray],
    multi: np.ndarray,
    periodic: bool,
) -> dict[tuple[int, int], tuple[int, tuple[int, ...], tuple[int, ...]]]:
    """Body pairs touching across an element face that neither element joins.

    ``held`` gives the (up to two) bodies of each element on the coarse grid (-1 for none);
    multiphase elements are skipped. Returns ``{(lo, hi): (element faces, block xyz, block
    xyz)}``, with the first such face's two elements.
    """
    found: dict[tuple[int, int], list] = {}
    grid = held[0].shape
    for axis in range(3):
        b = block[axis]
        n = grid[axis]
        cuts = list(range(1, n)) + ([0] if periodic else [])
        if not cuts:
            continue
        left_idx = np.array([(c - 1) % n for c in cuts])
        left = np.take(labels, left_idx * b + b - 1, axis=axis)
        right = np.take(labels, np.array(cuts) * b, axis=axis)
        diff = np.argwhere(left != right)
        if not diff.size:
            continue
        a = left[tuple(diff.T)]
        c = right[tuple(diff.T)]
        coarse = diff // np.array(block)
        coarse[:, axis] = left_idx[diff[:, axis]]
        el_left = tuple(coarse.T)
        coarse_r = coarse.copy()
        coarse_r[:, axis] = np.array(cuts)[diff[:, axis]]
        el_right = tuple(coarse_r.T)
        left_holds_c = (held[0][el_left] == c) | (held[1][el_left] == c)
        right_holds_a = (held[0][el_right] == a) | (held[1][el_right] == a)
        bad = ~(left_holds_c | right_holds_a | multi[el_left] | multi[el_right])
        for i in np.flatnonzero(bad):
            key = (int(min(a[i], c[i])), int(max(a[i], c[i])))
            entry = found.setdefault(key, [set(), None, None])
            entry[0].add((axis, *(int(v) for v in coarse[i])))
            if entry[1] is None:
                entry[1] = tuple(int(v) for v in coarse[i])
                entry[2] = tuple(int(v) for v in coarse_r[i])
    return {key: (len(v[0]), v[1], v[2]) for key, v in found.items()}


def _resolve_face_bonds(allow, contacts: dict, body_phase: np.ndarray) -> np.ndarray:
    """Refuse face contacts not allowed; return the allowed ones as an (m, 2) int32 array."""
    if allow is True:
        allowed = set(contacts)
    elif allow is False or allow is None:
        allowed = set()
    else:
        allowed = set()
        for entry in allow:
            pair = tuple(int(v) for v in entry)
            if len(pair) != 2 or pair[0] == pair[1]:
                raise ValueError(f"allow_face_bonds entry {entry!r} must name two different bodies")
            allowed.add((min(pair), max(pair)))
        absent = sorted(allowed - set(contacts))
        if absent:
            raise ValueError(
                f"allow_face_bonds lists body pair(s) {absent} that do not touch on an element "
                "face; remove them (a stale entry would hide a later change of the geometry)"
            )
    refused = sorted(set(contacts) - allowed)
    if refused:
        a, b = refused[0]
        faces, left, right = contacts[refused[0]]
        others = (
            f" and {len(refused) - 1} other body pair(s) {refused[1:6]}" if len(refused) > 1 else ""
        )
        raise ValueError(
            f"bodies {a} and {b} (phases {int(body_phase[a])}, {int(body_phase[b])}) touch on "
            f"{faces} element face(s), first between elements at block xyz {left} and {right}, "
            f"with no pair element between them{others}: that boundary lies exactly on element "
            "faces and would be perfectly bonded, with no interface. Move the boundary into the "
            "elements (shift the image or change block_shape), or pass allow_face_bonds=True "
            "(or a list of body pairs) if a perfect bond is intended."
        )
    keys = sorted(allowed)
    return np.asarray(keys, dtype=np.int32).reshape(-1, 2)


def _body_geometry(
    labels: np.ndarray,
    body_phase: np.ndarray,
    block: tuple[int, int, int],
    h: tuple[float, float, float],
    *,
    pairs: Sequence[Sequence[int]] | None,
    periodic_normals: bool,
    allow_face_bonds,
) -> CompositeBoxelGeometry:
    """Version-2 classification by bodies, N phases (see the module docstring)."""
    fx, fy, fz = labels.shape
    bx, by, bz = block
    nx, ny, nz = fx // bx, fy // by, fz // bz
    n_block = bx * by * bz
    grid = (nx, ny, nz)
    n_phases = int(body_phase.max()) + 1
    orientation = _resolve_pairs_n(pairs, n_phases)

    offsets, frac_phase, frac_value = _sparse_fractions(body_phase[labels], block)

    # Bodies of each block: sorted fine labels, their distinct count, lowest and highest.
    sorted_bodies = np.sort(_block_view(labels, block).reshape(*grid, n_block), axis=-1)
    n_bodies = 1 + np.count_nonzero(np.diff(sorted_bodies, axis=-1), axis=-1)
    lo = sorted_bodies[..., 0].astype(np.int32)
    hi = sorted_bodies[..., -1].astype(np.int32)
    del sorted_bodies

    mat_id = np.zeros(grid, dtype=np.int32)
    kind = np.full(grid, KIND_PURE, dtype=np.uint8)
    pair_code = np.full(grid, -1, dtype=np.int32)
    c_plus = np.zeros(grid, dtype=np.float64)
    normal = np.zeros((*grid, 3), dtype=np.float64)
    a_gamma = np.zeros(grid, dtype=np.float64)
    body = np.full(grid, -1, dtype=np.int32)
    body_plus = np.full(grid, -1, dtype=np.int32)
    body_minus = np.full(grid, -1, dtype=np.int32)

    pure = n_bodies == 1
    body[pure] = lo[pure]
    mat_id[pure] = body_phase[lo[pure]]
    multi = n_bodies >= 3
    kind[multi] = KIND_MULTIPHASE
    mat_id[multi] = n_phases

    # Pair table: the unordered phase pairs that occur, sorted (int64 keys lo * n + hi).
    two = n_bodies == 2
    phase_lo = body_phase[lo]
    phase_hi = body_phase[hi]
    p_min = np.minimum(phase_lo, phase_hi).astype(np.int64)
    p_max = np.maximum(phase_lo, phase_hi).astype(np.int64)
    key = p_min * n_phases + p_max
    table = np.unique(key[two])
    plus_of = np.empty(table.size, dtype=np.int32)
    minus_of = np.empty(table.size, dtype=np.int32)
    for code, k in enumerate(table):
        i, j = int(k // n_phases), int(k % n_phases)
        mask = two & (key == k)
        if i == j:
            plus_phase = minus_phase = i
            plus_is_lo = np.ones(grid, dtype=bool)
        else:
            plus_phase, minus_phase = orientation.get((i, j), (i, j))
            plus_is_lo = phase_lo == plus_phase
        plus_of[code], minus_of[code] = plus_phase, minus_phase
        kind[mask] = KIND_PAIR
        mat_id[mask] = n_phases + 1 + code
        pair_code[mask] = code
        body_plus[mask] = np.where(plus_is_lo, lo, hi)[mask]
        body_minus[mask] = np.where(plus_is_lo, hi, lo)[mask]

    pair = kind == KIND_PAIR
    contacts = _face_contacts(
        labels,
        block,
        (np.where(pair, body_plus, body), body_minus),
        multi,
        bool(periodic_normals),
    )
    face_bonds = _resolve_face_bonds(allow_face_bonds, contacts, body_phase)

    v_elem = float(h[0] * h[1] * h[2])
    fine_l_zyx = (h[2] / bz, h[1] / by, h[0] / bx)
    domain_zyx = (nz * h[2], ny * h[1], nx * h[0])
    # One normal fit per plus body: the indicator of that body over the whole image.
    for b in np.unique(body_plus[pair]):
        mask = pair & (body_plus == b)
        inside = labels == b
        for other in np.unique(body_minus[mask]):
            sub = mask & (body_minus == other)
            name = (
                f"body pair {{{int(b)}, {int(other)}}} (phases {int(body_phase[b])}, "
                f"{int(body_phase[other])})"
            )
            _check_one_boundary(inside, labels == other, sub, block, name)
        c_plus[mask] = np.sum(_block_view(inside, block), axis=(3, 4, 5), dtype=np.int64)[
            mask
        ] / float(n_block)
        normal[mask] = _pair_normals(inside, mask, block, fine_l_zyx, domain_zyx, periodic_normals)
        a_gamma[mask] = _cut_area_density(
            c_plus[mask], normal[mask], mask, h, v_elem, f"body {int(b)} pair"
        )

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
        phase_fractions=None,
        pair_plus_phase=plus_of,
        pair_minus_phase=minus_of,
        shape_xyz=grid,
        element_size_xyz=h,
        block_shape=block,
        periodic_normals=bool(periodic_normals),
        body=flat(body),
        body_plus=flat(body_plus),
        body_minus=flat(body_minus),
        body_phase=body_phase.copy(),
        n_phases=n_phases,
        fraction_offsets=offsets,
        fraction_phase=frac_phase,
        fraction_value=frac_value,
        face_bonds=face_bonds,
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
    body_phase: Sequence[int] | None = None,
    allow_face_bonds: bool | Sequence[Sequence[int]] = False,
) -> tuple[VoxelHexMesh, CompositeBoxelGeometry]:
    """Return the voxel HEX8 mesh (regions = runtime material ids) and its geometry."""
    geom = composite_boxel_geometry(
        labels_xyz,
        block_shape,
        element_size,
        pairs=pairs,
        periodic_normals=periodic_normals,
        body_phase=body_phase,
        allow_face_bonds=allow_face_bonds,
    )
    mesh = voxel_hex8_mesh(geom.grid("mat_id"), geom.element_size_xyz, origin=origin)
    return mesh, geom


def write_composite_boxel_geometry(path: str | Path, geom: CompositeBoxelGeometry) -> Path:
    """Write the per-element geometry NPZ (uncompressed).

    Version 1 (phase labels). Per-element keys (row = element id): ``elem_id``, ``mat_id``,
    ``kind``, ``pair_code`` (uint8, 255 none), ``c_plus``, ``normal`` (n, 3), ``a_gamma``,
    ``phase_fractions`` (n, 4). Global keys: ``schema_version``, ``pair_plus_phase`` /
    ``pair_minus_phase`` (6,), ``shape_xyz``, ``element_size_xyz``, ``block_shape``,
    ``periodic_normals``.

    Version 2 (body labels, N phases). The same per-element keys without
    ``phase_fractions``, ``pair_code`` int32 (-1 none), plus ``body``, ``body_plus``,
    ``body_minus`` (int32). Global keys: ``schema_version``, ``n_phases``, the pair table
    ``pair_plus_phase`` / ``pair_minus_phase`` (n_pairs,), the sparse phase fractions
    ``phase_fraction_offsets`` (n + 1,) int64, ``phase_fraction_phase`` (nnz,) int32,
    ``phase_fraction_value`` (nnz,), ``body_phase`` (n_body,), ``face_bonds`` (m, 2) int32,
    and the grid keys of version 1.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if geom.n_phases is None:
        arrays = {
            "schema_version": np.int64(geom.schema_version),
            "elem_id": geom.elem_id,
            "mat_id": geom.mat_id,
            "kind": geom.kind,
            "pair_code": geom.pair_code,
            "c_plus": geom.c_plus,
            "normal": geom.normal,
            "a_gamma": geom.a_gamma,
            "phase_fractions": geom.phase_fractions,
            "pair_plus_phase": geom.pair_plus_phase,
            "pair_minus_phase": geom.pair_minus_phase,
            "shape_xyz": np.asarray(geom.shape_xyz, dtype=np.int64),
            "element_size_xyz": np.asarray(geom.element_size_xyz, dtype=np.float64),
            "block_shape": np.asarray(geom.block_shape, dtype=np.int64),
            "periodic_normals": np.bool_(geom.periodic_normals),
        }
    else:
        arrays = {
            "schema_version": np.int64(geom.schema_version),
            "elem_id": geom.elem_id,
            "mat_id": geom.mat_id,
            "kind": geom.kind,
            "pair_code": geom.pair_code,
            "c_plus": geom.c_plus,
            "normal": geom.normal,
            "a_gamma": geom.a_gamma,
            "body": geom.body,
            "body_plus": geom.body_plus,
            "body_minus": geom.body_minus,
            "n_phases": np.int64(geom.n_phases),
            "pair_plus_phase": geom.pair_plus_phase,
            "pair_minus_phase": geom.pair_minus_phase,
            "phase_fraction_offsets": geom.fraction_offsets,
            "phase_fraction_phase": geom.fraction_phase,
            "phase_fraction_value": geom.fraction_value,
            "body_phase": geom.body_phase,
            "face_bonds": geom.face_bonds,
            "shape_xyz": np.asarray(geom.shape_xyz, dtype=np.int64),
            "element_size_xyz": np.asarray(geom.element_size_xyz, dtype=np.float64),
            "block_shape": np.asarray(geom.block_shape, dtype=np.int64),
            "periodic_normals": np.bool_(geom.periodic_normals),
        }
    np.savez(out, **arrays)
    return out


def _check_v2(src, arrays: dict[str, np.ndarray], n: int) -> None:
    """Validate the N-phase table, regions, sparse fractions and bodies of a version-2 file."""
    missing = [k for k in (*_BODY_ELEMENT_KEYS, *_V2_GLOBAL_KEYS) if k not in arrays]
    if missing:
        raise ValueError(f"{src}: version-2 composite-boxel geometry is missing {missing}")
    for key in _BODY_ELEMENT_KEYS:
        if arrays[key].shape != (n,):
            raise ValueError(f"{src}: {key} has shape {arrays[key].shape}, expected ({n},)")
    n_phases = int(arrays["n_phases"])
    if not 1 <= n_phases <= MAX_PHASES:
        raise ValueError(f"{src}: n_phases {n_phases} must lie in 1..MAX_PHASES ({MAX_PHASES})")
    body_phase = arrays["body_phase"]
    if body_phase.ndim != 1 or body_phase.size == 0:
        raise ValueError(f"{src}: body_phase must be a non-empty 1-D array")
    if body_phase.min() < 0 or body_phase.max() >= n_phases:
        raise ValueError(f"{src}: body_phase entries must be phase ids in 0..{n_phases - 1}")
    if body_phase.size - 1 > MAX_BODY_ID:
        raise ValueError(f"{src}: more bodies than MAX_BODY_ID = {MAX_BODY_ID} allows")

    plus_of, minus_of = arrays["pair_plus_phase"], arrays["pair_minus_phase"]
    if plus_of.ndim != 1 or plus_of.shape != minus_of.shape:
        raise ValueError(f"{src}: pair_plus_phase / pair_minus_phase must be equal 1-D arrays")
    n_pairs = int(plus_of.size)
    if n_pairs and (
        min(plus_of.min(), minus_of.min()) < 0 or max(plus_of.max(), minus_of.max()) >= n_phases
    ):
        raise ValueError(f"{src}: the pair table names a phase outside 0..{n_phases - 1}")
    keys = np.minimum(plus_of, minus_of).astype(np.int64) * n_phases + np.maximum(
        plus_of, minus_of
    ).astype(np.int64)
    if np.any(np.diff(keys) <= 0):
        raise ValueError(f"{src}: the pair table must list distinct phase pairs in sorted order")

    kind, mat_id, code = arrays["kind"], arrays["mat_id"], arrays["pair_code"]
    if not np.issubdtype(code.dtype, np.signedinteger):
        raise ValueError(f"{src}: version-2 pair_code must be a signed integer array")
    pure, pair = kind == KIND_PURE, kind == KIND_PAIR
    multi = kind == KIND_MULTIPHASE
    if np.any(~(pure | pair | multi)):
        raise ValueError(f"{src}: an element has an unknown kind")
    if np.any(code[~pair] != -1):
        raise ValueError(f"{src}: a pure or multiphase element carries a pair_code")
    if np.any((code[pair] < 0) | (code[pair] >= n_pairs)):
        raise ValueError(f"{src}: a pair element has a pair_code outside the pair table")
    if np.setdiff1d(np.arange(n_pairs), code[pair]).size:
        raise ValueError(f"{src}: the pair table lists a pair that no element holds")
    if np.any(mat_id[multi] != n_phases):
        raise ValueError(f"{src}: a multiphase element's runtime id is not n_phases")
    if np.any(mat_id[pair] != n_phases + 1 + code[pair].astype(np.int64)):
        raise ValueError(f"{src}: a pair element's runtime id does not match its pair_code")

    offsets = arrays["phase_fraction_offsets"]
    f_phase, f_value = arrays["phase_fraction_phase"], arrays["phase_fraction_value"]
    if offsets.shape != (n + 1,) or offsets[0] != 0 or np.any(np.diff(offsets) < 1):
        raise ValueError(f"{src}: phase_fraction_offsets must rise from 0, one row per element")
    nnz = int(offsets[-1])
    if f_phase.shape != (nnz,) or f_value.shape != (nnz,):
        raise ValueError(f"{src}: phase_fraction_phase / _value must hold {nnz} entries")
    if nnz and (f_phase.min() < 0 or f_phase.max() >= n_phases):
        raise ValueError(f"{src}: phase_fraction_phase names a phase outside 0..{n_phases - 1}")
    if np.any((f_value <= 0.0) | (f_value > 1.0)):
        raise ValueError(f"{src}: phase fractions must lie in (0, 1]")
    rows = np.repeat(np.arange(n), np.diff(offsets))
    same_row = rows[1:] == rows[:-1]
    if np.any(same_row & (np.diff(f_phase.astype(np.int64)) <= 0)):
        raise ValueError(f"{src}: the phases of an element's fractions must rise")
    if np.any(np.abs(np.bincount(rows, weights=f_value, minlength=n) - 1.0) > 1.0e-12):
        raise ValueError(f"{src}: an element's phase fractions do not sum to 1")

    n_body = body_phase.size
    body = arrays["body"][pure]
    if np.any((body < 0) | (body >= n_body)) or np.any(body_phase[body] != mat_id[pure]):
        raise ValueError(f"{src}: a pure element's body is unknown or of another phase")
    plus, minus = arrays["body_plus"][pair], arrays["body_minus"][pair]
    if np.any((plus < 0) | (plus >= n_body) | (minus < 0) | (minus >= n_body)):
        raise ValueError(f"{src}: a pair element names an unknown body")
    if np.any(plus == minus):
        raise ValueError(f"{src}: a pair element must join two different bodies")
    codes = code[pair].astype(np.int64)
    if np.any(body_phase[plus] != plus_of[codes]) or np.any(body_phase[minus] != minus_of[codes]):
        raise ValueError(f"{src}: a pair element's bodies are not of its pair's phases")

    bonds = arrays["face_bonds"]
    if bonds.ndim != 2 or bonds.shape[1] != 2:
        raise ValueError(f"{src}: face_bonds must have shape (m, 2)")
    if bonds.size and (
        bonds.min() < 0 or bonds.max() >= n_body or np.any(bonds[:, 0] >= bonds[:, 1])
    ):
        raise ValueError(f"{src}: face_bonds must list body pairs (lo < hi) of known bodies")


def load_composite_boxel_geometry(path: str | Path) -> CompositeBoxelGeometry:
    """Read and validate a geometry NPZ written by :func:`write_composite_boxel_geometry`."""
    src = Path(path)
    with np.load(src) as data:
        if "schema_version" not in data.files:
            raise ValueError(f"{src}: composite-boxel geometry is missing ['schema_version']")
        version = int(data["schema_version"])
        if version not in (GEOMETRY_SCHEMA_VERSION, BODY_GEOMETRY_SCHEMA_VERSION):
            raise ValueError(
                f"{src}: geometry schema_version {version} is not "
                f"{GEOMETRY_SCHEMA_VERSION} or {BODY_GEOMETRY_SCHEMA_VERSION}"
            )
        element_keys = _PER_ELEMENT_KEYS if version == GEOMETRY_SCHEMA_VERSION else _V2_ELEMENT_KEYS
        missing = [k for k in ("schema_version", *element_keys) if k not in data.files]
        if missing:
            raise ValueError(f"{src}: composite-boxel geometry is missing {missing}")
        arrays = {k: np.asarray(data[k]) for k in data.files}
    n = int(arrays["elem_id"].shape[0])
    if not np.array_equal(arrays["elem_id"], np.arange(n)):
        raise ValueError(f"{src}: elem_id must be 0..n-1 in order")
    for key in element_keys:
        if arrays[key].shape[0] != n:
            raise ValueError(f"{src}: {key} has {arrays[key].shape[0]} rows, expected {n}")
    pair = arrays["kind"] == KIND_PAIR
    if version == GEOMETRY_SCHEMA_VERSION and np.any(
        arrays["pair_code"][pair] >= len(UNORDERED_PAIRS)
    ):
        raise ValueError(f"{src}: a pair element has an invalid pair_code")
    if np.any(arrays["a_gamma"][pair] <= 0.0):
        raise ValueError(f"{src}: a pair element has a non-positive a_gamma")
    c = arrays["c_plus"][pair]
    if np.any((c <= 0.0) | (c >= 1.0)):
        raise ValueError(f"{src}: pair element c_plus must lie strictly inside (0, 1)")
    norms = np.linalg.norm(arrays["normal"][pair], axis=1)
    if np.any(np.abs(norms - 1.0) > 1.0e-10):
        raise ValueError(f"{src}: pair element normals must be unit vectors")
    common = {
        "elem_id": arrays["elem_id"].astype(np.int64),
        "mat_id": arrays["mat_id"].astype(np.int32),
        "kind": arrays["kind"].astype(np.uint8),
        "c_plus": arrays["c_plus"].astype(np.float64),
        "normal": arrays["normal"].astype(np.float64),
        "a_gamma": arrays["a_gamma"].astype(np.float64),
        "pair_plus_phase": arrays["pair_plus_phase"].astype(np.int32),
        "pair_minus_phase": arrays["pair_minus_phase"].astype(np.int32),
        "shape_xyz": tuple(int(v) for v in arrays["shape_xyz"]),
        "element_size_xyz": tuple(float(v) for v in arrays["element_size_xyz"]),
        "block_shape": tuple(int(v) for v in arrays["block_shape"]),
        "periodic_normals": bool(arrays["periodic_normals"]),
    }
    if version == GEOMETRY_SCHEMA_VERSION:
        return CompositeBoxelGeometry(
            pair_code=arrays["pair_code"].astype(np.uint8),
            phase_fractions=arrays["phase_fractions"].astype(np.float64),
            **common,
        )
    _check_v2(src, arrays, n)
    return CompositeBoxelGeometry(
        pair_code=arrays["pair_code"].astype(np.int32),
        phase_fractions=None,
        **{key: arrays[key].astype(np.int32) for key in (*_BODY_ELEMENT_KEYS, "body_phase")},
        n_phases=int(arrays["n_phases"]),
        fraction_offsets=arrays["phase_fraction_offsets"].astype(np.int64),
        fraction_phase=arrays["phase_fraction_phase"].astype(np.int32),
        fraction_value=arrays["phase_fraction_value"].astype(np.float64),
        face_bonds=arrays["face_bonds"].astype(np.int32).reshape(-1, 2),
        **common,
    )
