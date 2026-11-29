"""Composite-boxel geometry: element ownership at domain build and the per-pair bindings.

The tiprpo writer gives each element a runtime id that is also its mesh region: pure phase
``p`` is region ``p``, the pair of phases ``(i, j)`` is region ``4 + pair code`` and an element
with three or more phases is region ``10``. Its geometry NPZ holds one row per element in
mesh-file order, which is tifem's original element order for a single HEX8 block.

``assign_pair_regions`` runs inside ``mat_phys_id_builder.build``. It checks the geometry file
against the mesh (element count, every element's region) and gives each pair element, for the
generic per-material bookkeeping (domain bindings, the density of the lumped mass), the card of
the lower phase of its pair. The composite route then takes those elements out of that card's
group (``composite_pair_bindings``) and runs the surface-jump laminate on them instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tifem.Sim_managers.config.composite_boxel import MULTIPHASE_REGION, PAIR_REGIONS


class CompositeGeometryError(ValueError):
    """The composite-boxel geometry file does not describe the configured mesh."""


@dataclass(frozen=True)
class CompositePairBinding:
    """The elements of one pair code with their geometry and phase stiffnesses.

    ``element_ids`` are original element ids (ascending). ``c_plus`` is the plus-phase volume
    fraction, ``normal`` the unit interface normal pointing out of the plus phase, ``a_gamma``
    the cut area per element volume (1/m). ``C_plus`` / ``C_minus`` are the phases' (3, 3, 3, 3)
    stiffnesses (Pa).
    """

    pair_code: int
    plus_phase: int
    minus_phase: int
    element_ids: np.ndarray
    c_plus: np.ndarray
    normal: np.ndarray
    a_gamma: np.ndarray
    C_plus: np.ndarray
    C_minus: np.ndarray

    @property
    def region(self) -> int:
        return 4 + int(self.pair_code)


def load_geometry(config: Any):
    """Read ``composite_boxel.geometry`` (resolved like ``mesh.file``, from the working directory)."""
    from tiprpo.pre.microstructure.composite_boxel_mesh import load_composite_boxel_geometry

    path = Path(config.composite_boxel.geometry)
    if not path.is_file():
        raise CompositeGeometryError(
            f"composite_boxel.geometry file not found: {path}. Write it with tiprpo's "
            "write_composite_boxel_geometry next to the voxel mesh."
        )
    try:
        return load_composite_boxel_geometry(path)
    except ValueError as exc:
        raise CompositeGeometryError(f"composite_boxel.geometry: {exc}") from exc


def _card_of_region(config: Any) -> dict[int, int]:
    """Region id -> material list index of the card claiming it."""
    owners: dict[int, int] = {}
    for index, card in enumerate(config.materials):
        for region in card.regions:
            owners[int(region)] = index
    return owners


def _element_regions(mesh: Any) -> np.ndarray:
    """Integer region of every element (``-1`` when no integer cell set holds it)."""
    region_of = np.full(int(mesh.NELM), -1, dtype=np.int64)
    for et in mesh.el_type_names:
        entry = mesh.El_dict[et]
        offset = int(entry["global_offset"])
        for region, local in entry.get("cell_sets", {}).items():
            if isinstance(region, (int, np.integer)) and 0 <= int(region) <= MULTIPHASE_REGION:
                region_of[np.asarray(local, dtype=np.int64) + offset] = int(region)
    return region_of


#: Smallest phase fraction of a pair element. The local laminate solve eliminates the
#: constituent with the smaller fraction and divides by that fraction, so the condition of its
#: Jacobian grows like its inverse. One voxel of a block of up to 10^3 voxels stays above it.
MIN_PHASE_FRACTION = 1.0e-3
#: Relative tolerance (to the element edge) of the grid check: far above the writer's round-off
#: (coordinates are written to 17 digits) and far below any unit or ordering slip (1 edge).
GRID_RTOL = 1.0e-6


def _check_grid(geom, mesh) -> None:
    """Element sizes and centroids of the (scaled) mesh against the geometry file's grid.

    ``a_gamma`` (1/length) is in the units of the label image the file was written from, while
    ``mesh.scale_factor`` rescales the node coordinates only, so the two must agree on the
    element size. Each element must also sit at the grid position its id names
    (``e = ix + nx (iy + ny iz)``), which catches elements permuted within a region.
    """
    (et,) = mesh.el_type_names
    conn = np.asarray(mesh.El_dict[et]["connectivity"], dtype=np.int64)
    xyz = np.asarray(mesh.XYZnp, dtype=np.float64)[conn]  # (n, nverts, 3)
    h = np.asarray(geom.element_size_xyz, dtype=np.float64)
    size = xyz.max(axis=1) - xyz.min(axis=1)
    rel = np.abs(size - h) / h
    if rel.max() > GRID_RTOL:
        e = int(np.argmax(rel.max(axis=1)))
        raise CompositeGeometryError(
            "composite_boxel.geometry element size does not match the mesh: the geometry file "
            f"has element_size_xyz={tuple(float(v) for v in h)}, the mesh (after "
            f"mesh.scale_factor) has element {e} of size {tuple(float(v) for v in size[e])} "
            f"(relative tolerance {GRID_RTOL:g}). a_gamma is in the geometry file's length unit: "
            "write the geometry with the element size in the mesh's final unit."
        )
    nx, ny, nz = (int(v) for v in geom.shape_xyz)
    if nx * ny * nz != conn.shape[0]:
        raise CompositeGeometryError(
            f"composite_boxel.geometry grid shape_xyz={(nx, ny, nz)} holds {nx * ny * nz} "
            f"elements; the mesh has {conn.shape[0]}."
        )
    e = np.arange(conn.shape[0])
    grid = np.stack([e % nx, (e // nx) % ny, e // (nx * ny)], axis=1)
    origin = xyz.reshape(-1, 3).min(axis=0)
    expected = origin + (grid + 0.5) * h
    dev = np.abs(xyz.mean(axis=1) - expected) / h
    if dev.max() > GRID_RTOL:
        bad = int(np.argmax(dev.max(axis=1)))
        raise CompositeGeometryError(
            f"composite_boxel.geometry grid order does not match the mesh: element {bad} has "
            f"its centroid at {tuple(float(v) for v in xyz[bad].mean(axis=0))}, but its id names "
            f"grid cell {tuple(int(v) for v in grid[bad])} of shape_xyz={(nx, ny, nz)} "
            f"(centre {tuple(float(v) for v in expected[bad])})."
        )


def assign_pair_regions(
    config: Any, mesh: Any, mat_id: np.ndarray, phys_id: np.ndarray, bitmask_of
) -> np.ndarray:
    """Assign the pair elements to their lower phase's card; return the assigned element mask.

    ``bitmask_of(card)`` is the physics bitmask the caller gives a card's elements.
    """
    geom = load_geometry(config)
    nelm = int(mesh.NELM)
    if geom.n_elem != nelm:
        raise CompositeGeometryError(
            f"composite_boxel.geometry has {geom.n_elem} elements but the mesh has {nelm}; "
            "the file must come from the label image that wrote this mesh."
        )
    if len(mesh.el_type_names) != 1:
        raise CompositeGeometryError("composite boxels need a single HEX8 element block")
    _check_grid(geom, mesh)
    region_of = _element_regions(mesh)
    expected = np.asarray(geom.mat_id, dtype=np.int64)
    wrong = np.flatnonzero(region_of != expected)
    if wrong.size:
        e = int(wrong[0])
        raise CompositeGeometryError(
            f"composite_boxel.geometry does not match the mesh regions: element {e} is in "
            f"region {int(region_of[e])} of the mesh but has runtime id {int(expected[e])} in "
            f"the geometry file ({wrong.size} mismatching elements)."
        )
    multi = np.flatnonzero(expected == MULTIPHASE_REGION)
    if multi.size:
        raise CompositeGeometryError(
            f"{multi.size} element(s) hold three or more phases (region {MULTIPHASE_REGION}, "
            f"first element {int(multi[0])}); the composite route runs pair elements only."
        )
    from tiprpo.pre.microstructure.composite_boxel_bundle import KIND_PAIR, UNORDERED_PAIRS

    pair_c = np.asarray(geom.c_plus)[np.asarray(geom.kind) == KIND_PAIR]
    if pair_c.size and np.minimum(pair_c, 1.0 - pair_c).min() < MIN_PHASE_FRACTION:
        raise CompositeGeometryError(
            "a pair element has a phase fraction "
            f"{float(np.minimum(pair_c, 1.0 - pair_c).min()):.3g} below "
            f"{MIN_PHASE_FRACTION:g}: the local solve divides by the smaller fraction, so such a "
            "sliver makes it ill-conditioned. Use a coarser block or assign the sliver's voxels "
            "to the other phase."
        )

    owners = _card_of_region(config)
    assigned = np.zeros(nelm, dtype=bool)
    for region in sorted(PAIR_REGIONS):
        elements = np.flatnonzero(expected == region)
        if not elements.size:
            continue
        pair = UNORDERED_PAIRS[region - 4]
        missing = [p for p in pair if p not in owners]
        if missing:
            raise CompositeGeometryError(
                f"pair region {region} joins phases {pair}, but no material card claims "
                f"region(s) {missing}; write one isotropic Elastic card per phase."
            )
        index = owners[min(pair)]
        mat_id[elements] = index
        phys_id[elements] = bitmask_of(config.materials[index])
        assigned[elements] = True
    return assigned


def composite_pair_bindings(config: Any) -> tuple[CompositePairBinding, ...]:
    """One binding per pair code present, with the stiffness of each phase's card."""
    from ticonstit.utils.elastic_tensor import isotropic_C4_from_Ev
    from tiprpo.pre.microstructure.composite_boxel_bundle import KIND_PAIR

    geom = load_geometry(config)
    cards = {int(region): card for card in config.materials for region in card.regions}
    out = []
    kind = np.asarray(geom.kind)
    codes = np.asarray(geom.pair_code)
    for code in sorted({int(c) for c in codes[kind == KIND_PAIR]}):
        plus = int(geom.pair_plus_phase[code])
        minus = int(geom.pair_minus_phase[code])
        stiffness = []
        for phase in (plus, minus):
            card = cards.get(phase)
            if card is None:
                raise CompositeGeometryError(f"pair code {code}: phase {phase} has no card")
            stiffness.append(isotropic_C4_from_Ev(float(card.Elastic.E), float(card.Elastic.nu)))
        elements = np.flatnonzero((kind == KIND_PAIR) & (codes == code)).astype(np.int32)
        out.append(
            CompositePairBinding(
                pair_code=code,
                plus_phase=plus,
                minus_phase=minus,
                element_ids=elements,
                c_plus=np.ascontiguousarray(geom.c_plus[elements], dtype=np.float64),
                normal=np.ascontiguousarray(geom.normal[elements], dtype=np.float64),
                a_gamma=np.ascontiguousarray(geom.a_gamma[elements], dtype=np.float64),
                C_plus=stiffness[0],
                C_minus=stiffness[1],
            )
        )
    if not out:
        raise CompositeGeometryError(
            "composite_boxel is set but the geometry file has no pair element; remove the block "
            "for a mesh without cut elements."
        )
    return tuple(out)
