"""Composite-boxel geometry: element ownership at domain build and the per-pair bindings.

The tiprpo writer gives each element a runtime id that is also its mesh region: pure phase
``p`` is region ``p``. In a version-1 geometry (four phases) the pair of phases ``(i, j)`` is
region ``4 + pair code`` and an element with three or more phases region ``10``. A
body-labelled geometry (format version 2, ``n_phases`` phases) numbers from its pair table:
multiphase is region ``n_phases``, pair code ``k`` (a pair of phases that occurs, same-phase
pairs included) region ``n_phases + 1 + k``; it records each pair element's two bodies. The
geometry object answers both numberings (``pair_region``, ``multiphase_region``,
``phase_pair``). Its NPZ holds one row per element in mesh-file order, which is tifem's
original element order for a single HEX8 block.

``assign_pair_regions`` runs inside ``mat_phys_id_builder.build``. It checks the geometry file
against the mesh (element count, every element's region) and gives each pair element, for the
generic per-material bookkeeping (domain bindings, the density of the lumped mass), the card of
the lower phase of its pair. The composite route then takes those elements out of that card's
group (``composite_pair_bindings``) and runs the surface-jump laminate on them instead, one
group per pair code and resolved interface card: interfaces between different bodies that
share a material pair and a card share one group (one integrator).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


class CompositeGeometryError(ValueError):
    """The composite-boxel geometry file does not describe the configured mesh."""


@dataclass(frozen=True)
class CompositePairBinding:
    """The elements of one pair group with their geometry and phase stiffnesses.

    A group is one pair code and one resolved interface card; ``region`` is the pair code's
    mesh region (runtime id) in the geometry file. ``element_ids`` are original
    element ids (ascending). ``c_plus`` is the plus-phase volume fraction, ``normal`` the unit
    interface normal pointing out of the plus phase, ``a_gamma`` the cut area per element
    volume (1/m). ``C_plus`` / ``C_minus`` are the phases' (3, 3, 3, 3) stiffnesses in the
    global frame (Pa). ``card_index`` is the list index of the group's interface card (``None``
    for a single card). With a body-labelled geometry ``body_plus`` / ``body_minus`` are each
    element's two bodies (``None`` otherwise). ``name`` names the group in checkpoint fields:
    the sorted phase pair ``i_j``, followed by ``_bodies_a_b`` (its first body pair) when the
    pair code is split over several cards.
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
    region: int
    card_index: int | None = None
    body_plus: np.ndarray | None = None
    body_minus: np.ndarray | None = None
    name: str = ""

    @property
    def body_pairs(self) -> tuple[tuple[int, int], ...]:
        """Sorted unordered body pairs of the group (empty without body labels)."""
        if self.body_plus is None:
            return ()
        lo = np.minimum(self.body_plus, self.body_minus)
        hi = np.maximum(self.body_plus, self.body_minus)
        return tuple(sorted({(int(a), int(b)) for a, b in zip(lo, hi, strict=True)}))

    def body_pair_elements(self, pair: tuple[int, int]) -> np.ndarray:
        """Positions (in the group's element order) of the elements between ``pair``'s bodies."""
        a, b = sorted(int(v) for v in pair)
        lo = np.minimum(self.body_plus, self.body_minus)
        hi = np.maximum(self.body_plus, self.body_minus)
        return np.flatnonzero((lo == a) & (hi == b))

    @property
    def description(self) -> str:
        """``pair region R`` plus the body pairs of a body-labelled group."""
        text = f"pair region {self.region}"
        if self.body_plus is not None:
            pairs = ", ".join(f"[{a}, {b}]" for a, b in self.body_pairs)
            text += f" (body pair(s) {pairs})"
        return text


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


def _element_regions(mesh: Any, max_region: int) -> np.ndarray:
    """Integer region (0..``max_region``) of every element (``-1`` when no such cell set holds it)."""
    region_of = np.full(int(mesh.NELM), -1, dtype=np.int64)
    for et in mesh.el_type_names:
        entry = mesh.El_dict[et]
        offset = int(entry["global_offset"])
        for region, local in entry.get("cell_sets", {}).items():
            if isinstance(region, (int, np.integer)) and 0 <= int(region) <= max_region:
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
    pair_regions = geom.pair_regions()
    max_region = max((geom.multiphase_region, *pair_regions))
    region_of = _element_regions(mesh, max_region)
    expected = np.asarray(geom.mat_id, dtype=np.int64)
    wrong = np.flatnonzero(region_of != expected)
    if wrong.size:
        e = int(wrong[0])
        raise CompositeGeometryError(
            f"composite_boxel.geometry does not match the mesh regions: element {e} is in "
            f"region {int(region_of[e])} of the mesh but has runtime id {int(expected[e])} in "
            f"the geometry file ({wrong.size} mismatching elements)."
        )
    multi = np.flatnonzero(expected == geom.multiphase_region)
    if multi.size:
        raise CompositeGeometryError(
            f"{multi.size} element(s) hold three or more phases (region "
            f"{geom.multiphase_region}, first element {int(multi[0])}); the composite route runs "
            "pair elements only."
        )
    _refuse_route_region_claims(config, geom, pair_regions)
    from tiprpo.pre.microstructure.composite_boxel_bundle import KIND_PAIR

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
    for code, region in enumerate(pair_regions):
        elements = np.flatnonzero(expected == region)
        if not elements.size:
            continue
        pair = geom.phase_pair(code)
        missing = sorted({p for p in pair if p not in owners})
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


def _refuse_route_region_claims(config: Any, geom: Any, pair_regions) -> None:
    """A material card claiming a pair region or the multiphase region of the geometry is refused.

    Those regions belong to the composite route; which ids they are depends on the geometry
    file (version 1: 4..9 and 10; version 2: ``n_phases`` and ``n_phases + 1 ...``).
    """
    route = {int(r): "pair" for r in pair_regions}
    route[int(geom.multiphase_region)] = "multiphase"
    for card in config.materials:
        claimed = sorted({int(r) for r in card.regions} & set(route))
        if not claimed:
            continue
        pairs = [r for r in claimed if route[r] == "pair"]
        if pairs:
            raise CompositeGeometryError(
                f"material {card.id} claims pair region(s) {pairs} of the geometry file "
                f"(n_phases={geom.phase_count}, pair regions {list(pair_regions)}); the pair "
                "elements belong to the composite route (write one card per phase, claiming the "
                "phase's region)"
            )
        raise CompositeGeometryError(
            f"material {card.id} claims region {geom.multiphase_region}, the geometry file's "
            "region of elements with three or more phases (or bodies), which this route does "
            "not run"
        )


def phase_orientation(card: Any) -> np.ndarray:
    """The card's one rotation ``R`` (identity without an ``orientation`` block).

    ``R`` maps material to global coordinates (its columns are the material axes in the global
    frame; ``ticonstit.orientation``), the convention of tifem's oriented total-Lagrangian route
    (``FE_integrator_Disp_Elastic._oriented_pk2``: ``S = R S_mat R^T``). The schema allows one
    palette entry per phase card on this route.
    """
    if card.orientation is None:
        return np.eye(3)
    (R,) = card.orientation.get_R_matrices()
    return np.asarray(R, dtype=np.float64)


def anisotropic_phase_laws(config: Any) -> dict[int, Any]:
    """Material id -> ticonstit ``ElasticAnisotropic`` in the global frame, per anisotropic card.

    The law rotates the card's material-frame ``C_voigt`` by the card's ``R``
    (``C_ijkl = R_ia R_jb R_kc R_ld C_abcd``, ``ticonstit.Stress_models.ElasticAnisotropic.
    rotate_voigt_stiffness``). The pure elements of the phase read its Pattern-2 stiffness and
    the pair elements its 4-tensor, so both see the same rotated stiffness.
    """
    import taichi as ti

    from ticonstit.Stress_models.ElasticAnisotropic import ElasticAnisotropic

    laws = {}
    for card in config.materials:
        if card.Elastic is None or card.Elastic.model != "anisotropic":
            continue
        params = {"C_voigt": card.Elastic.C_voigt, "R": phase_orientation(card)}
        laws[int(card.id)] = ElasticAnisotropic(params, ti_type=ti.f64)
    return laws


def phase_stiffness_c4(card: Any, laws: dict[int, Any]) -> np.ndarray:
    """Global-frame ``(3, 3, 3, 3)`` stiffness of a phase card (Pa)."""
    from ticonstit.utils.elastic_tensor import isotropic_C4_from_Ev

    law = laws.get(int(card.id))
    if law is not None:
        return np.array(law.C4_tensor_np, dtype=np.float64)
    return isotropic_C4_from_Ev(float(card.Elastic.E), float(card.Elastic.nu))


def _card_groups(config: Any, geom: Any, plus: int, minus: int, elements: np.ndarray):
    """``[(card index, element ids)]`` of one pair code, split by the card each interface takes.

    Without body labels every element of the code takes its phase pair's card (one group).
    Raises ``ValueError`` naming the interface that has no card.
    """
    block = config.composite_boxel
    if geom.body_phase is None:
        return [(block.card_index(plus, minus), elements)]
    body_plus = np.asarray(geom.body_plus)[elements]
    body_minus = np.asarray(geom.body_minus)[elements]
    index_of = {}
    for a, b in {(int(a), int(b)) for a, b in zip(body_plus, body_minus, strict=True)}:
        index_of[(a, b)] = block.card_index(plus, minus, (a, b))
    card = np.array(
        [index_of[(int(a), int(b))] for a, b in zip(body_plus, body_minus, strict=True)],
        dtype=object,
    )
    keys = sorted(set(card), key=lambda c: -1 if c is None else c)
    return [(key, elements[card == key]) for key in keys]


def composite_pair_bindings(
    config: Any, phase_laws: dict[int, Any] | None = None
) -> tuple[CompositePairBinding, ...]:
    """One binding per pair code and interface card present, with the phases' stiffnesses.

    ``phase_laws`` are the route's :func:`anisotropic_phase_laws` (built here when omitted).
    Groups are ordered by pair code, then card index. Raises ``ValueError`` naming an
    interface with no card.
    """
    from tiprpo.pre.microstructure.composite_boxel_bundle import KIND_PAIR

    laws = anisotropic_phase_laws(config) if phase_laws is None else phase_laws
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
            stiffness.append(phase_stiffness_c4(card, laws))
        all_elements = np.flatnonzero((kind == KIND_PAIR) & (codes == code)).astype(np.int32)
        groups = _card_groups(config, geom, plus, minus, all_elements)
        i, j = sorted((plus, minus))
        for card_index, elements in groups:
            name = f"{i}_{j}"
            bodies = {}
            if geom.body_phase is not None:
                bodies = {
                    "body_plus": np.ascontiguousarray(geom.body_plus[elements], dtype=np.int32),
                    "body_minus": np.ascontiguousarray(geom.body_minus[elements], dtype=np.int32),
                }
                if len(groups) > 1:
                    lo = np.minimum(bodies["body_plus"], bodies["body_minus"])
                    hi = np.maximum(bodies["body_plus"], bodies["body_minus"])
                    a, b = min(zip(lo.tolist(), hi.tolist(), strict=True))
                    name += f"_bodies_{a}_{b}"
            out.append(
                CompositePairBinding(
                    pair_code=code,
                    region=geom.pair_region(code),
                    plus_phase=plus,
                    minus_phase=minus,
                    element_ids=elements,
                    c_plus=np.ascontiguousarray(geom.c_plus[elements], dtype=np.float64),
                    normal=np.ascontiguousarray(geom.normal[elements], dtype=np.float64),
                    a_gamma=np.ascontiguousarray(geom.a_gamma[elements], dtype=np.float64),
                    C_plus=stiffness[0],
                    C_minus=stiffness[1],
                    card_index=card_index,
                    name=name,
                    **bodies,
                )
            )
    if not out:
        raise CompositeGeometryError(
            "composite_boxel is set but the geometry file has no pair element; remove the block "
            "for a mesh without cut elements."
        )
    return tuple(out)
