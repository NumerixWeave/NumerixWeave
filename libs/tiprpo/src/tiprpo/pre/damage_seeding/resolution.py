"""Admission checks for a pattern seed before it is sampled onto a mesh.

A pattern seed is evaluated on the seeder's FFT grid and then sampled at the
consumer's points (FE nodes and Gauss points). Two mistakes give a seed that
silently does nothing or the wrong thing:

* the mesh does not resolve the seed's length scale ``ell0``, so the damage band
  falls between the nodes and the nodal damage stays near zero;
* the seed's PF family (``at1``/``at2``/``pfczm``) differs from the material's,
  so the history floor inverted for the seed belongs to another law.

:func:`check_seed_resolution` and :func:`check_seed_family` refuse both with a
``ValueError`` that names the numbers. :func:`seed_node_spacing` measures the ``h``
the resolution check needs: the node spacing along the seed's normal when the
pattern has one (penny, ring), else the largest element edge, so a stretched
element cannot pass on its short edges.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "MIN_SEED_ELL_OVER_H",
    "SEED_FAMILIES",
    "check_seed_family",
    "check_seed_resolution",
    "seed_node_spacing",
]

# Corner-node edges by corner count; the first 4/6/8 nodes of Tet4/Tet10, Wedge6/15 and
# Hex8/20/27 connectivities are the corners (Abaqus/meshio ordering).
_CORNER_EDGES: dict[int, tuple[tuple[int, int], ...]] = {
    4: ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)),
    6: ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)),
    8: (
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ),
}  # fmt: skip
# nverts -> (corner count, nodes per edge - 1): quadratic elements put a node mid-edge.
_ELEMENT_LAYOUT: dict[int, tuple[int, int]] = {
    4: (4, 1),
    10: (4, 2),
    6: (6, 1),
    15: (6, 2),
    8: (8, 1),
    20: (8, 2),
    27: (8, 2),
}

SEED_FAMILIES = ("pfczm", "at1", "at2")

#: Smallest admissible ``ell0 / h`` (``h``: local node spacing of the mesh the
#: seed is sampled on, along the seed's normal; :func:`seed_node_spacing`). A Gaussian band ``exp(-(dist/ell0)^2)`` sampled at nodes
#: ``h`` apart has a worst-case nodal peak of ``exp(-(h / (2 ell0))^2)`` for a
#: crack plane midway between two node layers: 0.78 at ``ell0/h = 1``, 0.37 at
#: 0.5 and 0.013 at 0.24. Measured nodal maxima of a full ring seed (radius
#: 5 mm, Gaussian, 25 mm cube, seeder spacing ell0/3 to ell0/5) agree: 0.15 at
#: ell0/h = 0.24 (demos 15/18 before their redesign, 6e-5 through the old
#: seeder grid), 0.93 at 0.96, 0.97 at 1.04, 0.99 at 1.28 and 1.00 at 1.92.
#: Below 1 the band is narrower than one element and whether any node sees it
#: depends on where the nodes fall; from 1 every node layer within ``h/2`` of
#: the crack carries at least 0.78. Earlier research seeds ran at ell/dx = 2.6
#: (worst case 0.96). A seed that must reach a given peak (a test of
#: ``Phi >= 0.95 d0``) needs that check on top of this floor.
MIN_SEED_ELL_OVER_H = 1.0

# Relative slack so a mesh written with rounded coordinates at exactly
# ell0/h = 1 is not refused.
_RATIO_SLACK = 1.0e-3


def check_seed_resolution(
    ell0: float,
    h: float,
    *,
    min_ratio: float = MIN_SEED_ELL_OVER_H,
    what: str = "pattern seed",
) -> float:
    """Return ``ell0 / h``; raise ``ValueError`` when it is below ``min_ratio``.

    see lesson L20261107-f07t

    Args:
        ell0: Seed length scale (same units as ``h``).
        h: Local node spacing of the mesh the seed is sampled on.
        min_ratio: Smallest admissible ``ell0 / h``.
        what: Seed label used in the error message.
    """
    ell0 = float(ell0)
    h = float(h)
    if not (math.isfinite(ell0) and ell0 > 0.0):
        raise ValueError(f"{what}: ell0 must be finite and > 0, got {ell0!r}.")
    if not (math.isfinite(h) and h > 0.0):
        raise ValueError(f"{what}: node spacing h must be finite and > 0, got {h!r}.")
    ratio = ell0 / h
    if ratio < min_ratio * (1.0 - _RATIO_SLACK):
        raise ValueError(
            f"{what}: the mesh does not resolve the seed length scale: ell0 = {ell0:.4g}, "
            f"node spacing h = {h:.4g}, ell0/h = {ratio:.3g} < {min_ratio:g}. The damage "
            "band falls between the nodes and the nodal damage stays far below d0. Refine "
            f"the mesh to h <= {ell0 / min_ratio:.4g} around the seed, or raise ell0 (and "
            "the material's ell with it) to at least "
            f"{min_ratio * h:.4g}."
        )
    return ratio


def seed_node_spacing(
    node_xyz: np.ndarray,
    elements: np.ndarray,
    *,
    center: np.ndarray,
    half_widths: np.ndarray,
    normal: np.ndarray | None = None,
) -> float:
    """Node spacing ``h`` a pattern seed is sampled at, for :func:`check_seed_resolution`.

    Over the elements whose centroid lies in the box ``|x - center| <= half_widths``
    (the seeder's FFT grid), ``h`` is the median of the per-element

    * extent along ``normal`` (``max - min`` of the node projections), when the
      pattern defines a normal: a band across that normal is sampled only at the
      node layers stacked along it;
    * longest corner edge, otherwise (pores, cylindrical cracks).

    Both are divided by the element order (a quadratic element has a node at
    mid-edge). The smallest spacing (nearest-node distance) is not used: on a
    0.5 x 0.5 x 1.0 element it reads 0.5 while a crack normal to the long edge
    sees layers 1.0 apart.

    see lesson L20261107-f07t
    see lesson L20261108-83zb

    Args:
        node_xyz: ``(N, 3)`` node coordinates.
        elements: ``(E, nverts)`` connectivity; ``nverts`` in {4, 6, 8, 10, 15, 20, 27}.
        center: Seed box centre.
        half_widths: Seed box half-widths per axis (scalar or 3-vector).
        normal: Seed normal, or ``None`` for the largest-edge measure.

    Raises:
        ValueError: unknown element layout, a degenerate normal, or no element in the box.
    """
    xyz = np.asarray(node_xyz, dtype=np.float64).reshape(-1, 3)
    conn = np.asarray(elements, dtype=np.int64)
    if conn.ndim != 2 or conn.shape[1] not in _ELEMENT_LAYOUT:
        raise ValueError(
            f"seed_node_spacing: unsupported connectivity shape {conn.shape}; expected "
            f"(E, nverts) with nverts in {sorted(_ELEMENT_LAYOUT)}."
        )
    n_corner, order = _ELEMENT_LAYOUT[conn.shape[1]]
    centroids = xyz[conn].mean(axis=1)
    c = np.asarray(center, dtype=np.float64).reshape(3)
    half = np.broadcast_to(np.asarray(half_widths, dtype=np.float64), (3,))
    inside = np.all(np.abs(centroids - c) <= half, axis=1)
    if not np.any(inside):
        raise ValueError(
            f"seed_node_spacing: no element centroid lies in the seed box (centre "
            f"{c.tolist()}, half-widths {half.tolist()})."
        )
    corners = xyz[conn[inside, :n_corner]]  # (E_in, n_corner, 3)
    if normal is not None:
        n = np.asarray(normal, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(n))
        if not (math.isfinite(norm) and norm > 0.0):
            raise ValueError(f"seed_node_spacing: normal must be finite and nonzero, got {n}.")
        proj = corners @ (n / norm)
        per_element = proj.max(axis=1) - proj.min(axis=1)
    else:
        a, b = np.asarray(_CORNER_EDGES[n_corner]).T
        per_element = np.linalg.norm(corners[:, a] - corners[:, b], axis=2).max(axis=1)
    return float(np.median(per_element)) / order


def check_seed_family(
    seed_family: str,
    material_family: str | None,
    *,
    allow_mismatch: bool = False,
    what: str = "pattern seed",
) -> None:
    """Raise ``ValueError`` when the seed's PF family differs from the material's.

    ``material_family`` of ``None`` (not identifiable) passes; so does any
    mismatch with ``allow_mismatch=True``.
    """
    if seed_family not in SEED_FAMILIES:
        raise ValueError(f"{what}: unknown seed family {seed_family!r}; expected {SEED_FAMILIES}.")
    if material_family is None or allow_mismatch or seed_family == material_family:
        return
    raise ValueError(
        f"{what}: seed family {seed_family!r} does not match the material's phase-field "
        f"family {material_family!r}. The seeder inverts the history floor with the seed "
        "family's alpha(d) and c_alpha, so the seeded state is not an equilibrium of the "
        f"material's law. Set family: {material_family}, or set allow_family_mismatch: "
        "true to keep the mismatch on purpose."
    )
