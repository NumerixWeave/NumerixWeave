"""Build the ``RollerContact`` of ``contact.rollers``.

Candidate nodes come from the roller's named node set. Each node's penalty stiffness is
``penalty * A_i``, with ``A_i`` a quarter of the area of every boundary HEX8 quad whose four
nodes are in the set, so the pressure-penetration law does not depend on the mesh.

``seat: true`` moves the roller, on the host and once, until its smallest candidate gap is
zero: along ``travel`` for a driven roller and along the normal of the nearest candidate for a
fixed one. Seating is used instead of an analytic placement because the tangent line of the
cylinder usually falls between two node rows.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_SEAT_TOL = 1e-12  # |g_min| / R at which seating stops
_SEAT_PASSES = 20
_SEAT_MIN_COS = 0.1


def tributary_areas(conn: np.ndarray, xyz: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Area per node of ``nodes``: a quarter of each boundary quad with all four nodes in the set.

    Raises ``ValueError`` when no complete boundary face lies in the set.
    """
    from tifem.bc_loads.pressure import hex8_boundary_faces

    nodes = np.asarray(nodes, dtype=np.int64)
    faces = hex8_boundary_faces(conn, xyz, nodes)
    p = xyz[faces]
    area = 0.5 * np.linalg.norm(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), axis=1)
    per_node = np.zeros(xyz.shape[0], dtype=np.float64)
    np.add.at(per_node, faces.reshape(-1), np.repeat(0.25 * area, 4))
    return per_node[nodes]


def gaps(x: np.ndarray, c: np.ndarray, e: np.ndarray, R: float):
    """Host ``(g, n)`` of points ``x`` (``(N, 3)``) against one roller (same formula as the kernel)."""
    dx = x - c
    r = dx - np.outer(dx @ e, e)
    rho = np.linalg.norm(r, axis=1)
    n = np.divide(r, rho[:, None], out=np.zeros_like(r), where=rho[:, None] > 0.0)
    return rho - R, n


def seat_roller(
    x: np.ndarray, c0: np.ndarray, e: np.ndarray, R: float, travel: np.ndarray | None, name: str
) -> np.ndarray:
    """Return ``c0`` moved so that the smallest gap of the points ``x`` is zero.

    The direction ``a`` is ``travel / |travel|`` for a driven roller and the normal of the
    nearest point for a fixed one; each pass sets ``c0 += (g_min / (n_min . a)) a``. Raises when
    ``n_min . a < 0.1`` (the roller cannot close the gap along ``a``) or after 20 passes.
    """
    c = np.asarray(c0, dtype=np.float64).copy()
    a_fixed = None
    if travel is not None:
        a_fixed = np.asarray(travel, dtype=np.float64) / np.linalg.norm(travel)
    for _ in range(_SEAT_PASSES):
        g, n = gaps(x, c, e, R)
        i = int(np.argmin(g))
        if abs(g[i]) <= _SEAT_TOL * R:
            return c
        a = n[i] if a_fixed is None else a_fixed
        # Moving the axis by t a changes the nearest gap by -t (n . a) to first order.
        cos = float(n[i] @ a)
        if cos < _SEAT_MIN_COS:
            raise ValueError(
                f"roller {name!r} cannot be seated: its travel is (nearly) parallel to the "
                f"surface at the nearest node (n . a = {cos:.3g})"
            )
        c = c + (g[i] / cos) * a
    raise ValueError(f"roller {name!r} cannot be seated in {_SEAT_PASSES} passes")


def build_rollers(config: Any, mesh: Any, sim: Any, ti_type: Any) -> Any:
    """``RollerContact`` for ``config.contact.rollers``, or ``None`` without rollers."""
    contact = getattr(config, "contact", None)
    rollers = list(getattr(contact, "rollers", None) or ())
    if not rollers:
        return None

    from tifem.bc_loads.roller import RollerContact
    from tifem.Sim_managers.factories.bc_factory import TimeDependentBC, resolve_load_nodes

    el_dict = getattr(mesh, "El_dict", {})
    if "hexahedron" not in el_dict:
        raise NotImplementedError("contact.rollers needs a HEX8 mesh")
    conn = np.asarray(el_dict["hexahedron"]["connectivity"], dtype=np.int64)
    xyz = np.asarray(mesh.XYZnp, dtype=np.float64)
    path = getattr(config.solver, "path", "none") == "arc_length"

    names, axes, radii, centres, travels = [], [], [], [], []
    cand_node, cand_roller, cand_k, amplitudes = [], [], [], []
    for r, roller in enumerate(rollers):
        nodes = np.unique(resolve_load_nodes(mesh, "roller", roller.region).astype(np.int64))
        area = tributary_areas(conn, xyz, nodes)
        keep = area > 0.0
        if not np.any(keep):
            raise ValueError(f"roller {roller.name!r}: region {roller.region!r} has no face area")
        nodes, area = nodes[keep], area[keep]
        e = np.asarray(roller.axis, dtype=np.float64)
        e = e / np.linalg.norm(e)
        travel = None if roller.travel is None else np.asarray(roller.travel, dtype=np.float64)
        c0 = np.asarray(roller.center, dtype=np.float64)
        if roller.seat:
            c0 = seat_roller(xyz[nodes], c0, e, roller.radius, travel, roller.name)
        g, _ = gaps(xyz[nodes], c0, e, roller.radius)
        logger.info(
            "contact: roller %r, %d candidate nodes, smallest gap %.6e at amplitude 0",
            roller.name,
            nodes.size,
            float(g.min()),
        )

        names.append(roller.name)
        axes.append(e)
        radii.append(float(roller.radius))
        centres.append(c0)
        travels.append(np.zeros(3) if travel is None else travel)
        cand_node.append(nodes)
        cand_roller.append(np.full(nodes.size, r, dtype=np.int32))
        cand_k.append(float(roller.penalty) * area)
        amplitude = None
        if roller.amplitude is not None and not path:
            amplitude = TimeDependentBC.from_config(roller.amplitude)
        amplitudes.append(amplitude)

    contact = RollerContact(
        position=sim.position,
        displacement=sim.Displacement,
        names=names,
        axis=np.asarray(axes),
        radius=np.asarray(radii),
        center0=np.asarray(centres),
        travel=np.asarray(travels),
        cand_node=np.concatenate(cand_node),
        cand_roller=np.concatenate(cand_roller),
        cand_k=np.concatenate(cand_k),
        amplitudes=amplitudes,
        dtype=ti_type,
    )
    # The start state (the explicit start force included) is evaluated before the first
    # time update, so the curves are applied at t = 0 here.
    if contact.has_amplitude:
        contact(0.0)
    return contact
