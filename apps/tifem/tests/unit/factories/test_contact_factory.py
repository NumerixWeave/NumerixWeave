"""Roller seating and nodal tributary areas of ``contact_factory``."""

from __future__ import annotations

import numpy as np
import pytest
from _helpers.tiny_hex8_mesh import hex8_box

from tifem.Sim_managers.factories.contact_factory import gaps, seat_roller, tributary_areas

R = 1.5
AXIS = np.array([0.0, 1.0, 0.0])


def _flat_face():
    """Nodes of a flat face z = 0 with rows across x (the cylinder's tangent line between rows)."""
    xs = np.linspace(-2.0, 2.0, 17) + 0.01
    ys = np.array([0.0, 0.5, 1.0])
    return np.array([[x, y, 0.0] for y in ys for x in xs])


@pytest.mark.parametrize("offset", [0.3, -0.1])
def test_driven_roller_seats_from_either_side(offset):
    """Placed 0.3 R above the face, or 0.1 R inside it, the nose ends with a zero smallest gap."""
    x = _flat_face()
    c0 = np.array([0.0, 0.0, R + offset * R])
    c = seat_roller(x, c0, AXIS, R, np.array([0.0, 0.0, -1.0]), "nose")
    g, _ = gaps(x, c, AXIS, R)
    assert abs(g.min()) <= 1e-12 * R
    np.testing.assert_allclose(c[:2], c0[:2], rtol=0, atol=1e-15)


@pytest.mark.parametrize("offset", [0.3, -0.1])
def test_fixed_roller_seats_along_the_nearest_normal(offset):
    x = _flat_face()
    c0 = np.array([0.0, 0.0, -R - offset * R])
    c = seat_roller(x, c0, AXIS, R, None, "support")
    g, _ = gaps(x, c, AXIS, R)
    assert abs(g.min()) <= 1e-12 * R


def test_travel_parallel_to_the_face_raises():
    x = _flat_face()
    with pytest.raises(ValueError, match="parallel"):
        seat_roller(x, np.array([0.0, 0.0, 1.3 * R]), AXIS, R, np.array([1.0, 0.0, 0.0]), "nose")


def test_tributary_areas_sum_to_the_face_area():
    mesh = hex8_box((3, 2, 1), (3.0, 1.0, 0.5), {"top": "z+"})
    nodes = mesh.get_nodes_by_region("top")
    conn = mesh.El_dict["hexahedron"]["connectivity"]
    area = tributary_areas(conn, mesh.XYZnp, nodes)
    assert area.sum() == pytest.approx(3.0, rel=1e-12)
    corners = (np.isin(mesh.XYZnp[nodes, 0], [0.0, 3.0])) & (
        np.isin(mesh.XYZnp[nodes, 1], [0.0, 1.0])
    )
    np.testing.assert_allclose(area[corners], 0.25 * 0.5, rtol=1e-12)
    interior = ~np.isin(mesh.XYZnp[nodes, 0], [0.0, 3.0]) & ~np.isin(
        mesh.XYZnp[nodes, 1], [0.0, 1.0]
    )
    assert interior.sum() == 2
    np.testing.assert_allclose(area[interior], 4 * 0.25 * 0.5, rtol=1e-12)


def test_tributary_areas_need_a_complete_face():
    mesh = hex8_box((1, 1, 1), (1.0, 1.0, 1.0), {"top": "z+"})
    conn = mesh.El_dict["hexahedron"]["connectivity"]
    with pytest.raises(ValueError, match="no boundary HEX8 face"):
        tributary_areas(conn, mesh.XYZnp, mesh.get_nodes_by_region("top")[:3])
