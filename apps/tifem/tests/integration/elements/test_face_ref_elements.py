"""Face reference elements: quadrature, shape functions and their derivatives.

FaceQuad4/8 and FaceTri3/6 satisfy ``ReferenceElementProtocol``; weights sum to the
reference area, shape functions are a partition of unity, interpolate nodally and
have derivatives that match finite differences.
"""

from __future__ import annotations

import numpy as np
import pytest

from tifem.Ref_elements.face_elements import FaceQuad4, FaceQuad8, FaceTri3, FaceTri6
from tifem.Ref_elements.protocols import ReferenceElementProtocol

_QUAD_CORNERS = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
_QUAD_MIDS = [(0, -1), (1, 0), (0, 1), (-1, 0)]
_TRI_CORNERS = [(0, 0), (1, 0), (0, 1)]
_TRI_MIDS = [(0.5, 0), (0.5, 0.5), (0, 0.5)]

# cls, nGP, nverts, reference area, nodes in local order
_FACES = {
    "quad4": (FaceQuad4, 4, 4, 4.0, _QUAD_CORNERS),
    "quad8": (FaceQuad8, 9, 8, 4.0, _QUAD_CORNERS + _QUAD_MIDS),
    "tri3": (FaceTri3, 3, 3, 0.5, _TRI_CORNERS),
    "tri6": (FaceTri6, 3, 6, 0.5, _TRI_CORNERS + _TRI_MIDS),
}


@pytest.fixture(params=list(_FACES), ids=list(_FACES))
def face(request):
    cls, n_gp, nverts, area, nodes = _FACES[request.param]
    return cls(), n_gp, nverts, area, nodes


def _random_points(elem, rng, n=10):
    pts = []
    for _ in range(n):
        if elem.nverts in (4, 8):
            pts.append((rng.uniform(-1, 1), rng.uniform(-1, 1)))
        else:
            xi = rng.uniform(0, 1)
            pts.append((xi, rng.uniform(0, 1 - xi)))
    return pts


def test_face_element_satisfies_reference_protocol(face):
    elem = face[0]
    assert isinstance(elem, ReferenceElementProtocol)


def test_counts_and_output_shapes(face):
    elem, n_gp, nverts, _, _ = face
    assert elem.nGP == n_gp
    assert elem.nverts == nverts
    assert len(elem.GP_coords) == n_gp
    assert len(elem.GP_weights) == n_gp
    xi, eta = elem.GP_coords[0]
    assert len(elem.ShapeFunction(xi, eta)) == nverts
    assert elem.get_dN(xi, eta).shape == (nverts, 2)


def test_weights_positive_and_sum_to_reference_area(face):
    elem, _, _, area, _ = face
    assert np.all(elem.GP_weights > 0)
    assert np.isclose(np.sum(elem.GP_weights), area, rtol=1e-14)


def test_partition_of_unity_at_gauss_and_random_points(face):
    elem = face[0]
    for xi, eta in elem.GP_coords:
        assert np.isclose(np.sum(elem.ShapeFunction(xi, eta)), 1.0, rtol=1e-14)
    for xi, eta in _random_points(elem, np.random.default_rng(42)):
        assert np.isclose(np.sum(elem.ShapeFunction(xi, eta)), 1.0, rtol=1e-12)


def test_dN_matches_forward_finite_difference(face):
    elem = face[0]
    h = 1e-7
    xi0, eta0 = (0.3, -0.2) if elem.nverts in (4, 8) else (0.2, 0.15)
    N0 = elem.ShapeFunction(xi0, eta0)
    dN = elem.get_dN(xi0, eta0)
    np.testing.assert_allclose(dN[:, 0], (elem.ShapeFunction(xi0 + h, eta0) - N0) / h, atol=1e-6)
    np.testing.assert_allclose(dN[:, 1], (elem.ShapeFunction(xi0, eta0 + h) - N0) / h, atol=1e-6)


def test_shape_functions_interpolate_nodally(face):
    elem, _, nverts, _, nodes = face
    for j, (xi, eta) in enumerate(nodes):
        expected = np.zeros(nverts)
        expected[j] = 1.0
        np.testing.assert_allclose(elem.ShapeFunction(xi, eta), expected, atol=1e-14)
