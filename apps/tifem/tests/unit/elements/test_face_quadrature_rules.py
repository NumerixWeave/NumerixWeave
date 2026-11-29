"""FaceQuad8/FaceQuad4 quadrature rules: nodal Newton-Cotes and Gauss points, weights and polynomial exactness."""

from __future__ import annotations

import numpy as np
import pytest

from tifem.Ref_elements.face_elements import FaceQuad4, FaceQuad8


def _analytic_1d(k: int) -> float:
    """int_{-1}^{1} t^k dt -- 0 if k odd, 2/(k+1) if k even."""
    return 0.0 if (k % 2) else 2.0 / (k + 1.0)


def _analytic_2d(a: int, b: int) -> float:
    """int int xi^a eta^b over [-1, 1]^2."""
    return _analytic_1d(a) * _analytic_1d(b)


def quad_integral(provider, a: int, b: int) -> float:
    """sum_i w_i xi_i^a eta_i^b over the provider's GP_weights / GP_coords."""
    total = 0.0
    for w, (xi, eta) in zip(provider.GP_weights, provider.GP_coords):
        total += w * (xi**a) * (eta**b)
    return total


# Guaranteed exactness sets as (a, b) monomial exponents.
_GAUSS3_SET = [(a, b) for a in range(6) for b in range(6)]  # a<=5 and b<=5
_GAUSS2_SET = [(a, b) for a in range(4) for b in range(4)]  # a<=3 and b<=3
_NC_Q4_SET = [(0, 0), (1, 0), (0, 1), (1, 1)]  # {1, xi, eta, xi*eta}
_NC_Q8_SET = [  # serendipity-complete span
    (0, 0),  # 1
    (1, 0),  # xi
    (0, 1),  # eta
    (2, 0),  # xi^2
    (1, 1),  # xi*eta
    (0, 2),  # eta^2
    (2, 1),  # xi^2*eta
    (1, 2),  # xi*eta^2
]

# Expected serendipity Newton-Cotes weight vector in node order.
_NC_Q8_WEIGHTS = np.array(
    [-1.0 / 3.0] * 4 + [4.0 / 3.0] * 4,
    dtype=np.float64,
)

# Node coordinates in declared node order (corners 0-3, mid-edges 4-7).
_Q8_NODES = [
    (-1.0, -1.0),
    (1.0, -1.0),
    (1.0, 1.0),
    (-1.0, 1.0),
    (0.0, -1.0),
    (1.0, 0.0),
    (0.0, 1.0),
    (-1.0, 0.0),
]
_Q4_NODES = [
    (-1.0, -1.0),
    (1.0, -1.0),
    (1.0, 1.0),
    (-1.0, 1.0),
]


def _assert_exact(provider, monomials) -> None:
    for a, b in monomials:
        got = quad_integral(provider, a, b)
        expected = _analytic_2d(a, b)
        np.testing.assert_allclose(
            got,
            expected,
            rtol=1e-10,
            atol=1e-12,
            err_msg=f"monomial xi^{a} eta^{b} integrated inexactly",
        )


def test_default_rule_is_gauss():
    assert FaceQuad8().nGP == 9
    assert FaceQuad4().nGP == 4


@pytest.mark.parametrize("provider_cls", [FaceQuad8, FaceQuad4])
def test_unknown_rule_is_rejected(provider_cls):
    with pytest.raises(ValueError):
        provider_cls(rule="simpson")


@pytest.mark.parametrize(
    "provider_cls, nodes, weights",
    [
        (FaceQuad8, _Q8_NODES, _NC_Q8_WEIGHTS),
        (FaceQuad4, _Q4_NODES, np.ones(4)),
    ],
    ids=["quad8", "quad4"],
)
def test_newton_cotes_points_are_the_nodes_with_nodal_weights(provider_cls, nodes, weights):
    provider = provider_cls(rule="newton_cotes")
    assert provider.nGP == len(nodes)
    np.testing.assert_allclose(np.array(provider.GP_coords), np.array(nodes), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(provider.GP_weights, weights, rtol=1e-10)


@pytest.mark.parametrize(
    "provider_cls, rule, monomials",
    [
        (FaceQuad8, "newton_cotes", _NC_Q8_SET),
        (FaceQuad4, "newton_cotes", _NC_Q4_SET),
        (FaceQuad8, "gauss", _GAUSS3_SET),
        (FaceQuad4, "gauss", _GAUSS2_SET),
    ],
    ids=["quad8-nc", "quad4-nc", "quad8-gauss3x3", "quad4-gauss2x2"],
)
def test_rule_is_exact_on_its_monomial_set(provider_cls, rule, monomials):
    _assert_exact(provider_cls(rule=rule), monomials)


@pytest.mark.parametrize(
    "provider_cls, a, b",
    [(FaceQuad8, 2, 2), (FaceQuad4, 2, 0)],
    ids=["quad8-xi2eta2", "quad4-xi2"],
)
def test_newton_cotes_is_inexact_outside_its_span(provider_cls, a, b):
    provider = provider_cls(rule="newton_cotes")
    assert abs(quad_integral(provider, a, b) - _analytic_2d(a, b)) > 1e-6
