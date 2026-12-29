"""The two tangent variants of ``CohesiveInterface`` against the derivative of its force.

One distorted, warped element with a different mixed-mode opening at every node, from a
committed damage into further damage growth. The nodes of a pair are moved by ``+h/2`` and
``-h/2``, which changes the opening and leaves the midsurface, and with it the frame and the
area, where it is: the difference quotient is then the derivative the ``exact`` variant stores,
without the frame and area terms that neither variant holds.
"""

from decimal import Decimal, localcontext

import numpy as np
import pytest
import taichi as ti

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

DT = 0.1
_PARAMS = {
    "sigma_n": 30.0e6,
    "sigma_s": 60.0e6,
    "G_Ic": 280.0,
    "G_IIc": 800.0,
    "K_n": 1.0e14,
    "K_s": 0.4e14,
    "bk_eta": 1.45,
}
#: (law kind, viscosity [time])
LAWS = [("bk", 0.0), ("bk", 0.05), ("bilinear", 0.0)]
FACES = [("quad4", "gauss"), ("quad8", "newton_cotes")]


def _geometry(face_kind):
    """Coordinates and openings ``(2 nface, 3)``: a sheared, warped patch, node-wise openings."""
    xy = np.array([[0.0, 0.0], [1.1, 0.1], [1.0, 0.9], [-0.1, 1.2]])
    if face_kind == "quad8":
        xy = np.vstack([xy, 0.5 * (xy + np.roll(xy, -1, axis=0))])
    x, y = xy.T
    face = np.column_stack([x, y, 0.2 * x - 0.15 * y + 0.1 * x * y])
    normal = np.array([-0.2, 0.15, 1.0]) / np.linalg.norm([-0.2, 0.15, 1.0])
    opening = np.outer(3.0e-6 * (1.0 + 0.3 * x - 0.2 * y), normal)
    opening[:, 0] += 2.5e-6 * (1.0 - 0.2 * x)
    opening[:, 1] += -1.0e-6 * (1.0 + 0.4 * y)
    U = np.concatenate([-0.5 * opening, 0.5 * opening])
    return np.concatenate([face, face]), U


def _element(face_kind, rule, law_kind="bk", eta_visc=0.0, *, regional=False, **kwargs):
    from ticonstit.Cohesive import CohesiveLaw
    from tifem.Elements.CohesiveInterface import CohesiveInterface
    from tifem.Ref_elements.face_elements import FaceQuad4, FaceQuad8

    face = FaceQuad8(rule=rule) if face_kind == "quad8" else FaceQuad4(rule=rule)
    law = CohesiveLaw(params={**_PARAMS, "eta_visc": eta_visc}, law_kind=law_kind)
    if regional:
        kwargs["point_params"] = np.array([law.point_params(sigma_n=25.0e6, G_IIc=600.0)])
    elem = CohesiveInterface(1, face=face, law=law, **kwargs)
    elem.set_connectivity(np.arange(elem.nnodes)[None, :])
    return elem


def _field(values):
    out = ti.Vector.field(3, ti.f64, shape=values.shape[0])
    out.from_numpy(values)
    return out


def _state(face_kind, rule, law_kind="bk", eta_visc=0.0, **kwargs):
    """The element with the damage of 0.7 of the opening committed, and the ``X``, ``U`` fields."""
    elem = _element(face_kind, rule, law_kind, eta_visc, **kwargs)
    X_np, U_np = _geometry(face_kind)
    X, U = _field(X_np), _field(0.7 * U_np)
    elem.commit_history(X, U, 1.0e3)
    U.from_numpy(U_np)
    return elem, X, U, U_np


def _matrix(elem, X, U):
    """Dense element matrix of either storage form."""
    if elem.matrix_free_tangent:
        elem.Calc_Tangent_Points_Cohesive(X, U, DT)
        return elem.tangent_element_matrices()[0]
    elem.Calc_Element_Stiffness_Cohesive(X, U, DT)
    return elem.Ktangent.to_numpy()[0]


def _difference_quotient(elem, X, U_np, h=1.0e-11):
    """``dF / d(opening of pair k)`` as the columns of the top nodes, ``(ndof, 3 nface)``."""
    U = _field(U_np)
    force = ti.Vector.field(3, ti.f64, shape=U_np.shape[0])
    columns = []
    for node in range(elem.nface):
        for c in range(3):
            pair = []
            for sign in (1.0, -1.0):
                moved = U_np.copy()
                moved[node, c] -= 0.5 * sign * h
                moved[elem.nface + node, c] += 0.5 * sign * h
                U.from_numpy(moved)
                force.fill(0.0)
                elem.Calc_Inner_Force_Cohesive(X, U, force, DT, commit=False)
                pair.append(force.to_numpy().reshape(-1))
            columns.append((pair[0] - pair[1]) / (2.0 * h))
    return np.array(columns).T


@pytest.mark.parametrize("tangent", ["assembled", "matrix_free"])
@pytest.mark.parametrize(("law_kind", "eta_visc"), LAWS)
@pytest.mark.parametrize(("face_kind", "rule"), FACES)
def test_exact_is_the_derivative_of_the_force(face_kind, rule, law_kind, eta_visc, tangent):
    elem, X, U, U_np = _state(
        face_kind, rule, law_kind, eta_visc, tangent=tangent, tangent_variant="exact"
    )
    # Every point is loading: its damage grows from a damaged state and it has not failed.
    elem.Calc_Inner_Force_Cohesive(X, U, ti.Vector.field(3, ti.f64, elem.nnodes), DT, commit=False)
    old, new = elem.damage.to_numpy(), elem.damage_new.to_numpy()
    assert old.min() > 0.1 and (new - old).min() > 1.0e-3 and new.max() < 1.0

    K = _matrix(elem, X, U)
    top = slice(3 * elem.nface, None)
    expected = _difference_quotient(elem, X, U_np)
    scale = np.abs(expected).max()
    np.testing.assert_allclose(K[:, top], expected, rtol=0.0, atol=1.0e-6 * scale)
    # The opening is all the force depends on here: the bottom columns are the negative.
    np.testing.assert_allclose(K[:, : 3 * elem.nface], -K[:, top], rtol=0.0, atol=1e-13 * scale)
    # The derivative is far from symmetric, and the symmetric variant misses it by as much.
    assert np.abs(K - K.T).max() > 0.02 * scale


@pytest.mark.parametrize("regional", [False, True])
@pytest.mark.parametrize("tangent", ["assembled", "matrix_free"])
def test_the_default_is_the_symmetric_part_bit_for_bit(tangent, regional):
    """The default and an explicit ``symmetric`` store the same bits, the symmetric part of the
    exact matrix; the force and the committed history do not depend on the variant."""
    results = {}
    for name, kwargs in {
        "default": {},
        "symmetric": {"tangent_variant": "symmetric"},
        "exact": {"tangent_variant": "exact"},
    }.items():
        elem, X, U, _ = _state("quad4", "gauss", "bk", tangent=tangent, regional=regional, **kwargs)
        force = ti.Vector.field(3, ti.f64, shape=elem.nnodes)
        elem.Calc_Inner_Force_Cohesive(X, U, force, DT, commit=False)
        elem.Calc_Secant_Points_Cohesive(X, U, DT, 1.0e-3)
        results[name] = (
            _matrix(elem, X, U),
            force.to_numpy(),
            elem.damage_new.to_numpy(),
            elem.secant_element_matrices(),
        )
    for a, b in zip(results["default"], results["symmetric"], strict=True):
        np.testing.assert_array_equal(a, b)
    K, K_exact = results["default"][0], results["exact"][0]
    scale = np.abs(K).max()
    np.testing.assert_allclose(K, K.T, rtol=0.0, atol=1.0e-14 * scale)
    np.testing.assert_allclose(K, 0.5 * (K_exact + K_exact.T), rtol=0.0, atol=1.0e-13 * scale)
    assert np.abs(K_exact - K_exact.T).max() > 0.02 * scale
    for a, b in zip(results["default"][1:], results["exact"][1:], strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("regional", [False, True])
@pytest.mark.parametrize(("face_kind", "rule"), FACES)
def test_both_storage_forms_are_one_operator(face_kind, rule, regional):
    """Element matrix, product with a vector, diagonal and nodal blocks of the exact variant."""
    from tifem.fe_operators.adapters import (
        _cohesive_block_diag_accumulate,
        _cohesive_diag_accumulate,
        _cohesive_matvec_accumulate,
    )

    out = {}
    for tangent in ("assembled", "matrix_free"):
        elem, X, U, _ = _state(
            face_kind, rule, "bk", 0.05, tangent=tangent, tangent_variant="exact", regional=regional
        )
        K = _matrix(elem, X, U)
        v_np = np.random.default_rng(3).standard_normal((elem.nnodes, 3))
        v = _field(v_np)
        y = ti.Vector.field(3, ti.f64, shape=elem.nnodes)
        diagonal = ti.Vector.field(3, ti.f64, shape=elem.nnodes)
        blocks = ti.Matrix.field(3, 3, ti.f64, shape=elem.nnodes)
        if tangent == "matrix_free":
            elem.tangent_matvec_accumulate(v, y)
            elem.tangent_diag_accumulate(diagonal)
            elem.tangent_block_diag_accumulate(blocks)
        else:
            args = (elem.Ktangent, elem.connectivity)
            _cohesive_matvec_accumulate(*args, v, y, elem.nnodes)
            _cohesive_diag_accumulate(*args, diagonal, elem.nnodes)
            _cohesive_block_diag_accumulate(*args, blocks, elem.nnodes)
        # Rows are force components: K v, not K^T v.
        product = (K @ v_np.reshape(-1)).reshape(-1, 3)
        scale = np.abs(product).max()
        np.testing.assert_allclose(y.to_numpy(), product, rtol=0.0, atol=1.0e-12 * scale)
        assert np.abs((K.T @ v_np.reshape(-1)).reshape(-1, 3) - product).max() > 1.0e-3 * scale
        nodal = [K[3 * a : 3 * a + 3, 3 * a : 3 * a + 3] for a in range(elem.nnodes)]
        tol = 1.0e-12 * np.abs(K).max()
        np.testing.assert_allclose(blocks.to_numpy(), nodal, rtol=0.0, atol=tol)
        np.testing.assert_allclose(diagonal.to_numpy().ravel(), np.diag(K), rtol=0.0, atol=tol)
        assert np.abs(nodal - np.transpose(nodal, (0, 2, 1))).max() > 1.0e-3 * np.abs(nodal).max()
        out[tangent] = (K, y.to_numpy(), diagonal.to_numpy(), blocks.to_numpy())
    for a, b in zip(out["assembled"], out["matrix_free"], strict=True):
        np.testing.assert_allclose(b, a, rtol=0.0, atol=1.0e-12 * np.abs(a).max())


# A point past onset under a normal opening and a shear opening 1e-10 of it.
_NEAR_MODE_I = {
    "sigma_n": 1.0,
    "sigma_s": 1.0,
    "G_Ic": 0.01,
    "G_IIc": 0.02,
    "K_n": 100.0,
    "K_s": 100.0,
}
_OPENING, _SHEAR = 0.015, 1.5e-12


def _normal_traction(n, s, bk_eta):
    """Traction of the undamaged B-K point loaded to ``(n, s)``, in decimal arithmetic.

    With equal strengths and stiffnesses only the toughness depends on the mode mixity.
    """
    p = {name: Decimal(repr(value)) for name, value in _NEAR_MODE_I.items()}
    mixity = s * s / (n * n + s * s)
    toughness = p["G_Ic"] + (p["G_IIc"] - p["G_Ic"]) * mixity ** Decimal(repr(bk_eta))
    onset, final = p["sigma_n"] / p["K_n"], 2 * toughness / p["sigma_n"]
    opening = (n * n + s * s).sqrt()
    damage = final * (opening - onset) / (opening * (final - onset))
    assert 0 < damage < 1
    return (1 - damage) * p["K_n"] * n


def _coupling(bk_eta, tangent, variant, *, regional=False, dtype=ti.f64):
    """``dTn/ds`` a flat unit element stores under the uniform opening (z normal, x shear)."""
    from ticonstit.Cohesive import CohesiveLaw
    from tifem.Elements.CohesiveInterface import CohesiveInterface
    from tifem.Ref_elements.face_elements import FaceQuad4

    # A regional interface takes the exponent of the row, not the law's.
    law = CohesiveLaw(
        params={**_NEAR_MODE_I, "bk_eta": 2.0 if regional else bk_eta}, law_kind="bk", ti_type=dtype
    )
    rows = np.array([law.point_params(bk_eta=bk_eta)]) if regional else None
    elem = CohesiveInterface(
        1,
        face=FaceQuad4(rule="gauss"),
        law=law,
        dtype=dtype,
        tangent=tangent,
        tangent_variant=variant,
        point_params=rows,
    )
    elem.set_connectivity(np.arange(8)[None, :])
    face = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    X, U = (ti.Vector.field(3, dtype, shape=8) for _ in range(2))
    np_type = np.float32 if dtype == ti.f32 else np.float64
    X.from_numpy(np.concatenate([face, face]).astype(np_type))
    opening = np.zeros((8, 3), dtype=np_type)
    opening[4:] = [_SHEAR, 0.0, _OPENING]
    U.from_numpy(opening)
    K = _matrix(elem, X, U).reshape(8, 3, 8, 3)
    assert np.isfinite(K).all()
    # The shape functions sum to one over a face of unit area.
    return float(K[4:, 2, 4:, 0].sum())


@pytest.mark.parametrize("regional", [False, True])
@pytest.mark.parametrize("tangent", ["assembled", "matrix_free"])
def test_the_coupling_is_kept_close_to_pure_opening(tangent, regional):
    """With an exponent just above one half the coupling fades so slowly that it is still 0.4 of
    the stiffness at a shear opening of 1e-10 of the normal one."""
    with localcontext() as context:
        context.prec = 60
        n, s, h = Decimal(repr(_OPENING)), Decimal(repr(_SHEAR)), Decimal("1e-25")
        ends = [_normal_traction(n, s + sign * h, 0.51) for sign in (1, -1)]
        expected = float((ends[0] - ends[1]) / (2 * h))
    assert abs(expected) > 0.3 * _NEAR_MODE_I["K_n"]
    # The coordinates of order 1 hold the shear opening to about 1e-4.
    exact = _coupling(0.51, tangent, "exact", regional=regional)
    assert exact == pytest.approx(expected, rel=1.0e-3)
    nothing = pytest.approx(0.0, abs=1.0e-12 * _NEAR_MODE_I["K_n"])
    assert _coupling(0.51, tangent, "symmetric", regional=regional) == nothing
    # Below one half the coupling has no bound at pure opening: the shear floor stays.
    assert _coupling(0.4, tangent, "exact", regional=regional) == nothing


@pytest.mark.parametrize("tangent", ["assembled", "matrix_free"])
def test_the_single_precision_coupling_is_bounded_close_to_pure_opening(tangent):
    assert abs(_coupling(0.51, tangent, "exact", dtype=ti.f32)) < _NEAR_MODE_I["K_n"]


def test_an_unknown_variant_is_refused():
    with pytest.raises(ValueError, match="tangent_variant must be one of"):
        _element("quad4", "gauss", tangent_variant="unsymmetric")
