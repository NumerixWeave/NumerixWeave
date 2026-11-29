"""The ``_helpers.aniso_sym_ref`` SymPy orientation oracle against independent
references (einsum, GooseFFT, HyperElastic, ElasticAnisotropic, central FD)."""

import numpy as np
import pytest
from _helpers.aniso_sym_ref import (
    R_from_axis_angle,
    R_from_quaternion,
    R_from_two_vectors,
    SymOrientedMaterial,
    goose_K4_from_pk1_tangent,
    is_rotation,
    rotate4,
    structural_tensor,
    tensor4_to_voigt6_tensorial,
    voigt6_to_tensor4,
)
from _helpers.goose_fs_ref import goose_stvk

from ticonstit.HyperElastic import HyperElasticNeoHookean
from ticonstit.Stress_models.ElasticAnisotropic import rotate_voigt_stiffness

# Shared probes (deterministic — no rng so failures are reproducible).
_R = R_from_axis_angle([1.0, -2.0, 0.5], 0.7)
_F = np.array([[1.1, 0.18, -0.05], [0.03, 0.96, 0.12], [-0.04, 0.07, 1.05]])
_E = 0.5 * (_F.T @ _F - np.eye(3))
_EPS = np.array([[0.02, 0.01, 0.0], [0.01, -0.01, 0.005], [0.0, 0.005, 0.03]])
_K, _MU = 0.8333333333333334, 0.3858520900321295
_NEO = {"mu": 0.4, "kappa": 1.2}
_FIB = {"k1": 2.0, "k2": 1.5}

_ANISO_C6 = np.diag([10.0, 8.0, 6.0, 2.0, 2.5, 3.0])
_ANISO_C6[0, 1] = _ANISO_C6[1, 0] = 4.0
_ANISO_C6[0, 2] = _ANISO_C6[2, 0] = 3.5


def _fd_tangent(model, measure, X, h=1e-6):
    """Central-difference d(stress)/d(X_kl) -> 4-tensor, to FD-validate A4."""
    X = np.asarray(X, dtype=float)
    evalfn = {
        "pk1": model.eval_pk1,
        "pk2": model.eval_pk2,
        "small": model.eval_small,
    }[measure]
    A = np.zeros((3, 3, 3, 3))
    for k in range(3):
        for l in range(3):
            Xp, Xm = X.copy(), X.copy()
            Xp[k, l] += h
            Xm[k, l] -= h
            A[:, :, k, l] = (evalfn(Xp)[0] - evalfn(Xm)[0]) / (2 * h)
    return A


def test_rotate4_matches_einsum_convention():
    C4 = voigt6_to_tensor4(_ANISO_C6)
    assert np.allclose(
        rotate4(C4, _R),
        np.einsum("im,jn,ko,lp,mnop->ijkl", _R, _R, _R, _R, C4),
    )


def test_stvk_pk1_matches_goose():
    P_o, A4 = SymOrientedMaterial("stvk", {"K": _K, "mu": _MU}).eval_pk1(_F)
    P_g, K4_g = goose_stvk(_F, _K, _MU)
    assert np.allclose(P_o, P_g, atol=1e-12)
    assert np.allclose(goose_K4_from_pk1_tangent(A4), K4_g, atol=1e-10)


def test_neo_hookean_frame_indifference():
    P_I = SymOrientedMaterial("neo_hookean", _NEO).eval_pk1(_F)
    P_R = SymOrientedMaterial("neo_hookean", _NEO, R=_R).eval_pk1(_F)
    assert np.allclose(P_I[0], P_R[0], atol=1e-12)
    assert np.allclose(P_I[1], P_R[1], atol=1e-12)


def test_a2_pushforward_equals_rotate4_and_elastic_aniso():
    mat = SymOrientedMaterial("aniso_elastic", {"C_voigt": _ANISO_C6}, R=_R)
    mat0 = SymOrientedMaterial("aniso_elastic", {"C_voigt": _ANISO_C6})
    _, C4_glob = mat.eval_small(_EPS)
    _, C4_mat = mat0.eval_small(_EPS)
    assert np.allclose(C4_glob, rotate4(C4_mat, _R), atol=1e-12)
    # Pattern-1 6x6 == ElasticAnisotropic build-time pre-rotation (A1).
    assert np.allclose(
        tensor4_to_voigt6_tensorial(C4_glob),
        rotate_voigt_stiffness(_ANISO_C6, _R),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "model, measure, X",
    [
        (SymOrientedMaterial("stvk", {"K": _K, "mu": _MU}, R=_R), "pk1", _F),
        (SymOrientedMaterial("hgo", {**_NEO, **_FIB}, R=_R), "pk1", _F),
        (SymOrientedMaterial("aniso_elastic", {"C_voigt": _ANISO_C6}, R=_R), "pk2", _E),
    ],
)
def test_consistent_tangent_fd(model, measure, X):
    _, A = model._eval(measure, X)
    assert np.max(np.abs(A - _fd_tangent(model, measure, X))) < 1e-6


def test_nfibre_hgo_weave():
    """Non-orthogonal weave: A2≡A3, fibre-sign & order invariance, FD tangent."""
    th = np.deg2rad(40.0)
    a, b = np.array([1.0, 0.0, 0.0]), np.array([np.cos(th), np.sin(th), 0.0])
    fams = [{"a0": a, "k1": 2.0, "k2": 1.5}, {"a0": b, "k1": 1.0, "k2": 0.8}]
    weave = SymOrientedMaterial("hgo", {**_NEO, "fibers": fams}, R=_R)
    a3 = SymOrientedMaterial(
        "hgo",
        {
            **_NEO,
            "fibers": [
                {"a0": _R @ a, "k1": 2.0, "k2": 1.5},
                {"a0": _R @ b, "k1": 1.0, "k2": 0.8},
            ],
        },
    )
    Pw, Aw = weave.eval_pk1(_F)
    Pw3, Aw3 = a3.eval_pk1(_F)
    assert np.allclose(Pw, Pw3, atol=1e-11) and np.allclose(Aw, Aw3, atol=1e-10)
    sign = SymOrientedMaterial(
        "hgo",
        {**_NEO, "fibers": [{**f, "a0": -np.asarray(f["a0"])} for f in fams]},
        R=_R,
    )
    assert np.allclose(Pw, sign.eval_pk1(_F)[0], atol=1e-12)  # fibre polarity
    swap = SymOrientedMaterial("hgo", {**_NEO, "fibers": fams[::-1]}, R=_R)
    assert np.allclose(Pw, swap.eval_pk1(_F)[0], atol=1e-12)  # family order
    assert np.max(np.abs(Aw - _fd_tangent(weave, "pk1", _F))) < 1e-6


# --- tension-only HGO variant ---------------------------------------------
def _F_along(a, amp):
    """F = I ± amp·(a⊗a): uniaxial stretch/contraction along ``a`` (drives the
    fibre invariant I4 = a·(FᵀF)·a cleanly above/below 1)."""
    a = np.asarray(a, dtype=float)
    a = a / np.linalg.norm(a)
    return np.eye(3) + amp * np.outer(a, a)


def test_tension_only_hgo_inert_in_compression():
    """Tension-only fibre (I4 < 1) is inert: stress and tangent equal Neo-Hookean."""
    a0 = np.array([1.0, 0.0, 0.0])
    F = _F_along(a0, -0.12)  # contraction along the fibre -> I4 < 1
    I4 = float(a0 @ (F.T @ F) @ a0)
    assert I4 < 1.0, f"probe not in compression (I4={I4:.4f})"

    tens = SymOrientedMaterial("hgo", {**_NEO, **_FIB, "a0": a0}, tension_only=True)
    bila = SymOrientedMaterial("hgo", {**_NEO, **_FIB, "a0": a0}, tension_only=False)
    neo = SymOrientedMaterial("neo_hookean", _NEO)

    P_t, A_t = tens.eval_pk1(F)
    P_n, A_n = neo.eval_pk1(F)
    # Tension-only fibre is exactly inert in compression: == Neo-Hookean.
    assert np.allclose(P_t, P_n, atol=1e-12), "tension-only stress != NH in compression"
    assert np.allclose(A_t, A_n, atol=1e-12), "tension-only tangent != NH in compression"
    # Bilateral fibre stiffens in compression: it must DIFFER from NH (else the
    # tension-only test above would be vacuous).
    P_b, _ = bila.eval_pk1(F)
    assert not np.allclose(P_b, P_n, atol=1e-3), "bilateral fibre should stiffen in compression"


def test_tension_only_hgo_equals_bilateral_in_tension():
    """For I4 > 1 the tension-only and bilateral brackets coincide."""
    a0 = np.array([1.0, 0.0, 0.0])
    F = _F_along(a0, 0.15)  # stretch along the fibre -> I4 > 1
    assert float(a0 @ (F.T @ F) @ a0) > 1.0

    tens = SymOrientedMaterial("hgo", {**_NEO, **_FIB, "a0": a0}, tension_only=True)
    bila = SymOrientedMaterial("hgo", {**_NEO, **_FIB, "a0": a0}, tension_only=False)
    neo = SymOrientedMaterial("neo_hookean", _NEO)

    P_t, A_t = tens.eval_pk1(F)
    P_b, A_b = bila.eval_pk1(F)
    assert np.allclose(P_t, P_b, atol=1e-11), "tension-only != bilateral in tension"
    assert np.allclose(A_t, A_b, atol=1e-10), "tension-only tangent != bilateral"
    # Fibre genuinely active: distinct from the bare matrix.
    P_n, _ = neo.eval_pk1(F)
    assert not np.allclose(P_t, P_n, atol=1e-3), "fibre should be active in tension"


def test_tension_only_hgo_fd_tangent_both_sides():
    """Tension-only fibre (I4 < 1) is inert: stress and tangent equal Neo-Hookean."""
    a0 = np.array([1.0, 0.0, 0.0])
    tens = SymOrientedMaterial("hgo", {**_NEO, **_FIB, "a0": a0}, tension_only=True)
    for amp in (0.15, -0.12):  # tension, compression
        F = _F_along(a0, amp)
        _, A = tens.eval_pk1(F)
        assert np.max(np.abs(A - _fd_tangent(tens, "pk1", F))) < 1e-6


def test_tension_only_hgo_a2_equals_a3():
    """A2 (material a0 + R) equals A3 (rotated a0) for the tension-only bracket."""
    a0 = np.array([1.0, 0.0, 0.0])
    a_glob = _R @ a0
    F = _F_along(a_glob, 0.15)  # tension along the GLOBAL fibre direction
    a2 = SymOrientedMaterial("hgo", {**_NEO, **_FIB, "a0": a0}, R=_R, tension_only=True)
    a3 = SymOrientedMaterial("hgo", {**_NEO, **_FIB, "a0": a_glob}, tension_only=True)
    Pa2, Aa2 = a2.eval_pk1(F)
    Pa3, Aa3 = a3.eval_pk1(F)
    assert np.allclose(Pa2, Pa3, atol=1e-11)
    assert np.allclose(Aa2, Aa3, atol=1e-10)


def test_neo_hookean_matches_hyperelastic_model():
    """Oracle neo_hookean equals HyperElasticNeoHookean (P and dP/dF)."""
    model = HyperElasticNeoHookean(mu=_NEO["mu"], kappa=_NEO["kappa"])
    P_o, A_o = SymOrientedMaterial("neo_hookean", _NEO).eval_pk1(_F)
    S = model.stress(_F)  # PK2
    P_m = _F @ S
    A_m = model.dP_dF(_F)  # ∂P_ij/∂F_kl, same layout as the oracle A4
    assert np.max(np.abs(P_o - P_m)) < 1e-10
    assert np.max(np.abs(A_o - A_m)) < 1e-9


def test_builder_zero_guards_raise():
    """Zero-norm inputs raise instead of returning NaN."""
    with pytest.raises(ValueError):
        R_from_two_vectors([0, 0, 0], [1, 0, 0])
    with pytest.raises(ValueError):
        structural_tensor([0, 0, 0])
    with pytest.raises(ValueError):
        R_from_quaternion((0, 0, 0, 0))
    with pytest.raises(ValueError):
        SymOrientedMaterial("hgo", {**_NEO, "a0": [0, 0, 0], **_FIB}).eval_pk1(_F)


def test_is_rotation_tolerance_is_tight():
    """An R ~6e-6 off orthonormal with det == 1 is rejected by the
    orthonormality check (the det check alone would accept it)."""
    s = 1.0 + 3e-6
    R_bad = np.diag([s, 1.0 / s, 1.0])  # det == 1; RᵀR off-from-I by ~6e-6
    assert abs(np.linalg.det(R_bad) - 1.0) < 1e-10  # det branch would pass
    assert not is_rotation(R_bad)  # rejected by the orthonormality branch
