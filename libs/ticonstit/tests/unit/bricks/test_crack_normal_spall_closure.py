"""Crack-normal spall split of the damage-coupling brick (``crack_normal`` closure).

An open crack of normal n keeps ``wt`` of its normal traction and every other stiffness; a closed
one is intact. The tangent is the exact derivative of the stress map at fixed n, and the elastic
form derives from an energy (symmetric). The normal is the maximum principal direction of the
effective stress, frozen at ``CRACK_NORMAL_FREEZE_DAMAGE``.
"""

import gc

import numpy as np
import pytest
import taichi as ti

_V6 = ti.types.vector(6, ti.f64)
_V3 = ti.types.vector(3, ti.f64)
_M66 = ti.types.matrix(6, 6, ti.f64)

_E, _NU = 210e9, 0.3
_MU = _E / (2 * (1 + _NU))
_K = _E / (3 * (1 - 2 * _NU))
_LAM = _K - 2 * _MU / 3


def _c_iso():
    """Isotropic elasticity mapping the tensorial strain Voigt (shear eps_ij) to the stress Voigt."""
    C = np.zeros((6, 6))
    C[:3, :3] = _LAM
    C[:3, :3] += 2 * _MU * np.eye(3)
    C[3:, 3:] = 2 * _MU * np.eye(3)
    return C


def _tens(v):
    return np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])


@pytest.fixture(scope="module")
def dc():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    from ticonstit.bricks import damage_coupling

    yield damage_coupling
    gc.collect()
    ti.reset()


def _degrade(dc, stress, n, wt):
    @ti.kernel
    def run(s: _V6, n: _V3, wt: ti.f64) -> _V6:
        return dc.degrade_stress_crack_normal(s, n, wt, _K, _MU)

    return run(np.asarray(stress, float), np.asarray(n, float), wt).to_numpy()


def _tangent(dc, C, stress, n, wt):
    @ti.kernel
    def run(s: _V6, n: _V3, wt: ti.f64, C: _M66, out: ti.types.ndarray(dtype=_M66, ndim=1)):
        out[0] = dc.degrade_tangent_crack_normal(C, s, n, wt, _K, _MU)

    out = ti.ndarray(dtype=_M66, shape=1)
    run(np.asarray(stress, float), np.asarray(n, float), wt, np.asarray(C, float), out)
    return out.to_numpy()[0]


def _principal(dc, stress):
    @ti.kernel
    def run(s: _V6) -> _V3:
        return dc.max_principal_direction(s)

    return run(np.asarray(stress, float)).to_numpy()


def _update(dc, n_stored, stress, d_t):
    @ti.kernel
    def run(n0: _V3, s: _V6, d: ti.f64, out: ti.types.ndarray(dtype=_V3, ndim=1)):
        n, n_store = dc.crack_normal_update(n0, s, d)
        out[0] = n
        out[1] = n_store

    out = ti.ndarray(dtype=_V3, shape=2)
    run(np.asarray(n_stored, float), np.asarray(stress, float), d_t, out)
    arr = out.to_numpy()
    return arr[0], arr[1]


_N = np.array([0.36, -0.48, 0.8])  # unit
_EPS = np.array([4e-4, -1e-4, 6e-4, 1.5e-4, -2e-4, 0.5e-4])  # tensorial Voigt
_WT = 0.3


def test_registry_and_flag(dc):
    assert dc.resolve_deviatoric_spall_closure("crack_normal") is dc.spall_closure_crack_normal
    assert dc.closure_uses_crack_normal("CRACK_NORMAL")
    assert dc.closure_uses_crack_normal(dc.spall_closure_crack_normal)
    assert not dc.closure_uses_crack_normal("mean_stress_unilateral")
    assert not dc.closure_uses_crack_normal("none")


def test_open_crack_keeps_wt_of_the_normal_traction_only(dc):
    s = _c_iso() @ _EPS
    snn = _N @ _tens(s) @ _N
    assert snn > 0
    out = _degrade(dc, s, _N, _WT)
    # Normal traction scaled by wt.
    np.testing.assert_allclose(_N @ _tens(out) @ _N, _WT * snn, rtol=1e-12)
    # Released part is the stress of a crack-opening strain e n(x)n: lam I + 2 mu n(x)n.
    e = (1 - _WT) * snn / (_LAM + 2 * _MU)
    released = e * (_LAM * np.eye(3) + 2 * _MU * np.outer(_N, _N))
    np.testing.assert_allclose(_tens(out), _tens(s) - released, rtol=1e-12, atol=1e-3)
    # Shear tractions on the crack plane and in-plane shear are untouched (n(x)n has none of
    # the in-plane-to-normal shear; lam I none of any shear) only in the crack frame:
    t_plane = np.cross(_N, [1.0, 0.0, 0.0])
    t_plane /= np.linalg.norm(t_plane)
    np.testing.assert_allclose(
        t_plane @ _tens(out) @ _N, t_plane @ _tens(s) @ _N, rtol=1e-12, atol=1e-3
    )


def test_closed_crack_and_intact_and_zero_normal_are_identity(dc):
    s = _c_iso() @ (-_EPS)
    assert _N @ _tens(s) @ _N < 0
    np.testing.assert_array_equal(_degrade(dc, s, _N, _WT), s)
    s_t = _c_iso() @ _EPS
    np.testing.assert_array_equal(_degrade(dc, s_t, _N, 1.0), s_t)
    np.testing.assert_array_equal(_degrade(dc, s_t, np.zeros(3), _WT), s_t)


def test_tangent_is_the_derivative_at_fixed_normal_and_symmetric_elastic(dc):
    C = _c_iso()
    s = C @ _EPS
    Cd = _tangent(dc, C, s, _N, _WT)
    h = 1e-9
    fd = np.zeros((6, 6))
    for j in range(6):
        de = np.zeros(6)
        de[j] = h
        fd[:, j] = (
            _degrade(dc, C @ (_EPS + de), _N, _WT) - _degrade(dc, C @ (_EPS - de), _N, _WT)
        ) / (2 * h)
    np.testing.assert_allclose(Cd, fd, rtol=1e-6, atol=1e-6 * np.abs(C).max())
    # Elastic form: gradient of psi_0 - c (n.C.eps)^2 / (2 n.C.n); symmetric in the work-conjugate
    # metric (shear columns of the tensorial Voigt carry a factor 2).
    G = np.diag([1, 1, 1, 2, 2, 2.0])
    np.testing.assert_allclose(G @ Cd, (G @ Cd).T, rtol=1e-12, atol=1e-6 * np.abs(C).max())
    # Closed crack: the tangent is the intact one.
    np.testing.assert_array_equal(_tangent(dc, C, -s, _N, _WT), C)


def test_energy_of_the_elastic_form(dc):
    """sigma_d = d psi / d eps with psi = 1/2 eps:C:eps - c (n.C.eps)^2 / (2 (lam + 2 mu))."""
    C = _c_iso()
    G = np.diag([1, 1, 1, 2, 2, 2.0])

    def psi(eps):
        sig = C @ eps
        snn = _N @ _tens(sig) @ _N
        return 0.5 * eps @ G @ sig - (1 - _WT) * snn**2 / (2 * (_LAM + 2 * _MU))

    h = 1e-9
    grad = np.zeros(6)
    for j in range(6):
        de = np.zeros(6)
        de[j] = h
        grad[j] = (psi(_EPS + de) - psi(_EPS - de)) / (2 * h)
    # d psi / d eps_voigt = G sigma (shear entries doubled).
    np.testing.assert_allclose(grad, G @ _degrade(dc, C @ _EPS, _N, _WT), rtol=1e-6)


@pytest.mark.parametrize(
    "stress, expected",
    [
        ([1.0, 2.0, 5.0, 0.0, 0.0, 0.0], [0, 0, 1]),
        ([-3.0, -1.0, -2.0, 0.0, 0.0, 0.0], [0, 1, 0]),
        ([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], [1 / np.sqrt(2), 1 / np.sqrt(2), 0]),
    ],
)
def test_max_principal_direction_simple(dc, stress, expected):
    n = _principal(dc, stress)
    assert abs(abs(n @ np.asarray(expected)) - 1.0) < 1e-12


def test_max_principal_direction_matches_eigh(dc):
    rng = np.random.default_rng(7)
    for _ in range(20):
        s = rng.normal(size=6) * 1e8
        _w, v = np.linalg.eigh(_tens(s))
        n = _principal(dc, s)
        assert abs(np.linalg.norm(n) - 1) < 1e-12
        assert abs(abs(n @ v[:, -1]) - 1) < 1e-9
    np.testing.assert_array_equal(_principal(dc, np.zeros(6)), np.zeros(3))


def test_normal_freezes_at_onset_and_then_stays(dc):
    s_z = [1e8, 1e8, 6e8, 0, 0, 0]
    s_x = [7e8, 1e8, 1e8, 0, 0, 0]
    d_freeze = dc.CRACK_NORMAL_FREEZE_DAMAGE
    # Below onset: rotating principal direction, nothing stored.
    n, n_store = _update(dc, np.zeros(3), s_z, 0.5 * d_freeze)
    assert abs(abs(n[2]) - 1) < 1e-12
    np.testing.assert_array_equal(n_store, np.zeros(3))
    # At onset: stored.
    n, n_store = _update(dc, np.zeros(3), s_z, d_freeze)
    np.testing.assert_array_equal(n, n_store)
    # Frozen: a later stress along x does not rotate it.
    n2, n2_store = _update(dc, n_store, s_x, 0.9)
    np.testing.assert_array_equal(n2, n_store)
    np.testing.assert_array_equal(n2_store, n_store)
