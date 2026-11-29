"""One-point HEX8 hourglass stabilisation (host precompute): mode counts, affine consistency,
the selective-integration identity, exact mean-gradient geometry and refusal of invalid cells."""

import numpy as np
import pytest
import scipy.linalg
import taichi as ti

from tifem.Elements.hex8_hourglass import (
    affine_complement_basis,
    affine_complement_modes,
    hex8_hourglass_stiffness,
    hex8_mean_geometry,
    hourglass_stiffness_matrix,
    pack_symmetric,
)
from tifem.Ref_elements.HEX8 import (
    HEX8_NODE_SIGNS,
    Hexahedron8R,
    hex8_gauss_rule,
    hex8_natural_gradients,
)

E_MOD = 200.0e9
NU = 0.3
MU = E_MOD / (2.0 * (1.0 + NU))
LAM = E_MOD * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
_M = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
_ONE = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
_C = LAM * np.outer(_ONE, _ONE) + 2.0 * MU * np.eye(6)  # tensorial Voigt, shear 2 mu
_C_DEV = 2.0 * MU * (np.eye(6) - np.outer(_ONE, _ONE) / 3.0)
_NULL_RTOL = 1.0e-10


def _box(lengths=(1.0, 1.0, 1.0)) -> np.ndarray:
    return 0.5 * (HEX8_NODE_SIGNS + 1.0) * np.asarray(lengths)


def _warped(seed: int, amplitude: float = 0.15) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return _box() + amplitude * rng.uniform(-1.0, 1.0, (8, 3))


def _parallelepiped() -> np.ndarray:
    shear = np.array([[1.0, 0.3, -0.2], [0.0, 1.5, 0.25], [0.1, 0.0, 0.8]])
    return _box() @ shear.T + np.array([2.0, -1.0, 0.5])


GEOMETRIES = {
    "unit_cube": _box(),
    "aspect_4": _box((4.0, 1.0, 1.0)),
    "aspect_20_flat": _box((2.0, 1.0, 0.1)),
    "parallelepiped": _parallelepiped(),
    "warped_a": _warped(1),
    "warped_b": _warped(7, 0.2),
}


def _strain_matrix(grads: np.ndarray) -> np.ndarray:
    """Test-side tensorial-Voigt B (6, 24), written per node."""
    B = np.zeros((6, 24))
    for a, (gx, gy, gz) in enumerate(grads):
        u, v, w = 3 * a, 3 * a + 1, 3 * a + 2
        B[0, u], B[1, v], B[2, w] = gx, gy, gz
        B[3, u], B[3, v] = 0.5 * gy, 0.5 * gx
        B[4, u], B[4, w] = 0.5 * gz, 0.5 * gx
        B[5, v], B[5, w] = 0.5 * gz, 0.5 * gy
    return B


def _point_gradients(X: np.ndarray, n_per_axis: int):
    """Physical gradients, w det J and det J on an n^3 Gauss rule (test-side)."""
    pts, wts = hex8_gauss_rule(n_per_axis)
    out = []
    for p, w in zip(pts, wts):
        dxi = hex8_natural_gradients(p)[0]
        J = X.T @ dxi
        out.append((dxi @ np.linalg.inv(J), w * np.linalg.det(J), np.linalg.det(J)))
    return out


def _base_stiffness(X: np.ndarray) -> np.ndarray:
    """K_0 = V0 Bbar^T M C Bbar of the mean-gradient one-point element."""
    geom = hex8_mean_geometry(X)
    Bbar = _strain_matrix(geom.mean_gradients[0])
    return geom.volume[0] * Bbar.T @ _M @ _C @ Bbar


def _rigid_modes(X: np.ndarray) -> np.ndarray:
    """(24, 6): three translations and three infinitesimal rotations about the centroid."""
    Xc = X - X.mean(axis=0)
    modes = []
    for i in range(3):
        t = np.zeros((8, 3))
        t[:, i] = 1.0
        modes.append(t.reshape(-1))
    for i in range(3):
        omega = np.zeros(3)
        omega[i] = 1.0
        modes.append(np.cross(omega, Xc).reshape(-1))
    return np.stack(modes, axis=1)


def _constant_strain_modes(X: np.ndarray) -> np.ndarray:
    """(24, 6): u = eps X for the six unit symmetric strains."""
    modes = []
    for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
        eps = np.zeros((3, 3))
        eps[i, j] = eps[j, i] = 1.0
        modes.append((X @ eps.T).reshape(-1))
    return np.stack(modes, axis=1)


def _Kh(X: np.ndarray, mu: float = MU) -> np.ndarray:
    """K_h = Q A Q^T formed on the host from the precomputed factors."""
    h = hex8_hourglass_stiffness(X, mu)
    return hourglass_stiffness_matrix(h.basis, h.stabilisation)[0]


def _null_count(K: np.ndarray) -> int:
    w = np.linalg.eigvalsh(K)
    return int(np.sum(w < _NULL_RTOL * w.max()))


@ti.kernel
def _taichi_dN(ref: ti.template(), pts: ti.template(), out: ti.template()):
    for p in range(pts.shape[0]):
        d = ref.get_dN(pts[p][0], pts[p][1], pts[p][2])
        for a in ti.static(range(8)):
            for k in ti.static(range(3)):
                out[p, a, k] = d[a, k]


def test_host_gradients_match_the_taichi_reference_element():
    """The host shape-gradient twin equals Hexahedron8R.get_dN, and the 2x2x2 host rule is the element's full rule."""
    ref = Hexahedron8R(reducedI=False)
    rng = np.random.default_rng(0)
    pts_np = np.vstack([HEX8_NODE_SIGNS, rng.uniform(-1.0, 1.0, (12, 3))])
    pts = ti.Vector.field(3, ti.f64, shape=pts_np.shape[0])
    out = ti.field(ti.f64, shape=(pts_np.shape[0], 8, 3))
    pts.from_numpy(pts_np)
    _taichi_dN(ref, pts, out)
    np.testing.assert_allclose(hex8_natural_gradients(pts_np), out.to_numpy(), rtol=0, atol=1e-15)

    host_pts, host_w = hex8_gauss_rule(2)
    ti_rule = ref.GPs.to_numpy()
    assert sorted(map(tuple, np.round(host_pts, 14))) == sorted(
        map(tuple, np.round(ti_rule[:, :3], 14))
    )
    np.testing.assert_allclose(host_w, 1.0)


@pytest.mark.parametrize("name", sorted(GEOMETRIES))
def test_affine_complement_basis_is_orthonormal_and_blind_to_affine_fields(name):
    """Q^T Q = I, Q^T u = 0 for every affine field, and the affine fields fill the remaining 12 dofs."""
    X = GEOMETRIES[name]
    Q = affine_complement_basis(X)[0]
    np.testing.assert_allclose(Q.T @ Q, np.eye(12), atol=1e-13)
    affine = np.hstack([_rigid_modes(X), _constant_strain_modes(X)])
    assert np.linalg.matrix_rank(affine) == 12
    assert np.abs(Q.T @ affine).max() <= 1e-13 * np.abs(affine).max()


@pytest.mark.parametrize("name", sorted(GEOMETRIES))
def test_stabilisation_leaves_exactly_the_six_rigid_modes(name):
    """K_0 has 18 null modes; K_0 + K_h has 6, and they are the rigid motions."""
    X = GEOMETRIES[name]
    K0 = _base_stiffness(X)
    K = K0 + _Kh(X)
    assert _null_count(K0) == 18
    assert _null_count(K) == 6

    w, V = np.linalg.eigh(K)
    null = V[:, w < _NULL_RTOL * w.max()]
    R = _rigid_modes(X)
    residual = null - R @ np.linalg.lstsq(R, null, rcond=None)[0]
    assert np.abs(residual).max() < 1e-8


@pytest.mark.parametrize("name", sorted(GEOMETRIES))
def test_every_spurious_mode_of_the_base_element_is_restored(name):
    """The 12 zero-energy directions of K_0 that are not rigid all carry positive stabilisation work."""
    X = GEOMETRIES[name]
    K0 = _base_stiffness(X)
    Kh = _Kh(X)
    w, V = np.linalg.eigh(K0)
    null = V[:, w < _NULL_RTOL * w.max()]
    R, _ = np.linalg.qr(_rigid_modes(X))
    U, sv, _ = np.linalg.svd(null - R @ (R.T @ null), full_matrices=False)
    assert sv[11] > 0.5 and sv[12] < 1e-6, sv  # 12 directions beyond the rigid span
    spurious = U[:, :12]
    work = np.linalg.eigvalsh(spurious.T @ Kh @ spurious)
    assert work.min() > 1e-6 * np.linalg.eigvalsh(Kh).max()


@pytest.mark.parametrize("name", sorted(GEOMETRIES))
def test_no_stabilisation_force_or_energy_on_affine_fields(name):
    """Translations, infinitesimal rotations and the six constant strains give K_h u = 0."""
    X = GEOMETRIES[name]
    Kh = _Kh(X)
    affine = np.hstack([_rigid_modes(X), _constant_strain_modes(X)])
    scale = np.abs(Kh).max() * np.abs(affine).max()
    assert np.abs(Kh @ affine).max() <= 1e-13 * scale
    energies = 0.5 * np.einsum("im,ij,jm->m", affine, Kh, affine)
    assert np.abs(energies).max() <= 1e-13 * scale * np.abs(affine).max()


@pytest.mark.parametrize("name", sorted(GEOMETRIES))
def test_stabilised_element_equals_selective_deviatoric_integration(name):
    """K_0 + K_h equals 2x2x2 deviatoric plus mean-gradient volumetric stiffness."""
    X = GEOMETRIES[name]
    geom = hex8_mean_geometry(X)
    Bbar = _strain_matrix(geom.mean_gradients[0])
    K_sel = geom.volume[0] * Bbar.T @ _M @ (_C - _C_DEV) @ Bbar
    for grads, wdet, _det in _point_gradients(X, 2):
        Bg = _strain_matrix(grads)
        K_sel += wdet * Bg.T @ _M @ _C_DEV @ Bg
    K = _base_stiffness(X) + _Kh(X)
    assert np.abs(K - K_sel).max() <= 1e-12 * np.abs(K_sel).max()


@pytest.mark.parametrize("name", ["warped_a", "warped_b", "parallelepiped"])
def test_stiffness_does_not_depend_on_the_nonaffine_basis(name):
    """An independent basis of ker(T^T) (raw coordinates, scipy null_space) gives the same K_h."""
    X = GEOMETRIES[name]
    H = scipy.linalg.null_space(np.hstack([np.ones((8, 1)), X]).T)
    Q = np.kron(H, np.eye(3))
    geom = hex8_mean_geometry(X)
    Bbar = _strain_matrix(geom.mean_gradients[0])
    A = np.zeros((12, 12))
    for grads, wdet, _det in _point_gradients(X, 2):
        D = (_strain_matrix(grads) - Bbar) @ Q
        A += wdet * D.T @ _M @ _C_DEV @ D
    Kh = _Kh(X)
    assert np.abs(Q @ A @ Q.T - Kh).max() <= 1e-12 * np.abs(Kh).max()


@pytest.mark.parametrize("name", ["warped_a", "warped_b"])
def test_mean_geometry_is_exact_on_warped_cells(name):
    """V0 and the mean gradients match a 4x4x4 oracle and satisfy sum gbar = 0, sum X (x) gbar = I."""
    X = GEOMETRIES[name]
    geom = hex8_mean_geometry(X)
    oracle = _point_gradients(X, 4)
    V = sum(wdet for _g, wdet, _d in oracle)
    gbar = sum(wdet * g for g, wdet, _d in oracle) / V
    assert abs(geom.volume[0] - V) <= 1e-14 * V
    np.testing.assert_allclose(geom.mean_gradients[0], gbar, rtol=0, atol=1e-13)
    np.testing.assert_allclose(gbar.sum(axis=0), 0.0, atol=1e-13)
    np.testing.assert_allclose(X.T @ gbar, np.eye(3), atol=1e-13)


def test_mean_gradient_differs_from_the_centre_gradient_only_on_non_affine_cells():
    """On a parallelepiped the mean and centre gradients coincide; on a warped cell they do not."""
    centre = hex8_natural_gradients(np.zeros(3))[0]
    for name, differs in (("parallelepiped", False), ("warped_a", True)):
        X = GEOMETRIES[name]
        g0 = centre @ np.linalg.inv(X.T @ centre)
        gap = np.abs(g0 - hex8_mean_geometry(X).mean_gradients[0]).max()
        assert bool(gap > 1e-6) == differs, f"{name}: gap {gap:.3e}"


def test_stabilisation_is_linear_in_the_shear_modulus():
    """K_h scales with mu only; coercivity is reported and decreases with element aspect ratio."""
    X = GEOMETRIES["warped_a"]
    k1 = _Kh(X)
    k2 = _Kh(X, 3.0 * MU)
    assert np.abs(k2 - 3.0 * k1).max() <= 1e-13 * np.abs(k2).max()
    ratios = [hex8_hourglass_stiffness(_box((a, 1.0, 1.0)), MU).coercivity[0] for a in (1, 4, 16)]
    assert ratios[0] > ratios[1] > ratios[2] > 0.0


@pytest.mark.parametrize(
    ("X", "match"),
    [
        (_box()[[4, 5, 6, 7, 0, 1, 2, 3]], "non-positive Jacobian"),
        (_box() * np.array([1.0, 1.0, 0.0]), "non-positive Jacobian"),
        (_box((1.0e4, 1.0, 1.0)), "not positive definite"),
    ],
    ids=["inverted", "flat", "aspect_1e4"],
)
def test_inverted_or_degenerate_cells_are_refused(X, match):
    """Inverted and flat cells, and a cell whose A fails the coercivity ratio, raise instead of being stabilised."""
    with pytest.raises(ValueError, match=match):
        hex8_hourglass_stiffness(X, MU)


@pytest.mark.parametrize("mu", [0.0, -1.0, float("nan")])
def test_non_positive_shear_modulus_is_refused(mu):
    """A non-positive or non-finite shear modulus raises."""
    with pytest.raises(ValueError, match="shear modulus"):
        hex8_hourglass_stiffness(_box(), mu)


@pytest.mark.parametrize("name", ["unit_cube", "warped_a"])
def test_factors_are_consistent_with_the_basis_and_the_packing(name):
    """H spans the non-affine complement (Q = H (x) I3), A is symmetric positive definite and packs losslessly."""
    X = GEOMETRIES[name]
    h = hex8_hourglass_stiffness(X, MU)
    H, A = h.basis[0], h.stabilisation[0]
    np.testing.assert_allclose(H.T @ H, np.eye(4), atol=1e-13)
    np.testing.assert_allclose(np.kron(H, np.eye(3)), affine_complement_basis(X)[0], atol=0)
    np.testing.assert_array_equal(H, affine_complement_modes(X)[0])
    assert np.array_equal(A, A.T) and np.linalg.eigvalsh(A)[0] > 0.0
    packed = pack_symmetric(A[None])[0]
    assert packed.shape == (78,)
    for r in range(12):
        for c in range(12):
            lo, hi = min(r, c), max(r, c)
            assert packed[lo * 12 - lo * (lo - 1) // 2 + hi - lo] == A[r, c]
