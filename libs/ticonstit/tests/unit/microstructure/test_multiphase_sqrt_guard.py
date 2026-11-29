"""KKS pair weights ``sqrt(phi_a * phi_b)`` stay finite at a -ulp phase fraction.

A phase that should be exactly 0 can come out as ``-ulp`` (a closure ``1 - sum`` the
backend reassociates), which made ``prefactor`` and ``Antitrapping`` return NaN.
Both now clamp the product at 0: a tiny negative product gives exactly 0 and a
positive product is unchanged.
"""

import numpy as np
import pytest

_TINY_NEGATIVE = -1.0e-17
_EPS = 4.0


@pytest.fixture(scope="module")
def coupling(taichi_initialized):
    """3 phases / 1 species, 2-D; antitrapping on for pairs (0, 2) and (1, 2)."""
    if not taichi_initialized:
        pytest.skip("Taichi not available")
    import taichi as ti

    from ticonstit.Microstructure.multiphase.kks_coupling import KKSCouplingPhysics

    ones_off_diag = [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]
    corrections = [[0, 0, 1], [0, 0, 1], [1, 1, 0]]

    @ti.func
    def dummy_gradient(field, I, i):
        return ti.Vector([0.0, 0.0])

    @ti.func
    def dummy_divergence(field, I, i):
        return 0.0

    return KKSCouplingPhysics(
        Driving_force_function=None,
        gradient=dummy_gradient,
        divergence=dummy_divergence,
        nphases=3,
        n_species=1,
        k_ij=ti.Matrix(ones_off_diag),
        omega_ij=ti.Matrix(ones_off_diag),
        M_ij=ti.Matrix(ones_off_diag),
        D_alpha_ij=ti.Matrix([[1.0e-12, 1.0e-12, 1.0e-10]]),
        slope_alpha_i=ti.Matrix([[-1.0e4], [-2.0e4], [-1.0e2]]),
        Tm_pure=1000.0,
        eps=_EPS,
        Mobility_correction_phases_ij=ti.Matrix(corrections),
        Antitrapping_correction_phases_ij=ti.Matrix(corrections),
        dims=2,
        dtype=ti.f64,
        R=8.314,
        Vm=1.0e-5,
        max_iter=200,
        tol_norm=1.0e-12,
        tol_res=1.0e-12,
    )


@pytest.mark.taichi
@pytest.mark.parametrize(
    ("phi1", "phi2"),
    [(_TINY_NEGATIVE, 1.0), (1.0, _TINY_NEGATIVE), (_TINY_NEGATIVE, 0.5)],
)
def test_prefactor_tiny_negative_product_is_zero(coupling, phi1, phi2):
    import taichi as ti

    out = ti.field(dtype=ti.f64, shape=())

    @ti.kernel
    def compute(a: ti.f64, b: ti.f64):
        out[None] = coupling.prefactor(a, b)

    compute(phi1, phi2)
    assert np.isfinite(out[None])
    assert out[None] == 0.0


@pytest.mark.taichi
def test_prefactor_positive_product_unchanged(coupling):
    import taichi as ti

    out = ti.field(dtype=ti.f64, shape=())

    @ti.kernel
    def compute():
        out[None] = coupling.prefactor(0.25, 0.5)

    compute()
    expected = (8 * 3 / np.pi) * 0.75 * np.sqrt(0.125)
    assert abs(out[None] - expected) < 1e-12


@pytest.fixture(scope="module")
def antitrapping(coupling):
    """Kernel returning ``Antitrapping`` (species 0, both components) for given phis.

    c_i, the phase rates and the gradients are nonzero, so only the ``sqrt`` weight
    can zero a pair's contribution.
    """
    import taichi as ti

    out = ti.Vector.field(2, dtype=ti.f64, shape=())

    @ti.kernel
    def compute(p0: ti.f64, p1: ti.f64, p2: ti.f64):
        phis = ti.Vector([p0, p1, p2])
        c_i = ti.Matrix([[0.30], [0.40], [0.55]])
        rates = ti.Vector([0.1, -0.2, 0.3])
        grad = ti.Matrix([[1.0, 0.5], [-0.5, 1.0], [0.25, -1.0]])
        J = coupling.Antitrapping(phis, c_i, rates, grad)
        out[None] = ti.Vector([J[0, 0], J[0, 1]])

    def run(p0, p1, p2):
        compute(p0, p1, p2)
        return out[None].to_numpy()

    return run


@pytest.mark.taichi
def test_antitrapping_tiny_negative_product_is_zero(antitrapping):
    """phi_0 = -ulp against phi_2 = 1 (and phi_1 = 0): every active pair weight is 0."""
    J = antitrapping(_TINY_NEGATIVE, 0.0, 1.0)
    assert np.all(np.isfinite(J))
    np.testing.assert_array_equal(J, 0.0)


@pytest.mark.taichi
def test_antitrapping_positive_products_unchanged(antitrapping):
    """Interior phis: the closed-form pairwise sum over (0, 2) and (1, 2)."""
    phis = np.array([0.2, 0.3, 0.5])
    c = np.array([0.30, 0.40, 0.55])
    D = np.array([1.0e-12, 1.0e-12, 1.0e-10])
    rates = np.array([0.1, -0.2, 0.3])
    grad = np.array([[1.0, 0.5], [-0.5, 1.0], [0.25, -1.0]])

    expected = np.zeros(2)
    for i, j in ((0, 2), (1, 2)):
        beta = j if D[i] >= D[j] else i
        expected += (
            (np.pi * _EPS / 4)
            * np.sqrt(phis[i] * phis[j])
            * (c[i] - c[j])
            * ((D[i] - D[j]) / (D[i] + D[j]))
            * rates[beta]
            * grad[beta]
            / np.linalg.norm(grad[beta])
        )
    np.testing.assert_allclose(antitrapping(*phis), expected, rtol=1e-10)
