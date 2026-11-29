"""``KKSCouplingPhysics.partition_slope``: ``dc_alpha/dc`` of the binary-dilute partition (issue #977).

The closed form ``k_alpha = c_alpha(1-c_alpha) / sum_beta phis[beta] c_beta(1-c_beta)`` is checked
against central differences of the converged partition Newton, together with the identity
``sum_alpha phis[alpha] k_alpha = 1`` and ``k_alpha >= 0``.
"""

import numpy as np
import pytest

# Same nondimensional physics as test_kks_partition_newton.py.
_R = 8.31446 / (1.0e9 * 1.0e-27)
_VM = 1.0e-5 / 1.0e-27
_T = 900.0
_TM = 1000.0
_SLOPES = (-1.0e4, -1.0e4, -105.0)


def _make_coupling():
    import taichi as ti

    from ticonstit.Microstructure.multiphase.kks_coupling import KKSCouplingPhysics

    ones_off_diag = [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]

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
        slope_alpha_i=ti.Matrix([[s] for s in _SLOPES]),
        Tm_pure=_TM,
        eps=4.0,
        Mobility_correction_phases_ij=ti.Matrix([[0, 0, 1], [0, 0, 1], [1, 1, 0]]),
        Antitrapping_correction_phases_ij=ti.Matrix([[0, 0, 1], [0, 0, 1], [1, 1, 0]]),
        dims=2,
        dtype=ti.f64,
        R=_R,
        Vm=_VM,
        max_iter=300,
        tol_norm=1.0e-13,
        tol_res=1.0e-13,
    )


@pytest.fixture(scope="module")
def runner(taichi_initialized):
    """Kernel over the member's session Taichi runtime; Taichi objects released at teardown."""
    ti = pytest.importorskip("taichi")
    if taichi_initialized is None:
        pytest.skip("taichi not installed")
    coupling = _make_coupling()
    out_ci = ti.Vector.field(3, dtype=ti.f64, shape=())
    out_k = ti.Vector.field(3, dtype=ti.f64, shape=())

    @ti.kernel
    def solve(c: ti.f64, p0: ti.f64, p1: ti.f64, p2: ti.f64):
        phis = ti.Vector([p0, p1, p2])
        c_i_eq = coupling.Equilibrium_concentration(_T)
        c_i = ti.Matrix([[c_i_eq[0, 0] - 0.001], [c_i_eq[1, 0] - 0.001], [c_i_eq[2, 0] + 0.002]])
        root = coupling.Newton(_T, c, phis, c_i_eq, c_i, 0)
        out_ci[None] = root
        # Matrices reach a @ti.func by value: c_i still holds the seed, so rebuild the root.
        c_i_root = ti.Matrix([[root[0]], [root[1]], [root[2]]])
        out_k[None] = coupling.partition_slope(phis, c_i_root)

    def run(c: float, phis):
        solve(float(c), *(float(p) for p in phis))
        return out_ci[None].to_numpy(), out_k[None].to_numpy()

    holder = {"coupling": coupling, "out_ci": out_ci, "out_k": out_k, "solve": solve}
    yield run
    import gc

    # Release the Taichi-owning objects while the session runtime is alive (lesson L507).
    holder.clear()
    gc.collect()


@pytest.mark.parametrize(
    "c,phis",
    [
        (0.05, (0.374, 0.374, 0.252)),
        (0.15, (0.374, 0.374, 0.252)),
        (0.25, (0.374, 0.374, 0.252)),
        (0.10, (0.0, 0.0, 1.0)),
        (0.10, (0.9, 0.0, 0.1)),
        (0.20, (0.5, 0.5, 0.0)),
    ],
)
def test_partition_slope_matches_central_difference_and_sums_to_one(runner, c, phis):
    h = 1.0e-5
    ci_p, _ = runner(c + h, phis)
    ci_m, _ = runner(c - h, phis)
    _, k = runner(c, phis)
    fd = (ci_p - ci_m) / (2.0 * h)
    assert np.all(k >= 0.0)
    assert abs(float(np.dot(phis, k)) - 1.0) <= 1.0e-12
    np.testing.assert_allclose(k, fd, rtol=2.0e-5, atol=1.0e-7)


def test_partition_slope_bounds_the_effective_diffusivity(runner):
    """``sum phis D k <= max D`` follows from ``sum phis k = 1`` and ``k >= 0``."""
    D = np.array([1.0e-12, 1.0e-12, 1.0e-10])
    for c, phis in ((0.05, (0.374, 0.374, 0.252)), (0.3, (0.9, 0.0, 0.1))):
        _, k = runner(c, phis)
        d_eff = float(np.sum(np.array(phis) * D * k))
        assert 0.0 <= d_eff <= D.max() * (1.0 + 1.0e-12)
