"""``KKSCouplingPhysics`` (ticonstit) pieces the tipf KKS model calls, against closed forms.

Gibbs-simplex projection lands on the simplex and agrees with the closed-form
3-phase projection; prefactor, equilibrium concentration, functional derivative,
driving-force antisymmetry and the Newton partition match their analytic limits.
"""

import numpy as np
import pytest

_SLOPES = np.array([[-1.0e4], [-2.0e4], [-1.0e2]])
_TM_PURE = 1000.0


def _make_kks_coupling(ti):
    """3 phases / 1 species, chemistry populated so Driving_force and Newton are defined."""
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
        Driving_force_function=None,  # auto-bind to self.Driving_force
        gradient=dummy_gradient,
        divergence=dummy_divergence,
        nphases=3,
        n_species=1,
        k_ij=ti.Matrix(ones_off_diag),
        omega_ij=ti.Matrix(ones_off_diag),
        M_ij=ti.Matrix(ones_off_diag),
        D_alpha_ij=ti.Matrix([[1.0e-12], [1.0e-12], [1.0e-10]]),
        slope_alpha_i=ti.Matrix(_SLOPES.tolist()),
        Tm_pure=_TM_PURE,
        eps=4.0,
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


@pytest.fixture(scope="module")
def coupling(taichi_initialized):
    if taichi_initialized is None:
        pytest.skip("taichi not installed")
    import taichi as ti

    return _make_kks_coupling(ti)


@pytest.fixture(scope="module")
def project_simplex(coupling):
    """Kernel returning ``(multiphase projection, closed-form 3-phase projection)``."""
    import taichi as ti

    from ticonstit.Microstructure.multiphase.gibbs_simplex import (
        M_weighted_gibbs_simplex_3phases,
    )

    @ti.kernel
    def run(pa: ti.f64, pb: ti.f64, pc: ti.f64) -> ti.types.vector(6, ti.f64):
        # Mobility matrix with positive off-diagonals (the solve negates them).
        M = ti.Matrix([[0.1 + 1e-4, 1e-4, 0.1], [1e-4, 0.1 + 1e-4, 0.1], [0.1, 0.1, 0.2]])
        gen = coupling.M_weighted_gibbs_simplex_multiphase(ti.Vector([pa, pb, pc]), M)
        a, b, c = M_weighted_gibbs_simplex_3phases(pa, pb, pc, M[0, 1], M[0, 2], M[1, 2])
        return ti.Vector([gen[0], gen[1], gen[2], a, b, c])

    return run


_SIMPLEX_CASES = [
    (0.4, 0.3, 0.3),
    (-0.1, 0.6, 0.5),
    (0.4, -0.1, 0.7),
    (0.5, 0.6, -0.1),
    (-0.1, -0.2, 1.3),
    (3.0, -1.0, -1.0),
    (-1.0, 2.0, 0.0),
]


@pytest.mark.taichi
@pytest.mark.parametrize("case", _SIMPLEX_CASES, ids=[str(c) for c in _SIMPLEX_CASES])
def test_gibbs_simplex_projection(project_simplex, case):
    """Both projections give sum 1, phi >= 0, and agree; on-simplex input is unchanged."""
    r = np.array(project_simplex(*case))
    gen, closed = r[:3], r[3:]

    for out in (gen, closed):
        assert abs(out.sum() - 1.0) < 1e-12
        assert out.min() >= -1e-14
    np.testing.assert_allclose(gen, closed, atol=1e-10)
    if min(case) >= 0.0:
        np.testing.assert_allclose(gen, case, atol=1e-10)


@pytest.mark.taichi
def test_prefactor_analytic(coupling):
    """``prefactor = (8*nu/pi)*(phi1+phi2)*sqrt(phi1*phi2)``."""
    import taichi as ti

    result = ti.field(dtype=ti.f64, shape=())

    @ti.kernel
    def compute():
        result[None] = coupling.prefactor(0.4, 0.6)

    compute()
    expected = (8 * 3 / np.pi) * (0.4 + 0.6) * np.sqrt(0.4 * 0.6)
    assert abs(result[None] - expected) < 1e-12


@pytest.mark.taichi
def test_equilibrium_concentration_analytic(coupling):
    """``c_eq[i, j] = (T - Tm_pure) / slope[i, j]``."""
    import taichi as ti

    T_probe = 950.0
    out = ti.Matrix.field(3, 1, dtype=ti.f64, shape=())

    @ti.kernel
    def compute():
        out[None] = coupling.Equilibrium_concentration(T_probe)

    compute()
    np.testing.assert_allclose(out[None].to_numpy(), (T_probe - _TM_PURE) / _SLOPES, rtol=1e-12)


@pytest.mark.taichi
def test_functional_derivative_excludes_self_term(coupling):
    """For phase 0 with unit off-diagonal omega and k the sum is ``phis[1:] + lap[1:]``."""
    import taichi as ti

    out = ti.field(dtype=ti.f64, shape=())

    @ti.kernel
    def compute():
        phis = ti.Vector([0.1, 0.3, 0.6])
        lap = ti.Vector([10.0, 20.0, 30.0])
        out[None] = coupling.Functional_derivative_F_phi(phis, lap, 0)

    compute()
    assert abs(out[None] - ((0.3 + 0.6) + (20.0 + 30.0))) < 1e-12


@pytest.mark.taichi
def test_driving_force_antisymmetric_under_phase_swap(coupling):
    import taichi as ti

    ab = ti.field(dtype=ti.f64, shape=())
    ba = ti.field(dtype=ti.f64, shape=())

    @ti.kernel
    def compute():
        c_i = ti.Matrix([[0.30], [0.40], [0.55]])
        c_i_eq = ti.Matrix([[0.25], [0.35], [0.50]])
        ab[None] = coupling.Driving_force(900.0, c_i, c_i_eq, 0, 1)
        ba[None] = coupling.Driving_force(900.0, c_i, c_i_eq, 1, 0)

    compute()
    assert abs(ab[None] + ba[None]) < 1e-9


@pytest.mark.taichi
def test_newton_partition_recovers_mixture_rule(coupling):
    """The converged partition satisfies ``sum_alpha phi_alpha * c_alpha = c`` inside (0, 1)."""
    import taichi as ti

    out = ti.Vector.field(3, dtype=ti.f64, shape=())

    @ti.kernel
    def compute():
        c_target = 0.40
        phis = ti.Vector([0.20, 0.30, 0.50])
        c_i_eq = ti.Matrix([[0.25], [0.35], [0.50]])
        c_i = ti.Matrix([[c_target], [c_target], [c_target]])
        out[None] = coupling.Newton(900.0, c_target, phis, c_i_eq, c_i, 0)

    compute()
    partitioned = out[None].to_numpy()
    assert abs(np.dot([0.20, 0.30, 0.50], partitioned) - 0.40) < 1.0e-8
    assert np.all(partitioned > 0.0)
    assert np.all(partitioned < 1.0)
