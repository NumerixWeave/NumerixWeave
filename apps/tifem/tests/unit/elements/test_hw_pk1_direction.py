"""``TLCorotated.hw_pk1_direction`` is the derivative of the corotational PK1 stress.

The kernel is compared with an independent NumPy model of the same Gauss-point step
(midpoint kinematics, the unrotated midpoint strain increment, two half-step rotations of
the stress, a J2 return, PK1 pull-back), which is itself checked against central differences.
Removing the rotation derivative, the midpoint-gradient derivative or the rotation of the
carried stress from the reference must be visible on a prestressed, non-coaxial step, and
removing the turning of an orthotropic eigenstrain increment on a step that has one.
"""

import numpy as np
import pytest
import taichi as ti
from _helpers.hw_tangent import oracle_pk1, rotation

_STEPS = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
_SIGMA_N = np.array(  # [Pa] carried Cauchy stress, not coaxial with the step
    [[3.0e8, 1.2e8, -0.8e8], [1.2e8, -1.0e8, 0.6e8], [-0.8e8, 0.6e8, 0.5e8]]
)


pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime")


# [-] eigenstrain increments held in the start frame (the midpoint one is R X R^T).
_EIG_ORTHOTROPIC = rotation([0.4, 0.1, -0.2]) @ np.diag([3.0e-3, -1.0e-3, 0.5e-3])
_EIG_ORTHOTROPIC = _EIG_ORTHOTROPIC @ rotation([0.4, 0.1, -0.2]).T


def _step(case):
    """``(F_n, F, sigma_n, yield_stress, hardening, eig_inc_n)`` of a named fixture."""
    rng = np.random.default_rng(11)
    F_n = rotation([0.2, -0.1, 0.3]) @ (np.eye(3) + 0.03 * rng.standard_normal((3, 3)))
    noise = rng.standard_normal((3, 3))
    none = np.zeros((3, 3))
    if case == "elastic_prestressed":
        F = rotation([0.004, -0.008, 0.006]) @ (F_n + 2.0e-4 * noise)
        return F_n, F, _SIGMA_N, None, 0.0, none
    if case in ("plastic_rotating", "plastic_isotropic_eigenstrain", "plastic_orthotropic"):
        F = rotation([0.05, -0.1, 0.08]) @ (F_n + 6.0e-3 * noise)
        eig = {
            "plastic_rotating": none,
            "plastic_isotropic_eigenstrain": 2.0e-3 * np.eye(3),
            "plastic_orthotropic": _EIG_ORTHOTROPIC,
        }[case]
        return F_n, F, _SIGMA_N, 4.0e8, 2.0e9, eig
    if case == "elastic_orthotropic":
        F = rotation([0.05, -0.1, 0.08]) @ (F_n + 6.0e-3 * noise)
        return F_n, F, _SIGMA_N, None, 0.0, _EIG_ORTHOTROPIC
    if case == "plastic_large_rotation":
        F = rotation([0.3, 0.2, -0.4]) @ (F_n + 2.0e-2 * noise)
        return F_n, F, _SIGMA_N, 4.0e8, 2.0e9, none
    if case == "zero_spin":
        stretch = np.diag([1.004, 0.998, 0.999])
        return np.eye(3), stretch, np.diag([2.0e8, -1.0e8, 0.5e8]), None, 0.0, none
    raise ValueError(case)


@ti.data_oriented
class _Kernel:
    def __init__(self):
        from tifem.Elements.Kinematics import TLCorotated

        self.kin = TLCorotated(ti.f64)

    @ti.kernel
    def run(
        self,
        F_n: ti.types.matrix(3, 3, ti.f64),
        F: ti.types.matrix(3, 3, ti.f64),
        sigma_n: ti.types.matrix(3, 3, ti.f64),
        sigma_mid: ti.types.matrix(3, 3, ti.f64),
        eig_inc_n: ti.types.matrix(3, 3, ti.f64),
        jac_stress: ti.types.matrix(6, 6, ti.f64),
        jac_strain: ti.types.matrix(6, 6, ti.f64),
        dF: ti.types.matrix(3, 3, ti.f64),
    ) -> ti.types.matrix(3, 3, ti.f64):
        H, _E, R, A_inv, Fm_inv = self.kin.hw_increment(F_n, F)
        sigma_end = R @ sigma_mid @ R.transpose()
        return self.kin.hw_pk1_direction(
            dF,
            F.inverse(),
            F.determinant(),
            H,
            R,
            A_inv,
            Fm_inv,
            R @ sigma_n @ R.transpose(),
            R @ eig_inc_n @ R.transpose(),
            sigma_end,
            jac_stress,
            jac_strain,
        )


@pytest.fixture(scope="module")
def kernel():
    return _Kernel()


def _matrix(a):
    return ti.Matrix(np.asarray(a).tolist())


def _kernel_dP(kernel, case, dF):
    F_n, F, sigma_n, yield_stress, hardening, eig = _step(case)
    _P, _dP, (sigma_mid, jac_stress, jac_strain) = oracle_pk1(
        F, F_n, sigma_n, yield_stress, hardening, eig_inc_n=eig
    )
    return kernel.run(
        _matrix(F_n),
        _matrix(F),
        _matrix(sigma_n),
        _matrix(sigma_mid),
        _matrix(eig),
        _matrix(jac_stress),
        _matrix(jac_strain),
        _matrix(dF),
    ).to_numpy()


def _fd_errors(case, dF, derivative):
    F_n, F, sigma_n, yield_stress, hardening, eig = _step(case)
    errors = []
    for h in _STEPS:
        plus = oracle_pk1(F + h * dF, F_n, sigma_n, yield_stress, hardening, eig_inc_n=eig)[0]
        minus = oracle_pk1(F - h * dF, F_n, sigma_n, yield_stress, hardening, eig_inc_n=eig)[0]
        errors.append(
            np.linalg.norm((plus - minus) / (2 * h) - derivative) / np.linalg.norm(derivative)
        )
    return np.array(errors)


_CASES = (
    "elastic_prestressed",
    "plastic_rotating",
    "plastic_large_rotation",
    "zero_spin",
    "plastic_isotropic_eigenstrain",
    "elastic_orthotropic",
    "plastic_orthotropic",
)


@pytest.mark.parametrize("case", _CASES)
def test_kernel_matches_reference_derivative_on_every_basis_direction(kernel, case):
    F_n, F, sigma_n, yield_stress, hardening, eig = _step(case)
    _P, dP, _local = oracle_pk1(F, F_n, sigma_n, yield_stress, hardening, eig_inc_n=eig)
    for k in range(3):
        for l in range(3):
            dF = np.zeros((3, 3))
            dF[k, l] = 1.0
            reference = dP(dF)
            np.testing.assert_allclose(
                _kernel_dP(kernel, case, dF),
                reference,
                rtol=1e-12,
                atol=1e-12 * np.abs(reference).max(),
            )


@pytest.mark.parametrize("case", _CASES)
def test_kernel_matches_central_differences_of_the_step(kernel, case):
    dF = np.random.default_rng(2).standard_normal((3, 3))
    errors = _fd_errors(case, dF, _kernel_dP(kernel, case, dF))
    # Round-off plateau of the central difference (measured below 1e-9 on every case).
    assert errors.min() < 1e-9, errors
    # Second-order truncation over the first decade of the sweep.
    assert 50.0 < errors[0] / errors[1] < 200.0, errors


@pytest.mark.parametrize(
    ("case", "ablate"),
    [
        ("elastic_prestressed", "rotation"),
        ("elastic_prestressed", "midpoint"),
        ("elastic_prestressed", "carried_stress"),
        ("plastic_rotating", "rotation"),
        ("plastic_rotating", "midpoint"),
        ("plastic_rotating", "carried_stress"),
        ("elastic_orthotropic", "eigenstrain_frame"),
        ("plastic_orthotropic", "eigenstrain_frame"),
    ],
)
def test_fixture_detects_each_omitted_term(kernel, case, ablate):
    """A derivative missing one ingredient misses the finite difference the kernel matches."""
    F_n, F, sigma_n, yield_stress, hardening, eig = _step(case)
    dF = np.random.default_rng(2).standard_normal((3, 3))
    exact = _kernel_dP(kernel, case, dF)
    assert _fd_errors(case, dF, exact).min() < 1e-9
    incomplete = oracle_pk1(F, F_n, sigma_n, yield_stress, hardening, ablate=ablate, eig_inc_n=eig)[
        1
    ](dF)
    assert _fd_errors(case, dF, incomplete).min() > 1e-4


def test_isotropic_eigenstrain_increment_has_no_derivative(kernel):
    """An isotropic increment commutes with the rotation: dropping its frame term changes nothing."""
    F_n, F, sigma_n, yield_stress, hardening, eig = _step("plastic_isotropic_eigenstrain")
    dF = np.random.default_rng(2).standard_normal((3, 3))
    full = oracle_pk1(F, F_n, sigma_n, yield_stress, hardening, eig_inc_n=eig)[1](dF)
    dropped = oracle_pk1(
        F, F_n, sigma_n, yield_stress, hardening, ablate="eigenstrain_frame", eig_inc_n=eig
    )[1](dF)
    np.testing.assert_allclose(dropped, full, rtol=1e-12, atol=1e-12 * np.abs(full).max())
