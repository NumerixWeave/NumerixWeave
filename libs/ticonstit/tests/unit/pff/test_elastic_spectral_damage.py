"""``ElasticSpectralDamage``: Miehe spectral stress and consistent tangent against a
NumPy eigvalsh energy oracle."""

from __future__ import annotations

import gc

import numpy as np
import pytest
import taichi as ti

K = 120.0e9
MU = 45.0e9
KAPPA = 1.0e-6
LAM = K - 2.0 * MU / 3.0


@ti.data_oriented
class _AT2Degradation:
    def __init__(self, kappa: float) -> None:
        self.kappa = float(kappa)

    @ti.func
    def degradation(self, phi):
        return self.kappa + (1.0 - self.kappa) * (1.0 - phi) ** 2


def _intact_stress(eps: np.ndarray) -> np.ndarray:
    return LAM * np.trace(eps) * np.eye(3) + 2.0 * MU * eps


def _intact_action(deps: np.ndarray) -> np.ndarray:
    return LAM * np.trace(deps) * np.eye(3) + 2.0 * MU * deps


def _total_energy_numpy(eps: np.ndarray, phi: float) -> float:
    """Independent NumPy eigvalsh oracle for ``g psi+ + psi-``."""
    values = np.linalg.eigvalsh(eps)
    trace = float(np.trace(eps))
    positive = np.maximum(values, 0.0)
    negative = np.minimum(values, 0.0)
    psi_plus = 0.5 * LAM * max(trace, 0.0) ** 2 + MU * positive.dot(positive)
    psi_minus = 0.5 * LAM * min(trace, 0.0) ** 2 + MU * negative.dot(negative)
    g = KAPPA + (1.0 - KAPPA) * (1.0 - phi) ** 2
    return float(g * psi_plus + psi_minus)


@pytest.fixture(scope="module")
def spectral_env():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    from ticonstit.PFF.ElasticSpectralDamage import ElasticSpectralDamage

    degradation = _AT2Degradation(KAPPA)
    model = ElasticSpectralDamage(K, MU, degradation.degradation, ti_type=ti.f64)
    eps_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    deps_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    phi_field = ti.field(dtype=ti.f64, shape=())
    sigma_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    action_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    tangent_field = ti.Vector.field(81, dtype=ti.f64, shape=())
    energy_field = ti.Vector.field(2, dtype=ti.f64, shape=())

    @ti.kernel
    def evaluate():
        sigma, tangent, psi_plus, psi_minus = model.eval_small_strain(
            eps_field[None], phi_field[None]
        )
        sigma_field[None] = sigma
        tangent_field[None] = tangent
        energy_field[None] = ti.Vector([psi_plus, psi_minus], dt=ti.f64)
        action_field[None] = model.apply_tangent(eps_field[None], phi_field[None], deps_field[None])

    def response(eps: np.ndarray, phi: float, deps: np.ndarray | None = None):
        eps_field[None] = np.asarray(eps, dtype=np.float64)
        deps_field[None] = np.zeros((3, 3)) if deps is None else deps
        phi_field[None] = phi
        evaluate()
        tangent = tangent_field[None].to_numpy().reshape(3, 3, 3, 3)
        return (
            sigma_field[None].to_numpy(),
            tangent,
            action_field[None].to_numpy(),
            energy_field[None].to_numpy(),
        )

    yield response
    gc.collect()
    ti.reset()


@pytest.mark.unit
def test_stress_is_independent_energy_derivative(spectral_env):
    """sigma = d(g psi+ + psi-)/d eps by centered differences away from kinks."""
    rng = np.random.default_rng(1101)
    phi = 0.37
    for _ in range(6):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        values = np.array([-7.0e-4, 2.0e-4, 1.1e-3]) * rng.uniform(0.8, 1.2, 3)
        eps = q @ np.diag(values) @ q.T
        direction = rng.normal(size=(3, 3))
        direction = 0.5 * (direction + direction.T)
        direction /= np.linalg.norm(direction)
        sigma, _, _, _ = spectral_env(eps, phi)
        h = 2.0e-8
        fd = (
            _total_energy_numpy(eps + h * direction, phi)
            - _total_energy_numpy(eps - h * direction, phi)
        ) / (2.0 * h)
        assert fd == pytest.approx(float(np.sum(sigma * direction)), rel=2.0e-7)


@pytest.mark.unit
def test_centered_tangent_action_and_major_symmetry(spectral_env):
    """C:deps matches d sigma along deps, and C_ijkl = C_klij."""
    eps = np.array(
        [[8.0e-4, 1.5e-4, -0.7e-4], [1.5e-4, -4.0e-4, 0.9e-4], [-0.7e-4, 0.9e-4, 2.0e-4]]
    )
    deps = np.array([[0.31, -0.12, 0.07], [-0.12, -0.22, 0.05], [0.07, 0.05, 0.11]])
    deps /= np.linalg.norm(deps)
    _, tangent, action, _ = spectral_env(eps, 0.42, deps)
    h = 1.0e-8
    sigma_plus = spectral_env(eps + h * deps, 0.42)[0]
    sigma_minus = spectral_env(eps - h * deps, 0.42)[0]
    fd = (sigma_plus - sigma_minus) / (2.0 * h)
    np.testing.assert_allclose(action, fd, rtol=3.0e-6, atol=2.0e5)
    np.testing.assert_allclose(tangent, tangent.transpose(2, 3, 0, 1), rtol=2.0e-12)


@pytest.mark.unit
def test_pure_tension_and_compression_limits(spectral_env):
    """Hydrostatic tension is scaled by g(phi); compression stays intact."""
    phi = 0.6
    g = KAPPA + (1.0 - KAPPA) * (1.0 - phi) ** 2
    tension = 4.0e-4 * np.eye(3)
    compression = -4.0e-4 * np.eye(3)
    sigma_t, _, action_t, _ = spectral_env(tension, phi, np.eye(3))
    sigma_c, _, action_c, _ = spectral_env(compression, phi, np.eye(3))
    np.testing.assert_allclose(sigma_t, g * _intact_stress(tension), rtol=2.0e-12)
    np.testing.assert_allclose(action_t, g * _intact_action(np.eye(3)), rtol=2.0e-12)
    np.testing.assert_allclose(sigma_c, _intact_stress(compression), rtol=2.0e-12)
    np.testing.assert_allclose(action_c, _intact_action(np.eye(3)), rtol=2.0e-12)


@pytest.mark.unit
def test_repeated_positive_eigenvalue_uses_analytical_limit(spectral_env):
    """Repeated positive principal strains use the divided-difference limit."""
    eps = np.diag([5.0e-4, 5.0e-4, -2.0e-4])
    deps = np.array([[0.2, 0.4, -0.1], [0.4, -0.3, 0.2], [-0.1, 0.2, 0.1]])
    deps /= np.linalg.norm(deps)
    _, _, action, _ = spectral_env(eps, 0.25, deps)
    h = 2.0e-8
    fd = (spectral_env(eps + h * deps, 0.25)[0] - spectral_env(eps - h * deps, 0.25)[0]) / (2.0 * h)
    np.testing.assert_allclose(action, fd, rtol=4.0e-6, atol=2.0e5)


@pytest.mark.unit
def test_near_zero_but_differentiable_branch_is_consistent(spectral_env):
    """Tangent stays finite and consistent on a smooth branch near zero strain."""
    eps = np.diag([-3.0e-12, 1.0e-12, 4.0e-12])
    deps = np.diag([0.2, -0.1, 0.3])
    _, tangent, action, _ = spectral_env(eps, 0.73, deps)
    h = 1.0e-15
    fd = (spectral_env(eps + h * deps, 0.73)[0] - spectral_env(eps - h * deps, 0.73)[0]) / (2.0 * h)
    assert np.isfinite(tangent).all()
    np.testing.assert_allclose(action, fd, rtol=2.0e-6, atol=2.0e5)


@pytest.mark.unit
def test_phi_endpoints_recover_intact_and_residual_tension(spectral_env):
    """phi=0 is Hooke; phi=1 keeps kappa*sigma+ plus the intact sigma-."""
    eps = np.diag([8.0e-4, -3.0e-4, -1.0e-4])
    sigma0, _, action0, _ = spectral_env(eps, 0.0, np.eye(3))
    np.testing.assert_allclose(sigma0, _intact_stress(eps), rtol=2.0e-12)
    np.testing.assert_allclose(action0, _intact_action(np.eye(3)), rtol=2.0e-12)

    sigma1, _, _, energies = spectral_env(eps, 1.0)
    values, vectors = np.linalg.eigh(eps)
    eps_plus = vectors @ np.diag(np.maximum(values, 0.0)) @ vectors.T
    eps_minus = eps - eps_plus
    trace = float(np.trace(eps))
    sigma_plus = LAM * max(trace, 0.0) * np.eye(3) + 2.0 * MU * eps_plus
    sigma_minus = LAM * min(trace, 0.0) * np.eye(3) + 2.0 * MU * eps_minus
    expected1 = KAPPA * sigma_plus + sigma_minus
    # The kappa-degraded tension entry is a cancellation remainder of terms as large as the
    # biggest entry, so its absolute error is a few ulps of that scale (about 5 on CUDA),
    # not of the entry itself. Anchor the absolute tolerance to the tensor scale.
    atol_scale = 64.0 * np.spacing(np.max(np.abs(expected1)))
    np.testing.assert_allclose(sigma1, expected1, rtol=2.0e-12, atol=atol_scale)
    assert energies[0] > 0.0 and energies[1] > 0.0
