"""Small-strain anisotropic return map: stress-only path skips the final Hessian; composed tangent matches FD."""

import numpy as np
import pytest
import taichi as ti

from ticonstit.bricks.anisotropic_plasticity import (
    AssociativeAnisotropicPlasticityBlock,
)
from ticonstit.bricks.substepping import SubstepPolicy
from ticonstit.criteria import CRITERION_DEVICE_CONTRACT, Hill48Criterion

_COEFFS = (0.7, 0.45, 0.6, 1.4, 1.2, 1.6)
_SIGMA_N = np.array([7.0, -4.0, 2.0, 3.0, -1.0, 2.5])
_DELTA_EPS = np.array([0.20, -0.10, -0.05, 0.31, -0.23, 0.17])
_PEEQ_N = 0.02
_MAX_ITER = 30
_REL_TOL = 1.0e-10
_ABS_TOL = 1.0e-10


def _isotropic_raw_matrix(K=160.0, mu=80.0):
    lam = K - 2.0 * mu / 3.0
    matrix = np.zeros((6, 6), dtype=float)
    matrix[:3, :3] = lam
    matrix[range(3), range(3)] += 2.0 * mu
    matrix[3:, 3:] = np.eye(3) * 2.0 * mu
    return matrix


class _Elastic:
    def __init__(self):
        self.matrix = _isotropic_raw_matrix()

    def raw_voigt_matrix(self):
        return self.matrix.copy()


@ti.data_oriented
class _LinearHardening:
    def __init__(self, sigma0=90.0, modulus=18.0):
        self.sigma0 = float(sigma0)
        self.modulus = float(modulus)

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        resistance = yield_scale * (self.sigma0 + self.modulus * peeq)
        zero = peeq - peeq
        one = zero + 1.0
        return resistance, one, one, yield_scale * self.modulus, zero, zero

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        return (
            yield_scale * (self.sigma0 + self.modulus * peeq),
            yield_scale * self.modulus,
        )

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return yield_scale * self.modulus

    @ti.func
    def get_dH(self, edot):
        return edot - edot

    @ti.func
    def get_dQ(self, temperature):
        return temperature - temperature


class _StressModel:
    def __init__(self):
        self.elastic = _Elastic()
        self.plastic = _LinearHardening()


@ti.data_oriented
class _RateSensitiveHardening:
    """Smooth test carrier with an explicit nonzero ``drate / d edot``."""

    def __init__(self, sigma0=82.0, modulus=24.0, viscosity=0.35):
        self.sigma0 = float(sigma0)
        self.modulus = float(modulus)
        self.viscosity = float(viscosity)

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        resistance = yield_scale * (self.sigma0 + self.modulus * peeq)
        zero = peeq - peeq
        one = zero + 1.0
        rate = one + self.viscosity * edot
        return (
            resistance,
            rate,
            one,
            yield_scale * self.modulus,
            zero + self.viscosity,
            zero,
        )

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        return (
            yield_scale * (self.sigma0 + self.modulus * peeq),
            yield_scale * self.modulus,
        )

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return yield_scale * self.modulus

    @ti.func
    def get_dH(self, edot):
        return edot - edot + self.viscosity

    @ti.func
    def get_dQ(self, temperature):
        return temperature - temperature


class _RateSensitiveStressModel:
    def __init__(self):
        self.elastic = _Elastic()
        self.plastic = _RateSensitiveHardening()


@ti.data_oriented
class _CountingHill48:
    """Transparent Hill48 wrapper: counters are ``value/grad/Hessian``."""

    name = "hill48"
    pressure_insensitive = True
    homogeneous_degree = 1
    associative = True
    evolving = False
    asymmetric = False
    sigma_ref = 1.0
    device_contract = CRITERION_DEVICE_CONTRACT

    def __init__(self, counters):
        self.inner = Hill48Criterion(_COEFFS, ti.f64)
        self.counters = counters

    def validate_params(self, params):
        return self.inner.validate_params(params)

    def make_param_type(self, ti_type):
        return self.inner.make_param_type(ti_type)

    @property
    def param_row(self):
        return getattr(self.inner, "param_row", None)

    @ti.func
    def value(self, sigma, peeq, params):
        self.counters[0] += 1
        return self.inner.value(sigma, peeq, params)

    @ti.func
    def value_grad(self, sigma, peeq, params):
        self.counters[1] += 1
        return self.inner.value_grad(sigma, peeq, params)

    @ti.func
    def value_grad_hess(self, sigma, peeq, params):
        self.counters[2] += 1
        return self.inner.value_grad_hess(sigma, peeq, params)


@ti.data_oriented
class _EvolvingHill48:
    """Hill48 scaled by accumulated strain, giving an analytic nonzero n_p."""

    name = "hill48"
    pressure_insensitive = True
    homogeneous_degree = 1
    associative = True
    evolving = True
    asymmetric = False
    sigma_ref = 1.0
    device_contract = CRITERION_DEVICE_CONTRACT

    def __init__(self, evolution=0.8):
        self.inner = Hill48Criterion(_COEFFS, ti.f64)
        self.evolution = float(evolution)

    def validate_params(self, params):
        return self.inner.validate_params(params)

    def make_param_type(self, ti_type):
        return self.inner.make_param_type(ti_type)

    @property
    def param_row(self):
        return getattr(self.inner, "param_row", None)

    @ti.func
    def value(self, sigma, peeq, params):
        scale = 1.0 + self.evolution * peeq
        return scale * self.inner.value(sigma, peeq, params)

    @ti.func
    def value_grad(self, sigma, peeq, params):
        base_q, base_normal, _base_q_p = self.inner.value_grad(sigma, peeq, params)
        scale = 1.0 + self.evolution * peeq
        return (
            scale * base_q,
            scale * base_normal,
            self.evolution * base_q,
        )

    @ti.func
    def value_grad_hess(self, sigma, peeq, params):
        base_q, base_normal, base_hessian, _base_q_p, _base_n_p = self.inner.value_grad_hess(
            sigma, peeq, params
        )
        scale = 1.0 + self.evolution * peeq
        return (
            scale * base_q,
            scale * base_normal,
            scale * base_hessian,
            self.evolution * base_q,
            self.evolution * base_normal,
        )


def _measure_work(use_substepping):
    """Criterion call counts and end states of ``update`` and ``update_with_tangent``."""

    counters = ti.field(ti.i32, shape=3)
    sigma_in = ti.Vector.field(6, ti.f64, shape=())
    deps_in = ti.Vector.field(6, ti.f64, shape=())
    plain_state = ti.field(ti.f64, shape=10)
    tangent_state = ti.field(ti.f64, shape=10)
    plain_stress = ti.Vector.field(6, ti.f64, shape=())
    tangent_stress = ti.Vector.field(6, ti.f64, shape=())
    tangent_out = ti.Matrix.field(6, 6, ti.f64, shape=())
    policy = SubstepPolicy(max_substeps=4, cut_factor=2) if use_substepping else None
    block = AssociativeAnisotropicPlasticityBlock(
        _StressModel(),
        _CountingHill48(counters),
        ti_type=ti.f64,
        max_iter=_MAX_ITER,
        rel_tol=_REL_TOL,
        abs_tol=_ABS_TOL,
        substep_policy=policy,
    )
    sigma_in[None] = _SIGMA_N
    deps_in[None] = _DELTA_EPS

    @ti.kernel
    def drive_plain():
        result = block.update(sigma_in[None], deps_in[None], _PEEQ_N, 1.0, 300.0, 1.0, 0.0)
        plain_stress[None] = result[0]
        for index in ti.static(range(1, 10)):
            plain_state[index] = ti.cast(result[index], ti.f64)

    @ti.kernel
    def drive_tangent():
        result = block.update_with_tangent(
            sigma_in[None], deps_in[None], _PEEQ_N, 1.0, 300.0, 1.0, 0.0
        )
        tangent_stress[None] = result[0]
        for index in ti.static(range(1, 10)):
            tangent_state[index] = ti.cast(result[index], ti.f64)
        tangent_out[None] = result[10]

    counters.fill(0)
    drive_plain()
    plain_counts = tuple(int(value) for value in counters.to_numpy())
    counters.fill(0)
    drive_tangent()
    tangent_counts = tuple(int(value) for value in counters.to_numpy())

    return {
        "plain_counts": plain_counts,
        "tangent_counts": tangent_counts,
        "plain_state": np.concatenate((plain_stress[None].to_numpy(), plain_state.to_numpy()[1:])),
        "tangent_state": np.concatenate(
            (tangent_stress[None].to_numpy(), tangent_state.to_numpy()[1:])
        ),
        "tangent": tangent_out[None].to_numpy(),
    }


@pytest.mark.parametrize("use_substepping", [False, True], ids=["direct", "substep"])
def test_stress_only_avoids_final_hessian_and_preserves_trajectory(use_substepping):
    measurement = _measure_work(use_substepping)
    plain_value, plain_grad, plain_hess = measurement["plain_counts"]
    tangent_value, tangent_grad, tangent_hess = measurement["tangent_counts"]

    # The tangent entry reuses the converged return: same value/gradient work and
    # exactly one extra Hessian (a re-run return map would roughly double it).
    assert tangent_value == plain_value
    assert tangent_grad == plain_grad
    assert plain_hess >= 1
    assert tangent_hess == plain_hess + 1

    plain_state = measurement["plain_state"]
    tangent_state = measurement["tangent_state"]
    eps = np.finfo(np.float64).eps
    np.testing.assert_allclose(plain_state[:-3], tangent_state[:-3], rtol=8.0 * eps, atol=8.0 * eps)
    np.testing.assert_array_equal(plain_state[-3:], tangent_state[-3:])
    assert plain_state[-1] == 1.0
    assert 1 <= plain_state[-3] <= _MAX_ITER
    assert 1 <= plain_state[-2] <= 4
    assert np.all(np.isfinite(measurement["tangent"]))


def test_composed_tangent_covers_evolving_normal_and_rate_history_columns():
    """Substepped tangent with nonzero n_p and drate/dt matches a central FD of the update."""

    block = AssociativeAnisotropicPlasticityBlock(
        _RateSensitiveStressModel(),
        _EvolvingHill48(),
        ti_type=ti.f64,
        max_iter=3,
        rel_tol=1.0e-9,
        abs_tol=1.0e-10,
        substep_policy=SubstepPolicy(max_substeps=32, cut_factor=2),
    )
    sigma_in = ti.Vector.field(6, ti.f64, shape=())
    deps_in = ti.Vector.field(6, ti.f64, shape=())
    stress_out = ti.Vector.field(6, ti.f64, shape=())
    tangent_out = ti.Matrix.field(6, 6, ti.f64, shape=())
    diagnostics = ti.field(ti.f64, shape=7)

    @ti.kernel
    def drive(peeq_n: ti.f64, dt: ti.f64):
        result = block.update_with_tangent(
            sigma_in[None], deps_in[None], peeq_n, dt, 300.0, 1.0, 0.0
        )
        stress_out[None] = result[0]
        tangent_out[None] = result[10]
        diagnostics[0] = result[1]
        diagnostics[1] = result[2]
        diagnostics[2] = result[5]
        diagnostics[3] = ti.cast(result[8], ti.f64)
        diagnostics[4] = 1.0 if result[9] else 0.0
        _q, _normal, _hessian, _q_p, n_p = block.criterion.value_grad_hess(
            result[0], result[1], block.criterion_params[None]
        )
        _R, _rate, _thermal, _dR, drate, _dthermal = block.hardening.eval_components(
            result[1], result[2], 300.0, 1.0
        )
        diagnostics[5] = ti.max(ti.abs(n_p[3]), ti.max(ti.abs(n_p[4]), ti.abs(n_p[5])))
        diagnostics[6] = drate

    sigma_n = np.array([8.0, -3.0, 1.0, 2.0, -1.0, 4.0])
    delta_eps = np.array([0.42, -0.16, -0.08, 0.13, -0.09, 0.11])
    peeq_n = 0.03
    dt = 0.35

    def run(increment):
        sigma_in[None] = sigma_n
        deps_in[None] = increment
        drive(peeq_n, dt)
        return (
            stress_out[None].to_numpy(),
            tangent_out[None].to_numpy(),
            diagnostics.to_numpy(),
        )

    stress, tangent, base_diagnostics = run(delta_eps)
    assert base_diagnostics[4] == 1.0
    assert base_diagnostics[3] > 1.0
    assert base_diagnostics[5] > 1.0e-3
    assert base_diagnostics[6] > 1.0e-3

    step = 1.0e-5
    finite_difference = np.empty((6, 6))
    for column in range(6):
        perturbation = np.zeros(6)
        perturbation[column] = step
        plus_stress, _plus_tangent, plus_diagnostics = run(delta_eps + perturbation)
        minus_stress, _minus_tangent, minus_diagnostics = run(delta_eps - perturbation)
        assert plus_diagnostics[4] == 1.0
        assert minus_diagnostics[4] == 1.0
        assert plus_diagnostics[3] == base_diagnostics[3]
        assert minus_diagnostics[3] == base_diagnostics[3]
        finite_difference[:, column] = (plus_stress - minus_stress) / (2.0 * step)

    error = np.linalg.norm(tangent - finite_difference, ord=np.inf)
    assert np.all(np.isfinite(stress))
    assert np.all(np.isfinite(tangent))
    assert error < 5.0e-4
