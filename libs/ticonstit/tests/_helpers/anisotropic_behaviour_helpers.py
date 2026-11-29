"""End-to-end parity certification for the J2 and Hill behaviours.

The same material constants and raw tensorial Voigt vectors drive the optimized
J2 facade, the generic associative block, and the legacy Hill seam.
Expected relationships are cross-implementation or closed contract checks; no
production return-map equation is copied into this module.
"""

import numpy as np
import taichi as ti
from scipy.optimize import root

from ticonstit.bricks.anisotropic_plasticity import (
    AssociativeAnisotropicPlasticityBlock,
)
from ticonstit.bricks.j2_behaviour import J2RadialReturnBehaviour
from ticonstit.criteria import J2Criterion

_MU = 80.0
_LAME = 120.0
_C_RAW = np.full((6, 6), 0.0, dtype=np.float64)
_C_RAW[:3, :3] = _LAME
_C_RAW[range(3), range(3)] += 2.0 * _MU
_C_RAW[3:, 3:] = np.eye(3) * 2.0 * _MU
_J2_HILL = (0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
_ANISO_HILL = (0.7, 0.45, 0.6, 1.4, 1.2, 1.6)


class _Elastic:
    mu = _MU
    Lame = _LAME

    def raw_voigt_matrix(self):
        return _C_RAW.copy()


@ti.data_oriented
class _LinearHardening:
    def __init__(self, sigma0: float = 120.0, modulus: float = 0.0):
        self.sigma0 = float(sigma0)
        self.modulus = float(modulus)

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        value = yield_scale * (self.sigma0 + self.modulus * peeq)
        slope = yield_scale * self.modulus
        zero = peeq - peeq
        one = zero + 1.0
        return value, one, one, slope, zero, zero

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        return (
            yield_scale * (self.sigma0 + self.modulus * peeq),
            yield_scale * self.modulus,
        )

    @ti.func
    def get_R(self, peeq, yield_scale=1.0):
        return yield_scale * (self.sigma0 + self.modulus * peeq)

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
    def __init__(self, hardening):
        self.elastic = _Elastic()
        self.plastic = hardening


class _FactoryContext:
    ti_type = ti.f64


def _make_j2_pair(modulus: float):
    hardening = _LinearHardening(modulus=modulus)
    optimized = J2RadialReturnBehaviour(
        hardening,
        criterion={"model": "j2"},
        tol=1.0e-12,
        max_substeps=1,
    )
    generic = AssociativeAnisotropicPlasticityBlock(
        _StressModel(hardening),
        J2Criterion(),
        rel_tol=1.0e-12,
        abs_tol=1.0e-12,
    )
    return optimized, generic


@ti.kernel
def _drive_j2_pair(
    optimized: ti.template(),
    generic: ti.template(),
    sigma_n: ti.types.ndarray(dtype=ti.f64, ndim=1),
    delta_eps: ti.types.ndarray(dtype=ti.f64, ndim=1),
    peeq_n: ti.f64,
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    tangents: ti.types.ndarray(dtype=ti.f64, ndim=3),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=2),
):
    sigma = ti.Vector([sigma_n[i] for i in ti.static(range(6))])
    deps = ti.Vector([delta_eps[i] for i in ti.static(range(6))])
    C = ti.Matrix([[_C_RAW[i, j] for j in range(6)] for i in range(6)])
    opt_dl, opt_stress, opt_peeq, opt_tangent, opt_ok = optimized.update_with_tangent(
        sigma, deps, peeq_n, 1.0, 300.0, 1.0, C, _MU
    )
    (
        gen_stress,
        gen_peeq,
        _edot,
        _q,
        _j2_vm,
        gen_dl,
        _work,
        _iterations,
        _substeps,
        gen_ok,
        gen_tangent,
    ) = generic.update_with_tangent(sigma, deps, peeq_n, 1.0, 300.0, 1.0, 0.0)
    for i in ti.static(range(6)):
        stresses[0, i] = opt_stress[i]
        stresses[1, i] = gen_stress[i]
        for j in ti.static(range(6)):
            tangents[0, i, j] = opt_tangent[i, j]
            tangents[1, i, j] = gen_tangent[i, j]
    scalars[0, 0] = opt_dl
    scalars[0, 1] = opt_peeq
    scalars[0, 2] = 1.0 if opt_ok else 0.0
    scalars[1, 0] = gen_dl
    scalars[1, 1] = gen_peeq
    scalars[1, 2] = 1.0 if gen_ok else 0.0


def _run_j2_pair(optimized, generic, sigma_n, delta_eps, *, peeq=0.0):
    stresses = np.empty((2, 6), dtype=np.float64)
    tangents = np.empty((2, 6, 6), dtype=np.float64)
    scalars = np.empty((2, 3), dtype=np.float64)
    _drive_j2_pair(
        optimized,
        generic,
        np.asarray(sigma_n, dtype=np.float64),
        np.asarray(delta_eps, dtype=np.float64),
        peeq,
        stresses,
        tangents,
        scalars,
    )
    return stresses, tangents, scalars


def _independent_hill_return(
    delta_eps,
    coeffs,
    *,
    sigma0=120.0,
    modulus=35.0,
    peeq_n=0.13,
):
    """Solve the seven-variable Hill system without production criteria/bricks."""

    F, G, H, L, M, N = coeffs
    trial = _C_RAW @ np.asarray(delta_eps, dtype=np.float64)

    def metric_action(stress):
        action = np.empty(6, dtype=np.float64)
        action[0] = G * (stress[0] - stress[2]) + H * (stress[0] - stress[1])
        action[1] = F * (stress[1] - stress[2]) + H * (stress[1] - stress[0])
        action[2] = G * (stress[2] - stress[0]) + F * (stress[2] - stress[1])
        action[3] = N * stress[3]
        action[4] = M * stress[4]
        action[5] = L * stress[5]
        return action

    def residual(unknown):
        stress = unknown[:6]
        dlam = unknown[6]
        action = metric_action(stress)
        q_squared = stress[:3] @ action[:3] + 2.0 * (stress[3:] @ action[3:])
        q = np.sqrt(q_squared)
        tensor_normal = action / q
        stress_residual = stress - trial + dlam * (_C_RAW @ tensor_normal)
        yield_residual = q - (sigma0 + modulus * (peeq_n + dlam))
        return np.append(stress_residual, yield_residual)

    solution = root(residual, np.append(trial, 0.0), tol=1.0e-12)
    assert solution.success, solution.message
    residual_inf = np.linalg.norm(residual(solution.x), ord=np.inf)
    assert residual_inf < 1.0e-10
    return solution.x[:6], solution.x[6], residual_inf


def _independent_hill_tangent(delta_eps, coeffs, *, step=2.0e-6):
    tangent = np.empty((6, 6), dtype=np.float64)
    for column in range(6):
        perturbation = np.zeros(6)
        perturbation[column] = step
        plus, _plus_dl, _plus_residual = _independent_hill_return(delta_eps + perturbation, coeffs)
        minus, _minus_dl, _minus_residual = _independent_hill_return(
            delta_eps - perturbation, coeffs
        )
        tangent[:, column] = (plus - minus) / (2.0 * step)
    return tangent


@ti.kernel
def _drive_legacy_and_generic(
    legacy: ti.template(),
    generic: ti.template(),
    eps: ti.types.ndarray(dtype=ti.f64, ndim=1),
    peeq_n: ti.f64,
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    tangents: ti.types.ndarray(dtype=ti.f64, ndim=3),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=2),
):
    deps = ti.Vector([eps[i] for i in ti.static(range(6))])
    zero = deps - deps
    legacy_stress, legacy_peeq, legacy_dl, plastic, legacy_ok = legacy.stress_update(deps, peeq_n)
    # Consistent tangent consumes the converged trajectory (no second solve) and
    # returns an explicit (tangent, tangent_ok) pair; see R-6/F4.
    legacy_tangent, _legacy_tangent_ok = legacy.consistent_tangent(
        legacy_stress, legacy_peeq, legacy_dl, plastic, legacy_ok
    )
    (
        generic_stress,
        generic_peeq,
        _edot,
        _q,
        _j2,
        generic_dl,
        _work,
        _iterations,
        _substeps,
        generic_ok,
        generic_tangent,
    ) = generic.update_with_tangent(zero, deps, peeq_n, 1.0, 0.0, 1.0, 0.0)
    for i in ti.static(range(6)):
        stresses[0, i] = legacy_stress[i]
        stresses[1, i] = generic_stress[i]
        for j in ti.static(range(6)):
            tangents[0, i, j] = legacy_tangent[i, j]
            tangents[1, i, j] = generic_tangent[i, j]
    scalars[0, 0] = legacy_dl
    scalars[0, 1] = legacy_peeq
    scalars[0, 2] = 1.0 if legacy_ok == 1 else 0.0
    scalars[1, 0] = generic_dl
    scalars[1, 1] = generic_peeq
    scalars[1, 2] = 1.0 if generic_ok else 0.0


@ti.kernel
def _drive_failure_contracts(
    generic: ti.template(),
    legacy: ti.template(),
    deps_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    tangents: ti.types.ndarray(dtype=ti.f64, ndim=3),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=2),
):
    deps = ti.Vector([deps_in[i] for i in ti.static(range(6))])
    # Matched last-converged origin: the legacy total-trial-strain seam always
    # starts from zero stress, so the generic path is driven from the SAME
    # origin to certify byte-identical failure stress (not tolerated divergence).
    sigma = deps - deps
    (
        gen_stress,
        gen_peeq,
        _edot,
        _q,
        _j2,
        gen_dl,
        _work,
        _iterations,
        _substeps,
        gen_ok,
        gen_tangent,
    ) = generic.update_with_tangent(sigma, deps, 0.23, 1.0, 300.0, 1.0, 0.0)
    gen_elastic = generic.elastic_trial(sigma, deps)
    legacy_stress, legacy_peeq, legacy_dl, legacy_plastic, legacy_ok = legacy.stress_update(
        deps, 0.23, 1.0, 0, 1.0e-12
    )
    legacy_elastic = legacy.elastic_trial(deps)
    for i in ti.static(range(6)):
        stresses[0, i] = gen_stress[i]
        stresses[1, i] = legacy_stress[i]
        stresses[2, i] = gen_elastic[i]
        stresses[3, i] = legacy_elastic[i]
        for j in ti.static(range(6)):
            tangents[0, i, j] = gen_tangent[i, j]
    scalars[0, 0] = gen_peeq
    scalars[0, 1] = gen_dl
    scalars[0, 2] = 1.0 if gen_ok else 0.0
    scalars[1, 0] = legacy_peeq
    scalars[1, 1] = legacy_dl
    scalars[1, 2] = ti.cast(legacy_plastic, ti.f64)
    scalars[1, 3] = ti.cast(legacy_ok, ti.f64)
