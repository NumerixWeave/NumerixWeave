"""Host incremental energies: the fracture adapter and the reduced global objective.

Value/gradient/HVP against finite differences, weighted self-adjointness and the
fail-closed bindings, on small exact operators with the production API.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ticonstit.CompositeLocalEnergy import LocalCondensedDerivatives
from ticonstit.PFF.ModalAmorDamage import mandel_from_tensor_host
from tifft.domains.composite_incremental_energy import (
    CompositeIncrementalEnergy,
    CompositeIncrementalFractureEnergy,
    ReducedVoxelEnergy,
)


class _LinearAT1Closure:
    def __init__(self, coefficient, *, xi=1.0):
        self.coefficient = np.asarray(coefficient, dtype=np.float64)
        self.profiles = tuple(
            SimpleNamespace(local_coefficient=float(value), xi=float(xi))
            for value in self.coefficient
        )
        self.fractions = np.eye(self.coefficient.size, dtype=np.float64)

    def local_energy_density(self, d):
        d = np.asarray(d)
        return self.coefficient * (self.profiles[0].xi * d + (1.0 - self.profiles[0].xi) * d**2)

    def local_residual(self, d):
        d = np.asarray(d)
        xi = self.profiles[0].xi
        return self.coefficient * (xi + 2.0 * (1.0 - xi) * d)

    def local_jacobian(self, d):
        xi = self.profiles[0].xi
        return np.broadcast_to(2.0 * (1.0 - xi) * self.coefficient, np.shape(d)).copy()


class _ExactMatrixOperator:
    """Small independent weighted-adjoint oracle with the production API."""

    def __init__(self):
        self.dims = (4,)
        self.voxel_volume = 0.25
        self.K_b = np.array((0.3, 0.8, 1.1, 0.6))
        self.closure = _LinearAT1Closure(np.array((0.2, 0.4, 0.3, 0.5)))
        self.D = np.array(
            [
                [-1.0, 1.0, 0.0, 0.0],
                [0.0, -1.0, 1.0, 0.0],
                [0.0, 0.0, -1.0, 1.0],
                [1.0, 0.0, 0.0, -1.0],
            ]
        )

    def gradient(self, d):
        return (self.D @ np.asarray(d))[..., None]

    def gradient_form_action(self, d):
        return self.D.T @ (self.K_b * (self.D @ np.asarray(d)))

    def grad_inner(self, a, b):
        return float(self.voxel_volume * np.sum(np.asarray(a) * np.asarray(b)))

    def fracture_energy(self, d):
        d = np.asarray(d)
        local = self.voxel_volume * np.sum(self.closure.local_energy_density(d))
        g = self.gradient(d)
        return float(local + 0.5 * self.grad_inner(g, self.K_b[..., None] * g))

    def fracture_residual(self, d):
        return self.closure.local_residual(d) + self.gradient_form_action(d)

    def fracture_jacobian_action(self, d, v):
        return self.closure.local_jacobian(d) * v + self.gradient_form_action(v)


@pytest.fixture
def energy():
    return CompositeIncrementalFractureEnergy(_ExactMatrixOperator())


def test_value_gradient_directional_derivative(energy) -> None:
    d = np.array((0.1, 0.4, 0.25, 0.7))
    v = np.array((0.2, -0.1, 0.05, -0.15))
    h = 1.0e-7
    fd = (energy.value(d + h * v) - energy.value(d - h * v)) / (2.0 * h)
    pairing = energy.operator.voxel_volume * np.dot(energy.gradient(d), v)
    assert fd == pytest.approx(pairing, rel=2.0e-9, abs=2.0e-11)


def test_weighted_hessian_is_symmetric_and_at1_has_no_mass_floor(energy) -> None:
    d = np.full(4, 0.3)
    u = np.array((0.2, -0.1, 0.4, -0.3))
    v = np.array((-0.1, 0.3, 0.2, -0.4))
    Hu = energy.hessian_action(d, u)
    Hv = energy.hessian_action(d, v)
    weight = energy.operator.voxel_volume
    assert weight * np.dot(u, Hv) == pytest.approx(weight * np.dot(Hu, v), abs=1e-14)
    np.testing.assert_allclose(energy.hessian_action(d, np.ones(4)), 0.0, atol=0.0)


def test_stable_termwise_change_matches_full_energy_difference(energy) -> None:
    d = np.array((0.23, 0.24, 0.25, 0.26))
    delta = 1.0e-8 * np.array((1.0, -2.0, 3.0, -2.0))
    change = energy.energy_change(d, delta)
    direct = energy.value(d + delta) - energy.value(d)
    assert change.total == pytest.approx(direct, rel=2.0e-8, abs=5.0e-17)
    assert change.local != 0.0


@pytest.mark.parametrize("xi", (1.0, 2.0))
def test_local_change_preserves_one_ulp_with_large_at1_wu_coefficient(xi) -> None:
    operator = _ExactMatrixOperator()
    operator.closure = _LinearAT1Closure(np.full(4, 1.0e8), xi=xi)
    energy = CompositeIncrementalFractureEnergy(operator)
    d = np.full(4, 0.5)
    delta = np.full(4, np.spacing(0.5))

    change = energy.energy_change(d, delta)

    expected = 1.0e8 * delta[0] * (xi + (1.0 - xi) * (2.0 * d[0] + delta[0]))
    assert change.local == pytest.approx(expected, rel=1.0e-15, abs=0.0)
    assert change.gradient_cross == 0.0
    assert change.gradient_quadratic == 0.0


def test_shape_mismatch_is_rejected(energy) -> None:
    with pytest.raises(ValueError, match="must match"):
        energy.energy_change(np.zeros(3), np.zeros(3))


# ---------------------------------------------------------------------------
# Reduced global objective (CompositeIncrementalEnergy)
# ---------------------------------------------------------------------------


class _QuadraticFractureOperator:
    dims = (2,)
    voxel_volume = 0.5

    def __init__(self, stiffness: float = 0.7) -> None:
        self.stiffness = stiffness

    def fracture_energy(self, damage) -> float:
        d = np.asarray(damage)
        return float(0.5 * self.voxel_volume * self.stiffness * np.dot(d, d))

    def fracture_residual(self, damage):
        return self.stiffness * np.asarray(damage)

    def fracture_jacobian_action(self, damage, direction):
        del damage
        return self.stiffness * np.asarray(direction)


def _project(field):
    value = np.asarray(field)
    return value - np.mean(value, axis=0, keepdims=True)


def _assembler(strain_scale=2.5e-3, energy_scale=11.0, macro=None):
    return CompositeIncrementalEnergy(
        CompositeIncrementalFractureEnergy(_QuadraticFractureOperator()),
        voxel_weights=np.full(2, 0.5),
        strain_scale=strain_scale,
        energy_density_scale=energy_scale,
        project_mechanics=_project,
        macro_strain=macro,
    )


def _local_states(strain_hat, damage, *, macro=None):
    macro = np.zeros((3, 3)) if macro is None else np.asarray(macro)
    scale = 2.5e-3
    states = []
    for index in range(2):
        y = np.empty(7)
        y[:6] = mandel_from_tensor_host(macro + scale * strain_hat[index])
        y[6] = damage[index]
        H = np.diag(np.array((8.0, 5.0, 4.0, 3.0, 2.5, 2.0, 1.2)) * (index + 1))
        H[0, 6] = H[6, 0] = 0.35 * (index + 1)
        c = np.array((0.2, -0.1, 0.05, 0.0, 0.0, 0.0, -0.03)) * (index + 1)
        gradient = H @ y + c
        energy = 0.5 * float(y @ H @ y) + float(c @ y)
        derivatives = LocalCondensedDerivatives(
            status="converged",
            branch_signature=f"quadratic:{index}",
            branch_margin=float("inf"),
            factor_valid=True,
            free_local_dimension=0,
            envelope_gradient=gradient,
            global_partial_hessian=H,
            global_local_coupling=np.empty((7, 0)),
            local_hessian=np.empty((0, 0)),
            local_cholesky=None,
            mixed_symmetry_defect=0.0,
            minimum_local_curvature=float(np.min(np.linalg.eigvalsh(H))),
        )
        states.append(ReducedVoxelEnergy(energy, derivatives, y[:6], y[6]))
    return states


def _objective(assembler, strain_hat, damage, *, macro=None):
    return assembler.evaluate(
        strain_hat,
        damage,
        _local_states(strain_hat, damage, macro=macro),
    )


def _pair(evaluation, mechanical, damage):
    return float(
        np.mean(
            np.einsum("...ij,...ij->...", evaluation.gradient_mechanical, mechanical)
            + evaluation.gradient_damage * damage
        )
    )


def test_complete_value_gradient_and_hvp_match_off_equilibrium_finite_differences() -> None:
    assembler = _assembler()
    strain = np.zeros((2, 3, 3))
    strain[0, 0, 0] = 0.3
    strain[1, 0, 0] = -0.3
    damage = np.array((0.2, 0.35))
    ve = np.zeros_like(strain)
    ve[0, 0, 0] = -0.4
    ve[1, 0, 0] = 0.4
    vd = np.array((0.15, -0.12))
    evaluation = _objective(assembler, strain, damage)

    errors = []
    for h in (1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6):
        plus = _objective(assembler, strain + h * ve, damage + h * vd).objective
        minus = _objective(assembler, strain - h * ve, damage - h * vd).objective
        errors.append(abs((plus - minus) / (2.0 * h) - _pair(evaluation, ve, vd)))
    assert min(errors) < 2.0e-11

    linearization = assembler.freeze(strain, damage, _local_states(strain, damage))
    He, Hd = assembler.hessian_action(linearization, ve, vd)
    h = 1.0e-6
    gp = _objective(assembler, strain + h * ve, damage + h * vd)
    gm = _objective(assembler, strain - h * ve, damage - h * vd)
    np.testing.assert_allclose(
        He,
        (gp.gradient_mechanical - gm.gradient_mechanical) / (2.0 * h),
        rtol=2.0e-9,
        atol=2.0e-11,
    )
    np.testing.assert_allclose(
        Hd,
        (gp.gradient_damage - gm.gradient_damage) / (2.0 * h),
        rtol=2.0e-9,
        atol=2.0e-11,
    )


def test_frozen_block_hessian_is_self_adjoint_in_weighted_metric() -> None:
    assembler = _assembler()
    strain = np.zeros((2, 3, 3))
    damage = np.array((0.2, 0.35))
    u_e = np.zeros_like(strain)
    v_e = np.zeros_like(strain)
    u_e[:, 0, 0] = (0.4, -0.4)
    v_e[:, 0, 0] = (-0.25, 0.25)
    u_d = np.array((0.1, -0.2))
    v_d = np.array((-0.3, 0.15))
    linearization = assembler.freeze(strain, damage, _local_states(strain, damage))
    Hu_e, Hu_d = assembler.hessian_action(linearization, u_e, u_d)
    Hv_e, Hv_d = assembler.hessian_action(linearization, v_e, v_d)
    lhs = np.mean(np.einsum("...ij,...ij->...", u_e, Hv_e) + u_d * Hv_d)
    rhs = np.mean(np.einsum("...ij,...ij->...", Hu_e, v_e) + Hu_d * v_d)
    assert lhs == pytest.approx(rhs, abs=2.0e-15)


def _minimized_state(macro_xx: float):
    """Minimize the two-voxel quadratic over e_xx=(a,-a), with fixed damage."""
    macro = np.zeros((3, 3))
    macro[0, 0] = macro_xx
    assembler = _assembler(macro=macro)
    damage = np.array((0.2, 0.35))

    # The derivative of the reduced objective with respect to a is the
    # difference of the two physical stresses.  It is affine here.
    def stress_difference(a):
        strain = np.zeros((2, 3, 3))
        strain[:, 0, 0] = (a, -a)
        states = _local_states(strain, damage, macro=macro)
        return (
            states[0].derivatives.envelope_gradient[0] - states[1].derivatives.envelope_gradient[0]
        )

    f0 = stress_difference(0.0)
    slope = stress_difference(1.0) - f0
    a = -f0 / slope
    strain = np.zeros((2, 3, 3))
    strain[:, 0, 0] = (a, -a)
    return assembler, strain, damage, macro, _objective(assembler, strain, damage, macro=macro)


def test_macro_stress_matches_derivative_of_reminimized_potential() -> None:
    assembler, _strain, _damage, _macro, evaluation = _minimized_state(1.2e-3)
    direction = np.zeros((3, 3))
    direction[0, 0] = 1.0
    analytic = assembler.macro_potential_derivative(evaluation, direction)
    h = 1.0e-7
    plus = _minimized_state(1.2e-3 + h)[-1]
    minus = _minimized_state(1.2e-3 - h)[-1]
    physical_plus = plus.objective * assembler.total_volume * assembler.energy_density_scale
    physical_minus = minus.objective * assembler.total_volume * assembler.energy_density_scale
    assert (physical_plus - physical_minus) / (2.0 * h) == pytest.approx(
        analytic, rel=2.0e-9, abs=2.0e-10
    )


def test_invalid_factor_and_mismatched_quadrature_fail_closed() -> None:
    assembler = _assembler()
    invalid = LocalCondensedDerivatives(
        status="local_condensation_singular",
        branch_signature="bad",
        branch_margin=0.0,
        factor_valid=False,
        free_local_dimension=0,
        envelope_gradient=np.zeros(7),
        global_partial_hessian=np.eye(7),
        global_local_coupling=np.empty((7, 0)),
        local_hessian=np.empty((0, 0)),
        local_cholesky=None,
        mixed_symmetry_defect=0.0,
        minimum_local_curvature=0.0,
    )
    with pytest.raises(ValueError, match="valid frozen local factor"):
        ReducedVoxelEnergy(0.0, invalid, np.zeros(6), 0.0)
    with pytest.raises(ValueError, match="quadrature"):
        CompositeIncrementalEnergy(
            assembler.fracture,
            voxel_weights=np.array((0.4, 0.6)),
            strain_scale=2.5e-3,
            energy_density_scale=11.0,
            project_mechanics=_project,
        )


def test_stale_local_state_binding_is_rejected() -> None:
    assembler = _assembler()
    strain = np.zeros((2, 3, 3))
    damage = np.array((0.2, 0.35))
    states = _local_states(strain, damage)
    changed = strain.copy()
    changed[:, 0, 0] = (0.1, -0.1)
    with pytest.raises(ValueError, match="local strain"):
        assembler.evaluate(changed, damage, states)
    with pytest.raises(ValueError, match="local damage"):
        assembler.evaluate(strain, damage + 0.01, states)
