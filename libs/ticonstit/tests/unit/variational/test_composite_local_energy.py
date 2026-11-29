"""Energy-coordinate laminate: local trust-region minimisation and Schur condensation."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from ticonstit.CohesiveVariational import resolve_variational_interface_params
from ticonstit.CompositeLocalEnergy import (
    LocalEnergyEvaluation,
    LocalEnergyResult,
    LocalLaminateEnergy,
    condense_local_energy,
    minimize_local_energy,
)
from ticonstit.PFF.ModalAmorDamage import tensor_from_mandel_host
from ticonstit.utils.elastic_tensor import isotropic_C4_from_KG
from ticonstit.VariationalBulkEnergy import DegradationParameters, VariationalConstituentEnergy

DEG = DegradationParameters(kappa=1.0e-4, m=2.0, a1=2.0, a2=-0.5, a3=0.0)
INTERFACE = resolve_variational_interface_params(
    {"t0n": 3.0, "t0t": 2.0, "GIc": 0.5, "GIIc": 0.5, "eta": 0.8}
)


def _problem(*, f_y=0.6, f_m=0.4, area=0.7, z_n=0.0, normal=None):
    yarn = VariationalConstituentEnergy(isotropic_C4_from_KG(14.0, 6.0), DEG, split="full_scalar")
    matrix = VariationalConstituentEnergy(isotropic_C4_from_KG(8.0, 3.0), DEG, split="full_scalar")
    return LocalLaminateEnergy(
        yarn,
        matrix,
        f_yarn=f_y,
        f_matrix=f_m,
        area_density=area,
        normal=np.array((0.3, -0.2, 0.9)) if normal is None else normal,
        accepted_interface_damage=z_n,
        interface=INTERFACE,
    )


def test_energy_coordinates_preserve_mean_strain_exactly() -> None:
    problem = _problem()
    E = np.array(((0.01, 0.003, 0.0), (0.003, -0.002, 0.001), (0.0, 0.001, 0.004)))
    q = np.array((0.02, -0.01, 0.005, 0.003, -0.002, 0.001))
    state = problem.evaluate(q, E, 0.2)
    assert state.kinematic_residual < 2.0e-18


def test_local_gradient_and_hessian_are_energy_derivatives() -> None:
    problem = _problem()
    E = np.diag((0.003, -0.001, 0.002))
    q = np.array((0.002, -0.001, 0.0005, 0.0004, -0.0002, 0.0001))
    v = np.array((0.2, -0.1, 0.05, -0.03, 0.04, -0.02))
    state = problem.evaluate(q, E, 0.15)
    h = 1.0e-7
    ep = problem.evaluate(q + h * v, E, 0.15)
    em = problem.evaluate(q - h * v, E, 0.15)
    fd_energy = (ep.energy_density - em.energy_density) / (2.0 * h)
    assert fd_energy == pytest.approx(state.gradient @ v, rel=2.0e-7, abs=2.0e-10)
    np.testing.assert_allclose(
        (ep.gradient - em.gradient) / (2.0 * h),
        state.hessian @ v,
        rtol=3.0e-6,
        atol=3.0e-7,
    )
    assert state.hessian_symmetry_defect < 2.0e-12


def test_trust_region_returns_local_minimum_without_mutating_history() -> None:
    problem = _problem(z_n=0.12)
    E = np.array(((0.006, 0.001, 0.0), (0.001, -0.001, 0.0), (0.0, 0.0, 0.002)))
    result = minimize_local_energy(problem, E, 0.1, gradient_tol=2.0e-9)
    assert result.status == "converged"
    assert result.traction_continuity_norm <= 1.0e-8
    assert result.interface_equilibrium_norm <= 1.0e-8
    assert result.kinematic_residual <= 1.0e-12
    assert result.min_eigenvalue >= -1.0e-10
    assert result.evaluation.interface.z >= 0.12
    assert problem.z_n == pytest.approx(0.12)


def test_pure_phase_and_perfect_bond_dispatch_remove_redundant_coordinates() -> None:
    E = np.diag((0.002, 0.0, 0.0))
    pure = _problem(f_y=1.0, f_m=0.0, area=0.0)
    pure_result = minimize_local_energy(pure, E, 0.1)
    assert pure.dimension == 0
    assert pure_result.status == "pure_yarn"
    perfect = _problem(area=0.0)
    assert perfect.dimension == 3
    perfect_result = minimize_local_energy(perfect, E, 0.1, gradient_tol=1.0e-9)
    assert perfect_result.status == "converged"
    with pytest.raises(ValueError, match="pure constituent"):
        _problem(f_y=1.0, f_m=0.0, area=0.2)
    pure_zero_normal = _problem(
        f_y=1.0,
        f_m=0.0,
        area=0.0,
        normal=np.zeros(3),
    )
    assert pure_zero_normal.dimension == 0


def test_termwise_local_energy_change_resolves_one_ulp_damage_step() -> None:
    problem = _problem(f_y=1.0, f_m=0.0, area=0.0)
    strain = np.diag((1.0e8, 0.0, 0.0))
    base_damage = 0.5
    trial_damage = np.nextafter(base_damage, 1.0)
    base = problem.evaluate(np.empty(0), strain, base_damage)
    trial = problem.evaluate(np.empty(0), strain, trial_damage)

    stable = problem.energy_density_change(
        base,
        trial,
        base_damage=base_damage,
        trial_damage=trial_damage,
    )
    assert stable < 0.0
    assert stable != 0.0
    expected = (
        problem.yarn_law.degradation.difference(base_damage, trial_damage) * base.yarn.psi_plus
    )
    assert stable == pytest.approx(expected, rel=1.0e-15)
    # Direct total subtraction is quantized at this scale and misses the
    # resolved constitutive difference by far more than roundoff in ``stable``.
    assert abs((trial.energy_density - base.energy_density) - stable) > 0.1


def test_small_population_weight_cannot_hide_raw_traction_failure() -> None:
    problem = _problem(f_y=1.0e-12, f_m=1.0 - 1.0e-12, area=0.0)
    E = np.diag((0.05, 0.0, 0.0))
    initial = problem.evaluate(problem.deterministic_seed(), E, 0.0)
    assert initial.gradient.size == 3
    assert np.linalg.norm(initial.gradient) < 1.0e-8
    assert initial.traction_continuity_norm > 0.2
    result = minimize_local_energy(
        problem,
        E,
        0.0,
        gradient_tol=1.0e-8,
        traction_tol=1.0e-8,
        max_iterations=1,
    )
    assert result.status != "converged"
    assert result.traction_continuity_norm > 1.0e-8


def test_raw_physical_gates_cannot_hide_scaled_gradient_failure() -> None:
    problem = _problem(area=1.0e10)
    E = np.array(((0.006, 0.001, 0.0), (0.001, -0.001, 0.0), (0.0, 0.0, 0.002)))
    loose = minimize_local_energy(
        problem,
        E,
        0.1,
        gradient_tol=1.0e-8,
        traction_tol=1.0e-8,
        max_iterations=40,
    )
    assert loose.status == "converged"
    assert loose.scaled_gradient_norm <= 1.0e-8
    strict = minimize_local_energy(
        problem,
        E,
        0.1,
        q0=loose.q,
        gradient_tol=0.0,
        traction_tol=1.0e-8,
        max_iterations=1,
    )
    assert strict.scaled_gradient_norm > 0.0
    assert strict.status != "converged"


class _DoubleWell:
    dimension = 1

    def evaluate(self, q, strain, damage):
        x = float(q[0])
        energy = (x * x - 1.0) ** 2
        gradient = np.array((4.0 * x * (x * x - 1.0),))
        hessian = np.array(((12.0 * x * x - 4.0,),))
        return LocalEnergyEvaluation(
            q=np.array((x,)),
            energy_density=energy,
            gradient=gradient,
            hessian=hessian,
            strain_yarn=np.zeros((3, 3)),
            strain_matrix=np.zeros((3, 3)),
            yarn=None,
            matrix=None,
            interface=None,
            traction_continuity=np.zeros(3),
            interface_equilibrium=np.zeros(3),
            kinematic_residual=0.0,
            hessian_symmetry_defect=0.0,
            branch_signature="double_well",
        )


def test_stationary_saddle_is_not_reported_as_converged() -> None:
    result = minimize_local_energy(
        _DoubleWell(), np.zeros((3, 3)), 0.0, q0=np.zeros(1), gradient_tol=1.0e-10
    )
    assert result.status == "converged"
    assert abs(abs(result.q[0]) - 1.0) < 1.0e-8
    assert result.accepted_trials > 0
    assert result.min_eigenvalue > 0.0


# ---------------------------------------------------------------------------
# Condensation of the settled local problem
# ---------------------------------------------------------------------------
def _result_from_evaluation(problem, evaluation, *, status="converged") -> LocalEnergyResult:
    eigenvalue = (
        float(np.linalg.eigvalsh(0.5 * (evaluation.hessian + evaluation.hessian.T))[0])
        if evaluation.hessian.size
        else float("inf")
    )
    return LocalEnergyResult(
        status=status,
        q=evaluation.q.copy(),
        evaluation=evaluation,
        iterations=0,
        accepted_trials=0,
        rejected_trials=0,
        gradient_norm=float(np.linalg.norm(evaluation.gradient)),
        scaled_gradient_norm=float(np.linalg.norm(evaluation.gradient)),
        traction_continuity_norm=evaluation.traction_continuity_norm,
        interface_equilibrium_norm=evaluation.interface_equilibrium_norm,
        kinematic_residual=evaluation.kinematic_residual,
        min_eigenvalue=eigenvalue,
        trust_radius=0.0,
    )


def test_condensed_hessian_matches_joint_dense_schur_and_is_symmetric() -> None:
    problem = _problem()
    strain = np.array(((0.006, 0.001, 0.0), (0.001, -0.001, 0.0), (0.0, 0.0, 0.002)))
    result = minimize_local_energy(
        problem,
        strain,
        0.1,
        gradient_tol=2.0e-10,
        traction_tol=2.0e-9,
    )
    condensed = condense_local_energy(problem, result)
    assert condensed.status == "valid"
    assert condensed.factor_valid
    assert condensed.mixed_symmetry_defect < 2.0e-11

    direct = condensed.global_partial_hessian - condensed.global_local_coupling @ np.linalg.solve(
        condensed.local_hessian,
        condensed.global_local_coupling.T,
    )
    np.testing.assert_allclose(condensed.dense_reduced_hessian(), direct, rtol=2.0e-13, atol=2e-12)
    np.testing.assert_allclose(direct, direct.T, rtol=0.0, atol=2.0e-11)


def test_condensed_action_matches_reminimized_gradient_difference_once() -> None:
    problem = _problem(z_n=0.08)
    strain = np.array(((0.005, 0.0007, 0.0), (0.0007, -0.0008, 0.0), (0.0, 0.0, 0.0015)))
    damage = 0.12
    base = minimize_local_energy(
        problem,
        strain,
        damage,
        gradient_tol=1.0e-11,
        traction_tol=2.0e-10,
    )
    frozen = condense_local_energy(problem, base)
    assert frozen.status == "valid"
    direction = np.array((0.2, -0.1, 0.05, 0.08, -0.04, 0.03, 0.15))
    direction /= np.linalg.norm(direction)
    h = 2.0e-6
    gradients = []
    for sign in (-1.0, 1.0):
        trial_strain = strain + sign * h * tensor_from_mandel_host(direction[:6])
        trial_damage = damage + sign * h * direction[6]
        trial = minimize_local_energy(
            problem,
            trial_strain,
            trial_damage,
            q0=base.q,
            gradient_tol=1.0e-11,
            traction_tol=2.0e-10,
        )
        gradients.append(condense_local_energy(problem, trial).envelope_gradient)
    finite_difference = (gradients[1] - gradients[0]) / (2.0 * h)
    action = frozen.apply(direction)
    np.testing.assert_allclose(action, finite_difference, rtol=3.0e-5, atol=3.0e-6)

    schur = frozen.global_local_coupling @ np.linalg.solve(
        frozen.local_hessian,
        frozen.global_local_coupling.T @ direction,
    )
    double_counted = action - schur
    assert np.linalg.norm(double_counted - finite_difference) > 20.0 * np.linalg.norm(
        action - finite_difference
    )


def test_frozen_action_never_reenters_local_nonlinear_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    problem = _problem(area=0.0)
    strain = np.diag((0.003, -0.001, 0.002))
    result = minimize_local_energy(problem, strain, 0.1, gradient_tol=1.0e-11)
    frozen = condense_local_energy(problem, result)
    assert frozen.status == "valid"

    def fail_evaluation(*_args, **_kwargs):
        raise AssertionError("frozen condensed HVP re-entered the local solve")

    monkeypatch.setattr(problem, "evaluate", fail_evaluation)
    assert np.all(np.isfinite(frozen.apply(np.arange(1.0, 8.0))))


def test_bound_active_interface_branch_is_valid_but_onset_tie_is_nonsmooth() -> None:
    problem = _problem(z_n=0.2)
    strain = np.diag((1.0e-5, 0.0, 0.0))
    lower = minimize_local_energy(problem, strain, 0.05, gradient_tol=1.0e-11)
    frozen_lower = condense_local_energy(problem, lower)
    assert lower.evaluation.interface.branch_signature == "accepted_lower_bound:opening"
    assert frozen_lower.status == "valid"

    q = np.zeros(6)
    q[3:] = problem.Q @ np.array((INTERFACE.s0n, 0.0, 0.0))
    onset_state = problem.evaluate(q, np.zeros((3, 3)), 0.05)
    onset = _result_from_evaluation(problem, onset_state)
    frozen_onset = condense_local_energy(problem, onset)
    assert onset_state.interface.q == pytest.approx(1.0, abs=2.0e-15)
    # q=1 is not initiation when nonzero accepted history keeps z fixed.
    assert frozen_onset.status == "valid"
    assert onset_state.interface.derivative_kind == "classical"
    assert np.all(np.isfinite(frozen_onset.apply(np.ones(7))))


def test_singular_local_factor_returns_explicit_status() -> None:
    problem = _problem(area=0.0)
    state = problem.evaluate(np.zeros(3), np.diag((0.002, 0.0, 0.0)), 0.1)
    singular_state = replace(state, hessian=np.zeros_like(state.hessian))
    result = _result_from_evaluation(problem, singular_state)
    frozen = condense_local_energy(problem, result)
    assert frozen.status == "local_condensation_singular"
    assert not frozen.factor_valid


@pytest.mark.parametrize("f_yarn", (0.0, 1.0))
def test_pure_condensation_has_empty_coupling_and_exact_uncondensed_action(f_yarn):
    pair = _problem(area=0.0)
    problem = LocalLaminateEnergy(
        pair.yarn_law,
        pair.matrix_law,
        f_yarn=f_yarn,
        f_matrix=1.0 - f_yarn,
        area_density=0.0,
        normal=np.zeros(3),
        accepted_interface_damage=0.0,
        interface=None,
    )
    strain = np.diag((0.004, -0.001, 0.002))
    frozen = condense_local_energy(problem, minimize_local_energy(problem, strain, 0.2))
    assert frozen.status == "valid"
    assert frozen.free_local_dimension == 0
    assert frozen.global_local_coupling.shape == (7, 0)
    assert frozen.local_cholesky is None
    vector = np.arange(1.0, 8.0)
    np.testing.assert_allclose(frozen.apply(vector), frozen.global_partial_hessian @ vector)


def test_degraded_contact_tie_has_explicit_generalized_factor():
    for z_n in (0.0, 0.2):
        problem = _problem(z_n=z_n)
        result = minimize_local_energy(problem, np.zeros((3, 3)), 0.0)
        frozen = condense_local_energy(problem, result)
        assert result.evaluation.interface.branch_signature.startswith(
            "accepted_lower_bound:contact_tie"
        )
        assert frozen.status == "valid"
        if z_n:
            assert result.evaluation.interface.derivative_kind == "generalized_contact"
            assert result.evaluation.interface.contact_side == "opening"
            assert "generalized_contact_opening" in frozen.branch_signature
            assert np.all(np.isfinite(frozen.apply(np.ones(7))))


def test_generalized_tie_rejects_an_indefinite_adjacent_local_factor():
    problem = _problem(z_n=0.2)
    result = minimize_local_energy(problem, np.zeros((3, 3)), 0.0)
    interface = replace(result.evaluation.interface, generalized_tangents=(-1e8 * np.eye(3),))
    invalid = replace(result, evaluation=replace(result.evaluation, interface=interface))
    factor = condense_local_energy(problem, invalid)
    assert factor.status == "local_condensation_singular"
    assert not factor.factor_valid
    with pytest.raises(RuntimeError, match="singular"):
        factor.apply(np.ones(7))
