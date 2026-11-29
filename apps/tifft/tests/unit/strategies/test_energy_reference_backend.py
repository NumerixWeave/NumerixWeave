"""``CompositeEnergyReferenceBackend``: real local/global assembly through the transactional
evaluator -- frozen factors, frozen HVP, certification, and local-settlement charging.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from ticonstit.CohesiveVariational import resolve_variational_interface_params
from ticonstit.CompositeLocalEnergy import LocalLaminateEnergy
from ticonstit.utils.elastic_tensor import isotropic_C4_from_KG
from ticonstit.VariationalBulkEnergy import (
    DegradationParameters,
    VariationalConstituentEnergy,
)
from tifft.domains.composite_incremental_energy import (
    CompositeIncrementalEnergy,
    CompositeIncrementalFractureEnergy,
)
from tifft.Sim_managers.strategies import energy_reference_backend as reference_backend_module
from tifft.Sim_managers.strategies.energy_certificates import (
    EnergyAcceptanceTolerances,
    validate_physical_commit,
)
from tifft.Sim_managers.strategies.energy_minimization import (
    LocalSettlement,
    LocalSettlementError,
    TransactionalEnergyEvaluator,
)
from tifft.Sim_managers.strategies.energy_plbfgs import solve_transactional_energy_plbfgs
from tifft.Sim_managers.strategies.energy_reference_backend import (
    CompositeEnergyReferenceBackend,
)
from tifft.Sim_managers.strategies.incremental_energy import (
    AcceptedAnchor,
    EnergyCandidate,
    EnergyToken,
)
from tisolvers.utils import EnergyBlockNorms, EnergyBlockVector, EnergyVectorSpace


class _QuadraticFractureOperator:
    dims = (2,)
    voxel_volume = 0.5
    K_b = np.zeros(2)
    closure = SimpleNamespace(
        profiles=(SimpleNamespace(xi=1.0, local_coefficient=0.0),),
        fractions=np.ones((2, 1)),
    )

    def fracture_energy(self, damage) -> float:
        del damage
        return 0.0

    def fracture_residual(self, damage):
        return np.zeros_like(damage)

    def fracture_jacobian_action(self, damage, direction):
        del damage
        return np.zeros_like(direction)

    def gradient(self, damage):
        return np.zeros((*np.asarray(damage).shape, 3))

    def grad_inner(self, left, right) -> float:
        return float(self.voxel_volume * np.sum(np.asarray(left) * np.asarray(right)))


def _space() -> EnergyVectorSpace:
    return EnergyVectorSpace(
        layout_id="reference-v1-two-voxel",
        metric_id="volume-weighted-frobenius-rms-v1",
        voxel_weights_id="uniform-half",
        tensor_convention="symmetric_tensor_3x3",
        strain_scale=1.0e-3,
        energy_density_scale=10.0,
    )


class _Block(EnergyBlockVector):
    def __init__(self, mechanical=None, damage=None) -> None:
        self.mechanical = (
            np.zeros((2, 3, 3), dtype=np.float64)
            if mechanical is None
            else np.array(mechanical, dtype=np.float64, copy=True)
        )
        self.damage = (
            np.zeros(2, dtype=np.float64)
            if damage is None
            else np.array(damage, dtype=np.float64, copy=True)
        )
        self.space = _space()

    def copy_from(self, other: EnergyBlockVector) -> None:
        self.require_compatible(other)
        self.mechanical[...] = other.mechanical
        self.damage[...] = other.damage

    def zero(self) -> None:
        self.mechanical.fill(0.0)
        self.damage.fill(0.0)

    def axpy(self, alpha: float, other: EnergyBlockVector) -> None:
        self.require_compatible(other)
        self.mechanical += alpha * other.mechanical
        self.damage += alpha * other.damage

    def scale(self, alpha: float) -> None:
        self.mechanical *= alpha
        self.damage *= alpha

    def dot(self, other: EnergyBlockVector) -> float:
        self.require_compatible(other)
        pointwise = (
            np.einsum("...ij,...ij->...", self.mechanical, other.mechanical)
            + self.damage * other.damage
        )
        return float(np.mean(pointwise))

    def rms_norm(self) -> float:
        return self.dot(self) ** 0.5

    def block_max_norms(self) -> EnergyBlockNorms:
        return EnergyBlockNorms(
            float(np.max(np.abs(self.mechanical))),
            float(np.max(np.abs(self.damage))),
        )

    def all_finite(self) -> bool:
        return bool(np.all(np.isfinite(self.mechanical)) and np.all(np.isfinite(self.damage)))

    def project_mechanics(self) -> None:
        self.mechanical -= np.mean(self.mechanical, axis=0, keepdims=True)

    def project_damage(self, lower, upper) -> None:
        np.clip(self.damage, lower, upper, out=self.damage)

    def apply_damage_mask(self, mask) -> None:
        self.damage *= mask


def _local_problem() -> LocalLaminateEnergy:
    degradation = DegradationParameters(
        kappa=1.0e-4,
        m=2.0,
        a1=2.0,
        a2=-0.5,
        a3=0.0,
    )
    yarn = VariationalConstituentEnergy(
        isotropic_C4_from_KG(14.0, 6.0), degradation, split="full_scalar"
    )
    matrix = VariationalConstituentEnergy(
        isotropic_C4_from_KG(8.0, 3.0), degradation, split="full_scalar"
    )
    interface = resolve_variational_interface_params(
        {"t0n": 3.0, "t0t": 2.0, "GIc": 0.5, "GIIc": 0.5, "eta": 0.8}
    )
    return LocalLaminateEnergy(
        yarn,
        matrix,
        f_yarn=0.6,
        f_matrix=0.4,
        area_density=0.2,
        normal=np.array((1.0, 0.0, 0.0)),
        accepted_interface_damage=0.0,
        interface=interface,
    )


def _project(field):
    return np.asarray(field) - np.mean(field, axis=0, keepdims=True)


def test_real_v1_backend_binds_candidate_repeats_and_reuses_frozen_factors() -> None:
    fracture = CompositeIncrementalFractureEnergy(_QuadraticFractureOperator())
    global_energy = CompositeIncrementalEnergy(
        fracture,
        voxel_weights=np.full(2, 0.5),
        strain_scale=_space().strain_scale,
        energy_density_scale=_space().energy_density_scale,
        project_mechanics=_project,
    )
    accepted_mechanical = np.zeros((2, 3, 3))
    accepted_mechanical[:, 0, 0] = (1.0e-4, -1.0e-4)
    tolerances = EnergyAcceptanceTolerances(
        mechanical_rms=1.0e-9,
        damage_max=1.0e-9,
        damage_rms=1.0e-9,
        local_kkt=1.0e-9,
        traction=1.0e-9,
        kinematic=1.0e-12,
        bound=0.0,
        compatibility=1.0e-12,
        repeat_objective=1.0e-12,
        repeat_gradient_rms=1.0e-10,
        movement_rms=1.0e-12,
    )
    backend = CompositeEnergyReferenceBackend(
        global_energy,
        (_local_problem(), _local_problem()),
        accepted_mechanical=accepted_mechanical,
        accepted_damage=np.zeros(2),
        lower_bound=np.zeros(2),
        upper_bound=np.ones(2),
        model_id="V1",
        store_namespace="reference-store",
        accepted_anchor_id="accepted-0",
        accepted_history_generation=0,
        vector_space=_space(),
        tolerances=tolerances,
        damage_scale=1.0,
    )
    evaluator = TransactionalEnergyEvaluator(
        backend,
        model_id="V1",
        store_namespace="reference-store",
        vector_space=_space(),
        local_tolerance=1.0e-10,
    )
    anchor = AcceptedAnchor(
        identity="accepted-0",
        model_id="V1",
        vector_space=_space(),
        store_namespace="reference-store",
        parent_identity="initial",
        history_generation=0,
        histories={},
    )
    token = EnergyToken(
        attempt=1,
        generation=1,
        model_id="V1",
        anchor_id=anchor.identity,
        store_namespace="reference-store",
        anchor_history_generation=0,
        vector_space=_space(),
    )
    candidate = EnergyCandidate(token, _Block())
    seed = tuple(problem.deterministic_seed() for problem in backend.local_problems)

    evaluation = evaluator.evaluate(candidate, anchor=anchor, seed=seed)
    assert evaluation.local_valid
    assert evaluation.gradient is not None
    gradient = _Block()
    evaluator.copy_gradient(gradient, evaluation)
    np.testing.assert_allclose(gradient.mechanical, 0.0, atol=1.0e-14)
    np.testing.assert_allclose(gradient.damage, 0.0, atol=1.0e-14)

    local_calls = backend.local_solve_calls
    linearization = evaluator.freeze_hessian(evaluation)
    direction = _Block()
    direction.mechanical[:, 0, 0] = (0.2, -0.2)
    direction.damage[:] = (0.1, -0.05)
    action = _Block()
    evaluator.apply_hessian(action, direction, token=linearization)
    assert backend.local_solve_calls == local_calls
    assert action.all_finite()

    certificate = evaluator.certify(evaluation)
    assert certificate.passed, certificate.diagnostics
    assert certificate.status == "accepted"
    assert backend.local_solve_calls == local_calls + 1
    np.testing.assert_array_equal(backend.mechanical, accepted_mechanical)
    np.testing.assert_array_equal(backend.damage, 0.0)

    trial_fields = _Block()
    trial_fields.mechanical[:, 0, 0] = (1.0e-5, -1.0e-5)
    trial_fields.damage[:] = 1.0e-6
    trial_token = replace(token, generation=2)
    trial = evaluator.evaluate(EnergyCandidate(trial_token, trial_fields), anchor=anchor, seed=seed)
    stable_change = evaluator.energy_change(evaluation, trial)
    assert stable_change == pytest.approx(trial.objective - evaluation.objective, rel=1.0e-9)

    with pytest.raises(ValueError, match="foreign accepted anchor"):
        backend.restore_anchor(replace(anchor, identity="accepted-1"))
    with pytest.raises(ValueError, match="foreign accepted anchor"):
        backend.restore_anchor(replace(anchor, history_generation=1))


def test_real_backend_propagates_invalid_condensation_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fracture = CompositeIncrementalFractureEnergy(_QuadraticFractureOperator())
    global_energy = CompositeIncrementalEnergy(
        fracture,
        voxel_weights=np.full(2, 0.5),
        strain_scale=_space().strain_scale,
        energy_density_scale=_space().energy_density_scale,
        project_mechanics=_project,
    )
    tolerances = EnergyAcceptanceTolerances(*(1.0e-8 for _ in range(11)))
    backend = CompositeEnergyReferenceBackend(
        global_energy,
        (_local_problem(), _local_problem()),
        accepted_mechanical=np.zeros((2, 3, 3)),
        accepted_damage=np.zeros(2),
        lower_bound=np.zeros(2),
        upper_bound=np.ones(2),
        model_id="V1",
        store_namespace="invalid-store",
        accepted_anchor_id="accepted-invalid",
        accepted_history_generation=0,
        vector_space=_space(),
        tolerances=tolerances,
        damage_scale=1.0,
    )
    evaluator = TransactionalEnergyEvaluator(
        backend,
        model_id="V1",
        store_namespace="invalid-store",
        vector_space=_space(),
    )
    anchor = AcceptedAnchor(
        identity="accepted-invalid",
        model_id="V1",
        vector_space=_space(),
        store_namespace="invalid-store",
        parent_identity="initial",
        history_generation=0,
        histories={},
    )
    token = EnergyToken(
        attempt=1,
        generation=1,
        model_id="V1",
        anchor_id=anchor.identity,
        store_namespace="invalid-store",
        anchor_history_generation=0,
        vector_space=_space(),
    )
    original = reference_backend_module.condense_local_energy

    def nonsmooth(problem, result):
        return replace(
            original(problem, result),
            status="local_reduced_nonsmooth",
            factor_valid=False,
        )

    monkeypatch.setattr(reference_backend_module, "condense_local_energy", nonsmooth)
    seed = tuple(problem.deterministic_seed() for problem in backend.local_problems)
    with pytest.raises(LocalSettlementError) as error:
        evaluator.evaluate(EnergyCandidate(token, _Block()), anchor=anchor, seed=seed)
    assert error.value.status == "local_reduced_nonsmooth"


def test_real_backend_repeat_failure_returns_exact_status_and_rolls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fracture = CompositeIncrementalFractureEnergy(_QuadraticFractureOperator())
    global_energy = CompositeIncrementalEnergy(
        fracture,
        voxel_weights=np.full(2, 0.5),
        strain_scale=_space().strain_scale,
        energy_density_scale=_space().energy_density_scale,
        project_mechanics=_project,
    )
    backend = CompositeEnergyReferenceBackend(
        global_energy,
        (_local_problem(), _local_problem()),
        accepted_mechanical=np.zeros((2, 3, 3)),
        accepted_damage=np.zeros(2),
        lower_bound=np.zeros(2),
        upper_bound=np.ones(2),
        model_id="V1",
        store_namespace="repeat-invalid-store",
        accepted_anchor_id="accepted-repeat-invalid",
        accepted_history_generation=0,
        vector_space=_space(),
        tolerances=EnergyAcceptanceTolerances(*(1.0e-8 for _ in range(11))),
        damage_scale=1.0,
    )
    evaluator = TransactionalEnergyEvaluator(
        backend,
        model_id="V1",
        store_namespace="repeat-invalid-store",
        vector_space=_space(),
    )
    anchor = AcceptedAnchor(
        identity="accepted-repeat-invalid",
        model_id="V1",
        vector_space=_space(),
        store_namespace="repeat-invalid-store",
        parent_identity="initial",
        history_generation=0,
        histories={},
    )
    token = EnergyToken(
        attempt=1,
        generation=1,
        model_id="V1",
        anchor_id=anchor.identity,
        store_namespace="repeat-invalid-store",
        anchor_history_generation=0,
        vector_space=_space(),
    )
    seed = tuple(problem.deterministic_seed() for problem in backend.local_problems)
    evaluation = evaluator.evaluate(EnergyCandidate(token, _Block()), anchor=anchor, seed=seed)
    accepted_mechanical = backend.accepted_mechanical.copy()
    accepted_damage = backend.accepted_damage.copy()
    original = reference_backend_module.condense_local_energy

    def nonsmooth(problem, result):
        return replace(
            original(problem, result),
            status="local_reduced_nonsmooth",
            factor_valid=False,
        )

    monkeypatch.setattr(reference_backend_module, "condense_local_energy", nonsmooth)
    certificate = evaluator.certify(evaluation)

    assert not certificate.passed
    assert certificate.status == "local_reduced_nonsmooth"
    assert certificate.diagnostics["repeat_local_valid"] == 0.0
    np.testing.assert_array_equal(backend.mechanical, accepted_mechanical)
    np.testing.assert_array_equal(backend.damage, accepted_damage)


def _case(f_yarn=1.0, *, macro=0.003, accepted_macro=0.0, local_coordinates=None):
    pair = _local_problem()
    problem = (
        pair
        if f_yarn is None
        else LocalLaminateEnergy(
            pair.yarn_law,
            pair.matrix_law,
            f_yarn=f_yarn,
            f_matrix=1.0 - f_yarn,
            area_density=0.0,
            normal=np.zeros(3),
            accepted_interface_damage=0.0,
            interface=None,
        )
    )
    energy = CompositeIncrementalEnergy(
        CompositeIncrementalFractureEnergy(_QuadraticFractureOperator()),
        voxel_weights=np.full(2, 0.5),
        strain_scale=_space().strain_scale,
        energy_density_scale=_space().energy_density_scale,
        project_mechanics=_project,
        macro_strain=np.diag((macro, 0.0, 0.0)),
    )
    damage = np.full(2, 0.2)
    backend = CompositeEnergyReferenceBackend(
        energy,
        (problem, problem),
        accepted_mechanical=np.zeros((2, 3, 3)),
        accepted_damage=damage,
        lower_bound=damage,
        upper_bound=damage,
        model_id="evaluator_regressions",
        store_namespace="evaluator_regressions",
        accepted_anchor_id="anchor",
        accepted_history_generation=0,
        vector_space=_space(),
        tolerances=EnergyAcceptanceTolerances(*(1.0e-8 for _ in range(11))),
        damage_scale=1.0,
        accepted_macro_strain=np.diag((accepted_macro, 0.0, 0.0)),
        accepted_local_coordinates=local_coordinates,
    )
    evaluator = TransactionalEnergyEvaluator(
        backend,
        model_id="evaluator_regressions",
        store_namespace="evaluator_regressions",
        vector_space=_space(),
    )
    anchor = AcceptedAnchor(
        identity="anchor",
        model_id="evaluator_regressions",
        vector_space=_space(),
        store_namespace="evaluator_regressions",
        parent_identity="parent",
        history_generation=0,
        histories={},
    )
    token = EnergyToken(
        attempt=1,
        generation=0,
        model_id="evaluator_regressions",
        anchor_id="anchor",
        store_namespace="evaluator_regressions",
        anchor_history_generation=0,
        vector_space=_space(),
    )
    fields = _Block(damage=damage)
    seed = tuple(problem.deterministic_seed() for _ in range(2))
    return backend, evaluator, anchor, token, fields, seed


@pytest.mark.parametrize("f_yarn", (0.0, 1.0))
def test_pure_constituents_concrete_evaluator_and_frozen_hvp(f_yarn):
    backend, evaluator, anchor, token, fields, seed = _case(f_yarn)
    evaluation = evaluator.evaluate(EnergyCandidate(token, fields), anchor=anchor, seed=seed)
    frozen = evaluator.freeze_hessian(evaluation)
    direction = _Block()
    direction.mechanical[:, 0, 0] = (0.3, -0.3)
    # Fixed damage is a physical box here; the formal frozen HVP also supports its tangent.
    direction.damage[:] = (0.1, -0.2)
    action = _Block()
    calls = backend.local_solve_calls
    evaluator.apply_hessian(action, direction, token=frozen)
    assert backend.local_solve_calls == calls
    assert action.all_finite()
    # Pure mechanical direction stays admissible and checks the concrete gradient difference.
    direction.damage[:] = 0.0
    evaluator.apply_hessian(action, direction, token=frozen)
    gradients = []
    h = 1.0e-5
    for generation, sign in enumerate((-1.0, 1.0), 1):
        trial = _Block(fields.mechanical, fields.damage)
        trial.axpy(sign * h, direction)
        ev = evaluator.evaluate(
            EnergyCandidate(replace(token, generation=generation), trial), anchor=anchor, seed=seed
        )
        grad = _Block()
        evaluator.copy_gradient(grad, ev)
        gradients.append(grad)
    np.testing.assert_allclose(
        action.mechanical,
        (gradients[1].mechanical - gradients[0].mechanical) / (2 * h),
        rtol=1.0e-8,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        action.damage,
        (gradients[1].damage - gradients[0].damage) / (2 * h),
        rtol=1.0e-8,
        atol=1.0e-12,
    )


@pytest.mark.parametrize("macro,accepted_macro,passes", ((0.003, 0.0, True), (0.003, 0.003, False)))
def test_stationary_homogeneous_new_load_can_certify_but_noop_cannot(macro, accepted_macro, passes):
    backend, evaluator, anchor, token, fields, seed = _case(
        macro=macro, accepted_macro=accepted_macro
    )
    ev = evaluator.evaluate(EnergyCandidate(token, fields), anchor=anchor, seed=seed)
    cert = evaluator.certify(ev)
    assert cert.passed is passes
    if passes:
        validate_physical_commit(ev, cert, anchor)
        with pytest.raises(ValueError, match="anchor"):
            validate_physical_commit(ev, cert, replace(anchor, identity="foreign"))
    else:
        assert cert.status == "physical_gate_failed"
        assert cert.diagnostics["movement_rms"] == 0.0
    np.testing.assert_array_equal(backend.mechanical, backend.accepted_mechanical)
    np.testing.assert_array_equal(backend.damage, backend.accepted_damage)
    np.testing.assert_array_equal(
        backend.accepted_macro_strain, np.diag((accepted_macro, 0.0, 0.0))
    )


def test_explicit_accepted_local_state_contributes_physical_movement():
    backend, evaluator, anchor, token, fields, seed = _case(
        None, macro=0.003, accepted_macro=0.003, local_coordinates=(np.zeros(6), np.zeros(6))
    )
    ev = evaluator.evaluate(EnergyCandidate(token, fields), anchor=anchor, seed=seed)
    cert = evaluator.certify(ev)
    assert cert.passed, cert.diagnostics
    assert cert.diagnostics["movement_rms"] > 0.0
    for value in backend.accepted_local_coordinates:
        np.testing.assert_array_equal(value, np.zeros(6))
        assert not value.flags.writeable


def test_failed_terminal_local_repeat_charges_no_global_gradient(monkeypatch):
    backend, evaluator, anchor, token, fields, seed = _case()
    original = backend.settle_local
    settlements = 0
    assemblies = 0
    assemble = backend.assemble

    def settle(*, tolerance):
        nonlocal settlements
        settlements += 1
        if settlements == 2:
            return LocalSettlement(False, "local_reduced_nonsmooth", "contact_tie", {})
        return original(tolerance=tolerance)

    def count_assembly(*, need_gradient):
        nonlocal assemblies
        assemblies += int(need_gradient)
        return assemble(need_gradient=need_gradient)

    monkeypatch.setattr(backend, "settle_local", settle)
    monkeypatch.setattr(backend, "assemble", count_assembly)
    result = solve_transactional_energy_plbfgs(
        evaluator,
        fields,
        anchor=anchor,
        seed=seed,
        token_template=token,
        vector_factory=_Block,
        free_damage_selector=lambda _state, _gradient: np.zeros(2, dtype=bool),
    )
    assert not result.accepted
    assert result.certificate_status == "local_reduced_nonsmooth"
    assert settlements == result.work.objective_evaluations == 2
    assert assemblies == result.work.gradient_evaluations == 1
    assert result.work.certificate_evaluations == 1
    np.testing.assert_array_equal(backend.mechanical, backend.accepted_mechanical)
    np.testing.assert_array_equal(backend.damage, backend.accepted_damage)
