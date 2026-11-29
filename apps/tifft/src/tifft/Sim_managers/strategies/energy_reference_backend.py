"""CPU reference backend for the NW-ENERGY-01 transaction seam (small reference fixtures).

Runs the real local minimizer and global reduced assembly from one candidate and implements
the full transaction/certificate protocol.
"""

from __future__ import annotations

import math
from copy import copy
from dataclasses import dataclass

import numpy as np

from ticonstit.CompositeLocalEnergy import (
    LocalEnergyResult,
    LocalLaminateEnergy,
    condense_local_energy,
    minimize_local_energy,
)
from ticonstit.PFF.ModalAmorDamage import mandel_from_tensor_host
from tifft.domains.composite_incremental_energy import (
    CompositeGlobalEnergyEvaluation,
    CompositeGlobalEnergyLinearization,
    CompositeIncrementalEnergy,
    ReducedVoxelEnergy,
)
from tifft.Sim_managers.strategies.energy_certificates import (
    EnergyAcceptanceTolerances,
    PhysicalCertificateInput,
    evaluate_common_certificate,
)
from tifft.Sim_managers.strategies.energy_minimization import (
    CertificateAssembly,
    CurvatureAssembly,
    EnergyAssembly,
    LocalSettlement,
    PhysicalCommitResult,
    RepeatAssembly,
)
from tifft.Sim_managers.strategies.incremental_energy import (
    AcceptedAnchor,
    DeviceStateHandle,
    EnergyEvaluation,
    EnergyToken,
)
from tisolvers.utils import EnergyBlockVector, EnergyVectorSpace


@dataclass
class _ReferenceSnapshot:
    mechanical: np.ndarray
    damage: np.ndarray
    macro_strain: np.ndarray
    seed: tuple[np.ndarray, ...]
    local_states: tuple[ReducedVoxelEnergy, ...]
    local_results: tuple[LocalEnergyResult, ...]
    global_evaluation: CompositeGlobalEnergyEvaluation | None
    gradient_mechanical: np.ndarray | None
    gradient_damage: np.ndarray | None


class CompositeEnergyReferenceBackend:
    """Real CPU local/global assembly behind ``TransactionalEnergyEvaluator``."""

    def __init__(
        self,
        global_energy: CompositeIncrementalEnergy,
        local_problems: tuple[LocalLaminateEnergy, ...],
        *,
        accepted_mechanical,
        accepted_damage,
        lower_bound,
        upper_bound,
        model_id: str,
        store_namespace: str,
        accepted_anchor_id: str,
        accepted_history_generation: int,
        vector_space: EnergyVectorSpace,
        tolerances: EnergyAcceptanceTolerances,
        damage_scale: float,
        accepted_macro_strain=None,
        accepted_local_coordinates=None,
    ) -> None:
        dims = global_energy.fracture.operator.dims
        mechanical = np.asarray(accepted_mechanical, dtype=np.float64)
        damage = np.asarray(accepted_damage, dtype=np.float64)
        lower = np.asarray(lower_bound, dtype=np.float64)
        upper = np.asarray(upper_bound, dtype=np.float64)
        if mechanical.shape != (*dims, 3, 3) or damage.shape != dims:
            raise ValueError("accepted reference fields do not match the global lattice")
        if lower.shape != dims or upper.shape != dims or np.any(lower > upper):
            raise ValueError("reference damage bounds do not match the global lattice")
        if len(local_problems) != int(np.prod(dims)):
            raise ValueError("one local energy problem is required per voxel")
        if not np.isfinite(damage_scale) or damage_scale <= 0.0:
            raise ValueError("damage_scale must be finite and positive")
        if not accepted_anchor_id or accepted_history_generation < 0:
            raise ValueError("accepted anchor identity/generation must be valid")
        self.global_energy = global_energy
        self.local_problems = tuple(local_problems)
        self.accepted_mechanical = mechanical.copy()
        self.accepted_damage = damage.copy()
        # see lesson L350
        macro = np.asarray(
            global_energy.macro_strain if accepted_macro_strain is None else accepted_macro_strain,
            dtype=np.float64,
        )
        if macro.shape != (3, 3) or not np.all(np.isfinite(macro)):
            raise ValueError("accepted macro strain must be a finite 3x3 tensor")
        if not np.allclose(macro, macro.T, rtol=0.0, atol=1.0e-14):
            raise ValueError("accepted macro strain must be symmetric")
        self.accepted_macro_strain = macro.copy()
        self.accepted_macro_strain.setflags(write=False)
        self.accepted_local_coordinates = None
        if accepted_local_coordinates is not None:
            coordinates = tuple(
                np.array(q, dtype=np.float64, copy=True) for q in accepted_local_coordinates
            )
            if len(coordinates) != len(local_problems) or any(
                q.shape != (problem.dimension,) or not np.all(np.isfinite(q))
                for q, problem in zip(coordinates, local_problems, strict=True)
            ):
                raise ValueError("accepted local coordinates must match every local problem")
            for q in coordinates:
                q.setflags(write=False)
            self.accepted_local_coordinates = coordinates
        self.lower = lower.copy()
        self.upper = upper.copy()
        self.model_id = model_id
        self.store_namespace = store_namespace
        self.accepted_anchor_id = accepted_anchor_id
        self.accepted_history_generation = int(accepted_history_generation)
        self.vector_space = vector_space
        self.tolerances = tolerances
        self.damage_scale = float(damage_scale)
        self.mechanical = mechanical.copy()
        self.damage = damage.copy()
        self.seed = tuple(problem.deterministic_seed() for problem in self.local_problems)
        self.local_states: tuple[ReducedVoxelEnergy, ...] = ()
        self.local_results: tuple[LocalEnergyResult, ...] = ()
        self.global_evaluation: CompositeGlobalEnergyEvaluation | None = None
        self.gradient_mechanical: np.ndarray | None = None
        self.gradient_damage: np.ndarray | None = None
        self.snapshots: dict[str, _ReferenceSnapshot] = {}
        self.factors: dict[str, CompositeGlobalEnergyLinearization] = {}
        self.local_solve_calls = 0

    def _validate_anchor(self, anchor: AcceptedAnchor) -> None:
        if (
            anchor.model_id != self.model_id
            or anchor.store_namespace != self.store_namespace
            or anchor.vector_space != self.vector_space
            or anchor.identity != self.accepted_anchor_id
            or anchor.history_generation != self.accepted_history_generation
        ):
            raise ValueError("reference backend received a foreign accepted anchor")

    def restore_anchor(self, anchor: AcceptedAnchor) -> None:
        self._validate_anchor(anchor)
        self.mechanical[...] = self.accepted_mechanical
        self.damage[...] = self.accepted_damage
        self.seed = (
            tuple(q.copy() for q in self.accepted_local_coordinates)
            if self.accepted_local_coordinates is not None
            else tuple(problem.deterministic_seed() for problem in self.local_problems)
        )
        self.local_states = ()
        self.local_results = ()
        self.global_evaluation = None
        self.gradient_mechanical = None
        self.gradient_damage = None

    def _commit_physical_state(
        self,
        evaluation: EnergyEvaluation,
        *,
        anchor: AcceptedAnchor,
        next_macro_strain,
        namespace: str,
        identity: str,
    ) -> PhysicalCommitResult:
        """Publish a certified snapshot; damage becomes the next lower bound, cohesive history never
        drops.
        """
        self._validate_anchor(anchor)
        snapshot = self.snapshots.get(evaluation.candidate_state.identity)
        if snapshot is None or snapshot.global_evaluation is None:
            raise ValueError("physical commit requires a stored assembled candidate")
        if snapshot.global_evaluation.objective != evaluation.objective:
            raise ValueError("physical commit objective does not match its snapshot")
        if not np.array_equal(snapshot.macro_strain, self.global_energy.macro_strain):
            raise ValueError("physical commit target objective changed after evaluation")
        if len(snapshot.local_results) != len(self.local_problems):
            raise ValueError("physical commit requires all settled local histories")
        macro = np.array(next_macro_strain, dtype=np.float64, copy=True)
        if (
            macro.shape != (3, 3)
            or not np.all(np.isfinite(macro))
            or not np.allclose(macro, macro.T, rtol=0.0, atol=1.0e-14)
        ):
            raise ValueError("next macro strain must be a finite symmetric 3x3 tensor")
        if (
            not np.all(np.isfinite(snapshot.damage))
            or not np.all(np.isfinite(snapshot.mechanical))
            or np.any(snapshot.damage < self.accepted_damage)
            or np.any(snapshot.damage < self.lower)
            or np.any(snapshot.damage > self.upper)
        ):
            raise ValueError("physical commit violates strict irreversible damage bounds")
        mechanical = snapshot.mechanical.copy()
        damage = snapshot.damage.copy()
        accepted_macro = self.global_energy.macro_strain.copy()
        coordinates = tuple(result.q.copy() for result in snapshot.local_results)
        problems = []
        for problem, result in zip(self.local_problems, snapshot.local_results, strict=True):
            history = (
                problem.z_n
                if result.evaluation.interface is None
                else result.evaluation.interface.z
            )
            if not math.isfinite(history) or not problem.z_n <= history <= 1.0:
                raise ValueError("physical commit violates cohesive history irreversibility")
            next_problem = copy(problem)
            next_problem.z_n = float(history)
            problems.append(next_problem)
        for array in (mechanical, damage, accepted_macro, macro, *coordinates):
            array.setflags(write=False)
        global_energy = copy(self.global_energy)
        global_energy.macro_strain = macro
        generation = anchor.history_generation + 1
        handle = DeviceStateHandle(
            identity=f"{namespace}:accepted-state",
            generation=generation,
            model_id=self.model_id,
            vector_space=self.vector_space,
            store_namespace=namespace,
            anchor_id=identity,
            anchor_history_generation=generation,
            role="accepted_history",
        )
        next_anchor = AcceptedAnchor(
            identity=identity,
            model_id=self.model_id,
            vector_space=self.vector_space,
            store_namespace=namespace,
            parent_identity=anchor.identity,
            history_generation=generation,
            histories=dict.fromkeys(
                ("mechanical", "bulk_damage", "interface_damage", "local_coordinates"), handle
            ),
        )
        accepted_snapshot = _ReferenceSnapshot(
            mechanical.copy(), damage.copy(), macro.copy(), coordinates, (), (), None, None, None
        )
        updates = {
            "accepted_mechanical": mechanical,
            "accepted_damage": damage,
            "accepted_macro_strain": accepted_macro,
            "accepted_local_coordinates": coordinates,
            "lower": damage,
            "local_problems": tuple(problems),
            "global_energy": global_energy,
            "accepted_anchor_id": identity,
            "accepted_history_generation": generation,
            "store_namespace": namespace,
            "mechanical": mechanical.copy(),
            "damage": damage.copy(),
            "seed": tuple(q.copy() for q in coordinates),
            "local_states": (),
            "local_results": (),
            "global_evaluation": None,
            "gradient_mechanical": None,
            "gradient_damage": None,
            "snapshots": {handle.identity: accepted_snapshot},
            "factors": {},
        }
        result = PhysicalCommitResult(next_anchor, coordinates)
        previous = self.__dict__.copy()
        try:
            self._publish_physical_state(updates)
        except BaseException:
            self.__dict__.clear()
            self.__dict__.update(previous)
            raise
        return result

    def _publish_physical_state(self, updates: dict) -> None:
        """Single publication point, separated to exercise failure rollback."""
        self.__dict__.update(updates)

    def restore_seed(self, seed) -> None:
        values = tuple(np.asarray(value, dtype=np.float64).copy() for value in seed)
        if len(values) != len(self.local_problems) or any(
            value.shape != (problem.dimension,)
            for value, problem in zip(values, self.local_problems, strict=True)
        ):
            raise ValueError("reference local seed does not match the local problems")
        self.seed = values

    def install_candidate(self, fields: EnergyBlockVector) -> None:
        if fields.space != self.vector_space:
            raise ValueError("reference candidate vector space is incompatible")
        mechanical = np.asarray(fields.mechanical, dtype=np.float64)
        damage = np.asarray(fields.damage, dtype=np.float64)
        if mechanical.shape != self.mechanical.shape or damage.shape != self.damage.shape:
            raise ValueError("reference candidate field shape is incompatible")
        self.mechanical[...] = mechanical
        self.damage[...] = damage

    def settle_local(self, *, tolerance: float) -> LocalSettlement:
        results: list[LocalEnergyResult] = []
        states: list[ReducedVoxelEnergy] = []
        strain_flat = self.mechanical.reshape((-1, 3, 3))
        damage_flat = self.damage.ravel()
        for index, problem in enumerate(self.local_problems):
            physical_strain = (
                self.global_energy.macro_strain
                + self.global_energy.strain_scale * strain_flat[index]
            )
            result = minimize_local_energy(
                problem,
                physical_strain,
                float(damage_flat[index]),
                q0=self.seed[index],
                gradient_tol=tolerance,
                traction_tol=tolerance,
                kinematic_tol=tolerance,
            )
            results.append(result)
            derivatives = condense_local_energy(problem, result)
            if not derivatives.factor_valid:
                self.local_solve_calls += 1
                self.local_results = tuple(results)
                self.local_states = ()
                return LocalSettlement(
                    valid=False,
                    status=derivatives.status,
                    branch_signature=derivatives.branch_signature,
                    certificates={
                        "local_kkt": result.scaled_gradient_norm,
                        "traction": max(
                            result.traction_continuity_norm,
                            result.interface_equilibrium_norm,
                        ),
                        "kinematic": result.kinematic_residual,
                    },
                )
            states.append(
                ReducedVoxelEnergy(
                    result.evaluation.energy_density,
                    derivatives,
                    mandel_from_tensor_host(physical_strain),
                    damage_flat[index],
                )
            )
        self.local_solve_calls += 1
        self.local_results = tuple(results)
        self.local_states = tuple(states)
        return LocalSettlement(
            valid=True,
            status="converged",
            branch_signature="|".join(state.derivatives.branch_signature for state in states),
            certificates={
                "local_kkt": max((result.scaled_gradient_norm for result in results), default=0.0),
                "traction": max(
                    (
                        max(
                            result.traction_continuity_norm,
                            result.interface_equilibrium_norm,
                        )
                        for result in results
                    ),
                    default=0.0,
                ),
                "kinematic": max((result.kinematic_residual for result in results), default=0.0),
            },
        )

    def assemble(self, *, need_gradient: bool) -> EnergyAssembly:
        if not self.local_states:
            raise RuntimeError("local states must be settled before global assembly")
        evaluation = self.global_energy.evaluate(
            self.mechanical,
            self.damage,
            self.local_states,
        )
        self.global_evaluation = evaluation
        if need_gradient:
            self.gradient_mechanical = np.array(evaluation.gradient_mechanical, copy=True)
            self.gradient_damage = np.array(evaluation.gradient_damage, copy=True)
        return EnergyAssembly(
            evaluation.objective,
            {
                "local": evaluation.local_energy,
                "fracture": evaluation.fracture_energy,
            },
        )

    def _snapshot(self) -> _ReferenceSnapshot:
        return _ReferenceSnapshot(
            self.mechanical.copy(),
            self.damage.copy(),
            self.global_energy.macro_strain.copy(),
            tuple(value.copy() for value in self.seed),
            self.local_states,
            self.local_results,
            self.global_evaluation,
            None if self.gradient_mechanical is None else self.gradient_mechanical.copy(),
            None if self.gradient_damage is None else self.gradient_damage.copy(),
        )

    def capture_snapshot(
        self,
        *,
        identity: str,
        role: str,
        generation: int,
        token: EnergyToken,
    ) -> DeviceStateHandle:
        self.snapshots[identity] = self._snapshot()
        return DeviceStateHandle(
            identity=identity,
            generation=generation,
            model_id=token.model_id,
            vector_space=token.vector_space,
            store_namespace=token.store_namespace,
            anchor_id=token.anchor_id,
            anchor_history_generation=token.anchor_history_generation,
            role=role,
        )

    def restore_snapshot(self, handle: DeviceStateHandle) -> None:
        if handle.store_namespace != self.store_namespace or handle.identity not in self.snapshots:
            raise ValueError("reference snapshot does not belong to this backend")
        snapshot = self.snapshots[handle.identity]
        self.mechanical[...] = snapshot.mechanical
        self.damage[...] = snapshot.damage
        self.seed = tuple(value.copy() for value in snapshot.seed)
        self.local_states = snapshot.local_states
        self.local_results = snapshot.local_results
        self.global_evaluation = snapshot.global_evaluation
        self.gradient_mechanical = (
            None if snapshot.gradient_mechanical is None else snapshot.gradient_mechanical.copy()
        )
        self.gradient_damage = (
            None if snapshot.gradient_damage is None else snapshot.gradient_damage.copy()
        )

    def stable_energy_change(
        self,
        base: DeviceStateHandle,
        trial: DeviceStateHandle,
    ) -> float:
        base_state = self.snapshots[base.identity]
        trial_state = self.snapshots[trial.identity]
        if base_state.global_evaluation is None or trial_state.global_evaluation is None:
            raise ValueError("stable energy change requires assembled candidate snapshots")
        if len(base_state.local_results) != len(self.local_problems) or len(
            trial_state.local_results
        ) != len(self.local_problems):
            raise ValueError("stable energy change requires settled local endpoint states")
        base_damage = base_state.damage.ravel()
        trial_damage = trial_state.damage.ravel()
        if all(
            p.yarn_law.split == p.matrix_law.split == "full_scalar" for p in self.local_problems
        ):
            de_hat = trial_state.mechanical - base_state.mechanical
            dd = trial_state.damage - base_state.damage
            terms = []
            for index, (weight, problem, before, after) in enumerate(
                zip(
                    self.global_energy.weights.ravel(),
                    self.local_problems,
                    base_state.local_results,
                    trial_state.local_results,
                    strict=True,
                )
            ):
                local_work, _strain_work, _damage_work, remainder = problem.energy_increment_terms(
                    before.evaluation,
                    self.global_energy.strain_scale * de_hat.reshape((-1, 3, 3))[index],
                    after.q - before.q,
                    base_damage=float(base_damage[index]),
                    trial_damage=float(trial_damage[index]),
                )
                terms.append(weight * (local_work + remainder))
            operator = self.global_energy.fracture.operator
            gradient_increment = operator.gradient(dd)
            fracture_remainder = 0.5 * operator.grad_inner(
                gradient_increment, operator.K_b[..., None] * gradient_increment
            )
            for phase, profile in enumerate(operator.closure.profiles):
                fracture_remainder += operator.voxel_volume * float(
                    np.sum(
                        operator.closure.fractions[..., phase]
                        * profile.local_coefficient
                        * (1.0 - profile.xi)
                        * dd
                        * dd
                    )
                )
            scale = self.global_energy.total_volume * self.global_energy.energy_density_scale
            normalized_weights = self.global_energy.weights / self.global_energy.total_volume
            linear = math.fsum(
                (
                    float(
                        np.sum(
                            normalized_weights[..., None, None]
                            * base_state.gradient_mechanical
                            * de_hat
                        )
                    ),
                    float(np.sum(normalized_weights * base_state.gradient_damage * dd)),
                )
            )
            return math.fsum((linear, math.fsum(terms) / scale, fracture_remainder / scale))
        local_change = math.fsum(
            weight
            * problem.energy_density_change(
                before.evaluation,
                after.evaluation,
                base_damage=float(base_damage[index]),
                trial_damage=float(trial_damage[index]),
            )
            for index, (weight, problem, before, after) in enumerate(
                zip(
                    self.global_energy.weights.ravel(),
                    self.local_problems,
                    base_state.local_results,
                    trial_state.local_results,
                    strict=True,
                )
            )
        )
        fracture_change = self.global_energy.fracture.energy_change(
            base_state.damage,
            trial_state.damage - base_state.damage,
        ).total
        return float(
            (local_change + fracture_change)
            / (self.global_energy.total_volume * self.global_energy.energy_density_scale)
        )

    def copy_gradient(self, out: EnergyBlockVector, gradient: DeviceStateHandle) -> None:
        snapshot = self.snapshots[gradient.identity]
        if snapshot.gradient_mechanical is None or snapshot.gradient_damage is None:
            raise ValueError("reference gradient snapshot has no gradient")
        if not isinstance(out.mechanical, np.ndarray) or not isinstance(out.damage, np.ndarray):
            raise TypeError("reference backend requires NumPy mixed-vector storage")
        out.mechanical[...] = snapshot.gradient_mechanical
        out.damage[...] = snapshot.gradient_damage

    def damage_bounds(self, anchor: AcceptedAnchor):
        self._validate_anchor(anchor)
        return self.lower, self.upper

    def freeze_factors(
        self,
        evaluation: EnergyEvaluation,
        *,
        identity: str,
    ) -> DeviceStateHandle:
        linearization = self.global_energy.freeze(
            self.mechanical,
            self.damage,
            self.local_states,
        )
        self.factors[identity] = linearization
        self.snapshots[identity] = self._snapshot()
        return DeviceStateHandle(
            identity=identity,
            generation=evaluation.evaluation_generation,
            model_id=evaluation.token.model_id,
            vector_space=evaluation.token.vector_space,
            store_namespace=evaluation.token.store_namespace,
            anchor_id=evaluation.token.anchor_id,
            anchor_history_generation=evaluation.token.anchor_history_generation,
            role="linearization_factors",
        )

    def apply_frozen_hessian(
        self,
        out: EnergyBlockVector,
        direction: EnergyBlockVector,
        factors: DeviceStateHandle,
    ) -> None:
        linearization = self.factors[factors.identity]
        mechanical, damage = self.global_energy.hessian_action(
            linearization,
            np.asarray(direction.mechanical),
            np.asarray(direction.damage),
        )
        out.mechanical[...] = mechanical
        out.damage[...] = damage

    def repeat_evaluation(
        self,
        evaluation: EnergyEvaluation,
        *,
        tolerance: float,
    ) -> RepeatAssembly:
        expected = self.snapshots[evaluation.gradient.identity]
        local = self.settle_local(tolerance=tolerance)
        if not local.valid:
            return RepeatAssembly(
                objective_error=float("inf"),
                gradient_rms=float("inf"),
                branch_matches=False,
                local_valid=False,
                local_status=local.status,
                objective_evaluations=1,
                gradient_evaluations=0,
            )
        assembly = self.assemble(need_gradient=True)
        weights = self.global_energy.weights
        mechanical_error = self.gradient_mechanical - expected.gradient_mechanical
        damage_error = self.gradient_damage - expected.gradient_damage
        pointwise = np.einsum("...ij,...ij->...", mechanical_error, mechanical_error)
        pointwise += damage_error * damage_error
        gradient_rms = math.sqrt(float(np.sum(weights * pointwise) / np.sum(weights)))
        return RepeatAssembly(
            assembly.objective - evaluation.objective,
            gradient_rms,
            local.branch_signature == evaluation.branch_signature,
            local.valid,
            local.status,
        )

    def assemble_certificate(
        self,
        evaluation: EnergyEvaluation,
        repeat: RepeatAssembly,
    ) -> CertificateAssembly:
        if self.global_evaluation is None:
            raise RuntimeError("certificate requires a repeated global evaluation")
        weights = self.global_energy.weights
        projected = self.global_energy._project_mechanics(self.mechanical)
        compatibility = float(np.max(np.abs(projected - self.mechanical)))
        weighted_mean = np.sum(
            weights[..., None, None] * self.mechanical,
            axis=tuple(range(weights.ndim)),
        ) / np.sum(weights)
        delta_mechanical = (
            self.mechanical
            - self.accepted_mechanical
            + (self.global_energy.macro_strain - self.accepted_macro_strain)
            / self.global_energy.strain_scale
        )
        delta_damage = self.damage - self.accepted_damage
        pointwise_move = (
            np.einsum("...ij,...ij->...", delta_mechanical, delta_mechanical)
            + delta_damage * delta_damage
        )
        local_move = np.zeros(len(self.local_problems))
        for index, (problem, result) in enumerate(
            zip(self.local_problems, self.local_results, strict=True)
        ):
            if result.evaluation.interface is not None:
                local_move[index] += (result.evaluation.interface.z - problem.z_n) ** 2
            if self.accepted_local_coordinates is not None:
                delta_q = result.q - self.accepted_local_coordinates[index]
                local_move[index] += float(
                    np.sum((delta_q[:3] / self.global_energy.strain_scale) ** 2)
                )
                if problem.dimension == 6:
                    local_move[index] += float(
                        np.sum(
                            (problem.a_gamma * delta_q[3:] / self.global_energy.strain_scale) ** 2
                        )
                    )
        pointwise_move += local_move.reshape(weights.shape)
        movement = math.sqrt(float(np.sum(weights * pointwise_move) / np.sum(weights)))
        local_kkt = np.array([result.scaled_gradient_norm for result in self.local_results])
        local_traction = np.array(
            [
                max(
                    result.traction_continuity_norm,
                    result.interface_equilibrium_norm,
                )
                for result in self.local_results
            ]
        )
        local_kinematic = np.array([result.kinematic_residual for result in self.local_results])
        result = evaluate_common_certificate(
            PhysicalCertificateInput(
                mechanical_residual=(
                    self.global_evaluation.gradient_mechanical
                    * self.global_energy.energy_density_scale
                    / self.global_energy.strain_scale
                ),
                voxel_weights=weights,
                damage=self.damage,
                damage_residual=(
                    self.global_evaluation.gradient_damage * self.global_energy.energy_density_scale
                ),
                lower_bound=self.lower,
                upper_bound=self.upper,
                damage_scale=self.damage_scale,
                local_kkt=local_kkt,
                local_traction=local_traction,
                local_kinematic=local_kinematic,
                compatibility_max=compatibility,
                mechanical_mean_max=float(np.max(np.abs(weighted_mean))),
                repeat_objective_error=repeat.objective_error,
                repeat_gradient_rms=repeat.gradient_rms,
                repeat_branch_matches=repeat.branch_matches,
                repeat_local_valid=repeat.local_valid,
                movement_rms=movement,
            ),
            self.tolerances,
        )
        return CertificateAssembly(result.passed, result.status, result.diagnostics)

    def curvature_diagnostic(
        self,
        evaluation: EnergyEvaluation,
        *,
        budget: int,
    ) -> CurvatureAssembly:
        del evaluation, budget
        return CurvatureAssembly("first_order_only", None, 0)
