"""CPU reference incremental energy over ``CompositeBulkPFOperator``.

Entry points: ``CompositeIncrementalFractureEnergy`` (value/gradient/HVP plus a
cancellation-resistant energy difference) and ``CompositeIncrementalEnergy``
(full reduced objective). No positive mass floor is added to the AT1 Hessian.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ticonstit.CompositeLocalEnergy import LocalCondensedDerivatives
from ticonstit.PFF.ModalAmorDamage import (
    mandel_from_tensor_host,
    tensor_from_mandel_host,
)

from .composite_bulk_pf import CompositeBulkPFOperator

__all__ = [
    "CompositeGlobalEnergyEvaluation",
    "CompositeGlobalEnergyLinearization",
    "CompositeIncrementalEnergy",
    "CompositeIncrementalFractureEnergy",
    "FractureEnergyChange",
    "ReducedVoxelEnergy",
]


@dataclass(frozen=True)
class FractureEnergyChange:
    """Termwise ``F(d + delta) - F(d)`` on the production discretization."""

    local: float
    gradient_cross: float
    gradient_quadratic: float

    @property
    def total(self) -> float:
        return self.local + self.gradient_cross + self.gradient_quadratic


class CompositeIncrementalFractureEnergy:
    """Value/gradient/HVP of ``F(d) = V sum_i f_i(d_i) + 1/2 <D_h d, K_b D_h d>_g``."""

    def __init__(self, operator: CompositeBulkPFOperator) -> None:
        self.operator = operator

    def value(self, damage) -> float:
        return self.operator.fracture_energy(damage)

    def gradient(self, damage) -> np.ndarray:
        return self.operator.fracture_residual(damage)

    def hessian_action(self, damage, direction) -> np.ndarray:
        return self.operator.fracture_jacobian_action(damage, direction)

    def energy_change(self, damage, increment) -> FractureEnergyChange:
        """Termwise ``F(d + delta) - F(d)`` without subtracting two energies.

        Uses ``alpha(d+delta) - alpha(d) = xi delta + (1-xi)(2 d delta + delta**2)``
        and ``<D d, K_b D delta> + 1/2 <D delta, K_b D delta>`` so one-ULP
        increments survive a large local coefficient.
        """

        d = np.asarray(damage, dtype=np.float64)
        delta = np.asarray(increment, dtype=np.float64)
        if d.shape != self.operator.dims or delta.shape != self.operator.dims:
            raise ValueError(
                "damage and increment must match the bulk-PF lattice "
                f"{self.operator.dims}; got {d.shape} and {delta.shape}"
            )
        closure = self.operator.closure
        local_density_change = np.zeros_like(d)
        for phase, profile in enumerate(closure.profiles):
            xi = profile.xi
            alpha_change = delta * (xi + (1.0 - xi) * (2.0 * d + delta))
            local_density_change += (
                closure.fractions[..., phase] * profile.local_coefficient * alpha_change
            )
        local = float(self.operator.voxel_volume * np.sum(local_density_change))
        grad_d = self.operator.gradient(d)
        grad_delta = self.operator.gradient(delta)
        weighted_delta = self.operator.K_b[..., None] * grad_delta
        cross = self.operator.grad_inner(grad_d, weighted_delta)
        quadratic = 0.5 * self.operator.grad_inner(grad_delta, weighted_delta)
        return FractureEnergyChange(local, cross, quadratic)


@dataclass(frozen=True)
class ReducedVoxelEnergy:
    """One settled local value and its frozen envelope/Schur derivatives."""

    energy_density: float
    derivatives: LocalCondensedDerivatives
    physical_strain_mandel: np.ndarray
    damage: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.energy_density):
            raise ValueError("local reduced energy must be finite")
        if not self.derivatives.factor_valid:
            raise ValueError(
                "global assembly requires a valid frozen local factor; got "
                f"{self.derivatives.status!r}"
            )
        strain = np.array(self.physical_strain_mandel, dtype=np.float64, copy=True)
        if strain.shape != (6,) or not np.all(np.isfinite(strain)):
            raise ValueError("bound local physical strain must be a finite Mandel 6-vector")
        if not np.isfinite(self.damage):
            raise ValueError("bound local damage must be finite")
        strain.setflags(write=False)
        object.__setattr__(self, "physical_strain_mandel", strain)
        object.__setattr__(self, "damage", float(self.damage))


@dataclass(frozen=True)
class CompositeGlobalEnergyEvaluation:
    """Dimensionless objective and Riesz gradient at one coherent candidate."""

    objective: float
    local_energy: float
    fracture_energy: float
    gradient_mechanical: np.ndarray
    gradient_damage: np.ndarray
    macro_stress: np.ndarray
    branch_signature: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("gradient_mechanical", "gradient_damage", "macro_stress"):
            value = np.array(getattr(self, name), dtype=np.float64, copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class CompositeGlobalEnergyLinearization:
    """Frozen physical local factors and fracture state for one HVP generation."""

    damage: np.ndarray
    derivatives: tuple[LocalCondensedDerivatives, ...]
    branch_signature: tuple[str, ...]

    def __post_init__(self) -> None:
        damage = np.array(self.damage, dtype=np.float64, copy=True)
        damage.setflags(write=False)
        object.__setattr__(self, "damage", damage)


class CompositeIncrementalEnergy:
    """CPU reference assembly of the reduced V0/V1 objective from settled local states.

    The mechanical unknown is the dimensionless fluctuation ``e_hat``; local
    derivatives use physical ``(E_Mandel, d)``, so ``strain_scale`` enters both
    sides of the mechanical Hessian. ``project_mechanics`` is the orthogonal
    projector in the weighted Frobenius metric, not an equilibrium solve.
    """

    def __init__(
        self,
        fracture: CompositeIncrementalFractureEnergy,
        *,
        voxel_weights,
        strain_scale: float,
        energy_density_scale: float,
        project_mechanics: Callable[[np.ndarray], np.ndarray],
        macro_strain=None,
    ) -> None:
        weights = np.asarray(voxel_weights, dtype=np.float64)
        if weights.shape != fracture.operator.dims:
            raise ValueError("voxel weights must match the fracture lattice")
        if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
            raise ValueError("voxel weights must be finite and positive")
        if not np.isfinite(strain_scale) or strain_scale <= 0.0:
            raise ValueError("strain_scale must be finite and positive")
        if not np.isfinite(energy_density_scale) or energy_density_scale <= 0.0:
            raise ValueError("energy_density_scale must be finite and positive")
        voxel_volume = float(fracture.operator.voxel_volume)
        if not np.allclose(weights, voxel_volume, rtol=0.0, atol=0.0):
            raise ValueError(
                "global and fracture quadrature weights must be identical on the current grid"
            )
        self.fracture = fracture
        self.weights = weights.copy()
        self.total_volume = float(np.sum(weights))
        self.strain_scale = float(strain_scale)
        self.energy_density_scale = float(energy_density_scale)
        self._project_mechanics = project_mechanics
        macro = (
            np.zeros((3, 3), dtype=np.float64)
            if macro_strain is None
            else np.asarray(macro_strain, dtype=np.float64)
        )
        if macro.shape != (3, 3) or not np.all(np.isfinite(macro)):
            raise ValueError("macro_strain must be a finite 3x3 tensor")
        self.macro_strain = 0.5 * (macro + macro.T)

    def _validate_fields(self, strain_hat, damage) -> tuple[np.ndarray, np.ndarray]:
        strain = np.asarray(strain_hat, dtype=np.float64)
        d = np.asarray(damage, dtype=np.float64)
        expected_strain = (*self.fracture.operator.dims, 3, 3)
        if strain.shape != expected_strain or d.shape != self.fracture.operator.dims:
            raise ValueError(
                f"expected strain {expected_strain} and damage "
                f"{self.fracture.operator.dims}; got {strain.shape} and {d.shape}"
            )
        if not np.all(np.isfinite(strain)) or not np.all(np.isfinite(d)):
            raise ValueError("global candidate fields must be finite")
        symmetry = np.max(np.abs(strain - np.swapaxes(strain, -1, -2)))
        if symmetry > 1.0e-12:
            raise ValueError("mechanical candidate must be symmetric")
        return strain, d

    def _validate_local_states(
        self,
        local_states: Sequence[ReducedVoxelEnergy],
        strain_hat,
        damage,
    ) -> tuple[ReducedVoxelEnergy, ...]:
        states = tuple(local_states)
        if len(states) != int(np.prod(self.fracture.operator.dims)):
            raise ValueError("one reduced local state is required per voxel")
        strain = np.asarray(strain_hat, dtype=np.float64).reshape((-1, 3, 3))
        d = np.asarray(damage, dtype=np.float64).ravel()
        for index, state in enumerate(states):
            expected = mandel_from_tensor_host(
                self.macro_strain + self.strain_scale * strain[index]
            )
            if not np.array_equal(state.physical_strain_mandel, expected):
                raise ValueError("settled local strain does not match the global candidate")
            if state.damage != float(d[index]):
                raise ValueError("settled local damage does not match the global candidate")
        return states

    def evaluate(
        self,
        strain_hat,
        damage,
        local_states: Sequence[ReducedVoxelEnergy],
    ) -> CompositeGlobalEnergyEvaluation:
        _strain, d = self._validate_fields(strain_hat, damage)
        states = self._validate_local_states(local_states, _strain, d)
        local_energy = float(
            np.sum(
                self.weights.ravel()
                * np.fromiter((state.energy_density for state in states), dtype=np.float64)
            )
        )
        fracture_energy = float(self.fracture.value(d))
        objective = (local_energy + fracture_energy) / (
            self.total_volume * self.energy_density_scale
        )

        stress = np.empty((*self.fracture.operator.dims, 3, 3), dtype=np.float64)
        local_damage = np.empty(self.fracture.operator.dims, dtype=np.float64)
        for index, state in enumerate(states):
            derivative = state.derivatives.envelope_gradient
            stress.reshape((-1, 3, 3))[index] = tensor_from_mandel_host(derivative[:6])
            local_damage.ravel()[index] = derivative[6]
        projected_stress = np.asarray(self._project_mechanics(stress), dtype=np.float64)
        if projected_stress.shape != stress.shape or not np.all(np.isfinite(projected_stress)):
            raise ValueError("mechanical projector returned an invalid field")
        gradient_mechanical = self.strain_scale * projected_stress / self.energy_density_scale
        gradient_damage = (local_damage + self.fracture.gradient(d)) / self.energy_density_scale
        macro_stress = (
            np.einsum("...,...ij->ij", self.weights, stress, optimize=True) / self.total_volume
        )
        return CompositeGlobalEnergyEvaluation(
            objective=float(objective),
            local_energy=local_energy,
            fracture_energy=fracture_energy,
            gradient_mechanical=gradient_mechanical,
            gradient_damage=gradient_damage,
            macro_stress=macro_stress,
            branch_signature=tuple(state.derivatives.branch_signature for state in states),
        )

    def freeze(
        self,
        strain_hat,
        damage,
        local_states: Sequence[ReducedVoxelEnergy],
    ) -> CompositeGlobalEnergyLinearization:
        strain, d = self._validate_fields(strain_hat, damage)
        states = self._validate_local_states(local_states, strain, d)
        derivatives = tuple(state.derivatives for state in states)
        return CompositeGlobalEnergyLinearization(
            d,
            derivatives,
            tuple(item.branch_signature for item in derivatives),
        )

    def hessian_action(
        self,
        linearization: CompositeGlobalEnergyLinearization,
        mechanical_direction,
        damage_direction,
    ) -> tuple[np.ndarray, np.ndarray]:
        ve, vd = self._validate_fields(mechanical_direction, damage_direction)
        if len(linearization.derivatives) != int(np.prod(self.fracture.operator.dims)):
            raise ValueError("linearization local-factor count does not match the lattice")
        stress_action = np.empty_like(ve)
        damage_action = np.empty_like(vd)
        ve_flat = ve.reshape((-1, 3, 3))
        stress_flat = stress_action.reshape((-1, 3, 3))
        for index, derivatives in enumerate(linearization.derivatives):
            physical_direction = np.empty(7, dtype=np.float64)
            physical_direction[:6] = self.strain_scale * mandel_from_tensor_host(ve_flat[index])
            physical_direction[6] = vd.ravel()[index]
            action = derivatives.apply(physical_direction)
            stress_flat[index] = tensor_from_mandel_host(action[:6])
            damage_action.ravel()[index] = action[6]
        projected = np.asarray(self._project_mechanics(stress_action), dtype=np.float64)
        out_mechanical = self.strain_scale * projected / self.energy_density_scale
        out_damage = (
            damage_action + self.fracture.hessian_action(linearization.damage, vd)
        ) / self.energy_density_scale
        return out_mechanical, out_damage

    def macro_potential_derivative(
        self,
        evaluation: CompositeGlobalEnergyEvaluation,
        macro_strain_direction,
    ) -> float:
        """Physical derivative of minimized potential along a macro-strain direction."""
        direction = np.asarray(macro_strain_direction, dtype=np.float64)
        if direction.shape != (3, 3) or not np.all(np.isfinite(direction)):
            raise ValueError("macro strain direction must be a finite 3x3 tensor")
        direction = 0.5 * (direction + direction.T)
        return float(self.total_volume * np.tensordot(evaluation.macro_stress, direction, axes=2))
