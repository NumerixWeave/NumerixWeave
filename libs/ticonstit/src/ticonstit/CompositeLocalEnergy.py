"""Energy-coordinate local laminate oracle (host, model V1).

Local coordinates are ``q = (b, s)``; interface damage is eliminated analytically
and the dense Hessian keeps negative curvature (no curvature floor).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .CohesiveVariational import (
    VariationalInterfaceParams,
    VariationalInterfaceState,
    evaluate_variational_interface,
    interface_energy_remainder,
)
from .CompositeLocalCZM import interface_frame
from .PFF.ModalAmorDamage import mandel_from_tensor_host, tensor_from_mandel_host
from .VariationalBulkEnergy import ConstituentEnergyState, VariationalConstituentEnergy

__all__ = [
    "LocalCondensedDerivatives",
    "LocalEnergyEvaluation",
    "LocalEnergyResult",
    "LocalLaminateEnergy",
    "condense_local_energy",
    "minimize_local_energy",
]


def _sym_outer(vector: np.ndarray, normal: np.ndarray) -> np.ndarray:
    return 0.5 * (np.outer(vector, normal) + np.outer(normal, vector))


@dataclass(frozen=True)
class LocalEnergyEvaluation:
    q: np.ndarray
    energy_density: float
    gradient: np.ndarray
    hessian: np.ndarray
    strain_yarn: np.ndarray
    strain_matrix: np.ndarray
    yarn: ConstituentEnergyState | None
    matrix: ConstituentEnergyState | None
    interface: VariationalInterfaceState | None
    traction_continuity: np.ndarray
    interface_equilibrium: np.ndarray
    kinematic_residual: float
    hessian_symmetry_defect: float
    branch_signature: str

    @property
    def traction_continuity_norm(self) -> float:
        return float(np.linalg.norm(self.traction_continuity))

    @property
    def interface_equilibrium_norm(self) -> float:
        return float(np.linalg.norm(self.interface_equilibrium))


@dataclass(frozen=True)
class LocalEnergyResult:
    status: str
    q: np.ndarray
    evaluation: LocalEnergyEvaluation
    iterations: int
    accepted_trials: int
    rejected_trials: int
    gradient_norm: float
    scaled_gradient_norm: float
    traction_continuity_norm: float
    interface_equilibrium_norm: float
    kinematic_residual: float
    min_eigenvalue: float
    trust_radius: float


@dataclass(frozen=True)
class LocalCondensedDerivatives:
    """Frozen envelope gradient and local Schur factors for one branch."""

    status: str
    branch_signature: str
    branch_margin: float
    factor_valid: bool
    free_local_dimension: int
    envelope_gradient: np.ndarray
    global_partial_hessian: np.ndarray
    global_local_coupling: np.ndarray
    local_hessian: np.ndarray
    local_cholesky: np.ndarray | None
    mixed_symmetry_defect: float
    minimum_local_curvature: float

    def __post_init__(self) -> None:
        for name in (
            "envelope_gradient",
            "global_partial_hessian",
            "global_local_coupling",
            "local_hessian",
        ):
            value = np.array(getattr(self, name), dtype=np.float64, copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if self.local_cholesky is not None:
            factor = np.array(self.local_cholesky, dtype=np.float64, copy=True)
            factor.setflags(write=False)
            object.__setattr__(self, "local_cholesky", factor)

    def apply(self, direction) -> np.ndarray:
        """Apply the frozen reduced Hessian without a new local solve."""
        vector = np.asarray(direction, dtype=np.float64)
        if vector.shape != (7,) or not np.all(np.isfinite(vector)):
            raise ValueError("condensed direction must be a finite 7-vector")
        if not self.factor_valid:
            raise RuntimeError(f"invalid local condensation: {self.status}")
        action = self.global_partial_hessian @ vector
        if self.free_local_dimension:
            rhs = self.global_local_coupling.T @ vector
            local = np.linalg.solve(self.local_cholesky, rhs)
            local = np.linalg.solve(self.local_cholesky.T, local)
            action = action - self.global_local_coupling @ local
        return action

    def dense_reduced_hessian(self) -> np.ndarray:
        """Materialize the small reference Schur complement for verification."""
        columns = [self.apply(np.eye(7)[column]) for column in range(7)]
        return np.column_stack(columns)


class _LocalEnergyProblem(Protocol):
    dimension: int

    def evaluate(self, q, strain, damage: float) -> LocalEnergyEvaluation: ...


class LocalLaminateEnergy:
    """Coherent two-constituent laminate energy at one global candidate."""

    FRACTION_TOL = 1.0e-14

    def __init__(
        self,
        yarn: VariationalConstituentEnergy,
        matrix: VariationalConstituentEnergy,
        *,
        f_yarn: float,
        f_matrix: float,
        area_density: float,
        normal,
        accepted_interface_damage: float,
        interface: VariationalInterfaceParams | None,
    ) -> None:
        self.yarn_law = yarn
        self.matrix_law = matrix
        self.f_y = float(f_yarn)
        self.f_m = float(f_matrix)
        self.a_gamma = float(area_density)
        self.z_n = float(accepted_interface_damage)
        values = (self.f_y, self.f_m, self.a_gamma, self.z_n)
        if not np.all(np.isfinite(values)):
            raise ValueError("fractions, area density and accepted damage must be finite")
        if min(self.f_y, self.f_m, self.a_gamma) < 0.0:
            raise ValueError("fractions and interface area density must be non-negative")
        if abs(self.f_y + self.f_m - 1.0) > 1.0e-12:
            raise ValueError("constituent fractions must sum to one")
        if not (0.0 <= self.z_n <= 1.0):
            raise ValueError("accepted interface damage must lie in [0,1]")
        self.interface_params = interface
        pure = min(self.f_y, self.f_m) <= self.FRACTION_TOL
        if pure:
            if self.a_gamma > self.FRACTION_TOL:
                raise ValueError(
                    "a pure constituent cannot carry a positive internal interface area"
                )
            self.dimension = 0
            self.dispatch = "pure_yarn" if self.f_y > self.f_m else "pure_matrix"
            self.n = np.array((1.0, 0.0, 0.0))
            self.t1 = np.array((0.0, 1.0, 0.0))
            self.t2 = np.array((0.0, 0.0, 1.0))
        else:
            self.n, self.t1, self.t2 = interface_frame(normal)
        self.Q = np.column_stack((self.n, self.t1, self.t2))
        if not pure and self.a_gamma == 0.0:
            self.dimension = 3
            self.dispatch = "perfect_bond"
        elif not pure:
            if interface is None:
                raise ValueError("a positive area density requires V1 interface parameters")
            self.dimension = 6
            self.dispatch = "variational_interface"

    def deterministic_seed(self) -> np.ndarray:
        """Return the declared deterministic local seed in energy coordinates."""
        return np.zeros(self.dimension, dtype=np.float64)

    def coordinate_scale(self, strain) -> np.ndarray:
        """Return physical scales q = scale * y for dimensionless trust steps."""
        E = np.asarray(strain, dtype=np.float64)
        strain_scale = max(float(np.linalg.norm(E)), 1.0e-8)
        if self.dimension == 0:
            return np.empty(0, dtype=np.float64)
        if self.dimension == 3:
            return np.full(3, strain_scale)
        separation_scale = max(
            min(self.interface_params.s0n, self.interface_params.s0t),
            1.0e-14,
        )
        strain_scale = max(strain_scale, self.a_gamma * separation_scale)
        return np.concatenate(
            (
                np.full(3, strain_scale),
                np.full(3, separation_scale),
            )
        )

    def stationarity_passes(
        self,
        evaluation: LocalEnergyEvaluation,
        *,
        traction_tolerance: float,
        kinematic_tolerance: float,
    ) -> bool:
        """Certify the unweighted physical equations at the same local state."""
        if evaluation.traction_continuity_norm > traction_tolerance:
            return False
        if self.dimension == 6 and evaluation.interface_equilibrium_norm > traction_tolerance:
            return False
        return evaluation.kinematic_residual <= kinematic_tolerance

    def constituent_strains(self, q, strain) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        E = np.asarray(strain, dtype=np.float64)
        if E.shape != (3, 3) or not np.all(np.isfinite(E)):
            raise ValueError("global strain must be a finite 3x3 tensor")
        E = 0.5 * (E + E.T)
        q = np.asarray(q, dtype=np.float64)
        if q.shape != (self.dimension,) or not np.all(np.isfinite(q)):
            raise ValueError(f"local q must be a finite vector of length {self.dimension}")
        if self.dimension == 0:
            return E.copy(), E.copy(), np.zeros(3, dtype=np.float64)
        b = q[:3]
        s = q[3:] if self.dimension == 6 else np.zeros(3, dtype=np.float64)
        E_star = E - self.a_gamma * _sym_outer(s, self.n)
        E_y = E_star + self.f_m * _sym_outer(b, self.n)
        E_m = E_star - self.f_y * _sym_outer(b, self.n)
        return E_y, E_m, s

    def evaluate(self, q, strain, damage: float) -> LocalEnergyEvaluation:
        q = np.asarray(q, dtype=np.float64)
        E = np.asarray(strain, dtype=np.float64)
        E = 0.5 * (E + E.T)
        E_y, E_m, s = self.constituent_strains(q, E)
        yarn = self.yarn_law.evaluate(E_y, damage) if self.f_y > self.FRACTION_TOL else None
        matrix = self.matrix_law.evaluate(E_m, damage) if self.f_m > self.FRACTION_TOL else None
        interface = None
        energy = 0.0
        if yarn is not None:
            energy += self.f_y * yarn.energy_density
        if matrix is not None:
            energy += self.f_m * matrix.energy_density
        if self.dimension == 6:
            interface = evaluate_variational_interface(
                self.Q.T @ s, self.z_n, self.interface_params
            )
            energy += self.a_gamma * interface.total_energy

        if self.dimension == 0:
            active = yarn if yarn is not None else matrix
            return LocalEnergyEvaluation(
                q=q.copy(),
                energy_density=float(energy),
                gradient=np.empty(0),
                hessian=np.empty((0, 0)),
                strain_yarn=E_y,
                strain_matrix=E_m,
                yarn=yarn,
                matrix=matrix,
                interface=None,
                traction_continuity=np.zeros(3),
                interface_equilibrium=np.zeros(3),
                kinematic_residual=0.0,
                hessian_symmetry_defect=0.0,
                branch_signature=f"{self.dispatch}:{active.branch_signature}",
            )

        sigma_y = yarn.stress
        sigma_m = matrix.stress
        sigma_bar = self.f_y * sigma_y + self.f_m * sigma_m
        traction_continuity = (sigma_y - sigma_m) @ self.n
        g_b = self.f_y * self.f_m * traction_continuity
        interface_equilibrium = np.zeros(3)
        if self.dimension == 3:
            gradient = g_b
        else:
            traction_global = self.Q @ interface.traction
            interface_equilibrium = traction_global - sigma_bar @ self.n
            g_s = self.a_gamma * interface_equilibrium
            gradient = np.concatenate((g_b, g_s))

        hessian = np.empty((self.dimension, self.dimension), dtype=np.float64)
        for column in range(self.dimension):
            direction = np.zeros(self.dimension, dtype=np.float64)
            direction[column] = 1.0
            db = direction[:3]
            ds = direction[3:] if self.dimension == 6 else np.zeros(3)
            dE_y = self.f_m * _sym_outer(db, self.n) - self.a_gamma * _sym_outer(ds, self.n)
            dE_m = -self.f_y * _sym_outer(db, self.n) - self.a_gamma * _sym_outer(ds, self.n)
            dsigma_y = self.yarn_law.apply_tangent(yarn, dE_y)
            dsigma_m = self.matrix_law.apply_tangent(matrix, dE_m)
            dgb = self.f_y * self.f_m * ((dsigma_y - dsigma_m) @ self.n)
            if self.dimension == 3:
                hessian[:, column] = dgb
            else:
                dt = self.Q @ interface.tangent @ self.Q.T @ ds
                d_sigma_bar = self.f_y * dsigma_y + self.f_m * dsigma_m
                dgs = self.a_gamma * (dt - d_sigma_bar @ self.n)
                hessian[:, column] = np.concatenate((dgb, dgs))

        reconstructed = self.f_y * E_y + self.f_m * E_m + self.a_gamma * _sym_outer(s, self.n)
        kin = float(np.max(np.abs(reconstructed - E)))
        sym_defect = float(np.max(np.abs(hessian - hessian.T)))
        branch = f"{self.dispatch}:{yarn.branch_signature}:{matrix.branch_signature}"
        if interface is not None:
            branch += f":{interface.branch_signature}"
        return LocalEnergyEvaluation(
            q=q.copy(),
            energy_density=float(energy),
            gradient=gradient,
            hessian=hessian,
            strain_yarn=E_y,
            strain_matrix=E_m,
            yarn=yarn,
            matrix=matrix,
            interface=interface,
            traction_continuity=np.asarray(traction_continuity, dtype=np.float64),
            interface_equilibrium=np.asarray(interface_equilibrium, dtype=np.float64),
            kinematic_residual=kin,
            hessian_symmetry_defect=sym_defect,
            branch_signature=branch,
        )

    def energy_density_change(
        self,
        base: LocalEnergyEvaluation,
        trial: LocalEnergyEvaluation,
        *,
        base_damage: float,
        trial_damage: float,
        strain_increment=None,
    ) -> float:
        """Termwise FP64 endpoint-work difference; see lesson L343"""

        if self.yarn_law.split == self.matrix_law.split == "full_scalar":
            dq = trial.q - base.q
            if strain_increment is None:
                strain_increment = self.f_y * (trial.strain_yarn - base.strain_yarn)
                strain_increment += self.f_m * (trial.strain_matrix - base.strain_matrix)
                if self.dimension == 6:
                    strain_increment += self.a_gamma * _sym_outer(dq[3:], self.n)
            return math.fsum(
                self.energy_increment_terms(
                    base, strain_increment, dq, base_damage=base_damage, trial_damage=trial_damage
                )
            )

        def constituent_change(law, before, after, eps_before, eps_after) -> float:
            if before is None and after is None:
                return 0.0
            if before is None or after is None:
                raise ValueError("constituent population changed between energy endpoints")
            g_before = law.degradation.value(base_damage)
            g_after = law.degradation.value(trial_damage)
            dg = law.degradation.difference(base_damage, trial_damage)
            deps = np.asarray(eps_after) - np.asarray(eps_before)
            if before.branch_signature == after.branch_signature:
                dpsi_plus = 0.5 * float(
                    np.tensordot(before.stress_plus + after.stress_plus, deps, axes=2)
                )
                sigma_minus_before = before.stress - g_before * before.stress_plus
                sigma_minus_after = after.stress - g_after * after.stress_plus
                dpsi_minus = 0.5 * float(
                    np.tensordot(sigma_minus_before + sigma_minus_after, deps, axes=2)
                )
            else:
                dpsi_plus = math.fsum((after.psi_plus, -before.psi_plus))
                dpsi_minus = math.fsum((after.psi_minus, -before.psi_minus))
            return math.fsum((dg * before.psi_plus, g_after * dpsi_plus, dpsi_minus))

        yarn_change = constituent_change(
            self.yarn_law,
            base.yarn,
            trial.yarn,
            base.strain_yarn,
            trial.strain_yarn,
        )
        matrix_change = constituent_change(
            self.matrix_law,
            base.matrix,
            trial.matrix,
            base.strain_matrix,
            trial.strain_matrix,
        )
        interface_change = 0.0
        if base.interface is not None or trial.interface is not None:
            if base.interface is None or trial.interface is None:
                raise ValueError("interface population changed between energy endpoints")
            before = base.interface
            after = trial.interface
            sn0, st10, st20 = (float(value) for value in before.separation)
            sn1, st11, st21 = (float(value) for value in after.separation)
            snp0, snp1 = max(sn0, 0.0), max(sn1, 0.0)
            snm0, snm1 = min(sn0, 0.0), min(sn1, 0.0)
            params = self.interface_params
            A0 = params.K_n * snp0**2 + params.K_t * (st10**2 + st20**2)
            dA = params.K_n * (snp1 - snp0) * (snp1 + snp0)
            dA += params.K_t * ((st11 - st10) * (st11 + st10) + (st21 - st20) * (st21 + st20))
            recoverable_change = 0.5 * params.K_n * (snm1 - snm0) * (snm1 + snm0)
            recoverable_change += 0.5 * ((before.z - after.z) * A0 + (1.0 - after.z) * dA)
            dissipation_change = (
                params.Gc
                * (1.0 - params.eta)
                * (after.z - before.z)
                / ((1.0 - params.eta * after.z) * (1.0 - params.eta * before.z))
            )
            interface_change = recoverable_change + dissipation_change
        return math.fsum(
            (
                self.f_y * yarn_change,
                self.f_m * matrix_change,
                self.a_gamma * interface_change,
            )
        )

    def energy_increment_terms(
        self, base, strain_increment, local_increment, *, base_damage, trial_damage
    ):
        """Return local-coordinate work, global strain work, damage work, remainder."""
        if self.yarn_law.split != "full_scalar" or self.matrix_law.split != "full_scalar":
            raise ValueError("increment decomposition requires full-scalar constituent energies")
        de = np.asarray(strain_increment, dtype=np.float64)
        dq = np.asarray(local_increment, dtype=np.float64)
        dd = float(trial_damage) - float(base_damage)
        db = dq[:3] if self.dimension else np.zeros(3)
        ds = dq[3:] if self.dimension == 6 else np.zeros(3)
        remainder = []
        stress = np.zeros((3, 3))
        damage_residual = 0.0
        for fraction, law, state, factor in (
            (self.f_y, self.yarn_law, base.yarn, self.f_m),
            (self.f_m, self.matrix_law, base.matrix, -self.f_y),
        ):
            if state is None:
                continue
            deps = de + factor * _sym_outer(db, self.n) - self.a_gamma * _sym_outer(ds, self.n)
            elastic_work = float(np.sum(state.stress_plus * deps))
            quadratic = 0.5 * float(np.einsum("ij,ijkl,kl", deps, law.C4, deps))
            dg = law.degradation.difference(base_damage, trial_damage)
            if (law.degradation.m, law.degradation.a1, law.degradation.a2, law.degradation.a3) == (
                2.0,
                2.0,
                -0.5,
                0.0,
            ):
                g_remainder = (1.0 - law.degradation.kappa) * dd * dd
            else:
                g_remainder = dg - law.degradation.first(base_damage) * dd
            remainder.extend(
                (
                    fraction * law.degradation.value(base_damage) * quadratic,
                    fraction * dg * (elastic_work + quadratic),
                    fraction * g_remainder * state.psi_plus,
                )
            )
            stress += fraction * state.stress
            damage_residual += fraction * state.damage_residual
        if base.interface is not None:
            remainder.append(
                self.a_gamma
                * interface_energy_remainder(
                    base.interface, self.Q.T @ ds, self.z_n, self.interface_params
                )
            )
        return (
            float(base.gradient @ dq),
            float(np.sum(stress * de)),
            damage_residual * dd,
            math.fsum(remainder),
        )


def _local_branch_margin(problem: LocalLaminateEnergy, state: LocalEnergyEvaluation) -> float:
    margins: list[float] = []
    for constituent in (state.yarn, state.matrix):
        if constituent is not None:
            margins.append(float(constituent.branch_margin))
    if state.interface is not None:
        # Contact-free damaged tie: see lesson L354
        if state.interface.z > 0.0 and "contact" not in state.interface.derivative_kind:
            margins.append(abs(float(state.interface.separation[0])) / problem.interface_params.s0n)
        q = float(state.interface.q)
        if "envelope" not in state.interface.derivative_kind:
            margins.append(abs(q - 1.0 / (1.0 - problem.interface_params.eta * problem.z_n)))
        if q > 1.0 and "envelope" not in state.interface.derivative_kind:
            raw_zhat = (q - 1.0) / (problem.interface_params.eta * q)
            margins.append(abs(raw_zhat - problem.z_n))
            margins.append(abs(raw_zhat - 1.0))
    return min(margins, default=float("inf"))


def _constituent_global_partials(
    problem: LocalLaminateEnergy,
    state: LocalEnergyEvaluation,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, float]:
    stress = np.zeros((3, 3), dtype=np.float64)
    tangent = np.zeros((6, 6), dtype=np.float64)
    damage_residual = 0.0
    mixed = np.zeros((3, 3), dtype=np.float64)
    damage_curvature = 0.0
    for fraction, constituent in (
        (problem.f_y, state.yarn),
        (problem.f_m, state.matrix),
    ):
        if constituent is None:
            continue
        stress += fraction * constituent.stress
        tangent += fraction * constituent.tangent_mandel
        damage_residual += fraction * constituent.damage_residual
        mixed += fraction * constituent.mixed_stress_damage
        damage_curvature += fraction * constituent.damage_curvature
    return stress, tangent, damage_residual, mixed, damage_curvature


def condense_local_energy(
    problem: LocalLaminateEnergy,
    result: LocalEnergyResult,
    *,
    branch_tolerance: float = 1.0e-10,
    factor_tolerance: float = 1.0e-12,
    symmetry_tolerance: float = 1.0e-9,
) -> LocalCondensedDerivatives:
    """Freeze envelope gradient and local Schur factors; globals are ``(E_Mandel[6], d)``."""
    tolerances = (branch_tolerance, factor_tolerance, symmetry_tolerance)
    if not np.all(np.isfinite(tolerances)) or min(tolerances) < 0.0:
        raise ValueError("condensation tolerances must be finite and non-negative")
    state = result.evaluation
    if result.q.shape != (problem.dimension,) or state.q.shape != (problem.dimension,):
        raise ValueError("local result dimension does not match the laminate problem")

    stress, tangent, damage_residual, mixed, damage_curvature = _constituent_global_partials(
        problem, state
    )
    envelope = np.empty(7, dtype=np.float64)
    envelope[:6] = mandel_from_tensor_host(stress)
    envelope[6] = damage_residual
    Hyy = np.zeros((7, 7), dtype=np.float64)
    Hyy[:6, :6] = tangent
    mixed_mandel = mandel_from_tensor_host(mixed)
    Hyy[:6, 6] = mixed_mandel
    Hyy[6, :6] = mixed_mandel
    Hyy[6, 6] = damage_curvature

    # see lesson L347
    dimension = problem.dimension
    Hyq = np.zeros((7, dimension), dtype=np.float64)
    Hqy = np.zeros((dimension, 7), dtype=np.float64)
    if dimension:
        for column in range(dimension):
            direction = np.zeros(dimension, dtype=np.float64)
            direction[column] = 1.0
            db = direction[:3]
            ds = direction[3:] if dimension == 6 else np.zeros(3)
            dE_y = problem.f_m * _sym_outer(db, problem.n) - problem.a_gamma * _sym_outer(
                ds, problem.n
            )
            dE_m = -problem.f_y * _sym_outer(db, problem.n) - problem.a_gamma * _sym_outer(
                ds, problem.n
            )
            dsigma_y = (
                problem.yarn_law.apply_tangent(state.yarn, dE_y)
                if state.yarn is not None
                else np.zeros((3, 3))
            )
            dsigma_m = (
                problem.matrix_law.apply_tangent(state.matrix, dE_m)
                if state.matrix is not None
                else np.zeros((3, 3))
            )
            dsigma = problem.f_y * dsigma_y + problem.f_m * dsigma_m
            dr = 0.0
            if state.yarn is not None:
                dr += problem.f_y * float(
                    np.tensordot(state.yarn.mixed_stress_damage, dE_y, axes=2)
                )
            if state.matrix is not None:
                dr += problem.f_m * float(
                    np.tensordot(state.matrix.mixed_stress_damage, dE_m, axes=2)
                )
            Hyq[:6, column] = mandel_from_tensor_host(dsigma)
            Hyq[6, column] = dr

        for column in range(6):
            dE = tensor_from_mandel_host(np.eye(6)[column])
            dsigma_y = (
                problem.yarn_law.apply_tangent(state.yarn, dE)
                if state.yarn is not None
                else np.zeros((3, 3))
            )
            dsigma_m = (
                problem.matrix_law.apply_tangent(state.matrix, dE)
                if state.matrix is not None
                else np.zeros((3, 3))
            )
            dbg = problem.f_y * problem.f_m * ((dsigma_y - dsigma_m) @ problem.n)
            if dimension == 3:
                Hqy[:, column] = dbg
            else:
                d_sigma_bar = problem.f_y * dsigma_y + problem.f_m * dsigma_m
                dsg = -problem.a_gamma * (d_sigma_bar @ problem.n)
                Hqy[:, column] = np.concatenate((dbg, dsg))
        mixed_y = state.yarn.mixed_stress_damage if state.yarn is not None else np.zeros((3, 3))
        mixed_m = state.matrix.mixed_stress_damage if state.matrix is not None else np.zeros((3, 3))
        dbg = problem.f_y * problem.f_m * ((mixed_y - mixed_m) @ problem.n)
        if dimension == 3:
            Hqy[:, 6] = dbg
        else:
            d_sigma_bar = problem.f_y * mixed_y + problem.f_m * mixed_m
            dsg = -problem.a_gamma * (d_sigma_bar @ problem.n)
            Hqy[:, 6] = np.concatenate((dbg, dsg))

    mixed_defect = float(np.max(np.abs(Hyq.T - Hqy))) if dimension else 0.0
    Hqq = np.asarray(state.hessian, dtype=np.float64)
    Hqq = 0.5 * (Hqq + Hqq.T)
    minimum_curvature = float(np.linalg.eigvalsh(Hqq)[0]) if dimension else float("inf")
    branch_margin = _local_branch_margin(problem, state)

    status = "valid"
    converged_statuses = {"converged", "pure_yarn", "pure_matrix"}
    if result.status not in converged_statuses:
        status = "local_not_converged"
    elif branch_margin <= branch_tolerance:
        status = "local_reduced_nonsmooth"
    elif dimension and mixed_defect > symmetry_tolerance * max(1.0, float(np.max(np.abs(Hyq)))):
        status = "local_mixed_derivative_mismatch"

    factor = None
    if status == "valid" and dimension:
        scale = max(1.0, float(np.linalg.norm(Hqq, ord=2)))
        if minimum_curvature <= factor_tolerance * scale:
            status = "local_condensation_singular"
        else:
            try:
                factor = np.linalg.cholesky(Hqq)
            except np.linalg.LinAlgError:
                status = "local_condensation_singular"
        if status == "valid" and state.interface is not None:
            for alternative in state.interface.generalized_tangents:
                limit_hessian = Hqq.copy()
                limit_hessian[3:, 3:] += (
                    problem.a_gamma
                    * problem.Q
                    @ (alternative - state.interface.tangent)
                    @ problem.Q.T
                )
                limit_scale = max(1.0, float(np.linalg.norm(limit_hessian, ord=2)))
                if float(np.linalg.eigvalsh(limit_hessian)[0]) <= factor_tolerance * limit_scale:
                    status = "local_condensation_singular"
                    factor = None
                    break
    return LocalCondensedDerivatives(
        status=status,
        branch_signature=state.branch_signature,
        branch_margin=float(branch_margin),
        factor_valid=status == "valid",
        free_local_dimension=dimension,
        envelope_gradient=envelope,
        global_partial_hessian=Hyy,
        global_local_coupling=Hyq,
        local_hessian=Hqq,
        local_cholesky=factor,
        mixed_symmetry_defect=mixed_defect,
        minimum_local_curvature=minimum_curvature,
    )


def minimize_local_energy(
    problem: _LocalEnergyProblem,
    strain,
    damage: float,
    *,
    q0=None,
    gradient_tol: float = 1.0e-8,
    traction_tol: float = 1.0e-8,
    kinematic_tol: float = 1.0e-12,
    curvature_tol: float = 1.0e-10,
    initial_radius: float = 5.0e-2,
    maximum_radius: float = 1.0,
    max_iterations: int = 40,
    max_rejections: int = 8,
) -> LocalEnergyResult:
    """Minimize a small local energy with a dense indefinite trust region (no curvature floor)."""

    if q0 is None:
        q = (
            problem.deterministic_seed()
            if hasattr(problem, "deterministic_seed")
            else np.zeros(problem.dimension, dtype=np.float64)
        )
    else:
        q = np.asarray(q0, dtype=np.float64).copy()
    if q.shape != (problem.dimension,) or not np.all(np.isfinite(q)):
        raise ValueError(f"q0 must be a finite vector of length {problem.dimension}")
    if problem.dimension == 0:
        evaluation = problem.evaluate(q, strain, damage)
        return LocalEnergyResult(
            status=evaluation.branch_signature.split(":", 1)[0],
            q=q,
            evaluation=evaluation,
            iterations=0,
            accepted_trials=0,
            rejected_trials=0,
            gradient_norm=0.0,
            scaled_gradient_norm=0.0,
            traction_continuity_norm=evaluation.traction_continuity_norm,
            interface_equilibrium_norm=evaluation.interface_equilibrium_norm,
            kinematic_residual=evaluation.kinematic_residual,
            min_eigenvalue=np.inf,
            trust_radius=0.0,
        )
    radius = float(initial_radius)
    if not (0.0 < radius <= maximum_radius):
        raise ValueError("trust radii must satisfy 0 < initial_radius <= maximum_radius")
    tolerances = (gradient_tol, traction_tol, kinematic_tol, curvature_tol)
    if not np.all(np.isfinite(tolerances)) or min(tolerances) < 0.0:
        raise ValueError("local convergence tolerances must be finite and non-negative")
    if hasattr(problem, "coordinate_scale"):
        coordinate_scale = np.asarray(problem.coordinate_scale(strain), dtype=np.float64)
    else:
        coordinate_scale = np.ones(problem.dimension, dtype=np.float64)
    if (
        coordinate_scale.shape != (problem.dimension,)
        or not np.all(np.isfinite(coordinate_scale))
        or np.any(coordinate_scale <= 0.0)
    ):
        raise ValueError("local coordinate scales must be finite and positive")
    accepted = 0
    rejected = 0
    evaluation = problem.evaluate(q, strain, damage)
    min_eig = -np.inf
    status = "budget"
    iteration = 0
    for step in range(1, int(max_iterations) + 1):
        iteration = step
        g = evaluation.gradient
        H = evaluation.hessian
        if not np.all(np.isfinite(g)) or not np.all(np.isfinite(H)):
            status = "local_condensation_singular"
            break
        if evaluation.hessian_symmetry_defect > 1.0e-8 * max(1.0, np.max(np.abs(H))):
            status = "local_condensation_singular"
            break
        g_scaled = coordinate_scale * g
        H_scaled = coordinate_scale[:, None] * H * coordinate_scale[None, :]
        Hs = 0.5 * (H_scaled + H_scaled.T)
        try:
            eigenvalues, eigenvectors = np.linalg.eigh(Hs)
        except np.linalg.LinAlgError:
            status = "local_condensation_singular"
            break
        min_eig = float(eigenvalues[0])
        scaled_gradient_passes = float(np.linalg.norm(g_scaled)) <= gradient_tol
        if hasattr(problem, "stationarity_passes"):
            physical_gates_pass = problem.stationarity_passes(
                evaluation,
                traction_tolerance=traction_tol,
                kinematic_tolerance=kinematic_tol,
            )
        else:
            physical_gates_pass = True
        if scaled_gradient_passes and physical_gates_pass and min_eig >= -curvature_tol:
            status = "converged"
            break

        if min_eig < -curvature_tol:
            p = radius * eigenvectors[:, 0]
            if float(g_scaled @ p) > 0.0:
                p = -p
        else:
            try:
                p = -np.linalg.solve(Hs, g_scaled)
            except np.linalg.LinAlgError:
                status = "local_condensation_singular"
                break
            pnorm = float(np.linalg.norm(p))
            if pnorm > radius:
                p *= radius / pnorm

        accepted_this_iteration = False
        for _ in range(int(max_rejections)):
            predicted = -float(g_scaled @ p) - 0.5 * float(p @ Hs @ p)
            if not np.isfinite(predicted) or predicted <= 0.0:
                radius *= 0.25
                rejected += 1
                p *= 0.25
                continue
            trial = problem.evaluate(q + coordinate_scale * p, strain, damage)
            if isinstance(problem, LocalLaminateEnergy):
                actual = -problem.energy_density_change(
                    evaluation,
                    trial,
                    base_damage=damage,
                    trial_damage=damage,
                    strain_increment=np.zeros((3, 3)),
                )
            else:
                actual = evaluation.energy_density - trial.energy_density
            rho = actual / predicted
            if np.isfinite(rho) and rho > 0.1:
                q = q + coordinate_scale * p
                evaluation = trial
                accepted += 1
                accepted_this_iteration = True
                if rho > 0.75 and np.linalg.norm(p) >= 0.9 * radius:
                    radius = min(2.0 * radius, maximum_radius)
                break
            rejected += 1
            radius *= 0.25
            p *= 0.25
        if not accepted_this_iteration:
            status = "local_negative_curvature" if min_eig < -curvature_tol else "budget"
            break
    else:
        iteration = int(max_iterations)

    final_gnorm = float(np.linalg.norm(evaluation.gradient))
    final_scaled_gnorm = float(np.linalg.norm(coordinate_scale * evaluation.gradient))
    if evaluation.hessian.size:
        final_hessian = coordinate_scale[:, None] * evaluation.hessian * coordinate_scale[None, :]
        final_min_eig = float(np.linalg.eigvalsh(0.5 * (final_hessian + final_hessian.T))[0])
    else:
        final_min_eig = np.inf
    return LocalEnergyResult(
        status=status,
        q=q.copy(),
        evaluation=evaluation,
        iterations=iteration,
        accepted_trials=accepted,
        rejected_trials=rejected,
        gradient_norm=final_gnorm,
        scaled_gradient_norm=final_scaled_gnorm,
        traction_continuity_norm=evaluation.traction_continuity_norm,
        interface_equilibrium_norm=evaluation.interface_equilibrium_norm,
        kinematic_residual=evaluation.kinematic_residual,
        min_eigenvalue=final_min_eig,
        trust_radius=radius,
    )
