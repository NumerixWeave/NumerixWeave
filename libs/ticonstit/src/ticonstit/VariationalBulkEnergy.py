"""Host-reference small-strain constituent energies with damage degradation.

Stress, drive and Hessians are all derived from one scalar potential; the
device batch in ``VariationalBulkEnergyDevice`` uses these formulas as its oracle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .PFF.ModalAmorDamage import (
    mandel_from_tensor_host,
    modal_amor_closed_flags_host,
    modal_amor_split_host,
    tensor_from_mandel_host,
)
from .PFF.UniPF_Frac import ddomega_host, domega_host, omega_host
from .utils.elastic_tensor import (
    contract_C4,
    isotropic_C4_from_KG,
    modal_amor_basis_from_c4,
    tensor4_to_mandel,
    validate_minor_major_symmetry,
    validate_spd_mandel,
)

EnergySplit = Literal["full_scalar", "isotropic_amor", "modal_amor"]


@dataclass(frozen=True)
class DegradationParameters:
    kappa: float
    m: float
    a1: float
    a2: float
    a3: float

    def __post_init__(self) -> None:
        values = (self.kappa, self.m, self.a1, self.a2, self.a3)
        if not np.all(np.isfinite(values)):
            raise ValueError("degradation parameters must be finite")
        if not (0.0 <= self.kappa < 1.0):
            raise ValueError("kappa must lie in [0, 1)")

    def value(self, damage: float) -> float:
        return float(
            self.kappa + (1.0 - self.kappa) * omega_host(damage, self.m, self.a1, self.a2, self.a3)
        )

    def first(self, damage: float) -> float:
        return float((1.0 - self.kappa) * domega_host(damage, self.m, self.a1, self.a2, self.a3))

    def second(self, damage: float) -> float:
        return float((1.0 - self.kappa) * ddomega_host(damage, self.m, self.a1, self.a2, self.a3))

    def difference(self, base_damage: float, trial_damage: float) -> float:
        """Cancellation-resistant ``g(trial)-g(base)`` for energy differences."""
        base = float(base_damage)
        trial = float(trial_damage)
        if not np.isfinite((base, trial)).all():
            raise ValueError("damage endpoints must be finite")
        if (self.m, self.a1, self.a2, self.a3) == (2.0, 2.0, -0.5, 0.0):
            # The rational denominator is identically one for quadratic AT1.
            omega_change = (base - trial) * (2.0 - base - trial)
        else:
            omega_change = float(
                omega_host(trial, self.m, self.a1, self.a2, self.a3)
                - omega_host(base, self.m, self.a1, self.a2, self.a3)
            )
        return (1.0 - self.kappa) * omega_change


@dataclass(frozen=True)
class ConstituentEnergyState:
    energy_density: float
    psi_plus: float
    psi_minus: float
    stress: np.ndarray
    stress_plus: np.ndarray
    tangent_mandel: np.ndarray
    damage_residual: float
    damage_curvature: float
    mixed_stress_damage: np.ndarray
    branch_signature: str
    branch_margin: float


def _sym33(value, name: str) -> np.ndarray:
    tensor = np.asarray(value, dtype=np.float64)
    if tensor.shape != (3, 3) or not np.all(np.isfinite(tensor)):
        raise ValueError(f"{name} must be a finite 3x3 tensor")
    return 0.5 * (tensor + tensor.T)


class VariationalConstituentEnergy:
    """One immutable elastic potential and its damage derivatives."""

    def __init__(
        self,
        C4,
        degradation: DegradationParameters,
        *,
        split: EnergySplit,
        bulk_modulus: float | None = None,
        shear_modulus: float | None = None,
    ) -> None:
        C = np.asarray(C4, dtype=np.float64)
        validate_minor_major_symmetry(C)
        validate_spd_mandel(C)
        self.C4 = C.copy()
        self.C_mandel = tensor4_to_mandel(C)
        self.degradation = degradation
        self.split = split
        self.K = None
        self.mu = None
        self.modal_basis = None
        if split == "isotropic_amor":
            if bulk_modulus is None or shear_modulus is None:
                raise ValueError("isotropic_amor requires bulk_modulus and shear_modulus")
            if not np.isfinite(bulk_modulus) or not np.isfinite(shear_modulus):
                raise ValueError("isotropic moduli must be finite")
            if bulk_modulus <= 0.0 or shear_modulus <= 0.0:
                raise ValueError("isotropic moduli must be positive")
            self.K = float(bulk_modulus)
            self.mu = float(shear_modulus)
            isotropic_C4 = isotropic_C4_from_KG(self.K, self.mu)
            coefficient_scale = max(1.0, float(np.max(np.abs(isotropic_C4))))
            if not np.allclose(
                self.C4,
                isotropic_C4,
                rtol=5.0e-13,
                atol=5.0e-13 * coefficient_scale,
            ):
                raise ValueError(
                    "isotropic_amor requires C4 to match the supplied "
                    "bulk_modulus and shear_modulus"
                )
        elif split == "modal_amor":
            self.modal_basis = modal_amor_basis_from_c4(C)
        elif split != "full_scalar":
            raise ValueError(f"unsupported energy split {split!r}")

    def evaluate(self, strain, damage: float) -> ConstituentEnergyState:
        eps = _sym33(strain, "strain")
        d = float(damage)
        if not np.isfinite(d) or not (0.0 <= d <= 1.0):
            raise ValueError("damage must be finite and lie in [0, 1]")
        g = self.degradation.value(d)
        gp = self.degradation.first(d)
        gpp = self.degradation.second(d)

        if self.split == "full_scalar":
            sigma_plus = contract_C4(self.C4, eps)
            psi_plus = 0.5 * float(np.tensordot(eps, sigma_plus, axes=2))
            psi_minus = 0.0
            stress = g * sigma_plus
            tangent = g * self.C_mandel
            branch = "full_scalar"
            branch_margin = float("inf")
        elif self.split == "isotropic_amor":
            trace = float(np.trace(eps))
            dev = eps - trace * np.eye(3) / 3.0
            trace_plus = max(trace, 0.0)
            trace_minus = min(trace, 0.0)
            sigma_plus = self.K * trace_plus * np.eye(3) + 2.0 * self.mu * dev
            sigma_minus = self.K * trace_minus * np.eye(3)
            psi_plus = 0.5 * self.K * trace_plus**2 + self.mu * float(
                np.tensordot(dev, dev, axes=2)
            )
            psi_minus = 0.5 * self.K * trace_minus**2
            stress = g * sigma_plus + sigma_minus
            volumetric_weight = g if trace > 0.0 else 1.0
            P_vol = np.zeros((6, 6), dtype=np.float64)
            P_vol[:3, :3] = 1.0
            h = np.array((1.0, 1.0, 1.0, 0.0, 0.0, 0.0))
            P_dev = np.eye(6) - np.outer(h, h) / 3.0
            tangent = volumetric_weight * self.K * P_vol + g * 2.0 * self.mu * P_dev
            branch = "amor_tension" if trace > 0.0 else "amor_compression"
            branch_margin = abs(trace)
        else:
            stress, tangent, psi_plus, psi_minus = modal_amor_split_host(self.modal_basis, eps, g)
            intact_stress, _t, _pp, _pm = modal_amor_split_host(self.modal_basis, eps, 1.0)
            protected_stress, _t, _pp, _pm = modal_amor_split_host(self.modal_basis, eps, 0.0)
            sigma_plus = intact_stress - protected_stress
            closed = modal_amor_closed_flags_host(self.modal_basis, eps)
            closed_mask = sum((1 << index) for index, flag in enumerate(closed) if flag)
            branch = f"modal_amor_closed_0b{closed_mask:06b}"
            coefficients = np.asarray(self.modal_basis.weighted_modes) @ mandel_from_tensor_host(
                eps
            )
            traces = np.asarray(self.modal_basis.traces)
            branch_margin = min(
                abs(float(traces[index] * coefficients[index]))
                for index in self.modal_basis.traceful_indices
            )

        energy = g * psi_plus + psi_minus
        return ConstituentEnergyState(
            energy_density=float(energy),
            psi_plus=float(psi_plus),
            psi_minus=float(psi_minus),
            stress=np.asarray(stress, dtype=np.float64),
            stress_plus=np.asarray(sigma_plus, dtype=np.float64),
            tangent_mandel=np.asarray(tangent, dtype=np.float64),
            damage_residual=gp * float(psi_plus),
            damage_curvature=gpp * float(psi_plus),
            mixed_stress_damage=gp * np.asarray(sigma_plus, dtype=np.float64),
            branch_signature=branch,
            branch_margin=float(branch_margin),
        )

    @staticmethod
    def apply_tangent(state: ConstituentEnergyState, direction) -> np.ndarray:
        deps = _sym33(direction, "direction")
        return tensor_from_mandel_host(state.tangent_mandel @ mandel_from_tensor_host(deps))
