"""Steinbach grand-potential multiphase model (stub; MSMSE 17, 073001, 2009).

``SteinbachModel`` satisfies ``MultiphaseNonConservedPF`` and
``ConcentrationCouplingMixin`` by duck typing; construction succeeds, every method
raises ``NotImplementedError``. Not implemented yet; it is driven by the grand
potential ``omega(T, mu_i)`` instead of the free energy ``F(T, c_i)`` used by KKS.
"""

from __future__ import annotations

from typing import Any

_REFERENCE = (
    "Steinbach 2009 grand-potential multiphase model "
    "(Model. Simul. Mater. Sci. Eng. 17, 073001) — not implemented yet."
)


class SteinbachModel:
    """Grand-potential N-phase model after Steinbach 2009 (stub; methods raise)."""

    def __init__(self, dtype: type = float, n_phases: int = 2) -> None:
        self.dtype = dtype
        self.n_phases = n_phases

    def free_energy(self, phis: Any, c_i: Any, T: Any) -> Any:
        raise NotImplementedError(_REFERENCE)

    def gibbs_simplex_project(self, phis: Any, M: Any) -> Any:
        raise NotImplementedError(_REFERENCE)

    def functional_derivative_F_phi(self, phis: Any, lap_i: Any, phase_idx: Any) -> Any:
        raise NotImplementedError(_REFERENCE)

    def driving_force(self, phis: Any, c_i: Any, T: Any) -> Any:
        raise NotImplementedError(_REFERENCE)

    def partition_concentrations(self, phis: Any, c: Any, T: Any) -> Any:
        raise NotImplementedError(_REFERENCE)

    def equilibrium_concentration(self, T: Any) -> Any:
        raise NotImplementedError(_REFERENCE)

    def mobility_correction(self, T: Any, c_i: Any, c_eq: Any) -> Any:
        raise NotImplementedError(_REFERENCE)

    def antitrapping(self, phis: Any, c_i: Any, phis_rates: Any, grad_phi_i: Any) -> Any:
        raise NotImplementedError(_REFERENCE)


__all__ = ["SteinbachModel"]
