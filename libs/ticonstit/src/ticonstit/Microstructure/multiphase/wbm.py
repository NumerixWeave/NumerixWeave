"""Wheeler-Boettinger-McFadden binary-alloy phase-field model (stub; PRE 47, 1993).

``WBMModel`` satisfies ``BinaryNonConservedPF`` and ``ConcentrationCouplingMixin``
by duck typing; construction succeeds, every method raises ``NotImplementedError``.
Not implemented yet. Solid and liquid share one concentration ``c`` with
``f = h(phi) f_s(c) + (1 - h(phi)) f_l(c)``.
"""

from __future__ import annotations

from typing import Any

_REFERENCE = (
    "WBM 1993 binary-alloy phase-field model "
    "(Wheeler-Boettinger-McFadden, Phys. Rev. E 47, 1893-1909) "
    "— not implemented yet."
)


class WBMModel:
    """Binary-alloy Allen-Cahn model after WBM 1993 (stub; always 2 phases, methods raise)."""

    N_PHASES: int = 2

    def __init__(self, dtype: type = float) -> None:
        self.dtype = dtype
        self.n_phases = self.N_PHASES

    def free_energy(self, phis: Any, c_i: Any, T: Any) -> Any:
        raise NotImplementedError(_REFERENCE)

    def gibbs_simplex_project(self, phis: Any, M: Any) -> Any:
        raise NotImplementedError(_REFERENCE)

    def functional_derivative_F_phi(self, phis: Any, lap_i: Any, phase_idx: Any) -> Any:
        raise NotImplementedError(_REFERENCE)

    def partition_concentrations(self, phis: Any, c: Any, T: Any) -> Any:
        raise NotImplementedError(_REFERENCE)

    def equilibrium_concentration(self, T: Any) -> Any:
        raise NotImplementedError(_REFERENCE)

    def mobility_correction(self, T: Any, c_i: Any, c_eq: Any) -> Any:
        raise NotImplementedError(_REFERENCE)

    def antitrapping(self, phis: Any, c_i: Any, phis_rates: Any, grad_phi_i: Any) -> Any:
        raise NotImplementedError(_REFERENCE)


__all__ = ["WBMModel"]
