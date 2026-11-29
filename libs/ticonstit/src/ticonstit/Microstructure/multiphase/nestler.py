"""Nestler-Wheeler N-phase Allen-Cahn model (stub; Comput. Phys. Commun. 147, 2002).

``NestlerModel`` satisfies the ``MultiphaseNonConservedPF`` protocol by duck typing;
construction succeeds, every method raises ``NotImplementedError``. Not implemented yet.
"""

from __future__ import annotations

from typing import Any

_REFERENCE = (
    "Nestler-Wheeler 2002 multiphase Allen-Cahn model "
    "(Comput. Phys. Commun. 147, 230-233) — not implemented yet."
)


class NestlerModel:
    """N-phase Allen-Cahn model after Nestler-Wheeler 2002 (stub; methods raise)."""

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


__all__ = ["NestlerModel"]
