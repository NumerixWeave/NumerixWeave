"""Cahn-Hilliard conserved phase-field model, ``dc/dt = div(M grad mu)`` (protocol stub).

Instantiable so it satisfies ``ConservedPFModel``; every method raises
``NotImplementedError``. Reference: Cahn & Hilliard, J. Chem. Phys. 28 (1958) 258.
"""

from __future__ import annotations

from typing import Any

_REFERENCE = (
    "Cahn-Hilliard 1958 conserved phase-field model "
    "(J. Chem. Phys. 28, 258-267) — not implemented yet."
)


class CahnHilliardModel:
    """Cahn-Hilliard stub; ``n_phases`` counts conserved order parameters. Methods raise."""

    def __init__(self, dtype: type = float) -> None:
        self.dtype = dtype
        self.n_phases = 1

    def free_energy(self, phis: Any, c_i: Any, T: Any) -> Any:
        raise NotImplementedError(_REFERENCE)

    def gibbs_simplex_project(self, phis: Any, M: Any) -> Any:
        raise NotImplementedError(_REFERENCE)

    def chemical_potential(self, phis: Any, c_i: Any, T: Any) -> Any:
        raise NotImplementedError(_REFERENCE)


__all__ = ["CahnHilliardModel"]
