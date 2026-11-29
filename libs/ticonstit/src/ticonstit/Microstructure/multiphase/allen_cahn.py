"""Allen-Cahn non-conserved phase-field model, ``dphi/dt = -M dF/dphi`` (protocol stub).

Instantiable so it satisfies ``NonConservedPFModel``; every method raises
``NotImplementedError``. Reference: Allen & Cahn, Acta Metall. 27 (1979) 1085.
"""

from __future__ import annotations

from typing import Any

_REFERENCE = (
    "Allen-Cahn 1979 non-conserved phase-field model "
    "(Acta Metall. 27, 1085-1095) — not implemented yet."
)


class AllenCahnModel:
    """Single-order-parameter Allen-Cahn stub (``n_phases = 1``); methods raise."""

    def __init__(self, dtype: type = float) -> None:
        self.dtype = dtype
        self.n_phases = 1

    def free_energy(self, phis: Any, c_i: Any, T: Any) -> Any:
        raise NotImplementedError(_REFERENCE)

    def gibbs_simplex_project(self, phis: Any, M: Any) -> Any:
        raise NotImplementedError(_REFERENCE)

    def functional_derivative_F_phi(self, phis: Any, lap_i: Any, phase_idx: Any) -> Any:
        raise NotImplementedError(_REFERENCE)


__all__ = ["AllenCahnModel"]
