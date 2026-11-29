"""Build a configured :class:`GOps` Green operator from :class:`FFTSolverConfig` and grid metadata.

Entry point: :meth:`OperatorFactory.build`. Schema scheme names are lowercase
(``'standard'``, ``'rotated'``, ``'fd'``, ``'central'``); :class:`GOps` expects TitleCase,
so the factory translates. ``formulation='finite_strain'`` selects the non-symmetric
``Ĝ_ijlm = δ_im ξ_j conj(ξ_l)/|ξ|²`` operator on the full 3×3 ``F`` DOF.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import taichi as ti

from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import FFTSolverConfig

if TYPE_CHECKING:
    from tifft.Sim_managers.factories.grid_factory import GridMetadata


_SCHEME_TO_TITLECASE: dict[str, str] = {
    "standard": "Standard",
    "rotated": "Rotated",
    "fd": "FD",
    "central": "Central",
}


def _to_titlecase(scheme: str) -> str:
    try:
        return _SCHEME_TO_TITLECASE[scheme]
    except KeyError as exc:
        raise ValueError(
            f"Unknown FFT scheme {scheme!r}; expected one of {sorted(_SCHEME_TO_TITLECASE)}."
        ) from exc


class OperatorFactory:
    """Build a :class:`GOps` Green-operator from typed configs."""

    @staticmethod
    def build(
        cfg: FFTSolverConfig,
        grid: GridMetadata,
        nphases: int,
        default_fp: ti.DataType = ti.f64,
        formulation: Literal["small_strain", "finite_strain"] = "small_strain",
    ) -> GOps:
        """Construct GOps with the configured mechanical and phase-field frequency schemes.

        Args:
            formulation: ``'small_strain'`` (symmetric Green operator) or ``'finite_strain'``
                (non-symmetric, 9-component ``F`` DOF).
        """
        if formulation not in ("small_strain", "finite_strain"):
            raise ValueError(
                f"OperatorFactory.build: unknown formulation {formulation!r}; "
                "expected 'small_strain' or 'finite_strain'."
            )

        freq_titlecase = _to_titlecase(cfg.mechanical_scheme)
        phase_titlecase = _to_titlecase(cfg.phase_field_scheme)

        sx, sy, sz = grid.spacing
        anisotropic = not (sx == sy == sz)
        # Isotropic grids pass a scalar dx (bit-identical); anisotropic grids pass (dx, dy, dz).
        dx = sx if not anisotropic else grid.spacing

        return GOps(
            dims=grid.dims,
            nphases=nphases,
            dx=dx,
            freq=freq_titlecase,
            Lap_freq=phase_titlecase,
            ndim=3,
            default_fp=default_fp,
            nyquist=cfg.nyquist,
            formulation=formulation,
        )
