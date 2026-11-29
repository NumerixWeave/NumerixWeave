"""AT1 / AT2 variants of :class:`PFCZMSeederFFT` (same FFT machinery, other law).

AT1: ``alpha(d) = d``, ``c_alpha = 8/3``; AT2: ``alpha(d) = d^2``, ``c_alpha = 2``;
both use ``omega(d) = (1 - d)^2``.
"""

from __future__ import annotations

from typing import Any

from .contracts import at1_params, at2_params
from .pf_czm import PFCZMSeederFFT
from .quality import PFCZMSeedingResult


class PFAT1SeederFFT(PFCZMSeederFFT):
    """PF seeder for the AT1 model (linear dissipation, irreversible threshold)."""

    def __init__(self, **kwargs: Any) -> None:
        if kwargs.get("law") is None:
            c_alpha = float(kwargs.pop("c_alpha", 8.0 / 3.0))
            kwargs["law"] = at1_params(
                Gf=float(kwargs["Gf"]), ell0=float(kwargs["ell0"]), c_alpha=c_alpha
            )
        super().__init__(**kwargs)


class PFAT2SeederFFT(PFCZMSeederFFT):
    """PF seeder for the AT2 model (quadratic dissipation, no elastic threshold)."""

    def __init__(self, **kwargs: Any) -> None:
        if kwargs.get("law") is None:
            c_alpha = float(kwargs.pop("c_alpha", 2.0))
            kwargs["law"] = at2_params(
                Gf=float(kwargs["Gf"]), ell0=float(kwargs["ell0"]), c_alpha=c_alpha
            )
        super().__init__(**kwargs)


PFAT1SeedingResult = PFCZMSeedingResult
PFAT2SeedingResult = PFCZMSeedingResult

__all__ = [
    "PFAT1SeederFFT",
    "PFAT1SeedingResult",
    "PFAT2SeederFFT",
    "PFAT2SeedingResult",
]
