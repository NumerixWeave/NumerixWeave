"""Sub-solvers used by :class:`MacroStrainStrategy`: staggered phase field and J-FFT mechanics."""

from __future__ import annotations

from tifft.Sim_managers.strategies.sub_solvers.linear_elastic_jfft import (
    LinearElasticJFFTSubSolver,
)
from tifft.Sim_managers.strategies.sub_solvers.phase_field import PFFSubSolver

__all__ = ["LinearElasticJFFTSubSolver", "PFFSubSolver"]
