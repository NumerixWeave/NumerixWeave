"""tiFFT: Taichi/PyTorch FFT-Galerkin framework for micromechanics and homogenization.

Subpackages: IOPost, Math, Operators, PreCond, SimManager, Utils. Constitutive
laws come from ``ticonstit`` and iterative solvers from ``tisolvers``.
"""

__version__ = "0.3.1"

# Raises ImportError unless exactly one of taichi / nw-engine is installed;
# it must run before any import of Taichi.
from . import _taichi_backend

# isort: split

from . import IOPost, Math, Operators, PreCond, SimManager, Utils

__all__ = [
    "IOPost",
    "Math",
    "Operators",
    "PreCond",
    "SimManager",
    "Utils",
]
