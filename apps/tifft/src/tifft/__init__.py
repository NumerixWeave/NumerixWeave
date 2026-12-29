"""tiFFT: Taichi/PyTorch FFT-Galerkin framework for micromechanics and homogenization.

Subpackages: IOPost, Math, Operators, PreCond, SimManager, Utils. Constitutive
laws come from ``ticonstit`` and iterative solvers from ``tisolvers``.
"""

from importlib import metadata as _metadata

try:
    __version__ = _metadata.version("nw-tifft")
except _metadata.PackageNotFoundError:
    # A source tree that is only on the path has no installed metadata.
    __version__ = "0+unknown"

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
