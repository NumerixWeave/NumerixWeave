"""tipf: multi-phase, multi-species phase-field simulator on Taichi.

Finite-difference discretization with explicit, IMEX and implicit time stepping.
"""

from importlib import metadata as _metadata

try:
    __version__ = _metadata.version("nw-tipf")
except _metadata.PackageNotFoundError:
    # A source tree that is only on the path has no installed metadata.
    __version__ = "0+unknown"

# Raises ImportError unless exactly one of taichi / nw-engine is installed;
# it must run before any import of Taichi.
from . import _taichi_backend
