"""tipf: multi-phase, multi-species phase-field simulator on Taichi.

Finite-difference discretization with explicit, IMEX and implicit time stepping.
"""

__version__ = "0.1.3"

# Raises ImportError unless exactly one of taichi / nw-engine is installed;
# it must run before any import of Taichi.
from . import _taichi_backend
