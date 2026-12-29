"""tifem: Taichi finite-element framework (TL/UL mechanics, phase-field fracture, GTN, heat).

Solvers come from ``tisolvers`` and constitutive laws from ``ticonstit``; strains are
tensorial throughout (see ``IS_ENG_CONVENTION``) and Voigt order is ``VOIGT_ORDER``.
"""

from importlib import metadata as _metadata

try:
    __version__ = _metadata.version("nw-tifem")
except _metadata.PackageNotFoundError:
    # A source tree that is only on the path has no installed metadata.
    __version__ = "0+unknown"

# Shear factor conventions: Element IS_ENG=0.5 (tensorial, default) pairs with
# ticonstit is_eng=2; IS_ENG=1.0 (engineering) pairs with is_eng=1. Either pair
# gives G*gamma_12 in the stiffness; tifem uses the tensorial pair throughout.
IS_ENG_CONVENTION: dict = {
    "tifem_element": {
        "tensorial": 0.5,
        "engineering": 1.0,
        "default": 0.5,
        "description": (
            "Shear factor in B-matrix rows. 0.5 for tensorial strain (ε_12), "
            "1.0 for engineering strain (γ_12 = 2*ε_12)."
        ),
    },
    "ticonstit": {
        "tensorial": 2,
        "engineering": 1,
        "default": 2,
        "description": (
            "Shear multiplier on stiffness matrix off-diagonal block. "
            "is_eng=2 for tensorial strain input, is_eng=1 for engineering strain input."
        ),
    },
    "project_standard": "tensorial",
    "consistency_note": (
        "TiFEM Element IS_ENG=0.5 pairs with ticonstit is_eng=2 (both tensorial). "
        "TiFEM Element IS_ENG=1.0 pairs with ticonstit is_eng=1 (both engineering)."
    ),
}

# Voigt index -> (i, j): 0 (0,0), 1 (1,1), 2 (2,2), 3 (0,1), 4 (0,2), 5 (1,2); matches
# ticonstit and tifem.utils.math_utils.to_voigt. Use this rather than hard-coded indices.
VOIGT_ORDER: tuple[str, ...] = ("xx", "yy", "zz", "xy", "xz", "yz")

# Silence the Taichi import banner before any submodule imports taichi;
# set ENABLE_TAICHI_HEADER_PRINT=True beforehand to keep it.
import os as _os

_os.environ.setdefault("ENABLE_TAICHI_HEADER_PRINT", "False")
del _os

# Raises ImportError unless exactly one of taichi / nw-engine is installed;
# it must run before any import of Taichi.
from . import _taichi_backend

# isort: split

from . import (
    Elements,
    FE_integrators,
    IOPost,
    LinOps,
    MatrixOps,
    Mesh,
    Ref_elements,
    Sim_managers,
    Time_integration,
    bc_loads,
    utils,
)

__all__ = [
    "IS_ENG_CONVENTION",
    "VOIGT_ORDER",
    "Elements",
    "FE_integrators",
    "IOPost",
    "LinOps",
    "MatrixOps",
    "Mesh",
    "Ref_elements",
    "Sim_managers",
    "Time_integration",
    "bc_loads",
    "utils",
]
