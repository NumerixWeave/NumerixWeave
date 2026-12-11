# Raises ImportError unless exactly one of taichi / nw-engine is installed;
# it must run before any import of Taichi.
from . import _taichi_backend

# isort: split

import warnings


def check_dependencies(strict=False):
    """Return True if taichi and numpy import; raise (``strict``) or warn otherwise."""
    required = {
        "taichi": "==1.7.4",
        "numpy": ">=2.2.6",
    }

    missing = []
    for package, version in required.items():
        try:
            __import__(package)
        except ImportError:
            missing.append(f"{package}{version}")

    if missing:
        msg = f"Missing dependencies: {', '.join(missing)}"
        if strict:
            raise ImportError(msg)
        else:
            warnings.warn(msg, stacklevel=2)

    return len(missing) == 0


# Late imports populate the plasticity registry (hand-written and generated laws);
# ``import ticonstit.registry`` alone stays Taichi-free.
from . import eig_strain  # noqa: E402 (subpackage export; creates no Taichi objects)
from . import generated as _generated  # noqa: E402 (deliberate late import)
from .Stress_models import (  # noqa: E402 (deliberate late import)
    PlasticityModels as _PlasticityModels,
)
