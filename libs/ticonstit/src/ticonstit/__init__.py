# Raises ImportError unless exactly one of taichi / nw-engine is installed;
# it must run before any import of Taichi.
from . import _taichi_backend

# isort: split

import sys
import warnings

if "ticonstit.user_law.check" in sys.orig_argv:
    # The table of ``python -m ticonstit.user_law.check`` would follow a page of traceback
    # about 6x6 matrices, which this package uses on purpose. Python imports this file before
    # the command itself, so the filter has to stand here.
    warnings.filterwarnings("ignore", message=r"(?s).*Taichi matrices/vectors with 6x6")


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
from . import user_law as _user_law  # noqa: E402 (registers the law bucket)
from .Stress_models import (  # noqa: E402 (deliberate late import)
    PlasticityModels as _PlasticityModels,
)
