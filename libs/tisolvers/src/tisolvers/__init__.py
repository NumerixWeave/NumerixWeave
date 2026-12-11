# Raises ImportError unless exactly one of taichi / nw-engine is installed;
# it must run before any import of Taichi.
from . import _taichi_backend

# isort: split

import warnings

# Opt-in dot call-site tracing, gated on the TISOLVERS_DOT_TRACE env var.


def get_dot_log() -> dict[tuple[str, str], dict]:
    """Merged dot/norm call-site log of the linear and damage solvers.

    Key: (solver_name, label); value: {calls: int, total_s: float}. Empty when
    TISOLVERS_DOT_TRACE is unset.
    """
    from tisolvers.damage.base import get_dot_log as _damage_log
    from tisolvers.linear.base import get_dot_log as _linear_log

    merged: dict[tuple[str, str], dict] = {}
    for log in (_linear_log(), _damage_log()):
        for k, v in log.items():
            if k in merged:
                merged[k]["calls"] += v["calls"]
                merged[k]["total_s"] += v["total_s"]
            else:
                merged[k] = dict(v)
    return merged


def reset_dot_log() -> None:
    """Clear the linear and damage dot call-site logs."""
    from tisolvers.damage.base import reset_dot_log as _damage_reset
    from tisolvers.linear.base import reset_dot_log as _linear_reset

    _linear_reset()
    _damage_reset()


def check_dependencies(strict=False):
    """Return True if taichi and numpy import; warn, or raise ImportError if ``strict``."""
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
