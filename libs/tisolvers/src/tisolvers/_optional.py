"""Imports of optional dependencies with an install hint when they are missing.

SciPy is an optional extra of ``nw-tisolvers``: ``import tisolvers`` never needs
it, and only the features that use it import it, through :func:`require_scipy`.
"""

from __future__ import annotations

import importlib
from types import ModuleType

SCIPY_INSTALL_HINT = 'pip install "nw-tisolvers[scipy]"'


def require_scipy(module: str, feature: str) -> ModuleType:
    """Import and return ``module`` (a ``scipy`` submodule such as ``"scipy.sparse"``).

    Raises ``ImportError`` naming ``feature`` and the install command when SciPy
    is not installed.
    """
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ImportError(
            f"{feature} requires SciPy, which is not installed. Install it with: {SCIPY_INSTALL_HINT}"
        ) from exc
