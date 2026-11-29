"""NaN/Inf diagnostics for Taichi fields: :func:`check_nan_inf`, :func:`nan_inf_guard`.

The ``@ti.kernel`` code in :mod:`_numerics_kernel` is imported lazily on first
use, because template kernels cannot be registered before ``ti.init()``.
"""

from __future__ import annotations

import warnings

_kernel_mod = None


def _get_kernel_mod():
    """Return the kernel module, importing it on first use."""
    global _kernel_mod
    if _kernel_mod is None:
        from tifem.utils import _numerics_kernel

        _kernel_mod = _numerics_kernel
    return _kernel_mod


def check_nan_inf(field: object) -> int:
    """Count NaN/Inf values (per component) in a scalar, vector or matrix field; needs ``ti.init()``."""
    return _get_kernel_mod().checker.scan(field)


def nan_inf_guard(
    field: object,
    *,
    name: str = "field",
    debug: bool = False,
    raise_on_bad: bool = True,
) -> int:
    """Debug-mode NaN/Inf check; a no-op unless ``debug=True``.

    Raises:
        RuntimeError: bad values found and ``raise_on_bad`` (else warn and return the count).
    """
    if not debug:
        return 0

    n_bad = check_nan_inf(field)
    if n_bad > 0:
        msg = (
            f"NaN/Inf detected in '{name}': {n_bad} bad value(s) found. "
            "Check upstream kernels for division by zero or overflow."
        )
        if raise_on_bad:
            raise RuntimeError(msg)
        else:
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return n_bad
