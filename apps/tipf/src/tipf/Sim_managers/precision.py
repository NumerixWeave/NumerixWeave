"""Precision invariant: every allocated ``ti.field`` uses ``cfg.optimization.ti_type``.

Exemptions are listed by qualified name in :data:`ALLOWED_DIVERGENT_FIELDS`, e.g.
``"tipf.Sim_managers.unified_manager.UnifiedSimManager.phis"`` (the attribute path on
the owner object). Only allocated fields are checked; ``ti.func`` dtypes resolve per
call. Call :func:`assert_precision_invariant` after allocation, before stepping.

:func:`assert_default_fp_matches` checks the other half before anything is allocated: Taichi's
``default_fp`` must be the working dtype, because every untyped float literal and local in a
kernel takes ``default_fp``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import taichi as ti

if TYPE_CHECKING:
    from tipf.Sim_managers.config.schema import SimConfig


ALLOWED_DIVERGENT_FIELDS: frozenset[str] = frozenset(
    # Each entry needs a comment saying why it is exempt.
    set()
)
"""Qualified names of ``ti.field`` instances permitted to use a dtype that
differs from ``cfg.optimization.ti_type``.

Currently empty: every float field the manager, the models, the boundary
plan and the strategies allocate uses the working dtype (the manager opens
no ``ti.GUI``, so there is no f32 image buffer to exempt). Adding an entry
requires a PR so that divergences are documented and reviewed.
"""


class PrecisionInvariantError(Exception):
    """An allocated field's dtype disagrees with ``cfg.optimization.ti_type``; lists every offender."""


_TI_TYPE_MAP: dict[str, ti.DataType] = {
    "f32": ti.f32,
    "f64": ti.f64,
}


def _ti_type_from_literal(ti_type: str) -> ti.DataType:
    """Map the ``ti_type`` literal (``"f32"``/``"f64"``) to the Taichi dtype."""
    try:
        return _TI_TYPE_MAP[ti_type]
    except KeyError:
        valid = ", ".join(f'"{k}"' for k in _TI_TYPE_MAP)
        raise KeyError(f"Unknown ti_type literal {ti_type!r}. Valid values: {valid}.") from None


def assert_default_fp_matches(ti_type: str) -> None:
    """Refuse a working dtype that differs from Taichi's ``default_fp``.

    An untyped float literal or local inside a kernel has the type of ``default_fp``, not of
    the fields it meets. Under ``default_fp=f32`` an f64 model therefore rounds such values
    (initial conditions, equilibrium offsets, step limits) to f32; under ``default_fp=f64`` an
    f32 model computes them in f64 and rounds on store. Either way a run's results depend on
    how Taichi was initialised, not only on ``optimization.ti_type``.

    Raises:
        ValueError: ``default_fp`` of the active Taichi config is not ``ti_type``.
    """
    expected = _ti_type_from_literal(ti_type)
    try:
        default_fp = ti.lang.impl.current_cfg().default_fp
    except AttributeError:
        # Taichi is not initialised yet (no program): it initialises itself on the first
        # allocation from the TI_* environment, so there is nothing to compare against here.
        return
    if default_fp != expected:
        raise ValueError(
            f"optimization.ti_type={ti_type!r} needs Taichi's default_fp={expected}, but Taichi "
            f"was initialised with default_fp={default_fp}. Untyped float literals in the "
            "kernels take default_fp, so the run would mix precisions. Initialise Taichi with "
            "tipf.backend.init_taichi_from_env(requested=ti_type) (and pass the ti_type it "
            "returns to the config), or call ti.init(default_fp=ti.f32 / ti.f64) to match "
            "optimization.ti_type."
        )


def assert_precision_invariant(
    cfg: SimConfig,
    allocated_fields: dict[str, ti.Field],
) -> None:
    """Check the flat ``{qualified name: field}`` mapping against ``cfg.optimization.ti_type``.

    Raises:
        PrecisionInvariantError: a field outside the allow-list has another dtype.
    """
    expected_dtype = _ti_type_from_literal(cfg.optimization.ti_type)

    violations: list[str] = []
    for name, field in allocated_fields.items():
        if name in ALLOWED_DIVERGENT_FIELDS:
            continue
        field_dtype = field.dtype
        if field_dtype != expected_dtype:
            violations.append(f"  {name!r}: expected {expected_dtype} but got {field_dtype}")

    if violations:
        violation_block = "\n".join(violations)
        raise PrecisionInvariantError(
            f"Precision invariant violated: {len(violations)} field(s) have dtype "
            f"inconsistent with cfg.optimization.ti_type={cfg.optimization.ti_type!r} "
            f"(expected {expected_dtype}) and are not in ALLOWED_DIVERGENT_FIELDS.\n"
            f"Offending fields:\n{violation_block}\n\n"
            "To suppress a specific field, add its qualified name to "
            "ALLOWED_DIVERGENT_FIELDS in "
            "tipf/Sim_managers/precision.py with a comment explaining why."
        )


__all__ = [
    "ALLOWED_DIVERGENT_FIELDS",
    "PrecisionInvariantError",
    "assert_default_fp_matches",
    "assert_precision_invariant",
]
