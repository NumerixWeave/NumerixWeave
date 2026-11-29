"""Precision invariant: every allocated ``ti.field`` uses ``cfg.optimization.ti_type``.

Exemptions are listed by qualified name in :data:`ALLOWED_DIVERGENT_FIELDS`, e.g.
``"tipf.Sim_managers.unified_manager.UnifiedSimManager.phis"`` (the attribute path on
the owner object). Only allocated fields are checked; ``ti.func`` dtypes resolve per
call. Call :func:`assert_precision_invariant` after allocation, before stepping.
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
    "assert_precision_invariant",
]
