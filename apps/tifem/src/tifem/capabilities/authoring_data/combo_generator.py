"""Representative-combination builder for TiFEM capability authoring.

:func:`generate_combos` unions explicit dispatch combos with small crossed
:class:`Subgrid` products, never the full Cartesian product of all axes.
Stdlib-only and app-agnostic; combo ids join value tokens with ``"__"``.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class AxisValue:
    """One generator-axis value; ``token`` overrides its id fragment ("" pins a path without lengthening the id)."""

    value: str
    token: str | None = None

    @property
    def id_token(self) -> str:
        """The fragment this value contributes to a combo id (``token`` or ``value``)."""
        return self.token if self.token is not None else self.value


@dataclass(frozen=True)
class GenAxis:
    """A generator axis: a config ``path`` and the representative values to cross."""

    path: str
    values: tuple[AxisValue, ...]


@dataclass(frozen=True)
class Subgrid:
    """A few axes to cross, plus ``fixed`` ``(path, value)`` pairs pinned on every cell but kept out of the id."""

    axes: tuple[GenAxis, ...]
    fixed: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ComboSpec:
    """One representative combo: a stable ``id`` and ordered ``(config_path, value)`` pairs."""

    id: str
    paths: tuple[tuple[str, str], ...]

    @property
    def path_map(self) -> dict[str, str]:
        """The ``paths`` as an ordered ``dict`` (for JSON emission / lookups)."""
        return dict(self.paths)

    def value(self, path: str) -> str | None:
        """Return the value this combo pins at ``path`` (or ``None`` if unset)."""
        return self.path_map.get(path)


def build_combo(
    points: Sequence[tuple[str, AxisValue]],
    *,
    fixed: Sequence[tuple[str, str]] = (),
) -> ComboSpec:
    """Assemble one :class:`ComboSpec`; ``fixed`` pairs prefix ``paths`` but never enter the id."""
    tokens = [av.id_token for _, av in points]
    combo_id = "__".join(t for t in tokens if t)
    paths = tuple(fixed) + tuple((path, av.value) for path, av in points)
    return ComboSpec(id=combo_id, paths=paths)


def cross_axes(
    axes: Sequence[GenAxis], *, fixed: Sequence[tuple[str, str]] = ()
) -> tuple[ComboSpec, ...]:
    """Cartesian product of only the given ``axes``, in ``itertools.product`` order."""
    axes = tuple(axes)
    combos: list[ComboSpec] = []
    for chosen in itertools.product(*(ax.values for ax in axes)):
        points = [(ax.path, av) for ax, av in zip(axes, chosen)]
        combos.append(build_combo(points, fixed=fixed))
    return tuple(combos)


def merge_combos(*groups: Sequence[ComboSpec]) -> tuple[ComboSpec, ...]:
    """Union combo groups, de-duplicating by ``id`` (first occurrence wins, order kept)."""
    seen: dict[str, ComboSpec] = {}
    for group in groups:
        for combo in group:
            seen.setdefault(combo.id, combo)
    return tuple(seen.values())


def generate_combos(
    dispatch_combos: Sequence[ComboSpec],
    subgrids: Sequence[Subgrid] = (),
) -> tuple[ComboSpec, ...]:
    """Union dispatch combos with each subgrid's bounded cross, de-duplicated by id."""
    groups: list[Sequence[ComboSpec]] = [tuple(dispatch_combos)]
    for subgrid in subgrids:
        groups.append(cross_axes(subgrid.axes, fixed=subgrid.fixed))
    return merge_combos(*groups)


__all__ = [
    "AxisValue",
    "ComboSpec",
    "GenAxis",
    "Subgrid",
    "build_combo",
    "cross_axes",
    "generate_combos",
    "merge_combos",
]
