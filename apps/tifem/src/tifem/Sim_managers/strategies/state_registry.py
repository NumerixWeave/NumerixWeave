"""Resolve live and archived state names to their owning fields."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from inspect import getattr_static
from typing import Any


def resolve_state_field(owner: Any, name: str) -> Any | None:
    """Resolve a FieldSet entry or a field exposed as an attribute."""
    # Attribute proxies may synthesize methods they do not implement. See lesson L20261111-vgxx.
    has_field = owner.has_field if getattr_static(owner, "has_field", None) is not None else None
    if callable(has_field):
        if not has_field(name):
            return None
        getter = getattr(owner, "get", None)
        if callable(getter):
            return getter(name)
    return getattr(owner, name, None)


class StateRegistry:
    """Record physical field ownership and aliases in the requested order."""

    def __init__(
        self,
        owner: Any,
        names: Iterable[str],
        *,
        required: bool,
        extra_fields: Mapping[str, Any] | None = None,
    ) -> None:
        self.fields: dict[str, Any] = {}
        self.aliases: dict[str, str] = {}
        owners: dict[int, str] = {}
        supplemental = extra_fields or {}
        for name in dict.fromkeys((*names, *supplemental)):
            src = supplemental[name] if name in supplemental else resolve_state_field(owner, name)
            if not callable(getattr(src, "to_numpy", None)) or not callable(
                getattr(src, "from_numpy", None)
            ):
                if required:
                    raise ValueError(f"Required state field {name!r} is unavailable")
                continue
            existing = owners.get(id(src))
            if existing is None:
                owners[id(src)] = name
                self.fields[name] = src
            else:
                self.aliases[name] = existing

    def field(self, name: str) -> Any | None:
        """Return the owning field for a live or archived state name."""
        return self.fields.get(self.aliases.get(name, name))
