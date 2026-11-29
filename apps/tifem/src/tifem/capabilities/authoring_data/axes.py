"""Axis records used by TiFEM capability authoring-data probes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Axis:
    """One investigable sub-axis within an engine; ``values`` may be empty if not yet enumerated."""

    name: str
    path: str
    values: tuple[str, ...] = ()
    label: str = ""
