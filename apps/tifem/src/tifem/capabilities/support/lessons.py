"""Lesson guidance for the TiFEM capability provider (currently a no-op).

Entry points: :func:`load_lessons`, :func:`match`, :class:`Lesson`.
The lesson catalogue is empty, so both return ``[]`` and no config value is
ever flagged as an error here. The interface stays so the capability lesson
catalog keeps its shape; it reads no files.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class Lesson:
    """One lesson; ``trigger`` is ``{"field_path", "equals"}`` or ``None``."""

    id: int
    title: str
    trigger: dict[str, Any] | None
    severity: Literal["error", "warning", "info"]
    message: str
    affected_demos: list[str] = field(default_factory=list)


# Kept empty so match() can never flag a config value as an error.
_CACHED_LESSONS: list[Lesson] = []


def load_lessons() -> list[Lesson]:
    """Return all lessons (the catalogue is empty)."""
    return list(_CACHED_LESSONS)


def _get_nested(d: dict[str, Any], dotted_path: str) -> tuple[bool, Any]:
    """Walk *d* by a dotted key path; returns ``(found, value)``."""
    parts = dotted_path.split(".")
    current: Any = d
    for part in parts:
        if not isinstance(current, dict):
            return False, None
        if part not in current:
            return False, None
        current = current[part]
    return True, current


def match(config_dict: dict[str, Any]) -> list[Lesson]:
    """Return lessons whose trigger value equals the config value at its dotted ``field_path``."""
    results: list[Lesson] = []
    for lesson in _CACHED_LESSONS:
        if lesson.trigger is None:
            continue
        found, value = _get_nested(config_dict, lesson.trigger["field_path"])
        if found and value == lesson.trigger["equals"]:
            results.append(lesson)
    return results
