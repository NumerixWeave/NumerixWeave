"""Lesson guidance for the TiFEM capability provider (currently a no-op).

Entry points: :func:`load_lessons`, :func:`match`, :class:`Lesson`.
``_TRIGGER_SPECS`` is empty and the lessons file has no ``## N.`` sections,
so both return ``[]``; no config value is ever flagged as an error here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

# Kept empty so match() can never flag a config value as an error.
_TRIGGER_SPECS: dict[int, dict[str, Any]] = {}


@dataclass
class Lesson:
    """One ``## N.`` section of lessons.md; ``trigger`` is ``{"field_path", "equals"}`` or ``None``."""

    id: int
    title: str
    trigger: dict[str, Any] | None
    severity: Literal["error", "warning", "info"]
    message: str
    affected_demos: list[str] = field(default_factory=list)


# parents[3] is the app dir (apps/tifem); the file is optional and absent outside a dev checkout.
_LESSONS_PATH = Path(__file__).parents[3] / ".claude" / "skills" / "sim-setup" / "lessons.md"


def _resolve_lessons_path() -> Path:
    """Return the lessons.md path, raising FileNotFoundError if missing."""
    if _LESSONS_PATH.exists():
        return _LESSONS_PATH
    raise FileNotFoundError(f"Could not find lessons.md at: {_LESSONS_PATH}")


_HEADING_RE = re.compile(r"^## (\d+)\.\s+(.+)$", re.MULTILINE)
_AFFECTED_RE = re.compile(r"\*\*Affected demos\*\*[:\s]*(.+)")


def _severity_from_body(section_id: int, body: str) -> Literal["error", "warning", "info"]:
    """Infer severity from body text: "broken"/"NOT"/"is a stub" -> error; "must"/"needs" -> warning; else info."""
    if section_id in _TRIGGER_SPECS:
        return "error"
    lower = body.lower()
    error_signals = (
        "broken",
        "not recognized",
        "not currently",
        "is a stub",
        "not ... use",
    )
    warning_signals = ("always require", "must", "needs", "required", "should")
    for sig in error_signals:
        if sig in lower:
            return "error"
    for sig in warning_signals:
        if sig in lower:
            return "warning"
    return "info"


def _parse_affected_demos(body: str) -> list[str]:
    """Extract demo IDs from '**Affected demos**: 01 (Taylor), 04 (GTN)' lines."""
    m = _AFFECTED_RE.search(body)
    if not m:
        return []
    raw = m.group(1)
    demos: list[str] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        token = part.split()[0] if part.split() else part
        demos.append(token)
    return demos


def _parse_lessons(text: str) -> list[Lesson]:
    """Parse the full lessons.md text into a list of Lesson objects."""
    headings = list(_HEADING_RE.finditer(text))
    lessons: list[Lesson] = []
    for i, match in enumerate(headings):
        section_id = int(match.group(1))
        title = match.group(2).strip()
        start = match.end()
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        body = text[start:end].strip()

        trigger = dict(_TRIGGER_SPECS[section_id]) if section_id in _TRIGGER_SPECS else None
        severity = _severity_from_body(section_id, body)
        affected_demos = _parse_affected_demos(body)

        lessons.append(
            Lesson(
                id=section_id,
                title=title,
                trigger=trigger,
                severity=severity,
                message=body,
                affected_demos=affected_demos,
            )
        )
    return lessons


# A missing lessons.md degrades to an empty catalogue instead of failing the import.
try:
    _lessons_text = _resolve_lessons_path().read_text(encoding="utf-8")
except FileNotFoundError:
    _lessons_text = ""
_CACHED_LESSONS: list[Lesson] = _parse_lessons(_lessons_text)


def load_lessons() -> list[Lesson]:
    """Return all lessons parsed from lessons.md (cached at module import)."""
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
