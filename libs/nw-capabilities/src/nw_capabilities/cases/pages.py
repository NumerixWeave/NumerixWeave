"""Keep every answer small enough for an assistant to read in one piece."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

#: Characters of JSON in one page. Claude Code moves a tool result to a file above 50,000
#: characters or 25,000 tokens, and numbers and short names cost about two characters a token.
PAGE_CHARACTERS = 30_000
#: Characters kept of a single text that is longer than this.
TEXT_CHARACTERS = 2_000


def size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, default=str))


def shortened(value: Any, limit: int = TEXT_CHARACTERS) -> Any:
    """``value`` with every text in it cut to ``limit`` characters."""
    if isinstance(value, str):
        return value if len(value) <= limit else value[: limit - 6] + " [...]"
    if isinstance(value, dict):
        return {key: shortened(item, limit) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [shortened(item, limit) for item in value]
    return value


def page(items: Sequence[Any], start: int = 0, limit: int = PAGE_CHARACTERS) -> dict[str, Any]:
    """The items from ``start`` that fit in one page, and where the next page starts."""
    chosen: list[Any] = []
    used = 0
    for item in items[start:]:
        text = shortened(item)
        if size(text) > limit:
            text = {"omitted": f"This item has {size(item)} characters, too many for one answer."}
        used += size(text) + 2
        if chosen and used > limit:
            break
        chosen.append(text)
    end = start + len(chosen)
    result: dict[str, Any] = {"items": chosen, "total": len(items)}
    if end < len(items):
        result["next_start"] = end
    return result


__all__ = ["PAGE_CHARACTERS", "TEXT_CHARACTERS", "page", "shortened", "size"]
