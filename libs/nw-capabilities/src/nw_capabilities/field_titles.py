"""Readable names for the fields of an application's configuration schema.

Each application keeps one table, ``{"Model.field": "Name"}``, where ``Model`` is the name of the
Pydantic class. The names go into the exported JSON schema as ``title``, which a form shows beside
the field. The configuration classes themselves do not carry them.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from typing import Any


def _fields(root: Mapping[str, Any], root_name: str) -> Iterator[tuple[str, dict[str, Any]]]:
    """``("Model.field", schema of the field)`` for every property of the schema."""
    for model, schema in {**root.get("$defs", {}), root_name: root}.items():
        for name, field in (schema.get("properties") or {}).items():
            yield f"{model}.{name}", field


def apply_field_titles(root: dict[str, Any], titles: Mapping[str, str], *, root_name: str) -> None:
    """Write the names of ``titles`` into the schema ``root`` in place.

    ``root`` is the result of ``model_json_schema`` and ``root_name`` the name of its class. A field
    without a name keeps the one that Pydantic made from its key.
    """
    for key, field in _fields(root, root_name):
        if key in titles:
            field["title"] = titles[key]


def title_problems(
    root: Mapping[str, Any], titles: Mapping[str, str], *, root_name: str
) -> list[str]:
    """What is wrong with a table, one line each: for the test of an application."""
    known = {key for key, _field in _fields(root, root_name)}
    problems = [f"{key}: no name" for key in sorted(known - titles.keys())]
    problems += [f"{key}: no such field" for key in sorted(titles.keys() - known)]
    seen: dict[tuple[str, str], str] = {}
    for key, title in titles.items():
        if not title or title != title.strip() or "_" in title or title.endswith("."):
            problems.append(f"{key}: {title!r} is not a readable name")
        if len(title) > 60:
            problems.append(f"{key}: the name has {len(title)} characters, at most 60")
        first = seen.setdefault((key.partition(".")[0], title.lower()), key)
        if first != key:
            problems.append(f"{key}: has the same name as {first}")
    return problems


def _titles_at(root: Mapping[str, Any], node: Mapping[str, Any], tokens: Sequence[str]) -> set[str]:
    """The names of the field that ``tokens`` lead to, one per alternative of the schema."""
    if "$ref" in node:
        node = root["$defs"][node["$ref"].rpartition("/")[2]]
    found: set[str] = set()
    for key in ("anyOf", "oneOf", "allOf"):
        for alternative in node.get(key, ()):
            found |= _titles_at(root, alternative, tokens)
    token, rest = tokens[0], tokens[1:]
    field = (node.get("properties") or {}).get(token)
    if field is not None:
        return found | (_titles_at(root, field, rest) if rest else {field.get("title", "")})
    for key in ("items", "additionalProperties"):
        if rest and isinstance(node.get(key), Mapping):
            found |= _titles_at(root, node[key], rest)
    return found


def label_problems(
    labels: Mapping[str, Collection[str]], root: Mapping[str, Any], *, other: Collection[str] = ()
) -> list[str]:
    """Labels of guided pages that differ from the name of the same field in the schema.

    ``labels`` are the labels in use by JSON pointer. ``other`` lists labels of entries that show
    something else than the field at their pointer, for example an inspection of the file it names.
    """
    problems = []
    for pointer, used in sorted(labels.items()):
        titles = _titles_at(root, root, pointer.strip("/").split("/"))
        problems += [
            f"{pointer}: {label!r} on the page, {sorted(titles)} in the schema"
            for label in sorted(set(used) - titles - set(other))
            if titles
        ]
    return problems


def page_labels(profile: Any) -> dict[str, set[str]]:
    """The labels of an authoring profile by JSON pointer."""
    found: dict[str, set[str]] = {}
    for view in profile.views:
        for page in view.pages:
            for block in page.blocks:
                for field in block.fields:
                    found.setdefault(field.pointer, set()).add(field.label)
    return found


__all__ = ["apply_field_titles", "label_problems", "page_labels", "title_problems"]
