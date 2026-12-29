"""Read one level of a document schema: the fields that can stand at a given place.

A complete schema of a simulation has more than a hundred thousand characters. An author needs
the fields of one section at a time, so a section is addressed the way it appears in the
document (``/solver/mechanical``), not the way the schema is built.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from ..contracts.pointers import escape_token, parse_pointer
from .errors import CaseToolError

_LIMITS = (
    "minimum",
    "exclusiveMinimum",
    "maximum",
    "exclusiveMaximum",
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "pattern",
)
_MARKS = ("description", "default", "maturity", "experimental_values", "deprecated")


def _variants(root: dict[str, Any], node: Any) -> Iterator[dict[str, Any]]:
    """The schemas that ``node`` stands for, with references and alternatives followed."""
    if not isinstance(node, dict):
        return
    if "$ref" in node:
        target: Any = root
        for token in parse_pointer(node["$ref"].removeprefix("#")):
            target = target[token]
        yield from _variants(root, target)
        return
    alternatives = [
        item for key in ("anyOf", "oneOf", "allOf") for item in node.get(key, ()) if item
    ]
    for item in alternatives:
        yield from _variants(root, item)
    if not alternatives:
        yield node


def _step(root: dict[str, Any], node: dict[str, Any], token: str) -> Iterator[dict[str, Any]]:
    properties = node.get("properties", {})
    if token in properties:
        yield from _variants(root, properties[token])
    elif node.get("type") == "array" and (token == "*" or token.isdecimal()):
        for item in (node.get("items"), *node.get("prefixItems", ())):
            yield from _variants(root, item)
    elif isinstance(node.get("additionalProperties"), dict):
        yield from _variants(root, node["additionalProperties"])


def _distinct(nodes: Iterator[dict[str, Any]]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for node in nodes:
        if node not in found:
            found.append(node)
    return found


def _type_name(root: dict[str, Any], node: Any) -> tuple[str, bool]:
    """A readable type, and whether there are fields below it."""
    names: list[str] = []
    deeper = False
    for variant in _variants(root, node):
        if "const" in variant:
            name = repr(variant["const"])
        elif "enum" in variant:
            name = " or ".join(repr(value) for value in variant["enum"])
        elif variant.get("type") == "array":
            parts = [_type_name(root, item) for item in variant.get("prefixItems", ())]
            if not parts:
                parts = [_type_name(root, variant.get("items", {}))]
            name = f"list of ({', '.join(text for text, _ in parts)})"
            deeper = deeper or any(below for _, below in parts)
        elif variant.get("properties") or isinstance(variant.get("additionalProperties"), dict):
            name, deeper = str(variant.get("title") or "section"), True
        else:
            name = str(variant.get("format") or variant.get("type") or "any")
        if name not in names:
            names.append(name)
    return " | ".join(names) or "any", deeper


def _field(root: dict[str, Any], name: str, node: dict[str, Any], required: bool) -> dict[str, Any]:
    type_name, deeper = _type_name(root, node)
    result: dict[str, Any] = {"field": name, "type": type_name}
    if required:
        result["required"] = True
    for variant in (node, *_variants(root, node)):
        for key in (*_MARKS, *_LIMITS):
            if key in variant and key not in result and variant[key] is not None:
                result[key] = variant[key]
    if deeper:
        result["has_fields"] = True
    return result


def fields_at(root: dict[str, Any], pointer: str) -> list[dict[str, Any]]:
    """The fields that the document may have at ``pointer``, one entry per field.

    A place that accepts several kinds of section (a material, for example) gives the fields of
    each, with the kind named in ``section``. A list of sections gives the fields of its entries. What the schema says of a section as a whole, such
    as the formula of a hardening law, stands before its fields in ``about``. A place that holds a plain value gives that value.
    """
    nodes = _distinct(_variants(root, root))
    for token in parse_pointer(pointer):
        nodes = _distinct(found for node in nodes for found in _step(root, node, token))
        if not nodes:
            raise CaseToolError(
                "field_unknown",
                f"No field {token!r} at {pointer}. Ask for a shorter path to see the fields there.",
            )
    # The fields of a list are those of its entries.
    nodes = _distinct(
        entry
        for node in nodes
        for entry in (
            [found for found in _step(root, node, "*") if found.get("properties")] or [node]
            if node.get("type") == "array"
            else [node]
        )
    )
    sections = [node for node in nodes if node.get("properties")]
    if not sections:
        name = pointer.rsplit("/", 1)[-1]
        merged = {"anyOf": nodes} if len(nodes) > 1 else nodes[0]
        return [_field(root, name, merged, required=False)]
    found: list[dict[str, Any]] = []
    for node in sections:
        kind = {"section": str(node.get("title", ""))} if len(sections) > 1 else {}
        if node.get("description"):
            found.append({**kind, "about": node["description"]})
        found.extend(
            {**kind, **_field(root, escape_token(name), child, name in node.get("required", ()))}
            for name, child in node["properties"].items()
        )
    return found


__all__ = ["fields_at"]
