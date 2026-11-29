"""The contract names no client and no application.

This scans identifiers and wire values — model field names, enum values, and
the exported surface — rather than prose. Docstrings may mention retired client
and Studio, because they record where this contract came from and what it
replaces; what must stay clean is the data a provider and a client exchange.
"""

from __future__ import annotations

import inspect
from enum import Enum

from pydantic import BaseModel

import nw_capabilities.contracts as contracts
from nw_capabilities.contracts import FORBIDDEN_PAYLOAD_KEYS

#: Layout, styling, and markup vocabulary. The client owns every one of these
#: decisions (D-008); a provider that could name them would own the interface.
LAYOUT_TOKENS = frozenset(
    {
        "classname",
        "color",
        "colour",
        "css",
        "dom",
        "flex",
        "font",
        "height",
        "html",
        "icon",
        "javascript",
        "js",
        "margin",
        "markup",
        "padding",
        "pixel",
        "px",
        "script",
        "style",
        "styles",
        "stylesheet",
        "theme",
        "tooltip",
        "width",
        "zindex",
    }
)

#: Specific clients and specific applications. Either one appearing in the wire
#: vocabulary would make the protocol non-neutral (F9).
NON_NEUTRAL_TOKENS = frozenset(
    {
        "electron",
        "gtk",
        "react",
        "studio",
        "svelte",
        "tauri",
        "tifem",
        "tifft",
        "tipf",
        "vue",
        "webview",
    }
)


def _models() -> list[type[BaseModel]]:
    return [
        obj
        for name in contracts.__all__
        if inspect.isclass(obj := getattr(contracts, name)) and issubclass(obj, BaseModel)
    ]


def _enums() -> list[type[Enum]]:
    return [
        obj
        for name in contracts.__all__
        if inspect.isclass(obj := getattr(contracts, name)) and issubclass(obj, Enum)
    ]


def _constant_vocabularies() -> list[type]:
    """Producer-extensible vocabularies: plain classes of string constants.

    Scanned alongside the enums so that moving a vocabulary from ``Enum`` to
    constants (as ``ResourceKind`` and ``PreviewKind`` did) does not quietly
    drop its values out of the neutrality checks.
    """
    return [
        obj
        for name in contracts.__all__
        if inspect.isclass(obj := getattr(contracts, name))
        and not issubclass(obj, (Enum, BaseModel))
        and any(
            isinstance(value, str) for key, value in vars(obj).items() if not key.startswith("_")
        )
    ]


def _constant_values(cls: type) -> list[str]:
    return [
        value
        for key, value in vars(cls).items()
        if not key.startswith("_") and isinstance(value, str)
    ]


def _tokens(text: str) -> set[str]:
    return {part for part in text.lower().replace("-", "_").replace(".", "_").split("_") if part}


def test_the_scan_actually_sees_the_contract() -> None:
    assert len(_models()) >= 40
    assert len(_enums()) >= 10
    # ErrorCode, CoreCapability, RunEventKind, ResourceKind, PreviewKind, ...
    assert len(_constant_vocabularies()) >= 5


def test_no_field_name_is_a_layout_or_styling_concept() -> None:
    for model in _models():
        for field in model.model_fields:
            offending = _tokens(field) & LAYOUT_TOKENS
            assert not offending, f"{model.__name__}.{field} names {sorted(offending)}"


def test_no_field_name_could_carry_an_executable_payload() -> None:
    for model in _models():
        for field in model.model_fields:
            assert field.lower() not in FORBIDDEN_PAYLOAD_KEYS, f"{model.__name__}.{field}"


def test_no_field_name_mentions_a_client_or_an_application() -> None:
    for model in _models():
        for field in model.model_fields:
            offending = _tokens(field) & NON_NEUTRAL_TOKENS
            assert not offending, f"{model.__name__}.{field} names {sorted(offending)}"


def test_no_enum_value_mentions_a_client_or_an_application() -> None:
    for enum in _enums():
        for member in enum:
            value = member.value if isinstance(member.value, str) else member.name
            offending = _tokens(value) & (NON_NEUTRAL_TOKENS | LAYOUT_TOKENS)
            assert not offending, f"{enum.__name__}.{member.name} names {sorted(offending)}"


def test_no_constant_vocabulary_mentions_a_client_or_an_application() -> None:
    for cls in _constant_vocabularies():
        for value in _constant_values(cls):
            offending = _tokens(value) & (NON_NEUTRAL_TOKENS | LAYOUT_TOKENS)
            assert not offending, f"{cls.__name__} value {value!r} names {sorted(offending)}"


def test_the_exported_surface_mentions_no_client_or_application() -> None:
    for name in contracts.__all__:
        offending = _tokens(name) & NON_NEUTRAL_TOKENS
        assert not offending, f"{name} names {sorted(offending)}"


def test_the_widget_vocabulary_is_a_reference_not_an_implementation() -> None:
    """Widgets are named and versioned here; they are implemented by the client."""
    fields = set(contracts.WidgetRef.model_fields)
    assert fields == {"name", "major", "fallback"}
