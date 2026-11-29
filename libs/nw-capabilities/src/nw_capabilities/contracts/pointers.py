"""RFC 6901 JSON Pointer — the one path language on the wire (D-006).

Every location a contract can name — a diagnostic, a patch target, an
authoring field, a condition operand — is an RFC 6901 pointer. Dotted paths
such as ``solver.max_iter`` are the retired dotted FieldSpec shape; they
are rejected here so a retiring compatibility route translates them once, at
the edge, instead of every consumer re-deriving escaping rules (design/02 §4,
acceptance "no new wire contract uses dotted paths").

This module is deliberately pydantic-free: it is the mechanical layer the
contract models validate against, and the reference implementation a
non-Python client can port.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

ESCAPED_TILDE = "~0"
ESCAPED_SLASH = "~1"

#: RFC 6902 ``add`` addresses the position after the last array element with
#: ``-``. It is never resolvable, only a target for an append.
ARRAY_APPEND_TOKEN = "-"

_DIGITS = frozenset("0123456789")
_MISSING = object()


class PointerError(ValueError):
    """Base class. Subclasses ``ValueError`` so pydantic validators can raise it."""


class PointerSyntaxError(PointerError):
    """The string is not a JSON Pointer at all (dotted path, bad escape, ...)."""


class PointerResolutionError(PointerError):
    """Syntactically valid, but it does not address a node in this document."""


def escape_token(token: str) -> str:
    """Escape one reference token. ``~`` first, then ``/`` — order matters."""
    return token.replace("~", ESCAPED_TILDE).replace("/", ESCAPED_SLASH)


def unescape_token(token: str) -> str:
    """Unescape one reference token, rejecting any escape other than ``~0``/``~1``."""
    index = token.find("~")
    while index != -1:
        if index + 1 >= len(token) or token[index + 1] not in "01":
            raise PointerSyntaxError(
                f"invalid escape in reference token {token!r}: '~' must be followed by '0' or '1'"
            )
        index = token.find("~", index + 2)
    # ``~1`` first: unescaping ``~0`` first would turn ``~01`` into ``~1``.
    return token.replace(ESCAPED_SLASH, "/").replace(ESCAPED_TILDE, "~")


def looks_like_dotted_path(text: str) -> bool:
    """True for the legacy ``a.b.c`` shape, so errors can say so out loud."""
    return bool(text) and not text.startswith("/") and "." in text


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split a pointer into unescaped reference tokens. ``""`` is the whole document."""
    if not isinstance(pointer, str):
        raise PointerSyntaxError(f"JSON Pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        hint = " — this looks like a legacy dotted path" if looks_like_dotted_path(pointer) else ""
        raise PointerSyntaxError(
            f"JSON Pointer must be empty or start with '/', got {pointer!r}{hint}"
        )
    return tuple(unescape_token(part) for part in pointer[1:].split("/"))


def format_pointer(tokens: Iterable[str]) -> str:
    """Inverse of :func:`parse_pointer`."""
    return "".join(f"/{escape_token(token)}" for token in tokens)


def is_valid_pointer(pointer: str) -> bool:
    try:
        parse_pointer(pointer)
    except PointerSyntaxError:
        return False
    return True


def validate_json_pointer(pointer: str) -> str:
    """Return ``pointer`` unchanged, or raise. The shared pydantic field validator."""
    parse_pointer(pointer)
    return pointer


def parent_pointer(pointer: str) -> tuple[str, str]:
    """Split into ``(parent pointer, last token)``. The root has no parent."""
    tokens = parse_pointer(pointer)
    if not tokens:
        raise PointerSyntaxError("the whole-document pointer '' has no parent")
    return format_pointer(tokens[:-1]), tokens[-1]


def parse_array_index(token: str, length: int, *, allow_append: bool = False) -> int:
    """RFC 6901 array index: ``0`` or a digit run without leading zeros."""
    if token == ARRAY_APPEND_TOKEN:
        if allow_append:
            return length
        raise PointerResolutionError(
            "'-' addresses the position after the last array element and cannot be resolved"
        )
    if not token or not _DIGITS.issuperset(token) or (len(token) > 1 and token[0] == "0"):
        raise PointerResolutionError(
            f"array index must be '0' or a digit run without leading zeros, got {token!r}"
        )
    index = int(token)
    limit = length if allow_append else length - 1
    if index > limit:
        raise PointerResolutionError(f"array index {index} is out of range for length {length}")
    return index


def _step(node: Any, token: str) -> Any:
    if isinstance(node, dict):
        if token not in node:
            raise PointerResolutionError(f"object has no member {token!r}")
        return node[token]
    if isinstance(node, list):
        return node[parse_array_index(token, len(node))]
    raise PointerResolutionError(
        f"cannot descend into {type(node).__name__} with reference token {token!r}"
    )


def resolve_pointer(document: Any, pointer: str, *, default: Any = _MISSING) -> Any:
    """Resolve ``pointer`` against ``document``, or return ``default`` if given."""
    tokens = parse_pointer(pointer)
    node = document
    for depth, token in enumerate(tokens):
        try:
            node = _step(node, token)
        except PointerResolutionError as exc:
            if default is not _MISSING:
                return default
            failed_at = format_pointer(tokens[: depth + 1])
            raise PointerResolutionError(f"{pointer!r} failed at {failed_at!r}: {exc}") from None
    return node


def pointer_exists(document: Any, pointer: str) -> bool:
    """True when ``pointer`` addresses an existing node. A JSON ``null`` exists."""
    absent = object()
    return resolve_pointer(document, pointer, default=absent) is not absent
