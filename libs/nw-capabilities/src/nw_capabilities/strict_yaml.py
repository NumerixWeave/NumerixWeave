"""YAML and JSON loading for configuration files that people and programs write.

Both parsers keep the last value of a repeated key and say nothing, so an input file with a
leftover line runs with a value its author did not mean. They also fail with whatever Python
raises on text that no configuration file needs: thousands of nested lists, an integer of
five thousand digits, or a few aliases that expand to gigabytes. The applications load their
configuration files through :func:`load_yaml` and :func:`load_json` instead, which report
every such text as a ``yaml.YAMLError``.

The module needs PyYAML, which ``nw-capabilities`` does not install: every application that
reads YAML depends on it already. Nothing else in this package imports it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import yaml

from .contracts.pointers import format_pointer

#: Levels of nesting. The deepest configuration shipped with the applications has under 15.
MAX_DEPTH = 100
#: Values after every alias is written out in full.
MAX_VALUES = 2_000_000


class UnusableDocumentError(yaml.YAMLError, ValueError):
    """The text cannot be read as a configuration, although its syntax may be right."""


class DuplicateKeyError(yaml.YAMLError, ValueError):
    """A mapping gives the same key more than once.

    ``pointer`` addresses the repeated key; it is empty for JSON, whose parser reports no
    position. ``line`` and ``first_line`` are 1-based, or ``None`` for JSON.
    """

    def __init__(
        self,
        key: str,
        *,
        pointer: str = "",
        problem_mark: Any = None,
        first_mark: Any = None,
    ) -> None:
        self.key = key
        self.pointer = pointer
        self.problem_mark = problem_mark
        self.line = None if problem_mark is None else int(problem_mark.line) + 1
        self.first_line = None if first_mark is None else int(first_mark.line) + 1
        where = f" at {pointer}" if pointer else ""
        lines = "" if self.line is None else f" (lines {self.first_line} and {self.line})"
        super().__init__(f"key {key!r}{where} is given more than once{lines}; keep one of them")


def _refuse_repeated_keys(
    loader: yaml.SafeLoader, node: yaml.Node, path: tuple[str, ...], seen: set[int]
) -> None:
    # An aliased node is shared by every place that uses it, and can contain itself.
    if id(node) in seen:
        return
    seen.add(id(node))
    if isinstance(node, yaml.SequenceNode):
        for index, child in enumerate(node.value):
            _refuse_repeated_keys(loader, child, (*path, str(index)), seen)
    elif isinstance(node, yaml.MappingNode):
        first_marks: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            # Compare constructed keys, as the resulting dict does: `a` and "a" are one key.
            # A merge key (`<<`) stays a key here, so a value that overrides a merged one is
            # not a repetition. Only scalars can be keys of a configuration mapping.
            if isinstance(key_node, yaml.ScalarNode):
                if key_node.tag == "tag:yaml.org,2002:merge":
                    key: Any = "<<"
                else:
                    key = loader.construct_object(key_node, deep=True)
                child_path = (*path, str(key))
                if key in first_marks:
                    raise DuplicateKeyError(
                        str(key),
                        pointer=format_pointer(child_path),
                        problem_mark=key_node.start_mark,
                        first_mark=first_marks[key],
                    )
                first_marks[key] = key_node.start_mark
            else:
                child_path = path
            _refuse_repeated_keys(loader, value_node, child_path, seen)


_TOO_DEEP = f"the document is nested deeper than {MAX_DEPTH} levels"


def _count_values(node: yaml.Node, depth: int, counts: dict[int, int | None]) -> int:
    """Number of values below ``node`` with its aliases written out."""
    if depth > MAX_DEPTH:
        raise UnusableDocumentError(_TOO_DEEP)
    if id(node) in counts:
        known = counts[id(node)]
        if known is None:
            line = int(node.start_mark.line) + 1
            raise UnusableDocumentError(f"the value at line {line} contains an alias of itself")
        return known
    counts[id(node)] = None
    total = 1
    if isinstance(node, yaml.SequenceNode):
        children = node.value
    elif isinstance(node, yaml.MappingNode):
        children = [part for pair in node.value for part in pair]
    else:
        children = []
    for child in children:
        total += _count_values(child, depth + 1, counts)
        if total > MAX_VALUES:
            raise UnusableDocumentError(
                f"the document holds more than {MAX_VALUES} values once its aliases are written out"
            )
    counts[id(node)] = total
    return total


def load_yaml(text: str, *, allow_repeated_keys: bool = False) -> Any:
    """Load one YAML document like ``yaml.safe_load``, refusing repeated keys.

    ``allow_repeated_keys`` is for a caller that only asks what kind of document this is.

    Raises:
        DuplicateKeyError: a mapping gives a key more than once.
        yaml.YAMLError: the text is not valid YAML, or cannot be used as a configuration.
    """
    loader = yaml.SafeLoader(text)
    try:
        node = loader.get_single_node()
        if node is None:
            return None
        _count_values(node, 0, {})
        if not allow_repeated_keys:
            _refuse_repeated_keys(loader, node, (), set())
        return _usable(loader.construct_document(node))
    except yaml.YAMLError:
        raise
    except RecursionError as exception:
        raise UnusableDocumentError(_TOO_DEEP) from exception
    except (ValueError, ArithmeticError) as exception:
        # The constructors for numbers and dates let Python's own error through.
        raise UnusableDocumentError(f"a value cannot be read: {exception}") from exception
    finally:
        loader.dispose()


def _usable(value: Any) -> Any:
    """Return ``value``, or refuse text that no file or message can carry."""
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exception:
            raise UnusableDocumentError(
                f"a text holds half of a character pair: {value[:40]!a}"
            ) from exception
        if "\0" in value:
            raise UnusableDocumentError(f"a text holds a null character: {value[:40]!a}")
    elif isinstance(value, dict):
        for key, child in value.items():
            _usable(key)
            _usable(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _usable(child)
    return value


def _object_without_repeats(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateKeyError(key)
        result[key] = value
    return result


def _depth(value: Any) -> int:
    level, depth = [value], 0
    while level:
        depth += 1
        level = [
            child
            for item in level
            if isinstance(item, (dict, list))
            for child in (item.values() if isinstance(item, dict) else item)
        ]
    return depth


def load_json(text: str, *, allow_repeated_keys: bool = False) -> Any:
    """Load JSON like ``json.loads``, refusing repeated keys.

    Raises:
        DuplicateKeyError: an object gives a key more than once.
        UnusableDocumentError: the text cannot be used as a configuration.
        json.JSONDecodeError: the text is not valid JSON.
    """
    hook = None if allow_repeated_keys else _object_without_repeats
    try:
        value = json.loads(text, object_pairs_hook=hook)
    except (json.JSONDecodeError, DuplicateKeyError):
        raise
    except RecursionError as exception:
        raise UnusableDocumentError(_TOO_DEEP) from exception
    except ValueError as exception:
        raise UnusableDocumentError(f"a value cannot be read: {exception}") from exception
    if _depth(value) > MAX_DEPTH:
        raise UnusableDocumentError(_TOO_DEEP)
    return _usable(value)


def non_finite_pointer(value: Any, path: tuple[str, ...] = ()) -> str | None:
    """Pointer of the first NaN or infinity in ``value``, or ``None``.

    YAML can write both; the capability protocol is JSON and cannot carry them.
    """
    if isinstance(value, float):
        return None if math.isfinite(value) else format_pointer(path)
    if isinstance(value, dict):
        children: Any = value.items()
    elif isinstance(value, (list, tuple)):
        children = enumerate(value)
    else:
        return None
    for key, child in children:
        pointer = non_finite_pointer(child, (*path, str(key)))
        if pointer is not None:
            return pointer
    return None


def opening_comment(text: str, limit: int = 240) -> str:
    """The first paragraph of the comment at the top of a YAML file, as one line.

    Lines of the comment that only draw a rule are skipped.
    """
    words: list[str] = []
    for line in text.splitlines():
        if not line.startswith("#"):
            if line.strip():
                break
            if words:
                break
            continue
        content = line.lstrip("#").strip()
        if not any(character.isalnum() for character in content):
            if words:
                break
            continue
        words.extend(content.split())
    paragraph = " ".join(words)
    return paragraph if len(paragraph) <= limit else paragraph[: limit - 6].rstrip() + " [...]"


def about_case(file: Path) -> str:
    """What a demonstration case is for: its opening comment, or the start of its README."""
    try:
        words = opening_comment(file.read_text(encoding="utf-8"))
        readme = file.with_name("README.md")
        if words or not readme.is_file():
            return words
        text = readme.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return ""
    title, _, body = text.partition("\n")
    title = title.lstrip("# ").replace("*", "").replace("`", "").strip()
    prose = [
        " ".join(block.split())
        for block in body.split("\n\n")
        if block.strip() and block.strip()[0] not in "#|-<>!`["
    ]
    words = f"{title}: {prose[0]}" if prose else title
    words = words.replace("**", "").replace("`", "")
    return words if len(words) <= 240 else words[:234].rstrip() + " [...]"


__all__ = [
    "MAX_DEPTH",
    "MAX_VALUES",
    "DuplicateKeyError",
    "UnusableDocumentError",
    "about_case",
    "load_json",
    "load_yaml",
    "non_finite_pointer",
    "opening_comment",
]
