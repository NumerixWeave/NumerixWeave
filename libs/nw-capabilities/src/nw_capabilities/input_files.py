"""Find the input files that a document names, wherever they stand in it.

An application lists the fields that hold a file path as JSON pointers. A ``*`` token stands
for every item of a list, so ``/pairs/*/path`` covers a case with any number of pairs.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable, Iterator
from os import PathLike
from pathlib import Path, PurePath
from typing import Any

from .contracts.pointers import escape_token, parse_pointer


def _matches(node: Any, tokens: tuple[str, ...], pointer: str) -> Iterator[tuple[str, str]]:
    if not tokens:
        if isinstance(node, (str, PathLike)):
            yield pointer, str(node)
        return
    token, rest = tokens[0], tokens[1:]
    if isinstance(node, dict) and token in node:
        yield from _matches(node[token], rest, f"{pointer}/{escape_token(token)}")
    elif isinstance(node, list) and token == "*":
        for index, item in enumerate(node):
            yield from _matches(item, rest, f"{pointer}/{index}")


def named_input_files(document: Any, fields: Iterable[str]) -> tuple[tuple[str, str], ...]:
    """The pointer and the authored path of every input file that ``document`` names."""
    return tuple(
        match for field in fields for match in _matches(document, tuple(parse_pointer(field)), "")
    )


def replace_input_file(document: Any, pointer: str, path: str) -> None:
    """Put ``path`` at ``pointer`` in ``document``. The location must exist."""
    *parents, last = parse_pointer(pointer)
    node = document
    for token in parents:
        node = node[int(token)] if isinstance(node, list) else node[token]
    node[last] = path


#: The keywords of an Abaqus input file whose ``INPUT=`` names a file that TiFEM's reader opens.
_FILE_KEYWORDS = frozenset({"INCLUDE", "NODE", "ELEMENT", "NSET", "ELSET"})
#: What stands between two commas of a keyword line. A comma in double quotes separates nothing.
_FIELD = re.compile(r'(?:[^",]|"[^"]*(?:"|$))+')
#: The UTF-8 byte-order mark, read as Latin-1.
_BOM = "\xef\xbb\xbf"


def _keyword_lines(path: Path) -> Iterator[str]:
    """Every keyword line of an Abaqus input file, joined with the lines that continue it."""
    parts: list[str] = []
    with path.open(encoding="latin-1") as lines:
        for number, raw in enumerate(lines):
            text = (raw.removeprefix(_BOM) if number == 0 else raw).strip()
            if not text or text.startswith("**"):
                continue
            if text[0] == "*":
                parts = []
            elif not parts:
                continue  # a data line
            parts.append(text.rstrip(", \t"))
            if not text.endswith(","):
                yield ",".join(parts)
                parts = []
    if parts:
        yield ",".join(parts)


def _file_of(line: str) -> tuple[str, str]:
    """The keyword of a keyword line and the file that it names; empty text for no file."""
    first, *others = _FIELD.findall(line)
    keyword = "".join(first.lstrip("*").split()).upper()
    if keyword in _FILE_KEYWORDS:
        for field in others:
            key, _, value = field.partition("=")
            if "".join(key.split()).upper() == "INPUT":
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] == '"':
                    value = value[1:-1]
                return keyword, "" if "\0" in value else value
    return keyword, ""


def _place(file: Path) -> Path:
    # Links in the folder are resolved, so a folder has one name. The file keeps its own name,
    # because the reader looks for further files beside a link and not beside its target.
    return Path(os.path.realpath(file.parent)) / file.name


def included_files(
    path: Path, may_open: Callable[[Path], bool] | None = None
) -> tuple[tuple[str, Path], ...]:
    """The files that TiFEM's reader opens for an Abaqus input file, besides the file itself.

    These are the files of ``*INCLUDE``, which can name further ones, and the data files of
    ``*NODE``, ``*ELEMENT``, ``*NSET`` and ``*ELSET``. Each comes as it is written and as it
    resolves. A relative name starts from the folder of ``path``; a file that stands only beside
    the file that names it is taken from there. TiFEM's tests compare this with its reader.

    The name of ``path`` ends in ``.inp``; the other files can have any name. A file that
    ``may_open`` refuses is listed when another file names it, but never opened.
    """
    first = _place(path)
    itself = Path(os.path.realpath(first))
    found: dict[Path, str] = {}
    waiting = [first] if path.suffix.lower() == ".inp" else []
    seen = set(waiting)
    while waiting:
        current = waiting.pop()
        if (may_open is not None and not may_open(current)) or not os.path.isfile(current):
            continue
        for keyword, name in map(_file_of, _keyword_lines(current)):
            if not name:
                continue
            target, beside = first.parent / name, current.parent / name
            if not os.path.isfile(target) and os.path.isfile(beside):
                target = beside
            target = _place(target)
            real = Path(os.path.realpath(target))
            if real != itself:
                found.setdefault(real, name)
            if keyword == "INCLUDE" and target not in seen:  # a data file names no files
                seen.add(target)
                waiting.append(target)
    return tuple((name, target) for target, name in found.items())


_usable_folders: tuple[Path, ...] = ()


def provide_usable_folders(folders: Iterable[Path]) -> None:
    """Make :func:`usable_folders` return ``folders`` in this process."""
    global _usable_folders
    _usable_folders = tuple(folders)


def usable_folders() -> tuple[Path, ...]:
    """The folders that the present provider call may read, with links resolved.

    Empty when the service has no allowed folders. An operation that finds the name of a file
    only while it reads another one compares the file with these.
    """
    return _usable_folders


def folder_files(
    folder: Path, may_open: Callable[[Path], bool] | None = None
) -> tuple[tuple[str, Path, bool], ...]:
    """Every file below ``folder``: its name from there, its real place, and whether it may be read.

    Links are followed, because an application that reads the folder follows them. A link to a
    place that ``may_open`` refuses is listed as it stands and not entered. A link back to a
    folder around it is left out.
    """
    found: list[tuple[str, Path, bool]] = []

    def look(current: Path, around: frozenset[str]) -> None:
        for entry in current.iterdir():
            name = entry.relative_to(folder).as_posix()
            place = os.path.realpath(entry)
            if entry.is_symlink() and may_open is not None and not may_open(Path(place)):
                found.append((name, Path(place), False))
            elif entry.is_dir():
                if place not in around:
                    look(entry, around | {place})
            elif entry.is_file():
                found.append((name, Path(place), True))

    look(folder, frozenset({os.path.realpath(folder)}))
    return tuple(sorted(found, key=lambda item: PurePath(item[0])))


__all__ = [
    "folder_files",
    "included_files",
    "named_input_files",
    "provide_usable_folders",
    "replace_input_file",
    "usable_folders",
]
