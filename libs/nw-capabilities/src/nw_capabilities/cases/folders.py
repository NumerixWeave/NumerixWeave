"""The folders that the case tools may read.

The list is a text file outside any project, with one folder per line, which the engineer
edits by hand. No tool writes it. The tools read files below these folders only, so that a
folder with someone else's data stays out of an assistant's reach until the engineer adds it.

The demonstration cases of a source checkout are always readable: they are part of
NumerixWeave.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .errors import CaseToolError

_FILE_NAME = "case-folders.txt"


def folder_list_file() -> Path:
    """Where the list is: one file per user, outside any project."""
    if os.name == "nt":  # pragma: no cover - exercised on Windows
        base = os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming"
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "numerixweave" / _FILE_NAME


def source_checkout() -> Path | None:
    """The NumerixWeave checkout that this package runs from, if any."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "examples").is_dir() and (parent / "apps").is_dir():
            return parent
    return None


@dataclass(frozen=True)
class CaseFolder:
    """A readable folder, and the directory in which providers work on its files."""

    path: Path
    provider_directory: Path


def _listed_folders(list_file: Path) -> tuple[CaseFolder, ...]:
    try:
        lines = list_file.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return ()
    folders: list[CaseFolder] = []
    for number, line in enumerate(lines, start=1):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        folder = Path(text).expanduser()
        if not folder.is_absolute():
            raise CaseToolError(
                "folder_list_invalid",
                f"{list_file}, line {number}: {text!r} is not an absolute path.",
            )
        resolved = folder.resolve()
        folders.append(CaseFolder(resolved, resolved))
    return tuple(folders)


def resolved_path(path: Path) -> Path:
    """``path.resolve()``, or a refusal that names what is wrong with the path."""
    try:
        resolved = path.resolve()
        resolved.exists()  # a name that the system cannot hold fails here, not later
    except (OSError, RuntimeError, ValueError) as exception:
        # In this order: a name that is too long, links that lead to each other, a null character.
        raise CaseToolError(
            "path_unusable", f"{str(path)[:200]!r} is not a usable path: {exception}"[:400]
        ) from None
    return resolved


def usable_start_folder(given: Path, name: str) -> Path:
    """``given`` with links resolved. A refusal calls it ``name``.

    Cases may take input files from anywhere below a start folder, so it cannot hold the home
    folder.
    """
    try:
        folder = given.expanduser().resolve(strict=True)
        usable = folder.is_dir()
    except (OSError, RuntimeError, ValueError):
        usable = False
    if not usable:
        raise CaseToolError(
            "start_folder_unusable", f"{name}: {str(given)!r} is not an existing folder."
        )
    if Path.home().resolve().is_relative_to(folder):
        raise CaseToolError(
            "start_folder_unusable",
            f"{name}: {folder} holds your whole home folder. Name the folder from which the cases "
            "name their input files, such as the NumerixWeave checkout.",
        )
    return folder


class CaseFolders:
    """The readable folders. The list is read again at every call, so an edit counts at once."""

    def __init__(self, list_file: Path | None = None, checkout: Path | None = None) -> None:
        self.list_file = list_file or folder_list_file()
        self.checkout = checkout or source_checkout()

    def readable(self) -> tuple[CaseFolder, ...]:
        listed = _listed_folders(self.list_file)
        if self.checkout is None:
            return listed
        # Demonstration cases name their files from the top of the checkout.
        return (CaseFolder(self.checkout / "examples", self.checkout), *listed)

    def containing(self, path: Path) -> tuple[Path, CaseFolder]:
        """Resolve ``path`` and find the readable folder around it; refuse any other path."""
        resolved = resolved_path(path)
        around = [item for item in self.readable() if resolved.is_relative_to(item.path)]
        if not around:
            raise CaseToolError(
                "folder_not_listed",
                f"{resolved} is not in a listed folder, so it was not opened. Only the engineer "
                f"can allow it, by adding its folder to {self.list_file} (one absolute path per "
                "line).",
            )
        return resolved, max(around, key=lambda item: len(item.path.parts))


__all__ = [
    "CaseFolder",
    "CaseFolders",
    "folder_list_file",
    "resolved_path",
    "source_checkout",
    "usable_start_folder",
]
