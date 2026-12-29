"""Which NumerixWeave packages would run a case, down to their files.

A version number does not identify a source checkout: the files change while the number stays.
The record therefore holds a hash of the files of every package as well.
"""

from __future__ import annotations

import hashlib
import importlib.util
import re
from importlib import metadata
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from .files import file_sha256

_OURS = re.compile(r"^(nw|numerixweave)-")


class PackageRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    version: str
    #: Hash of the names and the content of the package's files. Empty when none were found.
    files_sha256: str = ""


def _module_folder(name: str) -> Path | None:
    """Where the import package of a distribution stands; it is found without importing it."""
    module = re.sub(r"[-.]+", "_", name.lower())
    for candidate in (module, module.removeprefix("nw_")):
        spec = importlib.util.find_spec(candidate)
        if spec is not None and spec.submodule_search_locations:
            return Path(next(iter(spec.submodule_search_locations)))
    return None


def _files_sha256(folder: Path) -> str:
    digest = hashlib.sha256()
    for file in sorted(item for item in folder.rglob("*") if item.is_file()):
        parts = file.relative_to(folder).parts
        # Python and the system write these while a package is only used.
        if any(part == "__pycache__" or part.startswith(".") for part in parts):
            continue
        digest.update(f"{'/'.join(parts)}\0{file_sha256(file)}\n".encode())
    return digest.hexdigest()


def installed_packages() -> tuple[PackageRecord, ...]:
    """Every installed NumerixWeave package, in the order of their names."""
    versions = {
        re.sub(r"[-_.]+", "-", name).lower(): item.version
        for item in metadata.distributions()
        if (name := item.metadata["Name"])
    }
    found = []
    for name in sorted(filter(_OURS.match, versions)):
        folder = _module_folder(name)
        found.append(
            PackageRecord(
                name=name,
                version=versions[name],
                files_sha256=_files_sha256(folder) if folder is not None else "",
            )
        )
    return tuple(found)


def package_differences(
    recorded: tuple[PackageRecord, ...], installed: tuple[PackageRecord, ...]
) -> list[str]:
    """What is installed now and was not at the freeze, one sentence per package."""
    if not recorded:
        return ["The lock file does not say which program files were installed at the freeze."]
    before = {item.name: item for item in recorded}
    now = {item.name: item for item in installed}
    found = []
    for name in sorted(before.keys() | now.keys()):
        old, new = before.get(name), now.get(name)
        if old == new:
            continue
        if old is None:
            found.append(f"{name} was not installed at the freeze.")
        elif new is None:
            found.append(f"{name} was installed at the freeze and is not now.")
        elif old.version != new.version:
            found.append(f"{name} is version {new.version}; at the freeze it was {old.version}.")
        else:
            found.append(f"The program files of {name} {new.version} differ from the freeze.")
    return found


__all__ = ["PackageRecord", "installed_packages", "package_differences"]
