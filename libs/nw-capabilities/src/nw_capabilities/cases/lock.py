"""The lock file of a frozen case: what will run, with the hash of every input file.

It covers the case, its input files, the configuration made of them and the NumerixWeave
packages. It does not cover other Python packages, drivers or the machine.
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from .errors import CaseToolError
from .files import file_sha256
from .software import PackageRecord

LOCK_NAME = "experiment.lock.json"
CASE_NAME = "case.yaml"
#: Holds one folder for every run of the frozen case.
RUNS_FOLDER = "runs"


class LockedFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The field of the case that names the file.
    pointer: str
    path: str
    sha256: str


class ExperimentLock(BaseModel):
    """What was frozen, written next to the canonical case."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lock_version: Literal[1] = 1
    app_id: str
    package: str
    package_version: str
    #: The case file that was frozen. Relative input paths start from its folder.
    frozen_from: str
    frozen_from_sha256: str
    #: Hash of the canonical case next to this file.
    case_sha256: str
    #: Hash of the configuration that the application's run preparation makes of the case.
    run_revision: str
    inputs: tuple[LockedFile, ...] = ()
    #: Where the inputs were looked for after the folder of the case, when that was not the listed
    #: folder around it. The file leaves it out otherwise.
    start_folder: str | None = None
    #: The NumerixWeave packages that were installed.
    packages: tuple[PackageRecord, ...] = ()
    #: What the check said at the time, for the engineer to read before the run.
    warnings: tuple[str, ...] = ()
    frozen_at: datetime.datetime

    @classmethod
    def load(cls, path: Path) -> ExperimentLock:
        try:
            return cls.model_validate_json(path.read_bytes())
        except ValidationError as exception:
            raise CaseToolError(
                "lock_invalid", f"{path} is not a lock file that this version can read: {exception}"
            ) from exception

    def changes(self, folder: Path) -> list[str]:
        """What differs on disk from what was frozen in ``folder``."""
        expected = [(folder / CASE_NAME, self.case_sha256)]
        expected += [(Path(item.path), item.sha256) for item in self.inputs]
        found: list[str] = []
        for path, sha256 in expected:
            if not path.exists():
                found.append(f"{path} is missing.")
            elif file_sha256(path) != sha256:
                found.append(f"{path} has changed.")
        return found

    def original_note(self) -> str:
        """What became of the case file that was frozen; empty when it is the same.

        A run uses the frozen text, so a change of the original does not stop it.
        """
        original = Path(self.frozen_from)
        if not original.is_file():
            return f"{original} is not there any more. The frozen text of it is what runs."
        if file_sha256(original) != self.frozen_from_sha256:
            return f"{original} has changed since the freeze. The frozen text of it is what runs."
        return ""


__all__ = ["CASE_NAME", "LOCK_NAME", "RUNS_FOLDER", "ExperimentLock", "LockedFile"]
