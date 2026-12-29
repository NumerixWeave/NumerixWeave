"""The studies that the maintainers support, decided one by one.

``supported_studies.json`` ships with this package and is edited by hand; nothing here writes
it. An entry names the application and the kind of study, says which cases belong to it, and
keeps the date and the reason of the decision::

    {
      "app_id": "someapp",
      "study": "Linear-elastic homogenization, small strain",
      "applies_when": {
        "/physics/mechanics/formulation": ["small_strain"],
        "/materials/*/type": ["Elastic"]
      },
      "decided_on": "2027-01-31",
      "reason": "Laminate and Eshelby cases agree with the closed forms."
    }

``applies_when`` maps a field of the normalized document to the values that the decision
covers, and every line must hold. A ``*`` stands for every item of a list or mapping. A field
that is absent or empty does not match, unless ``null`` is one of the values.

This list is separate from an application's own mark for experimental options.
"""

from __future__ import annotations

import datetime
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .contracts.pointers import parse_pointer

SUPPORTED_STUDIES_FILE = Path(__file__).with_name("supported_studies.json")


def _values(node: Any, tokens: tuple[str, ...]) -> Iterator[Any]:
    if not tokens:
        yield node
        return
    token, rest = tokens[0], tokens[1:]
    if token == "*" and isinstance(node, (dict, list)):
        for item in node.values() if isinstance(node, dict) else node:
            yield from _values(item, rest)
    elif isinstance(node, dict) and token in node:
        yield from _values(node[token], rest)
    else:
        yield None


class SupportedStudy(BaseModel):
    """One decision: this application supports this kind of study."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    app_id: str = Field(min_length=1)
    study: str = Field(min_length=1)
    applies_when: dict[str, tuple[Any, ...]] = Field(min_length=1)
    decided_on: datetime.date
    reason: str = Field(min_length=1)

    @field_validator("applies_when")
    @classmethod
    def _names_fields_and_values(cls, value: dict[str, tuple[Any, ...]]) -> Any:
        for field, accepted in value.items():
            if not parse_pointer(field) or not accepted:
                raise ValueError("applies_when needs a JSON pointer and at least one value")
        return value

    def covers(self, app_id: str, normalized: Any) -> bool:
        if app_id != self.app_id:
            return False
        for field, accepted in self.applies_when.items():
            found = tuple(_values(normalized, tuple(parse_pointer(field))))
            if not found or not all(value in accepted for value in found):
                return False
        return True


class SupportedStudies(BaseModel):
    """The whole list."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    studies: tuple[SupportedStudy, ...] = ()

    @classmethod
    def load(cls, path: Path = SUPPORTED_STUDIES_FILE) -> SupportedStudies:
        return cls.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def covering(self, app_id: str, normalized: Any) -> SupportedStudy | None:
        return next((item for item in self.studies if item.covers(app_id, normalized)), None)


__all__ = ["SUPPORTED_STUDIES_FILE", "SupportedStudies", "SupportedStudy"]
