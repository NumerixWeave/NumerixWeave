"""The list of supported studies: what an entry covers, and what is refused."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from nw_capabilities.supported_studies import SupportedStudies, SupportedStudy


def _study(**changes: Any) -> SupportedStudy:
    entry = {
        "app_id": "app",
        "study": "Elastic, small strain",
        "applies_when": {"/formulation": ["small_strain"], "/materials/*/type": ["Elastic"]},
        "decided_on": "2026-01-31",
        "reason": "agrees with the closed form",
    }
    return SupportedStudy.model_validate({**entry, **changes})


CASE = {"formulation": "small_strain", "materials": [{"type": "Elastic"}, {"type": "Elastic"}]}


def test_the_shipped_list_is_valid() -> None:
    studies = SupportedStudies.load()
    assert studies.studies
    assert {item.app_id for item in studies.studies} == {"tifem", "tifft", "tipf"}


def test_every_condition_must_hold_for_every_item() -> None:
    assert _study().covers("app", CASE)
    assert not _study().covers("other", CASE)
    assert not _study().covers("app", {**CASE, "formulation": "finite_strain"})
    mixed = [{"type": "Elastic"}, {"type": "Plastic"}]
    assert not _study().covers("app", {**CASE, "materials": mixed})


def test_absent_fields_do_not_match_unless_null_is_accepted() -> None:
    assert not _study().covers("app", {"formulation": "small_strain", "materials": []})
    assert not _study().covers("app", {"materials": CASE["materials"]})
    no_damage = _study(applies_when={"/damage": [None]})
    assert no_damage.covers("app", CASE) and no_damage.covers("app", {"damage": None})
    assert not no_damage.covers("app", {"damage": {"model": "phase_field"}})


@pytest.mark.parametrize(
    "changes",
    [
        {"applies_when": {}},
        {"applies_when": {"formulation": ["small_strain"]}},
        {"applies_when": {"/formulation": []}},
        {"reason": ""},
        {"decided_on": "soon"},
        {"approved": True},
    ],
)
def test_an_incomplete_entry_is_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _study(**changes)
