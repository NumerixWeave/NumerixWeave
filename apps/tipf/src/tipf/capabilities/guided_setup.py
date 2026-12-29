"""The question of TiPF's model page, and what the guided workflow sets for the answer.

The workflow's ``identity`` selects the model and clears the two settings that only suit
another model. Its ``starting_values`` fill only what the document leaves open. Neither names
the grid, the materials or the boundary conditions.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from nw_capabilities.contracts import (
    AuthoringQuestion,
    JsonPatch,
    QuestionOption,
    resolve_pointer,
)

QUESTIONS: tuple[AuthoringQuestion, ...] = (
    AuthoringQuestion(
        id="system",
        text="What do you want to follow?",
        options=(
            QuestionOption(
                id="two_phase",
                label="One boundary between two phases or grains",
                description="The boundary moves until its energy and the two sides are in balance.",
            ),
            QuestionOption(
                id="three_phase",
                label="Three phases and a dissolved element",
                description="Phases grow or shrink while an element diffuses between them.",
            ),
        ),
    ),
)

QUESTIONS_UNMATCHED = (
    "There is no ready setup for this answer. Select the model 'multiphase_kks' in the Model "
    "field and fill in the pages that follow, or start from a demo with three phases."
)

ANSWERS: Mapping[str, tuple[str, ...]] = {"system": ("two_phase",)}

#: An initial condition is a name of one model and ``null`` is that model's default. The
#: temperature is refused by a model without a temperature field, as this one.
_IDENTITY: Mapping[str, Any] = {
    "/physics/model": "binary_allen_cahn",
    "/physics/initial_condition": None,
    "/physics/temperature": None,
}

#: ``/time`` is one block because the step size alone does not fit another number of steps.
_STARTING_PATHS = (
    "/time",
    "/solver/kind",
    "/output/frequency",
    "/output/format",
    "/output/fields",
    "/output/handoff",
    "/optimization/ti_type",
)


def _set_values(values: Mapping[str, Any]) -> JsonPatch:
    return JsonPatch.model_validate(
        [{"op": "add", "path": path, "value": value} for path, value in values.items()]
    )


def seed_groups(document: Mapping[str, Any] | None) -> dict[str, Any]:
    """The answers and the two seed groups; the starting values are those of ``document``."""
    starting_values = {
        path: value
        for path in _STARTING_PATHS
        if (value := resolve_pointer(document, path, default=None)) is not None
    }
    return {
        "answers": dict(ANSWERS),
        "identity": _set_values(_IDENTITY),
        "starting_values": _set_values(starting_values),
    }


__all__ = ["ANSWERS", "QUESTIONS", "QUESTIONS_UNMATCHED", "seed_groups"]
