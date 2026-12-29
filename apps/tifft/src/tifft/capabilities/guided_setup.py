"""The questions of TiFFT's physics page, and what each demo workflow sets for the answers.

A workflow's ``identity`` sets every switch that the questions control, also back to off, so a
document can change from any workflow to any other. Its ``starting_values`` fill only what the
document leaves open. Both are read from the workflow's demo. Neither names the grid, the
microstructure, the materials or an existing crack: the document needs those from its author.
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
from nw_capabilities.experimental import OPT_IN_FIELD

QUESTIONS: tuple[AuthoringQuestion, ...] = (
    AuthoringQuestion(
        id="deformation",
        text="How much does the material deform?",
        options=(
            QuestionOption(
                id="small",
                label="A little",
                description="Strains stay within a few percent; the load is given as six strains.",
            ),
            QuestionOption(
                id="large",
                label="A lot",
                description=(
                    "The shape changes clearly, as in rubber or a forming process; the load is "
                    "given as the nine components of the deformation gradient."
                ),
            ),
        ),
    ),
    AuthoringQuestion(
        id="behaviour",
        text="What is left after the load is removed?",
        options=(
            QuestionOption(
                id="elastic",
                label="Nothing",
                description="The material springs back to its original shape.",
            ),
            QuestionOption(
                id="permanent",
                label="A permanent deformation",
                description="Part of the deformation stays, as in a metal beyond its yield stress.",
            ),
        ),
    ),
    AuthoringQuestion(
        id="cracks",
        text="Does the material crack?",
        options=(
            QuestionOption(
                id="none",
                label="No",
                description="The material stays intact.",
            ),
            QuestionOption(
                id="held",
                label="It has a crack that does not grow (experimental)",
                description="A crack that you describe stays as it is while the load changes.",
            ),
            QuestionOption(
                id="grow",
                label="Yes, cracks start or grow",
                description="Cracks form and spread where the material is loaded enough.",
            ),
        ),
    ),
)

QUESTIONS_UNMATCHED = (
    "There is no ready setup for this combination of answers. Change an answer, or set the "
    "physics yourself in the fields of this page."
)


def _answers(deformation: str, behaviour: str, cracks: str) -> dict[str, tuple[str, ...]]:
    return {"deformation": (deformation,), "behaviour": (behaviour,), "cracks": (cracks,)}


#: Template id -> the answers that lead to its workflow.
ANSWERS: Mapping[str, Mapping[str, tuple[str, ...]]] = {
    "tifft.demo.01_elastic_pff_random_spheres.config": _answers("small", "elastic", "held"),
    "tifft.demo.02_constrained_damage.config": _answers("small", "elastic", "grow"),
    "tifft.demo.03_linear_elasticity_homogenization.config": _answers("small", "elastic", "none"),
    "tifft.demo.05_hyperelasticity_homogenization.config": _answers("large", "elastic", "none"),
    "tifft.demo.06_woven_fibre_orientation.config_hill": _answers("large", "permanent", "none"),
    "tifft.demo.07_anisotropic_plasticity.config": _answers("small", "permanent", "none"),
}

#: Template id -> why no answers lead to its workflow.
NO_ANSWERS_REASONS: Mapping[str, str] = {
    "tifft.demo.01_elastic_pff_random_spheres.config_wu_pfczm_24": (
        "Same physics as 02_constrained_damage, with another crack law on the material cards."
    ),
    "tifft.demo.04_linear_elasticity_spheres.config": (
        "Same physics as 03_linear_elasticity_homogenization, with another microstructure."
    ),
    "tifft.demo.06_woven_fibre_orientation.config": (
        "Same physics as 05_hyperelasticity_homogenization, with fibres on the material cards."
    ),
    "tifft.demo.07_seeded_damage_npz.config": (
        "Same physics as 02_constrained_damage, with the initial damage read from a file."
    ),
}
DEFAULT_REASON = "This demo has no answers of its own yet; start it from the list of demos."

#: Switch the questions control -> its schema default, for a demo that leaves it out. The
#: solver method is one of them: plasticity needs Newton iterations, which refuse the diagonal
#: preconditioner that the crack workflows use.
_SWITCH_DEFAULTS: Mapping[str, Any] = {
    "/physics/mechanics/formulation": "small_strain",
    "/physics/damage/enabled": False,
    "/physics/damage/model": "none",
    "/physics/damage/frozen": False,
    "/loading/control": "strain",
    "/solver/mechanical/type": "implicit_stag",
    "/solver/mechanical/linear_solver": "cg",
    "/solver/mechanical/preconditioner": "none",
}

#: Whole blocks where one value alone would not fit the others (steps and step size, the two
#: names of an FFT scheme). ``solver.mechanical.maxiter`` is left out because it cannot stand
#: beside the newer iteration limits.
_STARTING_PATHS = (
    "/solver/time",
    "/solver/fft",
    "/solver/mechanical/rtol",
    "/solver/mechanical/atol",
    "/solver/damage",
    "/loading/components",
    "/output/format",
    "/output/fields",
    "/output/frequency",
    "/optimization/ti_type",
)


def _set_values(values: Mapping[str, Any]) -> JsonPatch:
    return JsonPatch.model_validate(
        [{"op": "add", "path": path, "value": value} for path, value in values.items()]
    )


def seed_groups(template_id: str, document: Mapping[str, Any]) -> dict[str, Any]:
    """The answers and the two seed groups of the workflow made from one demo ``document``."""
    identity = {
        path: resolve_pointer(document, path, default=default)
        for path, default in _SWITCH_DEFAULTS.items()
    }
    # Never taken back: the user can have opted in for another option.
    if resolve_pointer(document, f"/{OPT_IN_FIELD}", default=None) is True:
        identity[f"/{OPT_IN_FIELD}"] = True
    if identity["/physics/damage/frozen"]:
        # A held crack is never solved for, and the schema refuses solver settings for it.
        identity["/solver/damage"] = None
    starting_values = {
        path: value
        for path in _STARTING_PATHS
        if path not in identity
        and (value := resolve_pointer(document, path, default=None)) is not None
    }
    groups: dict[str, Any] = {
        "answers": dict(ANSWERS.get(template_id, {})),
        "identity": _set_values(identity),
        "starting_values": _set_values(starting_values),
    }
    if not groups["answers"]:
        groups["no_answers_reason"] = NO_ANSWERS_REASONS.get(template_id, DEFAULT_REASON)
    return groups


__all__ = [
    "ANSWERS",
    "DEFAULT_REASON",
    "NO_ANSWERS_REASONS",
    "QUESTIONS",
    "QUESTIONS_UNMATCHED",
    "seed_groups",
]
