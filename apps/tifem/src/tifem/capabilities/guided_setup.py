"""The questions of TiFEM's Physics page, and what each workflow sets for the answers.

The answers choose a workflow (``SETUPS``). Its ``identity`` sets every switch that the
questions control, also back to off, so a document can change from any workflow to any other.
Its ``starting_values`` fill only what the document leaves open. Neither names the mesh or the
materials: a material block that the chosen physics needs is reported by ``evaluate_document``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from nw_capabilities.contracts import AuthoringQuestion, QuestionOption
from nw_capabilities.experimental import OPT_IN_FIELD

QUESTIONS_PAGE_ID = "tifem-physics"

QUESTIONS: tuple[AuthoringQuestion, ...] = (
    AuthoringQuestion(
        id="loading",
        text="How fast is the part loaded?",
        options=(
            QuestionOption(
                id="slow",
                label="Slowly",
                description="The load changes slowly, so the inertia of the part does not matter.",
            ),
            QuestionOption(
                id="fast",
                label="Fast",
                description="Impact, blast or shock: inertia and stress waves matter.",
            ),
        ),
    ),
    AuthoringQuestion(
        id="damage",
        text="How does the material fail?",
        options=(
            QuestionOption(
                id="none",
                label="It does not fail",
                description="The material deforms, elastically or plastically, without damage.",
            ),
            QuestionOption(
                id="tension",
                label="Cracks opened by tension",
                description="Cracks start and grow where the material is pulled apart.",
            ),
            QuestionOption(
                id="tension_shear",
                label="Cracks opened by tension, and shear bands",
                description="The material fails by opening cracks and by narrow bands of shear.",
            ),
            QuestionOption(
                id="voids",
                label="Growing pores",
                description="A ductile metal fails as small pores in it grow and join.",
            ),
        ),
    ),
    AuthoringQuestion(
        id="damage_rate",
        text="How does the damage follow the load?",
        options=(
            QuestionOption(
                id="at_once",
                label="At once",
                description="The damage is in balance with the load at every moment.",
            ),
            QuestionOption(
                id="delayed",
                label="With a delay",
                description="The damage needs a short time to grow, which you enter as a time.",
            ),
        ),
    ),
    AuthoringQuestion(
        id="heat",
        text="Does heat flow through the part?",
        options=(
            QuestionOption(
                id="none",
                label="No",
                description="The flow of heat through the part is left out.",
            ),
            QuestionOption(
                id="conduction",
                label="Yes, by conduction",
                description="Heat spreads from hot to cold regions, as in most heat problems.",
            ),
            QuestionOption(
                id="wave",
                label="Yes, as a wave of finite speed (experimental)",
                description=(
                    "Heat needs time to arrive, which matters for very short pulses; this option "
                    "is still being tested."
                ),
            ),
        ),
    ),
)

QUESTIONS_UNMATCHED = (
    "There is no ready setup for this combination of answers. Change an answer, or set the "
    "physics yourself in the fields of this page."
)

_ANY_RATE = ("at_once", "delayed")


@dataclass(frozen=True)
class GuidedSetup:
    """How one workflow is reached and what it sets; paths are JSON Pointers."""

    answers: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    #: Why no answers lead here. Empty when ``answers`` is given.
    no_answers_reason: str = ""
    identity: Mapping[str, Any] = field(default_factory=dict)
    starting_values: Mapping[str, Any] = field(default_factory=dict)


def _answers(
    loading: str, damage: str, damage_rate: str | tuple[str, ...], heat: str
) -> dict[str, tuple[str, ...]]:
    rates = (damage_rate,) if isinstance(damage_rate, str) else damage_rate
    return {"loading": (loading,), "damage": (damage,), "damage_rate": rates, "heat": (heat,)}


def _identity(
    analysis_type: str,
    *,
    damage: str = "none",
    pf_type: str | None = None,
    solver_approach: str = "history",
    heat: str = "none",
    total_lagrangian: bool = False,
) -> dict[str, Any]:
    """Every switch the questions control, with its value for one workflow.

    The values of an inactive physics matter too: ``solver_approach: explicit`` is checked with
    the damage off, and ``solver.thermal.type: implicit_mcv`` with the heat equation off.
    ``allow_experimental`` is set only where the workflow needs it (``implicit_mcv``) and is never
    taken back: the user can have opted in for another option.
    """
    wave = heat == "wave"
    values: dict[str, Any] = {
        "/physics/mechanics/analysis_type": analysis_type,
        "/physics/damage/enabled": damage != "none",
        "/physics/damage/model": damage,
        "/physics/damage/pf_type": pf_type,
        "/physics/damage/solver_approach": solver_approach,
        "/physics/thermal/enabled": heat != "none",
        "/physics/thermal/coupling": "staggered" if wave else "sequential",
        "/solver/thermal/type": "implicit_mcv" if wave else "implicit",
    }
    if wave:
        values[f"/{OPT_IN_FIELD}"] = True
    if total_lagrangian:
        values["/physics/mechanics/formulation"] = "total_lagrangian"
    return values


# solver_approach 'damage_solver' is refused without a solver.damage block.
_DAMAGE_SOLVER = {"/solver/damage/type": "staggered_iteration"}

SETUPS: Mapping[str, GuidedSetup] = {
    "elastic_smoke": GuidedSetup(
        answers=_answers("slow", "none", _ANY_RATE, "none"),
        identity=_identity("quasi_static"),
    ),
    "qs_tl_powerlaw_plastic": GuidedSetup(
        no_answers_reason=(
            "Same physics as elastic_smoke: whether the material yields is chosen on its card."
        ),
        identity=_identity("quasi_static", total_lagrangian=True),
    ),
    "explicit_dynamic_no_damage": GuidedSetup(
        answers=_answers("fast", "none", _ANY_RATE, "none"),
        identity=_identity("explicit_dynamic"),
    ),
    "pff_spall_history_seeded": GuidedSetup(
        answers=_answers("fast", "tension", "at_once", "none"),
        identity=_identity("explicit_dynamic", damage="phase_field", pf_type="spall"),
    ),
    "pff_spall_damage_solver": GuidedSetup(
        answers=_answers("slow", "tension", "at_once", "none"),
        identity=_identity(
            "quasi_static",
            damage="phase_field",
            pf_type="spall",
            solver_approach="damage_solver",
        ),
        starting_values=_DAMAGE_SOLVER,
    ),
    "pff_coupled_damage_solver": GuidedSetup(
        answers=_answers("fast", "tension_shear", "at_once", "none"),
        identity=_identity(
            "explicit_dynamic",
            damage="phase_field",
            pf_type="coupled",
            solver_approach="damage_solver",
        ),
        starting_values=_DAMAGE_SOLVER,
    ),
    "pff_spall_explicit_forward_euler": GuidedSetup(
        answers=_answers("fast", "tension", "delayed", "none"),
        identity=_identity(
            "explicit_dynamic", damage="phase_field", pf_type="spall", solver_approach="explicit"
        ),
        # The value of demo 20_spall_plate_impact_explicit, in seconds.
        starting_values={"/physics/damage/pf_viscosity": 1.0e-7},
    ),
    "pff_coupled_explicit_forward_euler": GuidedSetup(
        answers=_answers("fast", "tension_shear", "delayed", "none"),
        identity=_identity(
            "explicit_dynamic",
            damage="phase_field",
            pf_type="coupled",
            solver_approach="explicit",
        ),
        # The values of demo 21_expanding_shell_coupled, in seconds.
        starting_values={
            "/physics/damage/pf_viscosity": 5.0e-9,
            "/physics/damage/pf_viscosity_asb": 1.0e-8,
        },
    ),
    "gtn_explicit": GuidedSetup(
        answers=_answers("fast", "voids", "at_once", "none"),
        identity=_identity("explicit_dynamic", damage="gtn", total_lagrangian=True),
    ),
    "gtn_quasi_static": GuidedSetup(
        answers=_answers("slow", "voids", "at_once", "none"),
        identity=_identity("quasi_static", damage="gtn", total_lagrangian=True),
    ),
    "thermal_fourier": GuidedSetup(
        answers=_answers("slow", "none", _ANY_RATE, "conduction"),
        identity=_identity("quasi_static", heat="conduction"),
    ),
    "thermal_mcv": GuidedSetup(
        answers=_answers("fast", "none", _ANY_RATE, "wave"),
        # Quasi-static mechanics refuses implicit_mcv.
        identity=_identity("implicit_dynamic", heat="wave"),
    ),
    "cohesive_interface": GuidedSetup(
        no_answers_reason=(
            "Same physics as elastic_smoke: the interface comes from the cohesive block of the "
            "mesh and the cohesive material card."
        ),
        identity=_identity("quasi_static"),
    ),
    "anisotropic_orientation": GuidedSetup(
        no_answers_reason=(
            "Same physics as elastic_smoke: the anisotropic stiffness and its orientation are "
            "set on the material card."
        ),
        identity=_identity("quasi_static", total_lagrangian=True),
    ),
    "expert_yaml": GuidedSetup(
        no_answers_reason="It edits the document as it is and sets nothing."
    ),
}


__all__ = [
    "QUESTIONS",
    "QUESTIONS_PAGE_ID",
    "QUESTIONS_UNMATCHED",
    "SETUPS",
    "GuidedSetup",
]
