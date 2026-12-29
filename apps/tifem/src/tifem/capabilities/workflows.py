"""Workflow-card adapters and honest best-effort matching for TiFEM."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

from nw_capabilities.contracts import (
    CompatibilityPredicate,
    CompatibilityRange,
    CompletionHint,
    EvidenceKind,
    EvidenceRef,
    PatchBody,
    SupportMaturity,
    VersionDomain,
    Workflow,
    WorkflowStep,
    json_equal,
)

from .authoring import (
    coerce_schema_value,
    dotted_path_to_json_pointer,
    experimental_patch_paths,
    typed_json_patch,
    with_experimental_opt_in,
)
from .documents import APP_ID, DOCUMENT_VERSION, schema_bundle
from .guided_setup import SETUPS, GuidedSetup

_SEGMENT = re.compile(r"^(?P<name>[^\[\]]+)(?:\[(?P<index>\d*)\])?$")
_NON_IDENTITY_PATHS = frozenset(
    {
        "name",
        "mesh.file",
        "optimization.ti_type",
        "debug.*",
        "solver.time.total",
        "solver.time.dt",
        "solver.time.n_steps",
    }
)


@lru_cache(maxsize=1)
def load_workflow_cards() -> tuple[Any, ...]:
    """Load the current generated workflow-card authority, without its HTTP envelope."""
    from tifem.capabilities.authoring_data.authority import build_tifem_workflow_catalog_model

    return tuple(build_tifem_workflow_catalog_model().workflows)


def _compatibility() -> CompatibilityPredicate:
    from nw_capabilities.contracts import SemanticVersion

    return CompatibilityPredicate(
        app_id=APP_ID,
        schema_version=CompatibilityRange(
            domain=VersionDomain.DOCUMENT_SCHEMA,
            min_inclusive=DOCUMENT_VERSION,
            max_exclusive=SemanticVersion(major=2, minor=0, patch=0),
        ),
    )


def _evidence_for(card: Any) -> tuple[EvidenceRef, ...]:
    evidence: list[EvidenceRef] = []
    for seed in card.seed_configs:
        kind = EvidenceKind.DEMO if seed.kind == "demo" else EvidenceKind.DOCUMENT
        if seed.kind == "regression":
            kind = EvidenceKind.TEST
        evidence.append(
            EvidenceRef(
                kind=kind,
                reference=seed.path,
                note=seed.note or f"Current workflow evidence level: {seed.evidence}.",
                evidence_level=seed.evidence,
                seed_kind=seed.kind,
            )
        )
    return tuple(evidence)


def _reasons(card: Any) -> tuple[str, ...]:
    reasons = tuple(card.notes)
    if not card.gate_satisfied:
        reasons += (f"Evidence gate {card.gate!r} is not yet satisfied.",)
    return reasons


_GUIDED_STEPS: tuple[tuple[str, str, str, tuple[CompletionHint, ...]], ...] = (
    (
        "choose",
        "Choose",
        "tifem-choose",
        (CompletionHint(pointer="/name", message="Name the simulation."),),
    ),
    (
        "mesh",
        "Mesh",
        "tifem-mesh",
        (CompletionHint(pointer="/mesh/file", message="Choose a mesh file."),),
    ),
    (
        "materials",
        "Materials",
        "tifem-materials",
        (CompletionHint(pointer="/materials", message="Define at least one material."),),
    ),
    ("physics", "Physics", "tifem-physics", ()),
    ("regions-bcs", "Regions/BCs", "tifem-regions-bcs", ()),
    (
        "solver",
        "Solver",
        "tifem-solver",
        (CompletionHint(pointer="/solver/time", message="Define the time controls."),),
    ),
    ("output-run", "Output/Run", "tifem-output-run", ()),
)


def _steps_for(card: Any) -> tuple[WorkflowStep, ...]:
    if card.ui_status == "fallback":
        return (
            WorkflowStep(
                id=f"{card.id}-complete-document",
                title="Complete document",
                view_id="tifem-expert",
                page_id="tifem-expert-document",
            ),
        )
    return tuple(
        WorkflowStep(
            id=f"{card.id}-{step_id}",
            title=title,
            view_id="tifem-guided",
            completion=completion,
            page_id=page_id,
        )
        for step_id, title, page_id, completion in _GUIDED_STEPS
    )


# The part of a card's patch that starts a document and does not make the workflow.
_CARD_STARTING_PATHS = ("name", "solver.time.total", "solver.time.dt")


def _seed_groups(card: Any, schema: Mapping[str, Any]) -> dict[str, Any]:
    """The answers that lead to ``card`` and the two groups that turn a document into it."""
    setup = SETUPS.get(card.id, GuidedSetup())
    starting_values = {
        path: value for path, value in card.default_patch if path in _CARD_STARTING_PATHS
    }
    groups: dict[str, Any] = {
        "answers": dict(setup.answers),
        "identity": typed_json_patch(setup.identity, schema=schema),
        "starting_values": typed_json_patch(
            {**starting_values, **setup.starting_values}, schema=schema
        ),
    }
    if setup.no_answers_reason:
        groups["no_answers_reason"] = setup.no_answers_reason
    return groups


def build_workflows(*, cards: Sequence[Any] | None = None) -> tuple[Workflow, ...]:
    """Translate current cards while retaining their evidence and exposure data."""
    current = tuple(cards) if cards is not None else load_workflow_cards()
    schema = schema_bundle().root
    workflows: list[Workflow] = []
    for card in current:
        seed = None
        if card.default_patch:
            seed = PatchBody(
                patch=typed_json_patch(
                    with_experimental_opt_in(card.default_patch, schema=schema), schema=schema
                ),
            )
        experimental = bool(experimental_patch_paths(card.default_patch, schema=schema))
        workflows.append(
            Workflow(
                id=card.id,
                title=card.title,
                description=card.description,
                steps=_steps_for(card),
                applies_to=_compatibility(),
                seed=seed,
                evidence=_evidence_for(card),
                **_seed_groups(card, schema),
                ui_status=card.ui_status,
                confidence=card.confidence.slug,
                strongest_evidence=(
                    card.strongest_evidence.slug if card.strongest_evidence is not None else None
                ),
                gate=card.gate,
                gate_satisfied=card.gate_satisfied,
                reasons=_reasons(card),
                field_exposure=card.exposure_groups(),
                seed_status="scaffolded" if seed is not None else "generic",
                source="generated TiFEM workflow catalogue",
                **({"maturity": SupportMaturity.EXPERIMENTAL.value} if experimental else {}),
            )
        )
    return tuple(workflows)


def _dotted_values(document: Any, path: str) -> tuple[Any, ...]:
    current = (document,)
    for raw_segment in path.split("."):
        if raw_segment == "*":
            return current
        match = _SEGMENT.fullmatch(raw_segment)
        if match is None:
            return ()
        name = match.group("name")
        bracket = match.group("index")
        next_values: list[Any] = []
        for value in current:
            if not isinstance(value, Mapping) or name not in value:
                continue
            child = value[name]
            if bracket is None:
                next_values.append(child)
            elif isinstance(child, Sequence) and not isinstance(child, (str, bytes)):
                if bracket == "":
                    next_values.extend(child)
                elif int(bracket) < len(child):
                    next_values.append(child[int(bracket)])
        current = tuple(next_values)
        if not current:
            return ()
    return current


@dataclass(frozen=True)
class WorkflowCandidateMatch:
    """One workflow's explainable match score."""

    workflow_id: str
    score: float
    matched_paths: tuple[str, ...]
    mismatched_paths: tuple[str, ...]
    claim_count: int
    complete: bool


@dataclass(frozen=True)
class WorkflowMatchReport:
    """Selection report; a miss always points at the editable expert view."""

    matched_workflow_id: str | None
    confidence: Literal["exact", "probable", "none"]
    view_id: str
    reason: str
    candidates: tuple[WorkflowCandidateMatch, ...]
    editable: bool = True


@dataclass(frozen=True)
class _Claim:
    path: str
    expected: Any = None
    requires_presence: bool = False


def _identity_claims(card: Any, schema: Mapping[str, Any]) -> tuple[_Claim, ...]:
    claims: dict[str, _Claim] = {}
    for path, raw_value in card.default_patch:
        if path in _NON_IDENTITY_PATHS:
            continue
        pointer = dotted_path_to_json_pointer(path)
        claims[path] = _Claim(
            path=path,
            expected=coerce_schema_value(raw_value, pointer=pointer, schema=schema),
        )
    for knob in card.knobs:
        if knob.path in _NON_IDENTITY_PATHS:
            continue
        if knob.fixed_value is not None:
            pointer = dotted_path_to_json_pointer(knob.path)
            claims[knob.path] = _Claim(
                path=knob.path,
                expected=coerce_schema_value(
                    knob.fixed_value,
                    pointer=pointer,
                    schema=schema,
                ),
            )
        elif knob.exposure == "required" or (
            knob.exposure == "primary" and knob.path.startswith("materials[]")
        ):
            claims.setdefault(
                knob.path,
                _Claim(path=knob.path, requires_presence=True),
            )
    return tuple(claims.values())


def _candidate(
    document: Mapping[str, Any], card: Any, schema: Mapping[str, Any]
) -> WorkflowCandidateMatch | None:
    if card.ui_status == "fallback":
        return None
    claims = _identity_claims(card, schema)
    if not claims:
        return None
    matched: list[str] = []
    mismatched: list[str] = []
    for claim in claims:
        values = _dotted_values(document, claim.path)
        holds = (
            bool(values)
            if claim.requires_presence
            else any(json_equal(value, claim.expected) for value in values)
        )
        (matched if holds else mismatched).append(claim.path)
    return WorkflowCandidateMatch(
        workflow_id=card.id,
        score=len(matched) / len(claims),
        matched_paths=tuple(matched),
        mismatched_paths=tuple(mismatched),
        claim_count=len(claims),
        complete=not mismatched,
    )


def match_workflow(
    document: Mapping[str, Any],
    *,
    cards: Sequence[Any] | None = None,
) -> WorkflowMatchReport:
    """Best-effort match with an editable generic fallback.

    Exact matches prefer the most specific signature; ties and low or near-tied
    scores claim no workflow.
    """
    current = tuple(cards) if cards is not None else load_workflow_cards()
    schema = schema_bundle().root
    candidates = tuple(
        candidate
        for card in current
        if (candidate := _candidate(document, card, schema)) is not None
    )
    ranked = tuple(
        sorted(
            candidates,
            key=lambda item: (len(item.matched_paths), item.score, item.claim_count),
            reverse=True,
        )
    )
    exact = tuple(item for item in ranked if item.complete and item.claim_count >= 2)
    if exact:
        specificity = max(item.claim_count for item in exact)
        winners = tuple(item for item in exact if item.claim_count == specificity)
        if len(winners) == 1:
            return WorkflowMatchReport(
                matched_workflow_id=winners[0].workflow_id,
                confidence="exact",
                view_id="tifem-guided",
                reason="A unique most-specific workflow signature matched.",
                candidates=ranked,
            )
        return WorkflowMatchReport(
            matched_workflow_id=None,
            confidence="none",
            view_id="tifem-expert",
            reason="Equally specific workflow signatures are ambiguous; using editable fallback.",
            candidates=ranked,
        )

    if ranked and ranked[0].score >= 0.8 and len(ranked[0].matched_paths) >= 2:
        runner_up_matches = len(ranked[1].matched_paths) if len(ranked) > 1 else 0
        if len(ranked[0].matched_paths) > runner_up_matches:
            return WorkflowMatchReport(
                matched_workflow_id=ranked[0].workflow_id,
                confidence="probable",
                view_id="tifem-guided",
                reason="One partial workflow signature is materially stronger than the alternatives.",
                candidates=ranked,
            )

    return WorkflowMatchReport(
        matched_workflow_id=None,
        confidence="none",
        view_id="tifem-expert",
        reason="No unambiguous workflow signature matched; using fully editable fallback.",
        candidates=ranked,
    )


__all__ = [
    "WorkflowCandidateMatch",
    "WorkflowMatchReport",
    "build_workflows",
    "load_workflow_cards",
    "match_workflow",
]
