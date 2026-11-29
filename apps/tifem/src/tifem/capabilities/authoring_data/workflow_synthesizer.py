"""Synthesize GUI workflow cards (seed, evidence-derived confidence, UI status, exposure groups).

Entry points: :func:`synthesize_card`, :func:`resolve_ui_status`, :class:`WorkflowCatalog`.
Confidence comes only from the strongest seed evidence, so a requested ``primary``
is downgraded to ``candidate`` until the evidence exists. App-agnostic.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum

from tifem.capabilities.authoring_data.evidence import EvidenceLevel

#: Card-level, prominent — reserved for demo-backed (or stronger) workflows.
PRIMARY = "primary"
#: Selectable but not promoted: evidence-thin or gated workflows.
CANDIDATE = "candidate"
#: The always-available ``expert_yaml`` escape hatch.
FALLBACK = "fallback"

#: Statuses a workflow spec may request.
_REQUESTABLE = frozenset({PRIMARY, CANDIDATE, FALLBACK})

EXPOSURE_REQUIRED = "required"
EXPOSURE_PRIMARY = "primary"
EXPOSURE_COMMON = "common"
EXPOSURE_ADVANCED = "advanced"
EXPOSURE_EXPERT = "expert"
#: Not-applicable fields; listed after the five visible levels.
EXPOSURE_HIDDEN = "hidden"

#: The exposure levels, in GUI-prominence order (Required first, Hidden last).
EXPOSURE_ORDER: tuple[str, ...] = (
    EXPOSURE_REQUIRED,
    EXPOSURE_PRIMARY,
    EXPOSURE_COMMON,
    EXPOSURE_ADVANCED,
    EXPOSURE_EXPERT,
    EXPOSURE_HIDDEN,
)
_EXPOSURE_SET = frozenset(EXPOSURE_ORDER)

#: No gate: only the confidence floor applies.
GATE_NONE = ""
#: Satisfied once a seed reaches ``demo_backed``.
GATE_DEMO = "demo"
#: Satisfied once a seed reaches ``smoke_runnable``.
GATE_SMOKE = "smoke"


class ConfidenceLevel(IntEnum):
    """Coarse confidence derived from evidence, never asserted.

    ``high``: regression/smoke; ``medium``: demo; ``low``: schema/strategy/factory only;
    ``none``: hint-only, blocked or nothing.
    """

    none = 0
    low = 1
    medium = 2
    high = 3

    @property
    def slug(self) -> str:
        return self.name

    @classmethod
    def from_evidence(cls, level: EvidenceLevel | None) -> ConfidenceLevel:
        """Map the strongest evidence level to a confidence tier."""
        if level is None or level.is_hint_only or level == EvidenceLevel.blocked_source:
            return cls.none
        if level >= EvidenceLevel.regression_backed:
            return cls.high
        if level == EvidenceLevel.demo_backed:
            return cls.medium
        return cls.low


@dataclass(frozen=True)
class SeedConfig:
    """One workflow seed; ``kind`` is demo / regression / synthetic / recipe, ``evidence`` a ladder slug."""

    kind: str
    path: str
    evidence: str
    note: str = ""

    @property
    def evidence_level(self) -> EvidenceLevel:
        """The parsed evidence ladder level (raises on an unknown slug)."""
        return EvidenceLevel.from_slug(self.evidence)

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {"kind": self.kind, "path": self.path, "evidence": self.evidence}
        if self.note:
            out["note"] = self.note
        return out


@dataclass(frozen=True)
class KnobExposure:
    """One field's exposure level; ``fixed_value`` set when the workflow pins the field."""

    path: str
    exposure: str
    note: str = ""
    fixed_value: str | None = None

    def __post_init__(self) -> None:
        if self.exposure not in _EXPOSURE_SET:
            raise ValueError(
                f"KnobExposure.exposure {self.exposure!r} is not one of {EXPOSURE_ORDER}"
            )

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {"path": self.path, "exposure": self.exposure}
        if self.fixed_value is not None:
            out["fixed_value"] = self.fixed_value
        if self.note:
            out["note"] = self.note
        return out


def _strongest_evidence(seeds: Sequence[SeedConfig]) -> EvidenceLevel | None:
    """The strongest evidence level across a workflow's seeds (``None`` if seedless)."""
    levels = [s.evidence_level for s in seeds]
    return max(levels) if levels else None


def _gate_satisfied(gate: str, strongest: EvidenceLevel | None) -> bool:
    """Whether ``gate`` is met: demo gate needs ``demo_backed``+, smoke gate ``smoke_runnable``."""
    if gate == GATE_NONE:
        return True
    if strongest is None:
        return False
    if gate == GATE_DEMO:
        return strongest >= EvidenceLevel.demo_backed
    if gate == GATE_SMOKE:
        return strongest >= EvidenceLevel.smoke_runnable
    raise ValueError(f"unknown gate {gate!r}")


def resolve_ui_status(
    requested: str,
    confidence: ConfidenceLevel,
    gate: str,
    gate_satisfied: bool,
) -> str:
    """Resolve the effective UI status.

    ``fallback`` stays ``fallback``; a requested ``primary`` drops to ``candidate``
    unless confidence is at least ``medium`` and the gate is satisfied. Never upgrades.
    """
    if requested not in _REQUESTABLE:
        raise ValueError(f"requested status {requested!r} is not one of {sorted(_REQUESTABLE)}")
    if requested == FALLBACK:
        return FALLBACK
    status = requested
    if status == PRIMARY and confidence < ConfidenceLevel.medium:
        status = CANDIDATE
    if status == PRIMARY and gate and not gate_satisfied:
        status = CANDIDATE
    return status


@dataclass(frozen=True)
class WorkflowCard:
    """One synthesized catalogue card; build it with :func:`synthesize_card`, never by hand."""

    id: str
    title: str
    description: str
    ui_status: str
    confidence: ConfidenceLevel
    strongest_evidence: EvidenceLevel | None
    seed_configs: tuple[SeedConfig, ...]
    default_patch: tuple[tuple[str, str], ...]
    knobs: tuple[KnobExposure, ...]
    gate: str = GATE_NONE
    gate_satisfied: bool = True
    notes: tuple[str, ...] = field(default_factory=tuple)

    def exposure_groups(self) -> dict[str, list[str]]:
        """Field paths grouped by exposure level in :data:`EXPOSURE_ORDER`; every level is a key."""
        groups: dict[str, list[str]] = {level: [] for level in EXPOSURE_ORDER}
        for knob in self.knobs:
            groups[knob.exposure].append(knob.path)
        return groups

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "ui_status": self.ui_status,
            "confidence": self.confidence.slug,
            "strongest_evidence": (
                self.strongest_evidence.slug if self.strongest_evidence is not None else None
            ),
            "gate": self.gate,
            "gate_satisfied": self.gate_satisfied,
            "seed_configs": [s.to_dict() for s in self.seed_configs],
            "default_patch": dict(self.default_patch),
            "knobs": [k.to_dict() for k in self.knobs],
            "exposure": self.exposure_groups(),
            "notes": list(self.notes),
        }


def synthesize_card(
    *,
    id: str,
    title: str,
    description: str,
    requested_status: str,
    seeds: Sequence[SeedConfig],
    default_patch: Sequence[tuple[str, str]] = (),
    knobs: Sequence[KnobExposure] = (),
    gate: str = GATE_NONE,
    notes: Sequence[str] = (),
) -> WorkflowCard:
    """Synthesize one :class:`WorkflowCard`: confidence, gate and ``ui_status`` are computed."""
    seeds_t = tuple(seeds)
    strongest = _strongest_evidence(seeds_t)
    confidence = ConfidenceLevel.from_evidence(strongest)
    gate_satisfied = _gate_satisfied(gate, strongest)
    ui_status = resolve_ui_status(requested_status, confidence, gate, gate_satisfied)
    return WorkflowCard(
        id=id,
        title=title,
        description=description,
        ui_status=ui_status,
        confidence=confidence,
        strongest_evidence=strongest,
        seed_configs=seeds_t,
        default_patch=tuple(default_patch),
        knobs=tuple(knobs),
        gate=gate,
        gate_satisfied=gate_satisfied,
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class WorkflowCatalog:
    """The workflow catalogue for one engine; stub engines carry an empty one with ``app_status="planned"``."""

    app: str
    app_status: str
    workflows: tuple[WorkflowCard, ...]
    version: int = 1

    def card(self, workflow_id: str) -> WorkflowCard | None:
        """The card with ``workflow_id`` (or ``None`` if absent)."""
        return next((w for w in self.workflows if w.id == workflow_id), None)

    def to_dict(self, *, repo_sha: str = "unknown", generated_at: str = "") -> dict[str, object]:
        """The full ``gui_workflow_catalog.json`` envelope; ``repo_sha`` / ``generated_at`` come from the CLI."""
        return {
            "version": self.version,
            "app": self.app,
            "app_status": self.app_status,
            "repo_sha": repo_sha,
            "generated_at": generated_at,
            "workflows": [w.to_dict() for w in self.workflows],
        }


__all__ = [
    "CANDIDATE",
    "EXPOSURE_ADVANCED",
    "EXPOSURE_COMMON",
    "EXPOSURE_EXPERT",
    "EXPOSURE_HIDDEN",
    "EXPOSURE_ORDER",
    "EXPOSURE_PRIMARY",
    "EXPOSURE_REQUIRED",
    "FALLBACK",
    "GATE_DEMO",
    "GATE_NONE",
    "GATE_SMOKE",
    "PRIMARY",
    "ConfidenceLevel",
    "KnobExposure",
    "SeedConfig",
    "WorkflowCard",
    "WorkflowCatalog",
    "resolve_ui_status",
    "synthesize_card",
]
