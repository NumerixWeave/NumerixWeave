"""Assign each combo its strongest evidence level, GUI bucket and missing target levels.

Entry points: :func:`classify_combo`, :func:`classify_combos`, :func:`render_combo_markdown`.
App-agnostic: it classifies whatever evidence refs the tifem adapter hands it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from tifem.capabilities.authoring_data.evidence import EvidenceLevel

#: The combo is demo- or regression-backed (or smoke-runnable): expose it.
PRIMARY_CANDIDATE = "primary_candidate"
#: On the spine but only schema/strategy/factory-deep: advanced, never blocked.
ADVANCED_CANDIDATE = "advanced_candidate"
#: The source explicitly rejects the combo (``blocked_source``).
BLOCKED = "blocked"
#: No runnable-spine evidence at all (only hint-only markers, or nothing).
INSUFFICIENT_EVIDENCE = "insufficient_evidence"

#: Levels a combo should reach; any it lacks are reported as missing evidence.
DEFAULT_TARGET_LEVELS: tuple[EvidenceLevel, ...] = (
    EvidenceLevel.demo_backed,
    EvidenceLevel.regression_backed,
)


@dataclass(frozen=True)
class EvidenceRef:
    """One evidence reference: a ladder level and the repo-relative artifact backing it."""

    level: EvidenceLevel
    path: str
    detail: str = ""


@dataclass(frozen=True)
class ComboEvidenceInput:
    """A combo plus the raw (unsorted, possibly duplicate) evidence gathered for it."""

    id: str
    paths: tuple[tuple[str, str], ...]
    evidence: tuple[EvidenceRef, ...]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClassifiedCombo:
    """A combo after classification; ``evidence`` is de-duplicated, strongest first."""

    id: str
    paths: tuple[tuple[str, str], ...]
    evidence: tuple[EvidenceRef, ...]
    classification: str
    strongest: EvidenceLevel | None
    missing_evidence: tuple[str, ...]
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def path_map(self) -> dict[str, str]:
        """The combo's ``paths`` as an ordered ``dict``."""
        return dict(self.paths)


def default_classify(strongest: EvidenceLevel | None) -> str:
    """Map the strongest evidence level to a classification bucket.

    Hint-only or ``None`` -> insufficient; ``blocked_source`` -> blocked;
    ``demo_backed`` or stronger -> primary; other spine levels -> advanced.
    """
    if strongest is None or strongest.is_hint_only:
        return INSUFFICIENT_EVIDENCE
    if strongest == EvidenceLevel.blocked_source:
        return BLOCKED
    if strongest >= EvidenceLevel.demo_backed:
        return PRIMARY_CANDIDATE
    return ADVANCED_CANDIDATE


def _dedup_sorted(evidence: Sequence[EvidenceRef]) -> tuple[EvidenceRef, ...]:
    """De-duplicate by ``(level, path)`` and sort strongest-first (stable within a level)."""
    seen: dict[tuple[int, str], EvidenceRef] = {}
    for ref in evidence:
        seen.setdefault((int(ref.level), ref.path), ref)
    return tuple(sorted(seen.values(), key=lambda r: int(r.level), reverse=True))


def classify_combo(
    item: ComboEvidenceInput,
    *,
    target_levels: Sequence[EvidenceLevel] = DEFAULT_TARGET_LEVELS,
    classify: Callable[[EvidenceLevel | None], str] = default_classify,
) -> ClassifiedCombo:
    """Classify one combo: strongest level, bucket, and missing target levels."""
    evidence = _dedup_sorted(item.evidence)
    strongest = evidence[0].level if evidence else None
    present = {ref.level for ref in evidence}
    missing = tuple(level.slug for level in target_levels if level not in present)
    return ClassifiedCombo(
        id=item.id,
        paths=item.paths,
        evidence=evidence,
        classification=classify(strongest),
        strongest=strongest,
        missing_evidence=missing,
        notes=tuple(item.notes),
    )


def classify_combos(
    items: Sequence[ComboEvidenceInput],
    *,
    target_levels: Sequence[EvidenceLevel] = DEFAULT_TARGET_LEVELS,
    classify: Callable[[EvidenceLevel | None], str] = default_classify,
) -> tuple[ClassifiedCombo, ...]:
    """Classify every combo (order preserved)."""
    return tuple(
        classify_combo(item, target_levels=target_levels, classify=classify) for item in items
    )


def _fmt_paths(paths: Sequence[tuple[str, str]]) -> str:
    return "; ".join(f"`{p}`=`{v}`" for p, v in paths)


def _fmt_evidence(evidence: Sequence[EvidenceRef]) -> str:
    if not evidence:
        return "—"
    return "<br>".join(f"`{ref.level.slug}` `{ref.path}`" for ref in evidence)


def render_combo_markdown(
    classified: Sequence[ClassifiedCombo],
    *,
    title: str = "Combo classification",
) -> str:
    """Render a markdown table of classified combos (text ends with a newline)."""
    lines = [f"## {title}", ""]
    lines.append("| Combo | Paths | Classification | Strongest | Evidence | Missing |")
    lines.append("|---|---|---|---|---|---|")
    for combo in classified:
        strongest = combo.strongest.slug if combo.strongest is not None else "—"
        missing = ", ".join(f"`{m}`" for m in combo.missing_evidence) or "—"
        lines.append(
            f"| `{combo.id}` | {_fmt_paths(combo.paths)} | {combo.classification} "
            f"| `{strongest}` | {_fmt_evidence(combo.evidence)} | {missing} |"
        )
    lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


__all__ = [
    "ADVANCED_CANDIDATE",
    "BLOCKED",
    "DEFAULT_TARGET_LEVELS",
    "INSUFFICIENT_EVIDENCE",
    "PRIMARY_CANDIDATE",
    "ClassifiedCombo",
    "ComboEvidenceInput",
    "EvidenceRef",
    "classify_combo",
    "classify_combos",
    "default_classify",
    "render_combo_markdown",
]
