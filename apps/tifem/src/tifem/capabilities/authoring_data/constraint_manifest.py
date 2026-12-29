"""Constraint manifest model: a second encoding of the SimConfig validators for the GUI.

Entry points: :class:`Rule`, :class:`DisabledOption`, :class:`AllowedOption`,
:class:`ExposureRule`, :class:`ValidatorCurrencyAudit`, :class:`ConstraintManifest`
(``check`` / ``to_dict``). App-agnostic; the tifem adapter builds the concrete rules.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

#: Rule ``scope``: evaluate ``when`` / ``requires`` against the whole config.
SCOPE_CONFIG = "config"
#: Rule ``scope``: evaluate against EACH ``materials[i]`` element (relative paths).
SCOPE_MATERIAL = "material"

#: Unresolved-path marker, distinct from a present-but-null ``None``.
_MISSING = object()

# Clause RHS: a scalar (equality) or a predicate dict ({"gt": x}, ..., {"present": bool}).
ClauseSpec = object
Clause = tuple[str, ClauseSpec]


def _resolve(obj: object, path: str) -> object:
    """Resolve a dotted ``path`` in a dict tree, or ``_MISSING``.

    One ``[]`` segment (``materials[].Elastic.model``) maps the remainder over a
    list and returns the per-element results.
    """
    if "[]" in path:
        head, _, tail = path.partition("[]")
        seq = _resolve(obj, head.rstrip("."))
        if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)):
            return _MISSING
        tail = tail.lstrip(".")
        return [(_resolve(elem, tail) if tail else elem) for elem in seq]

    cur: object = obj
    for part in path.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return _MISSING
    return cur


def _match_scalar(actual: object, spec: ClauseSpec) -> bool:
    """True iff one resolved ``actual`` satisfies ``spec``.

    ``spec`` is a scalar (equality), ``{"present": bool}`` (resolved and non-null),
    or a numeric bound ``gt``/``gte``/``lt``/``lte`` (non-numbers never satisfy it).
    """
    if isinstance(spec, Mapping):
        if "present" in spec:
            present = actual is not _MISSING and actual is not None
            return present == bool(spec["present"])
        if actual is _MISSING or isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return False
        if "gt" in spec:
            return actual > spec["gt"]
        if "gte" in spec:
            return actual >= spec["gte"]
        if "lt" in spec:
            return actual < spec["lt"]
        if "lte" in spec:
            return actual <= spec["lte"]
        return False
    if actual is _MISSING:
        return False
    return actual == spec


def _clause_holds(obj: object, path: str, spec: ClauseSpec) -> bool:
    """True iff ``obj`` satisfies ``(path, spec)``; a ``[]`` path holds if any element does."""
    actual = _resolve(obj, path)
    if "[]" in path:
        if actual is _MISSING:
            actual = []
        return any(_match_scalar(v, spec) for v in actual)  # type: ignore[union-attr]
    return _match_scalar(actual, spec)


@dataclass(frozen=True)
class Violation:
    """One fired rejection: the rule, the offending field, and the message."""

    rule_id: str
    field_path: str
    message: str
    severity: str = "error"


@dataclass(frozen=True)
class ManifestVerdict:
    """The manifest's accept/reject verdict; ``rejecting_*`` expose the first violation, as ``SimConfig`` does."""

    ok: bool
    violations: tuple[Violation, ...] = ()

    @property
    def rejecting_field(self) -> str | None:
        return self.violations[0].field_path if self.violations else None

    @property
    def rejecting_rule(self) -> str | None:
        return self.violations[0].rule_id if self.violations else None


@dataclass(frozen=True)
class Rule:
    """One GUI constraint rule mirroring a named validator.

    When all ``when`` clauses hold, every ``requires`` clause must hold, else the
    first failing clause's path is the violation field. ``SCOPE_MATERIAL`` paths
    are relative to each ``materials[i]`` element.
    """

    id: str
    severity: str
    scope: str
    when: tuple[Clause, ...]
    requires: tuple[Clause, ...]
    message: str
    field_path: str
    source_validator: str
    kind: str
    suggested_patch: tuple[Clause, ...] = ()

    def _violation_for(self, obj: object, prefix: str) -> Violation | None:
        """Return a :class:`Violation` if ``obj`` fires this rule, else ``None``."""
        if not all(_clause_holds(obj, p, spec) for p, spec in self.when):
            return None
        for p, spec in self.requires:
            if not _clause_holds(obj, p, spec):
                field_path = f"{prefix}.{p}" if prefix else p
                return Violation(self.id, field_path, self.message, self.severity)
        return None

    def evaluate(self, config: Mapping[str, object]) -> Violation | None:
        """First violation of this rule in ``config`` (per material for ``SCOPE_MATERIAL``), or ``None``."""
        if self.scope == SCOPE_MATERIAL:
            materials = _resolve(config, "materials")
            if not isinstance(materials, Sequence) or isinstance(materials, (str, bytes)):
                return None
            for i, mat in enumerate(materials):
                violation = self._violation_for(mat, prefix=f"materials.{i}")
                if violation is not None:
                    return violation
            return None
        return self._violation_for(config, prefix="")

    def to_dict(self) -> dict[str, object]:
        """The JSON view (``when`` / ``requires`` as objects)."""
        out: dict[str, object] = {
            "id": self.id,
            "severity": self.severity,
            "scope": self.scope,
            "when": dict(self.when),
            "requires": dict(self.requires),
            "message": self.message,
            "field_path": self.field_path,
            "source_validator": self.source_validator,
            "kind": self.kind,
        }
        if self.suggested_patch:
            out["suggested_patch"] = dict(self.suggested_patch)
        return out


@dataclass(frozen=True)
class DisabledOption:
    """An option the GUI disables outright, with a plain reason.

    ``policy`` separates a product-policy disable from a not-implemented block.
    """

    path: str
    value: str
    reason: str
    policy: str
    source: str
    revisit_when: str = ""
    suggested_patch: tuple[Clause, ...] = ()

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "path": self.path,
            "value": self.value,
            "reason": self.reason,
            "policy": self.policy,
            "source": self.source,
        }
        if self.revisit_when:
            out["revisit_when"] = self.revisit_when
        if self.suggested_patch:
            out["suggested_patch"] = dict(self.suggested_patch)
        return out


@dataclass(frozen=True)
class AllowedOption:
    """An option a stale lesson flagged as blocked but current source allows."""

    path: str
    value: str
    corrects_claim: str
    evidence: tuple[str, ...]
    status: str = "allowed"

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "value": self.value,
            "status": self.status,
            "corrects_claim": self.corrects_claim,
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True)
class ExposureRule:
    """The GUI exposure level for one option value."""

    path: str
    value: str
    exposure: str
    note: str = ""

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "path": self.path,
            "value": self.value,
            "exposure": self.exposure,
        }
        if self.note:
            out["note"] = self.note
        return out


@dataclass(frozen=True)
class CurrencyCheck:
    """One validator-currency check: the validator exists and its scoping matches."""

    validator: str
    model: str
    present: bool
    tokens_ok: bool
    tokens: tuple[str, ...]
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.present and self.tokens_ok

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "validator": self.validator,
            "model": self.model,
            "present": self.present,
            "tokens_ok": self.tokens_ok,
            "tokens": list(self.tokens),
            "ok": self.ok,
        }
        if self.note:
            out["note"] = self.note
        return out


@dataclass(frozen=True)
class ValidatorCurrencyAudit:
    """The "validators are the current truth" verdict; must pass before rules are generated."""

    checks: tuple[CurrencyCheck, ...]

    @property
    def ok(self) -> bool:
        """True iff every audited validator is present with matching scoping."""
        return all(c.ok for c in self.checks)

    def failures(self) -> tuple[CurrencyCheck, ...]:
        return tuple(c for c in self.checks if not c.ok)

    def to_dict(self) -> dict[str, object]:
        return {"ok": self.ok, "checks": [c.to_dict() for c in self.checks]}


@dataclass(frozen=True)
class ConstraintManifest:
    """The whole GUI constraint manifest for one engine."""

    app: str
    app_status: str
    currency: ValidatorCurrencyAudit
    rules: tuple[Rule, ...]
    disabled_options: tuple[DisabledOption, ...]
    allowed_options: tuple[AllowedOption, ...] = ()
    exposure_levels: tuple[ExposureRule, ...] = ()
    version: int = 1

    def check(self, config: Mapping[str, object]) -> ManifestVerdict:
        """Evaluate ``config`` against the error rules, mirroring ``SimConfig`` on the GUI-option surface.

        Pass the defaulted config (``SimConfig(...).model_dump()``) so schema defaults
        are visible. Not reproduced here: monolithic coupling (``thermal.coupling`` and
        ``damage.coupling`` are disabled options, the limits of ``physics.coupling_mode`` are
        checked by ``SimConfig`` only), the MCV ``tau_relaxation``-required branch, the density/cp completeness
        checks, and ``severity="info"`` rules. Material-scope rules run before config
        rules, matching pydantic's validation order.
        """
        error_rules = [rule for rule in self.rules if rule.severity == "error"]
        ordered = [r for r in error_rules if r.scope == SCOPE_MATERIAL] + [
            r for r in error_rules if r.scope != SCOPE_MATERIAL
        ]
        violations = tuple(v for v in (rule.evaluate(config) for rule in ordered) if v is not None)
        return ManifestVerdict(ok=not violations, violations=violations)

    def rule_records(self) -> tuple[Mapping[str, object], ...]:
        """The rules as JSON-able mappings (what the adapter's ``constraints()`` returns)."""
        return tuple(
            {"app": self.app, "app_status": self.app_status, **rule.to_dict()}
            for rule in self.rules
        )

    def to_dict(self, *, repo_sha: str = "unknown", generated_at: str = "") -> dict[str, object]:
        """The full ``gui_constraint_manifest.json`` envelope; ``repo_sha`` / ``generated_at`` come from the CLI."""
        return {
            "version": self.version,
            "app": self.app,
            "app_status": self.app_status,
            "repo_sha": repo_sha,
            "generated_at": generated_at,
            "validator_currency": self.currency.to_dict(),
            "rules": [r.to_dict() for r in self.rules],
            "disabled_options": [d.to_dict() for d in self.disabled_options],
            "allowed_options": [a.to_dict() for a in self.allowed_options],
            "exposure_levels": [e.to_dict() for e in self.exposure_levels],
        }


__all__ = [
    "SCOPE_CONFIG",
    "SCOPE_MATERIAL",
    "AllowedOption",
    "ConstraintManifest",
    "CurrencyCheck",
    "DisabledOption",
    "ExposureRule",
    "ManifestVerdict",
    "Rule",
    "ValidatorCurrencyAudit",
    "Violation",
]
