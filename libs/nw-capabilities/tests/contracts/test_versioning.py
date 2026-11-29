"""Compatible-minor / incompatible-major predicates and domain independence."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from nw_capabilities.contracts import (
    CompatibilityRange,
    DomainVersions,
    SemanticVersion,
    VersionDomain,
    is_compatible_minor,
    is_incompatible_major,
)


def _versions(**overrides: SemanticVersion) -> DomainVersions:
    base = {
        "protocol": SemanticVersion(major=1, minor=0, patch=0),
        "provider": SemanticVersion(major=1, minor=0, patch=0),
        "document_schema": SemanticVersion(major=1, minor=0, patch=0),
        "authoring_profile": SemanticVersion(major=1, minor=0, patch=0),
        "run_event": SemanticVersion(major=1, minor=0, patch=0),
        "widget": SemanticVersion(major=1, minor=0, patch=0),
    }
    base.update(overrides)
    return DomainVersions(**base)


def test_compatible_minor_same_major_different_minor() -> None:
    provided = SemanticVersion(major=1, minor=4, patch=0)
    required = SemanticVersion(major=1, minor=2, patch=0)
    assert is_compatible_minor(provided, required)
    assert not is_incompatible_major(provided, required)


def test_incompatible_major_rejected_by_predicate() -> None:
    provided = SemanticVersion(major=2, minor=0, patch=0)
    required = SemanticVersion(major=1, minor=9, patch=0)
    assert is_incompatible_major(provided, required)
    assert not is_compatible_minor(provided, required)


def test_unknown_compatible_minor_field_survives_json_round_trip() -> None:
    payload = {
        "major": 1,
        "minor": 1,
        "patch": 0,
        "experimental_flag": True,
    }
    version = SemanticVersion.model_validate(payload)
    dumped = version.model_dump(mode="json")
    assert dumped["experimental_flag"] is True
    restored = SemanticVersion.model_validate(dumped)
    assert restored.model_dump(mode="json")["experimental_flag"] is True


def test_unknown_minor_field_on_envelope_survives() -> None:
    from nw_capabilities.contracts import ErrorEnvelope

    payload = {
        "code": "provider_degraded",
        "message": "load failed",
        "producer_version": {"major": 1, "minor": 1, "patch": 0},
        "retry_after_ms": 250,
    }
    envelope = ErrorEnvelope.model_validate(payload)
    assert envelope.model_dump(mode="json")["retry_after_ms"] == 250


def test_protocol_minor_bump_does_not_require_other_domains() -> None:
    base = _versions()
    bumped = base.replace_domain(
        VersionDomain.PROTOCOL,
        SemanticVersion(major=1, minor=1, patch=0),
    )
    assert bumped.protocol.minor == 1
    assert bumped.provider == base.provider
    assert bumped.document_schema == base.document_schema
    assert bumped.authoring_profile == base.authoring_profile
    assert bumped.run_event == base.run_event
    assert bumped.widget == base.widget
    flags = bumped.compatibility(base)
    assert flags[VersionDomain.PROTOCOL] is True
    assert flags[VersionDomain.WIDGET] is True
    assert flags[VersionDomain.PROVIDER] is True


def test_incompatible_protocol_major_is_independent_of_widget() -> None:
    required = _versions()
    provided = required.replace_domain(
        VersionDomain.PROTOCOL,
        SemanticVersion(major=2, minor=0, patch=0),
    )
    flags = provided.compatibility(required)
    assert flags[VersionDomain.PROTOCOL] is False
    assert flags[VersionDomain.WIDGET] is True
    assert flags[VersionDomain.PROVIDER] is True
    assert flags[VersionDomain.DOCUMENT_SCHEMA] is True


def test_compatibility_range_contains_same_major_only() -> None:
    rng = CompatibilityRange(
        domain=VersionDomain.WIDGET,
        min_inclusive=SemanticVersion(major=1, minor=2, patch=0),
    )
    assert rng.contains(SemanticVersion(major=1, minor=2, patch=0))
    assert rng.contains(SemanticVersion(major=1, minor=9, patch=3))
    assert not rng.contains(SemanticVersion(major=1, minor=1, patch=0))
    assert not rng.contains(SemanticVersion(major=2, minor=0, patch=0))


def test_compatibility_range_max_exclusive() -> None:
    rng = CompatibilityRange(
        domain=VersionDomain.RUN_EVENT,
        min_inclusive=SemanticVersion(major=1, minor=0, patch=0),
        max_exclusive=SemanticVersion(major=1, minor=5, patch=0),
    )
    assert rng.contains(SemanticVersion(major=1, minor=4, patch=9))
    assert not rng.contains(SemanticVersion(major=1, minor=5, patch=0))


def test_compatibility_range_rejects_inverted_bounds() -> None:
    with pytest.raises(ValidationError):
        CompatibilityRange(
            domain=VersionDomain.PROVIDER,
            min_inclusive=SemanticVersion(major=1, minor=2, patch=0),
            max_exclusive=SemanticVersion(major=1, minor=2, patch=0),
        )
