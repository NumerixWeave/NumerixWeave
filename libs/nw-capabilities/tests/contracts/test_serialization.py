"""JSON round-trip for envelope and version objects."""

from __future__ import annotations

from nw_capabilities.contracts import (
    CompatibilityRange,
    DomainVersions,
    ErrorCode,
    ErrorEnvelope,
    RecoveryHint,
    SemanticVersion,
    VersionDomain,
)


def _versions(**overrides: SemanticVersion) -> DomainVersions:
    base = {
        "protocol": SemanticVersion(major=1, minor=0, patch=0),
        "provider": SemanticVersion(major=1, minor=0, patch=0),
        "document_schema": SemanticVersion(major=3, minor=2, patch=1),
        "authoring_profile": SemanticVersion(major=2, minor=0, patch=0),
        "run_event": SemanticVersion(major=1, minor=0, patch=0),
        "widget": SemanticVersion(major=1, minor=0, patch=0),
    }
    base.update(overrides)
    return DomainVersions(**base)


def test_semantic_version_json_round_trip() -> None:
    version = SemanticVersion(major=1, minor=4, patch=2)
    data = version.model_dump(mode="json")
    restored = SemanticVersion.model_validate(data)
    assert restored == version
    assert data == {"major": 1, "minor": 4, "patch": 2}


def test_domain_versions_json_round_trip() -> None:
    versions = _versions()
    restored = DomainVersions.model_validate(versions.model_dump(mode="json"))
    assert restored == versions
    assert restored.document_schema.minor == 2


def test_compatibility_range_json_round_trip() -> None:
    rng = CompatibilityRange(
        domain=VersionDomain.PROTOCOL,
        min_inclusive=SemanticVersion(major=1, minor=2, patch=0),
        max_exclusive=SemanticVersion(major=2, minor=0, patch=0),
    )
    restored = CompatibilityRange.model_validate(rng.model_dump(mode="json"))
    assert restored == rng
    assert restored.domain == VersionDomain.PROTOCOL


def test_error_envelope_json_round_trip() -> None:
    envelope = ErrorEnvelope(
        code=ErrorCode.INCOMPATIBLE_PROTOCOL_MAJOR,
        message="protocol major 2 is not compatible with required 1",
        pointer="/protocol",
        details={"provided": 2, "required": 1},
        producer_version=SemanticVersion(major=1, minor=0, patch=0),
        recovery_hints=(
            RecoveryHint(action="upgrade-client", message="install a protocol 2 client"),
        ),
    )
    data = envelope.model_dump(mode="json")
    restored = ErrorEnvelope.model_validate(data)
    assert restored == envelope
    assert data["code"] == ErrorCode.INCOMPATIBLE_PROTOCOL_MAJOR
    assert data["pointer"] == "/protocol"
    assert data["recovery_hints"][0]["action"] == "upgrade-client"


def test_models_are_frozen() -> None:
    version = SemanticVersion(major=1, minor=0, patch=0)
    envelope = ErrorEnvelope(
        code=ErrorCode.PROVIDER_DEGRADED,
        message="provider failed to load",
        producer_version=version,
    )
    try:
        version.major = 2  # type: ignore[misc]
    except Exception:
        version_frozen = True
    else:
        version_frozen = False
    try:
        envelope.message = "changed"  # type: ignore[misc]
    except Exception:
        envelope_frozen = True
    else:
        envelope_frozen = False
    assert version_frozen
    assert envelope_frozen
