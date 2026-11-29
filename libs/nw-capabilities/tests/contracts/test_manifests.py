"""Manifests and the inventory: degraded installations described honestly."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from pydantic import ValidationError

from nw_capabilities.contracts import (
    AppInventory,
    AppManifest,
    AppStatus,
    CapabilitySpec,
    DomainVersions,
    ErrorCode,
    ErrorEnvelope,
    InstalledApp,
    ProviderHealth,
    SchemaRef,
    SemanticVersion,
    VersionDomain,
    check_manifest_compatibility,
    duplicate_provider_error,
)

V1 = SemanticVersion(major=1, minor=0, patch=0)
V1_2 = SemanticVersion(major=1, minor=2, patch=0)
V2 = SemanticVersion(major=2, minor=0, patch=0)
SCHEMA_ID = "https://numerixweave.invalid/schemas/mockapp/case"

ManifestFactory = Callable[..., AppManifest]
VersionFactory = Callable[..., DomainVersions]


def test_a_manifest_declares_all_six_versions_independently(mock_manifest: ManifestFactory) -> None:
    manifest = mock_manifest()
    assert manifest.versions.document_schema == V1_2
    assert manifest.versions.authoring_profile == V2
    assert manifest.versions.protocol == V1


def test_declaring_a_capability_is_not_offering_it(mock_manifest: ManifestFactory) -> None:
    manifest = mock_manifest()
    assert "run.execute" in manifest.capability_ids
    assert not manifest.supports("run.execute")
    assert manifest.supports("document.evaluate")
    assert manifest.capability("nope.missing") is None


def test_the_primary_schema_version_must_match_the_domain_version(
    mock_manifest: ManifestFactory,
) -> None:
    with pytest.raises(ValidationError, match="primary document schema version"):
        mock_manifest(document_schemas=(SchemaRef(schema_id=SCHEMA_ID, version=V1),))


def test_a_manifest_needs_a_format_and_a_schema(mock_manifest: ManifestFactory) -> None:
    with pytest.raises(ValidationError, match="document format"):
        mock_manifest(document_formats=())
    with pytest.raises(ValidationError, match="document schema"):
        mock_manifest(document_schemas=())


def test_capability_ids_are_unique_within_a_manifest(mock_manifest: ManifestFactory) -> None:
    duplicate = CapabilitySpec(id="document.evaluate", title="Evaluate again", contract_version=V1)
    with pytest.raises(ValidationError, match="unique"):
        mock_manifest(
            capabilities=(
                CapabilitySpec(id="document.evaluate", title="Evaluate", contract_version=V1),
                duplicate,
            )
        )


def test_a_failed_provider_is_still_listed() -> None:
    """A crashing provider degrades one app record; it does not vanish (design/02 §3)."""
    error = ErrorEnvelope(
        code=ErrorCode.PROVIDER_DEGRADED,
        message="mockapp provider raised during load",
        producer_version=V1,
    )
    unavailable = InstalledApp(
        app_id="mockapp",
        status=AppStatus.UNAVAILABLE,
        health=ProviderHealth.FAILED,
        error=error,
    )
    assert not unavailable.can_author
    assert not unavailable.can_run
    with pytest.raises(ValidationError, match="must carry the error"):
        InstalledApp(app_id="mockapp", status=AppStatus.UNAVAILABLE)


def test_an_authoring_only_app_says_why_it_cannot_run(mock_manifest: ManifestFactory) -> None:
    manifest = mock_manifest()
    with pytest.raises(ValidationError, match="why it cannot run"):
        InstalledApp(app_id="mockapp", status=AppStatus.AUTHORING_ONLY, manifest=manifest)
    app = InstalledApp(
        app_id="mockapp",
        status=AppStatus.AUTHORING_ONLY,
        manifest=manifest,
        reason="the runner extra is not installed",
    )
    assert app.can_author
    assert not app.can_run


def test_a_degraded_app_keeps_its_manifest_and_explains_itself(
    mock_manifest: ManifestFactory,
) -> None:
    manifest = mock_manifest()
    with pytest.raises(ValidationError, match="error or a reason"):
        InstalledApp(app_id="mockapp", status=AppStatus.DEGRADED, manifest=manifest)
    degraded = InstalledApp(
        app_id="mockapp",
        status=AppStatus.DEGRADED,
        health=ProviderHealth.DEGRADED,
        manifest=manifest,
        reason="mesh inspection is unavailable without meshio",
    )
    assert degraded.can_author
    assert degraded.can_run


def test_a_status_row_cannot_carry_another_apps_manifest(mock_manifest: ManifestFactory) -> None:
    with pytest.raises(ValidationError, match="must match the inventory row"):
        InstalledApp(app_id="other", status=AppStatus.READY, manifest=mock_manifest())


def test_one_app_id_appears_once_in_an_inventory(mock_manifest: ManifestFactory) -> None:
    ready = InstalledApp(app_id="mockapp", status=AppStatus.READY, manifest=mock_manifest())
    assert AppInventory(apps=(ready,)).ready == (ready,)
    assert AppInventory(apps=(ready,)).app("mockapp") is ready
    with pytest.raises(ValidationError, match="duplicate app ids"):
        AppInventory(apps=(ready, ready))


def test_duplicate_provider_ids_produce_an_install_error() -> None:
    envelope = duplicate_provider_error(
        app_id="mockapp", distributions=("mockapp", "mockapp-fork"), producer_version=V1
    )
    assert envelope.code == ErrorCode.DUPLICATE_PROVIDER_ID
    assert envelope.details["distributions"] == ["mockapp", "mockapp-fork"]


def test_compatibility_is_checked_per_domain(
    mock_manifest: ManifestFactory, domain_versions: VersionFactory
) -> None:
    manifest = mock_manifest()
    assert check_manifest_compatibility(manifest, domain_versions(), producer_version=V1) == ()

    # A newer minor in one domain is still compatible.
    minor = domain_versions(document_schema=SemanticVersion(major=1, minor=9, patch=0))
    assert check_manifest_compatibility(manifest, minor, producer_version=V1) == ()

    # A major mismatch reports that domain and only that domain.
    major = domain_versions(document_schema=V2)
    errors = check_manifest_compatibility(manifest, major, producer_version=V1)
    assert len(errors) == 1
    assert errors[0].code == ErrorCode.INCOMPATIBLE_DOCUMENT_SCHEMA_MAJOR
    assert errors[0].pointer == "/versions/document_schema"

    both = domain_versions(document_schema=V2, widget=V2)
    codes = {
        error.code for error in check_manifest_compatibility(manifest, both, producer_version=V1)
    }
    assert codes == {
        ErrorCode.INCOMPATIBLE_DOCUMENT_SCHEMA_MAJOR,
        ErrorCode.INCOMPATIBLE_WIDGET_MAJOR,
    }


def test_compatibility_can_be_narrowed_to_the_domains_a_client_cares_about(
    mock_manifest: ManifestFactory, domain_versions: VersionFactory
) -> None:
    manifest = mock_manifest()
    required = domain_versions(document_schema=V2, protocol=V2)
    errors = check_manifest_compatibility(
        manifest, required, producer_version=V1, domains=(VersionDomain.PROTOCOL,)
    )
    assert [error.code for error in errors] == [ErrorCode.INCOMPATIBLE_PROTOCOL_MAJOR]
