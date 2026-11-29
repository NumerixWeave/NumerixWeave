"""Capability ids, availability reasons, and self-contained schema bundles."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from nw_capabilities.contracts import (
    JSON_SCHEMA_2020_12,
    CapabilitySpec,
    CoreCapability,
    SchemaBundle,
    SemanticVersion,
    SupportMaturity,
    find_external_refs,
    validate_capability_id,
)

V1 = SemanticVersion(major=1, minor=0, patch=0)


def test_capability_ids_are_namespaced_so_support_can_be_partial() -> None:
    for good in ("document.evaluate", "mesh.inspect", "run.execute", "damage.seed.voxel"):
        assert validate_capability_id(good) == good
    for bad in ("run", "Document.Evaluate", "document evaluate", "document.", ".evaluate", ""):
        with pytest.raises(ValueError, match="namespaced"):
            validate_capability_id(bad)


def test_core_capability_ids_are_valid_ids() -> None:
    declared = [
        value
        for name, value in vars(CoreCapability).items()
        if not name.startswith("_") and isinstance(value, str)
    ]
    assert len(declared) >= 8
    for value in declared:
        assert validate_capability_id(value) == value


def test_an_unavailable_capability_states_a_reason() -> None:
    with pytest.raises(ValidationError, match="user-facing reason"):
        CapabilitySpec(id="run.execute", title="Execute", contract_version=V1, available=False)
    spec = CapabilitySpec(
        id="run.execute",
        title="Execute",
        contract_version=V1,
        available=False,
        unavailable_reason="no runner is installed in this environment",
    )
    assert spec.unavailable_reason
    assert spec.namespace == "run"


def test_maturity_and_availability_are_different_questions() -> None:
    """A stable capability can be unavailable; an experimental one can be available."""
    experimental = CapabilitySpec(
        id="run.execute",
        title="Execute",
        contract_version=V1,
        maturity=SupportMaturity.EXPERIMENTAL,
    )
    assert experimental.available
    stable_but_off = CapabilitySpec(
        id="document.migrate",
        title="Migrate",
        contract_version=V1,
        maturity=SupportMaturity.STABLE,
        available=False,
        unavailable_reason="only one schema major ships in this build",
    )
    assert stable_but_off.maturity is SupportMaturity.STABLE
    assert not stable_but_off.available


def test_schema_bundles_are_self_contained() -> None:
    local = {
        "$schema": JSON_SCHEMA_2020_12,
        "type": "object",
        "properties": {"a": {"$ref": "#/$defs/a"}},
        "$defs": {"a": {"type": "string"}},
    }
    bundle = SchemaBundle(schema_id="urn:mock:case", version=V1, root=local, revision="r1")
    assert bundle.ref.schema_id == "urn:mock:case"
    assert bundle.ref.revision == "r1"
    assert find_external_refs(local) == ()


def test_remote_refs_are_refused_because_v1_never_fetches() -> None:
    for remote in (
        "https://example.invalid/mesh.json",
        "//example.invalid/mesh.json",
        "mesh.json#/$defs/mesh",
        "urn:other:schema",
    ):
        root = {"type": "object", "properties": {"mesh": {"$ref": remote}}}
        assert find_external_refs(root) == ("/properties/mesh/$ref",)
        with pytest.raises(ValidationError, match="does not fetch remote schemas"):
            SchemaBundle(schema_id="urn:mock:case", version=V1, root=root)


def test_a_bundle_cannot_disagree_with_itself_about_the_dialect() -> None:
    with pytest.raises(ValidationError, match=r"\$schema"):
        SchemaBundle(
            schema_id="urn:mock:case",
            version=V1,
            root={"$schema": "http://json-schema.org/draft-07/schema#"},
        )
    with pytest.raises(ValidationError, match="protocol v1 speaks"):
        SchemaBundle(
            schema_id="urn:mock:case",
            version=V1,
            root={"type": "object"},
            dialect="http://json-schema.org/draft-07/schema#",
        )
