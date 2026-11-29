"""TiFFT provider document lifecycle: conformance kit, schema bundle, round trip, recognition,
validation and migration."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from nw_capabilities.conformance import ProviderConformanceFixture, assert_provider_conforms
from nw_capabilities.contracts import (
    DocumentSource,
    MigrationOutcome,
    OperationRequest,
    RenderProfile,
    SourceFormat,
    SupportState,
)
from tifft.capabilities.documents import DOCUMENT_VERSION, SCHEMA_ID, schema_bundle
from tifft.capabilities.operations import VOXEL_INSPECT_OPERATION_ID
from tifft.capabilities.provider import TifftCapabilityProvider

REPO_ROOT = Path(__file__).resolve().parents[4]
DEMO = "examples/fft/demos/03_linear_elasticity_homogenization/config.yaml"


def _provider() -> TifftCapabilityProvider:
    return TifftCapabilityProvider(repository_root=REPO_ROOT)


def _source(path: str = DEMO) -> DocumentSource:
    return DocumentSource(format=SourceFormat.YAML, path=path)


def _document() -> tuple[TifftCapabilityProvider, object]:
    provider = _provider()
    parsed = provider.parse((REPO_ROOT / DEMO).read_bytes(), _source())
    assert parsed.ok and parsed.document is not None
    return provider, parsed.document


def test_schema_bundle_is_self_contained_and_pins_tifft_v1() -> None:
    bundle = schema_bundle()

    assert bundle.schema_id == SCHEMA_ID
    assert bundle.version == DOCUMENT_VERSION
    assert bundle.root["$id"] == SCHEMA_ID
    assert bundle.root["properties"]["version"]["const"] == "1.0"
    assert bundle.revision.startswith("sha256:")


def test_tifft_golden_demo_round_trips_with_relative_voxel_path_preserved() -> None:
    provider, document = _document()

    evaluation = provider.evaluate(document)
    assert evaluation.valid, evaluation.diagnostics
    normalized = provider.normalize(document)
    resolution = normalized.resource_resolutions[0]
    assert resolution["pointer"] == "/microstructure/params/path"
    assert resolution["authored"] == "./microstructure.npz"
    assert resolution["strategy"] == "config_directory"
    assert resolution["exists"] is True

    rendered = provider.render(normalized, RenderProfile.CANONICAL, SourceFormat.YAML)
    reparsed = provider.parse(rendered.text.encode(), _source())
    assert reparsed.ok and reparsed.document is not None
    renormalized = provider.normalize(reparsed.document)
    assert renormalized.normalized == normalized.normalized
    canonical_path = yaml.safe_load(rendered.text)["microstructure"]["params"]["path"]
    assert not Path(canonical_path).is_absolute()
    minimal = provider.render(document, RenderProfile.MINIMAL, SourceFormat.YAML)
    assert (
        yaml.safe_load(minimal.text)["microstructure"]["params"]["path"] == "./microstructure.npz"
    )


def test_tifft_provider_passes_the_reusable_conformance_kit() -> None:
    provider, document = _document()
    fixture = ProviderConformanceFixture(
        content=(REPO_ROOT / DEMO).read_bytes(),
        source=document.source,
        operation_request=OperationRequest(
            app_id="tifft",
            operation_id=VOXEL_INSPECT_OPERATION_ID,
            input={
                "path": "examples/fft/demos/03_linear_elasticity_homogenization/microstructure.npz"
            },
        ),
        target_version=document.schema_version,
        render_profile=RenderProfile.CANONICAL,
        render_format=SourceFormat.YAML,
    )

    report = assert_provider_conforms(provider, fixture)

    assert report.passed
    assert {case.name for case in report.cases} == {
        "protocol",
        "manifest",
        "schemas",
        "authoring",
        "catalogs",
        "operations",
        "documents",
        "run",
    }


def test_full_classified_tifft_corpus_round_trips_as_provider_owned_yaml() -> None:
    manifest = json.loads(
        (REPO_ROOT / "tests/_fixtures/capability_corpus/manifest.json").read_text()
    )
    entries = [entry for entry in manifest["entries"] if entry["app"] == "tifft"]
    assert len(entries) == 10
    assert {entry["primary_classification"] for entry in entries} == {
        "runnable_smoke",
        "valid_authoring",
    }
    assert sum(entry["flags"]["runnable_smoke"] for entry in entries) == 1

    provider = _provider()
    for entry in entries:
        path = entry["path"]
        source = _source(path)
        content = (REPO_ROOT / path).read_bytes()
        candidate = provider.recognize(content, source)
        parsed = provider.parse(content, source)
        assert candidate.app_id == "tifft", path
        assert parsed.ok and parsed.document is not None, path
        evaluation = provider.evaluate(parsed.document)
        assert evaluation.valid, (path, evaluation.diagnostics)
        normalized = provider.normalize(parsed.document)
        rendered = provider.render(normalized, RenderProfile.CANONICAL, SourceFormat.YAML)
        reopened = provider.parse(rendered.text.encode("utf-8"), source)
        assert reopened.ok and reopened.document is not None, path
        assert provider.evaluate(reopened.document).valid, path


def test_recognition_is_conservative_and_explains_ambiguous_shapes() -> None:
    provider = _provider()

    candidate = provider.recognize(b"materials: []\n")

    assert candidate.score <= 0.4
    assert candidate.confidence.value == "low"
    assert "partial or ambiguous shape" in candidate.reasons[-1]


def test_schema_valid_stub_control_is_honestly_unavailable_at_runtime() -> None:
    provider, document = _document()
    authored = dict(document.authored)
    authored["loading"] = dict(authored["loading"])
    authored["loading"]["control"] = "stress"
    stub_document = document.model_copy(update={"authored": authored})

    evaluation = provider.evaluate(stub_document)

    assert evaluation.valid, evaluation.diagnostics
    assert evaluation.ui_state == (
        evaluation.ui_state[0].model_copy(
            update={
                "pointer": "/loading/control",
                "state": SupportState.UNAVAILABLE,
                "enabled": False,
            }
        ),
    )
    assert "not implemented" in evaluation.ui_state[0].reason


def test_invalid_loader_data_keeps_a_json_pointer_diagnostic() -> None:
    provider, document = _document()
    authored = dict(document.authored)
    del authored["name"]

    evaluation = provider.evaluate(document.model_copy(update={"authored": authored}))

    assert not evaluation.valid
    assert any(diagnostic.pointer == "/name" for diagnostic in evaluation.diagnostics)


def test_parse_retains_an_unknown_semantic_version_for_migration_refusal() -> None:
    provider = _provider()
    parsed = provider.parse(b"version: '2.0'\nname: future\n", _source())

    assert parsed.ok and parsed.document is not None
    assert str(parsed.document.schema_version) == "2.0.0"


def test_migration_is_noop_only_for_the_supported_document_version() -> None:
    provider, document = _document()

    unchanged = provider.migrate(document, DOCUMENT_VERSION)
    incompatible = provider.migrate(document, DOCUMENT_VERSION.model_copy(update={"major": 2}))

    assert unchanged.outcome is MigrationOutcome.UNCHANGED
    assert incompatible.outcome is MigrationOutcome.UNSUPPORTED
