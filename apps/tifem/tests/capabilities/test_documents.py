"""TiFEM capability-provider document lifecycle tests."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

# jsonschema is in the workspace dev dependency group; the module skips only in an environment
# synced without that group (for example `uv sync --no-dev`).
Draft202012Validator = pytest.importorskip("jsonschema").Draft202012Validator

from nw_capabilities.contracts import (
    CoreCapability,
    DiagnosticSource,
    DocumentSource,
    MigrationOutcome,
    RecognitionConfidence,
    RenderProfile,
    SemanticVersion,
    SourceFormat,
    find_external_refs,
)
from tifem.capabilities.documents import SCHEMA_ID, resolve_resource_path
from tifem.capabilities.provider import TifemCapabilityProvider
from tifem.Sim_managers.config.loader import ConfigLoader
from tifem.Sim_managers.config.material_traits import validate_domain_material_routes

REPO_ROOT = Path(__file__).resolve().parents[4]
CORPUS = REPO_ROOT / "tests" / "_fixtures" / "capability_corpus"
V1 = SemanticVersion(major=1, minor=0, patch=0)


def _provider() -> TifemCapabilityProvider:
    return TifemCapabilityProvider(repository_root=REPO_ROOT)


def _golden_path() -> Path:
    return REPO_ROOT / "examples" / "fem" / "demos" / "00_elastic_smoke" / "config.yaml"


def _parse_golden(provider: TifemCapabilityProvider):
    path = _golden_path()
    source = DocumentSource(format=SourceFormat.YAML, path=str(path))
    result = provider.parse(path.read_bytes(), source)
    assert result.ok and result.document is not None
    return result.document


def test_manifest_declares_independent_available_and_deferred_surfaces() -> None:
    manifest = _provider().manifest()

    for capability_id in (
        CoreCapability.DOCUMENT_RECOGNIZE,
        CoreCapability.DOCUMENT_PARSE,
        CoreCapability.DOCUMENT_EVALUATE,
        CoreCapability.DOCUMENT_MIGRATE,
        CoreCapability.DOCUMENT_RENDER,
    ):
        assert manifest.supports(capability_id)

    for capability_id in (
        CoreCapability.AUTHORING_PROFILE,
        CoreCapability.CATALOG_LIST,
        CoreCapability.TEMPLATE_LIST,
        CoreCapability.OPERATION_INVOKE,
        "mesh.inspect",
        CoreCapability.RUN_EXECUTE,
    ):
        assert manifest.supports(capability_id)

    flowtrace = manifest.capability("flowtrace.inspect")
    assert flowtrace is not None
    assert flowtrace.available or flowtrace.unavailable_reason


def test_schema_bundle_is_self_contained_2020_12_and_version_exact() -> None:
    bundle = next(item for item in _provider().schemas() if item.schema_id == SCHEMA_ID)

    assert bundle.root["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert bundle.root["$id"] == bundle.schema_id
    assert bundle.root["x-numerixweave-app-id"] == "tifem"
    assert bundle.root["x-numerixweave-document-schema"] == "1.0.0"
    assert bundle.root["properties"]["version"]["const"] == "1.0"
    assert not find_external_refs(bundle.root)


def test_recognition_is_confident_only_for_full_valid_tifem_shape() -> None:
    provider = _provider()
    path = _golden_path()
    full = provider.recognize(path.read_bytes())
    partial = provider.recognize(b"name: ambiguous\nmaterials: []\n")
    unrelated = provider.recognize(b"mode: demo\n")

    assert full.score >= 0.9
    assert full.confidence is RecognitionConfidence.HIGH
    assert partial.score < 0.5
    assert partial.confidence is RecognitionConfidence.LOW
    assert unrelated.score < partial.score


def test_parse_evaluate_normalize_and_render_keep_authored_truth() -> None:
    provider = _provider()
    document = _parse_golden(provider)
    authored = document.authored

    evaluation = provider.evaluate(document)
    normalized = provider.normalize(document)
    rendered = provider.render(normalized, RenderProfile.CANONICAL, SourceFormat.YAML)

    assert evaluation.valid
    assert evaluation.document.authored == authored
    assert normalized.authored == authored
    assert normalized.normalized is not None
    assert normalized.normalized["name"] == authored["name"]
    assert normalized.normalized["mesh"]["file"] == authored["mesh"]["file"]
    assert yaml.safe_load(rendered.text) == normalized.normalized


def test_parse_reports_yaml_locations_and_evaluate_reports_rfc6901_locations() -> None:
    provider = _provider()
    source = DocumentSource(format=SourceFormat.YAML, path="broken.yaml")
    parsed = provider.parse(b"mesh: [\n", source)
    assert not parsed.ok
    assert parsed.diagnostics[0].span is not None

    document = _parse_golden(provider)
    invalid = dict(document.authored)
    invalid.pop("name")
    evaluation = provider.evaluate(document.model_copy(update={"authored": invalid}))

    assert not evaluation.valid
    missing_name = next(item for item in evaluation.diagnostics if item.pointer == "/name")
    assert missing_name.source is DiagnosticSource.SCHEMA
    assert missing_name.details["loc"] == ["name"]
    assert missing_name.details["type"] == "missing"

    invalid_index = dict(document.authored)
    invalid_index["materials"] = [dict(invalid_index["materials"][0])]
    invalid_index["materials"][0]["regions"] = [None]
    indexed = provider.evaluate(document.model_copy(update={"authored": invalid_index}))
    indexed_error = next(
        item for item in indexed.diagnostics if item.pointer == "/materials/0/regions/0"
    )
    assert indexed_error.details["loc"] == ["materials", 0, "regions", 0]


def test_json_schema_matches_structural_errors_and_provider_owns_cross_field_rules() -> None:
    provider = _provider()
    document = _parse_golden(provider)
    bundle = next(item for item in provider.schemas() if item.schema_id == SCHEMA_ID)
    canonical = provider.normalize(document).normalized

    wrong_path_type = deepcopy(canonical)
    wrong_path_type["mesh"]["file"] = 42
    structural_errors = list(Draft202012Validator(bundle.root).iter_errors(wrong_path_type))
    evaluation = provider.evaluate(document.model_copy(update={"authored": wrong_path_type}))

    assert any(list(error.absolute_path) == ["mesh", "file"] for error in structural_errors)
    assert any(item.pointer == "/mesh/file" for item in evaluation.diagnostics)

    cross_field = deepcopy(canonical)
    cross_field["solver"]["mechanical"]["type"] = "explicit_central_diff"
    assert not list(Draft202012Validator(bundle.root).iter_errors(cross_field))
    assert not provider.evaluate(document.model_copy(update={"authored": cross_field})).valid


def test_current_version_migration_is_an_attributable_noop() -> None:
    provider = _provider()
    document = _parse_golden(provider)

    result = provider.migrate(document, V1)

    assert result.outcome is MigrationOutcome.UNCHANGED
    assert result.document == document
    assert result.from_version == result.to_version == V1


def test_relative_resource_resolution_prefers_config_directory_then_repo_root(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "repo"
    config_dir = repo_root / "cases" / "one"
    config_dir.mkdir(parents=True)
    config_path = config_dir / "config.yaml"
    config_path.write_text("name: case\n", encoding="utf-8")
    (config_dir / "local.inp").write_text("local", encoding="utf-8")
    (repo_root / "fallback.inp").write_text("fallback", encoding="utf-8")
    source = DocumentSource(format=SourceFormat.YAML, path=str(config_path))

    local = resolve_resource_path("local.inp", source=source, repository_root=repo_root)
    fallback = resolve_resource_path("fallback.inp", source=source, repository_root=repo_root)

    assert local.resolved == (config_dir / "local.inp").resolve()
    assert local.strategy == "config_directory"
    assert fallback.resolved == (repo_root / "fallback.inp").resolve()
    assert fallback.strategy == "repository_root"


def test_tifem_configuration_corpus_matches_authoritative_provider() -> None:
    provider = _provider()
    entries = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))["entries"]
    tifem_entries = [entry for entry in entries if entry["app"] == "tifem"]

    assert len(tifem_entries) == 79
    for entry in tifem_entries:
        path = REPO_ROOT / entry["path"]
        source = DocumentSource(format=SourceFormat.YAML, path=str(path))
        parsed = provider.parse(path.read_bytes(), source)
        assert parsed.ok, entry["path"]
        assert parsed.document is not None
        evaluation = provider.evaluate(parsed.document)
        expected_valid = bool(entry["validation"]["ok"])
        assert evaluation.valid is expected_valid, entry["path"]
        if expected_valid:
            normalized = provider.normalize(parsed.document)
            rendered = provider.render(normalized, RenderProfile.CANONICAL, SourceFormat.YAML)
            reparsed = provider.parse(rendered.text.encode(), source)
            assert reparsed.ok and reparsed.document is not None, entry["path"]
            assert provider.evaluate(reparsed.document).valid, entry["path"]
            # The canonical text is the same case, so it has the same canonical data.
            again = provider.normalize(reparsed.document)
            assert again.normalized == normalized.normalized, entry["path"]


def _demo(folder: str, **mechanical: float):
    provider = _provider()
    path = REPO_ROOT / "examples/fem/demos" / folder / "config.yaml"
    source = DocumentSource(format=SourceFormat.YAML, path=str(path))
    document = provider.parse(path.read_bytes(), source).document
    assert document is not None
    authored = deepcopy(document.authored)
    settings = authored["solver"]["mechanical"]
    settings.pop("atol", None)
    settings.pop("nk_krylov_maxiter", None)
    settings.update(mechanical)
    return provider, document.model_copy(update={"authored": authored})


@pytest.mark.parametrize("direct", [False, True], ids=["normalized", "direct"])
@pytest.mark.parametrize(
    "limits",
    [{}, {"atol": 1.0e-10}, {"atol": 1.0e-9, "nk_krylov_maxiter": 100}],
    ids=["none", "a default written out", "both"],
)
def test_the_canonical_text_holds_the_krylov_limits_of_the_author_only(
    limits: dict[str, float], direct: bool
) -> None:
    provider, document = _demo("00_elastic_smoke", **limits)
    shown = document if direct else provider.normalize(document)
    text = provider.render(shown, RenderProfile.CANONICAL, SourceFormat.YAML).text
    mechanical = yaml.safe_load(text)["solver"]["mechanical"]
    assert {
        name: mechanical[name] for name in ("atol", "nk_krylov_maxiter") if name in mechanical
    } == limits
    # The thermal stagger and the coupled routes ask the configuration what the author has set.
    loaded = ConfigLoader.from_dict(yaml.safe_load(text)).solver.mechanical
    assert loaded.model_fields_set & {"atol", "nk_krylov_maxiter"} == set(limits)


def test_the_canonical_text_of_an_implicit_gtn_case_passes_the_route_check() -> None:
    provider, document = _demo("04b_gtn_round_bar_quasistatic")
    text = provider.render(document, RenderProfile.CANONICAL, SourceFormat.YAML).text
    config = ConfigLoader.from_dict(yaml.safe_load(text))
    validate_domain_material_routes(config, [SimpleNamespace(mat=0, did=0)])

    # A deletion setting of the author stays, and the run says that it does not apply.
    authored = deepcopy(document.authored)
    authored["physics"]["damage"]["ramp_window"] = 50
    chosen = document.model_copy(update={"authored": authored})
    text = provider.render(chosen, RenderProfile.CANONICAL, SourceFormat.YAML).text
    config = ConfigLoader.from_dict(yaml.safe_load(text))
    with pytest.raises(ValueError, match="ramp_window"):
        validate_domain_material_routes(config, [SimpleNamespace(mat=0, did=0)])


@pytest.mark.parametrize("steps", [0, -1])
def test_a_step_count_below_one_is_refused_by_name(steps: int) -> None:
    provider = _provider()
    document = _parse_golden(provider)
    authored = deepcopy(document.authored)
    authored["solver"]["time"]["n_steps"] = steps
    evaluation = provider.evaluate(document.model_copy(update={"authored": authored}))
    (diagnostic,) = evaluation.blocking_diagnostics
    assert diagnostic.pointer == "/solver/time/n_steps" and ">= 1" in diagnostic.message


@pytest.mark.parametrize("authored", ["", ".", "x" * 300 + ".inp", "~nobody-has-this-name/x.inp"])
def test_a_path_that_is_no_file_is_missing(authored: str, tmp_path: Path) -> None:
    source = DocumentSource(format=SourceFormat.YAML, path=str(tmp_path / "case.yaml"))
    assert not resolve_resource_path(authored, source=source, repository_root=tmp_path).exists
