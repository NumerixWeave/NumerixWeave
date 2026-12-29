"""TiFFT provider document lifecycle: conformance kit, schema bundle, round trip, recognition,
validation and migration."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from nw_capabilities.conformance import ProviderConformanceFixture, assert_provider_conforms
from nw_capabilities.contracts import (
    DocumentSource,
    MigrationOutcome,
    OperationRequest,
    RenderProfile,
    SourceFormat,
    SupportState,
    parse_pointer,
)
from nw_capabilities.field_titles import title_problems
from nw_capabilities.services import is_input_key
from tifft.capabilities.documents import (
    DOCUMENT_VERSION,
    INPUT_FILE_FIELDS,
    INPUT_FOLDER_FIELDS,
    SCHEMA_ID,
    resource_path_evidence,
    schema_bundle,
)
from tifft.capabilities.field_titles import FIELD_TITLES
from tifft.capabilities.operations import VOXEL_INSPECT_OPERATION_ID
from tifft.capabilities.provider import TifftCapabilityProvider
from tifft.Sim_managers.config.schema import SimConfig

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


def test_every_field_has_a_readable_name() -> None:
    assert title_problems(schema_bundle().root, FIELD_TITLES, root_name="SimConfig") == []


def test_the_exported_schema_carries_the_names() -> None:
    root = schema_bundle().root
    definitions = root["$defs"]

    assert root["properties"]["optimization"]["title"] == "Precision and device"
    assert definitions["TimeConfig"]["properties"]["dt"]["title"] == "Time step"
    assert definitions["PFParams"]["properties"]["Gc"]["title"] == "Fracture energy Gc"
    # A field that only refers to another class.
    assert definitions["SolverConfig"]["properties"]["time"]["title"] == "Time stepping"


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


def _evaluated(change) -> object:
    provider, document = _document()
    authored = deepcopy(document.authored)
    change(authored)
    return provider.evaluate(document.model_copy(update={"authored": authored}))


def test_output_fields_that_do_not_exist_are_refused_before_the_solve() -> None:
    def misspell(authored: dict) -> None:
        authored["output"]["fields"] = ["stress", "stresss"]

    (diagnostic,) = _evaluated(misspell).blocking_diagnostics
    assert diagnostic.pointer == "/output/fields"
    assert "['stresss'] do not exist" in diagnostic.message

    def finite_strain_only(authored: dict) -> None:
        authored["output"]["fields"] = ["stress", "P"]

    (diagnostic,) = _evaluated(finite_strain_only).blocking_diagnostics
    assert "['P'] need physics.mechanics.formulation" in diagnostic.message


def test_a_finite_strain_run_writes_p_and_f_and_refuses_the_small_strain_fields() -> None:
    _, document = _document()
    raw = deepcopy(document.authored)
    raw["physics"]["mechanics"]["formulation"] = "finite_strain"
    raw["loading"] = {
        "control": "deformation_gradient",
        "components": [
            {"field": f"F_{i}{j}", "value": 0.01 if i == j == "x" else 0.0}
            for i in "xyz"
            for j in "xyz"
        ],
    }
    raw["output"].pop("fields", None)
    assert SimConfig(**raw).output.fields == ["P", "F"]
    for name in ("stress", "strain"):
        raw["output"]["fields"] = ["P", name]
        with pytest.raises(ValueError, match=rf"\['{name}'\] belong to formulation"):
            SimConfig(**raw)


def test_the_service_knows_every_input_field() -> None:
    """A service with allowed folders finds the input files of a case by these names."""
    names = {parse_pointer(field)[-1] for field in INPUT_FILE_FIELDS}
    assert names and all(is_input_key(name) for name in names), names


@pytest.mark.parametrize("field", INPUT_FILE_FIELDS)
def test_every_input_is_looked_for_in_the_start_folder_after_the_case(
    tmp_path: Path, field: str
) -> None:
    """The case check compares ``resolved`` with these two places to warn about the second."""
    start, study = tmp_path.resolve() / "start", tmp_path.resolve() / "study"
    authored: object = "input"
    for token in reversed(parse_pointer(field)):
        authored = [authored] if token == "*" else {token: authored}
    source = _source(str(study / "case.yaml"))
    right, wrong = Path.touch, Path.mkdir
    if field in INPUT_FOLDER_FIELDS:
        right, wrong = wrong, right
    for folder in (start, study):
        folder.mkdir()
        right(folder / "input")
        (evidence,) = resource_path_evidence(authored, source=source, repository_root=start)
        assert evidence["pointer"] == field.replace("*", "0")
        assert evidence["exists"] and evidence["resolved"] == str(folder / "input")
    # A folder in place of a file, or a file in place of a folder, is not the input.
    other = _source(str(tmp_path / "other/case.yaml"))
    (tmp_path / "other").mkdir()
    wrong(tmp_path / "other/input")
    (evidence,) = resource_path_evidence(authored, source=other, repository_root=start)
    assert evidence["resolved"] == str(start / "input")


def test_a_checkpoint_folder_in_the_output_folder_is_refused_at_its_field() -> None:
    def inside(authored: dict) -> None:
        folder = f"{authored['output']['directory']}/checkpoints"
        authored["restart"] = {"checkpoint_directory": folder}

    (diagnostic,) = _evaluated(inside).blocking_diagnostics
    assert diagnostic.pointer == "/restart/checkpoint_directory"
    assert "is inside output.directory" in diagnostic.message


def test_every_default_output_field_exists_in_a_small_strain_case() -> None:
    evaluation = _evaluated(lambda authored: authored["output"].pop("fields"))
    assert evaluation.valid, evaluation.diagnostics


def test_the_schema_knows_every_optional_output_field() -> None:
    from tifft.domains.composite_boxel_finite_output import FINITE_COMBO_DIAGNOSTIC_FIELDS
    from tifft.domains.composite_boxel_output import (
        COMBO_OUTPUT_FIELD_NAMES,
        LOCAL_CZM_OUTPUT_FIELD_NAMES,
    )
    from tifft.Sim_managers.config.schema import OutputConfig

    names = [
        *COMBO_OUTPUT_FIELD_NAMES,
        *LOCAL_CZM_OUTPUT_FIELD_NAMES,
        *FINITE_COMBO_DIAGNOSTIC_FIELDS,
        "damage_fiber_full",
    ]
    assert OutputConfig(fields=names).fields == names
