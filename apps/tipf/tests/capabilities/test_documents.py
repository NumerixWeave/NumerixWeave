"""TiPF provider documents: parse/render round trips, recognition, legacy migration, catalogs."""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import yaml

from nw_capabilities.contracts import (
    DocumentEnvelope,
    DocumentSource,
    MigrationOutcome,
    RecognitionConfidence,
    RenderProfile,
    SemanticVersion,
    SourceFormat,
    parse_pointer,
)
from nw_capabilities.services import is_input_key
from tipf.capabilities.documents import (
    DOCUMENT_VERSION,
    INPUT_FILE_FIELDS,
    SCHEMA_ID,
    resource_path_evidence,
    schema_bundle,
)
from tipf.capabilities.legacy import migrate_legacy_document
from tipf.capabilities.provider import TipfCapabilityProvider

REPO_ROOT = Path(__file__).resolve().parents[4]
VALID_CASE = REPO_ROOT / "examples/pf/demos/05_binary_allen_cahn_mixed_bc_3d/config.yaml"
SCAFFOLD_CASE = (
    REPO_ROOT / "examples/pf/demos/03_three_phase_three_species_solidification_3d/config.yaml"
)
LEGACY_CASE = REPO_ROOT / "examples/pf/legacy_analysis/cases/Case_1.yaml"


def _source(path: Path, source_format: SourceFormat = SourceFormat.YAML) -> DocumentSource:
    return DocumentSource(format=source_format, path=str(path), byte_length=path.stat().st_size)


def _envelope(authored: dict) -> DocumentEnvelope:
    return DocumentEnvelope(
        app_id="tipf",
        schema_id=SCHEMA_ID,
        schema_version=DOCUMENT_VERSION,
        authored=authored,
        source=_source(VALID_CASE),
    )


def test_runnable_demo_corpus_round_trips_through_yaml_and_json() -> None:
    provider = TipfCapabilityProvider()
    paths = sorted((REPO_ROOT / "examples/pf/demos").glob("**/config*.yaml"))
    runnable = [path for path in paths if path != SCAFFOLD_CASE]
    assert len(runnable) == 7

    for path in runnable:
        parsed = provider.parse(path.read_bytes(), _source(path))
        assert parsed.ok and parsed.document is not None, path
        evaluated = provider.evaluate(parsed.document)
        assert evaluated.valid, (path, evaluated.diagnostics)
        normalized = provider.normalize(parsed.document)
        for source_format in (SourceFormat.YAML, SourceFormat.JSON):
            rendered = provider.render(normalized, RenderProfile.CANONICAL, source_format)
            reparsed = provider.parse(
                rendered.text.encode(),
                DocumentSource(format=source_format, path=f"roundtrip.{source_format.value}"),
            )
            assert reparsed.ok and reparsed.document is not None, (path, source_format)
            assert provider.evaluate(reparsed.document).valid, (path, source_format)
            assert provider.normalize(reparsed.document).normalized == normalized.normalized, path


def test_the_service_knows_the_paths_of_a_case() -> None:
    """Two paths are written to; every other one is an input, and an input needs a name that
    ``nw_capabilities.services.is_input_key`` knows, or allowed folders do not cover it."""
    root = schema_bundle().root
    paths = {
        name
        for part in (root, *root["$defs"].values())
        for name, field in part.get("properties", {}).items()
        if '"format": "path"' in json.dumps(field)
    }
    inputs = {parse_pointer(field)[-1] for field in INPUT_FILE_FIELDS}
    assert inputs and all(is_input_key(name) for name in inputs)
    assert paths == {"directory", "checkpoint_directory", *inputs}


def test_a_checkpoint_folder_is_looked_for_beside_the_case_then_in_the_start_folder(
    tmp_path: Path,
) -> None:
    case, start = tmp_path / "case", tmp_path / "start"
    case.mkdir()
    source = DocumentSource(format=SourceFormat.YAML, path=str(case / "config.yaml"))
    authored = {"restart": {"restart_from": "run/checkpoints"}}

    def found() -> dict:
        (entry,) = resource_path_evidence(authored, source=source, repository_root=start)
        assert entry["pointer"] == "/restart/restart_from"
        assert entry["authored"] == "run/checkpoints"
        return entry

    (case / "run").mkdir()
    (case / "run/checkpoints").write_text("a file is no checkpoint folder")
    assert not found()["exists"]
    for folder, strategy in ((start, "repository_root"), (case, "config_directory")):
        (case / "run/checkpoints").unlink(missing_ok=True)
        (folder / "run/checkpoints").mkdir(parents=True)
        entry = found()
        assert entry["exists"] and entry["strategy"] == strategy
        assert entry["resolved"] == str((folder / "run/checkpoints").resolve())


def test_a_checkpoint_folder_among_the_shards_is_refused_at_its_field() -> None:
    authored = yaml.safe_load(VALID_CASE.read_text(encoding="utf-8"))
    folder = f"{authored['output']['directory']}/{authored['name']}/shards/checkpoints"
    authored["restart"] = {"checkpoint_directory": folder}
    evaluated = TipfCapabilityProvider().evaluate(_envelope(authored))
    assert not evaluated.valid
    assert [item.pointer for item in evaluated.diagnostics] == ["/restart/checkpoint_directory"]


def test_recognition_explains_v2_legacy_and_ambiguous_content() -> None:
    provider = TipfCapabilityProvider()
    current = provider.recognize(VALID_CASE.read_bytes(), _source(VALID_CASE))
    legacy = provider.recognize(LEGACY_CASE.read_bytes(), _source(LEGACY_CASE))
    partial = provider.recognize(b"grid: {}\nmaterials: {}\n")

    assert current.confidence is RecognitionConfidence.HIGH
    assert current.schema_version == DOCUMENT_VERSION
    assert current.score == 0.99
    assert legacy.confidence is RecognitionConfidence.HIGH
    assert legacy.schema_version == SemanticVersion(major=1, minor=0, patch=0)
    assert "explicit migration" in " ".join(legacy.reasons)
    assert partial.confidence is RecognitionConfidence.LOW
    assert "explicit provider selection" in " ".join(partial.reasons)


def test_legacy_migration_is_explicit_and_lossy() -> None:
    provider = TipfCapabilityProvider()
    parsed = provider.parse(LEGACY_CASE.read_bytes(), _source(LEGACY_CASE))
    assert parsed.ok and parsed.document is not None
    assert not provider.evaluate(parsed.document).valid
    assert provider.evaluate(parsed.document).diagnostics[0].code == "tipf.migration.required"

    migrated = provider.migrate(parsed.document, DOCUMENT_VERSION)
    assert migrated.outcome is MigrationOutcome.MIGRATED
    assert migrated.document is not None
    assert migrated.lossless is False
    assert any("load_simulation" in warning.message for warning in migrated.warnings)
    assert migrated.document.authored["physics"] == {
        "model": "multiphase_kks",
        "initial_condition": "CASE_2",
    }
    assert "microstructure" not in migrated.document.authored


def test_archived_cases_match_the_cli_migration_authority() -> None:
    cli_path = REPO_ROOT / "tools/migrate_tipf_case.py"
    spec = importlib.util.spec_from_file_location("tipf_legacy_cli_corpus", cli_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    migrated_count = 0
    refused_count = 0
    for path in sorted((REPO_ROOT / "examples/pf/legacy_analysis/cases").glob("Case_*.yaml")):
        legacy = yaml.safe_load(path.read_text(encoding="utf-8"))
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                expected = module.migrate(legacy)
        except ValueError as expected_error:
            refused_count += 1
            try:
                migrate_legacy_document(legacy)
            except ValueError as actual_error:
                assert str(actual_error) == str(expected_error), path
            else:
                raise AssertionError(f"provider accepted CLI-refused legacy case: {path}")
        else:
            migrated_count += 1
            actual, _ = migrate_legacy_document(legacy)
            assert actual == expected, path

    assert (migrated_count, refused_count) == (51, 6)


def test_scaffold_is_recognized_but_precisely_non_runnable() -> None:
    provider = TipfCapabilityProvider()
    content = SCAFFOLD_CASE.read_bytes()
    candidate = provider.recognize(content, _source(SCAFFOLD_CASE))
    parsed = provider.parse(content, _source(SCAFFOLD_CASE))

    assert candidate.confidence is RecognitionConfidence.HIGH
    assert "physics_complete: false" in " ".join(candidate.reasons)
    assert parsed.ok and parsed.document is not None
    evaluated = provider.evaluate(parsed.document)
    assert not evaluated.valid
    assert [(item.code, item.pointer) for item in evaluated.diagnostics] == [
        ("tipf.scaffold.physics_incomplete", "/physics_complete")
    ]


def test_model_arity_and_boundary_errors_map_to_json_pointers() -> None:
    provider = TipfCapabilityProvider()
    authored = yaml.safe_load(VALID_CASE.read_text(encoding="utf-8"))

    wrong_arity = copy.deepcopy(authored)
    wrong_arity["materials"]["n_phases"] = 2
    arity = provider.evaluate(_envelope(wrong_arity))
    assert not arity.valid
    assert arity.diagnostics[0].pointer == "/materials/n_phases"
    assert "binary_allen_cahn" in arity.diagnostics[0].message

    wrong_boundary = copy.deepcopy(authored)
    wrong_boundary["bc"]["fields"]["phis"]["x_min"]["value"] = [1.0, 0.0]
    boundary = provider.evaluate(_envelope(wrong_boundary))
    assert not boundary.valid
    assert boundary.diagnostics[0].pointer == "/bc/fields/phis/x_min"
    assert "requires 1" in boundary.diagnostics[0].message

    no_species = copy.deepcopy(authored)
    no_species["solver"] = {
        "kind": "implicit_fd",
        "implicit": {"concentration_update": "subcycled"},
    }
    concentration = provider.evaluate(_envelope(no_species))
    assert not concentration.valid
    assert concentration.diagnostics[0].pointer == "/solver/implicit/concentration_update"


def test_model_catalog_follows_live_registry() -> None:
    provider = TipfCapabilityProvider()
    catalogs = {catalog.id: catalog for catalog in provider.catalogs()}
    models = {entry.value: entry for entry in catalogs["tipf.models"].entries}
    # Other suites register Taichi-free fake models at collection time. The
    # provider is intentionally dynamic, so assert the production floor rather
    # than freezing the process-global test registry to exactly two entries.
    assert {"binary_allen_cahn", "multiphase_kks"} <= set(models)
    assert models["binary_allen_cahn"].model_extra["n_phases"] == 1
    assert models["binary_allen_cahn"].model_extra["n_species"] == 0
    assert models["multiphase_kks"].model_extra["boundary_fields"] == [
        {
            "name": "phis",
            "components": 3,
            "simplex": True,
            "unit_interval": True,
        },
        {
            "name": "c",
            "components": 1,
            "simplex": False,
            "unit_interval": False,
        },
    ]


def test_model_catalog_does_not_import_taichi_or_model_implementations() -> None:
    script = textwrap.dedent(
        """
        import sys
        from tipf.capabilities.catalogs import build_catalogs

        before = set(sys.modules)
        catalogs = build_catalogs()
        assert {"tipf.models", "tipf.boundary-fields"} <= {catalog.id for catalog in catalogs}
        forbidden = {"taichi", "tipf.Models.kks", "tipf.Models.binary_ac"}
        assert forbidden.isdisjoint(sys.modules), forbidden.intersection(sys.modules)
        assert not any(name.startswith("ticonstit.Microstructure") for name in set(sys.modules) - before)
        """
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        (
            str(REPO_ROOT / "apps/tipf/src"),
            str(REPO_ROOT / "libs/nw-capabilities/src"),
            str(REPO_ROOT / "libs/tiprpo/src"),
        )
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def _evaluated_with(*path: str | int, value: object):
    provider = TipfCapabilityProvider(repository_root=REPO_ROOT)
    authored = yaml.safe_load(VALID_CASE.read_text(encoding="utf-8"))
    *parents, last = path
    node = authored
    for key in parents:
        node = node[key]
    node[last] = value
    return provider.evaluate(_envelope(authored))


def test_a_value_that_breaks_a_cross_field_check_is_a_finding_not_a_crash() -> None:
    evaluation = _evaluated_with("grid", "physical_domain", 0, value=1.0e308)
    (diagnostic,) = evaluation.blocking_diagnostics
    assert diagnostic.code == "tipf.validation.cross_field"


def test_an_unknown_model_is_reported_at_its_field() -> None:
    evaluation = _evaluated_with("physics", "model", value="allen_cahn")
    assert [item.pointer for item in evaluation.blocking_diagnostics] == ["/physics/model"]
