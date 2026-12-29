"""TiFEM RunSpec preparation and runner child events."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from nw_capabilities.contracts import DocumentSource, SourceFormat, StagingAction
from tifem.capabilities import runner
from tifem.capabilities.provider import TifemCapabilityProvider
from tifem.capabilities.runs import RunPreparationError

from ._block import stretched_block, write_block, write_case

REPO_ROOT = Path(__file__).resolve().parents[4]
DEMO = REPO_ROOT / "examples" / "fem" / "demos" / "00_elastic_smoke" / "config.yaml"
PREFIX = "NW_RUN_EVENT "


def _provider() -> TifemCapabilityProvider:
    return TifemCapabilityProvider(repository_root=REPO_ROOT)


def _document():
    provider = _provider()
    parsed = provider.parse(
        DEMO.read_bytes(),
        DocumentSource(format=SourceFormat.YAML, path=str(DEMO)),
    )
    assert parsed.ok and parsed.document is not None
    return parsed.document


def _structured_events(output: str) -> list[dict[str, object]]:
    return [
        json.loads(line[len(PREFIX) :]) for line in output.splitlines() if line.startswith(PREFIX)
    ]


def test_prepare_run_refuses_invalid_document_with_provider_diagnostics() -> None:
    document = _document()
    authored = dict(document.authored)
    authored.pop("name")

    with pytest.raises(RunPreparationError) as raised:
        _provider().prepare_run(document.model_copy(update={"authored": authored}))

    assert raised.value.diagnostics
    assert any(item.pointer == "/name" for item in raised.value.diagnostics)


def test_prepare_run_is_argv_based_traceable_and_contained(
    monkeypatch: pytest.MonkeyPatch, demo_meshes
) -> None:
    demo_meshes("fem00_block")
    monkeypatch.setenv("TI_BACKEND", "cpu")
    spec = _provider().prepare_run(_document())

    assert spec.argv[1:4] == ("-m", "tifem.capabilities.runner", "config.yaml")
    assert spec.argv[-4:] == ("--backend", "cpu", "--default-fp", "f64")
    assert [(entry.name, entry.value) for entry in spec.env] == [("HOME", "runtime-home")]
    assert spec.provider_revision
    assert spec.document_schema_revision.startswith("sha256:")
    assert spec.staged_config_revision.startswith("sha256:")

    config_entry = next(item for item in spec.staging if item.action is StagingAction.WRITE)
    staged = yaml.safe_load(config_entry.content)
    assert Path(staged["mesh"]["file"]).is_absolute()
    assert Path(staged["mesh"]["file"]).is_file()
    assert staged["output"]["directory"] == "results"
    assert staged["restart"]["checkpoint_directory"] == "checkpoints"
    assert all(not Path(item.target).is_absolute() for item in spec.staging)
    # A default written here would count as set by the deck in the quasi-static thermal stagger.
    authored = _document().authored["solver"].get("mechanical", {})
    for key in ("nk_krylov_maxiter", "atol"):
        assert (key in staged["solver"]["mechanical"]) == (key in authored)
    assert {item.name for item in spec.artifacts} == {
        "results",
        "element-dumps",
        "checkpoints",
        "diagnostics",
    }


def test_prepare_run_checks_the_files_of_every_damage_seed(tmp_path: Path) -> None:
    mesh = tmp_path / "block.inp"
    mesh.touch()
    document = _document()
    authored = yaml.safe_load(
        (REPO_ROOT / "examples/fem/demos/14_expdyn_jc_pff_seeded_penny/config.yaml").read_text(
            encoding="utf-8"
        )
    )
    authored["mesh"]["file"] = str(mesh)
    seeds = authored["physics"]["damage"]["initial_damage"]
    seeds.append({"type": "voxel", "path": "missing.npz", "origin": [0, 0, 0], "spacing": 1.0})

    with pytest.raises(RunPreparationError, match="run inputs are missing") as raised:
        _provider().prepare_run(document.model_copy(update={"authored": authored}))

    assert [item.pointer for item in raised.value.diagnostics] == [
        f"/physics/damage/initial_damage/{len(seeds) - 1}/path"
    ]


def test_a_restart_reads_a_folder_and_every_other_input_a_file(tmp_path: Path) -> None:
    write_block(tmp_path / "block.inp")
    (tmp_path / "checkpoints/step_00000001").mkdir(parents=True)
    (tmp_path / "meshes").mkdir()

    def prepare(mesh: str, restart_from: str):
        case = {**stretched_block(mesh), "restart": {"restart_from": restart_from}}
        file = write_case(tmp_path, case)
        source = DocumentSource(format=SourceFormat.YAML, path=str(file))
        provider = TifemCapabilityProvider(repository_root=tmp_path)
        parsed = provider.parse(file.read_bytes(), source)
        assert parsed.document is not None
        inputs = provider.normalize(parsed.document).model_extra["resource_resolutions"]
        there = {item["pointer"]: item["exists"] for item in inputs}
        return there, lambda: provider.prepare_run(parsed.document)

    there, start = prepare("block.inp", "checkpoints")
    assert there == {"/mesh/file": True, "/restart/restart_from": True}
    config = next(item for item in start().staging if item.action is StagingAction.WRITE)
    staged = yaml.safe_load(config.content)
    assert staged["restart"]["restart_from"] == str((tmp_path / "checkpoints").resolve())

    there, start = prepare("meshes", "block.inp")
    assert there == {"/mesh/file": False, "/restart/restart_from": False}
    with pytest.raises(RunPreparationError, match="run inputs are missing") as raised:
        start()
    assert {item.pointer for item in raised.value.diagnostics} == set(there)


def test_prepare_run_rejects_unsupported_backend(
    monkeypatch: pytest.MonkeyPatch, demo_meshes
) -> None:
    demo_meshes("fem00_block")  # inputs are resolved before the backend is checked
    monkeypatch.setenv("TI_BACKEND", "invented")
    with pytest.raises(RunPreparationError, match="unsupported TI_BACKEND") as raised:
        _provider().prepare_run(_document())
    assert raised.value.diagnostics[0].code == "tifem.run.unsupported_backend"


def test_runner_emits_progress_and_artifacts_without_terminal_events(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("name: test\n")

    def successful(_argv: list[str]) -> int:
        result = tmp_path / "results" / "frame.vtu"
        result.parent.mkdir()
        result.write_text("vtu")
        return 0

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "_legacy_main", successful)
    assert runner.main([str(config), "--backend", "cpu", "--default-fp", "f64"]) == 0

    events = _structured_events(capsys.readouterr().out)
    assert [event["kind"] for event in events] == ["progress", "progress", "artifact", "progress"]
    assert events[2]["artifact"]["path"] == "results/frame.vtu"
    assert not {"started", "completed", "failed", "cancelled"}.intersection(
        event["kind"] for event in events
    )


def test_runner_failure_emits_diagnostic_and_returns_child_code(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("name: test\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "_legacy_main", lambda _argv: 7)

    assert runner.main([str(config), "--backend", "cpu"]) == 7
    events = _structured_events(capsys.readouterr().out)
    assert [event["kind"] for event in events] == ["progress", "diagnostic"]
    assert events[-1]["diagnostic"]["details"]["exit_code"] == 7
