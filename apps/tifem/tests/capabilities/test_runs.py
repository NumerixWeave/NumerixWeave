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
    assert {item.name for item in spec.artifacts} == {
        "results",
        "element-dumps",
        "checkpoints",
        "diagnostics",
    }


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
