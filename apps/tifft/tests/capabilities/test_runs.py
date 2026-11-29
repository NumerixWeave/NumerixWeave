"""TiFFT RunSpec preparation and the child-run event stream."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from nw_capabilities.contracts import DocumentSource, SourceFormat, StagingAction
from tifft.capabilities import runner
from tifft.capabilities.provider import TifftCapabilityProvider
from tifft.capabilities.runs import RunPreparationError

REPO_ROOT = Path(__file__).resolve().parents[4]
DEMO = "examples/fft/demos/03_linear_elasticity_homogenization/config.yaml"
PREFIX = "NW_RUN_EVENT "


def _provider() -> TifftCapabilityProvider:
    return TifftCapabilityProvider(repository_root=REPO_ROOT)


def _document():
    provider = _provider()
    parsed = provider.parse(
        (REPO_ROOT / DEMO).read_bytes(),
        DocumentSource(format=SourceFormat.YAML, path=DEMO),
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


def test_prepare_run_stages_document_revision_and_resolved_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TI_BACKEND", "cpu")
    spec = _provider().prepare_run(_document())

    assert spec.argv[1:4] == ("-m", "tifft.capabilities.runner", "config.yaml")
    assert spec.argv[-4:] == ("--backend", "cpu", "--default-fp", "f64")
    assert [(entry.name, entry.value) for entry in spec.env] == [("HOME", "runtime-home")]
    assert spec.provider_revision
    assert spec.document_schema_revision.startswith("sha256:")
    assert spec.staged_config_revision.startswith("sha256:")

    config_entry = next(item for item in spec.staging if item.action is StagingAction.WRITE)
    staged = yaml.safe_load(config_entry.content)
    assert Path(staged["microstructure"]["params"]["path"]).is_absolute()
    assert Path(staged["microstructure"]["params"]["path"]).is_file()
    assert staged["output"]["directory"] == "results"
    assert all(not Path(item.target).is_absolute() for item in spec.staging)
    assert {item.name for item in spec.artifacts} == {"results", "diagnostics"}


def test_prepare_run_rejects_missing_relative_resource() -> None:
    document = _document()
    authored = dict(document.authored)
    authored["microstructure"] = dict(authored["microstructure"])
    authored["microstructure"]["params"] = dict(authored["microstructure"]["params"])
    authored["microstructure"]["params"]["path"] = "missing_microstructure.npz"

    with pytest.raises(RunPreparationError, match="run inputs are missing") as raised:
        _provider().prepare_run(document.model_copy(update={"authored": authored}))

    assert raised.value.diagnostics[0].code == "tifft.run.input_missing"
    assert raised.value.diagnostics[0].pointer == "/microstructure/params/path"


def test_prepare_run_rejects_unsupported_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TI_BACKEND", "invented")
    with pytest.raises(RunPreparationError, match="unsupported TI_BACKEND") as raised:
        _provider().prepare_run(_document())
    assert raised.value.diagnostics[0].code == "tifft.run.unsupported_backend"


def test_runner_emits_ordered_progress_and_contained_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("name: test\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "_load_config", lambda _path: object())
    monkeypatch.setattr(runner, "_initialize_runtime", lambda **_kwargs: "cpu")

    def successful(_config: object) -> int:
        result = tmp_path / "results" / "frame.npz"
        result.parent.mkdir()
        result.write_bytes(b"npz")
        return 0

    monkeypatch.setattr(runner, "_run_manager", successful)
    assert runner.main([str(config), "--backend", "cpu", "--default-fp", "f64"]) == 0

    events = _structured_events(capsys.readouterr().out)
    assert [event["kind"] for event in events] == [
        "progress",
        "progress",
        "progress",
        "progress",
        "artifact",
        "progress",
    ]
    assert events[4]["artifact"] == {
        "name": "results",
        "path": "results/frame.npz",
        "media_type": "application/x-npz",
    }
    assert not {"started", "completed", "failed", "cancelled"}.intersection(
        event["kind"] for event in events
    )


def test_runner_configuration_failure_is_bounded_and_secret_free(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("name: test\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        runner,
        "_load_config",
        lambda _path: (_ for _ in ()).throw(RuntimeError("token=super-secret")),
    )

    assert runner.main([str(config), "--backend", "cpu", "--default-fp", "f64"]) == 2
    output = capsys.readouterr().out
    events = _structured_events(output)
    assert [event["kind"] for event in events] == ["progress", "diagnostic"]
    diagnostic = events[-1]["diagnostic"]
    assert diagnostic["code"] == "tifft.run.configuration_failed"
    assert diagnostic["details"] == {"exception_type": "RuntimeError"}
    assert "super-secret" not in output
