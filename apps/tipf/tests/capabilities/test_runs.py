"""TiPF RunSpec preparation and runner events, failure classification, and backend cleanup."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from nw_capabilities.contracts import (
    DocumentEnvelope,
    DocumentSource,
    SemanticVersion,
    SourceFormat,
    StagingAction,
)
from tipf.capabilities import runner
from tipf.capabilities.documents import LEGACY_SCHEMA_ID
from tipf.capabilities.provider import TipfCapabilityProvider
from tipf.capabilities.runs import RunPreparationError

REPO_ROOT = Path(__file__).resolve().parents[4]
DEMO = REPO_ROOT / "examples/pf/demos/05_binary_allen_cahn_mixed_bc_3d/config.yaml"
PREFIX = "NW_RUN_EVENT "


def _provider() -> TipfCapabilityProvider:
    return TipfCapabilityProvider(repository_root=REPO_ROOT)


def _document() -> DocumentEnvelope:
    parsed = _provider().parse(
        DEMO.read_bytes(),
        DocumentSource(format=SourceFormat.YAML, path=str(DEMO)),
    )
    assert parsed.ok and parsed.document is not None
    return parsed.document


def _events(output: str) -> list[dict[str, Any]]:
    return [
        json.loads(line[len(PREFIX) :]) for line in output.splitlines() if line.startswith(PREFIX)
    ]


def _staged_config(spec: Any) -> dict[str, Any]:
    entry = next(item for item in spec.staging if item.action is StagingAction.WRITE)
    return yaml.safe_load(entry.content)


def test_prepare_run_is_traceable_contained_and_uses_document_precision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TI_BACKEND", "cpu")
    spec = _provider().prepare_run(_document())

    assert spec.argv[1:4] == ("-m", "tipf.capabilities.runner", "config.yaml")
    assert spec.argv[-4:] == ("--backend", "cpu", "--default-fp", "f64")
    assert spec.app_id == "tipf"
    assert spec.provider_revision
    assert spec.document_schema_version == "2.0.0"
    assert spec.document_schema_revision.startswith("sha256:")
    assert spec.staged_config_revision.startswith("sha256:")

    staged = _staged_config(spec)
    assert staged["output"]["directory"] == "results"
    assert "handoff_voxel_file" not in staged["output"]
    assert all(not Path(entry.target).is_absolute() for entry in spec.staging)
    assert {(item.name, item.optional) for item in spec.artifacts} == {
        ("visualization", True),
        ("handoff-label", False),
        ("handoff-continuous", False),
    }


def _with_restart(**restart: Any) -> DocumentEnvelope:
    document = _document()
    authored = {**document.authored, "allow_experimental": True, "restart": restart}
    return document.model_copy(update={"authored": authored})


def test_checkpoints_go_into_the_run_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("TI_BACKEND", "cpu")
    document = _with_restart(checkpoint_frequency=5, checkpoint_directory=str(tmp_path / "mine"))
    spec = _provider().prepare_run(document)
    assert _staged_config(spec)["restart"]["checkpoint_directory"] == "checkpoints"
    folders = {item.target for item in spec.staging if item.action is StagingAction.MKDIR}
    assert "checkpoints" in folders
    assert ("checkpoints", "checkpoints/*") in {(item.name, item.path) for item in spec.artifacts}


def test_a_restart_reads_an_existing_checkpoint_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("TI_BACKEND", "cpu")
    folder = tmp_path / "checkpoints"
    document = _with_restart(restart_from=str(folder))
    for present in (False, True):  # missing, then a file in its place
        if present:
            folder.write_text("no folder")
        with pytest.raises(RunPreparationError) as refused:
            _provider().prepare_run(document)
        assert refused.value.stage == "validation"
        (diagnostic,) = refused.value.diagnostics
        assert diagnostic.code == "tipf.run.input_missing"
        assert diagnostic.pointer == "/restart/restart_from"

    folder.unlink()
    folder.mkdir()
    (tmp_path / "config.yaml").touch()
    source = DocumentSource(format=SourceFormat.YAML, path=str(tmp_path / "config.yaml"))
    beside = _with_restart(restart_from="checkpoints").model_copy(update={"source": source})
    for case in (document, beside):
        staged = _staged_config(_provider().prepare_run(case))
        assert staged["restart"]["restart_from"] == str(folder.resolve())


def test_prepare_run_classifies_scaffold_migration_and_validation_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TI_BACKEND", "cpu")
    document = _document()

    scaffold_authored = deepcopy(document.authored)
    scaffold_authored["physics_complete"] = False
    with pytest.raises(RunPreparationError) as scaffold:
        _provider().prepare_run(document.model_copy(update={"authored": scaffold_authored}))
    assert scaffold.value.stage == "scaffold"
    assert scaffold.value.diagnostics[0].code == "tipf.scaffold.physics_incomplete"

    legacy = DocumentEnvelope(
        app_id="tipf",
        schema_id=LEGACY_SCHEMA_ID,
        schema_version=SemanticVersion(major=1, minor=0, patch=0),
        authored={"time_step": 1.0},
    )
    with pytest.raises(RunPreparationError) as migration:
        _provider().prepare_run(legacy)
    assert migration.value.stage == "migration"

    invalid_authored = deepcopy(document.authored)
    invalid_authored["time"]["n_steps"] = 0
    with pytest.raises(RunPreparationError) as validation:
        _provider().prepare_run(document.model_copy(update={"authored": invalid_authored}))
    assert validation.value.stage == "validation"
    assert validation.value.diagnostics


def test_prepare_run_rejects_unsupported_backend_and_unsafe_output_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TI_BACKEND", "invented")
    with pytest.raises(RunPreparationError) as backend:
        _provider().prepare_run(_document())
    assert backend.value.stage == "validation"
    assert backend.value.diagnostics[0].code == "tipf.run.unsupported_backend"

    monkeypatch.setenv("TI_BACKEND", "cpu")
    document = _document()
    authored = deepcopy(document.authored)
    authored["name"] = "../escape"
    with pytest.raises(RunPreparationError) as name:
        _provider().prepare_run(document.model_copy(update={"authored": authored}))
    assert name.value.diagnostics[0].code == "tipf.run.unsafe_name"


def test_prepare_run_refuses_metal_outside_its_f32_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TI_BACKEND", "metal")
    document = _document()
    authored = deepcopy(document.authored)
    authored.setdefault("optimization", {})["ti_type"] = "f64"
    with pytest.raises(RunPreparationError) as f64_run:
        _provider().prepare_run(document.model_copy(update={"authored": authored}))
    assert f64_run.value.stage == "validation"
    assert f64_run.value.diagnostics[0].code == "tipf.run.metal_scope"
    assert "f32 only" in str(f64_run.value)

    authored["optimization"]["ti_type"] = "f32"
    spec = _provider().prepare_run(document.model_copy(update={"authored": authored}))
    assert spec.backend == "metal" and spec.taichi_default_fp == "f32"


class _FakeTaichi:
    def __init__(self) -> None:
        self.synced = False
        self.reset_called = False

    def sync(self) -> None:
        self.synced = True

    def reset(self) -> None:
        self.reset_called = True


def _write_staged_config(path: Path) -> dict[str, Any]:
    spec = _provider().prepare_run(_document())
    config = _staged_config(spec)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config


def test_runner_announces_existing_visualization_and_handoffs_with_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / "config.yaml"
    config = _write_staged_config(config_path)
    fake_taichi = _FakeTaichi()
    observed_existing: list[bool] = []
    original_emit = runner._emit

    class Manager:
        def run(self) -> None:
            output = tmp_path / "results" / config["name"]
            output.mkdir(parents=True)
            (output / "frame_000000.npz").write_bytes(b"viz")
            (output / "handoff_label.npz").write_bytes(b"label")
            (output / "handoff_continuous.npz").write_bytes(b"continuous")

    def checking_emit(kind: str, **payload: Any) -> None:
        if kind == "artifact":
            observed_existing.append((tmp_path / payload["artifact"]["path"]).is_file())
        original_emit(kind, **payload)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "_initialize_taichi", lambda *_args: fake_taichi)
    monkeypatch.setattr(runner, "_manager_factory", lambda _config: Manager())
    monkeypatch.setattr(runner, "_emit", checking_emit)

    assert runner.main(["config.yaml", "--backend", "cpu", "--default-fp", "f64"]) == 0
    events = _events(capsys.readouterr().out)
    artifacts = [event["artifact"] for event in events if event["kind"] == "artifact"]
    assert observed_existing == [True, True, True]
    assert {item["name"] for item in artifacts} == {
        "visualization",
        "handoff-label",
        "handoff-continuous",
    }
    assert {item["metadata"]["channel"] for item in artifacts} == {
        "visualization",
        "label",
        "continuous",
    }
    assert all(item["metadata"]["schema_version"] == "2.0.0" for item in artifacts)
    assert fake_taichi.synced and fake_taichi.reset_called
    assert not {"started", "completed", "failed", "cancelled"}.intersection(
        event["kind"] for event in events
    )


@pytest.mark.parametrize(
    ("failure", "expected_code", "expected_exit"),
    [
        ("construction", "tipf.run.construction_failed", 4),
        ("runtime", "tipf.run.runtime_failed", 5),
    ],
)
def test_runner_classifies_construction_and_runtime_failures_and_resets_backend(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    failure: str,
    expected_code: str,
    expected_exit: int,
) -> None:
    _write_staged_config(tmp_path / "config.yaml")
    fake_taichi = _FakeTaichi()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "_initialize_taichi", lambda *_args: fake_taichi)
    if failure == "construction":
        monkeypatch.setattr(
            runner,
            "_manager_factory",
            lambda _config: (_ for _ in ()).throw(RuntimeError("construction boom")),
        )
    else:
        monkeypatch.setattr(
            runner,
            "_manager_factory",
            lambda _config: SimpleNamespace(
                run=lambda: (_ for _ in ()).throw(RuntimeError("runtime boom"))
            ),
        )

    assert runner.main(["config.yaml", "--backend", "cpu", "--default-fp", "f64"]) == expected_exit
    diagnostics = [
        event["diagnostic"]
        for event in _events(capsys.readouterr().out)
        if event["kind"] == "diagnostic"
    ]
    assert diagnostics[-1]["code"] == expected_code
    assert diagnostics[-1]["details"]["stage"] == failure
    assert fake_taichi.reset_called


def test_runner_validation_failure_occurs_before_taichi_initialization(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "config.yaml").write_text("version: '2.0'\nname: broken\n", encoding="utf-8")
    initialized = False

    def initialize(*_args: Any) -> _FakeTaichi:
        nonlocal initialized
        initialized = True
        return _FakeTaichi()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "_initialize_taichi", initialize)
    assert runner.main(["config.yaml", "--backend", "cpu", "--default-fp", "f64"]) == 2
    assert not initialized
    diagnostic = next(
        event["diagnostic"]
        for event in _events(capsys.readouterr().out)
        if event["kind"] == "diagnostic"
    )
    assert diagnostic["code"] == "tipf.run.validation_failed"


def test_runner_classifies_taichi_initialization_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_staged_config(tmp_path / "config.yaml")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        runner,
        "_initialize_taichi",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("backend unavailable")),
    )

    assert runner.main(["config.yaml", "--backend", "cpu", "--default-fp", "f64"]) == 3
    diagnostic = next(
        event["diagnostic"]
        for event in _events(capsys.readouterr().out)
        if event["kind"] == "diagnostic"
    )
    assert diagnostic["code"] == "tipf.run.initialization_failed"
    assert diagnostic["details"]["stage"] == "initialization"


def test_runner_cancellation_resets_backend_without_forging_terminal_event(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_staged_config(tmp_path / "config.yaml")
    fake_taichi = _FakeTaichi()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "_initialize_taichi", lambda *_args: fake_taichi)
    monkeypatch.setattr(
        runner,
        "_manager_factory",
        lambda _config: SimpleNamespace(
            run=lambda: (_ for _ in ()).throw(runner._CancellationRequested("test"))
        ),
    )

    assert runner.main(["config.yaml", "--backend", "cpu", "--default-fp", "f64"]) == 130
    events = _events(capsys.readouterr().out)
    assert fake_taichi.reset_called
    assert not {"completed", "failed", "cancelled"}.intersection(event["kind"] for event in events)
