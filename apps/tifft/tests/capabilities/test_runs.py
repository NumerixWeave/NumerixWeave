"""TiFFT RunSpec preparation and the child-run event stream."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from nw_capabilities.contracts import DocumentSource, SourceFormat, StagingAction
from tifft.capabilities import runner, runs
from tifft.capabilities.cells import generate_case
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


def test_prepare_run_checks_and_resolves_the_files_of_every_damage_seed(tmp_path: Path) -> None:
    provider = _provider()
    source = REPO_ROOT / "examples/fft/demos/01_elastic_pff_random_spheres/config.yaml"
    authored = yaml.safe_load(source.read_text(encoding="utf-8"))
    pattern = authored["physics"]["damage"]["initial_damage"][0]
    seed = tmp_path / "seed.npz"
    seed.touch()
    authored["physics"]["damage"]["initial_damage"] = [
        pattern,
        {"type": "voxel", "path": str(seed)},
        {"type": "voxel", "path": "missing.npz"},
    ]
    document = _document().model_copy(update={"authored": authored})

    with pytest.raises(RunPreparationError, match="run inputs are missing") as raised:
        provider.prepare_run(document)
    assert [item.pointer for item in raised.value.diagnostics] == [
        "/physics/damage/initial_damage/2/path"
    ]

    del authored["physics"]["damage"]["initial_damage"][2]
    staged = yaml.safe_load(provider.prepare_run(document).staging[0].content)
    assert staged["physics"]["damage"]["initial_damage"][1]["path"] == str(seed)


def _staged_config(spec: Any) -> dict[str, Any]:
    (rendered,) = (item.content for item in spec.staging if item.target == "config.yaml")
    return yaml.safe_load(rendered)


def _with_restart(**restart: Any) -> Any:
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
        with pytest.raises(RunPreparationError, match="run inputs are missing") as refused:
            _provider().prepare_run(document)
        (diagnostic,) = refused.value.diagnostics
        assert diagnostic.code == "tifft.run.input_missing"
        assert diagnostic.pointer == "/restart/restart_from"

    folder.unlink()
    folder.mkdir()
    staged = _staged_config(_provider().prepare_run(document))
    assert staged["restart"]["restart_from"] == str(folder.resolve())


def _odd_plies(file: Path) -> dict[str, Any]:
    """A 0/90 laminate with one voxel per ply, written beside ``file``."""
    ply = {"E1": 140.0, "E2": 10.0, "G12": 5.0, "nu12": 0.3, "nu23": 0.4}
    parameters = {"angles_deg": [0.0, 90.0], "ply_thickness": 1.0, "ply": ply, "voxels_per_ply": 1}
    return generate_case("case.generate.laminate_cell", parameters, file)["authored"]


def _remarks(file: Path, authored: dict[str, Any]) -> list[dict[str, Any]]:
    """The diagnostics of the prepared run."""
    provider = TifftCapabilityProvider(repository_root=file.parent)
    source = DocumentSource(format=SourceFormat.YAML, path=str(file))
    parsed = provider.parse(yaml.safe_dump(authored).encode(), source)
    assert parsed.ok and parsed.document is not None
    return (provider.prepare_run(parsed.document).model_extra or {})["diagnostics"]


def test_prepare_run_warns_about_layers_that_the_grid_cannot_resolve(tmp_path: Path) -> None:
    file = tmp_path / "cell.yaml"
    authored = _odd_plies(file)
    assert _remarks(file, authored) == []  # The generator chose the native rule.
    del authored["solver"]["fft"]
    [remark] = _remarks(file, authored)
    assert remark["code"] == "tifft.run.unresolved_layers"
    assert remark["severity"] == "warning"
    assert remark["pointer"] == "/solver/fft/nyquist"
    assert "about 2.9 % too high across layers normal to z" in str(remark["message"])

    # A file that cannot be read is the run's to report.
    file.with_suffix(".npz").write_text("no archive")
    assert _remarks(file, authored) == []
    with file.with_suffix(".npz").open("wb") as stream:
        np.save(stream, np.zeros((2, 2, 2), dtype=np.int32))  # An .npy file with the name .npz.
    assert _remarks(file, authored) == []


def test_prepare_run_does_not_read_a_large_phase_map(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The size comes from ``grid.dims``, so the small file here shows whether it was read."""
    file = tmp_path / "cell.yaml"
    authored = _odd_plies(file)
    del authored["solver"]["fft"]
    read: list[Path] = []
    reader = runs.voxel_file

    def recorded(path: Path) -> np.ndarray:
        read.append(path)
        return reader(path)

    monkeypatch.setattr(runs, "voxel_file", recorded)
    authored["grid"]["dims"] = [256, 256, 256]
    assert len(_remarks(file, authored)) == 1 and len(read) == 1
    authored["grid"]["dims"] = [256, 256, 258]
    assert _remarks(file, authored) == [] and len(read) == 1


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
    # The engineer finds the whole error in the run folder.
    assert "super-secret" in (tmp_path / "failure.txt").read_text("utf-8")
