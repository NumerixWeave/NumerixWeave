"""What the options of ``serve`` pass on to the service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from nw_capabilities import cli, server


def test_cli_serve_propagates_the_configured_run_root(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    captured: dict[str, Any] = {}

    def fake_serve(**kwargs: Any) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(server, "generate_token", lambda: "run-root-token")
    monkeypatch.setattr(server, "serve", fake_serve)
    run_root = tmp_path / "configured-runs"

    status = cli.main(["serve", "--port", "0", "--run-root", str(run_root)])

    assert status == 0
    assert captured == {
        "host": "127.0.0.1",
        "port": 0,
        "token": "run-root-token",
        "run_root": run_root,
        "exit_on_stdin_eof": False,
        "allowed_roots": (),
    }


def test_cli_serve_prefers_an_explicit_supervisor_token(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    def fail_if_generated() -> str:
        raise AssertionError("explicit supervisor tokens must bypass token generation")

    def fake_serve(**kwargs: Any) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(server, "generate_token", fail_if_generated)
    monkeypatch.setattr(server, "serve", fake_serve)

    status = cli.main(["serve", "--port", "0", "--token", "rust-generated-token"])

    assert status == 0
    assert captured["token"] == "rust-generated-token"
    assert captured["run_root"] is None


def test_cli_serve_ties_the_service_to_its_standard_input_on_request(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(server, "serve", lambda **kwargs: captured.update(kwargs))

    assert cli.main(["serve", "--port", "0", "--exit-on-stdin-eof"]) == 0
    assert captured["exit_on_stdin_eof"] is True


def test_cli_serve_takes_several_allowed_folders(tmp_path: Path, monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(server, "serve", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    for name in ("home/cases", "meshes", "work"):
        (tmp_path / name).mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "work")

    folders = ["--allowed-root", "~/cases", "--allowed-root", str(tmp_path / "work/../meshes")]
    assert cli.main(["serve", "--port", "0", *folders]) == 0
    assert captured["allowed_roots"] == (
        (tmp_path / "home/cases").resolve(),
        (tmp_path / "meshes").resolve(),
    )


@pytest.mark.parametrize("name", ["gone", "file.txt"])
def test_cli_serve_refuses_an_allowed_folder_that_is_none(
    tmp_path: Path, monkeypatch: Any, name: str
) -> None:
    monkeypatch.setattr(server, "serve", lambda **_: pytest.fail("the service must not start"))
    (tmp_path / "file.txt").touch()
    with pytest.raises(SystemExit, match=f"{name}.*is not an existing folder"):
        cli.main(["serve", "--allowed-root", str(tmp_path), "--allowed-root", str(tmp_path / name)])


def test_cli_serve_does_not_open_the_home_folder_by_its_working_directory(
    tmp_path: Path, monkeypatch: Any
) -> None:
    started: list[Any] = []
    monkeypatch.setattr(server, "serve", lambda **kwargs: started.append(kwargs))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    (tmp_path / "cases").mkdir()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="start the service in the NumerixWeave checkout"):
        cli.main(["serve", "--allowed-root", str(tmp_path / "cases")])
    assert not started
    assert cli.main(["serve"]) == 0
