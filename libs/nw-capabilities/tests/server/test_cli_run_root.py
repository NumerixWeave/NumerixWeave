"""CLI propagation of the optional persistent run root."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
