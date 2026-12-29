"""The server stacks live only in their extras, not in base requires."""

from __future__ import annotations

from importlib.metadata import requires
from pathlib import Path

import tomllib

MEMBER_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"
SERVER_PACKAGES = ("fastapi", "uvicorn")


def _load_project() -> dict:
    with MEMBER_PYPROJECT.open("rb") as handle:
        return tomllib.load(handle)["project"]


def test_base_pyproject_dependencies_exclude_server_stack() -> None:
    project = _load_project()
    joined = " ".join(project.get("dependencies") or []).lower()
    for name in SERVER_PACKAGES:
        assert name not in joined


def test_server_extra_lists_fastapi_and_uvicorn() -> None:
    extras = _load_project().get("optional-dependencies", {})
    server = [item.lower() for item in extras.get("server", [])]
    assert server, "server extra must be declared so isolation is testable"
    for name in SERVER_PACKAGES:
        assert any(name in item for item in server), name


def test_installed_base_requires_exclude_server_stack() -> None:
    reqs = requires("nw-capabilities") or []
    base = [item.lower() for item in reqs if "extra ==" not in item.replace('"', "'")]
    joined = " ".join(base)
    for name in SERVER_PACKAGES:
        assert name not in joined


def test_installed_server_extra_declares_fastapi_and_uvicorn() -> None:
    reqs = requires("nw-capabilities") or []
    server = [item.lower() for item in reqs if "extra == 'server'" in item.replace('"', "'")]
    for name in SERVER_PACKAGES:
        assert any(name in item for item in server), name


def test_the_assistant_sdk_is_declared_in_its_own_extra_only() -> None:
    project = _load_project()
    extras = project.get("optional-dependencies", {})
    assert [item.split(">")[0] for item in extras["mcp"]] == ["mcp"]
    others = (*project["dependencies"], *extras["server"])
    assert not any(item.lower().startswith("mcp") for item in others)
