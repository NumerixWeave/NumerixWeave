"""Every example case of every application gets one answer, from any entry."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mcp import Client

from nw_capabilities import cases, cli
from nw_capabilities.cases import CaseEditor, CaseFolders
from nw_capabilities.contracts import EvidenceKind
from nw_capabilities.mcp import build_server
from nw_capabilities.registry import ProviderRegistry
from nw_capabilities.server import AUTH_HEADER
from nw_capabilities.server.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[4]
APPS = ("tifem", "tifft", "tipf")


@pytest.fixture(scope="module")
def tools(shared_registry: ProviderRegistry, tmp_path_factory: Any) -> CaseEditor:
    folders = CaseFolders(tmp_path_factory.mktemp("config") / "none.txt")
    assert folders.checkout == REPO_ROOT
    return CaseEditor(REPO_ROOT, folders=folders, registry=shared_registry)


def _example_files(registry: ProviderRegistry, app: str) -> list[str]:
    return [
        evidence.reference
        for template in registry.templates(app)
        for evidence in template.evidence
        if evidence.kind is EvidenceKind.DEMO
    ]


def _over_mcp(tools: CaseEditor, app: str, paths: list[str]) -> list[dict[str, Any]]:
    async def ask() -> list[dict[str, Any]]:
        async with Client(build_server(tools)) as client:
            results = [
                await client.call_tool("case_check", {"path": path, "app": app}) for path in paths
            ]
        assert not any(result.is_error for result in results)
        return [json.loads(result.content[0].text) for result in results]

    return asyncio.run(ask())


def _over_http(registry: ProviderRegistry, app: str, paths: list[str]) -> list[dict[str, Any]]:
    answers = []
    service = create_app("test-token", provider_registry=registry)
    with TestClient(service, headers={AUTH_HEADER: "test-token"}) as client:
        for path in paths:
            response = client.post(
                f"/api/apps/{app}/documents/check",
                json={
                    "content": (REPO_ROOT / path).read_text(encoding="utf-8"),
                    "source": {"format": "yaml", "path": path},
                },
            )
            assert response.status_code == 200, response.text
            answers.append(response.json())
    return answers


@pytest.mark.parametrize("app", APPS)
def test_command_line_http_and_assistant_agree_on_every_example(
    shared_registry: ProviderRegistry,
    tools: CaseEditor,
    app: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths = _example_files(shared_registry, app)
    assert len(paths) >= 8
    assistant = _over_mcp(tools, app, paths)
    http = _over_http(shared_registry, app, paths)
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(cases, "CaseEditor", lambda base: tools)

    for path, by_assistant, by_http in zip(paths, assistant, http, strict=True):
        status = cli.main(["check", path, "--app", app])
        by_command = json.loads(capsys.readouterr().out)
        assert by_command == by_assistant, path
        assert status == (0 if by_command["ready"] else 1), path
        assert by_assistant["ready"] is by_http["ready"], path
        assert by_assistant["sha256"] == by_http["sha256"], path
        assert by_assistant["inputs"] == by_http["inputs"], path
        shown = [
            {key: value for key, value in item.items() if value not in ("", None)}
            for item in by_http["findings"]
        ]
        assert by_assistant["findings"] == shown, path
    assert any(item["ready"] for item in assistant)
    assert not all(item["ready"] for item in assistant)


@pytest.mark.parametrize("app", APPS)
def test_the_application_is_recognized_from_the_file(tools: CaseEditor, app: str) -> None:
    for path in _example_files(tools.registry, app)[:2]:
        assert tools.case_check(path)["app"] == app


@pytest.mark.parametrize("app", APPS)
def test_every_page_of_every_topic_is_small(tools: CaseEditor, app: str) -> None:
    for topic in cases.TOPICS:
        listing = tools.app_describe(app, topic)
        assert listing["items"], topic
        assert len(json.dumps(listing)) < 45_000, topic
        if topic in {"catalogs", "templates", "workflows"}:
            for item in listing["items"]:
                assert len(json.dumps(tools.app_describe(app, topic, item["id"]))) < 45_000, item
