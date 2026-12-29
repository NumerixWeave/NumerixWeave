"""Authenticated projection of opaque run-artifact handles to local paths."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nw_capabilities.contracts import (
    ArtifactDeclaration,
    DocumentEnvelope,
    RunSpec,
    SemanticVersion,
    StagingAction,
    StagingEntry,
)
from nw_capabilities.process_supervisor import ArtifactResolutionError
from nw_capabilities.server import AUTH_HEADER, create_app

TOKEN = "artifact-resolution-token"
HEADERS = {AUTH_HEADER: TOKEN}
V1 = SemanticVersion(major=1, minor=0, patch=0)


def _document() -> dict[str, Any]:
    return DocumentEnvelope(
        app_id="artifact-provider",
        schema_id="https://numerixweave.invalid/artifact-provider/case",
        schema_version=V1,
        authored={"mode": "demo"},
    ).model_dump(mode="json")


def _run_spec(script: str) -> RunSpec:
    return RunSpec(
        argv=(sys.executable, "-c", script),
        staging=(StagingEntry(action=StagingAction.MKDIR, target="results"),),
        artifacts=(
            ArtifactDeclaration(
                name="results",
                path="results/result.txt",
                media_type="text/plain",
                optional=False,
            ),
        ),
    )


def _registry_for(spec: RunSpec) -> Any:
    class Provider:
        def prepare_run(self, _document: DocumentEnvelope) -> RunSpec:
            return spec

    class Registry:
        def get(self, app_id: str) -> Provider:
            assert app_id == "artifact-provider"
            return Provider()

        def close(self) -> None:
            """The app stops the provider processes at shutdown; this double has none."""

    return Registry()


def _start(client: TestClient, spec: RunSpec) -> dict[str, Any]:
    client.app.state.run_spec_resolver = lambda _app_id, _document: spec
    response = client.post(
        "/api/runs",
        headers=HEADERS,
        json={"app_id": "artifact-provider", "document": _document()},
    )
    assert response.status_code == 202, response.text
    return response.json()


def _wait_terminal(client: TestClient, run_id: str) -> dict[str, Any]:
    for _ in range(200):
        status = client.get(f"/api/runs/{run_id}", headers=HEADERS)
        assert status.status_code == 200
        payload = status.json()
        if payload["terminal_kind"]:
            return payload
        time.sleep(0.01)
    raise AssertionError("run did not terminate")


def _artifact_handle(client: TestClient, run_id: str) -> str:
    response = client.get(f"/api/runs/{run_id}/events", headers=HEADERS)
    assert response.status_code == 200
    for line in response.text.splitlines():
        if not line.startswith("data: "):
            continue
        import json

        event = json.loads(line[6:])
        if event["kind"] == "artifact":
            return event["artifact"]["handle"]["handle"]
    raise AssertionError("completed run emitted no artifact")


def test_resolves_only_completed_service_issued_artifact_handles(tmp_path: Path) -> None:
    script = "from pathlib import Path; Path('results/result.txt').write_text('ready')"
    app = create_app(TOKEN, provider_registry=_registry_for(_run_spec(script)), run_root=tmp_path)

    with TestClient(app) as client:
        started = _start(client, _run_spec(script))
        run_id = started["run_id"]
        assert _wait_terminal(client, run_id)["terminal_kind"] == "completed"
        handle = _artifact_handle(client, run_id)

        denied = client.post("/api/runs/artifacts/resolve", json={"handle": handle})
        resolved = client.post(
            "/api/runs/artifacts/resolve", headers=HEADERS, json={"handle": handle}
        )

        assert denied.status_code == 401
        assert resolved.status_code == 200, resolved.text
        path = Path(resolved.json()["path"])
        assert path.read_text(encoding="utf-8") == "ready"
        assert path.is_relative_to((tmp_path / run_id).resolve())
        assert str(tmp_path) not in resolved.headers.get("server", "")

        client.app.state.run_supervisor.max_completed_runs = 1
        replacement = _start(client, _run_spec(script))
        assert _wait_terminal(client, replacement["run_id"])["terminal_kind"] == "completed"
        stale = client.post("/api/runs/artifacts/resolve", headers=HEADERS, json={"handle": handle})
        assert stale.status_code == 404
        assert str(tmp_path) not in stale.text


def test_resolution_fails_closed_for_active_failed_forged_and_stale_handles(
    tmp_path: Path,
) -> None:
    active_spec = _run_spec(
        "from pathlib import Path; import time; "
        "Path('results/result.txt').write_text('partial'); time.sleep(30)"
    )
    app = create_app(TOKEN, provider_registry=_registry_for(active_spec), run_root=tmp_path)

    with TestClient(app) as client:
        active = _start(client, active_spec)
        run_id = active["run_id"]
        forged = f"artifact:{run_id}/results/result.txt"
        active_response = client.post(
            "/api/runs/artifacts/resolve", headers=HEADERS, json={"handle": forged}
        )
        traversal = client.post(
            "/api/runs/artifacts/resolve",
            headers=HEADERS,
            json={"handle": f"artifact:{run_id}/../secret.txt"},
        )
        unknown = client.post(
            "/api/runs/artifacts/resolve",
            headers=HEADERS,
            json={"handle": "artifact:missing/results/result.txt"},
        )
        client.delete(f"/api/runs/{run_id}", headers=HEADERS)
        cancelled = client.post(
            "/api/runs/artifacts/resolve", headers=HEADERS, json={"handle": forged}
        )

        assert active_response.status_code == 409
        assert traversal.status_code == 404
        assert unknown.status_code == 404
        assert cancelled.status_code == 409
        assert all(
            str(tmp_path) not in response.text for response in (traversal, unknown, cancelled)
        )

    with pytest.raises(ArtifactResolutionError):
        app.state.run_supervisor.resolve_artifact(forged)

    failed_spec = _run_spec(
        "from pathlib import Path; Path('results/result.txt').write_text('partial'); "
        "raise SystemExit(7)"
    )
    failed_app = create_app(
        TOKEN, provider_registry=_registry_for(failed_spec), run_root=tmp_path / "failed"
    )
    with TestClient(failed_app) as client:
        failed = _start(client, failed_spec)
        failed_id = failed["run_id"]
        assert _wait_terminal(client, failed_id)["terminal_kind"] == "failed"
        response = client.post(
            "/api/runs/artifacts/resolve",
            headers=HEADERS,
            json={"handle": f"artifact:{failed_id}/results/result.txt"},
        )
        assert response.status_code == 409


def test_resolution_rejects_symlink_artifacts_even_when_target_is_contained(tmp_path: Path) -> None:
    script = (
        "from pathlib import Path; "
        "Path('results/real.txt').write_text('ready'); "
        "Path('results/result.txt').symlink_to('real.txt')"
    )
    app = create_app(TOKEN, provider_registry=_registry_for(_run_spec(script)), run_root=tmp_path)

    with TestClient(app) as client:
        started = _start(client, _run_spec(script))
        run_id = started["run_id"]
        assert _wait_terminal(client, run_id)["terminal_kind"] == "completed"
        handle = f"artifact:{run_id}/results/result.txt"
        response = client.post(
            "/api/runs/artifacts/resolve", headers=HEADERS, json={"handle": handle}
        )

    assert response.status_code == 404
    assert str(tmp_path) not in response.text
