"""Run registration, status, replay, cancellation, and health route behavior."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from nw_capabilities.contracts import DocumentEnvelope, RunSpec, SemanticVersion
from nw_capabilities.process_supervisor import ProcessSupervisor
from nw_capabilities.server.routes.runs import (
    RUNS_PATH,
    bind_run_runtime,
    install_run_routes,
)

HOSTILE_PROCESS = Path(__file__).parent / "fixtures" / "hostile_process.py"
V1 = SemanticVersion(major=1, minor=0, patch=0)


def _document() -> DocumentEnvelope:
    return DocumentEnvelope(
        app_id="mockapp",
        schema_id="https://numerixweave.invalid/mock",
        schema_version=V1,
        authored={"mode": "test"},
    )


def _app(tmp_path: Path, mode: str) -> tuple[FastAPI, ProcessSupervisor]:
    app = FastAPI()
    supervisor = ProcessSupervisor(run_root=tmp_path / "runs", terminate_grace_seconds=0.1)

    def resolve(app_id: str, document: DocumentEnvelope) -> RunSpec:
        assert app_id == "mockapp"
        assert document.app_id == app_id
        return RunSpec(argv=(sys.executable, str(HOSTILE_PROCESS), mode))

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    bind_run_runtime(app, supervisor=supervisor, resolve_run_spec=resolve)
    install_run_routes(app)
    app.router.add_event_handler("shutdown", supervisor.shutdown)
    return app, supervisor


def _wait_terminal(client: TestClient, run_id: str) -> dict[str, object]:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        payload = client.get(f"{RUNS_PATH}/{run_id}").json()
        if payload["terminal_kind"]:
            return payload
        time.sleep(0.02)
    raise AssertionError("run never reached a terminal state")


def test_start_registers_before_replay_and_status_is_connection_independent(tmp_path: Path) -> None:
    app, _ = _app(tmp_path, "events")
    with TestClient(app) as client:
        started = client.post(
            RUNS_PATH,
            json={"app_id": "mockapp", "document": _document().model_dump(mode="json")},
        )
        assert started.status_code == 202
        run_id = started.json()["run_id"]
        terminal = _wait_terminal(client, run_id)
        replay = client.get(f"{RUNS_PATH}/{run_id}/events")

        assert terminal["terminal_kind"] == "completed"
        assert replay.status_code == 200
        assert replay.headers["content-type"].startswith("text/event-stream")
        assert f'"run_id":"{run_id}"' in replay.text
        assert replay.text.count('"kind":"completed"') == 1


def test_active_run_does_not_block_health_and_cancel_is_independent(tmp_path: Path) -> None:
    app, _ = _app(tmp_path, "sleep")
    with TestClient(app) as client:
        started = client.post(
            RUNS_PATH,
            json={"app_id": "mockapp", "document": _document().model_dump(mode="json")},
        )
        run_id = started.json()["run_id"]

        before = time.monotonic()
        assert client.get("/health").json() == {"status": "ok"}
        assert time.monotonic() - before < 0.5

        cancelled = client.delete(f"{RUNS_PATH}/{run_id}")
        assert cancelled.status_code == 200
        assert cancelled.json()["terminal_kind"] == "cancelled"
        assert client.get(f"{RUNS_PATH}/{run_id}").json()["terminal_kind"] == "cancelled"


def test_invalid_provider_result_and_unknown_run_use_structured_errors(tmp_path: Path) -> None:
    app = FastAPI()
    supervisor = ProcessSupervisor(run_root=tmp_path / "runs")
    bind_run_runtime(
        app,
        supervisor=supervisor,
        resolve_run_spec=lambda _app_id, _document: "python -c 'bad'",  # type: ignore[arg-type]
    )
    install_run_routes(app)
    app.router.add_event_handler("shutdown", supervisor.shutdown)
    with TestClient(app) as client:
        invalid = client.post(
            RUNS_PATH,
            json={"app_id": "mockapp", "document": _document().model_dump(mode="json")},
        )
        unknown = client.get(f"{RUNS_PATH}/missing")

        assert invalid.status_code == 422
        assert invalid.json()["code"] == "run_failed"
        assert unknown.status_code == 404
        assert unknown.json()["code"] == "run_not_found"


def test_provider_crash_is_a_structured_run_failure(tmp_path: Path) -> None:
    app = FastAPI()
    supervisor = ProcessSupervisor(run_root=tmp_path / "runs")

    def crash(_app_id: str, _document: DocumentEnvelope) -> RunSpec:
        raise RuntimeError("provider exploded")

    bind_run_runtime(app, supervisor=supervisor, resolve_run_spec=crash)
    install_run_routes(app)
    app.router.add_event_handler("shutdown", supervisor.shutdown)
    with TestClient(app) as client:
        response = client.post(
            RUNS_PATH,
            json={"app_id": "mockapp", "document": _document().model_dump(mode="json")},
        )

    assert response.status_code == 500
    assert response.json()["code"] == "run_failed"
    assert response.json()["details"] == {
        "stage": "provider-prepare-run",
        "exception_type": "RuntimeError",
    }
