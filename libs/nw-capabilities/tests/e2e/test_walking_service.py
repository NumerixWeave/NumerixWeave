"""Real-process walking service proof using only the public HTTP protocol."""

from __future__ import annotations

import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from nw_capabilities.server import AUTH_HEADER

REPO_ROOT = Path(__file__).resolve().parents[4]
CAPABILITIES_SOURCE = REPO_ROOT / "libs" / "nw-capabilities" / "src"
MOCK_PROVIDER_ROOT = REPO_ROOT / "libs" / "nw-capabilities" / "examples" / "mock_provider"
TOKEN = "rust-generated-token-b1-6-0123456789"


def _install_mock_provider(site: Path) -> None:
    uv = shutil.which("uv")
    assert uv is not None, "walking service wheel fixture requires uv"
    environment = os.environ.copy()
    environment["UV_CACHE_DIR"] = str(site.parent / "uv-cache")
    environment["UV_OFFLINE"] = "1"
    wheel_dir = site.parent / "wheel"
    build = subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(wheel_dir)],
        cwd=MOCK_PROVIDER_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert build.returncode == 0, build.stderr or build.stdout
    wheels = tuple(wheel_dir.glob("nw_mock_provider-*.whl"))
    assert len(wheels) == 1, wheels
    install = subprocess.run(
        [uv, "pip", "install", "--target", str(site), "--no-deps", str(wheels[0])],
        cwd=site.parent,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert install.returncode == 0, install.stderr or install.stdout


def _poison_simulation_app_imports(site: Path) -> None:
    for name in ("taichi", "tifem", "tifft", "tipf"):
        (site / f"{name}.py").write_text(
            f"raise RuntimeError('forbidden simulation app import: {name}')\n",
            encoding="utf-8",
        )


def _environment(site: Path) -> dict[str, str]:
    environment = os.environ.copy()
    paths = (site, CAPABILITIES_SOURCE)
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = os.pathsep.join(
        [*(str(path) for path in paths), *((existing,) if existing else ())]
    )
    return environment


def _read_ready(process: subprocess.Popen[str], timeout: float) -> tuple[int, str]:
    assert process.stdout is not None
    ready, _, _ = select.select([process.stdout], [], [], timeout)
    if not ready:
        raise TimeoutError("walking service did not emit READY")
    line = process.stdout.readline().rstrip("\n")
    match = re.fullmatch(r"READY (\d+) (\S+)", line)
    assert match is not None, line
    return int(match.group(1)), match.group(2)


def _request(
    base_url: str,
    path: str,
    *,
    token: str | None = TOKEN,
    method: str = "GET",
    payload: Any = None,
    timeout: float = 10.0,
) -> tuple[int, bytes, str]:
    data = None
    headers: dict[str, str] = {}
    if token is not None:
        headers[AUTH_HEADER] = token
    if payload is not None:
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        base_url + path,
        data=data,
        headers=headers,
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(), response.headers.get_content_type()
    except urllib.error.HTTPError as error:
        return error.code, error.read(), error.headers.get_content_type()


def _json_request(*args: Any, **kwargs: Any) -> tuple[int, Any]:
    status, body, _ = _request(*args, **kwargs)
    return status, json.loads(body)


def _wait_terminal(base_url: str, run_id: str, timeout: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status, payload = _json_request(base_url, f"/api/runs/{run_id}")
        assert status == 200
        if payload["terminal_kind"]:
            return payload
        time.sleep(0.02)
    raise AssertionError(f"run {run_id} did not reach a terminal state")


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _wait_pid_gone(pid: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while _pid_exists(pid) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not _pid_exists(pid), f"process {pid} survived cleanup"


@pytest.mark.e2e
def test_mock_provider_walks_the_real_service_and_reaps_every_process(
    tmp_path: Path,
    cold_start_seconds: float,
) -> None:
    site = tmp_path / "site-packages"
    site.mkdir()
    _install_mock_provider(site)
    _poison_simulation_app_imports(site)
    environment = _environment(site)
    run_root = tmp_path / "runs"

    ready_probe = subprocess.run(
        [
            sys.executable,
            "-m",
            "nw_capabilities",
            "probe",
            "--json",
            "--required-protocol",
            "1.0.0",
        ],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    incompatible_probe = subprocess.run(
        [
            sys.executable,
            "-m",
            "nw_capabilities",
            "probe",
            "--json",
            "--required-protocol",
            "2.0.0",
        ],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ready_probe.returncode == 0, ready_probe.stderr
    assert json.loads(ready_probe.stdout)["classification"] == "ready"
    assert incompatible_probe.returncode == 1
    assert json.loads(incompatible_probe.stdout)["classification"] == "incompatible_protocol"

    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "nw_capabilities",
            "serve",
            "--port",
            "0",
            "--token",
            TOKEN,
            "--run-root",
            str(run_root),
        ],
        cwd=REPO_ROOT,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    run_pids: list[int] = []
    try:
        port, ready_token = _read_ready(process, cold_start_seconds)
        assert ready_token == TOKEN
        base_url = f"http://127.0.0.1:{port}"

        health_status, health = _json_request(base_url, "/api/healthz", token=None)
        denied_status, _ = _json_request(base_url, "/api/apps", token="wrong-token")
        # The first listing loads every installed descriptor, each in its own interpreter.
        apps_status, apps = _json_request(base_url, "/api/apps", timeout=cold_start_seconds)
        schema_status, schemas = _json_request(base_url, "/api/apps/mockapp/schemas")
        profile_status, profile = _json_request(base_url, "/api/apps/mockapp/presentation")

        assert health_status == 200 and health["status"] == "ok"
        assert denied_status == 401
        assert apps_status == schema_status == profile_status == 200
        app_ids = [app["app_id"] for app in apps["apps"]]
        assert app_ids == sorted(set(app_ids))
        assert "mockapp" in app_ids
        assert schemas[0]["schema_id"].endswith("/mockapp/case")
        assert profile["app_id"] == "mockapp"

        source = {"format": "json", "path": "case.json"}
        content = '{"mode":"demo"}'
        recognized_status, recognized = _json_request(
            base_url,
            "/api/documents/recognize",
            method="POST",
            payload={"content": content, "source": source},
        )
        parsed_status, parsed = _json_request(
            base_url,
            "/api/apps/mockapp/documents/parse",
            method="POST",
            payload={"content": content, "source": source},
        )
        evaluated_status, evaluated = _json_request(
            base_url,
            "/api/apps/mockapp/documents/evaluate",
            method="POST",
            payload={"document": parsed["document"]},
        )
        rendered_status, rendered = _json_request(
            base_url,
            "/api/apps/mockapp/documents/render",
            method="POST",
            payload={
                "document": evaluated["document"],
                "profile": "canonical",
                "format": "json",
            },
        )
        operation_status, operation = _json_request(
            base_url,
            "/api/apps/mockapp/operations/document.inspect",
            method="POST",
            payload={"input": {"question": "ready"}},
        )

        assert recognized_status == parsed_status == evaluated_status == rendered_status == 200
        assert operation_status == 200
        assert recognized["candidates"][0]["app_id"] == "mockapp"
        assert evaluated["valid"] is True
        assert json.loads(rendered["text"]) == {"mode": "demo"}
        assert operation["output"] == {"received": {"question": "ready"}}

        started_status, started = _json_request(
            base_url,
            "/api/runs",
            method="POST",
            payload={"app_id": "mockapp", "document": evaluated["document"]},
        )
        assert started_status == 202
        run_pids.append(started["pid"])
        completed = _wait_terminal(base_url, started["run_id"], cold_start_seconds)
        events_status, events_body, media_type = _request(
            base_url,
            f"/api/runs/{started['run_id']}/events",
        )
        events_text = events_body.decode("utf-8")

        assert completed["terminal_kind"] == "completed"
        assert events_status == 200 and media_type == "text/event-stream"
        assert '"kind":"progress"' in events_text
        assert '"kind":"artifact"' in events_text
        assert events_text.count('"kind":"completed"') == 1
        result = json.loads((run_root / started["run_id"] / "result.json").read_text())
        assert result == {"mode": "demo", "status": "completed"}

        cancel_parse_status, cancel_parse = _json_request(
            base_url,
            "/api/apps/mockapp/documents/parse",
            method="POST",
            payload={"content": '{"mode":"cancel"}', "source": source},
        )
        cancel_start_status, cancel_start = _json_request(
            base_url,
            "/api/runs",
            method="POST",
            payload={"app_id": "mockapp", "document": cancel_parse["document"]},
        )
        assert cancel_parse_status == 200 and cancel_start_status == 202
        run_pids.append(cancel_start["pid"])
        cancel_status, cancelled = _json_request(
            base_url,
            f"/api/runs/{cancel_start['run_id']}",
            method="DELETE",
        )
        assert cancel_status == 200
        assert cancelled["terminal_kind"] == "cancelled"
        _wait_pid_gone(cancel_start["pid"])
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
        process.wait(timeout=10)
        for pid in run_pids:
            _wait_pid_gone(pid)
        assert process.stderr is not None
        stderr = process.stderr.read()
        assert TOKEN not in stderr
        assert "forbidden simulation app import" not in stderr


def _open_events(base_url: str, run_id: str) -> Any:
    request = urllib.request.Request(
        f"{base_url}/api/runs/{run_id}/events", headers={AUTH_HEADER: TOKEN}
    )
    stream = urllib.request.urlopen(request, timeout=10)
    assert stream.readline().startswith(b"id: ")
    return stream


@pytest.mark.e2e
@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
@pytest.mark.parametrize("ending", ["sigterm", "client_death"])
def test_a_run_outlives_its_event_stream_and_ends_in_time_with_the_service(
    tmp_path: Path,
    cold_start_seconds: float,
    ending: str,
) -> None:
    site = tmp_path / "site-packages"
    site.mkdir()
    _install_mock_provider(site)
    _poison_simulation_app_imports(site)
    process = subprocess.Popen(
        [
            *(sys.executable, "-m", "nw_capabilities", "serve"),
            *("--port", "0", "--token", TOKEN, "--run-root", str(tmp_path / "runs")),
            "--exit-on-stdin-eof",
        ],
        cwd=REPO_ROOT,
        env=_environment(site),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdin is not None
    try:
        port, _ = _read_ready(process, cold_start_seconds)
        base_url = f"http://127.0.0.1:{port}"
        parsed_status, parsed = _json_request(
            base_url,
            "/api/apps/mockapp/documents/parse",
            method="POST",
            payload={
                "content": '{"mode":"cancel"}',
                "source": {"format": "json", "path": "case.json"},
            },
            timeout=cold_start_seconds,
        )
        started_status, started = _json_request(
            base_url,
            "/api/runs",
            method="POST",
            payload={"app_id": "mockapp", "document": parsed["document"]},
            timeout=cold_start_seconds,
        )
        assert parsed_status == 200 and started_status == 202

        with _open_events(base_url, started["run_id"]):
            pass
        time.sleep(1.0)
        _, status = _json_request(base_url, f"/api/runs/{started['run_id']}")
        assert status["active"], "losing the event stream must not cancel the run"

        with _open_events(base_url, started["run_id"]):
            if ending == "sigterm":
                process.send_signal(signal.SIGTERM)
            else:
                process.stdin.close()
            # The desktop client kills the service 5 s after SIGTERM.
            process.wait(timeout=5)
        _wait_pid_gone(started["pid"])
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=10)
        process.stdin.close()
        assert process.stderr is not None
        assert TOKEN not in process.stderr.read()
