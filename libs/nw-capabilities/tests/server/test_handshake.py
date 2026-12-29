"""Subprocess proof for the machine-readable READY startup contract."""

from __future__ import annotations

import json
import re
import select
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from nw_capabilities.server import AUTH_HEADER, HEALTH_PATH, SYSTEM_PATH

REPO_ROOT = Path(__file__).resolve().parents[4]


def _readline_with_timeout(process: subprocess.Popen[str], timeout: float) -> str:
    assert process.stdout is not None
    ready, _, _ = select.select([process.stdout], [], [], timeout)
    if not ready:
        raise TimeoutError("capability service did not emit READY")
    return process.stdout.readline().rstrip("\n")


def _get_json(url: str, token: str | None = None) -> tuple[int, dict[str, object]]:
    headers = {} if token is None else {AUTH_HEADER: token}
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def test_serve_emits_ready_only_after_the_socket_accepts_requests(
    cold_start_seconds: float,
) -> None:
    token: str | None = None
    process = subprocess.Popen(
        [sys.executable, "-m", "nw_capabilities", "serve", "--port", "0"],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        first_line = _readline_with_timeout(process, cold_start_seconds)
        match = re.fullmatch(r"READY (\d+) ([A-Za-z0-9_-]{32,})", first_line)
        assert match is not None, first_line
        port, token = int(match.group(1)), match.group(2)
        base_url = f"http://127.0.0.1:{port}"

        health_status, health = _get_json(base_url + HEALTH_PATH)
        denied_status, _ = _get_json(base_url + SYSTEM_PATH)
        system_status, system = _get_json(base_url + SYSTEM_PATH, token)

        assert health_status == 200
        assert health["status"] == "ok"
        assert denied_status == 401
        assert system_status == 200
        assert system["service"] == "NumerixWeave capability service"
        assert system["protocol_version"] == {"major": 1, "minor": 4, "patch": 0}

        time.sleep(0.05)
        assert process.poll() is None
        assert process.stdout is not None
        ready, _, _ = select.select([process.stdout], [], [], 0)
        assert not ready, "READY must be the only startup line written to stdout"
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
        process.wait(timeout=10)
        assert process.stderr is not None
        stderr = process.stderr.read()
        if token is not None:
            assert token not in stderr


def test_serve_rejects_non_loopback_binding() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "nw_capabilities",
            "serve",
            "--host",
            "0.0.0.0",
            "--port",
            "0",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode != 0
    assert completed.stdout == ""
    assert "127.0.0.1" in completed.stderr
