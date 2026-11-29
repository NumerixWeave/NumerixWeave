#!/usr/bin/env python3
"""Walk TiFEM, TiFFT, and TiPF through the real public capability service.

This is the explicit, manually triggered cross-repository S5 integration
command. It intentionally uses HTTP only: provider imports and implementation
details remain behind ``python -m nw_capabilities serve``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import select
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TOKEN = "nw-studio-research-smoke-token"
FIXTURES = {
    "tifem": Path("examples/fem/demos/00_elastic_smoke/config.yaml"),
    "tifft": Path("examples/fft/demos/03_linear_elasticity_homogenization/config.yaml"),
    "tipf": Path("examples/pf/demos/05_binary_allen_cahn_mixed_bc_3d/config.yaml"),
}


def _phase(app_id: str, operation: str) -> None:
    print(f"[three-app][{app_id}][{operation}]", flush=True)


def _request(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    payload: Any = None,
    token: str | None = TOKEN,
    timeout: float = 30.0,
) -> tuple[int, Any]:
    body = None
    headers: dict[str, str] = {}
    if token is not None:
        headers["X-Auth-Token"] = token
    if payload is not None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        base_url + path,
        data=body,
        headers=headers,
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            return response.status, json.loads(raw) if raw else None
    except urllib.error.HTTPError as error:
        raw = error.read()
        return error.code, json.loads(raw) if raw else None


def _read_ready(process: subprocess.Popen[str], timeout: float = 30.0) -> int:
    assert process.stdout is not None
    ready, _, _ = select.select([process.stdout], [], [], timeout)
    if not ready:
        raise TimeoutError("capability service did not emit READY")
    line = process.stdout.readline().rstrip("\n")
    match = re.fullmatch(r"READY (\d+) (\S+)", line)
    if match is None or match.group(2) != TOKEN:
        raise RuntimeError(f"invalid READY handshake: {line!r}")
    return int(match.group(1))


def _wait_terminal(base_url: str, run_id: str, timeout: float = 180.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status, payload = _request(base_url, f"/api/runs/{run_id}")
        if status != 200:
            raise RuntimeError(f"run status failed with HTTP {status}: {payload}")
        if payload["terminal_kind"]:
            return payload
        time.sleep(0.05)
    raise TimeoutError(f"run {run_id} did not terminate within {timeout:g}s")


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _wait_pid_gone(pid: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while _pid_exists(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    if _pid_exists(pid):
        raise RuntimeError(f"provider child {pid} survived cleanup")


def _check_protocol_mismatch() -> None:
    completed = subprocess.run(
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
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    payload = json.loads(completed.stdout)
    if completed.returncode == 0 or payload.get("classification") != "incompatible_protocol":
        raise RuntimeError(f"protocol-major mismatch was not rejected: {payload}")


def _check_studio(studio_root: Path | None) -> None:
    if studio_root is None:
        return
    for command in (
        ["pnpm", "check:source-imports"],
        [
            "pnpm",
            "check:protocol-sync",
            "--",
            "--authoritative",
            str(REPO_ROOT / "libs/nw-capabilities/src/nw_capabilities/openapi-v1.json"),
        ],
    ):
        completed = subprocess.run(command, cwd=studio_root, check=False)
        if completed.returncode != 0:
            raise RuntimeError(
                f"Studio command failed ({completed.returncode}): {' '.join(command)}"
            )


def _walk_document(base_url: str, app_id: str, fixture: Path, saved_root: Path) -> dict[str, Any]:
    saved_root.mkdir(parents=True, exist_ok=True)
    content = (REPO_ROOT / fixture).read_text(encoding="utf-8")
    source = {"format": "yaml", "path": str(fixture)}
    _phase(app_id, "parse")
    status, parsed = _request(
        base_url,
        f"/api/apps/{app_id}/documents/parse",
        method="POST",
        payload={"content": content, "source": source},
    )
    if status != 200 or not parsed.get("ok") or parsed.get("document") is None:
        raise RuntimeError(f"{app_id} parse failed: HTTP {status}: {parsed}")
    _phase(app_id, "evaluate")
    status, evaluated = _request(
        base_url,
        f"/api/apps/{app_id}/documents/evaluate",
        method="POST",
        payload={"document": parsed["document"]},
    )
    if status != 200 or not evaluated.get("valid"):
        raise RuntimeError(f"{app_id} evaluate failed: HTTP {status}: {evaluated}")
    _phase(app_id, "render-save-reopen")
    status, rendered = _request(
        base_url,
        f"/api/apps/{app_id}/documents/render",
        method="POST",
        payload={"document": evaluated["document"], "profile": "canonical", "format": "yaml"},
    )
    if status != 200:
        raise RuntimeError(f"{app_id} render failed: HTTP {status}: {rendered}")
    saved = saved_root / f"{app_id}.yaml"
    saved.write_text(rendered["text"], encoding="utf-8")
    status, reopened = _request(
        base_url,
        f"/api/apps/{app_id}/documents/parse",
        method="POST",
        payload={"content": saved.read_text(encoding="utf-8"), "source": source},
    )
    if status != 200 or not reopened.get("ok"):
        raise RuntimeError(f"{app_id} reopen failed: HTTP {status}: {reopened}")
    status, reevaluated = _request(
        base_url,
        f"/api/apps/{app_id}/documents/evaluate",
        method="POST",
        payload={"document": reopened["document"]},
    )
    if status != 200 or not reevaluated.get("valid"):
        raise RuntimeError(f"{app_id} re-evaluate failed: HTTP {status}: {reevaluated}")
    return reevaluated["document"]


def _start_run(base_url: str, app_id: str, document: dict[str, Any]) -> dict[str, Any]:
    _phase(app_id, "run-start")
    status, started = _request(
        base_url,
        "/api/runs",
        method="POST",
        payload={"app_id": app_id, "document": document},
    )
    if status != 202:
        raise RuntimeError(f"{app_id} run start failed: HTTP {status}: {started}")
    return started


def run(studio_root: Path | None) -> None:
    _phase("all", "studio-boundary")
    _check_studio(studio_root)
    _phase("all", "protocol-major-mismatch")
    _check_protocol_mismatch()
    with tempfile.TemporaryDirectory(prefix="nw-three-app-") as directory:
        temp_root = Path(directory)
        run_root = temp_root / "runs"
        environment = os.environ.copy()
        environment["TI_BACKEND"] = "cpu"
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
        children: list[int] = []
        try:
            port = _read_ready(process)
            base_url = f"http://127.0.0.1:{port}"
            _phase("all", "discovery")
            status, inventory = _request(base_url, "/api/apps")
            discovered = {row["app_id"] for row in inventory.get("apps", [])}
            if status != 200 or discovered != set(FIXTURES):
                raise RuntimeError(f"unexpected provider inventory: HTTP {status}: {inventory}")
            status, _ = _request(base_url, "/api/apps/intentionally-missing/manifest")
            if status != 404:
                raise RuntimeError(f"missing-provider isolation returned HTTP {status}")
            status, inventory_after = _request(base_url, "/api/apps")
            if status != 200 or {row["app_id"] for row in inventory_after["apps"]} != {
                row["app_id"] for row in inventory["apps"]
            }:
                raise RuntimeError("missing-provider request changed healthy discovery")

            documents = {
                app_id: _walk_document(base_url, app_id, fixture, temp_root / "saved")
                for app_id, fixture in FIXTURES.items()
            }
            for app_id, document in documents.items():
                started = _start_run(base_url, app_id, document)
                if started.get("pid") is not None:
                    children.append(int(started["pid"]))
                terminal = _wait_terminal(base_url, started["run_id"])
                _phase(app_id, f"run-{terminal['terminal_kind']}")
                if terminal["terminal_kind"] != "completed":
                    raise RuntimeError(f"{app_id} run failed: {terminal}")

            cancelling = _start_run(base_url, "tifft", documents["tifft"])
            if cancelling.get("pid") is not None:
                children.append(int(cancelling["pid"]))
            status, cancelled = _request(
                base_url,
                f"/api/runs/{cancelling['run_id']}",
                method="DELETE",
            )
            if status != 200 or cancelled.get("terminal_kind") != "cancelled":
                raise RuntimeError(f"cancellation failed: HTTP {status}: {cancelled}")
            _wait_pid_gone(int(cancelling["pid"]))
            _phase("tifft", "cancelled-clean")

            resolved_root = run_root.resolve()
            for path in run_root.rglob("*"):
                path.resolve().relative_to(resolved_root)
            _phase("all", "output-containment-clean")
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
            process.wait(timeout=15)
            for pid in children:
                _wait_pid_gone(pid)
            if process.stderr is not None:
                stderr = process.stderr.read()
                if TOKEN in stderr:
                    raise RuntimeError("capability service leaked its token to stderr")
    print("[three-app] PASS", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio-root", type=Path)
    args = parser.parse_args(argv)
    run(args.studio_root.resolve() if args.studio_root else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
