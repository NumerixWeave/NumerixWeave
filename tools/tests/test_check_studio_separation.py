"""tools/check_studio_separation.py: capability boundary, checkout provenance, protocol sync."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS_DIR))

from check_studio_separation import (
    AUTHORITATIVE_OPENAPI,
    STUDIO_OPENAPI,
    capability_boundary_violations,
    checkout_input_violations,
    checkout_ref_violations,
    checkout_repository_violations,
    legacy_gui_violations,
    protocol_artifact_violations,
    studio_protocol_sync_violations,
)


def _commit(repo: Path, message: str) -> str:
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", message], cwd=repo, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def _init_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "gate@example.invalid"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Gate Test"], cwd=repo, check=True)


def _openapi(title: str = "contract") -> bytes:
    return (
        '{"info":{"title":"' + title + '","version":"1"},"openapi":"3.1.0","paths":{}}\n'
    ).encode()


def test_capability_boundary_rejects_app_import_and_literal_dispatch(tmp_path: Path) -> None:
    source = tmp_path / "libs/nw-capabilities/src/nw_capabilities"
    source.mkdir(parents=True)
    (source / "generic.py").write_text(
        'import tifem\n\ndef choose(app_id):\n    if app_id == "tipf":\n        return 1\n',
        encoding="utf8",
    )

    failures = capability_boundary_violations(tmp_path)

    assert any("imports tifem" in failure for failure in failures)
    assert any("app-id branch on tipf" in failure for failure in failures)


def test_capability_boundary_rejects_a_legacy_compatibility_adapter(tmp_path: Path) -> None:
    compat = tmp_path / "libs/nw-capabilities/src/nw_capabilities/server/compat"
    compat.mkdir(parents=True)
    (compat / "tifem_gui_v1.py").write_text(
        'import tifem\n\ndef choose(app_id):\n    if app_id == "tifem":\n        return True\n    return False\n',
        encoding="utf8",
    )

    failures = capability_boundary_violations(tmp_path)
    assert any("imports tifem" in failure for failure in failures)
    assert any("app-id branch on tifem" in failure for failure in failures)


def test_legacy_gui_check_requires_complete_absence(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    gui = tmp_path / "gui"
    gui.mkdir()
    (gui / "README.md").write_text("frozen\n", encoding="utf8")
    subprocess.run(["git", "add", "gui/README.md"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "freeze"], cwd=tmp_path, check=True)
    assert legacy_gui_violations(tmp_path) == ["retired gui/ path is still tracked: gui/README.md"]
    subprocess.run(["git", "rm", "-q", "gui/README.md"], cwd=tmp_path, check=True)
    assert legacy_gui_violations(tmp_path) == []


def test_checkout_ref_guard_rejects_a_valid_but_different_ref(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    (tmp_path / "tracked.txt").write_text("first\n", encoding="utf8")
    old_ref = _commit(tmp_path, "first")
    (tmp_path / "tracked.txt").write_text("second\n", encoding="utf8")
    _commit(tmp_path, "second")

    failures = checkout_ref_violations(tmp_path, old_ref, "fixture")

    assert len(failures) == 1
    assert "does not match declared ref" in failures[0]


@pytest.mark.parametrize(
    "origin",
    [
        "https://github.com/example/wrong.git",
        "https://example.invalid/NumerixWeave/NumerixWeave.git",
    ],
)
def test_checkout_provenance_guard_rejects_wrong_repository(tmp_path: Path, origin: str) -> None:
    _init_repo(tmp_path)
    subprocess.run(
        ["git", "remote", "add", "origin", origin],
        cwd=tmp_path,
        check=True,
    )

    failures = checkout_repository_violations(tmp_path, "NumerixWeave/NumerixWeave", "fixture")

    assert failures == [f"fixture origin {origin!r} does not identify NumerixWeave/NumerixWeave"]


def test_checkout_input_guard_rejects_untracked_and_dirty_inputs(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    tracked = tmp_path / "protocol.json"
    tracked.write_text("clean\n", encoding="utf8")
    _commit(tmp_path, "protocol")

    assert checkout_input_violations(tmp_path, Path("missing.json"), "fixture") == [
        "fixture input is not tracked at the declared commit: missing.json"
    ]

    tracked.write_text("dirty\n", encoding="utf8")
    assert checkout_input_violations(tmp_path, Path("protocol.json"), "fixture") == [
        "fixture input differs from the declared commit: protocol.json"
    ]


def test_protocol_artifact_guard_fails_closed_for_missing_and_malformed_authority(
    tmp_path: Path,
) -> None:
    backend = tmp_path / "backend"
    studio = tmp_path / "studio"
    (studio / STUDIO_OPENAPI.parent).mkdir(parents=True)
    (studio / STUDIO_OPENAPI).write_bytes(_openapi())

    missing = protocol_artifact_violations(backend, studio)
    assert any("authoritative OpenAPI artifact is unavailable" in failure for failure in missing)

    authority = backend / AUTHORITATIVE_OPENAPI
    authority.parent.mkdir(parents=True)
    authority.write_text("not-json\n", encoding="utf8")
    malformed = protocol_artifact_violations(backend, studio)
    assert any("authoritative OpenAPI artifact is malformed" in failure for failure in malformed)

    authority.write_bytes(_openapi())
    (studio / STUDIO_OPENAPI).unlink()
    missing_studio = protocol_artifact_violations(backend, studio)
    assert any(
        "Studio vendored OpenAPI artifact is unavailable" in failure for failure in missing_studio
    )


def test_protocol_artifact_guard_rejects_byte_drift(tmp_path: Path) -> None:
    backend = tmp_path / "backend"
    studio = tmp_path / "studio"
    authority = backend / AUTHORITATIVE_OPENAPI
    vendored = studio / STUDIO_OPENAPI
    authority.parent.mkdir(parents=True)
    vendored.parent.mkdir(parents=True)
    authority.write_bytes(_openapi("authoritative"))
    vendored.write_bytes(_openapi("drifted"))

    failures = protocol_artifact_violations(backend, studio)

    assert failures == [
        "Studio protocol/openapi-v1.json differs byte-for-byte from NumerixWeave's "
        "authoritative libs/nw-capabilities/src/nw_capabilities/openapi-v1.json"
    ]


def test_protocol_sync_caller_fails_for_missing_command_or_implementation(tmp_path: Path) -> None:
    backend = tmp_path / "backend"
    studio = tmp_path / "studio"
    studio.mkdir()

    assert "manifest is missing" in studio_protocol_sync_violations(backend, studio)[0]

    (studio / "package.json").write_text('{"scripts":{}}\n', encoding="utf8")
    assert (
        "does not define check:protocol-sync" in studio_protocol_sync_violations(backend, studio)[0]
    )

    (studio / "package.json").write_text(
        '{"scripts":{"check:protocol-sync":"node scripts/check_protocol_sync.mjs"}}\n',
        encoding="utf8",
    )
    assert "implementation is missing" in studio_protocol_sync_violations(backend, studio)[0]


def test_protocol_sync_caller_propagates_subprocess_failure(tmp_path: Path, monkeypatch) -> None:
    backend = tmp_path / "backend"
    studio = tmp_path / "studio"
    (studio / "scripts").mkdir(parents=True)
    (studio / "scripts/check_protocol_sync.mjs").write_text("// fixture\n", encoding="utf8")
    (studio / "package.json").write_text(
        '{"scripts":{"check:protocol-sync":"node scripts/check_protocol_sync.mjs"}}\n',
        encoding="utf8",
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=7, stdout="", stderr="drifted"),
    )

    failures = studio_protocol_sync_violations(backend, studio)

    assert failures == ["Studio check:protocol-sync failed: drifted"]
