"""Unit tests for tools/check_file_sizes.py (the large-file guard)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS_DIR))

import check_file_sizes as cfs

LIMIT_MIB = 1 / 1024  # 1 KiB keeps the fixtures tiny


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "small.txt").write_text("x" * 100)
    _git(tmp_path, "add", "small.txt")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def _run(repo: Path, *mode: str) -> int:
    return cfs.main([*mode, "--limit-mib", str(LIMIT_MIB), "--repo", str(repo)])


def test_small_staged_file_passes(repo: Path) -> None:
    (repo / "b.txt").write_text("y" * 200)
    _git(repo, "add", "b.txt")
    assert _run(repo, "--staged") == 0


def test_large_staged_file_is_refused(repo: Path, capsys) -> None:
    (repo / "big.json").write_text("z" * 4096)
    _git(repo, "add", "big.json")
    assert _run(repo, "--staged") == 1
    assert "big.json" in capsys.readouterr().err


def test_allowlist_in_the_index_admits_the_file(repo: Path) -> None:
    (repo / "big.json").write_text("z" * 4096)
    (repo / "tools").mkdir()
    (repo / cfs.ALLOWLIST).write_text("# reason\nbig.json  # kept on purpose\n")
    _git(repo, "add", "big.json", cfs.ALLOWLIST)
    assert _run(repo, "--staged") == 0


def test_unstaged_allowlist_edit_does_not_count_in_staged_mode(repo: Path) -> None:
    (repo / "big.json").write_text("z" * 4096)
    _git(repo, "add", "big.json")
    (repo / "tools").mkdir()
    (repo / cfs.ALLOWLIST).write_text("big.json\n")
    assert _run(repo, "--staged") == 1


def test_all_mode_checks_committed_files(repo: Path) -> None:
    (repo / "big.bin").write_bytes(b"\0" * 4096)
    _git(repo, "add", "big.bin")
    _git(repo, "commit", "-q", "-m", "big")
    assert _run(repo, "--staged") == 0  # nothing staged any more
    assert _run(repo, "--all") == 1


def test_staged_deletion_is_ignored(repo: Path) -> None:
    (repo / "big.bin").write_bytes(b"\0" * 4096)
    _git(repo, "add", "big.bin")
    _git(repo, "commit", "-q", "-m", "big")
    _git(repo, "rm", "-q", "big.bin")
    assert _run(repo, "--staged") == 0


def test_real_workspace_is_clean() -> None:
    root = TOOLS_DIR.parent
    inside = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
        check=False,
    )
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        pytest.skip("not a checkout")
    assert cfs.main(["--all", "--repo", str(root)]) == 0
