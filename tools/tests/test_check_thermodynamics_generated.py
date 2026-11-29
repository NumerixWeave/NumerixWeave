"""tools/check_thermodynamics_generated.py: drift exit codes against the committed generated/ tree.

Drift is simulated by patching the regenerator's in-memory output or its
directory constants, so the committed files are never touched.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_thermodynamics_generated as checker
import regenerate_thermodynamics as regen


def test_cli_exits_zero_on_the_committed_tree() -> None:
    result = subprocess.run(
        [sys.executable, str(TOOLS_DIR / "check_thermodynamics_generated.py")],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_generator_output_drift_is_exit_one(monkeypatch: pytest.MonkeyPatch) -> None:
    real_files = regen.run_generators()
    assert real_files

    mutated = []
    for f in real_files:
        new_content = f.content.replace("class chem_class:", "class chem_class:  # MUTATED")
        assert new_content != f.content
        mutated.append(
            regen.GeneratedFile(
                path=f.path,
                generator=f.generator,
                generator_args=f.generator_args,
                sympy_version=f.sympy_version,
                sha256=regen._hash_content(new_content),
                generated_at=f.generated_at,
                content=new_content,
            )
        )

    monkeypatch.setattr(checker.regen, "run_generators", lambda: mutated)
    code, messages = checker.check()
    assert code == 1
    assert any("MUTATED" in line or "chem_class" in line for line in messages), messages


def test_missing_manifest_is_exit_two(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A missing manifest is an infrastructure error, not drift."""
    monkeypatch.setattr(checker.regen, "GENERATED_DIR", tmp_path)
    monkeypatch.setattr(checker.regen, "MANIFEST_PATH", tmp_path / "_MANIFEST.json")
    code, messages = checker.check()
    assert code == 2, messages
    joined = "\n".join(messages)
    assert "_MANIFEST.json" in joined and "not found" in joined


def test_missing_committed_source_is_exit_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    files = checker.regen.run_generators()
    manifest_path = tmp_path / "_MANIFEST.json"
    manifest_path.write_text(json.dumps(checker.regen.build_manifest(files)) + "\n")
    monkeypatch.setattr(checker.regen, "GENERATED_DIR", tmp_path)
    monkeypatch.setattr(checker.regen, "MANIFEST_PATH", manifest_path)

    code, messages = checker.check()
    assert code == 1, messages
    assert any("missing" in m for m in messages)


def test_sympy_version_drift_alone_passes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """``sympy_version`` and ``generated_at`` are masked; the per-file sha256 decides."""
    files = checker.regen.run_generators()
    manifest = checker.regen.build_manifest(files)
    manifest["generated_files"][0]["sympy_version"] = "1.14.0-fake"
    for f in files:
        (tmp_path / f.path).write_text(f.content)
    manifest_path = tmp_path / "_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest) + "\n")
    monkeypatch.setattr(checker.regen, "GENERATED_DIR", tmp_path)
    monkeypatch.setattr(checker.regen, "MANIFEST_PATH", manifest_path)

    code, messages = checker.check()
    assert code == 0, messages


def test_unregistered_generator_is_warned_and_skipped(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    (tmp_path / "__init__.py").write_text("")
    (tmp_path / "dilute.py").write_text("def generate(**kw): return {}\n")
    (tmp_path / "wbm.py").write_text("def generate(**kw): return {}\n")

    registered = regen._discover_generators(tmp_path)

    assert [p.stem for p in registered] == ["dilute"]
    err = capsys.readouterr().err
    assert "wbm.py" in err
    assert "not registered" in err.lower()


def test_regeneration_does_not_load_taichi() -> None:
    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(TOOLS_DIR)!r})\n"
        "import regenerate_thermodynamics as regen\n"
        "regen.run_generators()\n"
        "assert 'taichi' not in sys.modules\n"
    )
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_generated_module_imports() -> None:
    mod = importlib.import_module(
        "ticonstit.Microstructure.thermodynamics.generated.dilute_3phase_1species"
    )
    assert isinstance(mod.chem_class, type)
