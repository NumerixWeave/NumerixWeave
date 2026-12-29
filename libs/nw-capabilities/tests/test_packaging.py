"""Distribution, CLI, and dependency-boundary checks for ``nw-capabilities``."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import tomllib

import nw_capabilities

MEMBER_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MEMBER_ROOT.parents[1]
MEMBER_PYPROJECT = MEMBER_ROOT / "pyproject.toml"
ROOT_PYPROJECT = REPO_ROOT / "pyproject.toml"
DEPENDENCY_CHECKER = REPO_ROOT / "tools" / "check_dependency_graph.py"
DIST_NAME = "nw-capabilities"
CLI_NAME = "numerixweave-capabilities"
SERVER_PACKAGES = ("fastapi", "uvicorn")
_REQUIREMENT = re.compile(r"^\s*([A-Za-z0-9._-]+)(?:\[([^]]+)])?")


def _load_toml(path: Path) -> dict:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _run(
    command: list[str], *, cwd: Path, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )


def _write_member(root: Path, tier: str, name: str, dependencies: list[str]) -> None:
    member = root / tier / name
    member.mkdir(parents=True)
    rendered_dependencies = ", ".join(json.dumps(item) for item in dependencies)
    (member / "pyproject.toml").write_text(
        "\n".join(
            (
                "[project]",
                f'name = "{name}"',
                'version = "0.0.0"',
                f"dependencies = [{rendered_dependencies}]",
                "",
            )
        ),
        encoding="utf-8",
    )


def test_workspace_registers_the_editable_distribution() -> None:
    workspace = _load_toml(ROOT_PYPROJECT)["tool"]["uv"]
    assert "libs/nw-capabilities" in workspace["workspace"]["members"]
    assert workspace["sources"][DIST_NAME] == {"workspace": True}
    assert MEMBER_ROOT / "src" in Path(nw_capabilities.__file__).resolve().parents


def test_base_and_server_dependency_metadata_are_isolated() -> None:
    project = _load_toml(MEMBER_PYPROJECT)["project"]
    base = " ".join(project["dependencies"]).lower()
    server = " ".join(project["optional-dependencies"]["server"]).lower()

    assert "pydantic" in base
    for dependency in SERVER_PACKAGES:
        assert dependency not in base
        assert dependency in server


def test_applications_do_not_request_the_server_extras() -> None:
    for pyproject in sorted((REPO_ROOT / "apps").glob("*/pyproject.toml")):
        project = _load_toml(pyproject)["project"]
        requirements = list(project.get("dependencies", ()))
        for extra in project.get("optional-dependencies", {}).values():
            requirements.extend(extra)
        for requirement in requirements:
            match = _REQUIREMENT.match(requirement)
            assert match is not None, requirement
            name = re.sub(r"[-_.]+", "-", match.group(1)).lower()
            extras = {
                extra.strip().lower()
                for extra in (match.group(2) or "").split(",")
                if extra.strip()
            }
            assert name != DIST_NAME or not extras & {"server", "mcp"}, pyproject


@pytest.mark.parametrize("forbidden_dependency", ["tifem", "numerixweave-fem"])
def test_dependency_checker_rejects_app_or_bundle_dependencies(
    tmp_path: Path, forbidden_dependency: str
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname = 'fixture-workspace'\nversion = '0'\n", encoding="utf-8"
    )
    _write_member(tmp_path, "libs", DIST_NAME, ["pydantic", forbidden_dependency])
    _write_member(tmp_path, "apps", "tifem", [])
    _write_member(tmp_path, "bundles", "numerixweave-fem", [])

    completed = _run(
        [sys.executable, str(DEPENDENCY_CHECKER), "--root", str(tmp_path), "--json"],
        cwd=REPO_ROOT,
    )

    assert completed.returncode == 1, completed.stderr or completed.stdout
    payload = json.loads(completed.stdout)
    violation = payload["violations"][0]
    assert violation["source"] == DIST_NAME
    assert violation["dep"] == forbidden_dependency
    assert violation["source_tier"] == "libs"


@pytest.mark.parametrize(
    "command",
    [
        [sys.executable, "-m", "nw_capabilities", "--help"],
        [str(Path(sys.executable).parent / CLI_NAME), "--help"],
    ],
)
def test_editable_cli_help(command: list[str]) -> None:
    completed = _run(command, cwd=REPO_ROOT)
    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert "serve" in completed.stdout
    assert CLI_NAME in completed.stdout


def test_cli_help_does_not_import_the_server_stack() -> None:
    script = (
        "import sys\n"
        "from nw_capabilities.cli import main\n"
        "try:\n"
        "    main(['--help'])\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0\n"
        f"loaded = [name for name in {(*SERVER_PACKAGES, 'mcp')!r} if name in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    completed = _run([sys.executable, "-c", script], cwd=REPO_ROOT)
    assert completed.returncode == 0, completed.stderr or completed.stdout


@pytest.mark.integration
def test_wheel_installs_with_both_cli_entry_paths(tmp_path: Path) -> None:
    uv = shutil.which("uv")
    assert uv is not None, "wheel verification requires the workspace's uv executable"

    uv_env = os.environ.copy()
    uv_env["UV_CACHE_DIR"] = str(tmp_path / "uv-cache")
    uv_env["UV_OFFLINE"] = "1"
    wheel_dir = tmp_path / "wheel"
    build = _run(
        [uv, "build", "--wheel", "--package", DIST_NAME, "--out-dir", str(wheel_dir)],
        cwd=REPO_ROOT,
        env=uv_env,
    )
    assert build.returncode == 0, build.stderr or build.stdout
    wheels = list(wheel_dir.glob("*.whl"))
    assert len(wheels) == 1, wheels

    with zipfile.ZipFile(wheels[0]) as archive:
        members = set(archive.namelist())
    assert "nw_capabilities/cli.py" in members
    assert "nw_capabilities/__main__.py" in members
    assert "nw_capabilities/supported_studies.json" in members

    target = tmp_path / "installed"
    install = _run(
        [uv, "pip", "install", "--target", str(target), "--no-deps", str(wheels[0])],
        cwd=tmp_path,
        env=uv_env,
    )
    assert install.returncode == 0, install.stderr or install.stdout

    env = os.environ.copy()
    env["PYTHONPATH"] = str(target)
    module_help = _run([sys.executable, "-m", "nw_capabilities", "--help"], cwd=tmp_path, env=env)
    assert module_help.returncode == 0, module_help.stderr or module_help.stdout

    console_script = target / "bin" / CLI_NAME
    assert console_script.is_file()
    console_help = _run([sys.executable, str(console_script), "--help"], cwd=tmp_path, env=env)
    assert console_help.returncode == 0, console_help.stderr or console_help.stdout

    imported_from = _run(
        [sys.executable, "-c", "import nw_capabilities; print(nw_capabilities.__file__)"],
        cwd=tmp_path,
        env=env,
    )
    assert imported_from.returncode == 0, imported_from.stderr or imported_from.stdout
    assert Path(imported_from.stdout.strip()).is_relative_to(target)
