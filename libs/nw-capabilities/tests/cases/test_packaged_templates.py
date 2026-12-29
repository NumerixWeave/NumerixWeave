"""Capability templates from built wheels work outside a checkout."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
PACKAGES = ("nw-capabilities", "nw-tifem", "nw-tifft", "nw-tipf")


def _uv() -> str:
    found = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    assert Path(found).is_file(), "wheel verification requires uv"
    return found


def _run(
    command: list[str], *, cwd: Path, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=cwd, env=env, check=False, capture_output=True, text=True)


@pytest.mark.integration
def test_wheels_list_and_create_templates_outside_a_checkout(tmp_path: Path) -> None:
    uv = _uv()
    wheel_dir = tmp_path / "wheels"
    target = tmp_path / "installed"
    work = tmp_path / "work"
    work.mkdir()
    env = os.environ.copy()
    env["UV_CACHE_DIR"] = str(tmp_path / "uv-cache")

    for package in PACKAGES:
        built = _run(
            [uv, "build", "--wheel", "--package", package, "--out-dir", str(wheel_dir)],
            cwd=REPO_ROOT,
            env=env,
        )
        assert built.returncode == 0, built.stderr or built.stdout

    wheels = list(wheel_dir.glob("*.whl"))
    assert len(wheels) == len(PACKAGES), wheels
    tifem_wheel = next(wheel_dir.glob("nw_tifem-*.whl"))
    with __import__("zipfile").ZipFile(tifem_wheel) as archive:
        names = archive.namelist()
    assert any(name.endswith("demo_templates/00_elastic_smoke/config.yaml") for name in names)

    install = _run(
        [
            uv,
            "pip",
            "install",
            "--python",
            sys.executable,
            "--target",
            str(target),
            "--no-deps",
            *[str(wheel) for wheel in wheels],
        ],
        cwd=tmp_path,
        env=env,
    )
    assert install.returncode == 0, install.stderr or install.stdout

    script = textwrap.dedent(
        """
        from pathlib import Path
        from nw_capabilities.cases import CaseEditor, CaseFolders
        from nw_capabilities.cases.folders import source_checkout
        from tifem.capabilities.provider import TifemCapabilityProvider
        from tifft.capabilities.provider import TifftCapabilityProvider
        from tipf.capabilities.provider import TipfCapabilityProvider

        assert source_checkout() is None
        for provider in (
            TifemCapabilityProvider(), TifftCapabilityProvider(), TipfCapabilityProvider()
        ):
            for call in ("manifest", "schemas", "catalogs", "authoring_profile", "workflows"):
                assert getattr(provider, call)(), (provider, call)
        tifem = TifemCapabilityProvider().templates()
        tifft = TifftCapabilityProvider().templates()
        tipf = TipfCapabilityProvider().templates()
        assert tifem, "tifem templates missing from the wheel"
        assert tifft, "tifft templates missing from the wheel"
        assert tipf, "tipf templates missing from the wheel"

        cases = Path("cases")
        cases.mkdir()
        folders = CaseFolders(Path("case-folders.txt"), checkout=None)
        Path("case-folders.txt").write_text(str(cases.resolve()) + "\\n")
        editor = CaseEditor(cases, folders=folders)
        listed = editor.app_describe("tipf", "templates")
        assert listed["items"], listed
        created = editor.case_new(
            "tipf",
            "tipf.demo.examples-pf-demos-05-binary-allen-cahn-mixed-bc-3d-config",
            "from-wheel.yaml",
        )
        assert Path(created["file"]).is_file()
        checked = editor.case_check("from-wheel.yaml", "tipf")
        assert "study_not_listed" not in {item["code"] for item in checked["findings"]}
        print("ok", len(tifem), len(tifft), len(tipf), created["ready"])
        """
    )
    run_env = os.environ.copy()
    run_env["PYTHONPATH"] = os.pathsep.join((str(target), run_env.get("PYTHONPATH", "")))
    run_env["XDG_CONFIG_HOME"] = str(work / "config")
    completed = _run([sys.executable, "-c", script], cwd=work, env=run_env)
    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert completed.stdout.strip().startswith("ok")
