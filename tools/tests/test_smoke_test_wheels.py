"""tools/smoke_test_wheels.py: artifact checks, argument handling, exit codes.

The unit tests build small synthetic wheels and sdists and replace the
subprocess calls of the quickstart stage with fakes. The full build, offline
install, payload and quickstart run is ``test_build_install_and_run_from_wheels``:
marked ``e2e`` and ``slow`` and skipped unless ``NW_WHEEL_SMOKE=1``, because it
builds every member, installs about 65 packages from the uv cache and runs the
two README demos (several minutes).
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import smoke_test_wheels as stw

URLS = (
    "Project-URL: Homepage, https://github.com/NumerixWeave/NumerixWeave\n"
    "Project-URL: Documentation, https://numerixweave.github.io/NumerixWeave/\n"
)


def _metadata(name: str, version: str, requires: list[str], **overrides: str) -> str:
    fields = {
        "Requires-Python": stw.EXPECTED_REQUIRES_PYTHON,
        "License-Expression": "LGPL-3.0-only",
        "License-File": "LICENSE",
    }
    fields.update(overrides)
    lines = ["Metadata-Version: 2.4", f"Name: {name}", f"Version: {version}"]
    lines += [f"{key}: {value}" for key, value in fields.items() if value]
    lines += [f"Requires-Dist: {req}" for req in requires]
    return "\n".join(lines) + "\n" + URLS


def _wheel(
    dist: Path,
    name: str = "nw-tisolvers",
    version: str = "0.2.0",
    requires: list[str] | None = None,
    files: dict[str, bytes] | None = None,
    license_file: bool = True,
    **overrides: str,
) -> Path:
    module = name.replace("-", "_")
    info = f"{module}-{version}.dist-info"
    path = dist / f"{module}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{module.removeprefix('nw_')}/__init__.py", "")
        for member, data in (files or {}).items():
            archive.writestr(member, data)
        archive.writestr(f"{info}/METADATA", _metadata(name, version, requires or [], **overrides))
        if license_file:
            archive.writestr(f"{info}/licenses/LICENSE", "MIT")
    return path


def _sdist(dist: Path, name: str = "nw-tisolvers", version: str = "0.2.0") -> Path:
    root = f"{name.replace('-', '_')}-{version}"
    path = dist / f"{root}.tar.gz"
    members = {
        "PKG-INFO": _metadata(name, version, []),
        "pyproject.toml": "[project]\n",
        "LICENSE": "MIT",
        "src/tisolvers/__init__.py": "",
    }
    with tarfile.open(path, "w:gz") as archive:
        for member, text in members.items():
            data = text.encode()
            info = tarfile.TarInfo(f"{root}/{member}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return path


@pytest.fixture
def dist(tmp_path: Path) -> Path:
    out = tmp_path / "dist"
    out.mkdir()
    return out


def _problems(dist: Path) -> list[str]:
    return [p for report in stw.check_dist_dir(dist) for p in report.problems]


class TestArtifactChecks:
    def test_clean_wheel_and_sdist_pass(self, dist: Path) -> None:
        _wheel(dist, requires=["taichi>=1.7.3", "numpy"])
        _sdist(dist)
        reports = stw.check_dist_dir(dist)
        assert [(r.kind, r.name, r.version) for r in reports] == [
            ("wheel", "nw-tisolvers", "0.2.0"),
            ("sdist", "nw-tisolvers", "0.2.0"),
        ]
        assert _problems(dist) == []

    @pytest.mark.parametrize(
        ("member", "reason"),
        [
            ("tisolvers/tests/test_cg.py", "forbidden directory 'tests'"),
            ("tisolvers/__pycache__/cg.cpython-313.pyc", "forbidden directory '__pycache__'"),
            ("tisolvers/linear/test_fft.py", "test module"),
            ("tisolvers/conftest.py", "test module"),
            ("tisolvers/data/bar.msh", "forbidden file type '.msh'"),
            ("tisolvers/out/u.npz", "forbidden file type '.npz'"),
            ("tisolvers/Mesh_base.old", "forbidden file type '.old'"),
            ("tisolvers/logs/run.txt", "forbidden directory 'logs'"),
            ("dev/plan.md", "forbidden directory 'dev'"),
            ("tisolvers/capabilities/mesh.inp", "forbidden file type '.inp'"),
            ("tisolvers/capabilities/demo_templates/a/u.vtu", "forbidden file type '.vtu'"),
        ],
    )
    def test_forbidden_members(self, dist: Path, member: str, reason: str) -> None:
        _wheel(dist, files={member: b"x"})
        assert _problems(dist) == [f"{member}: {reason}"]

    def test_input_data_of_the_demo_templates_passes(self, dist: Path) -> None:
        folder = "tisolvers/capabilities/demo_templates/01_demo"
        _wheel(dist, files={f"{folder}/meshes/block.inp": b"x", f"{folder}/voxels.npz": b"x"})
        assert _problems(dist) == []

    def test_large_file(self, dist: Path) -> None:
        _wheel(dist, files={"tisolvers/blob.json": b"0" * (stw.MAX_FILE_BYTES + 1)})
        assert _problems(dist) == [
            f"tisolvers/blob.json: {stw.MAX_FILE_BYTES + 1} bytes (limit {stw.MAX_FILE_BYTES})"
        ]

    def test_missing_license_file(self, dist: Path) -> None:
        _wheel(dist, license_file=False)
        assert _problems(dist) == ["no nw_tisolvers-0.2.0.dist-info/licenses/LICENSE in the wheel"]

    @pytest.mark.parametrize(
        ("override", "fragment"),
        [
            ({"Requires-Python": ">=3.10"}, "Requires-Python is '>=3.10'"),
            ({"License-Expression": ""}, "License-Expression is None"),
            ({"License-File": ""}, "no License-File entry"),
        ],
    )
    def test_metadata_fields(self, dist: Path, override: dict[str, str], fragment: str) -> None:
        _wheel(dist, **override)
        problems = _problems(dist)
        assert len(problems) == 1 and fragment in problems[0], problems

    @pytest.mark.parametrize(
        ("requirement", "fragment"),
        [
            ("torch==2.6.0+cu124", "local version label"),
            ("torch @ https://download.pytorch.org/whl/torch.whl", "direct reference"),
            ("nw-ticonstit @ file:///work/libs/ticonstit", "direct reference"),
            ("nw-ticonstit>=0.16.2,<0.17", "which is not built"),
        ],
    )
    def test_requirements(self, dist: Path, requirement: str, fragment: str) -> None:
        _wheel(dist, requires=[requirement])
        problems = _problems(dist)
        assert any(fragment in p for p in problems), problems

    def test_first_party_requirement_satisfied_by_a_built_wheel(self, dist: Path) -> None:
        _wheel(dist, name="nw-tifem", version="0.6.2", requires=["nw-tisolvers>=0.2.0,<0.3"])
        _wheel(dist)
        assert _problems(dist) == []

    def test_taichi_fork_is_not_a_first_party_requirement(self, dist: Path) -> None:
        """numerixweave-engine needs nw-engine, which is released apart from this repository."""
        _wheel(dist, name="numerixweave-engine", version="0.2.0", requires=["nw-engine>=0.2,<0.3"])
        assert _problems(dist) == []

    def test_plain_torch_requirement_passes(self, dist: Path) -> None:
        _wheel(dist, requires=["torch>=2.6.0", "mlx>=0.18 ; sys_platform == 'darwin'"])
        assert _problems(dist) == []

    def test_project_url_outside_the_public_repository(self, dist: Path) -> None:
        text = _metadata("nw-tisolvers", "0.2.0", []).replace(
            "NumerixWeave/NumerixWeave", "example-user/NumerixWeave", 1
        )
        report = stw.ArtifactReport(path=dist / "x.whl", kind="wheel")
        stw.check_metadata(text, report)
        assert report.problems == [
            "project URL outside the public repository: "
            "'Homepage, https://github.com/example-user/NumerixWeave'"
        ]


class TestMainExitCodes:
    def test_missing_build_directory(self, tmp_path: Path) -> None:
        assert stw.main([str(tmp_path / "absent"), str(tmp_path / "venv")]) == 2

    def test_directory_without_wheels(self, dist: Path, tmp_path: Path) -> None:
        assert stw.main([str(dist), str(tmp_path / "venv")]) == 2

    def test_unknown_option_is_a_usage_error(self, dist: Path, tmp_path: Path) -> None:
        assert stw.main([str(dist), str(tmp_path / "venv"), "--bogus"]) == 2

    def test_check_only_passes_on_clean_artifacts(self, dist: Path, tmp_path: Path) -> None:
        _wheel(dist)
        assert stw.main([str(dist), str(tmp_path / "venv"), "--check-only"]) == 0
        assert not (tmp_path / "venv").exists()

    def test_artifact_problem_returns_one_before_any_install(
        self, dist: Path, tmp_path: Path
    ) -> None:
        _wheel(dist, files={"tisolvers/tests/test_x.py": b""})
        assert stw.main([str(dist), str(tmp_path / "venv")]) == 1
        assert not (tmp_path / "venv").exists()

    def test_existing_venv_is_refused(self, dist: Path, tmp_path: Path) -> None:
        _wheel(dist)
        (tmp_path / "venv").mkdir()
        assert stw.main([str(dist), str(tmp_path / "venv")]) == 2

    def test_missing_pinned_file_is_refused(
        self, dist: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _wheel(dist)
        monkeypatch.setattr(stw.shutil, "which", lambda _name: "/usr/bin/uv")
        args = [str(dist), str(tmp_path / "venv"), "--pinned", str(tmp_path / "none.txt")]
        assert stw.main(args) == 2
        assert not (tmp_path / "venv").exists()

    @pytest.mark.parametrize(("flag", "expect_demos"), [([], True), (["--skip-quickstart"], False)])
    def test_quickstart_runs_after_the_payload_unless_skipped(
        self,
        dist: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        flag: list[str],
        expect_demos: bool,
    ) -> None:
        _wheel(dist)
        calls: list[str] = []
        monkeypatch.setattr(stw.shutil, "which", lambda _name: "/usr/bin/uv")
        monkeypatch.setattr(stw, "install", lambda *_a: calls.append("install") or 0)
        monkeypatch.setattr(stw, "run_payload", lambda _v: calls.append("payload") or 0)
        monkeypatch.setattr(stw, "run_quickstart", lambda _v: calls.append("quickstart") or 1)
        status = stw.main([str(dist), str(tmp_path / "venv"), *flag])
        assert calls == ["install", "payload"] + (["quickstart"] if expect_demos else [])
        assert status == (1 if expect_demos else 0)

    def test_payload_failure_skips_the_quickstart(
        self, dist: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _wheel(dist)
        monkeypatch.setattr(stw.shutil, "which", lambda _name: "/usr/bin/uv")
        monkeypatch.setattr(stw, "install", lambda *_a: 0)
        monkeypatch.setattr(stw, "run_payload", lambda _v: 1)
        monkeypatch.setattr(stw, "run_quickstart", lambda _v: pytest.fail("demos ran"))
        assert stw.main([str(dist), str(tmp_path / "venv")]) == 1


class TestQuickstart:
    def test_demo_folders_and_support_files_exist(self) -> None:
        for demo in stw.QUICKSTART_DEMOS:
            assert (REPO_ROOT / demo.folder / "run.py").is_file(), demo.folder
            for rel in demo.support:
                assert (REPO_ROOT / rel).is_file(), rel

    def test_readme_quickstart_names_both_demos(self) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        quickstart = readme.split("## Quickstart", 1)[1].split("\n## ", 1)[0]
        for demo in stw.QUICKSTART_DEMOS:
            assert f"cd NumerixWeave/{demo.folder}\nTI_BACKEND=cpu python run.py" in quickstart
            results = demo.outputs[0].split("/")[:2]
            assert "/".join(results) + "/" in quickstart

    def test_demo_env_drops_source_paths_and_selects_cpu(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "TI_ARCH"):
            monkeypatch.setenv(name, "x")
        monkeypatch.setenv("TI_BACKEND", "cuda")
        env = stw.demo_env()
        assert not {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "TI_ARCH"} & set(env)
        assert env["TI_BACKEND"] == "cpu"

    def test_copy_demo_leaves_generated_files_out(self, tmp_path: Path) -> None:
        repo, dest = _fake_repo(tmp_path), tmp_path / "copy"
        (repo / "demo" / "results").mkdir()
        (repo / "demo" / "results" / "old.bin").write_text("x")
        (repo / "demo" / "meshes").mkdir()
        (repo / "demo" / "meshes" / "block.inp").write_text("x")
        cwd = stw.copy_demo(_DEMO, repo, dest)
        assert cwd == dest / "demo"
        copied = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
        assert copied == ["demo/run.py", "tools/helper.py"]

    @pytest.mark.parametrize(
        ("where", "problems"),
        [("venv/lib/site-packages", 0), ("src", 2)],
    )
    def test_check_imports_requires_the_venv(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str, problems: int
    ) -> None:
        venv = tmp_path / "venv"
        out = "\n".join(str(tmp_path / where / p / "__init__.py") for p in ("tifem", "tifft"))
        monkeypatch.setattr(stw, "_run", lambda *_a, **_k: _done(0, stdout=out + "\n"))
        assert len(stw.check_imports(venv / "bin/python", venv, tmp_path, {})) == problems

    def test_check_imports_reports_an_import_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(stw, "_run", lambda *_a, **_k: _done(1, stderr="No module named x"))
        [problem] = stw.check_imports(tmp_path / "python", tmp_path, tmp_path, {})
        assert "No module named x" in problem

    @pytest.mark.parametrize(
        ("behaviour", "status"),
        [("pass", 0), ("exit", 1), ("no-output", 1), ("timeout", 1), ("outside", 1)],
    )
    def test_run_quickstart(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        behaviour: str,
        status: int,
    ) -> None:
        repo, venv = _fake_repo(tmp_path), tmp_path / "venv"
        work = tmp_path / "work"
        monkeypatch.setattr(stw, "QUICKSTART_DEMOS", (_DEMO,))
        monkeypatch.setattr(stw.tempfile, "mkdtemp", lambda **_k: str(work.mkdir() or work))
        seen: list[tuple[list[str], Path]] = []

        def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            cwd = Path(str(kwargs["cwd"]))
            seen.append((cmd, cwd))
            assert "PYTHONPATH" not in kwargs["env"]  # type: ignore[operator]
            if cmd[1] == "-c":
                base = tmp_path / ("src" if behaviour == "outside" else "venv/lib")
                return _done(0, stdout=f"{base}/tifem/__init__.py\n{base}/tifft/__init__.py\n")
            if behaviour == "timeout":
                raise subprocess.TimeoutExpired(cmd, 1)
            if behaviour != "no-output":
                (cwd / "results").mkdir()
                (cwd / "results" / "manifest.json").write_text("{}")
            return _done(1 if behaviour == "exit" else 0)

        monkeypatch.setattr(stw, "_run", fake_run)
        assert stw.run_quickstart(venv, repo_root=repo, timeout=1) == status
        assert seen[0][1] == work / "demo"
        if behaviour != "outside":
            assert seen[1] == ([str(stw._venv_python(venv)), "run.py"], work / "demo")
        assert work.exists() == (status != 0)
        assert (repo / "demo" / "results").exists() is False


_DEMO = stw.QuickstartDemo(
    label="demo",
    folder="demo",
    support=("tools/helper.py",),
    outputs=("results/manifest.json",),
)


def _fake_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "demo").mkdir(parents=True)
    (repo / "demo" / "run.py").write_text("")
    (repo / "tools").mkdir()
    (repo / "tools" / "helper.py").write_text("")
    return repo


def _done(code: int, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], code, stdout=stdout, stderr=stderr)


@pytest.mark.integration
@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
def test_only_engine_bundle_requires_a_backend(tmp_path: Path) -> None:
    uv = str(shutil.which("uv"))
    builds = (
        ["bundles/numerixweave-engine"],  # outside the uv workspace: built by path
        ["--package", "nw-ticonstit"],
    )
    for target in builds:
        cmd = [uv, "build", *target, "--no-sources", "--wheel", "--out-dir", str(tmp_path)]
        subprocess.run(cmd, cwd=REPO_ROOT, check=True, capture_output=True)
    reports = {r.name: r for r in map(stw.inspect_wheel, tmp_path.glob("*.whl"))}
    assert sorted(reports) == ["numerixweave-engine", "nw-ticonstit"]

    def base(name: str) -> list[str]:
        """Names of the base (non-extra) requirements of a built wheel."""
        names = [stw._REQ_NAME.match(r) for r in reports[name].requires if "extra ==" not in r]
        return [stw.canonical(m.group(1)) for m in names if m]

    assert "nw-engine" in base("numerixweave-engine") and "taichi" not in base(
        "numerixweave-engine"
    )
    for requirement in reports["nw-ticonstit"].requires:
        assert stw.canonical(stw._REQ_NAME.match(requirement).group(1)) not in {
            "taichi",
            "nw-engine",
        }


@pytest.mark.e2e
@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("NW_WHEEL_SMOKE") != "1", reason="set NW_WHEEL_SMOKE=1")
def test_build_install_and_run_from_wheels(tmp_path: Path) -> None:
    uv = shutil.which("uv")
    assert uv is not None
    dist = tmp_path / "dist"
    build = [uv, "build", "--all-packages", "--offline", "--no-build-logs", "--out-dir", str(dist)]
    subprocess.run(build, cwd=REPO_ROOT, check=True)
    subprocess.run(
        [
            uv,
            "build",
            "bundles/numerixweave-engine",
            "--offline",
            "--no-sources",
            "--out-dir",
            str(dist),
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    pinned = tmp_path / "pinned.txt"
    lines: set[str] = set()
    for package, extra in (("nw-tifem", ["--extra", "mesh"]), ("nw-tifft", []), ("nw-tipf", [])):
        export = [uv, "export", "--frozen", "--offline", "--package", package]
        export += extra
        export += ["--no-dev", "--no-hashes", "--no-emit-workspace", "--no-header"]
        export += ["--no-annotate"]
        out = subprocess.run(export, cwd=REPO_ROOT, check=True, capture_output=True, text=True)
        lines.update(ln for ln in out.stdout.splitlines() if ln and not ln.startswith("#"))
    pinned.write_text("\n".join(sorted(lines)) + "\n")
    script = [sys.executable, str(TOOLS_DIR / "smoke_test_wheels.py"), str(dist)]
    script += [str(tmp_path / "venv"), "--pinned", str(pinned)]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    assert subprocess.run(script, cwd=tmp_path, env=env, check=False).returncode == 0


def test_expected_requires_python_matches_every_published_manifest():
    """The release check expects the Requires-Python the manifests declare.

    A narrowed Python range in the manifests without the same change here
    fails every tagged upload at the artifact check, after the tag exists.
    """
    import tomllib

    manifests = sorted(
        p
        for p in REPO_ROOT.glob("*/*/pyproject.toml")
        if p.parent.parent.name in {"libs", "apps", "bundles"}
    )
    assert manifests
    for path in manifests:
        project = tomllib.loads(path.read_text())["project"]
        assert project["requires-python"] == stw.EXPECTED_REQUIRES_PYTHON, path
