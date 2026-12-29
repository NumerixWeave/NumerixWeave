"""Tests for tools/gen_all_meshes.py and the examples/meshes.json manifest."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

TOOLS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import gen_all_meshes as gam

DEMO21_SCRIPT = "examples/fem/demos/21_expanding_shell_coupled/gen_mesh.py"

# A generator script for the fake repositories: writes its first argument, and appends
# one line to calls.log next to it so a test can count the runs.
FAKE_SCRIPT = """\
import sys
from pathlib import Path
out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("mesh " + out.name + "\\n")
with open(Path(__file__).with_name("calls.log"), "a") as fh:
    fh.write(out.name + "\\n")
"""


def _entry(name: str, path: str, **overrides) -> dict:
    raw = {
        "name": name,
        "path": path,
        "generate": True,
        "size_class": "small",
        "needs_gmsh": False,
        "generator": {"kind": "script", "script": "gen.py", "args": ["{out}"]},
    }
    raw.update(overrides)
    return raw


@pytest.fixture
def fake_repo(tmp_path: Path) -> Path:
    (tmp_path / "gen.py").write_text(FAKE_SCRIPT)
    return tmp_path


def _write_manifest(repo: Path, entries: list[dict]) -> Path:
    path = repo / "meshes.json"
    path.write_text(json.dumps({"schema_version": 1, "meshes": entries}))
    return path


def _require_git_checkout() -> None:
    """Skip when the tree has no git metadata, e.g. a copy synced without ``.git``."""
    proc = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or proc.stdout.strip() != "true":
        pytest.skip("not a git checkout: tracked and ignored files cannot be queried")


def _calls(repo: Path) -> list[str]:
    log = repo / "calls.log"
    return log.read_text().split() if log.exists() else []


# ---------------------------------------------------------------------------
# The repository manifest
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def manifest() -> list[gam.MeshEntry]:
    return gam.load_manifest()


def test_repository_manifest_references_existing_generators(manifest):
    assert manifest, "examples/meshes.json lists no meshes"
    for e in manifest:
        assert e.path.startswith("examples/"), e.name
        gen = e.generator
        for key in ("script", "module", "config"):
            if key in gen:
                assert (REPO_ROOT / gen[key]).is_file(), (e.name, gen[key])
        if gen["kind"] == "fem_geometry":
            assert e.needs_gmsh, e.name
        if gen["kind"] in ("refine", "script"):
            assert not e.needs_gmsh, e.name


def test_run_py_entries_name_the_mesh_their_config_reads(manifest):
    for e in manifest:
        if e.generator["kind"] != "run_py":
            continue
        config = REPO_ROOT / e.generator["config"]
        rel = yaml.safe_load(config.read_text(encoding="utf-8"))["mesh"]["file"]
        assert (config.parent / rel).resolve() == e.target().resolve(), e.name


def test_generated_meshes_are_ignored_by_git(manifest):
    _require_git_checkout()
    paths = [e.path for e in manifest]
    proc = subprocess.run(
        ["git", "check-ignore", "--no-index", *paths],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    ignored = set(proc.stdout.split())
    assert sorted(set(paths) - ignored) == []


def test_every_demo_config_mesh_is_committed_or_in_the_manifest(manifest):
    """A FEM demo config either reads a tracked mesh or one the manifest can build."""
    _require_git_checkout()
    tracked = set(
        subprocess.run(
            ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True
        ).stdout.split()
    )
    listed = {e.target().resolve() for e in manifest}
    missing = []
    for cfg in sorted((REPO_ROOT / "examples" / "fem" / "demos").rglob("*.yaml")):
        try:
            raw = yaml.safe_load(cfg.read_text(encoding="utf-8"))
        except yaml.YAMLError:
            continue
        mesh = raw.get("mesh") if isinstance(raw, dict) else None
        rel = mesh.get("file") if isinstance(mesh, dict) else None
        if not rel or Path(rel).is_absolute():
            continue
        target = (cfg.parent / rel).resolve()
        if target in listed:
            continue
        try:
            repo_rel = target.relative_to(REPO_ROOT.resolve()).as_posix()
        except ValueError:
            repo_rel = str(target)
        if repo_rel not in tracked:
            missing.append(f"{cfg.relative_to(REPO_ROOT)} -> {rel}")
    # Their run.py writes these meshes on every run, so they are no manifest entries.
    built_by_run = ("27_composite_boxel", "31_chaboche_cyclic_cube")
    assert [m for m in missing if not any(demo in m for demo in built_by_run)] == []


def test_only_the_meshes_with_an_unstructured_cross_section_depend_on_the_processor(manifest):
    unstructured = {"plate_hole_quarter", "round_bar_quarter"}
    for e in manifest:
        assert e.processor_dependent == (e.generator.get("geometry") in unstructured), e.name


def test_default_selection_holds_no_large_mesh(manifest):
    assert all(e.size_class != "large" for e in gam.select(manifest))


# ---------------------------------------------------------------------------
# Parsing and selection
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ([_entry("a", "a.inp"), _entry("a", "b.inp")], "duplicate name"),
        ([_entry("a", "a.inp"), _entry("b", "a.inp")], "duplicate path"),
        ([_entry("a", "/abs/a.inp")], "repository-relative"),
        ([_entry("a", "a.inp", size_class="huge")], "size_class"),
        ([_entry("a", "a.inp", generator={"kind": "magic"})], "generator.kind"),
        ([_entry("a", "a.inp", generator={"kind": "script", "args": []})], "needs 'script'"),
        ([_entry("a", "a.inp", generator={"kind": "refine", "source": "nope"})], "unknown"),
        ([{"name": "a", "path": "a.inp"}], "has no 'generate'"),
        ([_entry("a", "a.inp", processor_dependent="yes")], "must be true or false"),
        ([_entry("a", "a.inp", processor_dependent=True)], "needs the reference 'sha256'"),
    ],
)
def test_malformed_manifests_are_rejected(entries, message):
    with pytest.raises(gam.ManifestError, match=message):
        gam.parse_manifest({"meshes": entries})


def test_selection_follows_flags_all_and_only():
    entries = gam.parse_manifest(
        {
            "meshes": [
                _entry("a", "a.inp", generate=True),
                _entry("b", "b.inp", generate=False),
                _entry("c", "c.inp", generate=True),
            ]
        }
    )
    assert [e.name for e in gam.select(entries)] == ["a", "c"]
    assert [e.name for e in gam.select(entries, all_entries=True)] == ["a", "b", "c"]
    assert [e.name for e in gam.select(entries, only=["c", "b"])] == ["b", "c"]
    with pytest.raises(gam.ManifestError, match="unknown mesh name"):
        gam.select(entries, only=["zzz"])


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def test_existing_meshes_are_skipped_unless_forced(fake_repo):
    manifest = _write_manifest(fake_repo, [_entry("a", "m/a.inp"), _entry("b", "m/b.inp")])
    argv = ["--manifest", str(manifest), "--repo-root", str(fake_repo)]
    assert gam.main(argv) == 0
    assert _calls(fake_repo) == ["a.inp", "b.inp"]
    assert gam.main(argv) == 0
    assert _calls(fake_repo) == ["a.inp", "b.inp"]  # both present: nothing runs
    assert gam.main([*argv, "--force", "--only", "b"]) == 0
    assert _calls(fake_repo) == ["a.inp", "b.inp", "b.inp"]


def test_a_missing_required_entry_is_built_first(fake_repo):
    entries = [
        _entry("base", "m/base.inp", generate=False),
        _entry(
            "derived",
            "m/derived.inp",
            generator={
                "kind": "script",
                "script": "gen.py",
                "args": ["{out}"],
                "requires": ["base"],
            },
        ),
    ]
    manifest = _write_manifest(fake_repo, entries)
    assert gam.main(["--manifest", str(manifest), "--repo-root", str(fake_repo)]) == 0
    assert _calls(fake_repo) == ["base.inp", "derived.inp"]


def test_missing_gmsh_stops_before_writing_anything(fake_repo, monkeypatch, capsys):
    entries = [_entry("plain", "m/plain.inp"), _entry("needs", "m/needs.inp", needs_gmsh=True)]
    manifest = _write_manifest(fake_repo, entries)
    monkeypatch.setattr(gam, "gmsh_available", lambda: False)
    assert gam.main(["--manifest", str(manifest), "--repo-root", str(fake_repo)]) == 2
    err = capsys.readouterr().err
    assert "gmsh is not installed" in err and "needs" in err and "--extra mesh" in err
    assert _calls(fake_repo) == []
    # Without the gmsh entry the rest still builds.
    assert (
        gam.main(["--manifest", str(manifest), "--repo-root", str(fake_repo), "--only", "plain"])
        == 0
    )


def _need_gmsh() -> None:
    """Skip without gmsh, or fail when NW_REQUIRE_GMSH=1 demands it."""
    if gam.gmsh_available():
        return
    if gam.gmsh_required():
        pytest.fail(
            f"{gam.REQUIRE_GMSH_ENV}=1 but gmsh cannot be imported; sync the workspace "
            "with its dev group (uv sync --all-packages).",
            pytrace=False,
        )
    pytest.skip(
        f"gmsh missing (environment without the workspace dev group); set "
        f"{gam.REQUIRE_GMSH_ENV}=1 to make this a failure"
    )


def test_gmsh_imports_when_the_gate_requires_it():
    """With NW_REQUIRE_GMSH=1 a missing gmsh fails here instead of skipping the mesh tests."""
    _need_gmsh()


@pytest.mark.parametrize(("value", "required"), [("1", True), ("0", False), ("", False)])
def test_gmsh_required_reads_the_environment(monkeypatch, value, required):
    monkeypatch.setenv(gam.REQUIRE_GMSH_ENV, value)
    assert gam.gmsh_required() is required


@pytest.mark.parametrize(
    ("machine", "flag"),
    [
        ("arm64", {"processor_dependent": True}),
        ("aarch64", {"processor_dependent": True}),
        ("arm64", {}),
        ("x86_64", {}),
        ("x86_64", {"processor_dependent": False}),
    ],
)
def test_a_digest_mismatch_fails_and_keeps_the_file(fake_repo, monkeypatch, capsys, machine, flag):
    monkeypatch.setattr(gam.platform, "machine", lambda: machine)
    manifest = _write_manifest(fake_repo, [_entry("a", "m/a.inp", sha256="0" * 64, **flag)])
    assert gam.main(["--manifest", str(manifest), "--repo-root", str(fake_repo)]) == 1
    assert (fake_repo / "m/a.inp").is_file()
    out = capsys.readouterr().out
    assert "sha256 differs" in out and "Note:" not in out
    (fake_repo / "m/a.inp").unlink()
    with pytest.raises(RuntimeError, match="differs from"):
        gam.ensure(["a"], manifest=manifest, repo_root=fake_repo)


def test_a_processor_dependent_mesh_may_differ_from_the_reference_on_x86(
    fake_repo, monkeypatch, capsys
):
    monkeypatch.setattr(gam.platform, "machine", lambda: "x86_64")
    entry = _entry("a", "m/a.inp", sha256="0" * 64, processor_dependent=True)
    manifest = _write_manifest(fake_repo, [entry])
    assert gam.main(["--manifest", str(manifest), "--repo-root", str(fake_repo)]) == 0
    assert (fake_repo / "m/a.inp").is_file()
    out = capsys.readouterr().out
    assert "not the reference mesh" in out and "README" in out
    assert "1 generated, 0 already present, 0 failed" in out
    # The demos and the tests that read the mesh build it this way.
    (fake_repo / "m/a.inp").unlink()
    (result,) = gam.ensure(["a"], manifest=manifest, repo_root=fake_repo)
    assert result.status == "generated"


def test_a_processor_dependent_mesh_equal_to_the_reference_gets_no_note(
    fake_repo, monkeypatch, capsys
):
    monkeypatch.setattr(gam.platform, "machine", lambda: "x86_64")
    reference = hashlib.sha256(b"mesh a.inp\n").hexdigest()
    entry = _entry("a", "m/a.inp", sha256=reference, processor_dependent=True)
    manifest = _write_manifest(fake_repo, [entry])
    assert gam.main(["--manifest", str(manifest), "--repo-root", str(fake_repo)]) == 0
    out = capsys.readouterr().out
    assert "sha256 matches" in out and "Note:" not in out


def test_list_prints_every_entry(fake_repo, capsys):
    manifest = _write_manifest(fake_repo, [_entry("a", "m/a.inp"), _entry("b", "m/b.inp")])
    assert gam.main(["--manifest", str(manifest), "--repo-root", str(fake_repo), "--list"]) == 0
    out = capsys.readouterr().out
    assert "a " in out and "m/b.inp" in out and "missing" in out
    assert _calls(fake_repo) == []


def test_real_generation_reproduces_the_demo21_mesh_and_its_refinement(tmp_path, manifest):
    """The demo 21 generator rebuilds its mesh bit for bit; refine_hex_inp then refines it."""
    (tmp_path / DEMO21_SCRIPT).parent.mkdir(parents=True)
    shutil.copy(REPO_ROOT / DEMO21_SCRIPT, tmp_path / DEMO21_SCRIPT)
    (tmp_path / "tools").mkdir()
    shutil.copy(TOOLS_DIR / "refine_hex_inp.py", tmp_path / "tools" / "refine_hex_inp.py")

    (demo21,) = [e for e in manifest if e.name == "fem21_ss304l_ci_coarse"]
    raw = {
        "name": demo21.name,
        "path": demo21.path,
        "generate": True,
        "size_class": demo21.size_class,
        "needs_gmsh": False,
        "generator": demo21.generator,
        "sha256": demo21.sha256,
    }
    refined = _entry(
        "refined",
        "examples/fem/demos/21_expanding_shell_coupled/meshes/refined.inp",
        generator={"kind": "refine", "source": demo21.name},
    )
    path = _write_manifest(tmp_path, [raw, refined])
    results = gam.ensure(["refined"], manifest=path, repo_root=tmp_path)
    assert [(r.entry.name, r.status) for r in results] == [
        (demo21.name, "generated"),
        ("refined", "generated"),
    ]
    assert gam.sha256_of(tmp_path / demo21.path) == demo21.sha256

    import meshio

    coarse = meshio.read(tmp_path / demo21.path)
    fine = meshio.read(tmp_path / refined["path"])
    assert len(fine.cells_dict["hexahedron"]) == 8 * len(coarse.cells_dict["hexahedron"])


def test_real_gmsh_generation_of_the_demo_block(tmp_path, manifest):
    _need_gmsh()
    (block,) = [e for e in manifest if e.name == "fem00_block"]
    (tmp_path / "tools").mkdir()
    shutil.copy(TOOLS_DIR / "gen_fem_meshes.py", tmp_path / "tools" / "gen_fem_meshes.py")
    raw = {
        "name": block.name,
        "path": "block.inp",
        "generate": True,
        "size_class": block.size_class,
        "needs_gmsh": True,
        "generator": block.generator,
        "sha256": block.sha256,
    }
    path = _write_manifest(tmp_path, [raw])
    (result,) = gam.ensure([block.name], manifest=path, repo_root=tmp_path)
    assert result.status == "generated"
    assert gam.sha256_of(tmp_path / "block.inp") == block.sha256


def test_ensure_for_config_builds_a_listed_missing_mesh_through_a_symlinked_directory(fake_repo):
    """A config whose meshes directory links to another demo's resolves to that entry."""
    manifest = _write_manifest(fake_repo, [_entry("a", "demos/13/meshes/a.inp")])
    (fake_repo / "demos/13/meshes").mkdir(parents=True)
    (fake_repo / "demos/16").mkdir(parents=True)
    (fake_repo / "demos/16/meshes").symlink_to("../13/meshes")
    config = fake_repo / "demos/16/config.yaml"
    config.write_text("mesh:\n  file: meshes/a.inp\n")
    path = gam.ensure_for_config(
        config, manifest=manifest, repo_root=fake_repo, log=lambda _m: None
    )
    assert path == fake_repo / "demos/16/meshes/a.inp" and path.is_file()
    assert _calls(fake_repo) == ["a.inp"]

    # A mesh the manifest does not list is left for the loader to report.
    config.write_text("mesh:\n  file: meshes/unlisted.inp\n")
    assert not gam.ensure_path(
        fake_repo / "demos/16/meshes/unlisted.inp", manifest=manifest, repo_root=fake_repo
    )
    assert _calls(fake_repo) == ["a.inp"]
