#!/usr/bin/env python3
"""Generate the demo meshes listed in ``examples/meshes.json``.

The repository ships mesh generators, not mesh files. ``examples/meshes.json`` names
every demo mesh: where it goes, which existing generator writes it, how big it is and
a ``generate`` flag. This tool reads that manifest and builds the meshes.

    python tools/gen_all_meshes.py                 # every entry whose flag is true
    python tools/gen_all_meshes.py --all           # every entry, flags ignored
    python tools/gen_all_meshes.py --only fem00_block fem05_block_eighth
    python tools/gen_all_meshes.py --list          # names, flags, sizes, status
    python tools/gen_all_meshes.py --force         # rebuild files that already exist

To change the default selection, flip ``"generate"`` from ``false`` to ``true`` (or
back) in ``examples/meshes.json``. A mesh that already exists is skipped unless
``--force`` is given.

Generator kinds (the ``generator.kind`` field):

``fem_geometry``
    A gmsh geometry from ``tools/gen_fem_meshes.py``: ``geometry`` names the
    function, ``element_size_mm`` is its target edge length and ``counts`` are
    optional explicit edge node counts (keyword arguments of the function).
    ``gmsh_options`` (optional) maps gmsh option names to numbers set after the
    generator's own options. Needs gmsh (in the workspace ``dev`` group and the
    ``mesh`` extra of tifem).
``refine``
    Uniform 1->8 refinement of another entry (``source``) with
    ``tools/refine_hex_inp.py``.
``script``
    A demo's own generator script run as ``python <script> <args>``; ``{out}`` in
    ``args`` is replaced by the target path.
``run_py``
    The ``function`` in a demo's ``run.py`` that builds a missing mesh for a config,
    called as ``function(raw_config, config_dir)``, exactly as the demo does on its
    first run.

Any generator may list ``requires``: entries whose files it reads. A missing
required entry (and a missing refine ``source``) is built first.

An entry with a ``sha256`` is reproduced bit for bit by its generator on the
reference toolchain (gmsh 4.15.2, meshio 5.3.5, numpy 2.x). After generating such
an entry the tool compares the digest and reports a mismatch, because demo results
and regression tests are pinned on those exact meshes. A mismatch exits with 1;
the file is kept so it can be inspected.

``"processor_dependent": true`` (optional) marks a mesh with an unstructured,
recombined cross-section. gmsh builds it by floating-point decisions, so another
processor, even of the same platform, can give other nodes and elements. The
``sha256`` of such an entry is that of the reference mesh, built on arm64, from which
the results in the demo's README come. On arm64 a mismatch fails as above. On any
other processor the mesh counts as generated, and the tool prints a note.

Exit codes: 0 done, 1 a generator failed or a digest differs, 2 gmsh is needed but
not installed, or the arguments are wrong.

Tests that read a generated mesh skip when the mesh needs gmsh and gmsh is missing,
which happens only in an environment synced without the ``dev`` group. With
``NW_REQUIRE_GMSH=1`` in the environment they fail instead, so a release gate cannot
pass on skipped mesh tests.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "examples" / "meshes.json"
TOOLS_DIR = REPO_ROOT / "tools"

KINDS = ("fem_geometry", "refine", "script", "run_py")
SIZE_CLASSES = ("small", "medium", "large")

GMSH_MISSING = (
    "gmsh is not installed, and {names} need it. gmsh is in the workspace dev group "
    "(uv sync --all-packages) and the mesh extra of tifem (--extra mesh); or pip install "
    "gmsh. Then run this again."
)

# Set to 1 to turn a missing gmsh from a skip into a failure in the mesh tests.
REQUIRE_GMSH_ENV = "NW_REQUIRE_GMSH"

# ``platform.machine()`` where a ``processor_dependent`` mesh must be the reference mesh.
REFERENCE_MACHINES = ("arm64", "aarch64")


class ManifestError(ValueError):
    """The manifest is malformed: a missing field, an unknown kind or a bad reference."""


class GmshMissing(RuntimeError):
    """A selected mesh needs gmsh and gmsh cannot be imported."""


@dataclass(frozen=True)
class MeshEntry:
    """One manifest entry. ``path`` is repository-relative."""

    name: str
    path: str
    generate: bool
    size_class: str
    needs_gmsh: bool
    generator: dict[str, Any]
    sha256: str | None = None
    used_by: tuple[str, ...] = field(default_factory=tuple)
    description: str = ""
    processor_dependent: bool = False

    def target(self, repo_root: Path = REPO_ROOT) -> Path:
        return repo_root / self.path

    @property
    def digest_must_match(self) -> bool:
        """Whether a generated file with another digest than ``sha256`` is a failure here."""
        return not self.processor_dependent or platform.machine() in REFERENCE_MACHINES


@dataclass
class Result:
    """What happened to one entry: ``generated``, ``skipped`` or ``failed``."""

    entry: MeshEntry
    status: str
    detail: str = ""


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
def parse_manifest(data: dict[str, Any]) -> list[MeshEntry]:
    """Validate the decoded manifest and return its entries in file order."""
    if not isinstance(data, dict) or not isinstance(data.get("meshes"), list):
        raise ManifestError("manifest must be an object with a 'meshes' list")
    entries: list[MeshEntry] = []
    seen_names: set[str] = set()
    seen_paths: set[str] = set()
    for i, raw in enumerate(data["meshes"]):
        where = f"meshes[{i}]"
        if not isinstance(raw, dict):
            raise ManifestError(f"{where} is not an object")
        for key in ("name", "path", "generate", "size_class", "needs_gmsh", "generator"):
            if key not in raw:
                raise ManifestError(f"{where} has no {key!r}")
        name, path = raw["name"], raw["path"]
        if name in seen_names:
            raise ManifestError(f"{where}: duplicate name {name!r}")
        if path in seen_paths:
            raise ManifestError(f"{where}: duplicate path {path!r}")
        if Path(path).is_absolute() or ".." in Path(path).parts:
            raise ManifestError(f"{where}: path {path!r} must be repository-relative")
        if not isinstance(raw["generate"], bool) or not isinstance(raw["needs_gmsh"], bool):
            raise ManifestError(f"{where}: 'generate' and 'needs_gmsh' must be true or false")
        if raw["size_class"] not in SIZE_CLASSES:
            raise ManifestError(f"{where}: size_class must be one of {SIZE_CLASSES}")
        gen = raw["generator"]
        if not isinstance(gen, dict) or gen.get("kind") not in KINDS:
            raise ManifestError(f"{where}: generator.kind must be one of {KINDS}")
        _check_generator(where, gen)
        processor_dependent = raw.get("processor_dependent", False)
        if not isinstance(processor_dependent, bool):
            raise ManifestError(f"{where}: 'processor_dependent' must be true or false")
        if processor_dependent and raw.get("sha256") is None:
            raise ManifestError(f"{where}: 'processor_dependent' needs the reference 'sha256'")
        seen_names.add(name)
        seen_paths.add(path)
        entries.append(
            MeshEntry(
                name=name,
                path=path,
                generate=raw["generate"],
                size_class=raw["size_class"],
                needs_gmsh=raw["needs_gmsh"],
                generator=gen,
                sha256=raw.get("sha256"),
                used_by=tuple(raw.get("used_by", ())),
                description=raw.get("description", ""),
                processor_dependent=processor_dependent,
            )
        )
    by_name = {e.name: e for e in entries}
    for e in entries:
        for dep in dependencies(e):
            if dep not in by_name:
                raise ManifestError(f"{e.name}: required entry {dep!r} is unknown")
            if dependencies(by_name[dep]):
                raise ManifestError(f"{e.name}: required entry {dep!r} has requirements itself")
    return entries


def dependencies(entry: MeshEntry) -> list[str]:
    """Names of the entries whose files ``entry``'s generator reads."""
    deps = list(entry.generator.get("requires", ()))
    if entry.generator["kind"] == "refine":
        deps.insert(0, entry.generator["source"])
    return deps


def _check_generator(where: str, gen: dict[str, Any]) -> None:
    required = {
        "fem_geometry": ("geometry", "element_size_mm"),
        "refine": ("source",),
        "script": ("script", "args"),
        "run_py": ("module", "function", "config"),
    }[gen["kind"]]
    for key in required:
        if key not in gen:
            raise ManifestError(f"{where}: generator of kind {gen['kind']!r} needs {key!r}")


def load_manifest(path: Path = DEFAULT_MANIFEST) -> list[MeshEntry]:
    return parse_manifest(json.loads(Path(path).read_text(encoding="utf-8")))


def select(
    entries: list[MeshEntry], *, only: Iterable[str] | None = None, all_entries: bool = False
) -> list[MeshEntry]:
    """``only`` names (in manifest order) if given, else every entry with ``all_entries``,
    else the entries whose ``generate`` flag is true."""
    if only:
        wanted = list(only)
        known = {e.name for e in entries}
        unknown = [n for n in wanted if n not in known]
        if unknown:
            raise ManifestError(f"unknown mesh name(s): {', '.join(unknown)}")
        return [e for e in entries if e.name in set(wanted)]
    if all_entries:
        return list(entries)
    return [e for e in entries if e.generate]


def entries_for_paths(
    entries: list[MeshEntry], paths: Iterable[Path], repo_root: Path = REPO_ROOT
) -> list[MeshEntry]:
    """The entries whose target is one of ``paths`` (symlinked directories resolved)."""
    wanted = {Path(p).resolve() for p in paths}
    return [e for e in entries if e.target(repo_root).resolve() in wanted]


def gmsh_available() -> bool:
    try:
        import gmsh  # noqa: F401
    except (ImportError, OSError):
        return False
    return True


def gmsh_required() -> bool:
    """True when ``NW_REQUIRE_GMSH=1``: a missing gmsh must fail the tests, not skip them."""
    return os.environ.get(REQUIRE_GMSH_ENV, "").strip() == "1"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------
def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    # Registered before running it: dataclasses look their module up in sys.modules.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _run_fem_geometry(entry: MeshEntry, out: Path, repo_root: Path) -> None:
    gen = entry.generator
    module = _load_module(repo_root / "tools" / "gen_fem_meshes.py", "gen_fem_meshes")
    func = module.GENERATORS[gen["geometry"]]
    kwargs = dict(gen.get("counts", {}))
    if "gmsh_options" in gen:
        kwargs["gmsh_options"] = dict(gen["gmsh_options"])
    func(float(gen["element_size_mm"]), out, **kwargs)


def _run_refine(entry: MeshEntry, out: Path, repo_root: Path, source: Path) -> None:
    module = _load_module(repo_root / "tools" / "refine_hex_inp.py", "refine_hex_inp")
    module.write_inp(module.Refiner(module.parse_inp(source)).refine(), out)


def _run_script(entry: MeshEntry, out: Path, repo_root: Path) -> None:
    gen = entry.generator
    script = repo_root / gen["script"]
    args = [a.replace("{out}", str(out)) for a in gen["args"]]
    proc = subprocess.run(
        [sys.executable, str(script), *args], cwd=script.parent, capture_output=True, text=True
    )
    if proc.returncode:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-5:]
        raise RuntimeError(f"{gen['script']} exited with {proc.returncode}: " + " | ".join(tail))


def _run_run_py(entry: MeshEntry, out: Path, repo_root: Path) -> None:
    import yaml

    gen = entry.generator
    config = repo_root / gen["config"]
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    declared = Path(raw["mesh"]["file"])
    declared = declared if declared.is_absolute() else config.parent / declared
    if declared.resolve() != out.resolve():
        raise ManifestError(
            f"{entry.name}: {gen['config']} reads {raw['mesh']['file']}, not {entry.path}"
        )
    module = _load_module(repo_root / gen["module"], f"_mesh_{entry.name}")
    getattr(module, gen["function"])(raw, config.parent)


def _finalize_gmsh() -> None:
    if "gmsh" in sys.modules:
        gmsh = sys.modules["gmsh"]
        if gmsh.isInitialized():
            gmsh.finalize()


def generate(
    selected: list[MeshEntry],
    entries: list[MeshEntry] | None = None,
    *,
    force: bool = False,
    repo_root: Path = REPO_ROOT,
    log: Callable[[str], None] = print,
) -> list[Result]:
    """Build every selected entry (and a missing refine source), in manifest order.

    Raises :class:`GmshMissing` before writing anything when a mesh that has to be
    built needs gmsh and gmsh cannot be imported.
    """
    entries = list(entries) if entries is not None else list(selected)
    by_name = {e.name: e for e in entries}
    for e in selected:
        by_name.setdefault(e.name, e)

    # The work list: selected entries, each preceded by the missing entries it reads.
    plan: list[MeshEntry] = []
    for e in selected:
        if force or not e.target(repo_root).exists():
            for dep in (by_name[d] for d in dependencies(e)):
                if not dep.target(repo_root).exists() and dep not in plan:
                    plan.append(dep)
        if e not in plan:
            plan.append(e)

    to_build = [e for e in plan if force or not e.target(repo_root).exists()]
    gmsh_names = [e.name for e in to_build if e.needs_gmsh]
    if gmsh_names and not gmsh_available():
        raise GmshMissing(GMSH_MISSING.format(names=", ".join(gmsh_names)))

    results: list[Result] = []
    try:
        for e in plan:
            out = e.target(repo_root)
            if e not in to_build:
                results.append(Result(e, "skipped", "exists"))
                log(f"[=] {e.name}: {e.path} exists, skipped")
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            kind = e.generator["kind"]
            try:
                if kind == "fem_geometry":
                    _run_fem_geometry(e, out, repo_root)
                elif kind == "refine":
                    source = by_name[e.generator["source"]].target(repo_root)
                    _run_refine(e, out, repo_root, source)
                elif kind == "script":
                    _run_script(e, out, repo_root)
                else:
                    _run_run_py(e, out, repo_root)
                if not out.is_file():
                    raise RuntimeError(f"the generator did not write {e.path}")
            except Exception as exc:  # keep going; the summary reports every failure
                results.append(Result(e, "failed", f"{type(exc).__name__}: {exc}"))
                log(f"[!] {e.name}: FAILED {type(exc).__name__}: {exc}")
                continue
            detail = f"{out.stat().st_size / 1e6:.2f} MB"
            note = ""
            if e.sha256 is not None:
                actual = sha256_of(out)
                if actual == e.sha256:
                    detail += ", sha256 matches"
                elif e.digest_must_match:
                    results.append(Result(e, "failed", f"sha256 {actual} differs from {e.sha256}"))
                    log(
                        f"[!] {e.name}: {e.path} written but its sha256 differs from the "
                        "manifest's; pinned demo and test results may move with it"
                    )
                    continue
                else:
                    detail += ", not the reference mesh"
                    note = (
                        "    Note: gmsh builds this mesh differently on different processors. The "
                        "results in the demo's README come from the reference mesh; expect small "
                        "differences."
                    )
            results.append(Result(e, "generated", detail))
            log(f"[+] {e.name}: {e.path} ({detail})")
            if note:
                log(note)
    finally:
        _finalize_gmsh()
    return results


def ensure(
    names: Iterable[str],
    *,
    manifest: Path = DEFAULT_MANIFEST,
    repo_root: Path = REPO_ROOT,
    log: Callable[[str], None] = lambda _msg: None,
) -> list[Result]:
    """Build the named meshes that are missing; quiet by default, for tests and tools.

    Raises :class:`GmshMissing` when a missing one needs gmsh and gmsh is not
    installed, and :class:`RuntimeError` when a generator fails.
    """
    entries = load_manifest(manifest)
    results = generate(select(entries, only=list(names)), entries, repo_root=repo_root, log=log)
    failed = [r for r in results if r.status == "failed"]
    if failed:
        raise RuntimeError("; ".join(f"{r.entry.name}: {r.detail}" for r in failed))
    return results


def ensure_for_config(
    config_path: Path,
    *,
    manifest: Path = DEFAULT_MANIFEST,
    repo_root: Path = REPO_ROOT,
    log: Callable[[str], None] = print,
) -> Path | None:
    """Build the mesh a demo config's ``mesh.file`` names, when it is missing and listed.

    ``mesh.file`` is resolved against the config's directory. Returns the mesh path, or
    None when the config names no mesh. A missing mesh that the manifest does not list
    is left alone, so the mesh loader reports it as before. Raises like :func:`ensure`.
    """
    import yaml

    config_path = Path(config_path).resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    mesh = raw.get("mesh") if isinstance(raw, dict) else None
    rel = mesh.get("file") if isinstance(mesh, dict) else None
    if not rel:
        return None
    mesh_path = Path(rel) if Path(rel).is_absolute() else config_path.parent / rel
    ensure_path(mesh_path, manifest=manifest, repo_root=repo_root, log=log)
    return mesh_path


def ensure_path(
    mesh_path: Path,
    *,
    manifest: Path = DEFAULT_MANIFEST,
    repo_root: Path = REPO_ROOT,
    log: Callable[[str], None] = print,
) -> bool:
    """Build ``mesh_path`` when it is missing and the manifest lists it; True if built.

    A path through a symlinked ``meshes`` directory (demos 16-18) matches the entry of
    the directory it links to. Raises like :func:`ensure`.
    """
    mesh_path = Path(mesh_path)
    if mesh_path.exists():
        return False
    matches = entries_for_paths(load_manifest(manifest), [mesh_path], repo_root)
    if not matches:
        return False
    log(f"Mesh {mesh_path.name} missing: building it with tools/gen_all_meshes.py")
    ensure([e.name for e in matches], manifest=manifest, repo_root=repo_root, log=log)
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _print_list(entries: list[MeshEntry], repo_root: Path) -> None:
    print(f"{'name':32s} {'flag':5s} {'size':6s} {'gmsh':4s} {'state':7s} path")
    for e in entries:
        state = "present" if e.target(repo_root).exists() else "missing"
        print(
            f"{e.name:32s} {str(e.generate).lower():5s} {e.size_class:6s} "
            f"{'yes' if e.needs_gmsh else 'no':4s} {state:7s} {e.path}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the demo meshes listed in examples/meshes.json.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Flip an entry\'s "generate" flag in examples/meshes.json to change the default set.',
    )
    pick = parser.add_mutually_exclusive_group()
    pick.add_argument("--all", action="store_true", help="every entry, ignoring the flags")
    pick.add_argument("--only", nargs="+", metavar="NAME", help="just these entries")
    pick.add_argument("--list", action="store_true", help="list the entries and exit")
    parser.add_argument("--force", action="store_true", help="rebuild meshes that exist")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help=argparse.SUPPRESS)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    try:
        entries = load_manifest(args.manifest)
        if args.list:
            _print_list(entries, args.repo_root)
            return 0
        selected = select(entries, only=args.only, all_entries=args.all)
    except (ManifestError, OSError, json.JSONDecodeError) as exc:
        print(f"gen_all_meshes: {exc}", file=sys.stderr)
        return 2
    if not selected:
        print('gen_all_meshes: nothing selected (no entry has "generate": true)')
        return 0
    try:
        results = generate(selected, entries, force=args.force, repo_root=args.repo_root)
    except GmshMissing as exc:
        print(f"gen_all_meshes: {exc}", file=sys.stderr)
        return 2
    counts = {s: sum(r.status == s for r in results) for s in ("generated", "skipped", "failed")}
    print(
        f"{counts['generated']} generated, {counts['skipped']} already present, "
        f"{counts['failed']} failed"
    )
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
