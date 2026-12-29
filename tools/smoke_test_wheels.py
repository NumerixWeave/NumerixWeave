#!/usr/bin/env python3
"""Check built NumerixWeave wheels and sdists, then install and run them outside the workspace.

Usage::

    # Set NW_ENGINE_WHEEL to the local path of the CPython 3.12 NW_Engine release wheel.
    uv build --all-packages --out-dir /tmp/nw-dist
    uv build bundles/numerixweave-engine --no-sources --out-dir /tmp/nw-dist
    python tools/smoke_test_wheels.py /tmp/nw-dist /tmp/nw-venv
    python tools/smoke_test_wheels.py /tmp/nw-dist /tmp/nw-venv --check-only

    # Install the third-party packages pinned to uv.lock instead of resolving
    # (the tifem mesh extra brings gmsh for the FEM quickstart):
    for p in nw-tifem nw-tifft nw-tipf; do
        extra=; [ $p = nw-tifem ] && extra="--extra mesh"
        uv export --frozen --package $p $extra --no-dev --no-hashes \
            --no-emit-workspace --no-header --no-annotate
    done | grep -v '^#' | sort -u > /tmp/nw-pinned.txt
    python tools/smoke_test_wheels.py /tmp/nw-dist /tmp/nw-venv --pinned /tmp/nw-pinned.txt

Four stages, each one stopping the run when it fails:

1. **Artifact checks** (pure standard library). Every ``*.whl`` and ``*.tar.gz``
   in the build directory is opened and checked: no tests, ``__pycache__``,
   byte code, private top-level folders, meshes, result arrays or logs (``.inp`` and
   ``.npz`` input data of the packaged demo templates is allowed); no file
   over 1 MB; the license file is present; ``METADATA`` / ``PKG-INFO`` has the
   expected ``Requires-Python``, ``License-Expression: LGPL-3.0-only``, project URLs on the
   public repository and docs site, and ``Requires-Dist`` entries that are plain
   PEP 508 names (no direct URLs or local version labels such as ``+cu124``).
   A requirement on a NumerixWeave distribution must be satisfied by an
   artifact in the same directory, because those names exist nowhere else
   until they are published.
2. **Install.** ``uv venv --python <version>`` creates a fresh environment and
   ``uv pip install --offline --find-links <dist>`` installs the umbrella with
   every application and the tifem mesh extra. Third-party packages come from the
   uv cache; nothing is downloaded, and the environment never sees the system
   site-packages. The offline resolver needs each candidate's cached metadata
   and gives up when the newest release it knows of was never downloaded; with
   ``--pinned`` the lock-pinned third-party list and then every built wheel are
   installed with ``--no-deps``. The resolver adds the engine and any missing
   requirements from the offline cache. Then ``uv pip check`` confirms that the
   installed set satisfies every declared requirement.
3. **Run.** A payload script runs in that environment with ``python -I`` from
   the parent of the venv, with ``PYTHONPATH`` removed: it imports every package,
   requires each ``__file__`` to sit under the venv, and runs one small solve per
   application (a two-element FEM bar against its closed form, a homogeneous
   FFT cell against Hooke's law, a short binary Allen-Cahn run).
4. **Quickstart demos** (skip with ``--skip-quickstart``). The two demos of the
   README "Quickstart" section run as a user runs them from a clone: the
   files of the repository each demo reads are copied to a temporary
   directory (generated meshes and results left out), and ``python run.py``
   runs in the copied demo folder with the venv's interpreter,
   ``TI_BACKEND=cpu`` and no ``PYTHONPATH``. In that same folder and
   environment ``tifem`` and ``tifft`` must import from the venv. A demo
   fails on a non-zero exit, after ``QUICKSTART_TIMEOUT_S`` seconds, or when
   an output file the README names is missing. The copy is removed after a
   pass and kept, with its path printed, after a failure.

Exit codes::

    0  every stage passed
    1  an artifact check or the payload failed
    2  usage or environment error (missing directory, no artifacts, uv
       missing, the venv or the offline install could not be made)
"""

from __future__ import annotations

import argparse
import email.parser
import itertools
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

EXPECTED_REQUIRES_PYTHON = ">=3.12, <3.13"
EXPECTED_LICENSE = "LGPL-3.0-only"
URL_PREFIXES = (
    "https://github.com/NumerixWeave/NumerixWeave",
    "https://numerixweave.github.io/NumerixWeave",
)
DEFAULT_PYTHON = "3.12"
MAX_FILE_BYTES = 1_000_000

# Distributions built from this repository. A requirement on one of them can
# only be satisfied by an artifact in the build directory. nw-engine carries
# the prefix but is NW_Engine, the Taichi fork, built and released on its own.
FIRST_PARTY_PREFIX = "nw-"
FIRST_PARTY_NAMES = frozenset({"numerixweave-engine"})
NOT_FIRST_PARTY = frozenset({"nw-engine"})

# The FEM quickstart generates its mesh with gmsh.
INSTALL_REQUIREMENTS = ("numerixweave-engine[all]", "nw-tifem[mesh]")
# Import name -> distribution name.
IMPORTS = {
    "ticonstit": "nw-ticonstit",
    "tisolvers": "nw-tisolvers",
    "tiprpo": "nw-tiprpo",
    "nw_capabilities": "nw-capabilities",
    "tifem": "nw-tifem",
    "tifft": "nw-tifft",
    "tipf": "nw-tipf",
}

FORBIDDEN_DIRS = frozenset(
    {"tests", "test", "__pycache__", "logs", "dev", "results", ".claude", ".codex", ".git"}
)
FORBIDDEN_SUFFIXES = frozenset(
    {
        ".pyc",
        ".pyo",
        ".old",
        ".log",
        ".msh",
        ".inp",
        ".vtu",
        ".vti",
        ".vtk",
        ".pvd",
        ".xdmf",
        ".npz",
        ".npy",
        ".h5",
        ".hdf5",
        ".stl",
    }
)
# The demo templates that the capability service offers bring their small input data along.
TEMPLATE_FOLDER = ("capabilities", "demo_templates")
TEMPLATE_SUFFIXES = frozenset({".inp", ".npz"})
_TEST_FILE = re.compile(r"^(test_.*|.*_test|conftest)\.py$")
_DIRECT_REFERENCE = re.compile(r"\s@\s|(^|\s)(file|git\+\w+|https?):")
_LOCAL_VERSION = re.compile(r"[<>=!~]=?\s*[0-9][^,;\s]*\+")
_REQ_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_SDIST_NAME = re.compile(r"^(?P<name>.+)-(?P<version>[0-9][^-]*)\.tar\.gz$")
_WHEEL_NAME = re.compile(r"^(?P<name>[^-]+)-(?P<version>[^-]+)-.+\.whl$")


def canonical(name: str) -> str:
    """PEP 503 normalisation (``nw_tifem`` → ``nw-tifem``)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def is_first_party(name: str) -> bool:
    """True for a distribution built from this repository (``name`` canonical)."""
    if name in NOT_FIRST_PARTY:
        return False
    return name.startswith(FIRST_PARTY_PREFIX) or name in FIRST_PARTY_NAMES


@dataclass
class ArtifactReport:
    """What the checks found in one wheel or sdist."""

    path: Path
    kind: str  # "wheel" | "sdist"
    name: str = ""
    version: str = ""
    size: int = 0
    n_files: int = 0
    requires: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def _forbidden_member(rel: PurePosixPath) -> str | None:
    """Reason a packaged path must not ship, or None. ``rel`` excludes the sdist root."""
    parts = rel.parts
    if any(part.endswith((".dist-info", ".egg-info")) for part in parts[:1]):
        return None
    for part in parts[:-1]:
        if part in FORBIDDEN_DIRS:
            return f"forbidden directory {part!r}"
    if rel.name in FORBIDDEN_DIRS and not rel.suffix:
        return f"forbidden directory {rel.name!r}"
    suffix = rel.suffix.lower()
    in_template = TEMPLATE_FOLDER in itertools.pairwise(parts)
    if suffix in FORBIDDEN_SUFFIXES and not (in_template and suffix in TEMPLATE_SUFFIXES):
        return f"forbidden file type {rel.suffix!r}"
    if _TEST_FILE.match(rel.name):
        return "test module"
    return None


def check_metadata(text: str, report: ArtifactReport) -> None:
    """Check a METADATA / PKG-INFO document and record name, version and requirements."""
    msg = email.parser.Parser().parsestr(text)
    report.name = canonical(msg.get("Name", ""))
    report.version = msg.get("Version", "")
    problems = report.problems
    if not report.name or not report.version:
        problems.append("metadata lacks Name or Version")
    if msg.get("Requires-Python") != EXPECTED_REQUIRES_PYTHON:
        problems.append(
            f"Requires-Python is {msg.get('Requires-Python')!r}, "
            f"expected {EXPECTED_REQUIRES_PYTHON!r}"
        )
    if msg.get("License-Expression") != EXPECTED_LICENSE:
        problems.append(f"License-Expression is {msg.get('License-Expression')!r}")
    if not msg.get_all("License-File"):
        problems.append("no License-File entry")
    urls = msg.get_all("Project-URL") or []
    if not urls:
        problems.append("no Project-URL entries")
    for entry in urls:
        url = entry.split(",", 1)[-1].strip()
        if not url.startswith(URL_PREFIXES):
            problems.append(f"project URL outside the public repository: {entry!r}")
    for requirement in msg.get_all("Requires-Dist") or []:
        report.requires.append(requirement)
        spec = requirement.split(";", 1)[0]
        if _DIRECT_REFERENCE.search(spec):
            problems.append(f"direct reference in Requires-Dist: {requirement!r}")
        if _LOCAL_VERSION.search(spec):
            problems.append(f"local version label in Requires-Dist: {requirement!r}")


def _check_members(names: list[str], sizes: dict[str, int], report: ArtifactReport) -> None:
    for name in names:
        rel = PurePosixPath(name)
        if report.kind == "sdist":
            rel = PurePosixPath(*rel.parts[1:]) if len(rel.parts) > 1 else PurePosixPath(".")
        reason = _forbidden_member(rel)
        if reason:
            report.problems.append(f"{name}: {reason}")
        if sizes.get(name, 0) > MAX_FILE_BYTES:
            report.problems.append(f"{name}: {sizes[name]} bytes (limit {MAX_FILE_BYTES})")


def inspect_wheel(path: Path) -> ArtifactReport:
    report = ArtifactReport(path=path, kind="wheel", size=path.stat().st_size)
    with zipfile.ZipFile(path) as archive:
        infos = [i for i in archive.infolist() if not i.is_dir()]
        names = [i.filename for i in infos]
        report.n_files = len(names)
        _check_members(names, {i.filename: i.file_size for i in infos}, report)
        metadata = [n for n in names if re.fullmatch(r"[^/]+\.dist-info/METADATA", n)]
        if len(metadata) != 1:
            report.problems.append(f"expected one dist-info/METADATA, found {metadata}")
            return report
        check_metadata(archive.read(metadata[0]).decode("utf-8"), report)
        dist_info = metadata[0].rsplit("/", 1)[0]
        if not any(n.startswith(f"{dist_info}/licenses/LICENSE") for n in names):
            report.problems.append(f"no {dist_info}/licenses/LICENSE in the wheel")
    match = _WHEEL_NAME.match(path.name)
    if match and (canonical(match["name"]), match["version"]) != (report.name, report.version):
        report.problems.append("file name does not match METADATA name/version")
    return report


def inspect_sdist(path: Path) -> ArtifactReport:
    report = ArtifactReport(path=path, kind="sdist", size=path.stat().st_size)
    with tarfile.open(path, "r:gz") as archive:
        members = [m for m in archive.getmembers() if m.isfile()]
        names = [m.name for m in members]
        report.n_files = len(names)
        _check_members(names, {m.name: m.size for m in members}, report)
        roots = {PurePosixPath(n).parts[0] for n in names}
        if len(roots) != 1:
            report.problems.append(f"expected one top-level directory, found {sorted(roots)}")
            return report
        root = roots.pop()
        for required in ("PKG-INFO", "pyproject.toml", "LICENSE"):
            if f"{root}/{required}" not in names:
                report.problems.append(f"no {required} in the sdist")
        if f"{root}/PKG-INFO" in names:
            fh = archive.extractfile(f"{root}/PKG-INFO")
            assert fh is not None
            check_metadata(fh.read().decode("utf-8"), report)
    match = _SDIST_NAME.match(path.name)
    if match and (canonical(match["name"]), match["version"]) != (report.name, report.version):
        report.problems.append("file name does not match PKG-INFO name/version")
    return report


def check_dist_dir(dist: Path) -> list[ArtifactReport]:
    """Inspect every artifact in ``dist`` and cross-check first-party requirements."""
    reports = [inspect_wheel(p) for p in sorted(dist.glob("*.whl"))]
    reports += [inspect_sdist(p) for p in sorted(dist.glob("*.tar.gz"))]
    built = {(r.name, r.version) for r in reports if r.kind == "wheel"}
    built_names = {name for name, _ in built}
    for report in reports:
        for requirement in report.requires:
            match = _REQ_NAME.match(requirement)
            name = canonical(match.group(1)) if match else ""
            if is_first_party(name) and name != report.name and name not in built_names:
                report.problems.append(f"requires {name!r}, which is not built in {dist}")
    for kind in ("wheel", "sdist"):
        seen = [r.name for r in reports if r.kind == kind]
        if len(seen) != len(set(seen)):
            reports[0].problems.append(f"more than one {kind} for a distribution: {sorted(seen)}")
    return reports


def format_table(reports: list[ArtifactReport]) -> str:
    rows = [f"{'artifact':52} {'bytes':>9} {'files':>6}  problems"]
    for r in reports:
        rows.append(f"{r.path.name:52} {r.size:9d} {r.n_files:6d}  {len(r.problems)}")
        rows.extend(f"    - {p}" for p in r.problems)
    return "\n".join(rows)


# --------------------------------------------------------------------------- #
# Install and run                                                             #
# --------------------------------------------------------------------------- #

PAYLOAD = textwrap.dedent(
    '''
    """Runs inside the smoke-test venv; imported packages must come from the venv."""
    import importlib
    import importlib.metadata
    import sys
    import tempfile
    from pathlib import Path

    import numpy as np

    VENV = Path(sys.prefix).resolve()
    failures = []

    found = []
    for name, dist in IMPORTS.items():
        module = importlib.import_module(name)
        where = Path(module.__file__).resolve()
        installed = importlib.metadata.version(dist)
        declared = getattr(module, "__version__", None)
        found.append((name, declared or "(none)", installed, where))
        if VENV not in where.parents:
            failures.append(f"{name} imported from outside the venv: {where}")
        if declared is not None and declared != installed:
            failures.append(f"{name}.__version__ {declared} != {dist} {installed}")
    # Printed after all imports so the packages' import-time output does not
    # interleave with the table.
    for name, declared, installed, where in found:
        print(f"import {name:16} __version__={declared:8} dist={installed:8} {where}")

    import taichi as ti

    work = Path(tempfile.mkdtemp(prefix="nw-smoke-"))


    def fem_bar():
        """Two HEX8 elements, nu = 0, rollers: end displacement sigma * L / E."""
        from tifem.Sim_managers.config.schema import SimConfig
        from tifem.Sim_managers.unified_manager import UnifiedSimManager
        from tiprpo.pre.mesh.voxel_hex8 import voxel_hex8_mesh, write_voxel_hex8_mesh

        h, E, sigma = 1.0e-3, 100.0e9, 1.0e3
        mesh = voxel_hex8_mesh(np.zeros((2, 1, 1), dtype=np.int64), h)
        path = write_voxel_hex8_mesh(work / "bar.inp", mesh)
        force = sigma * h * h / 4.0  # four nodes on the end face
        cfg = {
            "name": "smoke_bar",
            "mesh": {"file": str(path), "element_type": "hex8", "dim": 3,
                     "integration": "full", "scale_factor": 1.0},
            "physics": {"mechanics": {"enabled": True, "formulation": "small_strain",
                                      "analysis_type": "quasi_static"}},
            "materials": [{"id": 0, "regions": [0], "type": "Elastic",
                           "Elastic": {"E": E, "nu": 0.0, "rho": 1.0}}],
            "boundary_conditions": {
                "dirichlet": [
                    {"field": "displacement", "region": "left", "components": ["x"], "value": 0.0},
                    {"field": "displacement", "region": "front", "components": ["y"], "value": 0.0},
                    {"field": "displacement", "region": "bottom", "components": ["z"], "value": 0.0},
                ],
                "loads": [{"type": "traction", "region": "right", "value": [force, 0.0, 0.0]}],
            },
            "solver": {"time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
                       "mechanical": {"type": "newton_krylov", "linear_solver": "cg",
                                      "preconditioner": "diagonal", "rtol": 1.0e-10,
                                      "atol": 1.0e-30, "maxiter": 10, "line_search": "none",
                                      "nk_eta_choice": "constant", "nk_eta_constant": 1.0e-13,
                                      "nk_krylov_maxiter": 20000}},
            "output": {"directory": str(work / "fem"), "frequency": 1, "format": "npz",
                       "fields": ["displacement"]},
            "optimization": {"ti_type": "f64"},
        }
        manager = UnifiedSimManager(config=SimConfig(**cfg))
        result = manager.solve_static()
        assert result.converged, result
        U = manager.Displacement.to_numpy()
        X = manager.position.to_numpy()
        end = np.abs(X[:, 0] - 2 * h) < 1e-12
        expect = sigma * 2 * h / E
        rel = float(np.abs(U[end, 0] - expect).max() / expect)
        assert rel < 1.0e-9, rel
        return f"end displacement rel. error {rel:.1e}"


    def fft_cell():
        """Homogeneous 8^3 cell under eps_xy: uniform sigma_xy = 2 G eps_xy."""
        from tifft.Sim_managers.config.schema import SimConfig
        from tifft.Sim_managers.unified_manager import UnifiedSimManager

        G, eps = 0.386, 0.01
        material = {"K": 0.833, "G": G}
        cfg = {
            "version": "1.0",
            "name": "smoke_fft",
            "grid": {"dims": [8, 8, 8], "dim": 3, "periodic": True, "spacing": 1.0},
            "physics": {"mechanics": {"enabled": True, "formulation": "small_strain",
                                      "analysis_type": "quasi_static"}},
            "materials": [
                {"id": 0, "phase": "matrix", "type": "Elastic", "Elastic": material},
                {"id": 1, "phase": "inclusion", "type": "Elastic", "Elastic": material},
            ],
            "microstructure": {"type": "random_spheres",
                               "params": {"nphases": 2, "volume_fraction": 0.2,
                                          "r_min": 1.0, "r_max": 2.0, "seed": 0}},
            "loading": {"control": "strain",
                        "components": [{"field": f, "value": eps if f == "eps_xy" else 0.0}
                                       for f in ("eps_xx", "eps_yy", "eps_zz",
                                                 "eps_xy", "eps_yz", "eps_zx")]},
            "solver": {"time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
                       "fft": {"backend": "pytorch", "mechanical_scheme": "standard",
                               "phase_field_scheme": "standard"},
                       "mechanical": {"type": "implicit_stag", "linear_solver": "cg",
                                      "preconditioner": "none", "rtol": 1e-10, "atol": 1e-12,
                                      "maxiter": 500}},
            "output": {"directory": str(work / "fft"), "frequency": 1, "format": "npz",
                       "fields": ["stress"]},
            "optimization": {"ti_type": "f64"},
        }
        bridge = UnifiedSimManager(config=SimConfig(**cfg))._bridge
        applied = np.zeros((3, 3))
        applied[0, 1] = applied[1, 0] = eps
        diag = bridge.mech_step(0, applied, 1.0)
        ti.sync()
        assert diag["converged"], diag
        stress = bridge._sim_data.stress.to_numpy()[..., 0, 1]
        err = float(abs(stress.mean() - 2.0 * G * eps))
        assert stress.std() < 1e-9 and err < 1e-9, (stress.std(), err)
        return f"sigma_xy error {err:.1e}"


    def pf_run():
        """32 x 32 binary Allen-Cahn, 50 explicit steps: finite field, output written."""
        from tipf.Sim_managers.config.schema import SimConfig
        from tipf.Sim_managers.unified_manager import UnifiedSimManager

        n, dx = 32, 1.0e-9
        faces = ("x_min", "x_max", "y_min", "y_max")
        out = work / "pf"
        cfg = {
            "version": "2.0",
            "name": "smoke_pf",
            "grid": {"dims": 2, "physical_domain": [(n - 1) * dx, (n - 1) * dx],
                     "space_step": dx, "n_cells_interface": 8},
            "bc": {"fields": {"phis": {face: {"kind": "neumann"} for face in faces}}},
            "materials": {"n_phases": 1, "n_species": 0, "molar_volume": 1.0,
                          "solvent_melting_temp": 1.0,
                          "interactions": {"01": {"interface_energy": 1.0, "mobility": 1.0e-12}},
                          "phase_species": {}},
            "time": {"dt": 1.0e-9, "n_steps": 50},
            "physics": {"model": "binary_allen_cahn"},
            "output": {"directory": str(out), "frequency": 25, "format": "npz",
                       "fields": ["phis"]},
            "optimization": {"ti_type": "f64"},
        }
        manager = UnifiedSimManager(SimConfig.model_validate(cfg))
        manager.run()
        phis = manager._legacy_model.phis.to_numpy()
        assert np.isfinite(phis).all()
        written = sorted(p.name for p in out.rglob("*") if p.is_file())
        assert written, "no output files"
        return f"{len(written)} output files"


    for label, run in (("tifem", fem_bar), ("tifft", fft_cell), ("tipf", pf_run)):
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False, log_level=ti.WARN)
        try:
            print(f"run    {label:16} ok: {run()}")
        except Exception as exc:  # report every application, then fail
            failures.append(f"{label}: {type(exc).__name__}: {exc}")
            print(f"run    {label:16} FAILED: {type(exc).__name__}: {exc}")

    if failures:
        print("FAILURES:\\n  " + "\\n  ".join(failures))
        sys.exit(1)
    print("payload ok")
    '''
)


def _run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, text=True, check=False, **kwargs)


def install(dist: Path, venv: Path, python: str, uv: str, pinned: Path | None) -> int:
    """Create ``venv`` and install from ``dist`` offline. Returns 0, 1 (pip check) or 2."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
    made = _run([uv, "venv", "--python", python, str(venv)], env=env)
    if made.returncode != 0:
        print(f"error: could not create the venv with Python {python}", file=sys.stderr)
        return 2
    pip = [uv, "pip", "install", "--python", str(_venv_python(venv)), "--offline"]
    requirements = [*INSTALL_REQUIREMENTS]
    if wheel := env.get("NW_ENGINE_WHEEL"):
        requirements.append(str(Path(wheel).resolve()))
    resolve = [*pip, "--find-links", str(dist), *requirements]
    steps = [resolve]
    if pinned is not None:
        wheels = [str(path) for path in sorted(dist.glob("*.whl"))]
        steps = [
            [*pip, "--no-deps", "-r", str(pinned)],
            [*pip, "--no-deps", *wheels],
            [*resolve, "--constraint", str(pinned)],
        ]
    for cmd in steps:
        done = _run(cmd, env=env, cwd=venv.parent, capture_output=True)
        sys.stdout.write(done.stdout)
        sys.stderr.write(done.stderr)
        if done.returncode != 0:
            print(
                "error: the offline install failed; the packages named above are missing "
                "from the uv cache",
                file=sys.stderr,
            )
            return 2
    if pinned is not None:
        check = _run([uv, "pip", "check", "--python", str(_venv_python(venv))], env=env)
        if check.returncode != 0:
            print("error: the installed set does not satisfy its requirements", file=sys.stderr)
            return 1
    return 0


def _venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run_payload(venv: Path) -> int:
    """Run the import and solve payload in ``venv`` from its parent directory. Returns 0 or 1."""
    script = venv / "nw_smoke_payload.py"
    script.write_text(f"IMPORTS = {IMPORTS!r}\n" + PAYLOAD, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "TI_ARCH")}
    done = _run([str(_venv_python(venv)), "-I", str(script)], env=env, cwd=venv.parent)
    return 0 if done.returncode == 0 else 1


# --------------------------------------------------------------------------- #
# README quickstart demos                                                     #
# --------------------------------------------------------------------------- #

# The repository this script belongs to (the folder holding tools/ and examples/).
REPO_ROOT = Path(__file__).resolve().parent.parent
QUICKSTART_TIMEOUT_S = 900


@dataclass(frozen=True)
class QuickstartDemo:
    """One demo of the README "Quickstart" section.

    ``folder`` and ``support`` are paths relative to the repository root:
    ``support`` lists the files outside the demo folder that ``run.py`` reads.
    ``outputs`` are the files the README promises, relative to the demo folder
    (the working directory); each entry is a glob that must match a file.
    """

    label: str
    folder: str
    support: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()


QUICKSTART_DEMOS = (
    QuickstartDemo(
        label="fem 00_elastic_smoke",
        folder="examples/fem/demos/00_elastic_smoke",
        # run.py builds the missing mesh with the repository's mesh tools.
        support=("tools/gen_all_meshes.py", "tools/gen_fem_meshes.py", "examples/meshes.json"),
        outputs=("results/sim00_elastic_smoke/manifest.json",),
    ),
    QuickstartDemo(
        label="fft 03_linear_elasticity_homogenization",
        folder="examples/fft/demos/03_linear_elasticity_homogenization",
        outputs=(
            "results/sim03_linear_elasticity_homogenization/"
            "sim03_linear_elasticity_homogenization.pvd",
            "results/sim03_linear_elasticity_homogenization/*.vti",
        ),
    ),
)

# Generated files a fresh clone does not carry; copying them would skip the
# demo's own mesh generation or leave stale results in place.
_DEMO_COPY_IGNORE = shutil.ignore_patterns("results", "__pycache__", "*.inp", "*.msh")
_IMPORT_CHECK = "import tifem, tifft; print(tifem.__file__); print(tifft.__file__)"


def copy_demo(demo: QuickstartDemo, repo_root: Path, dest_root: Path) -> Path:
    """Copy the demo folder and its support files under ``dest_root``; return the demo copy."""
    target = dest_root / demo.folder
    shutil.copytree(repo_root / demo.folder, target, ignore=_DEMO_COPY_IGNORE)
    for rel in demo.support:
        out = dest_root / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo_root / rel, out)
    return target


def demo_env() -> dict[str, str]:
    """The README command's environment: CPU backend, nothing that points at a source tree."""
    dropped = ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "VIRTUAL_ENV", "TI_ARCH")
    env = {k: v for k, v in os.environ.items() if k not in dropped}
    env["TI_BACKEND"] = "cpu"
    return env


def check_imports(python: Path, venv: Path, cwd: Path, env: dict[str, str]) -> list[str]:
    """Where ``tifem`` and ``tifft`` import from in ``cwd``: problems, empty when in the venv."""
    done = _run([str(python), "-c", _IMPORT_CHECK], cwd=cwd, env=env, capture_output=True)
    if done.returncode != 0:
        return [f"import check exited {done.returncode}: {done.stderr.strip()[-500:]}"]
    paths = [line.strip() for line in done.stdout.splitlines() if line.strip()][-2:]
    if len(paths) != 2:
        return [f"import check printed {done.stdout!r}"]
    root = venv.resolve()
    problems = []
    for name, where in zip(("tifem", "tifft"), paths):
        print(f"import {name:16} {where}")
        if root not in Path(where).resolve().parents:
            problems.append(f"{name} imported from outside the venv: {where}")
    return problems


def missing_outputs(demo: QuickstartDemo, cwd: Path) -> list[str]:
    """The ``demo.outputs`` patterns that match no file under ``cwd``."""
    return [p for p in demo.outputs if not any(f.is_file() for f in cwd.glob(p))]


def run_quickstart(
    venv: Path, repo_root: Path = REPO_ROOT, timeout: float = QUICKSTART_TIMEOUT_S
) -> int:
    """Run every README quickstart demo with the venv's Python. Returns 0 or 1."""
    python = _venv_python(venv)
    env = demo_env()
    work = Path(tempfile.mkdtemp(prefix="nw-quickstart-"))
    failures: list[str] = []
    for demo in QUICKSTART_DEMOS:
        cwd = copy_demo(demo, repo_root, work)
        problems = check_imports(python, venv, cwd, env)
        if not problems:
            start = time.monotonic()
            try:
                done = _run([str(python), "run.py"], cwd=cwd, env=env, timeout=timeout)
            except subprocess.TimeoutExpired:
                problems.append(f"run.py did not finish within {timeout:.0f} s")
            else:
                if done.returncode != 0:
                    problems.append(f"run.py exited {done.returncode}")
                else:
                    problems += [f"missing output {p}" for p in missing_outputs(demo, cwd)]
            print(f"demo   {demo.label}: {time.monotonic() - start:.0f} s")
        failures += [f"{demo.label}: {p}" for p in problems]
        print(f"demo   {demo.label} {'FAILED' if problems else 'ok'}", flush=True)
    if failures:
        print("QUICKSTART FAILURES:\n  " + "\n  ".join(failures))
        print(f"demo copies kept in {work}")
        return 1
    shutil.rmtree(work, ignore_errors=True)
    print("quickstart ok")
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("dist", type=Path, help="directory holding the built wheels and sdists")
    parser.add_argument("venv", type=Path, help="venv to create (must not exist yet)")
    parser.add_argument("--python", default=DEFAULT_PYTHON, help="interpreter for the venv")
    parser.add_argument(
        "--check-only", action="store_true", help="only check the artifacts; no venv"
    )
    parser.add_argument(
        "--pinned",
        type=Path,
        default=None,
        help="exact third-party requirements (uv export) to install with --no-deps",
    )
    parser.add_argument(
        "--skip-quickstart",
        action="store_true",
        help="do not run the README quickstart demos after the payload",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
    except SystemExit as exc:  # argparse exits 2 on a usage error and 0 on --help
        return int(exc.code or 0)
    dist = args.dist.resolve()
    if not dist.is_dir():
        print(f"error: build directory {dist} does not exist", file=sys.stderr)
        return 2
    if not any(dist.glob("*.whl")):
        print(f"error: no wheels in {dist}", file=sys.stderr)
        return 2
    reports = check_dist_dir(dist)
    print(format_table(reports))
    if any(r.problems for r in reports):
        return 1
    if args.check_only:
        return 0
    venv = args.venv.resolve()
    if venv.exists():
        print(f"error: {venv} already exists; pass a new directory", file=sys.stderr)
        return 2
    uv = shutil.which("uv")
    if uv is None:
        print("error: uv is not on PATH", file=sys.stderr)
        return 2
    pinned = args.pinned.resolve() if args.pinned else None
    if pinned is not None and not pinned.is_file():
        print(f"error: pinned requirements file {pinned} does not exist", file=sys.stderr)
        return 2
    status = install(dist, venv, args.python, uv, pinned)
    if status:
        return status
    status = run_payload(venv)
    if status or args.skip_quickstart:
        return status
    return run_quickstart(venv)


if __name__ == "__main__":
    raise SystemExit(main())
