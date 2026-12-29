"""Law packages written into temporary folders, laid out as installed ones, for tests.

:func:`write_project` writes a ``hardening/1`` project (``pyproject.toml`` and ``src/``) with a
reference file from a numpy formula and fresh hashes. :func:`install_wheel` and
:func:`install_editable` lay a project out as pip does, without running pip: package files or
an editable source, and the ``dist-info`` directory. Nothing here imports Taichi.
"""

import copy
import hashlib
import importlib
import json
import shutil
import tomllib
from pathlib import Path

import numpy as np

FIXTURES = Path(__file__).resolve().parents[1] / "_fixtures" / "target_v1"
SWIFT_PROJECT = FIXTURES / "good" / "swift_hardening"
RESIDUAL_PROJECT = FIXTURES / "good" / "swift_residual"
ELEMENT_PROJECT = FIXTURES / "good" / "solid_elements"
CHABOCHE_PROJECT = FIXTURES / "good" / "chaboche_residual"
J2_STRESS_PROJECT = FIXTURES / "good" / "j2_stress_residual"

#: Parameters of the two Chaboche examples of local_residual/1, and the same law as a card of
#: the shipped ``Chaboche``.
CHABOCHE_PARAMS = {"sigma0": 200.0e6, "Q": 100.0e6, "b": 10.0, "C1": 60.0e9, "gamma1": 600.0,
                   "C2": 2.0e9, "gamma2": 10.0}  # fmt: skip
CHABOCHE_CARD_PARAMS = {
    "sigma0": 200.0e6,
    "Q": 100.0e6,
    "b": 10.0,
    "backstress": [{"C": 60.0e9, "gamma": 600.0}, {"C": 2.0e9, "gamma": 10.0}],
}

SWIFT_PARAMS = {"sigma0": 200.0e6, "K": 500.0e6, "n": 0.3, "p0": 1.0e-3}
BACKSTRESS = [{"C": 60.0e9, "gamma": 600.0}, {"C": 2.0e9, "gamma": 10.0}]

VOCE = {
    "name": "PackagedVoce",
    "class": "VoceRadius",
    "body": (
        "        z = row[2] * p\n"
        "        R = row[0] + row[1] * (ti.f64(1.0) - ti.exp(-z))\n"
        "        dR = row[1] * row[2] * ti.exp(-z)\n"
        "        return R, dR\n"
    ),
    "parameters": [
        {"name": "sigma0", "units": "Pa", "min": 0.0, "min_open": True, "doc": "yield radius"},
        {"name": "Q", "units": "Pa", "min": 0.0, "doc": "saturation"},
        {"name": "b", "units": "1", "min": 0.0, "max": 1.0e3, "doc": "rate"},
    ],
    "R": lambda p, sigma0, Q, b: sigma0 - Q * np.expm1(-b * p),
    "dR": lambda p, sigma0, Q, b: Q * b * np.exp(-b * p),
    "cases": [
        {"sigma0": 200.0e6, "Q": 100.0e6, "b": 10.0},
        {"sigma0": 300.0e6, "Q": 50.0e6, "b": 25.0},
    ],
}


def root_of(project: Path) -> Path:
    (manifest,) = Path(project).glob("src/*/nw_target.json")
    return manifest.parent


def edit_manifest(root: Path, change) -> None:
    """Apply ``change(manifest)`` and set the hashes of every file the items list."""
    path = Path(root) / "nw_target.json"
    manifest = json.loads(path.read_text("utf-8"))
    change(manifest)
    for item in manifest["items"]:
        for rel in item.get("sha256", {}):
            if (path.parent / rel).is_file():
                item["sha256"][rel] = hashlib.sha256((path.parent / rel).read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def write_project(folder: Path, law=None, *, package="nw_test_law", p_max=2.0, **changes) -> Path:
    """A project with one law, by default the Voce radius of :data:`VOCE`; ``changes``
    replace its entries. ``R`` and ``dR`` take ``p`` and the values of a case in order."""
    law = {**copy.copy(law or VOCE), **changes}
    folder = Path(folder)
    root = folder / "src" / package
    (root / "spec").mkdir(parents=True)
    (root / "reference").mkdir()
    (root / "__init__.py").write_text("")
    (root / "law.py").write_text(
        "# SPDX-License-Identifier: MIT\nimport taichi as ti\n\n\n"
        "@ti.data_oriented\n"
        f"class {law['class']}:\n    @ti.func\n    def radius(self, p, row):\n{law['body']}"
    )
    (root / "spec/law.yaml").write_text("written by a test\n")
    p = np.array([0.0, *np.geomspace(1e-5 * p_max, p_max, 60)])
    p[-1] = p_max
    cases = [
        {"parameters": case, "p": p.tolist(), "R": (law["R"](p, *case.values()) + 0.0 * p).tolist(),
         "dR": (law["dR"](p, *case.values()) + 0.0 * p).tolist()}
        for case in law["cases"]
    ]  # fmt: skip
    reference = {"item": law["name"], "version": "1", "cases": cases,
                 "evaluator": {"name": "numpy", "precision": 15}}  # fmt: skip
    (root / "reference/law.json").write_text(json.dumps(reference))
    item = {
        "kind": "hardening/1", "name": law["name"], "version": "1", "licence": "MIT",
        "device": f"law.py:{law['class']}", "parameters": law["parameters"],
        "less_than": law.get("less_than", []), "p_max": p_max, "guards": [],
        "spec": "spec/law.yaml", "reference": "reference/law.json",
        "sha256": dict.fromkeys(["law.py", "spec/law.yaml", "reference/law.json"], ""),
    }  # fmt: skip
    manifest = {"target": "numerixweave-target/1", "revision": 1,
                "generator": {"name": "test", "version": "1"}, "items": [item]}  # fmt: skip
    (root / "nw_target.json").write_text(json.dumps(manifest))
    edit_manifest(root, lambda m: None)
    (folder / "pyproject.toml").write_text(
        f'[project]\nname = "{package.replace("_", "-")}"\nversion = "0.1.0"\n\n'
        f'[project.entry-points."numerixweave.laws"]\n{law["name"]} = "{package}"\n'
    )
    return folder


def _dist_info(site: Path, project: Path, name, version, entry_points, files, extra=()) -> Path:
    data = tomllib.loads((project / "pyproject.toml").read_text("utf-8"))["project"]
    name, version = name or data["name"], version or data["version"]
    info = site / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    if entry_points is None:
        points = data["entry-points"]
        entry_points = "\n".join(
            f"[{group}]\n" + "\n".join(f"{k} = {v}" for k, v in values.items())
            for group, values in points.items()
        )
    (info / "entry_points.txt").write_text(entry_points + "\n")
    for rel, text in extra:
        (info / rel).write_text(text)
    names = [*files, *(f"{info.name}/{p.name}" for p in info.iterdir()), f"{info.name}/RECORD"]
    (info / "RECORD").write_text("".join(f"{n},,\n" for n in names))
    return info


def install_wheel(site, project, *, name=None, version=None, entry_points=None) -> Path:
    """Copy the package files into ``site`` with a ``dist-info``, as a wheel install does.
    There is no ``pyproject.toml`` afterwards. Returns the installed package directory."""
    site, root = Path(site), root_of(project)
    target = site / root.name
    shutil.copytree(root, target, ignore=shutil.ignore_patterns("__pycache__"))
    files = [p.relative_to(site).as_posix() for p in target.rglob("*") if p.is_file()]
    _dist_info(site, Path(project), name, version, entry_points, files)
    return target


def install_editable(site, project) -> Path:
    """Only a ``dist-info`` with ``direct_url.json``. The caller puts ``src/`` on ``sys.path``,
    which Python does at its start from the ``.pth`` file of a real install."""
    project = Path(project).resolve()
    origin = json.dumps({"url": project.as_uri(), "dir_info": {"editable": True}})
    _dist_info(Path(site), project, None, None, None, ["__editable__.pth"],
               [("direct_url.json", origin)])  # fmt: skip
    return project / "src"


def use_site(monkeypatch, *folders) -> None:
    """Put ``folders`` first on ``sys.path`` for the test; discovery follows ``sys.path``."""
    for folder in reversed(folders):
        monkeypatch.syspath_prepend(str(folder))
    importlib.invalidate_caches()
