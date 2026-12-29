"""Laws from installed packages: discovery from metadata, refusals, parameters, provenance and
the device law. The packages are laid out in temporary folders by ``_helpers.law_packages``.
"""

import hashlib
import json
import linecache
import shutil
import subprocess
import sys
import zipfile

import numpy as np
import pytest
import taichi as ti
from _helpers import law_packages as lp

from ticonstit import registry
from ticonstit.user_law import ChabocheSpec, UserLawError, packages
from ticonstit.user_law.driver import MaterialPoints, run_strain_path
from ticonstit.user_law.packages import LawPackageError, PackageLawSpec
from ticonstit.user_law.target_package import check_package

ELASTIC = {"E": 200.0e9, "nu": 0.3}
PHYSICAL = {"rho": 7850.0}
SWIFT = {**lp.SWIFT_PARAMS, "backstress": lp.BACKSTRESS}


@pytest.fixture
def site(tmp_path):
    folder = tmp_path / "site"
    folder.mkdir()
    return folder


def _resolve(name, params, elastic=ELASTIC):
    return registry.get_law(name).resolve(elastic, PHYSICAL, params)


def _refusal(name) -> str:
    with pytest.raises(LawPackageError) as info:
        registry.get_law(name)
    return str(info.value)


# Discovery


def test_an_installed_law_is_found_by_name(site, monkeypatch):
    target = lp.install_wheel(site, lp.SWIFT_PROJECT)
    lp.use_site(monkeypatch, site)
    assert not (site / "pyproject.toml").exists()
    law = registry.get_law("SwiftJ2")
    assert isinstance(law, PackageLawSpec) and law.root == target
    assert registry.get_law("SwiftJ2") is law
    assert registry.list_law_names() == ["Chaboche", "SwiftJ2"]
    assert registry.registered_law_names() == ["Chaboche"]


def test_an_editable_install_is_found_at_its_source(site, monkeypatch, tmp_path):
    project = lp.write_project(tmp_path / "project")
    source = lp.install_editable(site, project)
    lp.use_site(monkeypatch, site, source)
    assert registry.get_law("PackagedVoce").root.parent == source


def test_an_editable_install_hidden_by_another_folder_is_refused(site, monkeypatch, tmp_path):
    project = lp.write_project(tmp_path / "project")
    lp.install_editable(site, project)
    other = lp.write_project(tmp_path / "other")
    lp.use_site(monkeypatch, site, other / "src")
    assert "outside the editable source" in _refusal("PackagedVoce")


def test_an_unknown_name_lists_the_available_laws(site, monkeypatch):
    lp.install_wheel(site, lp.SWIFT_PROJECT)
    lp.use_site(monkeypatch, site)
    with pytest.raises(KeyError, match=r"Unknown law 'Nope'.*'Chaboche', 'SwiftJ2'"):
        registry.get_law("Nope")
    with pytest.raises(KeyError):
        registry.get_law(None)


def test_a_name_from_two_distributions_is_refused_naming_both(site, monkeypatch, tmp_path):
    lp.install_wheel(site, lp.SWIFT_PROJECT)
    second = lp.write_project(tmp_path / "p", package="other_swift", name="SwiftJ2")
    lp.install_wheel(site, second)
    lp.install_wheel(site, lp.write_project(tmp_path / "q", package="voce_law"))
    lp.use_site(monkeypatch, site)
    text = _refusal("SwiftJ2")
    assert "nw-example-swift 0.1.0" in text and "other-swift 0.1.0" in text
    assert registry.list_law_names() == ["Chaboche", "PackagedVoce"]


def test_the_first_copy_of_one_distribution_hides_later_ones(tmp_path, monkeypatch):
    for name, version in (("a", "0.2.0"), ("b", "0.1.0")):
        lp.install_wheel(tmp_path / name, lp.SWIFT_PROJECT, version=version)
    lp.use_site(monkeypatch, tmp_path / "a", tmp_path / "b")
    law = registry.get_law("SwiftJ2")
    assert law.provenance.distribution_version == "0.2.0"
    assert law.root.is_relative_to(tmp_path / "a")


@pytest.mark.parametrize("name", ["VoceHardening", "Chaboche", "swiftvoce"])
def test_a_reserved_name_is_refused_naming_both_distributions(site, monkeypatch, tmp_path, name):
    lp.install_wheel(site, lp.write_project(tmp_path / "p", name=name))
    lp.use_site(monkeypatch, site)
    with pytest.raises(LawPackageError, match=r"belongs to nw-ticonstit.*nw-test-law 0\.1\.0"):
        packages.installed_law(name)
    assert registry.list_law_names() == ["Chaboche"]
    # the shipped law is not affected
    assert not isinstance(registry.get_law("Chaboche"), PackageLawSpec)


def _edit(rel, old, new):
    def change(target):
        path = target / rel
        text = path.read_text("utf-8")
        assert old in text
        path.write_text(text.replace(old, new, 1), encoding="utf-8")

    return change


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_edit("nw_target.json", "{", "["), "not valid JSON"),
        (_edit("nw_target.json", '"revision": 1', '"revision": 2'), "revision: unknown value 2"),
        (_edit("swift.py", "row[1] * row[2]", "row[1]"), "file 'swift.py' has sha256"),
        (lambda t: (t / "swift.py").unlink(), "file 'swift.py' is missing"),
        (lambda t: (t / "nw_target.json").unlink(), "nw_target.json"),
        (lambda t: (t / "extra.py").write_text("x = 1\n"), "extra.py: is not the device file"),
    ],
    ids=["broken manifest", "revision", "changed file", "missing file", "no manifest", "extra"],
)  # fmt: skip
def test_a_broken_package_is_refused_and_stops_no_other_law(
    site, monkeypatch, tmp_path, change, message
):
    change(lp.install_wheel(site, lp.SWIFT_PROJECT))
    lp.install_wheel(site, lp.write_project(tmp_path / "p"))
    lp.use_site(monkeypatch, site)
    text = _refusal("SwiftJ2")
    assert "Law 'SwiftJ2' of nw-example-swift 0.1.0" in text and message in text
    assert isinstance(registry.get_law("PackagedVoce"), PackageLawSpec)
    assert registry.list_law_names() == ["Chaboche", "PackagedVoce"]


@pytest.mark.parametrize(
    ("entry_points", "message"),
    [
        ("[numerixweave.laws]\nSwiftJ2 = nw_example_swift.laws", "not the name of a top-level"),
        ("[numerixweave.laws]\nSwiftJ2 = no_such_package", "do not contain no_such_package"),
        (
            "[numerixweave.laws]\nSwiftJ2 = nw_example_swift\nOther = nw_example_swift",
            "'Other' is not an item of the manifest",
        ),
        (
            "[numerixweave.laws]\nSwiftJ2 = nw_example_swift\nSwiftJ2 = nw_example_swift",
            "is given 2 times",
        ),
    ],
)
def test_wrong_entry_points_are_refused(site, monkeypatch, entry_points, message):
    lp.install_wheel(site, lp.SWIFT_PROJECT, entry_points=entry_points)
    lp.use_site(monkeypatch, site)
    assert message in _refusal("SwiftJ2")


def test_unreadable_metadata_stops_no_other_law(site, monkeypatch, tmp_path):
    lp.install_wheel(site, lp.SWIFT_PROJECT, entry_points="[numerixweave.laws]\nno equals sign")
    lp.install_wheel(site, lp.write_project(tmp_path / "p"))
    (site / "leftover-1.0.dist-info").mkdir()
    lp.use_site(monkeypatch, site)
    assert registry.list_law_names() == ["Chaboche", "PackagedVoce"]
    (broken,) = (p for p in packages.law_packages() if p.root is None)
    assert broken.label == "nw-example-swift 0.1.0" and "cannot be read" in broken.fault


def test_an_element_is_not_a_law(site, monkeypatch):
    lp.install_wheel(site, lp.RESIDUAL_PROJECT)
    lp.install_wheel(site, lp.ELEMENT_PROJECT)
    lp.use_site(monkeypatch, site)
    assert isinstance(registry.get_law("J2SwiftResidual"), PackageLawSpec)
    assert "'wedge6' is an element (element/1), not a law" in _refusal("wedge6")
    assert registry.list_law_names() == ["Chaboche", "J2SwiftResidual"]


def _mixed_package(tmp_path):
    """One package with the Swift law, a residual law and an element whose table is wrong."""
    project = tmp_path / "mixed"
    shutil.copytree(lp.SWIFT_PROJECT, project)
    root = lp.root_of(project)
    items, lines = [], {"laws": ["SwiftJ2 = {}"], "elements": []}
    for source, group in ((lp.RESIDUAL_PROJECT, "laws"), (lp.ELEMENT_PROJECT, "elements")):
        other = lp.root_of(source)
        for item in json.loads((other / "nw_target.json").read_text("utf-8"))["items"]:
            for rel in item["sha256"]:
                (root / rel).parent.mkdir(exist_ok=True)
                shutil.copy(other / rel, root / rel)
            items.append(item)
            lines[group].append(item["name"] + " = {}")
    table = root / "elements/wedge6.json"
    data = json.loads(table.read_text("utf-8"))
    data["vtk"]["permutation"] = [0, 2, 1, 3, 5, 4]
    table.write_text(json.dumps(data))
    lp.edit_manifest(root, lambda m: m["items"].extend(items))
    text = "\n".join(
        "\n".join([f"[numerixweave.{group}]", *(line.format(root.name) for line in names)])
        for group, names in lines.items()
    )
    return project, text


def test_a_fault_of_one_item_does_not_block_the_others(site, monkeypatch, tmp_path):
    project, entry_points = _mixed_package(tmp_path)
    target = lp.install_wheel(site, project, entry_points=entry_points)
    lp.use_site(monkeypatch, site)
    (package,) = {p.package: p for p in packages.law_packages()}.values()
    assert len(check_package(target, entry_points=package.entry_points)) == 1
    assert isinstance(registry.get_law("SwiftJ2"), PackageLawSpec)
    assert isinstance(registry.get_law("J2SwiftResidual"), PackageLawSpec)
    assert "not a law" in _refusal("wedge6")
    with pytest.raises(LawPackageError, match=r"table\.vtk\.permutation: position 1"):
        packages.installed_element("wedge6")
    assert packages.installed_element_names() == ["hex8_table"]


@pytest.mark.parametrize("element_first", [False, True])
def test_a_law_and_an_element_of_one_package_may_share_a_name(
    site, monkeypatch, tmp_path, element_first
):
    """Names are unique per group. A fault of the element does not block the law."""
    project = lp.write_project(tmp_path / "p", name="hex8_table")
    root, other = lp.root_of(project), lp.root_of(lp.ELEMENT_PROJECT)
    element = json.loads((other / "nw_target.json").read_text("utf-8"))["items"][0]
    assert element["name"] == "hex8_table"
    for rel in element["sha256"]:
        (root / rel).parent.mkdir(exist_ok=True)
        shutil.copy(other / rel, root / rel)
    place = 0 if element_first else 1
    lp.edit_manifest(root, lambda m: m["items"].insert(place, element))
    line = f"hex8_table = {root.name}"
    text = f"[numerixweave.laws]\n{line}\n[numerixweave.elements]\n{line}"
    target = lp.install_wheel(site, project, entry_points=text)
    (target / element["table"]).write_text("{}")
    lp.use_site(monkeypatch, site)
    law = registry.get_law("hex8_table")
    assert law.provenance.kind == "hardening/1" and len(law.item["parameters"]) == 3
    assert registry.list_law_names() == ["Chaboche", "hex8_table"]
    with pytest.raises(KeyError, match="Unknown law 'Typo'"):
        registry.get_law("Typo")


def test_an_unexpected_exception_belongs_to_its_package_alone(site, monkeypatch, tmp_path):
    target = lp.install_wheel(site, lp.SWIFT_PROJECT)
    lp.install_wheel(site, lp.write_project(tmp_path / "p"))
    lp.use_site(monkeypatch, site)

    def failing(path, **options):
        if path == target:
            raise ZeroDivisionError("a fault of the check")
        return check_package(path, **options)

    monkeypatch.setattr(packages, "check_package", failing)
    assert "ZeroDivisionError: a fault of the check" in _refusal("SwiftJ2")
    assert registry.list_law_names() == ["Chaboche", "PackagedVoce"]


def test_an_install_inside_an_archive_is_refused(tmp_path, monkeypatch):
    lp.install_wheel(tmp_path / "site", lp.SWIFT_PROJECT)
    archive = tmp_path / "laws.zip"
    with zipfile.ZipFile(archive, "w") as out:
        for path in (tmp_path / "site").rglob("*"):
            out.write(path, path.relative_to(tmp_path / "site"))
    lp.use_site(monkeypatch, archive)
    text = _refusal("SwiftJ2")
    assert "inside an archive" in text and "must be unpacked in a folder" in text


def test_two_records_of_one_distribution_in_a_folder_are_refused(site, monkeypatch):
    target = lp.install_wheel(site, lp.SWIFT_PROJECT)
    shutil.move(target, site / "kept")
    lp.install_wheel(site, lp.SWIFT_PROJECT, version="0.2.0")
    lp.use_site(monkeypatch, site)
    text = _refusal("SwiftJ2")
    assert "recorded more than once" in text and "0.1.0, 0.2.0" in text


def test_a_registered_law_that_hides_an_installed_one_is_reported(site, monkeypatch):
    lp.install_wheel(site, lp.SWIFT_PROJECT)
    lp.use_site(monkeypatch, site)
    law = ChabocheSpec()
    law.name = "SwiftJ2"
    saved = registry.snapshot_registry_for_tests()
    try:
        with pytest.warns(UserWarning, match=r"'SwiftJ2' hides .* nw-example-swift 0\.1\.0"):
            registry.register_law(law)
        assert registry.get_law("SwiftJ2") is law
    finally:
        registry.restore_registry_for_tests(saved)


def test_the_static_check_runs_once_per_process(site, monkeypatch):
    target = lp.install_wheel(site, lp.SWIFT_PROJECT)
    lp.use_site(monkeypatch, site)
    calls = []
    real = check_package
    monkeypatch.setattr(packages, "check_package", lambda *a, **k: calls.append(a) or real(*a, **k))
    registry.get_law("Chaboche")
    assert calls == []
    for _ in range(3):
        registry.get_law("SwiftJ2")
        registry.list_law_names()
    assert len(calls) == 1
    (target / "swift.py").unlink()
    packages.refresh()
    assert "missing" in _refusal("SwiftJ2")


def test_no_package_code_runs_before_build(site, monkeypatch, tmp_path):
    """Importing the package or its device file raises; everything up to ``build`` works, and
    ``build`` reports the exception as a refusal of the law. A fresh process, so that no
    other test can have imported anything."""
    project = lp.write_project(tmp_path / "p")
    target = lp.install_wheel(site, project)
    for name in ("__init__.py", "law.py"):
        path = target / name
        path.write_text('raise RuntimeError("package code ran")\n' + path.read_text("utf-8"))
    lp.edit_manifest(target, lambda m: None)
    code = f"""
import sys
sys.path.insert(0, {str(site)!r})
from ticonstit import registry
from ticonstit.user_law import packages
from ticonstit.user_law.packages import LawPackageError
# The static check sees both statements; its findings are left out to reach build.
real = packages.check_package
packages.check_package = lambda *a, **k: real(*a, **k)[:0]
assert registry.list_law_names() == ["Chaboche", "PackagedVoce"]
law = registry.get_law("PackagedVoce")
resolved = law.resolve({ELASTIC!r}, {PHYSICAL!r},
                       {{"sigma0": 2e8, "Q": 1e8, "b": 10.0, "backstress": []}})
assert not [m for m in sys.modules if "nw_test_law" in m]
import taichi as ti
assert ti.lang.impl.get_runtime().prog is None
ti.init(arch=ti.cpu, default_fp=ti.f64)
try:
    law.build(resolved, ti.f64)
except LawPackageError as exc:
    assert "law.py cannot be loaded: RuntimeError: package code ran" in str(exc), exc
else:
    raise SystemExit("build did not run the device file")
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]


# The adapter


def _voce_law(site, monkeypatch, tmp_path, **changes):
    lp.install_wheel(site, lp.write_project(tmp_path / "p", **changes))
    lp.use_site(monkeypatch, site)
    return registry.get_law("PackagedVoce")


def test_the_resolved_law_has_the_layout_rows_and_capabilities_of_chaboche(site, monkeypatch):
    lp.install_wheel(site, lp.SWIFT_PROJECT)
    lp.use_site(monkeypatch, site)
    resolved = _resolve("SwiftJ2", SWIFT)
    chaboche = _resolve(
        "Chaboche", {"sigma0": 2.0e8, "Q": 1.0e8, "b": 10.0, "backstress": lp.BACKSTRESS}
    )
    assert resolved.name == "SwiftJ2" and resolved.version == "1"
    assert resolved.contract == "UserLaw_v1"
    assert resolved.layout == chaboche.layout and resolved.capabilities == chaboche.capabilities
    assert resolved.elastic_row == chaboche.elastic_row
    assert resolved.wave_speed_bound == chaboche.wave_speed_bound
    assert resolved.law_row == (2.0e8, 5.0e8, 0.3, 1.0e-3, 60.0e9, 600.0, 2.0e9, 10.0)
    assert resolved.law_row_names[:4] == ("sigma0", "K", "n", "p0")
    assert resolved.law_row_names[4:] == ("C1", "gamma1", "C2", "gamma2")
    assert resolved.params["backstress"][1] == {"C": 2.0e9, "gamma": 10.0}
    isotropic = _resolve("SwiftJ2", {**SWIFT, "backstress": []})
    assert [v.name for v in isotropic.layout.variables] == ["p"]


def test_every_parameter_problem_is_reported_at_once(site, monkeypatch):
    lp.install_wheel(site, lp.SWIFT_PROJECT)
    lp.use_site(monkeypatch, site)
    with pytest.raises(UserLawError) as info:
        registry.get_law("SwiftJ2").resolve(
            {"E": -1.0, "nu": 0.3},
            PHYSICAL,
            {"sigma0": 0.0, "K": "abc", "n": 1.5, "extra": 1, "backstress": [{"C": -1.0}]},
        )
    assert info.value.errors == (
        "Elastic.E must be > 0; got -1.0",
        "Law.params has unknown key(s) ['extra']; expected "
        "['sigma0', 'K', 'n', 'p0', 'backstress']",
        "Law.params.sigma0 must be > 0.0; got 0.0",
        "Law.params.K must be a number; got the text 'abc'",
        "Law.params.n must be > 0.0 and <= 1.0; got 1.5",
        "Law.params.p0 is missing (strain shift; keeps dR finite at p = 0, 1)",
        "Law.params.backstress[1].C must be >= 0; got -1.0",
        "Law.params.backstress[1].gamma is missing",
    )


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (None, "must be a mapping"),
        ({"sigma0": 2e8, "Q": 1e8, "b": 1.0}, "backstress is missing"),
        ({"sigma0": 2e8, "Q": 1e8, "b": 1.0, "backstress": [{"C": 1.0, "gamma": 1.0}] * 5},
         "has 5 entries"),
        ({"sigma0": float("nan"), "Q": 1e8, "b": 1.0, "backstress": []}, "must be finite"),
        ({"sigma0": 10**400, "Q": 1e8, "b": 1.0, "backstress": []}, "outside the range of f64"),
        ({"sigma0": True, "Q": 1e8, "b": 1.0, "backstress": []}, "not a bool"),
    ],
)  # fmt: skip
def test_unusable_parameters_are_refused(site, monkeypatch, tmp_path, params, message):
    law = _voce_law(site, monkeypatch, tmp_path)
    with pytest.raises(UserLawError, match=message):
        law.resolve(ELASTIC, PHYSICAL, params)


def test_defaults_open_bounds_and_less_than(site, monkeypatch, tmp_path):
    parameters = [
        {"name": "sigma0", "units": "Pa", "min": 0.0, "min_open": True, "doc": "low"},
        {"name": "Q", "units": "Pa", "max": 1.0e9, "max_open": True, "doc": "high"},
        {"name": "b", "units": "1", "min": 0.0, "default": 25.0, "doc": "rate"},
    ]
    cases = [{"sigma0": 1.0e8, "Q": 2.0e8, "b": 10.0}, {"sigma0": 2.0e8, "Q": 3.0e8, "b": 5.0}]
    law = _voce_law(
        site, monkeypatch, tmp_path, parameters=parameters, less_than=[["sigma0", "Q"]], cases=cases
    )
    good = {"sigma0": "2.0e8", "Q": 3.0e8, "backstress": []}
    resolved = law.resolve(ELASTIC, PHYSICAL, good)
    assert resolved.law_row == (2.0e8, 3.0e8, 25.0) and resolved.params["b"] == 25.0
    with pytest.raises(UserLawError, match=r"Q must be < 1000000000.0; got 1000000000.0"):
        law.resolve(ELASTIC, PHYSICAL, {**good, "Q": 1.0e9})
    for q in (2.0e8, 1.0e8):
        with pytest.raises(UserLawError, match=r"sigma0 must be less than Law.params.Q"):
            law.resolve(ELASTIC, PHYSICAL, {**good, "Q": q})


@pytest.mark.parametrize("taken", ["backstress", "p", "X1"])
def test_a_parameter_cannot_take_a_name_of_the_j2_map(site, monkeypatch, tmp_path, taken):
    parameters = [{**p, "name": taken} if p["name"] == "b" else p for p in lp.VOCE["parameters"]]
    cases = [{taken if k == "b" else k: v for k, v in c.items()} for c in lp.VOCE["cases"]]
    project = lp.write_project(tmp_path / "p", parameters=parameters, cases=cases)
    lp.install_wheel(site, project)
    lp.use_site(monkeypatch, site)
    assert f"{taken!r} is a name NumerixWeave adds" in _refusal("PackagedVoce")


def test_the_structure_differs_between_packages_versions_code_and_p_max(tmp_path, monkeypatch):
    def structure(folder, params=None, **options):
        wheel = {k: options.pop(k) for k in ("version", "name") if k in options}
        project = lp.write_project(tmp_path / folder / "p", **options)
        lp.install_wheel(tmp_path / folder / "site", project, **wheel)
        with monkeypatch.context() as patch:
            lp.use_site(patch, tmp_path / folder / "site")
            values = {"sigma0": 2.0e8, "Q": 1.0e8, "b": 10.0, "backstress": []} | (params or {})
            return _resolve("PackagedVoce", values).structure

    base = structure("base")
    assert structure("same") == base
    assert structure("values", {"sigma0": 3.0e8, "Q": 0.0}) == base
    body = lp.VOCE["body"].replace("ti.exp(-z)\n", "ti.exp(-row[2] * p)\n")
    others = [
        structure("version", version="0.2.0"),
        structure("distribution", name="another-name"),
        structure("code", body=body),
        structure("p_max", p_max=3.0),
        structure("back", {"backstress": lp.BACKSTRESS}),
    ]
    assert len({base, *others}) == 6


def test_provenance_records_the_package_and_is_none_for_shipped_laws(site, monkeypatch):
    target = lp.install_wheel(site, lp.SWIFT_PROJECT)
    lp.use_site(monkeypatch, site)
    record = _resolve("SwiftJ2", SWIFT).provenance.as_dict()
    files = record.pop("files")
    assert record == {
        "target": "numerixweave-target/1",
        "revision": 1,
        "kind": "hardening/1",
        "item": "SwiftJ2",
        "item_version": "1",
        "licence": "MIT",
        "distribution": "nw-example-swift",
        "distribution_version": "0.1.0",
        "generator": "hand-written",
        "generator_version": "1",
    }
    assert sorted(files) == [
        "nw_target.json",
        "reference/swift.json",
        "spec/swift.yaml",
        "swift.py",
    ]
    for name, digest in files.items():
        assert hashlib.sha256((target / name).read_bytes()).hexdigest() == digest
    json.dumps(record)
    voce = {"sigma0": 2.0e8, "Q": 1.0e8, "b": 10.0, "backstress": []}
    assert _resolve("Chaboche", voce).provenance is None


# The device law

PATH = np.array(
    [[4.0e-4, -1.0e-4, -1.0e-4, 0.0, 0.0, 0.0]] * 10
    + [[0.0, 1.0e-4, -1.0e-4, 3.0e-4, -2.0e-4, 1.0e-4]] * 10
    + [[-6.0e-4, 2.0e-4, 1.0e-4, 0.0, 1.0e-4, 0.0]] * 10
)


@pytest.mark.parametrize("n_back", [0, 2])
def test_a_packaged_voce_radius_equals_chaboche(site, monkeypatch, tmp_path, n_back):
    _voce_law(site, monkeypatch, tmp_path)
    params = {"sigma0": 2.0e8, "Q": 1.0e8, "b": 10.0, "backstress": lp.BACKSTRESS[:n_back]}
    installed, shipped = _resolve("PackagedVoce", params), _resolve("Chaboche", params)
    a, b = run_strain_path(installed, PATH), run_strain_path(shipped, PATH)
    assert b.state[-1, 0] > 5.0e-3
    scale = np.abs(b.stress).max()
    assert np.abs(a.stress - b.stress).max() <= 1e-10 * scale
    assert np.abs(a.state[:, 0] - b.state[:, 0]).max() <= 1e-10 * b.state[-1, 0]
    assert np.abs(a.state[:, 1:] - b.state[:, 1:]).max(initial=0.0) <= 1e-10 * scale
    tangents = []
    for resolved in (installed, shipped):
        points = MaterialPoints(resolved)
        points.set_state(b.stress[15], b.state[15])
        tangents.append(points.evaluate(PATH[15], tangent=True).tangent[0])
    assert np.abs(tangents[0] - tangents[1]).max() <= 1e-10 * shipped.elastic_row[0]


def test_p_max_of_the_manifest_limits_the_law(site, monkeypatch, tmp_path):
    law = _voce_law(site, monkeypatch, tmp_path, p_max=0.01)
    params = {"sigma0": 2.0e8, "Q": 1.0e8, "b": 10.0, "backstress": []}
    resolved = law.resolve(ELASTIC, PHYSICAL, params)
    built = law.build(resolved, ti.f64)
    assert built.p_max == 0.01 and built.n_radius == 3 and built.resolved is resolved
    with pytest.raises(RuntimeError, match="domain error"):
        run_strain_path(resolved, np.tile([1.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0], (40, 1)))


def test_build_refuses_a_changed_file_f32_and_a_foreign_resolved_law(site, monkeypatch, tmp_path):
    law = _voce_law(site, monkeypatch, tmp_path)
    params = {"sigma0": 2.0e8, "Q": 1.0e8, "b": 10.0, "backstress": []}
    resolved = law.resolve(ELASTIC, PHYSICAL, params)
    with pytest.raises(LawPackageError, match="only f64"):
        law.build(resolved, ti.f32)
    with pytest.raises(LawPackageError, match="belongs to another description"):
        law.build(_resolve("Chaboche", params), ti.f64)


# A step whose q is R(p) of the packaged Voce law, 217 MPa. The changed file has 3 sigma0.
LARGE_STEP = np.array([0.02, -0.01, -0.01, 0.0, 0.0, 0.0])
_LINECACHE = {
    "untouched": lambda: None,
    "checked": linecache.checkcache,
    "cleared": linecache.clearcache,
}


def _q_mises(sigma):
    s = sigma - np.array([1, 1, 1, 0, 0, 0]) * sigma[:3].mean()
    return float(np.sqrt(1.5 * np.sum(s * s * [1, 1, 1, 2, 2, 2])))


@pytest.mark.parametrize("cache", list(_LINECACHE))
@pytest.mark.parametrize("when", ["before the first step", "before the tangent", "second build"])
def test_a_file_changed_after_the_check_has_no_effect(site, monkeypatch, tmp_path, cache, when):
    """Taichi reads the source again at every kernel compile. It must get the checked text."""
    law = _voce_law(site, monkeypatch, tmp_path)
    params = {"sigma0": 2.0e8, "Q": 1.0e8, "b": 10.0, "backstress": []}
    resolved = law.resolve(ELASTIC, PHYSICAL, params)
    points = MaterialPoints(resolved)
    if when != "before the first step":
        points.evaluate(LARGE_STEP)
    path = law.root / "law.py"
    text = path.read_text("utf-8")
    path.write_text(text.replace("R = row[0] +", "R = ti.f64(3.0) * row[0] +"))
    assert path.read_text("utf-8") != text
    _LINECACHE[cache]()
    if when == "second build":
        assert registry.get_law("PackagedVoce") is law
        points = MaterialPoints(resolved)
    result = points.evaluate(LARGE_STEP, tangent=when == "before the tangent")
    p = result.state[0, 0]
    assert result.accepted and p > 0.01
    radius = lp.VOCE["R"](p, 2.0e8, 1.0e8, 10.0)
    assert _q_mises(result.sigma[0]) == pytest.approx(radius, rel=1e-10)
    recorded = points.law.resolved.provenance.files["law.py"]
    assert recorded == hashlib.sha256(text.encode()).hexdigest()


def test_a_lost_source_is_an_error_and_not_the_file_on_disk(site, monkeypatch, tmp_path):
    law = _voce_law(site, monkeypatch, tmp_path)
    params = {"sigma0": 2.0e8, "Q": 1.0e8, "b": 10.0, "backstress": []}
    points = MaterialPoints(law.resolve(ELASTIC, PHYSICAL, params))
    (name,) = [m for m in sys.modules if m.startswith("_nw_law_nw_test_law_")
               and m.endswith(law.provenance.files["law.py"])]  # fmt: skip
    monkeypatch.delitem(sys.modules, name)
    linecache.clearcache()
    with pytest.raises(ti.TaichiCompilationError, match="Cannot find source code"):
        points.evaluate(LARGE_STEP)
