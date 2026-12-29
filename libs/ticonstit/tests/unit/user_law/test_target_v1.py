"""Static checks of ``numerixweave-target/1`` packages: schemas, validator, element tables.

None of these tests needs a Taichi runtime. The example packages live in
``tests/_fixtures/target_v1``; the broken ones are written by the script beside them.
"""

import ast
import copy
import hashlib
import importlib.util
import itertools
import json
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ticonstit.user_law import device_rules, element_table, target_package, target_schema
from ticonstit.user_law.target_package import check_package, find_manifest_dir

FIXTURES = Path(__file__).resolve().parents[2] / "_fixtures" / "target_v1"
GOOD = sorted(p for p in (FIXTURES / "good").iterdir() if p.is_dir())
VALIDATOR_MODULES = ("target_schema", "target_package", "device_rules", "element_table")


def _load_fixture_code():
    spec = importlib.util.spec_from_file_location(
        "target_v1_fixtures", FIXTURES / "make_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FIXTURE_CODE = _load_fixture_code()
BROKEN = sorted(FIXTURE_CODE.BROKEN)


@pytest.fixture(scope="module")
def broken(tmp_path_factory):
    target = tmp_path_factory.mktemp("broken")
    FIXTURE_CODE.build_broken(target)
    return target


# Example and broken packages


@pytest.mark.parametrize("project", GOOD, ids=lambda p: p.name)
def test_example_package_passes(project):
    assert check_package(project) == []
    assert check_package(find_manifest_dir(project)) == []


def test_every_kind_has_an_example():
    manifests = [json.loads((find_manifest_dir(p) / "nw_target.json").read_text()) for p in GOOD]
    kinds = {item["kind"] for manifest in manifests for item in manifest["items"]}
    assert kinds == {"hardening/1", "local_residual/1", "element/1"}


@pytest.mark.parametrize("name", BROKEN)
def test_broken_package(name, broken):
    expected = json.loads((broken / name / "expected.json").read_text())
    problems = [str(p) for p in check_package(broken / name)]
    # A defect that needs the device code evaluated must pass the static check.
    assert bool(problems) == (expected["detected_by"] == "static")
    assert len(problems) == len(expected["messages"]), problems
    for message in expected["messages"]:
        assert any(p.startswith(message) for p in problems), problems


def _assert_same_numbers(a, b, where):
    """Equal structure and text; numbers to 1e-9 of the largest one in their list, since
    mathematics libraries differ in the last digits between platforms."""
    if isinstance(a, dict):
        assert a.keys() == b.keys(), where
        for key in a.keys() - {"sha256"}:
            _assert_same_numbers(a[key], b[key], f"{where}.{key}")
    elif isinstance(a, list) and a and all(type(v) in (int, float) for v in a):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9 * np.abs(a).max(), err_msg=where)
    elif isinstance(a, list):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _assert_same_numbers(x, y, f"{where}[{i}]")
    else:
        assert a == (pytest.approx(b, rel=1e-9) if type(b) is float else b), where


def test_fixtures_match_their_generator(tmp_path):
    shutil.copytree(FIXTURES / "good", tmp_path / "good")
    for derived in (*tmp_path.rglob("reference/*.json"), *tmp_path.rglob("elements/*.json")):
        derived.unlink()
    FIXTURE_CODE.build_good(tmp_path)
    paths = [p.relative_to(FIXTURES) for p in (FIXTURES / "good").rglob("*.json")]
    assert len(paths) == 11
    for path in paths:
        stored, written = (json.loads((r / path).read_text()) for r in (FIXTURES, tmp_path))
        _assert_same_numbers(stored, written, path.name)


# Packages with one fault


def _package(tmp_path, base, change):
    """A copy of an example after ``change(root, manifest)``, with fresh hashes. A string
    returned by ``change`` replaces the manifest text."""
    project = tmp_path / "pkg"
    shutil.copytree(FIXTURES / "good" / base, project)
    root = find_manifest_dir(project)
    path = root / "nw_target.json"
    manifest = json.loads(path.read_text())
    text = change(root, manifest)
    for item in manifest["items"]:
        for rel in item.get("sha256", {}) if isinstance(item, dict) else ():
            if (root / rel).is_file():
                item["sha256"][rel] = hashlib.sha256((root / rel).read_bytes()).hexdigest()
    path.write_text(text if isinstance(text, str) else json.dumps(manifest))
    return project


def _set(*path_and_value):
    """Change the first item: ``_set("parameters", 1, "min", 2.0)``."""

    def change(root, manifest):
        *path, last, value = path_and_value
        _get(manifest["items"][0], path)[last] = value

    return change


def test_every_parameter_of_a_hardening_law_must_vary_between_the_cases(tmp_path):
    def problems(folder, **changes):
        def change(root, manifest):
            path = root / "reference/swift.json"
            document = json.loads(path.read_text())
            for case, values in zip(document["cases"], zip(*changes.values()), strict=False):
                parameters = case["parameters"] | dict(zip(changes, values, strict=True))
                p = np.array(case["p"])
                R, dR = FIXTURE_CODE.evaluator.swift(p, **parameters)
                case.update(parameters=parameters, R=R.tolist(), dR=dR.tolist())
            path.write_text(json.dumps(document))

        return [
            str(p) for p in check_package(_package(tmp_path / folder, "swift_hardening", change))
        ]

    message = "SwiftJ2: reference.cases: parameter {!r} has the values {}; it needs at least"
    (same,) = problems("same", K=(6.0e8, 6.0e8))
    assert same.startswith(message.format("K", [6.0e8]))
    # an exponent of 1 and a factor of 0 leave no trace of the parameter
    neutral = problems("neutral", n=(0.25, 1.0), K=(0.0, 6.0e8))
    assert len(neutral) == 2
    assert neutral[0].startswith(message.format("K", [0.0, 6.0e8]))
    assert neutral[1].startswith(message.format("n", [0.25, 1.0]))
    assert problems("different", n=(0.25, 0.3), K=(5.0e8, 6.0e8)) == []


def _write(rel, text):
    def change(root, manifest):
        (root / rel).write_bytes(text if isinstance(text, bytes) else text.encode())

    return change


def _replace(rel, old, new):
    def change(root, manifest):
        text = (root / rel).read_text()
        assert old in text
        (root / rel).write_text(text.replace(old, new))

    return change


def _reference(edit):
    def change(root, manifest):
        path = root / manifest["items"][0]["reference"]
        document = json.loads(path.read_text())
        edit(document["cases"])
        path.write_text(json.dumps(document))

    return change


def _text(old, new):
    return lambda root, manifest: json.dumps(manifest).replace(old, new)


def _rename(name):
    def change(root, manifest):
        manifest["items"][0]["name"] = name
        _replace("../../pyproject.toml", "SwiftJ2 =", f"{name} =")(root, manifest)
        _replace("reference/swift.json", '"SwiftJ2"', f'"{name}"')(root, manifest)

    return change


def _drop(rel):
    return lambda root, manifest: (root / rel).unlink()


def _link_loop(root, manifest):
    (root / "spec/swift.yaml").unlink()
    (root / "spec/swift.yaml").symlink_to("swift.yaml")


def _defaults(root, manifest):
    item = manifest["items"][0]
    for parameter, value in zip(item["parameters"], (5.0, 1.0, 0.5, 0.01), strict=True):
        parameter["default"] = value
    item["less_than"] = [["sigma0", "K"]]


def _every_case(**values):
    return lambda cases: [case.update(copy.deepcopy(values)) for case in cases]


def _cumulative(cases):
    cases[0]["R"][5], cases[0]["R"][6] = cases[0]["R"][6], cases[0]["R"][5]


def _shear_free(cases):
    for case in cases:
        for step in case["d_eps"]:
            step[3:] = [0.0, 0.0, 0.0]


def _same_sense(cases):
    for case in cases:
        case["d_eps"] = [[abs(v) for v in step] for step in case["d_eps"]]


S, R = "swift_hardening", "swift_residual"
PACKAGE_FAULTS = [
    # Files that cannot be read as intended
    ("overflow", S, _text('"max": 1.0', '"max": 1e999'),
     "SwiftJ2: parameters[2].max: the number is outside the range of f64"),
    ("huge integer", S, _set("p_max", 10**400), "SwiftJ2: p_max: the number is outside"),
    ("digits", S, _text('"revision": 1', '"revision": ' + "1" * 5000),
     "nw_target.json: an integer has too many digits"),
    ("nesting", S, lambda r, m: "[" * 200000, "nw_target.json: nested too deeply"),
    ("duplicate key", S, lambda r, m: '{"target": 1, "target": 2}',
     "nw_target.json: duplicate key 'target'"),
    ("NaN", S, _text('"max": 1.0', '"max": NaN'), "nw_target.json: NaN is not a JSON number"),
    ("not UTF-8", S, _write("spec/swift.yaml", b"\xff"),
     "SwiftJ2: spec: file 'spec/swift.yaml' is not UTF-8"),
    ("CR", S, _write("spec/swift.yaml", b"a: 1\r\n"), "SwiftJ2: spec: file 'spec/swift.yaml' has CR"),
    ("item is a number", S, lambda r, m: m["items"].append(7),
     "items[1]: (item): expected object, got number"),
    ("name is a list", S, _set("name", ["a"]), "items[0]: name: expected string, got array"),
    ("trailing newline", S, _set("version", "1\n"),
     'SwiftJ2: version: "1\\n" has the wrong form; expected letters, digits and . _ + -'),
    ("link loop", S, _link_loop, "SwiftJ2: spec: file 'spec/swift.yaml' is missing, unreadable or"),
    ("deep device code", S, _write("swift.py", "x = " + "-" * 100000 + "1\n"),
     "SwiftJ2: device: swift.py:1: an expression is nested too deeply"),
    # Package layout and names
    ("code in __init__", S, _write("__init__.py", "import os\n"),
     "nw_target.json: __init__.py: must be empty"),
    ("no __init__", S, _drop("__init__.py"), "nw_target.json: __init__.py: is missing"),
    ("no pyproject", S, _drop("../../pyproject.toml"), "nw_target.json: pyproject.toml: is missing"),
    ("broken pyproject", S, _write("../../pyproject.toml", "[project"),
     "nw_target.json: pyproject.toml: cannot be read"),
    ("wrong entry point", S, _replace("../../pyproject.toml", '"nw_example_swift"', '"other"'),
     'SwiftJ2: pyproject.toml [project.entry-points."numerixweave.laws"]: needs the line '
     'SwiftJ2 = "nw_example_swift"'),
    ("extra entry point", S,
     _replace("../../pyproject.toml", "SwiftJ2 =", 'Other = "x"\nSwiftJ2 ='),
     'nw_target.json: pyproject.toml [project.entry-points."numerixweave.laws"]: \'Other\' is not'),
    ("unused file", S, _write("extra.py", "x = 1\n"),
     "nw_target.json: extra.py: is not the device file of any item"),
    ("empty spec", S, _write("spec/swift.yaml", " \n"), "SwiftJ2: spec: file 'spec/swift.yaml' is empty"),
    ("reserved name", S, _rename("Chaboche"), "Chaboche: name: 'Chaboche' is one of NumerixWeave's own"),
    ("keyword name", S, _rename("class"), "class: name: 'class' is a Python keyword"),
    ("keyword parameter", R, _set("state", 0, "name", "lambda"),
     "J2SwiftResidual: state: 'lambda' is a Python keyword"),
    ("shared name", R, _set("state", 0, "name", "K"),
     "J2SwiftResidual: state: 'K' is also a parameter"),
    ("defaults", S, _defaults, "SwiftJ2: less_than[0]: the default of 'sigma0' must be below that of 'K'"),
    # Reference files
    ("p not increasing", S, _reference(lambda c: c[0]["p"].__setitem__(3, c[0]["p"][2])),
     "SwiftJ2: reference.cases[0].p: must increase strictly from 0 to p_max = 10.0"),
    ("p misses p_max", S, _reference(lambda c: c[0]["p"].__setitem__(-1, 9.0)),
     "SwiftJ2: reference.cases[0].p: must increase strictly from 0 to p_max = 10.0"),
    ("R falls", S, _reference(_cumulative), "SwiftJ2: reference.cases[0].R: falls between p[5] and p[6]"),
    ("dR in other units", S, _reference(lambda c: c[0].update(dR=[v * 1e-6 for v in c[0]["dR"]])),
     "SwiftJ2: reference.cases[0].dR: is 15860.6 at p[0]"),
    ("same case twice", S, _reference(lambda c: c.__setitem__(1, c[0])),
     "SwiftJ2: reference.cases[1]: has the same input as cases[0]"),
    ("zero tangent", R, _reference(lambda c: c[1]["tangent"][0].update(C=[[0.0] * 6] * 6)),
     "J2SwiftResidual: reference.cases[1].tangent[0].C: is zero"),
    ("state never changes", R, _reference(lambda c: c[2].update(state=[[0.0]] * 24)),
     "J2SwiftResidual: reference.cases[2].state: never changes"),
    ("no uniaxial path", R, _reference(lambda c: c[0]["d_eps"][3].__setitem__(4, 1e-5)),
     "J2SwiftResidual: reference.cases: no case is a uniaxial path"),
    ("no reversal", R, _reference(_same_sense), "J2SwiftResidual: reference.cases: no case is a reversal"),
    ("no turning path", R, _reference(_shear_free),
     "J2SwiftResidual: reference.cases: no case is a path with all six strain components"),
]  # fmt: skip


@pytest.mark.parametrize("base,change,message", [f[1:] for f in PACKAGE_FAULTS],
                         ids=[f[0] for f in PACKAGE_FAULTS])  # fmt: skip
def test_package_fault_is_reported(tmp_path, base, change, message):
    problems = [str(p) for p in check_package(_package(tmp_path, base, change))]
    assert [p for p in problems if p.startswith(message)], problems


def test_missing_manifest_is_a_problem_not_an_exception(tmp_path):
    assert "no single nw_target.json" in str(check_package(tmp_path)[0])


def test_unnamed_items_are_not_duplicates(tmp_path):
    def change(root, manifest):
        manifest["items"] = [{"kind": "element/1"}, {"kind": "element/1"}]

    problems = [str(p) for p in check_package(_package(tmp_path, "solid_elements", change))]
    assert "items[1]: name: missing" in problems
    assert not any("also used" in p for p in problems)


def test_a_residual_reference_must_vary_every_parameter(tmp_path):
    def same_parameters(cases):
        for case in cases:
            case["parameters"] = dict(cases[0]["parameters"])

    problems = [str(p) for p in check_package(_package(tmp_path, R, _reference(same_parameters)))]
    assert problems and all("needs at least two different ones" in p for p in problems), problems
    assert any("parameter 'sigma0'" in p for p in problems)


def test_integral_floats_count_as_integers(tmp_path):
    def change(root, manifest):
        manifest["revision"] = 1.0
        manifest["items"][0]["n_unknowns"] = 1.0
        _reference(lambda c: c[0]["tangent"][1].update(step=4.0))(root, manifest)

    assert check_package(_package(tmp_path, R, change)) == []


def _second_item(cls):
    def change(root, manifest):
        first = manifest["items"][0]
        manifest["items"].append(
            {**copy.deepcopy(first), "name": "Second", "device": f"swift.py:{cls}"}
        )
        document = json.loads((root / first["reference"]).read_text())
        (root / "reference/second.json").write_text(json.dumps({**document, "item": "Second"}))
        second = manifest["items"][1]
        second["reference"] = "reference/second.json"
        second["sha256"]["reference/second.json"] = second["sha256"].pop("reference/swift.json")
        _replace("../../pyproject.toml", "SwiftJ2 =", 'Second = "nw_example_swift"\nSwiftJ2 =')(
            root, manifest
        )
        if cls != "SwiftRadius":
            text = (root / "swift.py").read_text()
            body = text[text.index("@ti.data_oriented") :]
            (root / "swift.py").write_text(f"{text}\n\n{body.replace('SwiftRadius', cls)}")

    return change


def test_two_items_may_share_a_file_but_not_a_class(tmp_path):
    assert check_package(_package(tmp_path / "a", S, _second_item("SecondRadius"))) == []
    problems = check_package(_package(tmp_path / "b", S, _second_item("SwiftRadius")))
    assert [p.message for p in problems] == [
        "swift.py:SwiftRadius also belongs to items[0]; one class per item"
    ]


def test_all_problems_are_reported_at_once(tmp_path):
    def change(root, manifest):
        item = manifest["items"][0]
        item["colour"] = "red"
        del item["parameters"][0]["units"]
        item["parameters"][2]["doc"] = 3
        manifest["generator"]["date"] = "today"

    project = _package(tmp_path, S, change)
    assert sorted(str(p) for p in check_package(project)) == [
        "SwiftJ2: colour: unknown key",
        "SwiftJ2: parameters[0].units: missing",
        "SwiftJ2: parameters[2].doc: expected string, got number",
        "nw_target.json: generator.date: unknown key",
    ]
    with pytest.raises(target_package.PackageError, match=r"4 problem\(s\)"):
        target_package.require_valid(project)


def test_semantic_problems_name_item_and_key(tmp_path):
    def change(root, manifest):
        item = manifest["items"][0]
        item["parameters"][1]["default"] = -1.0
        item["parameters"][2]["min"] = 2.0
        item["less_than"] = [["sigma0", "T_melt"]]
        item["sha256"]["extra.txt"] = "0" * 64

    assert sorted(str(p) for p in check_package(_package(tmp_path, S, change))) == [
        "SwiftJ2: less_than[0]: 'T_melt' is not a parameter",
        "SwiftJ2: parameters[1].default: -1.0 is outside the range of 'K'",
        "SwiftJ2: parameters[2]: empty range for 'n': min 2.0, max 1.0",
        "SwiftJ2: reference.cases[0].parameters.n: 0.25 is outside the parameter's range",
        "SwiftJ2: reference.cases[1].parameters.n: 0.5 is outside the parameter's range",
        "SwiftJ2: sha256: hash for 'extra.txt', which the item does not use",
    ]


def test_reserved_element_names_are_those_of_tifem():
    schema = Path(__file__).resolve().parents[5] / (
        "apps/tifem/src/tifem/Sim_managers/config/schema.py"
    )
    if not schema.is_file():
        pytest.skip("tifem is not in this checkout")
    names = re.search(r"element_type: Literal.*?enum=(\[[^]]*\])", schema.read_text(), re.DOTALL)
    # wedge6 is a cell without a built-in element, so a table may have its name
    built_in = set(ast.literal_eval(names[1])) - {"wedge6"}
    assert built_in == target_package.RESERVED_NAMES["elements"]


# The validator without jsonschema and without a Taichi runtime


def test_validator_modules_import_only_stdlib_and_numpy():
    allowed = set(sys.stdlib_module_names) | {"numpy"}
    source = Path(target_package.__file__).parent
    for name in VALIDATOR_MODULES:
        tree = ast.parse((source / f"{name}.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                roots = [node.module.split(".")[0]]
            else:
                continue
            assert set(roots) <= allowed, (name, roots)


def test_check_runs_without_a_taichi_runtime():
    """In a fresh process, which also shows the registry without entries of other tests."""
    code = (
        "import sys\n"
        "from functools import reduce\n"
        "import taichi as ti\n"
        "from ticonstit import registry\n"
        "from ticonstit.user_law import device_rules, target_package\n"
        f"assert target_package.check_package({str(GOOD[0])!r}) == []\n"
        "assert ti.lang.impl.get_runtime().prog is None\n"
        "assert 'jsonschema' not in sys.modules\n"
        "names = set(registry.list_law_names())\n"
        "for kind in registry.list_kinds():\n"
        "    names |= set(registry.list_laws(kind))\n"
        "assert names == target_package.RESERVED_NAMES['laws'], names\n"
        "for name in device_rules.ALLOWED_TI:\n"
        "    reduce(getattr, name.split('.'), ti)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.parametrize("name", sorted(target_schema.SCHEMA_FILES))
def test_schema_uses_only_interpreted_keywords(name):
    assert target_schema.load_schema(name)["$schema"].endswith("2020-12/schema")


def test_unsupported_keyword_is_refused():
    with pytest.raises(target_schema.SchemaKeywordError):
        target_schema._check_keywords({"type": "object", "properties": {"a": {"oneOf": []}}})


# Schema and validator accept and refuse the same documents


def _documents(broken):
    """(schema name, document) for every manifest, table and reference in the fixtures."""
    out = []
    for project in [*GOOD, *(broken / name for name in BROKEN)]:
        root = find_manifest_dir(project)
        manifest = json.loads((root / "nw_target.json").read_text())
        out.append(("manifest", manifest))
        for item in manifest.get("items", []):
            if "table" in item:
                out.append(("element_table", json.loads((root / item["table"]).read_text())))
            elif "reference" in item and item.get("kind") in ("hardening/1", "local_residual/1"):
                document = json.loads((root / item["reference"]).read_text())
                out.append((f"reference/{item['kind']}", document))
    return out


def _paths(value, path=()):
    yield path, value
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _paths(child, (*path, key))
    elif isinstance(value, list) and value:
        yield from _paths(value[0], (*path, 0))
        if len(value) > 1:
            yield from _paths(value[-1], (*path, len(value) - 1))


def _get(document, path):
    for part in path:
        document = document[part]
    return document


def _clone(document):
    return json.loads(json.dumps(document))


_REPLACEMENTS = ["text", "text\n", 7, 2.5, -1.0, 0, True, None, [], {}, "hardening/2", 1e300, 1.0]


def _mutations(document, rng, limit):
    """Up to ``limit`` copies of ``document``, each with one key added or removed, one
    array cut short or one value replaced."""
    changes = []
    for path, value in _paths(document):
        if isinstance(value, dict):
            changes.append(("add", path, None))
            changes.extend(("remove", path, key) for key in value)
        if isinstance(value, list):
            changes.extend(("cut", path, size) for size in (0, 1))
        if path:
            changes.extend(("replace", path, r) for r in rng.sample(_REPLACEMENTS, 4))
    out = []
    for op, path, arg in rng.sample(changes, min(limit, len(changes))):
        changed = _clone(document)
        if op == "add":
            _get(changed, path)["zz_unknown"] = 1
        elif op == "remove":
            del _get(changed, path)[arg]
        elif op == "cut":
            del _get(changed, path)[arg:]
        else:
            _get(changed, path[:-1])[path[-1]] = _clone(arg)
        out.append(changed)
    return out


def _shrink(name, document):
    """A shorter copy of an element table or reference file, still conforming, so that
    the mutations below stay cheap to validate."""
    document = copy.deepcopy(document)
    if name == "element_table":
        for rule in document["rules"].values():
            for key in ("points", "weights", "N", "dN"):
                del rule[key][2:]
    elif name == "reference/local_residual/1":
        del document["cases"][3:]
        for case in document["cases"]:
            del case["tangent"][5:]
            for key in ("dt", "d_eps", "sigma", "state"):
                del case[key][20:]
    return document


def test_schema_and_validator_agree(broken):
    jsonschema = pytest.importorskip("jsonschema")
    rng = random.Random(20261224)
    accepted = refused = 0
    unique = {json.dumps(d, sort_keys=True): (n, d) for n, d in _documents(broken)}
    for name, document in unique.values():
        schema = target_schema.load_schema(name)
        reference = jsonschema.Draft202012Validator(schema)
        for candidate in [document, *_mutations(_shrink(name, document), rng, 120)]:
            ours = not target_schema.validate(candidate, name)
            theirs = reference.is_valid(candidate)
            assert ours == theirs, (name, ours, theirs, json.dumps(candidate)[:400])
            accepted += ours
            refused += not ours
    assert accepted > 50 and refused > 500


def test_schemas_are_valid_draft_2020_12():
    jsonschema = pytest.importorskip("jsonschema")
    for name in target_schema.SCHEMA_FILES:
        jsonschema.Draft202012Validator.check_schema(target_schema.load_schema(name))


def test_no_pattern_accepts_a_trailing_newline():
    def patterns(node):
        if isinstance(node, dict):
            if isinstance(node.get("pattern"), str):
                yield node
            for child in node.values():
                yield from patterns(child)

    found = [p for n in target_schema.SCHEMA_FILES for p in patterns(target_schema.load_schema(n))]
    assert len(found) >= 9
    for node in found:
        assert node["pattern"].endswith("$(?!\\n)") and node["description"]


# Device rules

HEADER = "# SPDX-License-Identifier: MIT\nimport taichi as ti\n"
IMPORT_OPS = "from ticonstit.user_law import ops\n"


def _rules(body="R = row[0] + row[1] * p", *, header=HEADER, top="", extra="", args="self, p, row",
           result="return R, row[1]"):  # fmt: skip
    """Messages for a law with four parameters whose ``radius`` has this body."""
    lines = "".join(f"        {line}\n" for line in [*body.split("\n"), result] if line)
    text = (
        f"{header}{top}\n\n"
        f"@ti.data_oriented\nclass Law:\n{extra}"
        f"    @ti.func\n    def radius({args}):\n{lines}"
    )
    problems = device_rules.check_device_source(
        text, "law.py", "MIT", "Law", "hardening/1", n_row=4
    )
    return [p.message for p in problems]


HELPER = "    @ti.func\n    def _h(self, a, b):\n        return a * b\n\n"
PAIR = "    @ti.func\n    def _h(self, a):\n        flag = 0\n        if a > 0:\n            flag = 1\n        return a, flag\n\n"
ACCEPTED = {
    "plain": {},
    "private helper": {"body": "R = row[0] + self._h(p, row[1])", "extra": HELPER},
    "tuple return": {"body": "a, flag = self._h(p)\nR = row[0] + flag * a", "extra": PAIR},
    "flag from a helper": {
        "body": "flag = 0\n_, flag = self._h(p)\nR = row[0] + flag * p", "extra": PAIR},
    "module helper": {
        "body": "R = row[0] + twice(p)",
        "top": "\n" "@ti.func\ndef twice(a):\n    return ti.f64(2.0) * a\n"},
    "static loop": {"body": "R = row[0]\nfor i in ti.static(range(1, 3)):\n    R += row[i] * p"},
    "integer flag": {
        "body": "flag = 0\nif p > row[0]:\n    flag = 1\nR = row[0] + flag * p"},
    "negative constants": {"body": "R = row[0] + ti.f64(-1.5) - ti.f64(2.5) + -ti.f64(1.0e-8)"},
    "comprehension": {"body": "v = ti.Vector([row[i] * p for i in range(3)])\nR = v[2]"},
    "conditional": {"body": "R = p if p > 0 else ti.max(ti.f64(0.0), row[0])"},
    "pow": {"body": "R = row[0] + pow(p, row[1]) + p ** row[2]"},
    "integer constants": {
        "body": "v = V(ti.f64(0.0))\nv[N - 1] = p\nR = v[LAST] + row[self.k]",
        "top": "N = 3\nLAST = N - 1\nV = ti.types.vector(N, ti.f64)\n",
        "extra": "    def __init__(self):\n        self.k = 2\n\n"},
    "matrices": {
        "body": "A = ti.Matrix.zero(ti.f64, 2, 2)\nA[1, 0] = p\nb = A @ ti.Vector([p, row[0]])\n"
        "R = b[1] + b.dot(b) + ti.sqrt(p)"},
    "annotations": {"args": "self, p: ti.f64, row: ti.types.vector(4, ti.f64)"},
    "docstring": {"body": '"""Radius with 1.5 in the text."""\nR = row[0]'},
    "ops": {"body": "R = ops.trace(ops.dev(ti.Vector.zero(ti.f64, 6)))", "top": IMPORT_OPS},
    "ops as module": {"top": "import ticonstit.user_law.ops as o\n"},
    "ops by name": {
        "body": "R = q_mises(ti.Vector.zero(ti.f64, 6))",
        "top": "from ticonstit.user_law.ops import q_mises\n"},
}  # fmt: skip


@pytest.mark.parametrize("law", ACCEPTED.values(), ids=ACCEPTED)
def test_device_rules_accept(law):
    assert _rules(**law) == []


QUOTIENT = "a quotient of integers is evaluated in the default precision"
CUT = "starts as an integer, so this real value would be cut"
TOP = "is not an integer constant or a ti.types vector or matrix; move a real constant into"
INIT = "Law.__init__ may only set self.<name> to an integer constant"
FIRST_LINE = "first line must be '# SPDX-License-Identifier: MIT'"
REFUSED = [
    # Constants and precision
    ({"body": "R = row[0] * p * 1.5"}, "bare floating constant 1.5; write ti.f64(1.5)"),
    ({"body": "R = row[0] * (1 / 3)"}, QUOTIENT),
    ({"body": "R = row[0]\nfor i in range(3):\n    R += p * (i / 3)"}, QUOTIENT),
    ({"body": "R = row[0] * 2 ** -1"}, "a negative power of an integer is evaluated in the default"),
    ({"body": "R = row[0] * ti.sqrt(2)"}, "ti.sqrt of integers is evaluated in the default precision"),
    ({"body": "R = float(p)"}, "float() is the default precision; use ti.f64(...)"),
    ({"body": "R = ti.f32(p)"}, "'ti.f32' is not allowed in device code; real values are ti.f64"),
    ({"body": "x: ti.f16 = p\nR = x"}, "ti.f16 is not allowed as a type; use ti.f64 or ti.i32"),
    ({"body": "R = ti.cast(p, ti.f32)"}, "ti.f32 is not allowed as a type"),
    ({"body": "R = ti.cast(p, float)"}, "float is not allowed as a type"),
    ({"top": "V = ti.types.vector(2, ti.f32)\n"}, "ti.f32 is not allowed as a type"),
    ({"body": "R = row[0] * ti.math.pi"}, "'ti.math.pi' is not allowed in device code; write the number"),
    ({"body": "R = 0\nR += row[0] + p"}, f"'R' {CUT}"),
    ({"body": "R = 0\nR += self._h(p, p)", "extra": HELPER}, f"'R' {CUT}"),
    ({"body": "R = 0", "result": "return row[0], R"}, "Law.radius: dR must be f64"),
    ({"body": "R = row[0] + row[1] * p ** 2"}, "integer power 2 written with '**'"),
    ({"body": "R = row[0] + row[1] * p ** ti.f64(3.0)"}, "integer power 3.0 written with '**'"),
    ({"top": "THIRD = 1 / 3\n"}, f"'THIRD' {TOP}"),
    ({"top": "C = ti.f64(0.1)\n"}, f"'C' {TOP}"),
    # Module level and class
    ({"top": "F = getattr(ti, 'field')(ti.f64, 3)\n"}, f"'F' {TOP}"),
    ({"top": "t = ti\n"}, f"'t' {TOP}"),
    ({"top": "if True:\n    import os\n"}, "module level allows only"),
    ({"top": "class Other:\n    pass\n"}, "class 'Other' belongs to no item of the manifest"),
    ({"top": "N = 1\nN = 2\n"}, "'N' is defined twice at module level"),
    ({"extra": "    scale = 3\n"}, "class 'Law' may hold only methods, no values"),
    ({"extra": "    def __init__(self):\n        self.c = ti.f64(0.1)\n"}, INIT),
    ({"extra": "    def __init__(self):\n        print('x')\n"}, INIT),
    ({"extra": "    def __init__(self, a):\n        pass\n"}, "Law.__init__ must take only self"),
    ({"extra": HELPER.replace("    @ti.func\n", "")}, "Law._h must be decorated with @ti.func"),
    ({"top": "def h(a):\n    return b\n"}, "name 'b' is used but never assigned (missing temporary)"),
    ({"header": HEADER.replace("MIT", "GPL-3.0-only")}, FIRST_LINE),
    ({"header": "import taichi as ti\n"}, FIRST_LINE),
    ({"header": HEADER.replace("\n", "\n# coding: utf-7\n", 1)}, "an encoding line is not allowed"),
    ({"header": HEADER.replace(" as ti", "")}, "forbidden import 'taichi'"),
    ({"top": "from __future__ import annotations\n"}, "'from __future__' is not allowed"),
    ({"top": "import numpy as np\n"}, "forbidden import 'numpy as np'"),
    ({"top": "from ticonstit.user_law.ops import _x\n"}, "forbidden import 'ticonstit.user_law.ops._x'"),
    # Names
    ({"body": "R = ti.field(ti.f64, 1)"}, "'ti.field' is not allowed in device code"),
    ({"body": "R = ti.random(ti.f64)"}, "'ti.random' is not allowed in device code"),
    ({"body": "t = ti\nR = p"}, "'ti' is used as a value"),
    ({"body": "f = ti.sqrt\nR = p"}, "'ti.sqrt' is used as a value"),
    ({"body": "f = ops\nR = p", "top": IMPORT_OPS}, "'ops' is used as a value"),
    ({"body": "R = ops.ti.nw.f(p)", "top": IMPORT_OPS}, "ops has no function 'ti.nw.f'"),
    ({"body": "R = p\nprint(R)"}, "call of 'print' is not allowed; call only"),
    ({"body": "R = q"}, "name 'q' is used but never assigned (missing temporary)"),
    ({"body": "if p > 0:\n    t = p\nR = t"}, "name 't' is used before it is assigned in this block"),
    ({"body": "R = row._data"}, "private name 'row._data' is not allowed"),
    # Statements
    ({"body": "R = p\nwhile R > row[0]:\n    R = R - row[1]"}, "'while' is not allowed"),
    ({"body": "for i in range(3):\n    break\nR = p"}, "'break' is not allowed"),
    ({"body": "for i in range(3):\n    continue\nR = p"}, "'continue' is not allowed"),
    ({"body": "R = p\nraise ValueError()"}, "'raise' is not allowed"),
    ({"body": "from taichi import nw\nR = p"}, "'import inside a function' is not allowed"),
    ({"body": "if p > 0:\n    return p, p\nR = p"}, "'return' inside a loop or branch"),
    ({"body": "R, _ = self.radius(p, row)"}, "Law.radius calls itself (recursion)"),
    # Interface
    ({"args": "self, p"}, "Law.radius takes 1 arguments after self, needs 2: p, row"),
    ({"args": "self, p, row=3"}, "Law.radius must not have default arguments"),
    ({"args": "self, p, row, *, q"}, "Law.radius may take only plain positional arguments"),
    ({"result": ""}, "Law.radius must end with 'return' and its results"),
    ({"result": "return R"}, "Law.radius returns 1 values, needs 2: R, dR"),
    ({"result": "return row, R"}, "Law.radius: R is a vector of 4, needs a scalar"),
    ({"body": "R = self.h(p)"}, "'self.h' does not exist"),
    ({"body": "R = self.c"}, "'self.c' does not exist"),
    ({"body": "R = self._h(p)", "extra": HELPER}, "self._h takes 2 arguments, got 1"),
    ({"body": "R = ops.no_such(p)", "top": IMPORT_OPS}, "ops has no function 'no_such'; it has trace"),
    ({"body": "R = ops.trace(p, p)", "top": IMPORT_OPS}, "ops.trace takes 1 arguments, got 2"),
    ({"body": "R = ops.trace(row)", "top": IMPORT_OPS}, "argument 0 of ops.trace is a vector of 4"),
    ({"body": "R = row[4]"}, "index 4 in 'row[4]' is outside; the size is 4"),
    ({"body": "R = row[-1]"}, "index -1 in 'row[-1]' is outside; the size is 4"),
    ({"body": "R = row\nR = p"}, "'R' is a vector of 4 and is set to a scalar"),
]  # fmt: skip


@pytest.mark.parametrize("law,message", REFUSED, ids=[m[:50] for _, m in REFUSED])
def test_device_rules_refuse(law, message):
    problems = _rules(**law)
    assert any(p.startswith(message) for p in problems), problems


@pytest.mark.parametrize(
    "sizes,old,new,message",
    [
        ({"n_unknowns": 5}, "", "", "J2SwiftResidual.guess: x is a vector of 1, needs a vector of 5"),
        ({"n_state": 7}, "", "", "J2SwiftResidual.finish: s_new is a vector of 1, needs a vector of 7"),
        ({}, "self.radius(s[0],", "self.radius(s[1],", "index 1 in 's[1]' is outside; the size is 1"),
        ({}, "def bounds", "def limits", "J2SwiftResidual.bounds is missing; local_residual/1 needs"),
        ({}, "return sigma, active", "return sigma", "J2SwiftResidual.trial returns 1 values, needs 2"),
        ({}, "return r_eps, s_x,", "return r_eps, r_eps,",
         "J2SwiftResidual.tangent_parts: s_x is a 1x6 matrix, needs a 6x1 matrix"),
    ],
)  # fmt: skip
def test_device_rules_follow_the_sizes_of_a_residual_law(sizes, old, new, message):
    text = (find_manifest_dir(FIXTURES / "good" / R) / "j2_swift.py").read_text()
    assert old in text
    problems = device_rules.check_device_source(
        text.replace(old, new), "j2_swift.py", "MIT", "J2SwiftResidual", "local_residual/1",
        **{"n_row": 4, "n_state": 1, "n_unknowns": 1, **sizes},
    )  # fmt: skip
    assert message in "\n".join(p.message for p in problems)


def test_device_file_is_not_imported(tmp_path):
    marker = tmp_path / "imported"
    change = _replace("swift.py", "import taichi as ti\n",
                      f"import taichi as ti\nopen({str(marker)!r}, 'w')\n")  # fmt: skip
    assert check_package(_package(tmp_path, S, change))
    assert not marker.exists()


# Element tables


def _table(name):
    root = find_manifest_dir(FIXTURES / "good" / "solid_elements")
    return json.loads((root / "elements" / f"{name}.json").read_text())


def _rule(table, points, weights, exact_degree):
    N, dN = element_table.shape_functions(table, points)
    return {"points": np.asarray(points).tolist(), "weights": list(weights), "N": N.tolist(),
            "dN": dN.tolist(), "exact_degree": exact_degree}  # fmt: skip


def _quadratic(name):
    """The 20-node hex or the 10-node tet, in VTK's node order."""
    cell, n = {"hex20": ("hex", 20), "tet10": ("tet", 10)}[name]
    known = element_table.CELL_TYPES[cell, n]
    if cell == "hex":
        corners, edges = 8, element_table._HEX_EDGES
        faces = [f["nodes"] for f in _table("hex8_table")["faces"]]
        x, w = np.polynomial.legendre.leggauss(3)
        points = list(itertools.product(x, repeat=3))
        weights, degree = [float(np.prod(v)) for v in itertools.product(w, repeat=3)], 5
    else:
        corners, edges = 4, element_table._TET_EDGES
        faces = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]
        a, b = (5 - 5**0.5) / 20, (5 + 3 * 5**0.5) / 20
        points, weights, degree = [(a, a, a), (b, a, a), (a, b, a), (a, a, b)], [1 / 24] * 4, 2
    middle = {frozenset(e): corners + i for i, e in enumerate(edges)}
    table = {
        "cell": cell,
        "node_coords": known.vtk_nodes.tolist(),
        "basis": [list(e) for e in sorted(known.basis)],
        "faces": [
            {"type": {3: "tri6", 4: "quad8"}[len(f)],
             "nodes": f + [middle[frozenset((f[i], f[(i + 1) % len(f)]))] for i in range(len(f))]}
            for f in faces
        ],
        "edges": [[a, b, corners + i] for i, (a, b) in enumerate(edges)],
        "vtk": {"cell_type": known.vtk, "permutation": list(range(n))},
        "abaqus": {"cell_type": known.abaqus, "permutation": list(range(n))},
    }  # fmt: skip
    rule = _rule(table, points, weights, degree)
    return {**table, "rules": {"stiffness": rule, "mass": rule}}


@pytest.mark.parametrize("name", ["hex20", "tet10"])
def test_quadratic_tables_pass(name):
    table = _quadratic(name)
    assert target_schema.validate(table, "element_table") == []
    assert element_table.check_table(table) == []


@pytest.mark.parametrize("name", ["hex8_table", "wedge6"])
def test_recomputed_shape_functions_match_closed_form(name):
    evaluator = FIXTURE_CODE.evaluator
    shape = {"hex8_table": evaluator.hex8_shape, "wedge6": evaluator.wedge6_shape}[name]
    points = np.random.default_rng(1).uniform(0.05, 0.45, (10, 3))
    N, dN = element_table.shape_functions(_table(name), points)
    for q, point in enumerate(points):
        N_ref, dN_ref = shape(point)
        np.testing.assert_allclose(N[q], N_ref, atol=1e-14)
        np.testing.assert_allclose(dN[q], dN_ref, atol=1e-14)


def _set_rule(points, weights, degree):
    return lambda t: t["rules"].update(stiffness=_rule(t, points, weights, degree))


def _other_basis(table):
    table["basis"][4] = [3, 1, 0]
    for name, r in table["rules"].items():
        table["rules"][name] = _rule(table, r["points"], r["weights"], r["exact_degree"])


def _linear_faces(table):
    for face in table["faces"]:
        face.update(type="quad4", nodes=face["nodes"][:4])


CUBE = list(itertools.product((-1.3, 1.3), repeat=3))
INSCRIBED_TET = [{"type": "tri3", "nodes": f} for f in ([7, 2, 0], [2, 5, 0], [5, 7, 0], [7, 5, 2])]
TABLE_FAULTS = [
    ("hex8_table", _set_rule([[0.0, 0.0, 0.0]], [8.0], 1), "rules.stiffness",
     "the stiffness has 18 zero-energy modes; six rigid-body modes are expected"),
    ("hex8_table", _set_rule(CUBE, [1.0] * 8, 1), "rules.stiffness.points",
     "point 0 at [-1.3, -1.3, -1.3] lies outside the hex"),
    ("wedge6", lambda t: t["rules"]["mass"].update(exact_degree=3), "rules.mass.exact_degree",
     "the rule is not exact for"),
    ("hex8_table", lambda t: t["rules"]["mass"]["weights"].__setitem__(0, 1.5),
     "rules.mass.weights", "sum to 8.5, the cell volume is 8.0"),
    ("hex8_table", _other_basis, "basis",
     "is not the basis of the 8-node hex: [(3, 1, 0)] instead of [(1, 1, 0)]"),
    ("wedge6", lambda t: t["edges"].pop(0), "edges",
     "the edge with corners [0, 1] of the wedge is missing"),
    ("wedge6", lambda t: t["edges"].append([0, 4]), "edges[9]", "(0, 4) is not an edge of the wedge"),
    ("wedge6", lambda t: t["edges"].append([1, 0]), "edges[9]", "edge (1, 0) is listed twice"),
    ("hex8_table", lambda t: t["faces"].pop(1), "faces",
     "the face with corners [4, 5, 6, 7] of the hex is missing"),
    ("hex8_table", lambda t: t.update(faces=INSCRIBED_TET), "faces[0]",
     "corners [7, 2, 0] are not a face of the hex"),
    ("hex8_table", lambda t: t["faces"][0].update(nodes=[0, 1, 3, 2]), "faces[0]",
     "corners [0, 1, 3, 2] do not run around the face"),
    ("hex20", _linear_faces, "faces[0]", "has type quad4, this element needs quad8"),
    ("hex20", lambda t: t["edges"][2].pop(), "edges[2]",
     "has 2 nodes, this element needs [a, b, middle]"),
    ("hex20", lambda t: t["edges"][2].__setitem__(2, 9), "edges[2]",
     "midside node 9 is not halfway between nodes 2 and 3"),
    # Abaqus numbers the base of the wedge counter-clockwise seen from the top, VTK clockwise.
    ("wedge6", lambda t: t["abaqus"].update(permutation=[0, 2, 1, 3, 5, 4]),
     "abaqus.permutation", "position 1 is local node 2"),
    ("wedge6", lambda t: t["vtk"].update(cell_type=26), "vtk.cell_type",
     "is 26, this element is 13"),
    ("wedge6", lambda t: t.update(node_coords=t["node_coords"] * 2 + t["node_coords"][:3]),
     "cell", "the 15-node wedge (VTK type 26, Abaqus C3D15) is not supported yet"),
    ("hex8_table", lambda t: t["node_coords"].pop(), "cell", "a 7-node hex is not supported"),
]  # fmt: skip


@pytest.mark.parametrize("name,change,key,message", TABLE_FAULTS,
                         ids=[f"{n}-{m[:40]}" for n, _, _, m in TABLE_FAULTS])  # fmt: skip
def test_table_fault_is_reported(name, change, key, message):
    table = _quadratic(name) if name == "hex20" else _table(name)
    table = copy.deepcopy(table)
    change(table)
    problems = element_table.check_table(table)
    assert any(k == key and m.startswith(message) for k, m in problems), problems


def test_integral_floats_are_node_numbers():
    table = _table("hex8_table")
    table["rules"]["mass"]["exact_degree"] = 3.0
    table["faces"][0]["nodes"][0] = 0.0
    table["vtk"]["permutation"][0] = 0.0
    table["basis"][1][0] = 1.0
    assert target_schema.validate(table, "element_table") == []
    assert element_table.check_table(table) == []


# Reference evaluator


def test_evaluator_tangent_matches_central_differences():
    evaluator = FIXTURE_CODE.evaluator
    E, nu, row = 200.0e9, 0.3, [250.0e6, 600.0e6, 0.25, 0.002]
    sigma_n = np.array([180.0e6, -40.0e6, 25.0e6, 60.0e6, -30.0e6, 45.0e6])
    d_eps = np.array([2.0e-3, -0.5e-3, -1.0e-3, 0.75e-3, 0.25e-3, -0.5e-3])
    _, p, C = evaluator.j2_swift_step(sigma_n, d_eps, 0.01, E, nu, row)
    assert p > 0.01
    h = 1e-9
    G = E / (2 * (1 + nu))
    for b in range(6):
        e = np.zeros(6)
        e[b] = h
        plus = evaluator.j2_swift_step(sigma_n, d_eps + e, 0.01, E, nu, row)[0]
        minus = evaluator.j2_swift_step(sigma_n, d_eps - e, 0.01, E, nu, row)[0]
        np.testing.assert_allclose(C[:, b], (plus - minus) / (2 * h), rtol=0, atol=1e-6 * G)


def test_evaluator_return_lands_on_the_yield_surface():
    evaluator = FIXTURE_CODE.evaluator
    reference = json.loads(
        (
            find_manifest_dir(FIXTURES / "good" / "swift_residual") / "reference" / "j2_swift.json"
        ).read_text()
    )
    plastic = 0
    for case in reference["cases"]:
        params = case["parameters"]
        previous = 0.0
        for sigma, state in zip(case["sigma"], case["state"], strict=True):
            R, _ = evaluator.swift(
                state[0], params["sigma0"], params["K"], params["n"], params["p0"]
            )
            if state[0] > previous:
                plastic += 1
                assert abs(evaluator.q_mises(np.array(sigma)) - R) <= 1e-12 * R
            previous = state[0]
    assert plastic > 30
