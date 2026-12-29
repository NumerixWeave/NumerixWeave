"""Static check of a ``numerixweave-target/1`` package: manifest, hashes, files, device code.

Nothing in the package is imported or run. The checks that need the device code compiled
and evaluated (values against the reference file, derivatives against differences) are not
made here. The check finds mistakes of the generator that wrote the package. It is no
security boundary: an installed law is trusted code.

``check_package(path)`` returns every problem found, each naming the manifest item and key;
an empty list means the package passed. ``require_valid(path)`` raises ``PackageError``
with the full list instead. ``path`` is a source tree with ``pyproject.toml`` and
``src/<package>/nw_target.json``, or that package directory itself. An installed package has
no ``pyproject.toml``; its entry points come from the metadata of its distribution.
"""

import hashlib
import keyword
import math
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .device_rules import check_device_source
from .element_table import check_table
from .target_schema import DocumentError, format_path, loads_strict, validate

MANIFEST = "nw_target.json"
# Relative accuracy of the values in a reference file.
ACCURACY = 1e-12
# Strain paths that the cases of a local_residual/1 reference file must cover.
PATHS = {
    "uniaxial": "a uniaxial path: one normal direction loaded in one sense, no shear",
    "reversal": "a reversal: a strain increment opposite to the one before it",
    "turning": "a path with all six strain components whose direction turns",
}
LAW_KINDS = ("hardening/1", "local_residual/1")
ELEMENT_KINDS = ("element/1",)
ENTRY_POINTS = {"laws": "numerixweave.laws", "elements": "numerixweave.elements"}
STATE_SIZE = {"scalar": 1, "sym_tensor": 6}
# Names NumerixWeave uses itself: the laws and bricks registered in ``ticonstit.registry``
# and the values of tifem's ``element_type``. Kept as a list because this module must not
# import tifem.
RESERVED_NAMES = {
    "laws": frozenset(
        {
            "ArmstrongFrederick",
            "AssociativeAnisotropicPlasticity",
            "Chaboche",
            "Elastic",
            "GeneralizedAnisotropicGTN",
            "J2RadialReturn",
            "JohnsonCook",
            "JohnsonCookGenerated",
            "NixonRateHardening",
            "PowerLawModel",
            "PowerLawSimp",
            "SwiftVoce",
            "TabulatedIsotropic",
            "VoceHardening",
            "ZerilliArmstrong",
        }
    ),
    "elements": frozenset({"hex8", "hex8_full", "hex20", "mesh", "tet4", "tet10"}),
}


@dataclass(frozen=True)
class Problem:
    """``item`` is the item name, ``items[i]`` when it has none, or None for the package.
    ``key`` is the manifest key or the file; empty when the manifest itself is meant.
    ``group`` is ``laws`` or ``elements``, None when the kind of the item is unknown: a law
    and an element may have the same name."""

    item: str | None
    key: str
    message: str
    group: str | None = None

    def concerns(self, group: str, name: str) -> bool:
        """Whether this is a problem of that item or of the package as a whole."""
        return self.item is None or (self.item == name and self.group in (None, group))

    def __str__(self) -> str:
        return ": ".join(p for p in (self.item or MANIFEST, self.key, self.message) if p)


class PackageError(ValueError):
    def __init__(self, problems):
        self.problems = list(problems)
        lines = "\n".join(f"  {p}" for p in self.problems)
        super().__init__(f"{len(self.problems)} problem(s) in the package:\n{lines}")


def require_valid(path) -> None:
    problems = check_package(path)
    if problems:
        raise PackageError(problems)


def find_manifest_dir(path) -> Path:
    """The directory holding ``nw_target.json``: ``path`` itself or its single ``src/*``."""
    path = Path(path)
    if (path / MANIFEST).is_file():
        return path
    found = sorted(p.parent for p in path.glob(f"src/*/{MANIFEST}"))
    if len(found) == 1:
        return found[0]
    raise FileNotFoundError(f"no single {MANIFEST} in {path} or {path}/src/*")


def _item_label(document, index) -> str:
    try:
        name = document["items"][index]["name"]
    except (KeyError, IndexError, TypeError):
        name = None
    return name if _is_name(name) else f"items[{index}]"


def _is_name(name) -> bool:
    return isinstance(name, str) and name.isidentifier()


def item_group(item) -> str | None:
    """``laws`` or ``elements`` for an item of a known kind."""
    kind = item.get("kind") if isinstance(item, dict) else None
    return "laws" if kind in LAW_KINDS else "elements" if kind in ELEMENT_KINDS else None


def _read(path: Path) -> bytes | None:
    """The bytes of a file; None if it is missing, a directory or cannot be read."""
    try:
        return path.read_bytes()
    except OSError:
        return None


def schema_problems(document) -> tuple[list[Problem], set[int]]:
    """Schema violations of a manifest, and the indices of items that have any."""
    problems, bad_items = [], set()
    for error in validate(document, "manifest"):
        path = error.path
        if len(path) >= 2 and path[0] == "items" and isinstance(path[1], int):
            bad_items.add(path[1])
            key = format_path(path[2:]) if len(path) > 2 else "(item)"
            group = item_group(document["items"][path[1]])
            problems.append(Problem(_item_label(document, path[1]), key, error.message, group))
        else:
            problems.append(Problem(None, format_path(path), error.message))
    return problems, bad_items


def check_package(path, *, entry_points=None, only=None, files=None) -> list[Problem]:
    """Every problem of the package at ``path``; an empty list when it passed.

    ``entry_points`` holds the entry points of an installed distribution as
    ``{"laws": {name: value}, "elements": {name: value}}``; without it they are read from
    ``pyproject.toml``. With ``only``, a pair ``(group, name)``, the files of other items are
    not opened; the manifest and the names in it are always checked whole. ``files``, a
    dictionary, receives the bytes of the manifest and of each file of an opened item, so
    that the caller can use exactly what was checked.
    """
    files = {} if files is None else files
    try:
        root = find_manifest_dir(path)
    except (OSError, RuntimeError) as exc:
        return [Problem(None, "", str(exc))]
    raw = _read(root / MANIFEST)
    fault = "cannot be read" if raw is None else _text_fault(raw)
    if fault:
        return [Problem(None, "", fault)]
    files[MANIFEST] = raw
    try:
        document = loads_strict(raw.decode("utf-8"))
    except DocumentError as exc:
        return [Problem(None, "", str(exc))]

    problems, bad_items = schema_problems(document)
    items = document.get("items") if isinstance(document, dict) else None
    if not isinstance(items, list):
        return problems

    names: dict[str, dict[str, int]] = {"laws": {}, "elements": {}}
    classes: dict[str, int] = {}
    for index, item in enumerate(items):
        group = item_group(item)
        name = item.get("name") if group else None
        if _is_name(name):
            problems.extend(Problem(name, "name", m, group) for m in _name_faults(name, group))
            first = names[group].setdefault(name, index)
            if first != index:
                message = f"also used by items[{first}] in the {group} group"
                problems.append(Problem(name, "name", message, group))
        device = item.get("device") if group == "laws" else None
        if isinstance(device, str) and classes.setdefault(device, index) != index:
            message = f"{device} also belongs to items[{classes[device]}]; one class per item"
            problems.append(Problem(_item_label(document, index), "device", message, group))
    for index, item in enumerate(items):
        if index not in bad_items and only in (None, (item_group(item), item["name"])):
            problems.extend(_check_item(root, item, classes, files))

    # The project files are compared with the items only when every item can be read.
    groups = [item_group(item) for item in items]
    if all(groups):
        if all(_is_name(item.get("name")) for item in items):
            problems.extend(_check_project(root, names, entry_points))
        laws = [item for item, group in zip(items, groups, strict=True) if group == "laws"]
        if all(isinstance(item.get("device"), str) for item in laws):
            problems.extend(_check_python_files(root, {d.split(":")[0] for d in classes}))
    return problems


def reserved_name(name: str, group: str) -> str | None:
    """The name of NumerixWeave that ``name`` equals, without regard to case."""
    return next((n for n in RESERVED_NAMES[group] if n.lower() == name.lower()), None)


def _name_faults(name, group=None) -> list[str]:
    faults = []
    if keyword.iskeyword(name):
        faults.append(f"{name!r} is a Python keyword; use another name")
    own = reserved_name(name, group) if group else None
    if own:
        same = "" if own == name else f" ({own}, upper and lower case count as equal)"
        faults.append(f"{name!r} is one of NumerixWeave's own names{same}; use another name")
    return faults


def _check_project(root: Path, names, installed) -> list[Problem]:
    """The entry points, from the metadata of the installed distribution or else from
    ``pyproject.toml``, must name every item once, with the package as the value."""
    if installed is not None:
        given = {group: dict(installed.get(group, {})) for group in ENTRY_POINTS}
        return _compare_entry_points(root, names, given, 'installed entry points "{}"')
    raw = _read(root.resolve().parent.parent / "pyproject.toml")
    if raw is None:
        return [Problem(None, "pyproject.toml", "is missing; expected two levels above the "
                        "package, beside src/")]  # fmt: skip
    try:
        points = tomllib.loads(raw.decode("utf-8")).get("project", {}).get("entry-points", {})
        given = {group: dict(points.get(key, {})) for group, key in ENTRY_POINTS.items()}
    except (ValueError, TypeError, AttributeError, RecursionError) as exc:
        return [Problem(None, "pyproject.toml", f"cannot be read: {exc}")]
    return _compare_entry_points(root, names, given, 'pyproject.toml [project.entry-points."{}"]')


def _compare_entry_points(root: Path, names, given, label) -> list[Problem]:
    package, problems = root.resolve().name, []
    for group, key in ENTRY_POINTS.items():
        where = label.format(key)
        for name in names[group]:
            if given[group].get(name) != package:
                message = f'needs the line {name} = "{package}"'
                problems.append(Problem(name, where, message, group))
        for name in sorted(set(given[group]) - set(names[group])):
            problems.append(Problem(None, where, f"{name!r} is not an item of the manifest"))
    return problems


def _check_python_files(root: Path, used) -> list[Problem]:
    problems = []
    if _read(root / "__init__.py") is None:
        problems.append(Problem(None, "__init__.py", "is missing; an empty file is needed"))
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if path.name == "__init__.py":
            if _read(path):
                problems.append(Problem(None, rel, "must be empty"))
        elif rel not in used:
            problems.append(Problem(None, rel, "is not the device file of any item"))
    return problems


def _text_fault(raw) -> str | None:
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return "is not UTF-8"
    return "has CR characters; text files use LF line ends" if b"\r" in raw else None


def _check_item(root: Path, item, classes, files) -> list[Problem]:
    name, kind = item["name"], item["kind"]
    problems: list[Problem] = []

    def add(key, message):
        problems.append(Problem(name, key, message, item_group(item)))

    if kind in LAW_KINDS:
        _check_parameters(item, add)
        device_file, class_name = item["device"].split(":")
        used = {"device": device_file, "spec": item["spec"], "reference": item["reference"]}
    else:
        used = {"table": item["table"], "spec": item["spec"]}

    contents = _check_files(root, item, used, add, files)
    if contents["spec"] is not None and not contents["spec"].strip():
        add("spec", f"file {item['spec']!r} is empty; it holds the input of the generator")
    if kind in ELEMENT_KINDS:
        _check_element(contents["table"], add)
        return problems

    state = item.get("state", [])
    _check_names("state", [s["name"] for s in state], add)
    for shared in sorted({s["name"] for s in state} & {p["name"] for p in item["parameters"]}):
        add("state", f"{shared!r} is also a parameter; names must differ")
    if contents["device"] is not None:
        others = (device.split(":") for device in classes)
        for p in check_device_source(
            contents["device"].decode("utf-8"),
            device_file,
            item["licence"],
            class_name,
            kind,
            n_row=len(item["parameters"]),
            n_state=_state_size(item),
            n_unknowns=int(item.get("n_unknowns", 0)),
            item_classes=[c for file, c in others if file == device_file],
        ):
            add("device", f"{device_file}:{p.line}: {p.message}")
    _check_reference(item, contents["reference"], add)
    return problems


def _state_size(item) -> int:
    return sum(STATE_SIZE[s["kind"]] for s in item.get("state", []))


def _check_names(key, names, add):
    for name, count in Counter(names).items():
        if count > 1:
            add(key, f"name {name!r} is used {count} times")
        for fault in _name_faults(name):
            add(key, fault)


def _check_parameters(item, add):
    parameters = item["parameters"]
    names = [p["name"] for p in parameters]
    _check_names("parameters", names, add)
    for i, p in enumerate(parameters):
        key = f"parameters[{i}]"
        lo, hi = p.get("min"), p.get("max")
        if lo is not None and hi is not None:
            if hi < lo or (hi == lo and (p.get("min_open") or p.get("max_open"))):
                add(key, f"empty range for {p['name']!r}: min {lo!r}, max {hi!r}")
        for flag, bound in (("min_open", "min"), ("max_open", "max")):
            if flag in p and bound not in p:
                add(f"{key}.{flag}", f"given without {bound!r}")
        if "default" in p and not in_range(p, p["default"]):
            add(f"{key}.default", f"{p['default']!r} is outside the range of {p['name']!r}")
    defaults = {p["name"]: p["default"] for p in parameters if "default" in p}
    for i, pair in enumerate(item["less_than"]):
        for n in pair:
            if n not in names:
                add(f"less_than[{i}]", f"{n!r} is not a parameter")
        if pair[0] == pair[1]:
            add(f"less_than[{i}]", f"compares {pair[0]!r} with itself")
        elif set(pair) <= set(defaults) and not defaults[pair[0]] < defaults[pair[1]]:
            add(
                f"less_than[{i}]",
                f"the default of {pair[0]!r} must be below that of {pair[1]!r}",
            )


def in_range(parameter, value) -> bool:
    if not math.isfinite(value):
        return False
    if "min" in parameter:
        lo = parameter["min"]
        if value < lo or (parameter.get("min_open", False) and value == lo):
            return False
    if "max" in parameter:
        hi = parameter["max"]
        if value > hi or (parameter.get("max_open", False) and value == hi):
            return False
    return True


def _check_files(root: Path, item, used, add, files_read) -> dict:
    """Read each file the item uses and compare its hash. Returns bytes by role, and adds
    them to ``files_read`` by path."""
    hashes = item["sha256"]
    files = set(used.values())
    for rel in sorted(files - set(hashes)):
        add("sha256", f"no hash for {rel!r}, which the item uses")
    for rel in sorted(set(hashes) - files):
        add("sha256", f"hash for {rel!r}, which the item does not use")

    if len(files) < len(used):
        add("sha256", f"the keys {', '.join(used)} must name different files")

    contents = dict.fromkeys(used)
    for role, rel in used.items():
        try:
            path = (root / rel).resolve()
            raw = _read(path) if root.resolve() in path.parents else None
        except (OSError, RuntimeError):  # a loop of symbolic links
            raw = None
        if raw is None:
            add(role, f"file {rel!r} is missing, unreadable or outside the package")
            continue
        files_read[rel] = raw
        actual = hashlib.sha256(raw).hexdigest()
        if rel in hashes and hashes[rel] != actual:
            add("sha256", f"file {rel!r} has sha256 {actual}, the manifest says {hashes[rel]}")
        fault = _text_fault(raw)
        if fault:
            add(role, f"file {rel!r} {fault}")
        else:
            contents[role] = raw
    return contents


def _parse(raw, key, schema, add):
    """The document in ``raw`` if it is readable and conforms to ``schema``, else None."""
    if raw is None:
        return None
    try:
        document = loads_strict(raw.decode("utf-8"))
    except DocumentError as exc:
        add(key, str(exc))
        return None
    errors = validate(document, schema)
    for e in errors:
        add(f"{key}.{e.location()}", e.message)
    return None if errors else document


def _check_element(raw, add):
    table = _parse(raw, "table", "element_table", add)
    if table is not None:
        for key, message in check_table(table):
            add(f"table.{key}", message)


def _check_reference(item, raw, add):
    document = _parse(raw, "reference", f"reference/{item['kind']}", add)
    if document is None:
        return
    if document["item"] != item["name"]:
        add("reference.item", f"{document['item']!r} is not {item['name']!r}")
    if document["version"] != item["version"]:
        add("reference.version", f"{document['version']!r} is not {item['version']!r}")

    parameters = {p["name"]: p for p in item["parameters"]}
    inputs = [
        {k: v for k, v in case.items() if k not in ("R", "dR", "sigma", "state", "tangent")}
        for case in document["cases"]
    ]
    for c, case in enumerate(document["cases"]):
        key = f"reference.cases[{c}]"
        if inputs[c] in inputs[:c]:
            add(key, f"has the same input as cases[{inputs.index(inputs[c])}]")
        given = case["parameters"]
        for n in sorted(set(parameters) - set(given)):
            add(f"{key}.parameters", f"{n!r} is missing")
        for n in sorted(set(given) - set(parameters)):
            add(f"{key}.parameters", f"{n!r} is not a parameter of the item")
        for n in sorted(set(given) & set(parameters)):
            if not in_range(parameters[n], given[n]):
                add(f"{key}.parameters.{n}", f"{given[n]!r} is outside the parameter's range")
        for a, b in item["less_than"]:
            if a in given and b in given and not given[a] < given[b]:
                add(f"{key}.parameters", f"{a!r} must be below {b!r}")
        if item["kind"] == "hardening/1":
            _check_hardening_case(item, case, key, add)
        else:
            _check_residual_case(item, case, key, add)
    if item["kind"] == "local_residual/1":
        _check_paths(document["cases"], add)
    _check_variation(parameters, document["cases"], add)


def _check_variation(parameters, cases, add):
    """Every parameter must change between cases, or a law that ignores it would pass. The
    values 0 and 1 do not count: they can leave a term or a factor without effect."""
    for name in parameters:
        values = {float(c["parameters"][name]) for c in cases if name in c["parameters"]}
        if len(values - {0.0, 1.0}) < 2:
            add("reference.cases", f"parameter {name!r} has the values {sorted(values)}; it "
                "needs at least two different ones besides 0 and 1")  # fmt: skip


def _check_hardening_case(item, case, key, add):
    p, R, dR = (np.asarray(case[k], dtype=float) for k in ("p", "R", "dR"))
    if not len(p) == len(R) == len(dR):
        add(key, f"p, R and dR have {len(p)}, {len(R)} and {len(dR)} values")
        return
    p_max = float(item["p_max"])
    if p[0] != 0.0 or p[-1] != p_max or np.any(np.diff(p) <= 0.0):
        add(f"{key}.p", f"must increase strictly from 0 to p_max = {p_max!r}")
        return
    bad = np.flatnonzero((R <= 0.0) | (dR < 0.0))
    if bad.size:
        i = bad[0]
        add(key, f"at p[{i}]: R = {R[i]}, dR = {dR[i]}; R > 0 and dR >= 0 are required")
        return
    rounding = ACCURACY * R[1:]
    if np.any(np.diff(R) < -rounding):
        i = int(np.argmax(np.diff(R) < -rounding))
        add(f"{key}.R", f"falls between p[{i}] and p[{i + 1}]; softening is not supported")
        return
    # The mean slope over an interval lies between the smallest and largest derivative in
    # it. The margin allows a derivative that peaks between two points.
    slope = np.diff(R) / np.diff(p)
    low, high = np.minimum(dR[:-1], dR[1:]), np.maximum(dR[:-1], dR[1:])
    margin = 0.05 * high + (high - low) + 4.0 * rounding / np.diff(p)
    off = np.flatnonzero((slope < low - margin) | (slope > high + margin))
    if off.size:
        i = off[0]
        add(
            f"{key}.dR",
            f"is {dR[i]:.6g} at p[{i}] and {dR[i + 1]:.6g} at p[{i + 1}], but R rises with "
            f"slope {slope[i]:.6g} between them",
        )


def _check_residual_case(item, case, key, add):
    steps = len(case["d_eps"])
    for name in ("dt", "sigma", "state"):
        if len(case[name]) != steps:
            add(f"{key}.{name}", f"has {len(case[name])} entries for {steps} steps")
    size = _state_size(item)
    initial = np.hstack([s["initial"] for s in item["state"]]).tolist()
    for i, row in enumerate(case["state"]):
        if len(row) != size:
            add(f"{key}.state[{i}]", f"has {len(row)} values; the state has {size}")
            break
    else:
        if all(row == initial for row in case["state"]):
            add(f"{key}.state", "never changes; the path must leave the elastic range")
    if item["rate_dependent"] and any(dt <= 0.0 for dt in case["dt"]):
        add(f"{key}.dt", "a rate-dependent law needs dt > 0 in every step")
    seen = set()
    for i, entry in enumerate(case["tangent"]):
        step = int(entry["step"])
        if step >= steps:
            add(f"{key}.tangent[{i}].step", f"{step} is beyond the last step {steps - 1}")
        if step in seen:
            add(f"{key}.tangent[{i}].step", f"step {step} is listed twice")
        if not np.any(entry["C"]):
            add(f"{key}.tangent[{i}].C", "is zero")
        seen.add(step)


def _is_uniaxial(d_eps, sigma) -> bool:
    """No shear, one axis loaded in one sense, and either equal lateral strain increments
    or no lateral stress."""
    if np.any(d_eps[:, 3:]):
        return False
    for axis in range(3):
        along = d_eps[:, axis]
        across = np.delete(d_eps[:, :3], axis, axis=1)
        if not (np.all(along > 0.0) or np.all(along < 0.0)):
            continue
        if np.any(np.abs(across) >= np.abs(along)[:, None]):
            continue
        equal = np.abs(across[:, 0] - across[:, 1]) <= 1e-9 * np.abs(along)
        others = np.abs(np.delete(sigma, axis, axis=1)).max(initial=0.0)
        if equal.all() or others <= 1e-6 * np.abs(sigma[:, axis]).max():
            return True
    return False


def _path_types(case) -> set[str]:
    """Which of the required strain paths a case follows, read from its increments."""
    d_eps = np.asarray(case["d_eps"], dtype=float)
    sigma = np.asarray(case["sigma"], dtype=float)
    # Shear counts twice in the scalar product of symmetric tensors.
    weighted = d_eps * np.sqrt([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    norm = np.linalg.norm(weighted, axis=1)
    if not norm.any():
        return set()
    direction = weighted[norm > 0.0] / norm[norm > 0.0, None]
    types = set()
    if _is_uniaxial(d_eps, sigma):
        types.add("uniaxial")
    if np.any(np.sum(direction[1:] * direction[:-1], axis=1) < -0.9):
        types.add("reversal")
    used = np.abs(d_eps).max(axis=0) > 1e-6 * np.abs(d_eps).max()
    if used.all() and np.any(np.abs(direction @ direction.T) < 0.9):
        types.add("turning")
    return types


def _check_paths(cases, add):
    found = set().union(*map(_path_types, cases))
    for name, form in PATHS.items():
        if name not in found:
            add("reference.cases", f"no case is {form}")
