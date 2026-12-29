"""Laws from installed packages (``numerixweave-target/1``), found by their entry points.

A distribution offers a law by an entry point of the group ``numerixweave.laws`` whose name
is the law and whose value is the package that holds ``nw_target.json``. Finding a law reads
installed metadata, the manifest and the files it lists; no code of the package runs.
:meth:`PackageLawSpec.build` is the one place that executes a device file, after
``ti.init()``. It runs the bytes that were checked, kept in memory: a file that changes later
has no effect on the process, neither on the results nor on the recorded hashes.

Each law is checked statically once per process, before it is first used. A package with a
fault makes only its own laws unavailable: :func:`installed_law` raises
:class:`LawPackageError` for them, other laws are not affected. ``hardening/1`` and
``local_residual/1`` laws can be run.

Elements (``numerixweave.elements``) are found and checked the same way by
:func:`installed_element`, which returns the checked
:class:`~ticonstit.user_law.element_table.ElementTable`. An element has no code, so
nothing of its package is ever executed.

:func:`refresh` forgets what was found, for a process that installs a package while running.
"""

import hashlib
import importlib.util
import json
import os
import re
import sys
import tomllib
import types
from collections import Counter
from dataclasses import dataclass
from functools import cache
from importlib import metadata
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

from .chaboche import (
    CHABOCHE_CAPABILITIES,
    MAX_BACKSTRESSES,
    backstress_count,
    backstress_row,
    chaboche_layout,
    resolve_backstress,
)
from .contract import (
    Capabilities,
    LawProvenance,
    StateLayout,
    StateVar,
    UserLawError,
    UserLawSpec,
    coerce_number,
)
from .element_table import ElementTable, ElementTableError
from .target_package import (
    ENTRY_POINTS,
    MANIFEST,
    check_package,
    find_manifest_dir,
    in_range,
    item_group,
    reserved_name,
)

__all__ = [
    "RUNNABLE_KINDS",
    "LawPackage",
    "LawPackageError",
    "PackageLawSpec",
    "installed_element",
    "installed_element_names",
    "installed_law",
    "installed_law_names",
    "law_packages",
    "refresh",
    "source_package",
]

RUNNABLE_KINDS = ("hardening/1", "local_residual/1")

# A hardening/1 item gets this state and this card key from NumerixWeave, so its own
# parameters cannot use the names.
_TAKEN_NAMES = frozenset({"backstress", "p", *(f"X{i + 1}" for i in range(MAX_BACKSTRESSES))})


class LawPackageError(UserLawError):
    """An installed law that cannot be used; ``errors`` lists every problem."""


@dataclass(frozen=True)
class LawPackage:
    """One package named by the entry points of a distribution.

    ``entry_points`` holds all entry points of the distribution, by group (``laws``,
    ``elements``), or None for a source folder, where the check reads ``pyproject.toml``.
    ``root`` is the directory of the manifest, None when it was not found; ``fault`` then
    says why.
    """

    distribution: str
    version: str
    package: str
    entry_points: dict[str, dict[str, str]] | None
    root: Path | None
    fault: str = ""

    @property
    def label(self) -> str:
        return f"{self.distribution} {self.version}"

    def names(self, group: str) -> list[str]:
        """Names whose entry point leads to this package."""
        points = (self.entry_points or {}).get(group, {})
        return sorted(name for name, value in points.items() if value == self.package)

    def items(self, manifest: bytes | None = None) -> list[dict]:
        """The entries that have a name, in ``manifest`` or in the file on disk. Nothing is
        checked; the list is empty when there is nothing to read."""
        try:
            raw = (self.root / MANIFEST).read_bytes() if manifest is None else manifest
            items = json.loads(raw)["items"]
        except (OSError, TypeError, KeyError, ValueError, RecursionError):
            return []
        items = items if isinstance(items, list) else []
        return [i for i in items if isinstance(i, dict) and isinstance(i.get("name"), str)]

    def law(self, name: str) -> "PackageLawSpec":
        """The description of law ``name``; :class:`LawPackageError` when it is refused.
        Problems of other items of the package do not matter here."""
        if self.root is None:
            raise LawPackageError(f"Law {name!r} of {self.label}", [self.fault])
        files: dict[str, bytes] = {}
        problems = check_package(
            self.root, entry_points=self.entry_points, only=("laws", name), files=files
        )
        found = [str(p) for p in problems if p.concerns("laws", name)]
        if found:
            raise LawPackageError(f"Law {name!r} of {self.label}", found)
        return PackageLawSpec(self, name, files)

    def element(self, name: str) -> ElementTable:
        """The checked table of element ``name``; :class:`LawPackageError` when it is
        refused. Problems of other items of the package do not matter here."""
        subject = f"Element {name!r} of {self.label}"
        if self.root is None:
            raise LawPackageError(subject, [self.fault])
        files: dict[str, bytes] = {}
        problems = check_package(
            self.root, entry_points=self.entry_points, only=("elements", name), files=files
        )
        found = [str(p) for p in problems if p.concerns("elements", name)]
        if found:
            raise LawPackageError(subject, found)
        document = json.loads(files[MANIFEST])
        item = next(
            i for i in document["items"] if i["name"] == name and item_group(i) == "elements"
        )
        hashes = {f: hashlib.sha256(files[f]).hexdigest() for f in (MANIFEST, *item["sha256"])}
        provenance = LawProvenance(
            target=document["target"],
            revision=int(document["revision"]),
            kind=item["kind"],
            item=name,
            item_version=item["version"],
            licence=item["licence"],
            distribution=self.distribution,
            distribution_version=self.version,
            generator=document["generator"]["name"],
            generator_version=document["generator"]["version"],
            files=hashes,
        )
        try:
            return ElementTable.from_bytes(
                files[item["table"]], name=name, version=item["version"], provenance=provenance
            )
        except ElementTableError as exc:  # the static check accepted it; kept for safety
            raise LawPackageError(subject, list(exc.errors)) from exc


def not_a_law(name: str) -> str:
    return f"{name!r} is an element (element/1), not a law"


def _hardening_faults(item) -> list[str]:
    """What the J2 map cannot run although the package check accepts it."""
    if item["kind"] != "hardening/1":
        return []
    names = [p["name"] for p in item["parameters"]]
    faults = [
        f"{name}: parameters: {taken!r} is a name NumerixWeave adds to every hardening/1 law"
        for name in [item["name"]]
        for taken in sorted(_TAKEN_NAMES & set(names))
    ]
    if not names:
        faults.append(f"{item['name']}: parameters: a hardening/1 law needs at least one")
    return faults


# Frame and transport of a state variable of a local_residual/1 item, by kind: a tensor is
# spatial and turns with the material.
_STATE_FRAMES = {"scalar": ("invariant", "none"), "sym_tensor": ("spatial", "corotate")}


def residual_layout(item) -> StateLayout:
    """The state of a ``local_residual/1`` item, in manifest order."""
    variables = []
    for var in item["state"]:
        kind = var["kind"]
        initial = var["initial"]
        values = (float(initial),) if kind == "scalar" else tuple(float(v) for v in initial)
        shape = () if kind == "scalar" else (6,)
        variables.append(StateVar(var["name"], shape, kind, *_STATE_FRAMES[kind], values,
                                  var["units"]))  # fmt: skip
    return StateLayout(tuple(variables))


def residual_capabilities(item) -> Capabilities:
    """What a ``local_residual/1`` item declares: f64, small strain, a consistent tangent."""
    return Capabilities(
        kinematics=("small",),
        precisions=("f64",),
        tangent="consistent",
        tangent_symmetry=item["tangent_symmetry"],
        rate_dependent=bool(item["rate_dependent"]),
        stiffer_than_elastic=bool(item["stiffer_than_elastic"]),
    )


class PackageLawSpec(UserLawSpec):
    """A law item of an installed package.

    ``hardening/1``: J2 with the item's yield radius and the card's ``backstress`` list (0
    to 4 terms, state and tangent as for ``Chaboche``); ``Law.params`` holds the item's
    parameters by name, and ``backstress``. ``local_residual/1``: the item's device class
    solved by :class:`~ticonstit.user_law.local_residual.LocalResidualLaw`, with the state
    and capabilities of the manifest; ``Law.params`` holds the item's parameters.

    ``files`` holds the checked bytes of the manifest and of the item's files; nothing is
    read again.
    """

    def __init__(self, package: LawPackage, name: str, files: dict[str, bytes]) -> None:
        document = json.loads(files[MANIFEST])
        item = next(i for i in document["items"] if i["name"] == name and item_group(i) == "laws")
        hashes = {f: hashlib.sha256(files[f]).hexdigest() for f in (MANIFEST, *item["sha256"])}
        faults = _hardening_faults(item)
        if faults:
            raise LawPackageError(f"Law {name!r} of {package.label}", faults)
        self.files = {f: files[f] for f in hashes}
        self.name = name
        self.version = item["version"]
        self.root = package.root
        self.item = item
        self.kind = item["kind"]
        self.p_max = float(item["p_max"]) if self.kind == "hardening/1" else None
        self.device_file, self.class_name = item["device"].split(":")
        self.provenance = LawProvenance(
            target=document["target"],
            revision=int(document["revision"]),
            kind=item["kind"],
            item=item["name"],
            item_version=item["version"],
            licence=item["licence"],
            distribution=package.distribution,
            distribution_version=package.version,
            generator=document["generator"]["name"],
            generator_version=document["generator"]["version"],
            files=hashes,
        )
        self._class = None

    @property
    def subject(self) -> str:
        p = self.provenance
        return f"Law {self.name!r} of {p.distribution} {p.distribution_version}"

    def resolve_params(self, params, errors):
        if not hasattr(params, "keys"):
            errors.append(f"Law.params must be a mapping; got {type(params).__name__}")
            return None
        parameters = self.item["parameters"]
        names = [p["name"] for p in parameters]
        hardening = self.kind == "hardening/1"
        known = [*names, "backstress"] if hardening else names
        unknown = sorted(str(k) for k in params if k not in known)
        if unknown:
            errors.append(f"Law.params has unknown key(s) {unknown}; expected {known}")
        values = {}
        for p in parameters:
            name, where = p["name"], f"Law.params.{p['name']}"
            if name not in params and "default" not in p:
                errors.append(f"{where} is missing ({p['doc']}, {p['units']})")
                continue
            value = coerce_number(where, params.get(name, p.get("default")), errors)
            if value is None:
                continue
            if not in_range(p, value):
                errors.append(f"{where} must be {_range_text(p)}; got {value!r}")
            values[name] = value
        for a, b in self.item["less_than"]:
            if a in values and b in values and not values[a] < values[b]:
                errors.append(
                    f"Law.params.{a} must be less than Law.params.{b}; got {values[a]!r} "
                    f"and {values[b]!r}"
                )
        if not hardening:
            if errors:
                return None
            return (
                self._structure(),
                residual_layout(self.item),
                residual_capabilities(self.item),
                [values[name] for name in names],
                names,
                values,
            )
        pairs = resolve_backstress(params, errors)
        if errors:
            return None
        back_row, back_names, back_params = backstress_row(pairs)
        return (
            self._structure(len(pairs)),
            chaboche_layout(len(pairs)),
            CHABOCHE_CAPABILITIES,
            [values[name] for name in names] + back_row,
            [*names, *back_names],
            {**values, "backstress": back_params},
        )

    def _structure(self, n_back: int | None = None) -> tuple:
        """Everything that is compiled in, and what tells two packages apart."""
        p = self.provenance
        code = p.files[self.device_file]
        n_row = len(self.item["parameters"])
        if self.kind != "hardening/1":
            return (p.distribution, p.distribution_version, self.class_name, code,
                    "n_unknowns", int(self.item["n_unknowns"]), "n_row", n_row,
                    "n_state", residual_layout(self.item).size)  # fmt: skip
        return (p.distribution, p.distribution_version, self.class_name, code,
                "p_max", self.p_max, "n_radius", n_row, "n_back", n_back)  # fmt: skip

    def device(self):
        """A new object of the item's device class. Needs ``ti.init()``."""
        if self._class is None:
            self._class = self._load_class()
        try:
            return self._class()
        except Exception as exc:
            raise LawPackageError(
                self.subject, [f"{self.class_name}() failed: {type(exc).__name__}: {exc}"]
            ) from exc

    def radius(self):
        """A new object of the device class of a ``hardening/1`` item, with ``p_max`` from
        the manifest. Needs ``ti.init()``."""
        radius = self.device()
        radius.p_max = self.p_max
        return radius

    def _load_class(self):
        """Execute the device file from the checked bytes.

        Taichi parses the source text again whenever it compiles a kernel, through
        ``inspect``. With the real path that would read the file as it is at that moment.
        The code therefore gets a name that is no file and contains the hash, and its module
        a loader that returns the checked text, which ``linecache`` asks also after its
        cache was cleared. Without the module the source is not found and Taichi raises.
        """
        text = self.files[self.device_file].decode("utf-8")
        digest = self.provenance.files[self.device_file]
        filename = f"{self.root.name}/{self.device_file}@sha256-{digest}"
        module = types.ModuleType(f"_nw_law_{self.root.name}_{digest}")
        module.__file__ = filename
        module.__loader__ = _CheckedSource(text)
        sys.modules[module.__name__] = module
        try:
            exec(compile(text, filename, "exec"), module.__dict__)
            return getattr(module, self.class_name)
        except Exception as exc:
            del sys.modules[module.__name__]
            raise LawPackageError(
                self.subject,
                [f"{self.device_file} cannot be loaded: {type(exc).__name__}: {exc}"],
            ) from exc

    def build(self, resolved, ti_type):
        """Device law for ``resolved``, carrying it; needs ``ti.init()`` with f64 support."""
        import taichi as ti

        from .j2_kinematic import J2KinematicLaw

        if resolved.name != self.name or resolved.provenance != self.provenance:
            raise LawPackageError(
                self.subject, [f"the resolved law {resolved.name!r} belongs to another description"]
            )
        if ti_type != ti.f64:
            raise LawPackageError(
                self.subject, [f"dtype {ti_type!r} is refused; only f64 is supported"]
            )
        if self.kind != "hardening/1":
            from .local_residual import LocalResidualLaw

            try:
                law = LocalResidualLaw(
                    self.device(),
                    int(self.item["n_unknowns"]),
                    resolved.state_size,
                    len(resolved.law_row),
                )
            except ValueError as exc:  # a device class without one of the methods
                raise LawPackageError(self.subject, [f"{self.class_name}: {exc}"]) from exc
            return law.bind(resolved)
        law = J2KinematicLaw(
            backstress_count(resolved.layout),
            ti.f64,
            radius=self.radius(),
            n_radius=len(self.item["parameters"]),
        )
        return law.bind(resolved)


class _CheckedSource:
    """Loader of a device module that already ran; it only gives its source text."""

    def __init__(self, text: str) -> None:
        self._text = text

    def get_source(self, name: str) -> str:
        return self._text


def _range_text(parameter) -> str:
    parts = []
    if "min" in parameter:
        parts.append(f"{'>' if parameter.get('min_open') else '>='} {parameter['min']!r}")
    if "max" in parameter:
        parts.append(f"{'<' if parameter.get('max_open') else '<='} {parameter['max']!r}")
    return " and ".join(parts)


# Discovery


def law_packages() -> tuple[LawPackage, ...]:
    """Every package that an installed distribution offers laws or elements from, in the
    order of ``sys.path``. As in ``importlib.metadata``, the first distribution of a name
    hides later ones. The result is kept until ``sys.path`` changes or :func:`refresh`."""
    return _scan(tuple(sys.path))


@cache
def _scan(path) -> tuple[LawPackage, ...]:
    chosen: dict[str, list] = {}  # by normalized name: distributions in the first folder
    folders = dict.fromkeys(os.path.realpath(p or ".") for p in path if isinstance(p, str))
    for folder in folders:
        found: dict[str, list] = {}
        for dist in metadata.distributions(path=[folder]):
            try:
                key = re.sub(r"[-_.]+", "-", dist.name).lower()
            except Exception:  # no readable name: such a leftover cannot be told apart or used
                continue
            found.setdefault(key, []).append(dist)
        for key, dists in found.items():
            chosen.setdefault(key, dists)
    packages = []
    for dists in chosen.values():
        for dist in dists:
            packages.extend(_offers(dist, [_version(d) for d in dists]))
    return tuple(packages)


def _offers(dist, versions) -> list[LawPackage]:
    """The packages of one distribution; none when it offers no laws or elements.
    ``versions`` lists all versions of it that are recorded in its folder."""
    try:
        text = dist.read_text("entry_points.txt") or ""
        if not any(group in text for group in ENTRY_POINTS.values()):
            return []
        fault = ""
        if len(versions) > 1:
            fault = (
                f"{dist.name} is recorded more than once in {dist.locate_file('')}, with "
                f"versions {', '.join(sorted(versions))}; uninstall it and install it again"
            )
        return _packages_of(dist, dist.name, fault)
    except Exception as exc:
        fault = f"the metadata cannot be read: {type(exc).__name__}: {exc}"
        return [LawPackage(dist.name, _version(dist), "", {}, None, fault)]


def _version(dist) -> str:
    try:
        return str(dist.version)
    except Exception:
        return "(no version)"


def _packages_of(dist, name, fault) -> list[LawPackage]:
    given = {
        group: [(p.name, p.value) for p in dist.entry_points if p.group == key]
        for group, key in ENTRY_POINTS.items()
    }
    points = {group: dict(pairs) for group, pairs in given.items()}
    repeated = [
        f"entry point {n!r} of {ENTRY_POINTS[group]} is given {count} times"
        for group, pairs in given.items()
        for n, count in Counter(n for n, _ in pairs).items()
        if count > 1
    ]
    found = []
    for package in sorted({value for group in points.values() for value in group.values()}):
        root, reason = None, fault or "; ".join(repeated)
        if not reason:
            try:
                root = _locate(dist, package)
            except Exception as exc:
                reason = str(exc) or type(exc).__name__
        found.append(LawPackage(name, _version(dist), package, points, root, reason))
    return found


def _locate(dist, package: str) -> Path:
    """The directory of ``package`` in an installed distribution, without importing it."""
    if not package.isidentifier():
        # The parent of a dotted name would have to be imported to find it.
        raise ValueError(
            f"the entry point value {package!r} is not the name of a top-level package"
        )
    place = dist.locate_file(package)
    if not isinstance(place, Path):
        raise ValueError(
            f"the distribution is inside an archive ({dist.locate_file('')}); a package of laws "
            "must be unpacked in a folder, as pip does"
        )
    manifest = f"{package}/{MANIFEST}"
    files = dist.files
    if files and any(f.as_posix() == manifest for f in files):
        return place
    source = _editable_source(dist)
    if files and source is None:
        raise ValueError(f"the installed files do not contain {manifest}")
    spec = importlib.util.find_spec(package)
    places = list(getattr(spec, "submodule_search_locations", None) or ())
    if not places:
        raise ValueError(f"the package {package!r} is not found on sys.path")
    root = Path(places[0])
    if source is not None and source.resolve() not in root.resolve().parents:
        raise ValueError(f"{package!r} is found at {root}, outside the editable source {source}")
    return root


def _editable_source(dist) -> Path | None:
    """The project folder of an editable install, from ``direct_url.json``."""
    text = dist.read_text("direct_url.json")
    origin = json.loads(text) if text else {}
    if not origin.get("dir_info", {}).get("editable"):
        return None
    return Path(url2pathname(urlsplit(origin["url"]).path))


def source_package(path) -> LawPackage:
    """The package in a source folder (with ``pyproject.toml`` and ``src/``) that is not
    installed; ``FileNotFoundError`` without a manifest."""
    root = find_manifest_dir(path).resolve()
    try:
        project = tomllib.loads((root.parent.parent / "pyproject.toml").read_text("utf-8"))
        name, version = project["project"]["name"], project["project"]["version"]
    except (OSError, ValueError, KeyError, TypeError):
        name, version = root.name, "(no version)"
    return LawPackage(str(name), str(version), root.name, None, root)


# Lookup


def refresh() -> None:
    """Forget the packages found and their checks; the next lookup reads them again."""
    _scan.cache_clear()
    _lookup.cache_clear()
    _element_lookup.cache_clear()


def installed_law(name: str) -> PackageLawSpec | None:
    """The installed law ``name``, the same object at every call; None when no installed
    distribution offers it. :class:`LawPackageError` when one does and it is refused."""
    if not isinstance(name, str):
        return None
    found = _lookup(tuple(sys.path), name)
    if isinstance(found, LawPackageError):
        raise LawPackageError(found.subject, found.errors)
    return found


@cache
def _lookup(path, name) -> PackageLawSpec | LawPackageError | None:
    packages = _scan(path)
    owners = [p for p in packages if name in p.names("laws")]
    if not owners:
        labels = " and ".join(p.label for p in packages if name in p.names("elements"))
        fault = LawPackageError(f"Law {name!r} of {labels}", [not_a_law(name)])
        return fault if labels else None
    labels = " and ".join(p.label for p in owners)
    own = reserved_name(name, "laws")
    if own:
        message = f"the name {own} belongs to nw-ticonstit and is also used by {labels}; "
        return LawPackageError(f"Law {name!r}", [message + "rename the item"])
    if len({p.distribution for p in owners}) > 1:
        return LawPackageError(
            f"Law {name!r}",
            [f"the name is offered by more than one installed distribution: {labels}; "
             "uninstall all but one"],
        )  # fmt: skip
    try:
        return owners[0].law(name)
    except LawPackageError as exc:
        return exc
    except Exception as exc:  # a fault met in one package must not stop other laws
        text = f"the package cannot be read: {type(exc).__name__}: {exc}"
        return LawPackageError(f"Law {name!r} of {labels}", [text])


def offered_by(name: str) -> str:
    """The installed distributions that offer law ``name``, as text; empty when none does or
    the name is reserved, which needs no search."""
    if reserved_name(name, "laws"):
        return ""
    return " and ".join(p.label for p in law_packages() if name in p.names("laws"))


def installed_law_names() -> list[str]:
    """Sorted names of the installed laws that can be used; checks each one."""
    path = tuple(sys.path)
    names = {name for package in _scan(path) for name in package.names("laws")}
    return sorted(name for name in names if isinstance(_lookup(path, name), PackageLawSpec))


def installed_element(name: str) -> ElementTable | None:
    """The checked table of the installed element ``name``, the same object at every call;
    None when no installed distribution offers it. :class:`LawPackageError` when one does and
    it is refused."""
    if not isinstance(name, str):
        return None
    found = _element_lookup(tuple(sys.path), name)
    if isinstance(found, LawPackageError):
        raise LawPackageError(found.subject, found.errors)
    return found


@cache
def _element_lookup(path, name) -> ElementTable | LawPackageError | None:
    owners = [p for p in _scan(path) if name in p.names("elements")]
    if not owners:
        return None
    labels = " and ".join(p.label for p in owners)
    own = reserved_name(name, "elements")
    if own:
        message = f"the name {own} belongs to NumerixWeave and is also used by {labels}; "
        return LawPackageError(f"Element {name!r}", [message + "rename the item"])
    if len({p.distribution for p in owners}) > 1:
        return LawPackageError(
            f"Element {name!r}",
            [f"the name is offered by more than one installed distribution: {labels}; "
             "uninstall all but one"],
        )  # fmt: skip
    try:
        return owners[0].element(name)
    except LawPackageError as exc:
        return exc
    except Exception as exc:  # a fault met in one package must not stop other elements
        text = f"the package cannot be read: {type(exc).__name__}: {exc}"
        return LawPackageError(f"Element {name!r} of {labels}", [text])


def installed_element_names() -> list[str]:
    """Sorted names of the installed elements that can be used; checks each one."""
    path = tuple(sys.path)
    names = {name for package in _scan(path) for name in package.names("elements")}
    return sorted(n for n in names if isinstance(_element_lookup(path, n), ElementTable))
