#!/usr/bin/env python3
"""Enforce the NumerixWeave workspace dependency graph.

Per MONOREPO_LAYOUT.md §3, the monorepo enforces a strict DAG between workspace
members. The rules are defined in INVARIANTS.md under the tags cited below
(``INV-DG-1..6`` and ``INV-IMP-4``):

                  ticonstit  ◄──────┐
                      ▲              │
                      │              │
                  tisolvers          │
                      ▲              │
           ┌──────────┼──────────┐   │
           │          │          │   │
         tifem      tifft       tipf │
           │          │          │   │
           └──────────┼──────────┘   │
                      │              │
                (bundles: meta only) │
                      └──────────────┘

Rules enforced by this script:

  R1. Libraries (``libs/*``) are pure leaves (``INV-DG-1``).
      A library MUST NOT depend on any other workspace member — not on another
      library, not on an application, not on a bundle. Constitutive models and
      solvers are composed at runtime via callables/objects; ``tisolvers`` must
      stay unaware of ``ticonstit``'s existence so it can solve any physics.

  R2. Applications (``apps/*``) may depend on libraries, never on other apps
      (``INV-DG-2``).
      ``tifem``/``tifft``/``tipf`` may each list ``ticonstit`` or ``tisolvers``
      in their dependencies, but ``apps/tifem`` may NOT depend on
      ``apps/tifft`` (or vice-versa). Shared app-level code gets promoted to a
      lib instead of creating a cross-app dependency.

  R3. Bundles (``bundles/*``) may depend on any lib and any app but not on
      other bundles (``INV-DG-3``). A bundle is a zero-code dependency set;
      cross-bundle deps would defeat their purpose as minimal
      workflow-specific installs.

  R4. Apps carry no constitutive algorithm (``INV-IMP-4``).
      Every ``apps/*/src/**/*.py`` file is parsed and the identifiers that
      appear in CODE (names, attributes, def/class names, arguments,
      keywords, imports — not comments or docstrings) are checked against
      ``IMP4_BANNED_IDENTIFIERS``: return-map, criterion, hardening and
      spectral-constitutive helpers that belong in ``ticonstit``. The few
      reviewed uses that only consume a ticonstit object (for example
      ``constit.criterion``) are listed in ``IMP4_ALLOWED``.

  R5. Dependencies on workspace members are bounded (``INV-DG-4``).
      When an application or a bundle names another workspace member, the
      requirement carries a ``>=`` lower bound that the member's current
      version satisfies and a ``<`` upper bound at the member's next minor
      version for 0.x (``nw-ticonstit>=0.18.0,<0.19``), or its next major
      version from 1.0 on. uv ignores version specifiers on workspace
      sources, so without this check a library could bump its minor version
      while a consumer's published metadata still excludes it, and nothing in
      the workspace would notice until a user's install failed.

  R6. Bundles carry no code (``INV-DG-5``).
      A bundle directory holds only ``pyproject.toml``, ``README.md`` and
      ``LICENSE``, and its ``[tool.uv.build-backend]`` sets
      ``module-name = []`` so ``uv_build`` produces a wheel with metadata
      only. Without that setting uv_build demands a module, which is how a
      "temporary" ``__init__.py`` would creep in.

  R7. Libraries and applications have no backend requirements or Taichi extra.
      The sole bundle requires nw-engine in base dependencies. The workspace
      root selects one development backend (INV-DG-6).

Members are identified by their ``[project].name`` (the distribution name,
``nw-`` + the import name, e.g. ``nw-tifem`` for ``import tifem``), so the
rules hold whatever a member is called; the tier comes from its directory.

Both ``[project].dependencies`` and every entry in
``[project.optional-dependencies]`` (extras) are checked — a forbidden
workspace member buried in an extra is just as much a rule violation as one
in core deps, because ``pip install nw-tifem[full]`` would still pull it.

Usage::

    python tools/check_dependency_graph.py              # check cwd workspace
    python tools/check_dependency_graph.py --root PATH  # check arbitrary root
    python tools/check_dependency_graph.py --json       # machine-readable out

Exit codes::

    0  no violations
    1  one or more rule violations (human-readable report on stderr)
    2  usage / parse error (e.g. malformed pyproject, missing workspace)

This is a zero-external-dependency script. It parses TOML with the stdlib ``tomllib``.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import tomllib

# ---------------------------------------------------------------------------
# Tier model
# ---------------------------------------------------------------------------

TIER_LIBS = "libs"
TIER_APPS = "apps"
TIER_BUNDLES = "bundles"

TIERS: tuple[str, ...] = (TIER_LIBS, TIER_APPS, TIER_BUNDLES)

# For each tier, the set of tiers its members MAY NOT depend on.
# Rationale (short form):
#   libs     → depends on nothing internal (R1: pure leaves)
#   apps     → may depend on libs; never on other apps or bundles
#   bundles  → may depend on libs/apps; never on other bundles
FORBIDDEN: dict[str, frozenset[str]] = {
    TIER_LIBS: frozenset({TIER_LIBS, TIER_APPS, TIER_BUNDLES}),
    TIER_APPS: frozenset({TIER_APPS, TIER_BUNDLES}),
    TIER_BUNDLES: frozenset({TIER_BUNDLES}),
}

# Human-readable rule labels used in the violation report.
RULE_LABELS: dict[tuple[str, str], str] = {
    (TIER_LIBS, TIER_LIBS): "R1: libraries must be pure leaves (no lib→lib)",
    (TIER_LIBS, TIER_APPS): "R1: libraries must be pure leaves (no lib→app)",
    (TIER_LIBS, TIER_BUNDLES): "R1: libraries must be pure leaves (no lib→bundle)",
    (TIER_APPS, TIER_APPS): "R2: no app→app dependencies",
    (TIER_APPS, TIER_BUNDLES): "R2: apps must not depend on bundles",
    (TIER_BUNDLES, TIER_BUNDLES): "R3: no bundle→bundle dependencies",
}


# R4 (INV-IMP-4): identifiers of constitutive recovery algorithms. Their
# presence in app code means a return map, criterion, hardening law or
# spectral-constitutive helper was written outside ticonstit.
IMP4_BANNED_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "_coupled_return",
        "_assemble_local_residual",
        "_assemble_local_system",
        "_algorithmic_tangent",
        "_criterion_value",
        "_criterion_value_grad",
        "spd_exp",
        "spd_log",
        "dlog_spd",
        "criterion",
        "hardening",
        "value_grad",
        "value_grad_hess",
        "static_yield",
        "local_residual",
        "local_jacobian",
        "trial_kirchhoff",
        "segment_ceiling",
    }
)

# Reviewed uses of a banned identifier, keyed by POSIX path relative to the
# workspace root. Each one consumes a ticonstit object or names a config
# discriminator; none implements the algorithm.
IMP4_ALLOWED: dict[str, frozenset[str]] = {
    # ``constit.criterion.make_param_type`` — reads the ticonstit criterion.
    "apps/tifem/src/tifem/FE_integrators/FE_integrator_Disp_Generalized_GTN.py": frozenset(
        {"criterion"}
    ),
    # Compile-time signature built from the config's class discriminators.
    "apps/tifem/src/tifem/Sim_managers/factories/material_factory.py": frozenset(
        {"criterion", "hardening"}
    ),
    # ``criterion_component(...)`` result handed to ticonstit's builder.
    "apps/tifft/src/tifft/Sim_managers/factories/material_factory.py": frozenset({"criterion"}),
    # Phase-field crack-density local terms of the composite PF energy.
    "apps/tifft/src/tifft/domains/composite_bulk_pf.py": frozenset(
        {"local_residual", "local_jacobian"}
    ),
}

IMP4_RULE_LABEL = "R4: apps carry no constitutive algorithm (INV-IMP-4)"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Member:
    """One workspace member as seen by the dep-graph checker."""

    name: str  # canonicalised PEP 503 name (lowercase, hyphens)
    raw_name: str  # original name as declared in pyproject
    tier: str  # "libs" | "apps" | "bundles"
    path: Path  # path to the pyproject.toml file
    deps_core: tuple[str, ...]  # canonicalised [project].dependencies
    deps_extras: dict[str, tuple[str, ...]]  # extra name → deps (canonicalised)
    version: str = ""  # [project].version
    # Raw requirement strings with their location ("dependencies" or
    # "optional-dependencies.<extra>"), kept for the R5 bound check.
    requirements: tuple[tuple[str, str], ...] = ()


@dataclass
class Violation:
    """A single rule breach."""

    source: Member
    dep_name: str  # canonicalised
    dep_owner: Member  # the member that owns the forbidden dep
    location: str  # "dependencies" or "optional-dependencies.<extra>"

    @property
    def rule_label(self) -> str:
        return RULE_LABELS.get(
            (self.source.tier, self.dep_owner.tier),
            f"cross-tier {self.source.tier}→{self.dep_owner.tier}",
        )

    def format_human(self) -> str:
        rel = self.source.path
        return (
            f"  ✗ {self.source.raw_name} ({self.source.tier}/)\n"
            f"      forbidden dep: {self.dep_owner.raw_name}  ({self.dep_owner.tier}/)\n"
            f"      located in:    [{self.location}]\n"
            f"      rule violated: {self.rule_label}\n"
            f"      declared at:   {rel}"
        )

    def as_dict(self) -> dict[str, str]:
        return {
            "source": self.source.raw_name,
            "source_tier": self.source.tier,
            "source_path": str(self.source.path),
            "dep": self.dep_owner.raw_name,
            "dep_tier": self.dep_owner.tier,
            "location": self.location,
            "rule": self.rule_label,
        }


@dataclass(frozen=True)
class Imp4Violation:
    """A banned constitutive-algorithm identifier in app source (R4)."""

    path: str  # POSIX path relative to the workspace root
    line: int
    identifier: str

    def format_human(self) -> str:
        return (
            f"  ✗ {self.path}:{self.line}\n"
            f"      banned identifier: {self.identifier}\n"
            f"      rule violated:     {IMP4_RULE_LABEL}"
        )

    def as_dict(self) -> dict[str, str | int]:
        return {
            "path": self.path,
            "line": self.line,
            "identifier": self.identifier,
            "rule": IMP4_RULE_LABEL,
        }


BUNDLE_RULE_LABEL = "R6: bundles carry no code (INV-DG-5)"

# The only files a bundle directory may contain.
BUNDLE_ALLOWED_FILES: frozenset[str] = frozenset({"pyproject.toml", "README.md", "LICENSE"})

# Cache and OS litter that is never packaged and never committed.
_IGNORED_NAMES: frozenset[str] = frozenset({"__pycache__", ".DS_Store"})


@dataclass(frozen=True)
class BundleViolation:
    """A bundle that carries code or could build a module (R6)."""

    bundle: str  # POSIX path of the bundle directory relative to the root
    reason: str

    def format_human(self) -> str:
        return (
            f"  ✗ {self.bundle}\n"
            f"      problem:       {self.reason}\n"
            f"      rule violated: {BUNDLE_RULE_LABEL}"
        )

    def as_dict(self) -> dict[str, str]:
        return {"bundle": self.bundle, "reason": self.reason, "rule": BUNDLE_RULE_LABEL}


BACKEND_RULE_LABEL = "R7: the Taichi backend is chosen by a bundle (INV-DG-6)"

# The two distributions that provide the `taichi` import package.
TAICHI = "taichi"
NW_ENGINE = "nw-engine"
BACKENDS: frozenset[str] = frozenset({TAICHI, NW_ENGINE})
_REQUESTED_EXTRAS_RE = re.compile(r"^\s*[A-Za-z0-9][A-Za-z0-9._-]*\s*\[([^\]]*)\]")


@dataclass(frozen=True)
class BackendViolation:
    """A Taichi backend requirement in the wrong place (R7)."""

    source: str  # raw name of the member or bundle, or "workspace root"
    location: str
    reason: str

    def format_human(self) -> str:
        return (
            f"  ✗ {self.source}\n"
            f"      located in:    [{self.location}]\n"
            f"      problem:       {self.reason}\n"
            f"      rule violated: {BACKEND_RULE_LABEL}"
        )

    def as_dict(self) -> dict[str, str]:
        return {
            "source": self.source,
            "location": self.location,
            "reason": self.reason,
            "rule": BACKEND_RULE_LABEL,
        }


BOUND_RULE_LABEL = "R5: workspace dependencies carry a SemVer-minor bound (INV-DG-4)"


@dataclass(frozen=True)
class BoundViolation:
    """A workspace-member requirement whose version bounds break R5."""

    source: str  # raw name of the consuming member
    requirement: str  # the requirement string as declared
    location: str
    reason: str

    def format_human(self) -> str:
        return (
            f"  ✗ {self.source}: {self.requirement!r}\n"
            f"      located in:    [{self.location}]\n"
            f"      problem:       {self.reason}\n"
            f"      rule violated: {BOUND_RULE_LABEL}"
        )

    def as_dict(self) -> dict[str, str]:
        return {
            "source": self.source,
            "requirement": self.requirement,
            "location": self.location,
            "reason": self.reason,
            "rule": BOUND_RULE_LABEL,
        }


@dataclass
class CheckResult:
    members: list[Member] = field(default_factory=list)
    violations: list[Violation] = field(default_factory=list)
    imp4_violations: list[Imp4Violation] = field(default_factory=list)
    bound_violations: list[BoundViolation] = field(default_factory=list)
    bundle_violations: list[BundleViolation] = field(default_factory=list)
    backend_violations: list[BackendViolation] = field(default_factory=list)
    parse_errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (
            not self.violations
            and not self.imp4_violations
            and not self.bound_violations
            and not self.bundle_violations
            and not self.backend_violations
            and not self.parse_errors
        )


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

# Strip off version specs, extras, and environment markers; keep just the name.
# Handles: "nw-tifem", "nw-tifem>=0.4", "nw-tifem[viz,mesh]>=0.4",
#          "mlx>=0.18; sys_platform == 'darwin'", "holoviews[recommended]>=1.22"
_DEP_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")

# PEP 503 canonicalisation: lowercase, collapse _/./- runs to a single -.
_NORM_RE = re.compile(r"[-_.]+")


def extract_dep_name(dep: str) -> str:
    """Return the bare package name from a PEP 508 dependency specifier."""
    m = _DEP_NAME_RE.match(dep)
    return m.group(1) if m else ""


def canonicalize(name: str) -> str:
    """PEP 503 name normalisation."""
    return _NORM_RE.sub("-", name).lower()


# One version clause of a specifier set, e.g. ``>=0.16.2`` or ``<0.17``.
_SPEC_CLAUSE_RE = re.compile(r"(~=|===|==|!=|<=|>=|<|>)\s*([0-9][0-9A-Za-z.*+!_-]*)")


def release_tuple(version: str) -> tuple[int, ...]:
    """Return the numeric release segment of ``version`` (``"0.16.2rc1"`` → ``(0, 16, 2)``)."""
    parts: list[int] = []
    for piece in version.split("."):
        m = re.match(r"\d+", piece)
        if not m:
            break
        parts.append(int(m.group(0)))
        if m.group(0) != piece:
            break
    return tuple(parts)


def _padded(version: tuple[int, ...], n: int = 3) -> tuple[int, ...]:
    return version + (0,) * max(0, n - len(version))


def expected_upper_bound(version: str) -> tuple[int, ...]:
    """Next minor version for 0.x, next major from 1.0 on (``0.16.2`` → ``(0, 17)``)."""
    major, minor = _padded(release_tuple(version))[:2]
    return (0, minor + 1) if major == 0 else (major + 1,)


def requirement_specifiers(requirement: str) -> list[tuple[str, str]]:
    """Return the ``(operator, version)`` clauses of a PEP 508 requirement."""
    body = requirement.split(";", 1)[0]
    m = _DEP_NAME_RE.match(body)
    rest = body[m.end() :] if m else body
    rest = re.sub(r"^\s*\[[^\]]*\]", "", rest)
    return _SPEC_CLAUSE_RE.findall(rest)


def bound_problem(requirement: str, member_version: str) -> str | None:
    """Explain why ``requirement`` breaks R5 for a member at ``member_version``, or None."""
    clauses = requirement_specifiers(requirement)
    lowers = [v for op, v in clauses if op == ">="]
    uppers = [v for op, v in clauses if op == "<"]
    others = [f"{op}{v}" for op, v in clauses if op not in (">=", "<")]
    if others:
        return f"use only '>=' and '<' clauses, found {', '.join(others)}"
    if len(lowers) != 1 or len(uppers) != 1:
        return "needs exactly one '>=' lower bound and one '<' upper bound"
    current = _padded(release_tuple(member_version))
    lower = _padded(release_tuple(lowers[0]))
    if lower > current:
        return f"lower bound {lowers[0]} excludes the member's version {member_version}"
    want = expected_upper_bound(member_version)
    if _padded(release_tuple(uppers[0])) != _padded(want):
        want_text = ".".join(str(x) for x in want)
        return f"upper bound must be <{want_text} for a member at {member_version}"
    return None


def _load_pyproject(path: Path) -> dict:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _collect_deps(data: dict) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
    """Extract core deps and extras deps as canonicalised name tuples."""
    project = data.get("project", {}) or {}
    core_raw = project.get("dependencies", []) or []
    extras_raw = project.get("optional-dependencies", {}) or {}

    def _canon_list(items: Iterable[str]) -> tuple[str, ...]:
        out = []
        for item in items:
            name = extract_dep_name(item)
            if name:
                out.append(canonicalize(name))
        return tuple(out)

    core = _canon_list(core_raw)
    extras = {extra_name: _canon_list(items) for extra_name, items in extras_raw.items()}
    return core, extras


def load_member(pyproject_path: Path, tier: str) -> Member:
    """Read one member pyproject.toml and return a populated Member."""
    data = _load_pyproject(pyproject_path)
    project = data.get("project", {}) or {}
    raw_name = project.get("name")
    if not raw_name:
        raise ValueError(f"{pyproject_path}: [project].name is required")
    core, extras = _collect_deps(data)
    requirements = [(req, "dependencies") for req in project.get("dependencies", []) or []]
    for extra_name, items in (project.get("optional-dependencies", {}) or {}).items():
        requirements.extend((req, f"optional-dependencies.{extra_name}") for req in items)
    return Member(
        name=canonicalize(raw_name),
        raw_name=raw_name,
        tier=tier,
        path=pyproject_path,
        deps_core=core,
        deps_extras=extras,
        version=str(project.get("version", "")),
        requirements=tuple(requirements),
    )


# ---------------------------------------------------------------------------
# R4 source scan
# ---------------------------------------------------------------------------


def _code_identifiers(tree: ast.AST) -> Iterable[tuple[str, int]]:
    """Yield ``(identifier, line)`` for every name used in code (not prose)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            yield node.id, node.lineno
        elif isinstance(node, ast.Attribute):
            yield node.attr, node.lineno
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield node.name, node.lineno
        elif isinstance(node, ast.arg):
            yield node.arg, node.lineno
        elif isinstance(node, ast.keyword) and node.arg:
            yield node.arg, node.value.lineno
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                yield alias.asname or alias.name.split(".")[-1], node.lineno


def scan_app_sources(root: Path) -> tuple[list[Imp4Violation], list[str]]:
    """Scan ``apps/*/src/**/*.py`` for banned identifiers (R4)."""
    violations: list[Imp4Violation] = []
    errors: list[str] = []
    for path in sorted(root.glob("apps/*/src/**/*.py")):
        rel = path.relative_to(root).as_posix()
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (SyntaxError, UnicodeDecodeError) as exc:
            errors.append(f"{rel}: {exc}")
            continue
        allowed = IMP4_ALLOWED.get(rel, frozenset())
        seen: set[tuple[str, int]] = set()
        for name, line in _code_identifiers(tree):
            if name in IMP4_BANNED_IDENTIFIERS and name not in allowed:
                seen.add((name, line))
        violations.extend(Imp4Violation(rel, line, name) for name, line in sorted(seen))
    return violations, errors


# ---------------------------------------------------------------------------
# Discovery + checking
# ---------------------------------------------------------------------------


def discover_members(root: Path) -> tuple[list[Member], list[str]]:
    """Walk libs/, apps/, bundles/ and collect members. Returns (members, errors)."""
    members: list[Member] = []
    errors: list[str] = []

    for tier in TIERS:
        tier_root = root / tier
        if not tier_root.is_dir():
            continue
        for entry in sorted(tier_root.iterdir()):
            if not entry.is_dir():
                continue
            pp = entry / "pyproject.toml"
            if not pp.is_file():
                # Directory without a pyproject — scaffold in progress. Skip quietly.
                continue
            try:
                members.append(load_member(pp, tier))
            except Exception as exc:
                errors.append(f"{pp}: {exc}")

    return members, errors


def check_workspace(root: Path) -> CheckResult:
    """Run the full dep-graph check against ``root``. Returns a CheckResult."""
    members, errors = discover_members(root)
    result = CheckResult(members=members, parse_errors=errors)
    if errors:
        return result

    imp4, imp4_errors = scan_app_sources(root)
    result.imp4_violations.extend(imp4)
    result.parse_errors.extend(imp4_errors)
    if imp4_errors:
        return result

    by_name: dict[str, Member] = {m.name: m for m in members}

    for src in members:
        forbidden_tiers = FORBIDDEN[src.tier]

        # `src`/`forbidden_tiers` are bound as defaults rather than closed
        # over: the closure is redefined each iteration, and binding makes
        # that explicit instead of relying on call order.
        def _check(
            dep_name: str,
            location: str,
            src: Member = src,
            forbidden_tiers: frozenset[str] = forbidden_tiers,
        ) -> None:
            owner = by_name.get(dep_name)
            if owner is None:
                return  # external dep (PyPI); not our concern
            if owner.name == src.name:
                # Self-reference: the PEP 621 ``full = ["<pkg>[all,extras]"]``
                # idiom lists the package's own name in its own extras to
                # compose a "union of all extras" install. That's a standard
                # packaging pattern, not a cross-member dependency.
                return
            if owner.tier in forbidden_tiers:
                result.violations.append(
                    Violation(
                        source=src,
                        dep_name=dep_name,
                        dep_owner=owner,
                        location=location,
                    )
                )

        # Check core deps.
        for dep_name in src.deps_core:
            _check(dep_name, "dependencies")

        # Check each extras group.
        for extra_name, extra_deps in src.deps_extras.items():
            for dep_name in extra_deps:
                _check(dep_name, f"optional-dependencies.{extra_name}")

    result.bound_violations.extend(check_bounds(members))
    result.bundle_violations.extend(check_bundles(root, members))
    try:
        result.backend_violations.extend(check_backend(root, members))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        result.parse_errors.append(f"{root / 'pyproject.toml'}: {exc}")
    return result


def check_bundles(root: Path, members: list[Member]) -> list[BundleViolation]:
    """R6: a bundle directory holds no code and builds no module."""
    out: list[BundleViolation] = []
    for member in members:
        if member.tier != TIER_BUNDLES:
            continue
        bundle_dir = member.path.parent
        rel = bundle_dir.relative_to(root).as_posix()
        extra = sorted(
            path.relative_to(bundle_dir).as_posix()
            for path in bundle_dir.rglob("*")
            if path.is_file()
            and not _IGNORED_NAMES.intersection(path.relative_to(bundle_dir).parts)
            and path.relative_to(bundle_dir).as_posix() not in BUNDLE_ALLOWED_FILES
        )
        if extra:
            out.append(
                BundleViolation(rel, f"files other than {sorted(BUNDLE_ALLOWED_FILES)}: {extra}")
            )
        backend = (
            _load_pyproject(member.path).get("tool", {}).get("uv", {}).get("build-backend", {})
        )
        if backend.get("module-name") != []:
            out.append(BundleViolation(rel, "[tool.uv.build-backend] must set module-name = []"))
    return out


def _requested_extras(requirement: str) -> set[str]:
    match = _REQUESTED_EXTRAS_RE.match(requirement.split(";", 1)[0])
    if not match:
        return set()
    return {canonicalize(extra.strip()) for extra in match.group(1).split(",") if extra.strip()}


def check_backend(root: Path, members: list[Member]) -> list[BackendViolation]:
    """Check release and development backend requirements (INV-DG-6)."""
    out = []
    bundles = [m.name for m in members if m.tier == TIER_BUNDLES]
    if bundles != ["numerixweave-engine"]:
        out.append(BackendViolation("workspace", "bundles", "expected only numerixweave-engine"))

    member_names = {m.name for m in members}
    for member in members:
        bundle = member.tier == TIER_BUNDLES
        if bundle and member.deps_core.count(NW_ENGINE) != 1:
            out.append(
                BackendViolation(member.raw_name, "dependencies", "bundle requires nw-engine")
            )
        if any(canonicalize(extra) == TAICHI for extra in member.deps_extras):
            out.append(
                BackendViolation(member.raw_name, "optional-dependencies", "obsolete taichi extra")
            )
        for requirement, location in member.requirements:
            name = canonicalize(extract_dep_name(requirement))
            if name in member_names and TAICHI in _requested_extras(requirement):
                out.append(
                    BackendViolation(member.raw_name, location, "requested obsolete taichi extra")
                )
            if name in BACKENDS and not (
                bundle and name == NW_ENGINE and location == "dependencies"
            ):
                out.append(
                    BackendViolation(member.raw_name, location, f"unexpected backend {name}")
                )

    deps = _load_pyproject(root / "pyproject.toml").get("project", {}).get("dependencies", [])
    if sum(canonicalize(extract_dep_name(dep)) in BACKENDS for dep in deps) != 1:
        out.append(BackendViolation("workspace", "dependencies", "select one development backend"))
    return out


def check_bounds(members: list[Member]) -> list[BoundViolation]:
    """R5: bounds on application and bundle requirements that name a workspace member."""
    by_name = {m.name: m for m in members}
    out: list[BoundViolation] = []
    for src in members:
        if src.tier == TIER_LIBS:
            continue  # a library naming a member is already an R1 violation
        for requirement, location in src.requirements:
            owner = by_name.get(canonicalize(extract_dep_name(requirement)))
            if owner is None or owner.name == src.name:
                continue
            problem = bound_problem(requirement, owner.version)
            if problem:
                out.append(BoundViolation(src.raw_name, requirement, location, problem))
    return out


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def format_human_report(result: CheckResult, root: Path) -> str:
    lines: list[str] = []
    lines.append(f"NumerixWeave dependency-graph check — root: {root}")
    lines.append("")

    if result.parse_errors:
        lines.append("parse errors:")
        for err in result.parse_errors:
            lines.append(f"  ! {err}")
        lines.append("")

    lines.append(f"members discovered: {len(result.members)}")
    tier_counts = dict.fromkeys(TIERS, 0)
    for m in result.members:
        tier_counts[m.tier] += 1
    lines.append("  " + "  ".join(f"{t}={tier_counts[t]}" for t in TIERS))
    lines.append("")

    others = (
        result.imp4_violations,
        result.bound_violations,
        result.bundle_violations,
        result.backend_violations,
    )
    if not result.violations and not any(others):
        lines.append("✓ no dependency-graph violations")
        return "\n".join(lines)

    total = len(result.violations) + sum(len(group) for group in others)
    lines.append(f"✗ {total} violation(s):")
    lines.append("")
    for v in result.violations:
        lines.append(v.format_human())
        lines.append("")
    for v in result.imp4_violations:
        lines.append(v.format_human())
        lines.append("")
    for v in (*result.bound_violations, *result.bundle_violations, *result.backend_violations):
        lines.append(v.format_human())
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _default_root() -> Path:
    """Walk upward from this script to find the workspace root."""
    here = Path(__file__).resolve()
    for parent in (here.parent, *here.parents):
        if (parent / "pyproject.toml").is_file() and (parent / "libs").is_dir():
            return parent
    return Path.cwd()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Enforce the NumerixWeave workspace dependency graph."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Workspace root (auto-detected from script location if omitted).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of a human report.",
    )
    args = parser.parse_args(argv)

    root = (args.root or _default_root()).resolve()
    if not (root / "libs").is_dir() and not (root / "apps").is_dir():
        sys.stderr.write(f"error: {root} does not look like a NumerixWeave workspace\n")
        return 2

    result = check_workspace(root)

    if args.json:
        payload = {
            "root": str(root),
            "members": [
                {"name": m.raw_name, "tier": m.tier, "path": str(m.path)} for m in result.members
            ],
            "violations": [v.as_dict() for v in result.violations],
            "imp4_violations": [v.as_dict() for v in result.imp4_violations],
            "bound_violations": [v.as_dict() for v in result.bound_violations],
            "bundle_violations": [v.as_dict() for v in result.bundle_violations],
            "backend_violations": [v.as_dict() for v in result.backend_violations],
            "parse_errors": result.parse_errors,
            "ok": result.ok,
        }
        print(json.dumps(payload, indent=2))
    else:
        report = format_human_report(result, root)
        stream = sys.stdout if result.ok else sys.stderr
        print(report, file=stream)

    if result.parse_errors:
        return 2
    if not result.ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
