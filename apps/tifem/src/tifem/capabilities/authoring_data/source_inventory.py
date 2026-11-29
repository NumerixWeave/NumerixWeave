"""TiFEM source discovery by filesystem scan and static inspection (no simulation, no validation).

Entry point: :func:`build_source_inventory` (demos, root guidance triad,
legacy-hint files, regression cross-refs, recipe drift, strategy and axis listings).
Demos are found by scanning for ``config*.yaml``, never by an assumed numeric range.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from tifem.capabilities.authoring_data.evidence import EvidenceLevel

#: The authority-ladder root guidance triad (any may be absent in a distribution checkout).
ROOT_GUIDANCE_FILES: tuple[str, ...] = ("CLAUDE.md", "AGENTS.md", "MONOREPO_LAYOUT.md")

#: Files that identify the workspace root; all of them ship with every checkout.
REPO_ROOT_MARKERS: tuple[str, ...] = ("pyproject.toml", "MONOREPO_LAYOUT.md")

#: Demo tree root, relative to the repo root.
DEMOS_DIR_REL = "examples/fem/demos"

#: Matches ``config.yaml``, ``config_adiabatic.yaml``, ``config.debug_short.yaml``, ...
CONFIG_GLOB = "config*.yaml"

#: Optional (absent outside a dev checkout); every file under it is legacy_hint_only.
SIM_SETUP_SKILL_DIR_REL = "apps/tifem/.claude/skills/sim-setup"

REGRESSION_DIR_REL = "apps/tifem/tests/regression"

#: The top-level *dispatch* axis paths (names only).
DISPATCH_AXIS_PATHS: tuple[str, ...] = (
    "physics.mechanics.analysis_type",
    "physics.damage.enabled",
    "physics.damage.model",
    "physics.thermal.enabled",
    "physics.mechanics.formulation",
    "physics.coupling_mode",
)

# "demo" [+ "_"] + 2 digits [+ one letter] or "RMT"; the non-alnum lookahead
# keeps "demo107" and "Demo10RunStats" from yielding stray tokens.
_DEMO_TOKEN_RE = re.compile(r"demo_?(\d{2}[a-z]?|rmt)(?![A-Za-z0-9])", re.IGNORECASE)


@dataclass(frozen=True)
class RootGuidanceRecord:
    """One root guidance file (top of the authority ladder)."""

    name: str
    path: Path
    present: bool
    evidence: EvidenceLevel = EvidenceLevel.docs_only


@dataclass(frozen=True)
class DemoRecord:
    """One discovered demo directory and its config file(s); no evidence level until harvested."""

    name: str
    dir_path: Path
    config_paths: tuple[Path, ...]


@dataclass(frozen=True)
class LegacyHintFile:
    """One app-local sim-setup skill file; ``legacy_hint_only``, never grounds for ``blocked_source``."""

    path: Path
    role: str  # "skill_doc" | "lessons" | "example" | "other"
    evidence: EvidenceLevel = EvidenceLevel.legacy_hint_only


@dataclass(frozen=True)
class RegressionCrossRef:
    """One regression test file whose name or content mentions a demo token."""

    path: Path
    tokens: tuple[str, ...]
    matched_demos: tuple[str, ...]
    evidence: EvidenceLevel = EvidenceLevel.regression_backed


@dataclass(frozen=True)
class StaleRecipeAuditRecord:
    """One drift finding between the recipe catalogue and the discovered demo set."""

    kind: str
    detail: str
    demo_name: str | None = None


@dataclass(frozen=True)
class SourceInventory:
    """The full discovery result; ``strategies`` / ``schema_axes`` are name listings only."""

    repo_root: Path
    root_guidance: tuple[RootGuidanceRecord, ...]
    demos: tuple[DemoRecord, ...]
    legacy_hint_files: tuple[LegacyHintFile, ...]
    regression_crossrefs: tuple[RegressionCrossRef, ...]
    stale_recipe_audit: tuple[StaleRecipeAuditRecord, ...]
    strategies: tuple[str, ...] = ()
    schema_axes: tuple[str, ...] = ()

    def demo_names(self) -> tuple[str, ...]:
        """Names of every discovered demo directory, in discovery order."""
        return tuple(d.name for d in self.demos)


def find_repo_root(start: Path | None = None) -> Path:
    """Walk up from ``start`` to the directory holding the workspace ``pyproject.toml`` and ``MONOREPO_LAYOUT.md``."""
    here = (start if start is not None else Path(__file__)).resolve()
    for parent in (here, *here.parents):
        if all((parent / name).is_file() for name in REPO_ROOT_MARKERS):
            return parent
    raise RuntimeError(
        f"Could not locate the NumerixWeave repo root by walking up from {here} "
        f"(looked for {', '.join(REPO_ROOT_MARKERS)})"
    )


def discover_root_guidance(repo_root: Path) -> tuple[RootGuidanceRecord, ...]:
    """Confirm the root guidance triad exists."""
    records = []
    for name in ROOT_GUIDANCE_FILES:
        path = repo_root / name
        records.append(RootGuidanceRecord(name=name, path=path, present=path.is_file()))
    return tuple(records)


def discover_demos(repo_root: Path) -> tuple[DemoRecord, ...]:
    """Enumerate every demo directory: any dir with a ``config*.yaml`` anywhere beneath it."""
    demos_dir = repo_root / DEMOS_DIR_REL
    if not demos_dir.is_dir():
        return ()
    records = []
    for entry in sorted(demos_dir.iterdir()):
        if not entry.is_dir():
            continue
        config_paths = tuple(sorted(entry.rglob(CONFIG_GLOB)))
        if not config_paths:
            continue
        records.append(DemoRecord(name=entry.name, dir_path=entry, config_paths=config_paths))
    return tuple(records)


def mark_sim_setup_legacy_hints(repo_root: Path) -> tuple[LegacyHintFile, ...]:
    """Classify every file under the sim-setup skill folder as legacy_hint_only."""
    skill_dir = repo_root / SIM_SETUP_SKILL_DIR_REL
    if not skill_dir.is_dir():
        return ()
    records = []
    for path in sorted(skill_dir.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(skill_dir).parts
        if path.name == "SKILL.md":
            role = "skill_doc"
        elif path.name == "lessons.md":
            role = "lessons"
        elif "examples" in rel_parts:
            role = "example"
        else:
            role = "other"
        records.append(LegacyHintFile(path=path, role=role))
    return tuple(records)


def _demo_token_prefix(demo_name: str) -> str:
    """The token-matchable prefix of a demo dir name (e.g. '10', '04b', 'rmt')."""
    if demo_name.lower().startswith("demo_"):
        return demo_name[len("demo_") :].lower()
    return demo_name.split("_", 1)[0].lower()


def crossref_regression_files(
    repo_root: Path, demos: tuple[DemoRecord, ...]
) -> tuple[RegressionCrossRef, ...]:
    """Cross-reference regression test files against discovered demo tokens via each demo's own prefix."""
    regression_dir = repo_root / REGRESSION_DIR_REL
    if not regression_dir.is_dir():
        return ()

    prefix_to_names: dict[str, list[str]] = {}
    for demo in demos:
        prefix_to_names.setdefault(_demo_token_prefix(demo.name), []).append(demo.name)

    records = []
    for path in sorted(regression_dir.glob("test_*.py")):
        # errors="replace": a stray non-UTF-8 byte must not crash the inventory.
        text = path.read_text(encoding="utf-8", errors="replace")
        haystack = f"{path.name}\n{text}"
        tokens = sorted({m.group(1).lower() for m in _DEMO_TOKEN_RE.finditer(haystack)})
        if not tokens:
            continue
        matched: list[str] = []
        for token in tokens:
            matched.extend(prefix_to_names.get(token, ()))
        records.append(
            RegressionCrossRef(
                path=path,
                tokens=tuple(tokens),
                matched_demos=tuple(sorted(set(matched))),
            )
        )
    return tuple(records)


def audit_stale_recipe_catalogue(
    repo_root: Path, demos: tuple[DemoRecord, ...]
) -> tuple[StaleRecipeAuditRecord, ...]:
    """Diff the recipe catalogue constants against the discovered demos (introspection only, no validation)."""
    records: list[StaleRecipeAuditRecord] = []

    try:
        from tifem.capabilities.support import recipes as _recipes_mod
    except Exception as exc:
        records.append(
            StaleRecipeAuditRecord(
                kind="audit_unavailable",
                detail=f"could not import capability recipe authority for audit: {exc}",
            )
        )
        return tuple(records)

    discovered_names = {d.name for d in demos}

    catalogued_demo_dirs: set[str] = set()
    for rel_path in getattr(_recipes_mod, "_DEMO_CONFIGS", []):
        parts = Path(rel_path).parts  # (..., "demos", "<demo_dir>", "config*.yaml")
        if len(parts) >= 4:
            catalogued_demo_dirs.add(parts[3])

    for name in sorted(discovered_names - catalogued_demo_dirs):
        records.append(
            StaleRecipeAuditRecord(
                kind="demo_missing_from_recipe_catalogue",
                detail=(
                    f"{name!r} is discoverable under {DEMOS_DIR_REL}/ but recipes.py's "
                    "hard-coded _DEMO_CONFIGS list does not include it"
                ),
                demo_name=name,
            )
        )

    for name in sorted(catalogued_demo_dirs - discovered_names):
        records.append(
            StaleRecipeAuditRecord(
                kind="recipe_entry_not_discovered",
                detail=(
                    f"recipes.py's _DEMO_CONFIGS references {name!r}, but no such demo "
                    f"directory was discovered under {DEMOS_DIR_REL}/"
                ),
                demo_name=name,
            )
        )

    sim_setup_dir = getattr(_recipes_mod, "_SIM_SETUP_EXAMPLES_DIR", None)
    if sim_setup_dir is not None:
        records.append(
            StaleRecipeAuditRecord(
                kind="sim_setup_examples_still_globbed",
                detail=(
                    f"recipes.py still globs the retired sim-setup examples dir "
                    f"({sim_setup_dir}); recipes must come from {DEMOS_DIR_REL}/ only"
                ),
            )
        )

    return tuple(records)


def list_strategies() -> tuple[str, ...]:
    """Distinct strategy class names in ``SolveStrategyOrchestrator._STRATEGY_MAP`` (``()`` if not importable)."""
    try:
        from tifem.Sim_managers.strategies import SolveStrategyOrchestrator
    except Exception:  # pragma: no cover - defensive: never crash the audit
        return ()

    names: dict[str, None] = {}
    for strategy_cls in SolveStrategyOrchestrator._STRATEGY_MAP.values():
        names[strategy_cls.__name__] = None
    return tuple(names)


def list_schema_axes() -> tuple[str, ...]:
    """List the top-level dispatch axis paths (:data:`DISPATCH_AXIS_PATHS`)."""
    return DISPATCH_AXIS_PATHS


def build_source_inventory(repo_root: Path | None = None) -> SourceInventory:
    """Build the full :class:`SourceInventory` for ``repo_root`` (default: real workspace root)."""
    root = repo_root if repo_root is not None else find_repo_root()
    demos = discover_demos(root)
    return SourceInventory(
        repo_root=root,
        root_guidance=discover_root_guidance(root),
        demos=demos,
        legacy_hint_files=mark_sim_setup_legacy_hints(root),
        regression_crossrefs=crossref_regression_files(root, demos),
        stale_recipe_audit=audit_stale_recipe_catalogue(root, demos),
        strategies=list_strategies(),
        schema_axes=list_schema_axes(),
    )


__all__ = [
    "CONFIG_GLOB",
    "DEMOS_DIR_REL",
    "DISPATCH_AXIS_PATHS",
    "REGRESSION_DIR_REL",
    "ROOT_GUIDANCE_FILES",
    "SIM_SETUP_SKILL_DIR_REL",
    "DemoRecord",
    "LegacyHintFile",
    "RegressionCrossRef",
    "RootGuidanceRecord",
    "SourceInventory",
    "StaleRecipeAuditRecord",
    "audit_stale_recipe_catalogue",
    "build_source_inventory",
    "crossref_regression_files",
    "discover_demos",
    "discover_root_guidance",
    "find_repo_root",
    "list_schema_axes",
    "list_strategies",
    "mark_sim_setup_legacy_hints",
]
