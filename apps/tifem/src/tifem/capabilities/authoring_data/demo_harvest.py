"""Enumerate FEM demo configs, validate them against SimConfig and classify their traits.

Entry point: :func:`harvest_demos`. Works per ``config*.yaml`` (variants of one
demo can differ in physics); only ``META_KEYS_TO_STRIP`` is removed before
validation, and a config that still fails is reported by name in
:attr:`HarvestResult.failures`, never dropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from tifem.capabilities.authoring_data.evidence import EvidenceLevel
from tifem.capabilities.authoring_data.source_inventory import discover_demos, source_root

if TYPE_CHECKING:  # pragma: no cover - typing only, no runtime taichi import
    from tifem.Sim_managers.config.schema import SimConfig

#: The only known non-schema meta block; a new unknown key must fail loudly, not be stripped.
META_KEYS_TO_STRIP: frozenset[str] = frozenset({"demo_RMT"})

#: Per-material block names in schema order; back-fill always materializes ``Physical``.
MATERIAL_BLOCK_ATTRS: tuple[str, ...] = (
    "Physical",
    "Elastic",
    "Plastic",
    "HyperElastic",
    "GTN",
    "EOS",
    "PF_model",
    "Thermal",
    "Cohesive",
    "Law",
)


@dataclass(frozen=True)
class DemoTraits:
    """Dispatch-relevant traits of one validated demo config; absent blocks read as ``None`` / ``False``."""

    analysis_type: str | None
    formulation: str | None
    thermal_enabled: bool
    damage_enabled: bool
    damage_model: str | None
    pf_type: str | None
    solver_approach: str | None
    phi_solver: str | None
    pf_viscosity: float | None
    pf_viscosity_asb: float | None
    pf_coupling: str | None
    #: One entry per material: its ``type`` string (e.g. ``"JohnsonCook"``).
    material_types: tuple[str, ...]
    #: One entry per material: the sorted-canonical-order block names it carries.
    material_blocks: tuple[tuple[str, ...], ...]
    output_format: str | None
    output_mode: str | None


@dataclass(frozen=True)
class HarvestedDemo:
    """One validated and classified demo config; ``demo`` is the directory name shared by variants."""

    demo: str
    config_path: Path
    name: str
    traits: DemoTraits
    evidence: EvidenceLevel = EvidenceLevel.demo_backed


@dataclass(frozen=True)
class UnharvestableConfig:
    """One config that would not validate, reported by name with the pydantic/YAML errors."""

    demo: str
    config_path: Path
    reason: str
    errors: tuple[str, ...]


@dataclass(frozen=True)
class HarvestResult:
    """The full harvest: every discovered config lands in exactly one of the two buckets."""

    repo_root: Path
    harvested: tuple[HarvestedDemo, ...]
    failures: tuple[UnharvestableConfig, ...]

    def demo_names(self) -> tuple[str, ...]:
        """Distinct demo directory names across both buckets, in first-seen order."""
        seen: dict[str, None] = {}
        for h in self.harvested:
            seen.setdefault(h.demo, None)
        for f in self.failures:
            seen.setdefault(f.demo, None)
        return tuple(seen)

    def for_demo(self, demo: str) -> tuple[HarvestedDemo, ...]:
        """Successfully-harvested records attributed to demo directory ``demo``."""
        return tuple(h for h in self.harvested if h.demo == demo)

    @property
    def is_clean(self) -> bool:
        """True iff every discovered config validated (no fail-loud findings)."""
        return not self.failures

    def raise_for_failures(self) -> None:
        """Raise :class:`DemoHarvestError` naming every failure, if any."""
        if self.failures:
            raise DemoHarvestError(self.failures)


class DemoHarvestError(RuntimeError):
    """Raised on request when demo configs won't validate; names every offender."""

    def __init__(self, failures: tuple[UnharvestableConfig, ...]) -> None:
        self.failures = tuple(failures)
        body = "\n".join(f"  - {f.demo} [{f.config_path}]: {f.reason}" for f in self.failures)
        super().__init__(
            f"{len(self.failures)} demo config(s) failed to validate after meta-strip:\n{body}"
        )


def _classify(cfg: SimConfig) -> DemoTraits:
    """Extract dispatch-relevant traits from a validated :class:`SimConfig`."""
    mech = cfg.physics.mechanics
    thermal = cfg.physics.thermal
    damage = cfg.physics.damage
    damage_solver = cfg.solver.damage
    output = cfg.output

    material_types: list[str] = []
    material_blocks: list[tuple[str, ...]] = []
    for mat in cfg.materials:
        mat_type = getattr(mat, "type", None)
        if mat_type is None:
            # Defensive: validated materials always carry a ``type``.
            continue
        material_types.append(mat_type)
        material_blocks.append(
            tuple(attr for attr in MATERIAL_BLOCK_ATTRS if getattr(mat, attr, None) is not None)
        )

    return DemoTraits(
        analysis_type=getattr(mech, "analysis_type", None),
        formulation=getattr(mech, "formulation", None),
        thermal_enabled=bool(thermal is not None and thermal.enabled),
        damage_enabled=bool(damage is not None and damage.enabled),
        damage_model=(damage.model if damage is not None else None),
        pf_type=(damage.pf_type if damage is not None else None),
        solver_approach=(damage.solver_approach if damage is not None else None),
        phi_solver=(
            getattr(damage_solver.phi_solver, "type", None) if damage_solver is not None else None
        ),
        pf_viscosity=(damage.pf_viscosity if damage is not None else None),
        pf_viscosity_asb=(damage.pf_viscosity_asb if damage is not None else None),
        pf_coupling=(damage.pf_coupling if damage is not None else None),
        material_types=tuple(material_types),
        material_blocks=tuple(material_blocks),
        output_format=getattr(output, "format", None),
        output_mode=getattr(output, "mode", None),
    )


def _strip_meta(raw: dict[str, Any]) -> dict[str, Any]:
    """Drop known non-schema meta keys before ``SimConfig`` validation."""
    return {k: v for k, v in raw.items() if k not in META_KEYS_TO_STRIP}


def _harvest_one(
    demo: str,
    config_path: Path,
    sim_config_cls: type[SimConfig],
    validation_error_cls: type[Exception],
) -> HarvestedDemo | UnharvestableConfig:
    """Load, meta-strip, validate and classify one ``config*.yaml``; per-config problems are returned, not raised."""
    try:
        with config_path.open(encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        if not isinstance(raw, dict):
            raise ValueError(f"root of YAML must be a mapping, got {type(raw).__name__!r}")
    except Exception as exc:
        msg = f"YAML load error: {exc}"
        return UnharvestableConfig(demo=demo, config_path=config_path, reason=msg, errors=(msg,))

    stripped = _strip_meta(raw)

    try:
        cfg = sim_config_cls.model_validate(stripped)
    except validation_error_cls as exc:  # pydantic.ValidationError
        errors = tuple(
            f"{'.'.join(str(loc) for loc in e['loc'])}: {e['msg']}"
            for e in exc.errors()  # type: ignore[attr-defined]
        )
        reason = f"SimConfig validation failed ({len(errors)} error(s)): " + "; ".join(errors)
        return UnharvestableConfig(demo=demo, config_path=config_path, reason=reason, errors=errors)

    # Classify inside the per-config guard so one bad config never aborts the harvest.
    try:
        return HarvestedDemo(
            demo=demo,
            config_path=config_path,
            name=cfg.name,
            traits=_classify(cfg),
        )
    except Exception as exc:
        msg = f"trait classification failed: {exc}"
        return UnharvestableConfig(demo=demo, config_path=config_path, reason=msg, errors=(msg,))


def harvest_demos(repo_root: Path | None = None, *, strict: bool = False) -> HarvestResult:
    """Harvest and classify every FEM demo config under ``repo_root``.

    ``strict=True`` raises :class:`DemoHarvestError` instead of collecting failures.
    """
    # Deferred import keeps module import free of taichi.
    from pydantic import ValidationError

    from tifem.Sim_managers.config.schema import SimConfig

    root = repo_root if repo_root is not None else source_root()

    harvested: list[HarvestedDemo] = []
    failures: list[UnharvestableConfig] = []
    for record in discover_demos(root):
        for config_path in record.config_paths:
            outcome = _harvest_one(record.name, config_path, SimConfig, ValidationError)
            if isinstance(outcome, HarvestedDemo):
                harvested.append(outcome)
            else:
                failures.append(outcome)

    result = HarvestResult(
        repo_root=root,
        harvested=tuple(harvested),
        failures=tuple(failures),
    )
    if strict:
        result.raise_for_failures()
    return result


__all__ = [
    "MATERIAL_BLOCK_ATTRS",
    "META_KEYS_TO_STRIP",
    "DemoHarvestError",
    "DemoTraits",
    "HarvestResult",
    "HarvestedDemo",
    "UnharvestableConfig",
    "harvest_demos",
]
