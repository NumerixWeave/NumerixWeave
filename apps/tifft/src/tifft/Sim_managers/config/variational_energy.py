"""Variational-energy pilot identity and fail-closed route guards.

The deck block is ``solver.variational_energy`` (``VariationalEnergyRouteConfig`` in the
schema), selected only by ``solver.route: variational_energy``; it shares
:class:`VariationalEqualGcInterfaceConfig`. The frozen identity and the guards below describe
the proof-of-concept pilot runs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

EnergyProfile = Literal["V0_bulk_variational", "V1_equal_gc_interface"]
EnergySolver = Literal[
    "energy_plbfgs",
    "energy_lbfgsb_reference",
    "energy_trust_region",
]
PopulationKind = Literal[
    "elastic_isotropic",
    "elastic_anisotropic",
    "constituent_mixture",
]


class VariationalEqualGcInterfaceConfig(BaseModel):
    """Explicit diagnostic cohesive model; never aliases legacy Chen21."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    model: Literal["variational_equal_gc"] = "variational_equal_gc"
    t0n_MPa: float = Field(gt=0.0)
    t0t_MPa: float = Field(gt=0.0)
    GIc_N_per_mm: float = Field(gt=0.0)
    GIIc_N_per_mm: float = Field(gt=0.0)
    eta_shape: float = Field(default=0.99, gt=0.0, lt=1.0)
    mu_interface: Literal[0.0] = 0.0

    @model_validator(mode="after")
    def _require_equal_toughness(self) -> VariationalEqualGcInterfaceConfig:
        if self.GIc_N_per_mm != self.GIIc_N_per_mm:
            raise ValueError(
                "V1_equal_gc_interface requires explicit GIc == GIIc; "
                "toughnesses are never averaged or selected implicitly"
            )
        return self


class VariationalEnergyConfig(BaseModel):
    """Frozen physical/model identity for the experimental energy route."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    bulk_coupling: Literal["energy"] = "energy"
    profile: EnergyProfile
    cap_policy: Literal["none"] = "none"
    precision: Literal["f64"] = "f64"
    mechanics_formulation: Literal["small_strain"] = "small_strain"
    strain_scale: float = Field(gt=0.0)
    energy_density_scale_MPa: float = Field(gt=0.0)
    parent_schema: Literal["accepted_anchor_v1"] = "accepted_anchor_v1"
    interface: VariationalEqualGcInterfaceConfig | None = None

    @model_validator(mode="after")
    def _profile_contract(self) -> VariationalEnergyConfig:
        if self.profile == "V0_bulk_variational" and self.interface is not None:
            raise ValueError("V0_bulk_variational has no local interface model")
        if self.profile == "V1_equal_gc_interface" and self.interface is None:
            raise ValueError(
                "V1_equal_gc_interface requires an explicit variational_equal_gc interface block"
            )
        return self


@dataclass(frozen=True)
class SourceProvenance:
    """Identity of the source, index, and executing worktree state."""

    source_revision: str
    index_identity_sha256: str
    worktree_identity_sha256: str
    staged_changes: bool
    unstaged_changes: bool
    untracked_paths: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.source_revision:
            raise ValueError("source revision must be nonempty")
        for name in ("index_identity_sha256", "worktree_identity_sha256"):
            value = getattr(self, name)
            if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")


@dataclass(frozen=True)
class EnergyRouteContext:
    """Facts resolved from the real fixture/deck, not from user-facing labels."""

    provenance: SourceProvenance
    grid_dims: tuple[int, int, int]
    material_populations: tuple[str, ...]
    microstructure_kind: str
    finite_strain: bool = False
    legacy_cap_enabled: bool = False

    def __post_init__(self) -> None:
        if len(self.grid_dims) != 3 or any(
            not isinstance(value, int) or isinstance(value, bool) or value < 2
            for value in self.grid_dims
        ):
            raise ValueError("grid_dims must contain three integer dimensions of at least two")
        if not self.microstructure_kind:
            raise ValueError("microstructure_kind must be nonempty")


@dataclass(frozen=True)
class VariationalEnergyRouteBinding:
    """Resolved route object for inventory-only driver checks."""

    config: VariationalEnergyConfig
    solver_id: EnergySolver
    context: EnergyRouteContext
    implementation_status: Literal["interfaces_frozen_wave0"] = "interfaces_frozen_wave0"

    def inventory(self) -> dict[str, object]:
        """Describe this instantiated binding without claiming a solver exists."""
        return {
            "route_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "implementation_status": self.implementation_status,
            "source_provenance": asdict(self.context.provenance),
            "bulk_coupling": self.config.bulk_coupling,
            "model_profile": self.config.profile,
            "solver_id": self.solver_id,
            "cap_policy": self.config.cap_policy,
            "precision": self.config.precision,
            "strain_scale": self.config.strain_scale,
            "energy_density_scale_MPa": self.config.energy_density_scale_MPa,
            "parent_schema": self.config.parent_schema,
            "grid_dims": list(self.context.grid_dims),
            "material_populations": list(self.context.material_populations),
            "microstructure_kind": self.context.microstructure_kind,
            "interface": (
                self.config.interface.model_dump(mode="json")
                if self.config.interface is not None
                else None
            ),
        }


_SUPPORTED_POPULATIONS = {
    "elastic_isotropic",
    "elastic_anisotropic",
    "constituent_mixture",
}
_SUPPORTED_SOLVERS = {
    "energy_plbfgs",
    "energy_lbfgsb_reference",
    "energy_trust_region",
}


def resolve_variational_energy_route(
    config: VariationalEnergyConfig,
    context: EnergyRouteContext,
    *,
    solver_id: EnergySolver,
) -> VariationalEnergyRouteBinding:
    """Validate the experimental route against resolved physical facts."""
    if context.finite_strain:
        raise ValueError("NW-ENERGY-01 V0/V1 is small-strain only")
    if context.legacy_cap_enabled:
        raise ValueError(
            "NW-ENERGY-01 requires cap_policy='none'; the legacy candidate-dependent cap "
            "cannot be enabled or silently disabled"
        )
    if solver_id not in _SUPPORTED_SOLVERS:
        raise ValueError(f"unsupported variational energy solver {solver_id!r}")
    unknown = tuple(sorted(set(context.material_populations) - _SUPPORTED_POPULATIONS))
    if unknown:
        raise ValueError(
            "unsupported variational material populations (no zero-coupling or isotropic "
            f"fallback): {list(unknown)!r}"
        )
    if not context.material_populations:
        raise ValueError("the variational route requires at least one resolved material population")
    if config.profile == "V0_bulk_variational":
        if context.microstructure_kind not in {"pure", "checkerboard"}:
            raise ValueError(
                "V0_bulk_variational requires a pure or checkerboard fixture; got "
                f"{context.microstructure_kind!r}"
            )
    else:
        if context.microstructure_kind not in {"laminate", "woven_cell"}:
            raise ValueError(
                "V1_equal_gc_interface requires a laminate or woven_cell fixture; got "
                f"{context.microstructure_kind!r}"
            )
        if "constituent_mixture" not in context.material_populations:
            raise ValueError("V1_equal_gc_interface requires a constituent_mixture population")
    return VariationalEnergyRouteBinding(config=config, solver_id=solver_id, context=context)


def legacy_route_inventory() -> dict[str, object]:
    """Explicit control showing that absence of the energy block stays legacy."""
    return {
        "bulk_coupling": "legacy",
        "model_profile": "legacy_chen21",
        "energy_solver": None,
    }
