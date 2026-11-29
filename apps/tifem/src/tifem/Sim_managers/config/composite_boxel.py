"""The ``composite_boxel`` config block: composite boxels with a Chen (2021) cohesive interface.

A composite boxel is a HEX8 element cut by one plane between two phases. Its response is the
ticonstit surface-jump laminate (``ticonstit.CompositeLocalCZM_ti``): the two phase strains, a
displacement jump on the plane governed by the frictionless Chen-2021 traction-separation law,
and the interface damage per Gauss point. The per-element geometry (plus fraction, normal, cut
area density) comes from the tiprpo writer
(``tiprpo.pre.microstructure.composite_boxel_mesh.write_composite_boxel_geometry``).

The ``interface`` keys, types and defaults are those of tifft's ``composite_boxel.interface``
block, so one interface card reads the same in both apps. ``geometry`` is the one tifem-only
key: tifft reads its geometry from the microstructure bundle, tifem from the file written next
to the voxel mesh.

Users write one isotropic ``Elastic`` card per phase, claiming the phase's mesh region
(pure phase ``p`` is region ``p``); the pair regions ``4 + pair code`` belong to this route, as
tifft's runtime pair materials do.

The route is quasi-static small strain on full-integration HEX8 in f64. ``scope_problems``
lists every other combination with the reason it is refused.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import SimConfig

#: Mesh regions of the pair elements (runtime ids ``4 + pair code`` of the tiprpo writer).
PAIR_REGIONS = frozenset(range(4, 10))
#: Mesh region of elements holding three or more phases.
MULTIPHASE_REGION = 10
#: Krylov methods that assume a symmetric operator; the softening tangent is not symmetric.
_SYMMETRIC_KRYLOV = frozenset({"cg", "minres"})


class CompositeBoxelInterfaceConfig(BaseModel):
    """Frictionless Chen (2021) cohesive interface on the pair elements.

    ``t0n`` / ``t0t``: normal and shear strengths (stress units). ``GIc`` / ``GIIc``: mode I and
    mode II fracture energies (energy per area). ``eta_shape`` in (0, 1) sets the elastic
    stiffness ``K = t0^2 / (2 (1 - eta_shape) Gc)``; the softening branch is linear from
    ``s0 = t0 / K`` to ``sc = 2 Gc / t0``. ``residual`` and ``bulk_coupling`` keep tifft's
    spelling; this route runs ``nonlinear`` and ``none``.
    """

    model_config = ConfigDict(extra="forbid")

    model: Literal["chen2021"] = "chen2021"
    t0n: float = Field(gt=0.0, description="Normal strength (stress units).")
    t0t: float = Field(gt=0.0, description="Shear strength (stress units).")
    GIc: float = Field(gt=0.0, description="Mode I fracture energy (energy per area).")
    GIIc: float = Field(gt=0.0, description="Mode II fracture energy (energy per area).")
    eta_shape: float = Field(
        gt=0.0,
        lt=1.0,
        default=0.99,
        description="Chen shape parameter: K = t0^2 / (2 (1 - eta_shape) Gc).",
    )
    mu_interface: float = Field(default=0.0, description="Friction coefficient; must be 0.")
    residual: Literal["nonlinear", "condensed_linear"] = Field(
        default="nonlinear",
        description=(
            "Local surface-jump problem at the live strain ('nonlinear'). tifft's "
            "'condensed_linear' shortcut is refused here."
        ),
    )
    bulk_coupling: Literal["none", "constituent_degradation"] = Field(
        default="none",
        description=(
            "How bulk damage reaches the pair elements; only 'none' (no bulk damage) is "
            "supported on this route."
        ),
    )

    @model_validator(mode="after")
    def _frictionless(self) -> CompositeBoxelInterfaceConfig:
        if self.mu_interface != 0.0:
            raise ValueError(
                "composite_boxel.interface frictionless specialization requires "
                f"mu_interface=0; got {self.mu_interface}"
            )
        if self.residual != "nonlinear":
            raise ValueError(
                "composite_boxel.interface.residual='condensed_linear' is tifft's linear-FFT "
                "shortcut (exact only before the interface softens); the tifem route always "
                "solves the local surface-jump problem. Use residual='nonlinear'."
            )
        if self.bulk_coupling != "none":
            raise ValueError(
                "composite_boxel.interface.bulk_coupling='constituent_degradation' needs a bulk "
                "phase field on the composite elements, which tifem does not run yet. Use "
                "bulk_coupling='none'."
            )
        return self


class CompositeBoxelConfig(BaseModel):
    """Composite boxels with a cohesive interface (experimental)."""

    model_config = ConfigDict(extra="forbid")

    geometry: Path = Field(
        description=(
            "Per-element composite-boxel geometry NPZ written by tiprpo "
            "(write_composite_boxel_geometry), one row per mesh element in mesh-file order. "
            "A relative path resolves like mesh.file."
        ),
    )
    interface: CompositeBoxelInterfaceConfig = Field(
        description="Chen (2021) cohesive interface of the pair elements (tifft's spelling).",
    )


#: Preconditioners that assume (block_jacobi, additive_schwarz) or build from (hp_multigrid's
#: aggregation) a symmetric positive definite operator.
_SPD_PRECONDITIONERS = frozenset({"block_jacobi", "additive_schwarz", "hp_multigrid"})


def _phase_card_problems(config: SimConfig) -> list[str]:
    problems = []
    for card in config.materials:
        pair = sorted(set(card.regions) & PAIR_REGIONS)
        if pair:
            problems.append(
                f"material {card.id} claims pair region(s) {pair}; the pair elements belong to "
                "the composite route (write one card per phase, claiming the phase's region)"
            )
        if MULTIPHASE_REGION in card.regions:
            problems.append(
                f"material {card.id} claims region {MULTIPHASE_REGION} (elements with three or "
                "more phases), which this route does not run"
            )
        blocks = [
            name
            for name in (
                "Plastic",
                "HyperElastic",
                "PF_model",
                "GTN",
                "EOS",
                "Cohesive",
                "Behaviour",
                "Criterion",
                "orientation",
            )
            if getattr(card, name) is not None
        ]
        if blocks:
            problems.append(
                f"material {card.id} carries {blocks}; the phases of a composite boxel are "
                "linear elastic in the local laminate solve"
            )
        if card.type != "Elastic" or card.Elastic is None or card.Elastic.model != "isotropic":
            problems.append(
                f"material {card.id} must be an isotropic Elastic card (type='Elastic', "
                "Elastic.model='isotropic'): the local solve takes one isotropic stiffness per "
                "phase"
            )
    return problems


def scope_problems(config: SimConfig) -> list[str]:
    """Every reason ``config`` cannot run with a ``composite_boxel`` block (empty when it can)."""
    problems = []
    mechanics = config.physics.mechanics
    if mechanics.analysis_type != "quasi_static":
        problems.append(
            f"physics.mechanics.analysis_type={mechanics.analysis_type!r}: the route is "
            "quasi-static only"
        )
    if mechanics.formulation != "small_strain":
        problems.append(
            f"physics.mechanics.formulation={mechanics.formulation!r}: the Chen interface "
            "laminate is a small-strain law"
        )
    if mechanics.eigenstrains:
        problems.append("physics.mechanics.eigenstrains are not applied by the local solve")
    mesh = config.mesh
    if mesh.element_type != "hex8" or mesh.dim != 3:
        problems.append(
            f"mesh.element_type={mesh.element_type!r}, dim={mesh.dim}: composite boxels are 3-D "
            "HEX8 voxel elements"
        )
    if mesh.integration != "full" or mesh.hourglass_control != "none":
        problems.append(
            "mesh.integration must be 'full' without hourglass control: the interface state "
            "lives at the eight Gauss points"
        )
    if mesh.volumetric != "standard":
        problems.append(f"mesh.volumetric={mesh.volumetric!r} is not wired for composite boxels")
    if mesh.cohesive_block is not None:
        problems.append("mesh.cohesive_block: the grouped operator has no cohesive elements")
    if config.optimization.ti_type != "f64":
        problems.append(
            f"optimization.ti_type={config.optimization.ti_type!r}: the local surface-jump "
            "solve is f64 only"
        )
    damage = config.physics.damage
    if damage is not None and damage.enabled:
        problems.append(
            "physics.damage is enabled: bulk damage on composite boxels (phase field, erosion, "
            "GTN) is not supported; the interface damage is the only damage"
        )
    thermal = config.physics.thermal
    if thermal is not None and thermal.enabled:
        problems.append("physics.thermal is enabled: the local solve is isothermal")
    solver = config.solver.mechanical
    if solver.type != "newton_krylov":
        problems.append(f"solver.mechanical.type={solver.type!r}: the route needs newton_krylov")
    if solver.linear_solver in _SYMMETRIC_KRYLOV:
        problems.append(
            f"solver.mechanical.linear_solver={solver.linear_solver!r} assumes a symmetric "
            "operator, but the consistent tangent of a softening interface is unsymmetric; use "
            "gmres, gmres_fused, fgmres or bicgstab"
        )
    if solver.preconditioner in _SPD_PRECONDITIONERS:
        problems.append(
            f"solver.mechanical.preconditioner={solver.preconditioner!r} is built for a "
            "symmetric positive definite operator, but a softening interface makes the tangent "
            "unsymmetric and indefinite; use 'diagonal' or 'none'"
        )
    dump = config.output.element_dump
    if dump is not None and dump.enabled:
        problems.append("output.element_dump reads the TL plastic integrators only")
    problems.extend(_phase_card_problems(config))
    return problems
