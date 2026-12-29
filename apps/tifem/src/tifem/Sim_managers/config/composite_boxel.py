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

``interface`` is either that single card, which governs every pair of phases, or a list of
cards that each add a ``pair`` key: an unordered pair of phase ids (tiprpo's pair code of the
sorted pair; ``[p, p]`` is the interface between two touching bodies of phase ``p``) or
``default`` for the pairs the list does not name; or, with a body-labelled geometry (tiprpo
format version 2), a ``bodies`` key: an unordered pair of body ids, the one interface between
those two bodies (plies). An interface takes its body pair's card, else its phase pair's card,
else the default. A key may be listed once; an interface present in the geometry with no card,
and a listed pair or body pair absent from the geometry (most likely a typo), are refused when
the route is built (the schema does not read the geometry file). tifft's
``composite_boxel.interface`` takes and validates the same cards
(``tests/cross_package/test_composite_boxel_interface_cards.py``); its pairwise bundle has no
body labels and phases 0-3 only, so it refuses ``bodies``, ``[p, p]`` and higher phase ids when
it builds the pair records.

Users write one ``Elastic`` card per phase, isotropic or anisotropic with at most one
``orientation`` entry (the phase's fixed rotation, material to global), claiming the phase's
mesh region
(pure phase ``p`` is region ``p``, also for every body of phase ``p``). The pair regions belong to
this route, as tifft's runtime pair materials do: ``4 + pair code`` in a version-1 geometry,
``n_phases + 1 + pair code`` in a version-2 geometry (its pair table lists the phase pairs that
occur). Which regions those are depends on the geometry file, so a card claiming one is refused
when the route is built.

The route is quasi-static small strain on full-integration HEX8 in f64. ``scope_problems``
lists every other combination with the reason it is refused.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import SimConfig

#: Largest phase id a pair card can name: tiprpo's ``MAX_PHASES - 1`` (phase ids fit int16).
MAX_PHASE_ID = 2**15 - 2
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


class CompositeBoxelPairInterfaceConfig(CompositeBoxelInterfaceConfig):
    """One entry of a per-pair ``composite_boxel.interface`` list: a Chen card plus its key.

    The key is exactly one of ``pair`` and ``bodies``. ``pair`` is an unordered pair of phase
    ids (``[0, 2]`` and ``[2, 0]`` are the same pair, tiprpo's pair code of ``(0, 2)``;
    ``[1, 1]`` the interfaces between touching bodies of phase 1), or ``"default"`` for every
    interface the list does not cover. ``bodies`` is an unordered pair of body ids of a
    body-labelled geometry: the interface between those two bodies. The other keys are those
    of the single card.
    """

    pair: tuple[int, int] | Literal["default"] | None = Field(
        default=None,
        description=(
            "Unordered pair of phase ids ([p, p] for touching bodies of phase p) this card "
            "governs, or 'default' for every interface not covered. Exclusive with 'bodies'."
        ),
    )
    bodies: tuple[int, int] | None = Field(
        default=None,
        description=(
            "Unordered pair of body ids (body-labelled geometry, tiprpo format version 2): the "
            "card of the interface between these two bodies. Exclusive with 'pair'."
        ),
    )

    @model_validator(mode="after")
    def _known_pair(self) -> CompositeBoxelPairInterfaceConfig:
        if (self.pair is None) == (self.bodies is None):
            raise ValueError(
                "a composite_boxel.interface list card needs exactly one of 'pair' (phase ids "
                "or 'default') and 'bodies' (body ids)"
            )
        if self.bodies is not None:
            a, b = self.bodies
            if a == b or a < 0 or b < 0:
                raise ValueError(
                    f"composite_boxel.interface bodies {list(self.bodies)} must name two "
                    "different body ids (>= 0)"
                )
            return self
        if self.pair == "default":
            return self
        i, j = self.pair
        if not (0 <= i <= MAX_PHASE_ID and 0 <= j <= MAX_PHASE_ID):
            raise ValueError(
                f"composite_boxel.interface pair {list(self.pair)} must join phase ids in "
                f"0..{MAX_PHASE_ID} (tiprpo MAX_PHASES)"
            )
        return self

    @property
    def pair_key(self) -> tuple[int, int] | None:
        """The sorted phase pair; ``None`` for the default card and for a body card."""
        if self.pair is None or self.pair == "default":
            return None
        return tuple(sorted(self.pair))

    @property
    def body_key(self) -> tuple[int, int] | None:
        """The sorted body pair; ``None`` unless this is a body card."""
        return None if self.bodies is None else tuple(sorted(self.bodies))

    @property
    def card_key(self) -> tuple[str, int, int] | None:
        """``("bodies", a, b)``, ``("pair", i, j)`` (sorted) or ``None`` for the default."""
        if self.bodies is not None:
            return ("bodies", *self.body_key)
        key = self.pair_key
        return None if key is None else ("pair", *key)


def _check_pair_cards(
    cards: list[CompositeBoxelPairInterfaceConfig],
) -> list[CompositeBoxelPairInterfaceConfig]:
    if not cards:
        raise ValueError("composite_boxel.interface list needs at least one card")
    seen: set[tuple[str, int, int] | None] = set()
    for card in cards:
        key = card.card_key
        if key in seen:
            name = "pair 'default'" if key is None else f"{key[0]} {list(key[1:])}"
            raise ValueError(
                f"composite_boxel.interface lists {name} more than once; give each phase "
                "pair, each body pair (in either order) and the default at most one card"
            )
        seen.add(key)
    return cards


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
    interface: CompositeBoxelInterfaceConfig | list[CompositeBoxelPairInterfaceConfig] = Field(
        description=(
            "Chen (2021) cohesive interface of the pair elements (tifft's spelling): one card "
            "for every pair, or a list of cards each keyed by 'pair' (an unordered pair of "
            "phase ids, or 'default' for the pairs not listed) or by 'bodies' (an unordered "
            "pair of body ids of a body-labelled geometry)."
        ),
    )

    @model_validator(mode="after")
    def _unique_pairs(self) -> CompositeBoxelConfig:
        if isinstance(self.interface, list):
            _check_pair_cards(self.interface)
        return self

    def unused_pair_cards(self, present_pairs) -> list[tuple[int, int]]:
        """Sorted pairs the list names that are not among ``present_pairs`` (any order).

        A single card and a ``default`` card are never unused: they cover whatever is present.
        """
        if not isinstance(self.interface, list):
            return []
        present = {tuple(sorted((int(a), int(b)))) for a, b in present_pairs}
        return sorted(
            card.pair_key
            for card in self.interface
            if card.pair_key is not None and card.pair_key not in present
        )

    def unused_body_cards(self, present_body_pairs) -> list[tuple[int, int]]:
        """Sorted body pairs the list names that are not among ``present_body_pairs``."""
        if not isinstance(self.interface, list):
            return []
        present = {tuple(sorted((int(a), int(b)))) for a, b in present_body_pairs}
        return sorted(
            card.body_key
            for card in self.interface
            if card.body_key is not None and card.body_key not in present
        )

    def card_index(
        self, plus_phase: int, minus_phase: int, bodies: tuple[int, int] | None = None
    ) -> int | None:
        """List index of the card governing an interface; ``None`` for a single card.

        The interface between ``bodies`` (when given) takes the card of that body pair, else
        the card of its phase pair (either order), else the default. Raises ``ValueError``
        naming the interface when there is none.
        """
        if not isinstance(self.interface, list):
            return None
        key = tuple(sorted((int(plus_phase), int(minus_phase))))
        body_key = None if bodies is None else tuple(sorted(int(b) for b in bodies))
        by_pair = default = None
        for index, card in enumerate(self.interface):
            if body_key is not None and card.body_key == body_key:
                return index
            if card.pair_key == key:
                by_pair = index
            elif card.pair is not None and card.pair_key is None:
                default = index
        if by_pair is not None:
            return by_pair
        if default is None:
            where = "" if body_key is None else f"body pair {list(body_key)} ("
            close = "" if body_key is None else ")"
            raise ValueError(
                f"composite_boxel.interface has no card for {where}phase pair {list(key)}"
                f"{close} and no 'default' card; add a card with pair: "
                f"{list(key)} or one with pair: default"
            )
        return default

    def interface_card(
        self, plus_phase: int, minus_phase: int, bodies: tuple[int, int] | None = None
    ) -> CompositeBoxelInterfaceConfig:
        """The card governing an interface (see :meth:`card_index`)."""
        index = self.card_index(plus_phase, minus_phase, bodies)
        return self.interface if index is None else self.interface[index]


#: Preconditioners that assume (block_jacobi, additive_schwarz) or build from (hp_multigrid's
#: aggregation) a symmetric positive definite operator.
_SPD_PRECONDITIONERS = frozenset({"block_jacobi", "additive_schwarz", "hp_multigrid"})


def _phase_card_problems(config: SimConfig) -> list[str]:
    problems = []
    for card in config.materials:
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
            )
            if getattr(card, name) is not None
        ]
        if blocks:
            problems.append(
                f"material {card.id} carries {blocks}; the phases of a composite boxel are "
                "linear elastic in the local laminate solve"
            )
        model = getattr(card.Elastic, "model", None)
        if card.type != "Elastic" or model not in ("isotropic", "anisotropic"):
            problems.append(
                f"material {card.id} must be an isotropic or anisotropic Elastic card "
                "(type='Elastic', Elastic.model 'isotropic' or 'anisotropic'): the local solve "
                "takes one constant stiffness per phase"
            )
        problems.extend(_orientation_problems(card, model))
    return problems


def _orientation_problems(card, model) -> list[str]:
    """One fixed rotation per anisotropic phase card, on the card's own phase regions only."""
    orientation = card.orientation
    if orientation is None:
        return []
    if model != "anisotropic":
        return [
            f"material {card.id} carries an orientation, which only an anisotropic Elastic card "
            "uses on this route"
        ]
    problems = []
    if len(orientation.palette) != 1:
        problems.append(
            f"material {card.id} orientation has {len(orientation.palette)} palette entries; "
            "a composite-boxel phase has one fixed orientation (one entry)"
        )
    foreign = sorted(
        {int(r) for a in orientation.assignments for r in a.regions}
        - {int(r) for r in card.regions}
    )
    if foreign:
        problems.append(
            f"material {card.id} orientation assigns region(s) {foreign} the card does not "
            "claim; the orientation applies to the card's whole phase, including its pair "
            "elements"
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
    elif isinstance(getattr(mesh, "precrack_block", None), str):
        problems.append("mesh.precrack_block: the grouped operator has no cohesive elements")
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
