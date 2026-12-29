"""Taichi-free protocol taxonomy for tipf phase-field models, plus :class:`ExplicitFDStepPlan`.

Axes: arity (binary / N-phase), conservation (Allen-Cahn ``NonConservedPFModel`` vs
Cahn-Hilliard ``ConservedPFModel``), concentration coupling (``ConcentrationCouplingMixin``),
anisotropy and mechanical driving force. The protocols type only the Python orchestration
surface; ``runtime_checkable`` checks names, never ``@ti.func`` numerics.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class ExplicitFDStepPlan:
    """Model-owned kernel stages for one explicit FD step.

    The strategy owns synchronization and boundary write-back. Strategies fetch the plan
    once at construction and reuse it, so a model must not vary it over time.

    Besides the three stage fields, the plan carries the neighbour-read metadata a distributed strategy follows; a
    serial strategy ignores them. Each ``*_halos`` and ``*_sends`` tuple is empty or has one
    entry per stage; the advance stage is pointwise and declares nothing.

    - ``pre_advance_halos`` / ``post_advance_halos`` name, per stage, the fields that stage
      reads at a neighbouring cell. Their ghost planes are current when the stage starts:
      the strategy completes an exchange started earlier, or runs one now. Every name costs
      one exchange, and a field stays current until a stage writes it, so a later stage that
      reads the same unchanged field does not name it again.
    - ``pre_advance_sends`` / ``post_advance_sends`` name, per stage, fields the stage
      produces that a later stage of the same step reads at a neighbour. The strategy posts
      their exchange right after the stage, so it can overlap the stages in between; every
      sent name must appear in the halos of a later stage, which completes it.
    - ``halo_fields`` maps every exchanged name to ``(field, topology)``: the field, and the
      boundary field (a ``boundary_state_fields`` key) whose face policy its ghost planes
      follow. Empty means the exchanged names are boundary fields under their own topology.
    - ``halo_depths`` maps every exchanged name to the number of ghost planes its readers
      need, the footprint it is bound with as a :mod:`tidist` distributed field. Empty means
      the plan declares no footprints.

    Empty halos mean the model declares nothing, which a distributed run refuses.

    ``residual_stages`` is empty or has one stage per ``pre_advance`` stage, which an implicit
    strategy runs in its place inside a residual evaluation. Together they write the same
    ``phis_rates`` as the ``pre_advance`` stages and only what a later residual stage reads, so
    outputs such as the energy density keep their old values. A residual stage reads at a
    neighbour every field its ``pre_advance_halos`` entry names and no other. The accepted
    state always runs the ``pre_advance`` stages. Empty means the residual runs those too.
    """

    pre_advance: tuple[Callable[[], None], ...]
    advance: Callable[[], None]
    post_advance: tuple[Callable[[], None], ...] = ()
    pre_advance_halos: tuple[tuple[str, ...], ...] = ()
    post_advance_halos: tuple[tuple[str, ...], ...] = ()
    pre_advance_sends: tuple[tuple[str, ...], ...] = ()
    post_advance_sends: tuple[tuple[str, ...], ...] = ()
    halo_fields: Mapping[str, tuple[Any, str]] = field(default_factory=dict)
    halo_depths: Mapping[str, int] = field(default_factory=dict)
    residual_stages: tuple[Callable[[], None], ...] = ()

    def __post_init__(self) -> None:
        for stages, entries, name in (
            (self.pre_advance, self.pre_advance_halos, "pre_advance_halos"),
            (self.post_advance, self.post_advance_halos, "post_advance_halos"),
            (self.pre_advance, self.pre_advance_sends, "pre_advance_sends"),
            (self.post_advance, self.post_advance_sends, "post_advance_sends"),
            (self.pre_advance, self.residual_stages, "residual_stages"),
        ):
            if entries and len(entries) != len(stages):
                raise ValueError(f"{name} has {len(entries)} entries for {len(stages)} stages.")
        halos = (
            *(self.pre_advance_halos or ((),) * len(self.pre_advance)),
            *(self.post_advance_halos or ((),) * len(self.post_advance)),
        )
        sends = (
            *(self.pre_advance_sends or ((),) * len(self.pre_advance)),
            *(self.post_advance_sends or ((),) * len(self.post_advance)),
        )
        for index, names in enumerate(sends):
            later = {n for entry in halos[index + 1 :] for n in entry}
            unread = [n for n in names if n not in later]
            if unread:
                raise ValueError(
                    f"fields {unread} are sent after stage {index} but no later stage reads "
                    "them; every sent field must be completed by a later stage's halos."
                )
        if self.halo_fields:
            declared = {n for entry in (*halos, *sends) for n in entry}
            missing = sorted(declared - set(self.halo_fields))
            if missing:
                raise ValueError(f"halo_fields does not describe the exchanged fields {missing}.")
        if self.halo_depths:
            declared = {n for entry in (*halos, *sends) for n in entry}
            missing = sorted(declared - set(self.halo_depths))
            extra = sorted(set(self.halo_depths) - declared)
            if missing or extra:
                raise ValueError(
                    f"halo_depths must name exactly the exchanged fields: missing {missing}, "
                    f"not exchanged {extra}."
                )
            bad = {
                n: d
                for n, d in self.halo_depths.items()
                if isinstance(d, bool) or not isinstance(d, int) or d < 1
            }
            if bad:
                raise ValueError(f"halo_depths must be positive ints; got {bad}.")

    @property
    def declares_halos(self) -> bool:
        """Whether every stage's neighbour reads are declared (a distributed run needs it)."""
        return len(self.pre_advance_halos) == len(self.pre_advance) and len(
            self.post_advance_halos
        ) == len(self.post_advance)


@runtime_checkable
class PFModelBase(Protocol):
    """Universal surface every microstructure-PF model exposes."""

    dtype: type
    n_phases: int

    def free_energy(self, phis, c_i, T): ...
    def gibbs_simplex_project(self, phis, M): ...
    def boundary_state_fields(self) -> Mapping[str, object]:
        """Return the physical state fields addressable by boundary conditions."""

        ...


@runtime_checkable
class ExplicitFDStepModel(PFModelBase, Protocol):
    """Runtime step surface consumed by explicit and implicit FD strategies."""

    n_species: int

    def explicit_fd_step_plan(self) -> ExplicitFDStepPlan: ...


@runtime_checkable
class ExplicitConcentrationModel(Protocol):
    """Models whose concentration update stays explicit inside an implicit-φ step.

    ``dt_c`` is a sufficient forward-Euler stability limit of that update; the FD strategies
    refuse ``model.dt > dt_c`` (unless the concentration update is sub-cycled or linearly
    implicit) and call ``nonfinite_state_fields()`` after every step, raising on a non-empty
    result: the names of the failed state checks (a non-finite field, or a concentration
    outside its admissible range) in the order the step computes them. See issue #977.
    """

    @property
    def dt_c(self) -> float: ...

    def nonfinite_state_fields(self) -> tuple[str, ...]: ...


@runtime_checkable
class ImplicitPhiRateModel(Protocol):
    """Models whose phi-rate stage can be evaluated with a frozen activity gate and a lagged prefactor.

    ``ImplicitFDStrategy`` calls ``freeze_phi_gate()`` at step start (on ``phi^n``), after it
    made the ghost planes of ``phis`` current: the gate reads ``phis`` at neighbours. It swaps
    ``compute_phi_rate`` in the step plan for ``phi_rate_stage(...)``; both flags off must
    reproduce ``compute_phi_rate`` exactly. For a plan with ``residual_stages`` it also calls
    ``phi_rate_stage(..., rates_only=True)`` and swaps the entry at the same position there; a
    model without them need not take the keyword. See issue #977 item 6.
    """

    def freeze_phi_gate(self) -> None: ...
    def phi_rate_stage(
        self, *, frozen_gate: bool, lagged_prefactor: bool
    ) -> Callable[[], None]: ...


@runtime_checkable
class NonConservedPFModel(PFModelBase, Protocol):
    """Allen-Cahn family: φ relaxes along ``-δF/δφ`` without a conservation constraint."""

    def functional_derivative_F_phi(self, phis, lap_i, phase_idx): ...


@runtime_checkable
class ConservedPFModel(PFModelBase, Protocol):
    """Cahn-Hilliard family: φ evolves by ``∇·(M ∇μ)``; protocol only, no implementation."""

    def chemical_potential(self, phis, c_i, T): ...


@runtime_checkable
class MultiphaseNonConservedPF(NonConservedPFModel, Protocol):
    """N-phase Allen-Cahn: N >= 2 order parameters with simplex constraint."""

    def driving_force(self, phis, c_i, T): ...


@runtime_checkable
class BinaryNonConservedPF(NonConservedPFModel, Protocol):
    """Single order-parameter Allen-Cahn; an arity marker with no extra members."""

    ...


@runtime_checkable
class ConcentrationCouplingMixin(Protocol):
    """Models with phase-resolved concentrations ``c_i`` in partition equilibrium.

    KKS (per-cell common-tangent Newton) is the implementation; a grand-potential model
    would satisfy the same protocol.
    """

    def partition_concentrations(self, phis, c, T): ...
    def equilibrium_concentration(self, T): ...
    def mobility_correction(self, T, c_i, c_eq): ...
    def antitrapping(self, phis, c_i, phis_rates, grad_phi_i): ...


@runtime_checkable
class AnisotropyKernel(Protocol):
    """Orientation-dependent gradient-energy coefficient.

    ``KKSModel`` consumes the richer ABC ``ticonstit.Microstructure.anisotropy.base.AnisotropyKernel``,
    not this minimal protocol.
    """

    def kappa(self, grad_phi_i, kappa_iso): ...


class IsotropicAnisotropy:
    """Default :class:`AnisotropyKernel`: returns ``kappa_iso`` unchanged."""

    def kappa(self, grad_phi_i, kappa_iso):
        return kappa_iso


@runtime_checkable
class MechanicalDrivingForce(Protocol):
    """Elastic driving-force contribution added to the chemical driving force.

    ``delta_f(a, b)`` returns a Taichi field on the model's node grid
    (``round(domain_i / space_step + 1)`` per axis), added for transforming ``phase_b``
    toward ``phase_a``. Providers should keep ``delta_f(a, b) == -delta_f(b, a)`` so the
    sum-of-phases constraint gains no source; binary Allen-Cahn reads only ``(1, 0)``.
    """

    version: str
    description: str

    def delta_f(self, phase_a: int, phase_b: int): ...
