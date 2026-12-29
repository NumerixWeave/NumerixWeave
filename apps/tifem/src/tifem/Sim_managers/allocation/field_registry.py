"""Declarative registry of the Taichi fields each physics category needs.

``FIELD_REGISTRY`` maps a category to ``FieldDescriptor``s; ``compute_required_fields`` and
``get_old_state_pairs`` derive the allocated set and the step-acceptance archive pairs. A
descriptor with a ``route`` gate is allocated only when the matching ``AllocationRoute`` flag is
set (``predicates.allocation_route`` derives the flags from the full ``SimConfig``); a gated
``in_place`` archive is not dropped but bound to its current field (``in_place_aliases``).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from tifem.Sim_managers.config.predicates import (
    uses_partial_explicit_spall,
    uses_partial_spall_history,
)

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import PhysicsConfig, SimConfig


class FieldLevel(str, Enum):
    """Allocation level for a field."""

    NODAL = "nodal"
    ELEMENT = "element"
    GP = "gp"
    GLOBAL = "global"


class FieldShape(str, Enum):
    """Shape descriptor for a field."""

    SCALAR = "scalar"
    VECTOR3 = "vector3"
    VOIGT6 = "voigt6"
    MATRIX3 = "matrix3"
    I8 = "i8"
    I32 = "i32"


@dataclass(frozen=True)
class FieldDescriptor:
    """Describes a single Taichi field: name, level, shape, and default dtype.

    ``route`` names the ``AllocationRoute`` flag the field needs (``None``: always allocated).
    ``in_place`` (old-state archives only): with the flag off the archive is not allocated but
    names its current field, so the route updates the state in place.
    """

    name: str
    level: FieldLevel
    shape: FieldShape
    is_old_state: bool = False
    implicit_only: bool = False
    route: str | None = None
    in_place: bool = False


@dataclass(frozen=True)
class AllocationRoute:
    """Operator storage the selected solve route reads; the default (all True) allocates all of it.

    ``mech_tangent``: the tangent diagonal ``GlobalDiag`` and the Newton increment ``dU``
    (implicit Newton, element dump). ``element_tangent``: the dense element tangent ``Ktangent``
    (the same routes, except when the tangent is applied at the quadrature points).
    ``pf_matrix``: the PF element matrices ``KPF(_shear)`` and their diagonals
    ``PF_GlobalDiag(_shear)`` (every PF route except the forward-Euler sweep).
    ``small_strain_archive``: ``Stress0`` / ``Strain0`` (every route except
    the explicit TL phase-field mechanics, which starts from ``Stress_eff0`` and ``U_n``).
    ``eprate``: the GP strain rate (read by the generalized GTN return and the thermal output;
    write-only on the explicit phase-field mechanics). ``material``: the GP material id (thermal).
    ``crack_normal``: the per-GP spall crack normal ``CrackN`` of the experimental
    ``crack_normal`` closure (explicit phase-field mechanics only).
    ``step_archive``: separate start-of-step copies ``Velocity0``, ``Stress_eff0``, ``Phi0``,
    ``Phi0_shear``, ``History0`` and ``History0_shear``; off on the forward-Euler sweep, which
    reads each old value only before it overwrites it (the archives alias their current fields;
    no stagger rollback re-reads them).
    ``pf_increment``: the PF trial increments ``dPhi(_shear)``; off on the forward-Euler sweep,
    where they are always zero (``PF_R`` / ``PF_K`` skip the read at JIT).
    ``gtn_strength_drop``: the plastic strain since coalescence ``CoalStrain(0)`` (implicit
    mechanics with a classical GTN card).
    """

    mech_tangent: bool = True
    element_tangent: bool = True
    pf_matrix: bool = True
    small_strain_archive: bool = True
    eprate: bool = True
    material: bool = True
    crack_normal: bool = True
    step_archive: bool = True
    pf_increment: bool = True
    gtn_strength_drop: bool = True


GENERALIZED_GTN_STATE = {
    "alpha": FieldDescriptor("gtn_alpha", FieldLevel.GP, FieldShape.SCALAR),
    "f": FieldDescriptor("gtn_f", FieldLevel.GP, FieldShape.SCALAR),
    "alphadot": FieldDescriptor("gtn_alphadot", FieldLevel.GP, FieldShape.SCALAR),
    "T": FieldDescriptor("gtn_T", FieldLevel.GP, FieldShape.SCALAR),
    "W": FieldDescriptor("gtn_W", FieldLevel.GP, FieldShape.SCALAR),
    "chi_max": FieldDescriptor("gtn_chi_max", FieldLevel.GP, FieldShape.SCALAR),
    "isnuc": FieldDescriptor("gtn_isnuc", FieldLevel.GP, FieldShape.I32),
    "material_failed": FieldDescriptor("gtn_material_failed", FieldLevel.GP, FieldShape.I32),
    "sigma_pre": FieldDescriptor("gtn_sigma_pre", FieldLevel.GP, FieldShape.VOIGT6),
    "Q": FieldDescriptor("gtn_Q", FieldLevel.GP, FieldShape.MATRIX3),
}
GENERALIZED_GTN_MIRRORS = frozenset(
    {"PEEQ", "VolFrc", "EPrate", "El_Temp", "SNUMX", "IsNuc", "Hydro"}
)


FIELD_REGISTRY: dict[str, list[FieldDescriptor]] = {
    "generalized_gtn_state": list(GENERALIZED_GTN_STATE.values()),
    # mesh geometry and per-element/GP ids: allocated whenever any physics is on, so a
    # thermal-only run (mechanics disabled) still has its connectivity, coordinates and volumes;
    # see lesson L20261107-mskc
    "mesh": [
        FieldDescriptor("position", FieldLevel.NODAL, FieldShape.VECTOR3),
        FieldDescriptor("ICON", FieldLevel.ELEMENT, FieldShape.I32),
        # anisotropy palette index; 0 = identity entry
        FieldDescriptor("orient_id", FieldLevel.ELEMENT, FieldShape.I32),
        FieldDescriptor("material", FieldLevel.GP, FieldShape.I32, route="material"),
        FieldDescriptor("Vol0", FieldLevel.GP, FieldShape.SCALAR),
    ],
    "mechanics_core": [
        FieldDescriptor("Displacement", FieldLevel.NODAL, FieldShape.VECTOR3),
        FieldDescriptor("Displacement0", FieldLevel.NODAL, FieldShape.VECTOR3, is_old_state=True),
        # Newton increment (implicit solves only)
        FieldDescriptor("dU", FieldLevel.NODAL, FieldShape.VECTOR3, route="mech_tangent"),
        FieldDescriptor("Force", FieldLevel.NODAL, FieldShape.VECTOR3),
        # assembled K diagonal: atomic_add of element diagonals, so shared nodes are summed correctly
        FieldDescriptor("GlobalDiag", FieldLevel.NODAL, FieldShape.VECTOR3, route="mech_tangent"),
        # element tangent, (nverts dim) x (nverts dim)
        FieldDescriptor("Ktangent", FieldLevel.ELEMENT, FieldShape.SCALAR, route="element_tangent"),
        FieldDescriptor("Stress", FieldLevel.GP, FieldShape.VOIGT6),
        FieldDescriptor("Strain", FieldLevel.GP, FieldShape.VOIGT6),
        FieldDescriptor(
            "Stress0",
            FieldLevel.GP,
            FieldShape.VOIGT6,
            is_old_state=True,
            route="small_strain_archive",
        ),
        FieldDescriptor(
            "Strain0",
            FieldLevel.GP,
            FieldShape.VOIGT6,
            is_old_state=True,
            route="small_strain_archive",
        ),
    ],
    "mechanics_dynamic": [
        FieldDescriptor("Velocity", FieldLevel.NODAL, FieldShape.VECTOR3),
        FieldDescriptor(
            "Velocity0",
            FieldLevel.NODAL,
            FieldShape.VECTOR3,
            is_old_state=True,
            route="step_archive",
            in_place=True,
        ),
        FieldDescriptor("Acceleration", FieldLevel.NODAL, FieldShape.VECTOR3),
        FieldDescriptor("Mass", FieldLevel.NODAL, FieldShape.SCALAR),
        FieldDescriptor("Time", FieldLevel.GLOBAL, FieldShape.SCALAR),
    ],
    "plasticity": [
        FieldDescriptor("PEEQ", FieldLevel.GP, FieldShape.SCALAR),
        FieldDescriptor("EPrate", FieldLevel.GP, FieldShape.SCALAR, route="eprate"),
        FieldDescriptor("El_Temp", FieldLevel.GP, FieldShape.SCALAR),
        FieldDescriptor(
            "PEEQ0",
            FieldLevel.GP,
            FieldShape.SCALAR,
            is_old_state=True,
            implicit_only=True,
        ),
        FieldDescriptor(
            "EPrate0",
            FieldLevel.GP,
            FieldShape.SCALAR,
            is_old_state=True,
            implicit_only=True,
        ),
        FieldDescriptor(
            "El_Temp0",
            FieldLevel.GP,
            FieldShape.SCALAR,
            is_old_state=True,
            implicit_only=True,
        ),
    ],
    # Rate-form thermal eigenstrain: the temperature at which the mechanics evaluated the
    # eigenstrain (EigTemp, written by every residual) and its committed value (EigTemp0, the
    # temperature of the accepted stress, initialised to the card's stress-free temperature).
    # The increment eps*(T) - eps*(EigTemp0) is rebuilt from the committed pair every pass.
    # Global GP storage (indexed by element id) also under compact plastic storage.
    "eigenstrain_rate_form": [
        FieldDescriptor("EigTemp", FieldLevel.GP, FieldShape.SCALAR),
        FieldDescriptor("EigTemp0", FieldLevel.GP, FieldShape.SCALAR, is_old_state=True),
    ],
    # Corotational rate form with orthotropic expansion: the material -> spatial rotation of
    # each Gauss point, carried like the stress (EigRot0 = Q_n, committed; EigRot = R_half
    # R_half Q_n, written by every residual). Starts at the element orientation.
    "eigenstrain_rate_rotation": [
        FieldDescriptor("EigRot", FieldLevel.GP, FieldShape.MATRIX3),
        FieldDescriptor("EigRot0", FieldLevel.GP, FieldShape.MATRIX3, is_old_state=True),
    ],
    # Finite-strain plastic GP history: elastic b-bar be_t (sym-6, starts at I) and ep_t, in the
    # MATERIAL frame (R is constant under TL). Distinct from the rate-form ``plasticity`` set.
    "finite_strain_plasticity": [
        FieldDescriptor("be_t", FieldLevel.GP, FieldShape.VOIGT6),
        FieldDescriptor("ep_t", FieldLevel.GP, FieldShape.SCALAR),
        # old-state archives
        FieldDescriptor("be_t0", FieldLevel.GP, FieldShape.VOIGT6, is_old_state=True),
        FieldDescriptor("ep_t0", FieldLevel.GP, FieldShape.SCALAR, is_old_state=True),
    ],
    "phase_field": [
        FieldDescriptor("Phi", FieldLevel.NODAL, FieldShape.SCALAR),
        FieldDescriptor("dPhi", FieldLevel.NODAL, FieldShape.SCALAR, route="pf_increment"),
        FieldDescriptor(
            "Phi0",
            FieldLevel.NODAL,
            FieldShape.SCALAR,
            is_old_state=True,
            route="step_archive",
            in_place=True,
        ),
        FieldDescriptor("Force_phi", FieldLevel.NODAL, FieldShape.SCALAR),
        # global diagonal of K_phi for the Jacobi preconditioner (same indexing as Phi)
        FieldDescriptor("PF_GlobalDiag", FieldLevel.NODAL, FieldShape.SCALAR, route="pf_matrix"),
        # PF element stiffness matrix
        FieldDescriptor("KPF", FieldLevel.ELEMENT, FieldShape.SCALAR, route="pf_matrix"),
    ],
    # PF history: solver_approach == "history" or initial_damage configured
    # Effective (undegraded) Cauchy stress the PF-plastic return maps carry (Zhang 2023 effective-
    # stress plasticity); Sim.Stress is its degraded image. Gated on phase field alone so the
    # physics-only get_old_state_pairs callers archive it too; unused on the elastic PF route.
    "phase_field_effective_stress": [
        FieldDescriptor("Stress_eff", FieldLevel.GP, FieldShape.VOIGT6),
        FieldDescriptor(
            "Stress_eff0",
            FieldLevel.GP,
            FieldShape.VOIGT6,
            is_old_state=True,
            route="step_archive",
            in_place=True,
        ),
    ],
    # PF crack-driving history H [J/m^3] and its committed copy H0. Every PF pass sets
    # H = max(H0, drive of the current iterate); step acceptance copies H into H0. A route
    # without step archives (forward Euler, one evaluation per accepted step) updates H in place.
    "phase_field_history": [
        FieldDescriptor("History", FieldLevel.GP, FieldShape.SCALAR),
        FieldDescriptor(
            "History0",
            FieldLevel.GP,
            FieldShape.SCALAR,
            is_old_state=True,
            route="step_archive",
            in_place=True,
        ),
    ],
    # Coupled PF: parallel shear/ASB field set (pf_type == "coupled")
    "phase_field_coupled": [
        FieldDescriptor("Phi_shear", FieldLevel.NODAL, FieldShape.SCALAR),
        FieldDescriptor("dPhi_shear", FieldLevel.NODAL, FieldShape.SCALAR, route="pf_increment"),
        FieldDescriptor(
            "Phi0_shear",
            FieldLevel.NODAL,
            FieldShape.SCALAR,
            is_old_state=True,
            route="step_archive",
            in_place=True,
        ),
        FieldDescriptor("Force_phi_shear", FieldLevel.NODAL, FieldShape.SCALAR),
        FieldDescriptor(
            "PF_GlobalDiag_shear", FieldLevel.NODAL, FieldShape.SCALAR, route="pf_matrix"
        ),
        # PF shear element stiffness matrix
        FieldDescriptor("KPF_shear", FieldLevel.ELEMENT, FieldShape.SCALAR, route="pf_matrix"),
    ],
    "phase_field_history_coupled": [
        FieldDescriptor("History_shear", FieldLevel.GP, FieldShape.SCALAR),
        FieldDescriptor(
            "History0_shear",
            FieldLevel.GP,
            FieldShape.SCALAR,
            is_old_state=True,
            route="step_archive",
            in_place=True,
        ),
    ],
    # Explicit PF lumped damage mass; recomputed each step, never an old-state pair.
    "phase_field_explicit": [
        # M^d_kk = ∫_Ωe η_t N_k dΩ (row-sum lumped)
        FieldDescriptor("Mass_phi", FieldLevel.NODAL, FieldShape.SCALAR),
    ],
    # Coupled explicit PF lumped damage mass; recomputed each step, never an old-state pair.
    # Config axis "asb" maps to the runtime SHEAR tag (Phi_shear, Mass_phi_shear).
    "phase_field_coupled_explicit": [
        # M^d_kk = ∫_Ωe η_s N_k dΩ (row-sum lumped, ASB driver)
        FieldDescriptor("Mass_phi_shear", FieldLevel.NODAL, FieldShape.SCALAR),
    ],
    # PF drive state, each allocated only when a resolved drive uses it
    # (``predicates.pf_drive_field_names``), per unit reference volume [J/m^3]. Explicit route:
    # live accumulators the stagger loop rolls back with PEEQ. Implicit route: rebuilt from the
    # ``*0`` archives every iterate, so only an accepted increment advances them.
    "phase_field_drive": [
        # deviatoric plastic work int s_eff : d eps_p (shear drive)
        FieldDescriptor("W_p_dev", FieldLevel.GP, FieldShape.SCALAR),
        # tensile volumetric plastic work int <sigma_m,eff>+ d eps_p,v (spall drive)
        FieldDescriptor("W_p_vol_tensile", FieldLevel.GP, FieldShape.SCALAR),
        # Zhang 2023 eq. 19 path integral -int H(-p) p d ln J of the full EOS pressure
        FieldDescriptor("psi_vol_eos_full", FieldLevel.GP, FieldShape.SCALAR),
        # EOS internal energy per reference volume: accumulated dissipated plastic work chi W_p
        # (explicit route with an EOS: written by the EOS return, read by its pressure)
        FieldDescriptor("E_int_eos", FieldLevel.GP, FieldShape.SCALAR),
        # implicit-route archives of the four (allocated with their current field)
        FieldDescriptor(
            "W_p_dev0", FieldLevel.GP, FieldShape.SCALAR, is_old_state=True, implicit_only=True
        ),
        FieldDescriptor(
            "W_p_vol_tensile0",
            FieldLevel.GP,
            FieldShape.SCALAR,
            is_old_state=True,
            implicit_only=True,
        ),
        FieldDescriptor(
            "psi_vol_eos_full0",
            FieldLevel.GP,
            FieldShape.SCALAR,
            is_old_state=True,
            implicit_only=True,
        ),
        FieldDescriptor(
            "E_int_eos0", FieldLevel.GP, FieldShape.SCALAR, is_old_state=True, implicit_only=True
        ),
    ],
    # Fixed spall-crack normal of the experimental ``crack_normal`` closure (zero until frozen),
    # end-frame spatial, per GP. A live state (no archive): the explicit stagger loop rolls it
    # back with PEEQ. Route-gated: only the explicit phase-field mechanics with the closure.
    "phase_field_crack_normal": [
        FieldDescriptor("CrackN", FieldLevel.GP, FieldShape.VECTOR3, route="crack_normal"),
    ],
    "gtn_damage": [
        FieldDescriptor("Hydro", FieldLevel.GP, FieldShape.SCALAR),
        # SNUMX: running maximum of sigma_bar + p (stress units), the stress-nucleation history
        # chi. SNUMX0 is its committed start-of-step value, read by implicit Newton iterates.
        FieldDescriptor("SNUMX", FieldLevel.GP, FieldShape.SCALAR),
        FieldDescriptor(
            "SNUMX0",
            FieldLevel.GP,
            FieldShape.SCALAR,
            is_old_state=True,
            implicit_only=True,
        ),
        FieldDescriptor("VolFrc", FieldLevel.GP, FieldShape.SCALAR),
        # VolFrc0: committed start-of-step porosity. The return map is incremental (f = f_n + Δf),
        # so implicit Newton iterates must read f_n from here, not the live VolFrc.
        FieldDescriptor(
            "VolFrc0",
            FieldLevel.GP,
            FieldShape.SCALAR,
            is_old_state=True,
            implicit_only=True,
        ),
        # Plastic strain since coalescence, which sets the strength a failed point has left, and
        # its committed start-of-step value. Read by the implicit return of the classical law only.
        FieldDescriptor(
            "CoalStrain",
            FieldLevel.GP,
            FieldShape.SCALAR,
            implicit_only=True,
            route="gtn_strength_drop",
        ),
        FieldDescriptor(
            "CoalStrain0",
            FieldLevel.GP,
            FieldShape.SCALAR,
            is_old_state=True,
            implicit_only=True,
            route="gtn_strength_drop",
        ),
        FieldDescriptor("IsNuc", FieldLevel.GP, FieldShape.I8),
        # Element deletion (#537): Fstar = committed f*; is_vanished = 0 live / 1 just vanished /
        # 2 ramping; ramp_counter counts the 50-step nodal-force ramp down to 0.
        FieldDescriptor("Fstar", FieldLevel.GP, FieldShape.SCALAR),
        FieldDescriptor("is_vanished", FieldLevel.GP, FieldShape.I8),
        FieldDescriptor("ramp_counter", FieldLevel.GP, FieldShape.SCALAR),
        FieldDescriptor("Frac", FieldLevel.ELEMENT, FieldShape.I8),
        # per-GP frozen nodal internal force, resolved shape (nelm, ngp, nverts, dim); SCALAR sets dtype only
        FieldDescriptor("Force_snapshot", FieldLevel.ELEMENT, FieldShape.SCALAR),
    ],
    "thermal": [
        FieldDescriptor("Temperature", FieldLevel.NODAL, FieldShape.SCALAR),
        FieldDescriptor("Temperature0", FieldLevel.NODAL, FieldShape.SCALAR, is_old_state=True),
        FieldDescriptor("dTemperature", FieldLevel.NODAL, FieldShape.SCALAR),
        FieldDescriptor("Residual_T", FieldLevel.NODAL, FieldShape.SCALAR),
        FieldDescriptor("Heat_Flux", FieldLevel.NODAL, FieldShape.SCALAR),
        FieldDescriptor("Lumped_Capacity", FieldLevel.NODAL, FieldShape.SCALAR),
        FieldDescriptor("Lumped_Capacity_inv", FieldLevel.NODAL, FieldShape.SCALAR),
        FieldDescriptor("T_fixed", FieldLevel.NODAL, FieldShape.I8),
        FieldDescriptor("T_prescribed", FieldLevel.NODAL, FieldShape.SCALAR),
        # global diagonal of K_thermal for the Jacobi preconditioner
        FieldDescriptor("Thermal_GlobalDiag", FieldLevel.NODAL, FieldShape.SCALAR),
        FieldDescriptor("K_thermal", FieldLevel.ELEMENT, FieldShape.SCALAR),  # thermal stiffness
        FieldDescriptor("M_thermal", FieldLevel.ELEMENT, FieldShape.SCALAR),  # thermal mass
        FieldDescriptor("Thermal_PreC", FieldLevel.ELEMENT, FieldShape.SCALAR),
        FieldDescriptor("Heat_Source", FieldLevel.GP, FieldShape.SCALAR),
        FieldDescriptor("T_GP", FieldLevel.GP, FieldShape.SCALAR),
    ],
    # Maxwell-Cattaneo-Vernotte (hyperbolic) thermal state, allocated for solver.thermal.type == "implicit_mcv"
    "thermal_mcv": [
        # Ṫ, T̈ at step n
        FieldDescriptor("Temperature_dot", FieldLevel.NODAL, FieldShape.SCALAR),
        FieldDescriptor("Temperature_ddot", FieldLevel.NODAL, FieldShape.SCALAR),
        FieldDescriptor("Temperature_pred", FieldLevel.NODAL, FieldShape.SCALAR),
        FieldDescriptor("Temperature_dot_pred", FieldLevel.NODAL, FieldShape.SCALAR),
        FieldDescriptor("Thermal_mcv_tmp", FieldLevel.NODAL, FieldShape.SCALAR),
        FieldDescriptor("Thermal_mcv_diag", FieldLevel.NODAL, FieldShape.SCALAR),
        # M_tau = tau * rho * c_p * ∫ N_i N_j dV (element matrix)
        FieldDescriptor("M_tau_thermal", FieldLevel.ELEMENT, FieldShape.SCALAR),
    ],
}

FIELD_TYPES: dict[str, FieldDescriptor] = {}
for _fields in FIELD_REGISTRY.values():
    for _fd in _fields:
        FIELD_TYPES[_fd.name] = _fd


#: The physics whose update writes each category's old-state pairs, and so archives them when a
#: sub-solver archives only its own physics (``get_old_state_pairs(owner=...)``). The effective
#: stress, the PF drive accumulators and the GTN state are written by the mechanical return
#: maps; the phase field, its crack-driving history and the temperature by their own solves.
#: Every category holding an old-state descriptor must be listed: an unlisted one raises in
#: ``get_old_state_pairs(owner=...)`` instead of being left out of every archive.
ARCHIVE_OWNERS: dict[str, str] = {
    "mechanics_core": "mechanics",
    "mechanics_dynamic": "mechanics",
    "plasticity": "mechanics",
    "eigenstrain_rate_form": "mechanics",
    "eigenstrain_rate_rotation": "mechanics",
    "finite_strain_plasticity": "mechanics",
    "phase_field_effective_stress": "mechanics",
    "phase_field_drive": "mechanics",
    "gtn_damage": "mechanics",
    "phase_field": "phase_field",
    "phase_field_history": "phase_field",
    "phase_field_coupled": "phase_field",
    "phase_field_history_coupled": "phase_field",
    "thermal": "thermal",
}


COMPACT_THERMAL_ELEMENT_FIELDS = frozenset(
    fd.name for fd in FIELD_REGISTRY["thermal"] if fd.level == FieldLevel.ELEMENT
)


def compute_required_fields(
    config: PhysicsConfig,
    *,
    has_plasticity: bool = False,
    has_finite_strain_plasticity: bool = False,
    thermal_hyperbolic: bool = False,
    pf_drive_fields: frozenset[str] = frozenset(),
    eigenstrain_rotation: bool = False,
    route: AllocationRoute | None = None,
) -> set[str]:
    """Return the field names required by the physics config.

    The flags are derived by the caller from the full ``SimConfig``: ``has_plasticity``
    (rate-form ``Plastic`` block), ``has_finite_strain_plasticity`` (``be_t``/``ep_t``
    history, orthogonal to the former), ``thermal_hyperbolic``
    (``solver.thermal.type == "implicit_mcv"``) and ``pf_drive_fields``
    (``predicates.pf_drive_field_names``, the ``phase_field_drive`` subset in use).
    ``EigTemp`` / ``EigTemp0`` follow from the physics itself: rate-form plasticity with
    ``physics.mechanics.eigenstrains`` listing ``thermal``, under implicit mechanics or under
    explicit dynamics with the thermal PDE off (the adiabatic drive); with it,
    ``eigenstrain_rotation`` (``predicates.uses_rate_form_eigenstrain_rotation``) adds
    ``EigRot`` / ``EigRot0``.
    ``route`` (``predicates.allocation_route``) drops the route-gated fields the selected solve
    route never reads; ``None`` keeps them all (physics-only callers).
    """
    fields: set[str] = set()

    thermal = config.thermal
    thermal_on = thermal is not None and thermal.enabled
    damage_on = config.damage is not None and config.damage.enabled
    if config.mechanics.enabled or thermal_on or damage_on:
        fields.update(fd.name for fd in FIELD_REGISTRY["mesh"])

    if config.mechanics.enabled:
        fields.update(fd.name for fd in FIELD_REGISTRY["mechanics_core"])

        if config.mechanics.analysis_type in ("explicit_dynamic", "implicit_dynamic"):
            fields.update(fd.name for fd in FIELD_REGISTRY["mechanics_dynamic"])

    implicit_mechanics = config.mechanics.enabled and config.mechanics.analysis_type in (
        "quasi_static",
        "implicit_dynamic",
    )

    if has_plasticity:
        fields.update(
            fd.name
            for fd in FIELD_REGISTRY["plasticity"]
            if not fd.implicit_only or implicit_mechanics
        )

    if has_finite_strain_plasticity:
        fields.update(fd.name for fd in FIELD_REGISTRY["finite_strain_plasticity"])

    eigenstrains = getattr(config.mechanics, "eigenstrains", None)
    explicit_adiabatic = (
        config.mechanics.enabled
        and config.mechanics.analysis_type == "explicit_dynamic"
        and not thermal_on
    )
    if (
        has_plasticity
        and (implicit_mechanics or explicit_adiabatic)
        and isinstance(eigenstrains, (list, tuple))
        and "thermal" in eigenstrains
    ):
        fields.update(fd.name for fd in FIELD_REGISTRY["eigenstrain_rate_form"])
        if eigenstrain_rotation:
            fields.update(fd.name for fd in FIELD_REGISTRY["eigenstrain_rate_rotation"])

    damage = config.damage
    if damage is not None and damage.enabled:
        explicit_partial = uses_partial_explicit_spall(config)
        if damage.model == "phase_field" or explicit_partial or uses_partial_spall_history(config):
            fields.update(fd.name for fd in FIELD_REGISTRY["phase_field"])
            if damage.model == "phase_field" or explicit_partial:
                fields.update(fd.name for fd in FIELD_REGISTRY["phase_field_effective_stress"])

            # initial_damage seeding writes History at init, so it also needs the history group.
            _needs_history = damage.solver_approach == "history" or bool(damage.initial_damage)
            if _needs_history:
                fields.update(fd.name for fd in FIELD_REGISTRY["phase_field_history"])

            _is_coupled = damage.pf_type == "coupled"
            if _is_coupled:
                fields.update(fd.name for fd in FIELD_REGISTRY["phase_field_coupled"])

            if _needs_history and _is_coupled:
                fields.update(fd.name for fd in FIELD_REGISTRY["phase_field_history_coupled"])

            _is_explicit = damage.solver_approach == "explicit"
            if _is_explicit:
                fields.update(fd.name for fd in FIELD_REGISTRY["phase_field_explicit"])

            if _is_coupled and _is_explicit:
                fields.update(fd.name for fd in FIELD_REGISTRY["phase_field_coupled_explicit"])

            fields.update(
                fd.name
                for fd in FIELD_REGISTRY["phase_field_drive"]
                if fd.name in pf_drive_fields
                or (fd.implicit_only and implicit_mechanics and fd.name[:-1] in pf_drive_fields)
            )
            # Kept only by the crack_normal route flag (``route``); physics-only callers keep it.
            fields.update(fd.name for fd in FIELD_REGISTRY["phase_field_crack_normal"])

        elif damage.model == "gtn":
            # VolFrc0 is implicit_only, like the plasticity old-state gate.
            fields.update(
                fd.name
                for fd in FIELD_REGISTRY["gtn_damage"]
                if not fd.implicit_only or implicit_mechanics
            )

    if thermal_on:
        fields.update(fd.name for fd in FIELD_REGISTRY["thermal"])
        if thermal_hyperbolic:
            fields.update(fd.name for fd in FIELD_REGISTRY["thermal_mcv"])

    if route is not None:
        fields = {
            name
            for name in fields
            if FIELD_TYPES[name].route is None or getattr(route, FIELD_TYPES[name].route)
        }
    return fields


def get_old_state_pairs(
    config: PhysicsConfig,
    *,
    has_plasticity: bool = False,
    has_finite_strain_plasticity: bool = False,
    pf_drive_fields: frozenset[str] = frozenset(),
    eigenstrain_rotation: bool = False,
    owner: str | None = None,
) -> list[tuple[str, str]]:
    """Return ``(current, old)`` field-name pairs archived at step acceptance.

    The flags are those of ``compute_required_fields``; ``config_old_state_pairs`` derives
    them from a full ``SimConfig`` as the allocator does. ``owner`` keeps only the pairs of the
    categories ``ARCHIVE_OWNERS`` gives that physics.

    Raises:
        KeyError: ``owner`` is given and a category with a required archive has no owner.
    """
    required = compute_required_fields(
        config,
        has_plasticity=has_plasticity,
        has_finite_strain_plasticity=has_finite_strain_plasticity,
        pf_drive_fields=pf_drive_fields,
        eigenstrain_rotation=eigenstrain_rotation,
    )
    pairs: list[tuple[str, str]] = []

    for category, category_fields in FIELD_REGISTRY.items():
        for fd in category_fields:
            if fd.is_old_state and fd.name in required:
                current_name = current_field_name(fd.name)
                if current_name not in required:
                    continue
                if owner is not None and ARCHIVE_OWNERS[category] != owner:
                    continue
                pairs.append((current_name, fd.name))

    return pairs


def config_old_state_pairs(config: SimConfig, *, owner: str | None = None) -> list[tuple[str, str]]:
    """``get_old_state_pairs`` of a full ``SimConfig``, with the flags the allocator uses.

    The step archives, the step-rollback sets and the element-block state all derive their
    pairs here, so a pair the allocator allocates is archived on every route that allocates it.
    The physics decides the pairs, not the solve route: a pair whose archive the route drops or
    aliases to its live field is listed too, and the copies skip it.
    """
    from tifem.Sim_managers.config.predicates import field_registry_flags

    return get_old_state_pairs(config.physics, owner=owner, **field_registry_flags(config))


def current_field_name(old_name: str) -> str:
    """The current field of an old-state archive: ``Displacement0`` -> ``Displacement``.

    Old-state names end in "0" (``Displacement0``) or contain "0_" (``Phi0_shear``).
    """
    if "0_" in old_name:
        return old_name.replace("0_", "_", 1)
    return old_name.removesuffix("0")


def in_place_aliases(unrouted: set[str], allocated: set[str]) -> dict[str, str]:
    """``{archive: current}`` for the ``in_place`` archives the route gate dropped.

    ``unrouted`` is ``compute_required_fields`` without a route, ``allocated`` with it. Each such
    archive names its current field (``FieldSet`` resolves it), so ``hasattr(sim, "Phi0")`` holds
    and every reader of the archive reads the live field.
    """
    aliases: dict[str, str] = {}
    for name in sorted(unrouted - allocated):
        fd = FIELD_TYPES[name]
        current = current_field_name(name)
        if fd.in_place and fd.is_old_state and current in allocated:
            aliases[name] = current
    return aliases
