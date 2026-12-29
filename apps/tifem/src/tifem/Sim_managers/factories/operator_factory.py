"""``FEOperatorFactory``: select, build and wrap the FE integrators for the configured physics.

Mechanical routing: ``FE_integrator_Disp_{Elastic,Plastic}`` without PF, ``..._PF_{Elastic,Plastic}``
with PF (Plastic iff any material has a ``Plastic`` block, decided at build time); ``vpf`` for
explicit viscoplastic + PF; ``FE_integrator_Disp_GTN`` for GTN. Also ``GroupedMechanicalOperator``.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np

from tifem.bc_loads import PressureLoad, subtract_fields
from tifem.fe_operators.adapters import (
    MechanicalOperatorPartial,
    PhaseFieldOperatorPartial,
    _resolve_cohesive_element,
    create_thermal_operator,
)
from tifem.fe_operators.base import FEOperatorBase
from tifem.fe_operators.residual_scale import ResidualAbsScale, supports_abs_force
from tifem.Sim_managers.config.material_traits import is_plain_spall_at2
from tifem.Sim_managers.config.predicates import (
    ROOM_TEMPERATURE_K,
    bound_law,
    card_label,
    cohesive_block_names,
    has_cohesive_interface,
    has_finite_strain_state_plasticity,
    has_gtn,
    has_plasticity,
    has_user_law,
    hp_multigrid_release_refusal,
    material_pf_drive_specs,
    owner_indices,
    uses_crack_normal_spall_closure,
    uses_grouped_generalized_gtn,
    uses_partial_explicit_spall,
    uses_partial_spall_history,
    uses_quadrature_tangent,
)

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import SimConfig

logger = logging.getLogger(__name__)


_has_plasticity = has_plasticity


def _honours_tl_tangent_variant(
    integrator_type: type, finite_strain_state: bool, constit: Any = None
) -> bool:
    """True iff ``integrator_type`` runs a TL route that reads ``_tl_tangent_symmetric``.

    Two routes do: the corotational plastic store pass (``FE_integrator_Disp_Plastic``) and the
    oriented finite-strain history route of the elastic integrator, whose PK1 path needs a
    history law with ``eval_pk1``. Subclasses that override ``_tl_store_cmat_kernel`` (GTN) and
    the registered finite-strain route (its own store pass) inherit the attribute but never read it.
    """
    if finite_strain_state:
        return False
    from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
        MechanicalIntegrator as ElasticMechanicalIntegrator,
    )
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
        MechanicalIntegrator as PlasticMechanicalIntegrator,
    )

    store = getattr(integrator_type, "_tl_store_cmat_kernel", None)
    if store is PlasticMechanicalIntegrator._tl_store_cmat_kernel:
        return True
    return bool(
        isinstance(integrator_type, type)
        and issubclass(integrator_type, ElasticMechanicalIntegrator)
        and _constit_has_finite_strain_history(constit)
        and callable(getattr(constit, "eval_pk1", None))
    )


def _apply_consistent_tl_tangent(
    integrator_type: type, integrator: Any, finite_strain_state: bool, stored: bool = True
) -> None:
    """Arm ``tl_tangent='consistent'`` on ``integrator``, or refuse the route.

    Each integrator class declares whether it implements the tangent, and why not
    (``consistent_tl_tangent_class_refusal``); the configured instance then checks its own
    route flags and law. With ``integrator=None`` (grouped builders, which arm each group
    after binding its law) only the class is checked. ``stored`` is False when the
    quadrature-point tangent keeps the values.
    """
    from tifem.FE_integrators._consistent_tl_tangent import consistent_tl_tangent_class_refusal

    reason = consistent_tl_tangent_class_refusal(integrator_type)
    if finite_strain_state and not reason:
        reason = "it runs the registered finite-strain route"
    if reason:
        raise NotImplementedError(
            "physics.mechanics.tl_tangent='consistent' is not available on "
            f"{integrator_type.__module__}.{integrator_type.__name__}: {reason}. It is "
            "implemented for the implicit corotational TL routes: closest-point J2 plasticity "
            "(FE_integrator_Disp_Plastic), J2 plasticity with a phase-field degradation "
            "held fixed during the mechanical solve (FE_integrator_Disp_PF_Plastic) and "
            "classical GTN porous plasticity with the implicit return (FE_integrator_Disp_GTN). "
            "Use 'symmetric' or 'exact' here."
        )
    if integrator is not None:
        integrator.enable_consistent_tl_tangent(stored=stored)


#: Routes whose builders arm or refuse ``tl_tangent='consistent'`` themselves.
_CONSISTENT_TL_TANGENT_ROUTES = frozenset(
    {
        "single",
        "grouped_rate_form",
        "vpf_phase_field",
        "grouped_constant_elastic",
        "grouped_oriented_elastic",
        "grouped_hyperelastic",
        "grouped_finite_strain_state",
    }
)


def _apply_tl_tangent_variant(
    integrator_type: type,
    config: Any,
    integrator: Any = None,
    *,
    finite_strain_state: bool = False,
    constit: Any = None,
) -> None:
    """Set the pre-JIT ``integrator._tl_tangent_symmetric`` from ``physics.mechanics.tl_tangent`` (#929).

    Warns when ``tl_tangent='exact'`` would take effect by the schema's rules but
    ``integrator_type`` does not implement the variant (PF-plastic, VPF, GTN, the registered
    finite-strain route and the elastic integrator without a history law: deferred to #333).
    ``constit`` is the bound law, which decides whether the elastic integrator runs the history route.
    """
    mechanics = config.physics.mechanics
    tl_tangent = getattr(mechanics, "tl_tangent", "symmetric")
    if tl_tangent == "consistent":
        _apply_consistent_tl_tangent(
            integrator_type,
            integrator,
            finite_strain_state,
            stored=not uses_quadrature_tangent(config),
        )
        return
    if _honours_tl_tangent_variant(integrator_type, finite_strain_state, constit):
        if integrator is not None:
            integrator._tl_tangent_symmetric = tl_tangent != "exact"
    elif tl_tangent == "exact" and mechanics.tl_tangent_effective():
        route = "the registered finite-strain route" if finite_strain_state else "this route"
        warnings.warn(
            "physics.mechanics.tl_tangent='exact' has no effect on "
            f"{integrator_type.__module__}.{integrator_type.__name__} ({route}): only the "
            "corotational plastic TL route (FE_integrator_Disp_Plastic, pull-back stress "
            "modulus) and the oriented finite-strain history route (FE_integrator_Disp_Elastic "
            "with a LogStrainHill / LogStrainJ2 law, PK1 tangent) implement it; the other "
            "routes keep their existing tangent (#333).",
            UserWarning,
            stacklevel=3,
        )


def _constit_has_finite_strain_eval_pk2(constit: Any) -> bool:
    """True iff ``constit`` is a STATELESS finite-strain law with ``eval_pk2(F)`` (not small strain, not history)."""
    if constit is None:
        return False
    if getattr(constit, "requires_history", False):
        return False
    # EVP wrappers always define eval_pk2, so ask their flag; the bare-callable test would
    # route isotropic wrappers to the oriented route and return zero stress.
    if hasattr(constit, "_has_aniso_elastic_eval_pk2"):
        return bool(constit._has_aniso_elastic_eval_pk2)
    return bool(callable(getattr(constit, "eval_pk2", None)))


def _constit_has_gp_indexed_eval_pk2(constit: Any) -> bool:
    """True iff ``constit`` has a per-(element, GP) stiffness field driven through ``eval_pk2_gp(F, e, gp)``."""
    if constit is None or getattr(constit, "requires_history", False):
        return False
    if hasattr(constit, "_has_gp_elastic_eval_pk2"):
        return bool(constit._has_gp_elastic_eval_pk2)
    return bool(
        getattr(constit, "requires_gp_index", False)
        and callable(getattr(constit, "eval_pk2_gp", None))
    )


def _constit_has_finite_strain_history(constit: Any) -> bool:
    """True iff ``constit`` is a history-dependent finite-strain law with ``eval_pk2(F, F_t, be_t, ep_t)``.

    Excludes ``FiniteStrainBehaviour_v1`` bricks: their ``eval_pk2`` returns ∂S/∂F (R4), not the
    6×6 ∂S/∂E this route expects.
    """
    if constit is None:
        return False
    if not getattr(constit, "requires_history", False):
        return False
    if _constit_has_finite_strain_state(constit):
        return False
    return callable(getattr(constit, "eval_pk2", None))


def _constit_has_finite_strain_state(constit: Any) -> bool:
    """True iff ``constit`` is a ``FiniteStrainBehaviour_v1`` brick (``state_type``, ``eval_pk1_state_diagnostics``, ``_pk2_from_pk1``)."""
    if constit is None:
        return False
    if getattr(constit, "state_type", None) is None:
        return False
    if not callable(getattr(constit, "eval_pk1_state_diagnostics", None)):
        return False
    return callable(getattr(constit, "_pk2_from_pk1", None))


#: Formulations the schema accepts but no integrator implements; kept equal to
#: ``FE_integrator_Disp_Plastic._UNIMPLEMENTED_FORMULATIONS`` (pinned by a test).
_UNIMPLEMENTED_FORMULATIONS = frozenset({"updated_lagrangian"})

#: Analyses the per-material constant elastic blocks run. Explicit central difference
#: assembles the grouped internal force through the operator's residual.
_CONSTANT_ELASTIC_ANALYSES = ("quasi_static", "implicit_dynamic", "explicit_dynamic")
#: St.-Venant–Kirchhoff (TL) constant elastic groups: quasi-static and explicit dynamics.
_CONSTANT_ELASTIC_TL_ANALYSES = ("quasi_static", "explicit_dynamic")
#: Explicit dynamics reads the shared kinematic flag once per step and stops on a failure.
_STATELESS_TL_ANALYSES = ("quasi_static", "implicit_dynamic", "explicit_dynamic")
#: Analyses of the oriented anisotropic route. Explicit steps bound each anisotropic card's
#: wave speed from its stiffness (``ticonstit.utils.elastic_tensor.max_wave_speed_bound``).
_ORIENTED_ELASTIC_ANALYSES = ("quasi_static", "explicit_dynamic")

#: Analyses on which ``physics.mechanics.eigenstrains`` is wired (the implicit routes, whose
#: step acceptance commits the rate-form start temperature ``EigTemp0``). Explicit dynamics
#: takes it on the rate-form plastic routes with the thermal PDE off only
#: (``_explicit_eigenstrain_limitation``).
_EIGENSTRAIN_ANALYSES = ("quasi_static", "implicit_dynamic")
#: Grouped routes that bind one eigenstrain coupling per material card. Every other grouped
#: route (phase field, partial spall, GTN, finite-strain state) refuses eigenstrains.
_EIGENSTRAIN_GROUPED_ROUTES = frozenset(
    {
        "grouped_constant_elastic",
        "grouped_oriented_elastic",
        "grouped_hyperelastic",
        "grouped_rate_form",
    }
)


def _require_implemented_formulation(config: SimConfig) -> None:
    """Refuse an unimplemented formulation (``updated_lagrangian``), which would assemble small strain silently.

    Reachable when this factory is driven directly; ``ElementFactory`` refuses it first otherwise.
    """
    mechanics = getattr(getattr(config, "physics", None), "mechanics", None)
    formulation = getattr(mechanics, "formulation", None)
    if formulation in _UNIMPLEMENTED_FORMULATIONS:
        raise NotImplementedError(
            f"FEOperatorFactory: formulation '{formulation}' is not implemented by "
            "tifem. The Updated Lagrangian element class "
            "(tifem.Elements.Element_class_UL) does not exist, so "
            "ElementFactory.create refuses this formulation for any config-driven "
            "run. Refusing it here too because the mechanical integrators gate "
            'their kinematics on `_formulation == "total_lagrangian"` with an '
            "unguarded else, so threading it would silently assemble the "
            "SMALL-STRAIN internal force and tangent under a finite-strain "
            "formulation, with no runtime diagnostic. Use 'total_lagrangian' for "
            "finite strain, or 'small_strain' for linear kinematics."
        )


def _hourglass_mode(config: Any) -> str:
    """``config.mesh.hourglass_control``; ``"none"`` when absent or not a string (mock configs)."""
    mode = getattr(getattr(config, "mesh", None), "hourglass_control", "none")
    return mode if isinstance(mode, str) else "none"


def _configure_hourglass_control(config: SimConfig, sim: Any, integrator: Any) -> None:
    """Bind the one-point HEX8 hourglass stabilisation to the mechanical integrator.

    ``SimConfig`` has already restricted the configuration; this checks the built objects
    (integrator, bound law, strain convention) and the reference geometry, then precomputes
    the factors H and A on the host. The shear modulus is the bound ticonstit law's ``mu``
    (on the explicit VPF route A is the elastic reference the step state scales).
    """
    mode = _hourglass_mode(config)
    if mode == "none":
        return
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from tifem.Elements.hex8_hourglass import hex8_hourglass_stiffness

    constit = getattr(sim, "Constit", None)
    elastic = getattr(getattr(constit, "StressModel", None), "elastic", None)
    if not isinstance(elastic, ElasticIsotropic):
        raise NotImplementedError(
            f"mesh.hourglass_control='{mode}' needs a ticonstit ElasticIsotropic law "
            f"(bound: {type(elastic).__name__ if elastic is not None else None})."
        )
    is_eng = int(getattr(constit, "is_eng", 2))
    element_is_eng = float(getattr(sim.element, "IS_ENG", 0.5))
    if is_eng != 2 or element_is_eng != 0.5:
        raise ValueError(
            f"mesh.hourglass_control='{mode}' assumes tensorial Voigt strain "
            f"(Constit.is_eng=2, element IS_ENG=0.5); got {is_eng} and {element_is_eng}."
        )
    nodes = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    icon = np.asarray(sim.ICON.to_numpy(), dtype=np.int64)
    X = nodes[icon]
    data = hex8_hourglass_stiffness(X, elastic.mu)
    integrator.enable_hourglass_control(
        data.basis, data.stabilisation, data.mean_gradients, data.volume
    )
    # opt-in; the integrator refuses the routes whose K_h it cannot apply from the factors
    if getattr(config.mesh, "hourglass_tangent", "assembled") == "factored":
        integrator.enable_hourglass_factored_tangent()
    if config.physics.mechanics.analysis_type == "explicit_dynamic":
        eos = getattr(getattr(constit, "StressModel", None), "EOS", None)
        integrator.hourglass_omega_max_sq = _hourglass_max_frequency_sq(
            sim, elastic, X, data, eos=eos if getattr(integrator, "_eos_stress", False) else None
        )


def _hourglass_max_frequency_sq(
    sim: Any, elastic: Any, X: Any, data: Any, eos: Any = None
) -> float:
    """Largest element omega^2 of the stabilised HEX8 with the integrator's one-point lumped mass.

    C comes from the ticonstit host twin ``hooke_stress_host`` applied to unit tensorial
    strains; the density is the one ``lumped_mass_matrix`` reads (``rho_by_mat`` if bound).
    With an EOS that owns the pressure (``eos``), the bulk modulus is the larger of the elastic
    one and the EOS reference ``rho0 C0^2``, as in the P-wave CFL (``_eos_wave_speed``).
    """
    from ticonstit.Stress_models.ElasticIsotropic import hooke_stress_host
    from tifem.Elements.hex8_hourglass import hex8_stabilised_max_frequency_squared

    lame = elastic.Lame
    tangent = getattr(eos, "volumetric_tangent_reference", None)
    if callable(tangent):
        lame = max(float(lame), float(tangent()) - 2.0 * float(elastic.mu) / 3.0)
    pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    C = np.empty((6, 6))
    for col, (i, j) in enumerate(pairs):
        eps = np.zeros((3, 3))
        eps[i, j] = eps[j, i] = 1.0
        sig = hooke_stress_host(eps, lame, elastic.mu)
        C[:, col] = [sig[a, b] for a, b in pairs]
    rho_by_mat = getattr(sim, "rho_by_mat", None)
    rho = float(rho_by_mat.to_numpy()[0]) if rho_by_mat is not None else float(elastic.rho)
    return float(hex8_stabilised_max_frequency_squared(X, data, C, rho).max())


def _configure_erosion(
    erosion_cfg: Any, mech: Any, pf_integrators: list[Any], coupled: bool, *, shared_state=None
) -> None:
    """Enable element erosion on the mechanics and bind its latch to the PF integrators (pre-JIT)."""
    mech.enable_erosion(
        phi_threshold=erosion_cfg.phi_threshold,
        field=erosion_cfg.field,
        require=erosion_cfg.require,
        min_jacobian=erosion_cfg.min_jacobian,
        coupled=coupled,
        mode=erosion_cfg.mode,
        delete_jacobian=erosion_cfg.delete_jacobian,
        shared_state=shared_state,
    )
    for pf_int in pf_integrators:
        pf_int._erosion = True
        pf_int._f_eroded = mech.eroded


def _check_eos_energy_route(config: SimConfig, integrator_key: str) -> None:
    """``EOS.energy='full'`` is consumed by the explicit VPF return (``CPP_EOS_eff``) only."""
    full = [
        getattr(m, "id", "?")
        for m in getattr(config, "materials", ()) or ()
        if getattr(getattr(m, "EOS", None), "energy", "plastic_work") == "full"
    ]
    if full and integrator_key != "vpf":
        raise NotImplementedError(
            f"EOS.energy='full' (material(s) {full}) is implemented by the explicit "
            f"phase-field route's EOS return only (selected route: '{integrator_key}')."
        )


def _check_eos_drive_route(config: SimConfig, integrator_key: str, integrator_cls: type) -> None:
    """Refuse a spall drive with ``eos_energy='full'`` on a route that does not accumulate it.

    The path integral ``psi_vol_eos_full`` is summed per GP in the mechanics pass by
    ``PFDriveAccumulatorMixin`` (explicit ``MechanicalVPFIntegrator``, implicit plastic
    ``MechanicalPFIntegrator``). On any other mechanics the field would be allocated and stay
    zero, a silently vanishing spall drive. ``full`` is the default for an EOS material with
    plasticity, so the refusal names ``eos_energy: cold`` as the explicit alternative.
    """
    damage = getattr(getattr(config, "physics", None), "damage", None)
    if not (
        damage is not None
        and getattr(damage, "enabled", False)
        and getattr(damage, "model", None) == "phase_field"
    ):
        return
    full = [
        getattr(m, "id", "?")
        for m in getattr(config, "materials", ()) or ()
        if any(
            spec.driver == "spall" and spec.elastic and spec.eos_energy == "full"
            for spec in material_pf_drive_specs(m).values()
        )
    ]
    if not full:
        return
    from tifem.FE_integrators._pf_drive_accumulation import PFDriveAccumulatorMixin

    mech_cls = integrator_cls
    if integrator_key == "vpf":
        from tifem.FE_integrators.FE_integrator_Disp_VPF import MechanicalVPFIntegrator

        mech_cls = MechanicalVPFIntegrator
    if not issubclass(mech_cls, PFDriveAccumulatorMixin):
        raise NotImplementedError(
            f"spall drive eos_energy='full' (material(s) {full}; the default for an EOS "
            "material with plasticity) needs the per-GP EOS path integral, which the selected "
            f"mechanics ({mech_cls.__name__}, route '{integrator_key}') does not accumulate. "
            "Set PF_model...drive.eos_energy: cold explicitly, or use the explicit or implicit "
            "plastic phase-field route."
        )


def _check_hyperelastic_pf_route(config: SimConfig, integrator_key: str) -> None:
    """Refuse a ``HyperElastic`` material on a phase-field route.

    The PF integrators (``disp_pf``, ``vpf``) read ``Constit.StressModel`` and the PF coupling
    (``PF_Spall`` / ``PF_ASB``) of a StressModel law; the hyperelastic family builds neither,
    so the kernel would fail at Taichi compile time.
    """
    if integrator_key not in ("disp_pf", "vpf"):
        return
    hyper = [
        getattr(m, "id", "?")
        for m in getattr(config, "materials", ()) or ()
        if getattr(m, "HyperElastic", None) is not None
    ]
    if hyper:
        raise NotImplementedError(
            f"phase-field damage does not compose with a HyperElastic law (material(s) {hyper}): "
            "the hyperelastic family builds no StressModel and no PF coupling. Drop the "
            "HyperElastic block and keep the Elastic block; with formulation: total_lagrangian "
            "the phase-field route degrades the St. Venant-Kirchhoff law S = g(phi) C : E."
        )


def _check_crack_normal_route(config: SimConfig, integrator_key: str) -> None:
    """Refuse the experimental ``crack_normal`` spall closure off the route that implements it.

    Implemented: the explicit phase-field mechanics (``MechanicalVPFIntegrator``) on full or
    F-bar HEX8, HEX20 and the other fully integrated elements, with a linear-elastic bulk.
    Refused: every other mechanical route, the one-point HEX8 with hourglass control (its
    stabilisation scale knows only the volumetric-split damage factor) and an EOS pressure (the
    split's crack-opening release is the isotropic elastic one, ``lam + 2 mu``).
    """
    if not uses_crack_normal_spall_closure(config):
        return
    if integrator_key != "vpf":
        raise NotImplementedError(
            "deviatoric_spall_closure='crack_normal' (experimental) is implemented on the "
            "explicit-dynamics phase-field route (MechanicalVPFIntegrator) only (selected "
            f"route: '{integrator_key}')."
        )
    if _hourglass_mode(config) != "none":
        raise NotImplementedError(
            "deviatoric_spall_closure='crack_normal' (experimental) does not support "
            "mesh.hourglass_control: the stabilisation scale degrades with the volumetric-split "
            "factor, not the crack-normal split; use full integration (optionally F-bar)."
        )
    eos = [
        getattr(m, "id", "?")
        for m in getattr(config, "materials", ()) or ()
        if getattr(m, "EOS", None) is not None
    ]
    if eos:
        raise NotImplementedError(
            "deviatoric_spall_closure='crack_normal' (experimental) needs a linear-elastic bulk "
            f"response; material(s) {eos} set an EOS, whose pressure the split's elastic "
            "crack-opening release (lam + 2 mu) does not match."
        )


def _fbar_mode(config: SimConfig) -> str | None:
    """``mesh.fbar_jbar`` when ``mesh.volumetric == 'fbar'``, else ``None`` (standard kinematics)."""
    mesh = getattr(config, "mesh", None)
    if getattr(mesh, "volumetric", "standard") != "fbar":
        return None
    return str(getattr(mesh, "fbar_jbar", None) or "centroid")


def _select_integrator_class(config: SimConfig) -> str:
    """Return the integrator key: ``"disp"``, ``"disp_gtn"``, ``"disp_pf"``, ``"vpf"`` or ``"thermal"``."""
    physics = config.physics
    damage = physics.damage

    has_pf = (
        (damage is not None and damage.enabled and damage.model == "phase_field")
        or uses_partial_spall_history(physics)
        or uses_partial_explicit_spall(physics)
    )
    has_thermal = physics.thermal is not None and physics.thermal.enabled

    if has_thermal and not physics.mechanics.enabled:
        return "thermal"

    # GTN lacks the Closest_Point_Projection / get_Cep_cpp* interface: route it before the plastic fallback.
    if has_gtn(config):
        return "disp_gtn"

    if has_pf and physics.mechanics.analysis_type == "explicit_dynamic":
        return "vpf"

    if not has_pf:
        return "disp"

    return "disp_pf"


def _import_integrator(key: str, config: SimConfig | None = None) -> type[Any]:
    """Lazy-import the integrator class; ``"disp"`` / ``"disp_pf"`` pick elastic vs plastic from ``config``."""
    if key == "thermal":
        from tifem.FE_integrators.FE_integrator_Thermal import ThermalIntegrator

        return ThermalIntegrator

    if key == "vpf":
        from tifem.FE_integrators.FE_integrator_Vpf import ViscoplasticPFIntegrator

        return ViscoplasticPFIntegrator

    if key == "disp_gtn" and config is not None:
        generalized = [
            getattr(getattr(material, "Behaviour", None), "model", None)
            == "GeneralizedAnisotropicGTN"
            for material in config.materials
        ]
        if any(generalized):
            if len(generalized) != 1:
                if uses_grouped_generalized_gtn(config):
                    from tifem.FE_integrators.FE_integrator_Disp_Generalized_GTN import (
                        GroupedExplicitGeneralizedGTNIntegrator,
                    )

                    return GroupedExplicitGeneralizedGTNIntegrator
                raise NotImplementedError(
                    "Grouped generalized GTN requires two or more explicit porous cards, each "
                    "isotropic-elastic with density and specific heat, a VoceHardening, "
                    "PowerLawModel, PowerLawSimp or JohnsonCook law and a hill48, yld2004_18p "
                    "or yld2011_27p criterion; strain nucleation and QT_factor heating are "
                    "allowed, but not stress nucleation, GTN shear/gld/eos blocks, "
                    "Behaviour.options beyond mode/max_iter/rel_tol, "
                    "thermal expansion, yield scatter or EOS/PF/hyperelastic/cohesive blocks. "
                    "The run must be global f64 full HEX8 TL explicit central difference with "
                    "a positive nominal step, no adaptive control, thermal PDE, erosion, "
                    "hourglass control, element dump or initial velocity, held displacement "
                    "and dead traction only."
                )
            mechanics = config.physics.mechanics
            if mechanics.analysis_type != "explicit_dynamic":
                raise NotImplementedError(
                    "generalized GTN FEM currently supports explicit_dynamic mechanics only"
                )
            if getattr(mechanics, "formulation", None) != "total_lagrangian":
                # The generalized GTN kernels are total-Lagrangian only; a small-strain
                # config would otherwise run them silently.
                raise NotImplementedError(
                    "generalized GTN FEM requires formulation='total_lagrangian'"
                )
            if getattr(getattr(config.physics, "thermal", None), "enabled", False):
                # The return carries its own adiabatic temperature history; a thermal PDE
                # would overwrite El_Temp without reaching it.
                raise NotImplementedError(
                    "generalized GTN FEM does not couple to the thermal PDE; heating is "
                    "adiabatic through Thermal.QT_factor"
                )
            from tifem.FE_integrators.FE_integrator_Disp_Generalized_GTN import (
                MechanicalIntegrator as GeneralizedGTNIntegrator,
            )

            return GeneralizedGTNIntegrator

    if key == "disp_gtn":
        from tifem.FE_integrators.FE_integrator_Disp_GTN import (
            MechanicalIntegrator as GTNMechanicalIntegrator,
        )

        return GTNMechanicalIntegrator

    if config is not None and has_user_law(config):
        raise NotImplementedError("a Law card runs on its own route (MechanicalRoute.USER_LAW)")

    if key == "disp":
        # A log_strain_associative material has no Plastic block but needs the plastic integrator
        # family (set_constitutive_group); its FiniteStrainMechanicalIntegrator subclass runs the
        # per-GP store pass before assembly. Without a config the plastic variant is returned.
        if config is not None and has_finite_strain_state_plasticity(config):
            from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
                FiniteStrainMechanicalIntegrator,
            )

            return FiniteStrainMechanicalIntegrator

        if config is not None and not _has_plasticity(config):
            from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
                MechanicalIntegrator as ElasticMechanicalIntegrator,
            )

            return ElasticMechanicalIntegrator

        from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
            MechanicalIntegrator as PlasticMechanicalIntegrator,
        )

        return PlasticMechanicalIntegrator

    # without a config, the plastic variant (superset) is returned
    if config is not None and not _has_plasticity(config):
        from tifem.FE_integrators.FE_integrator_Disp_PF_Elastic import (
            MechanicalPFIntegrator as ElasticMechanicalPFIntegrator,
        )

        return ElasticMechanicalPFIntegrator

    from tifem.FE_integrators.FE_integrator_Disp_PF_Plastic import (
        MechanicalPFIntegrator as PlasticMechanicalPFIntegrator,
    )

    return PlasticMechanicalPFIntegrator


class MechanicalRoute(Enum):
    """How ``FEOperatorFactory.create`` assembles the primary physics."""

    MESH_SELECTED = "mesh_selected"
    THERMAL = "thermal"
    GROUPED_PHASE_FIELD = "grouped_phase_field"
    GROUPED_EXPLICIT_SPALL = "grouped_explicit_spall"
    VPF_PHASE_FIELD = "vpf_phase_field"
    GROUPED_GTN = "grouped_gtn"
    GROUPED_RATE_FORM = "grouped_rate_form"
    GROUPED_CONSTANT_ELASTIC = "grouped_constant_elastic"
    GROUPED_ORIENTED_ELASTIC = "grouped_oriented_elastic"
    GROUPED_HYPERELASTIC = "grouped_hyperelastic"
    GROUPED_FINITE_STRAIN_STATE = "grouped_finite_strain_state"
    COMPOSITE_BOXEL = "composite_boxel"
    USER_LAW = "user_law"
    SINGLE = "single"


@dataclass(frozen=True)
class RouteSelection:
    """The chosen route and the config facts its builder needs.

    The displacement fields (``formulation`` to ``constitutive_groups``) are set only for the
    single and grouped displacement routes.
    """

    kind: MechanicalRoute
    integrator_key: str | None = None
    integrator_cls: Any = None
    material_groups: tuple = ()
    has_phase_field: bool = False
    pf_use_instant_drive: bool = False
    fbar_mode: Any = None
    erosion_cfg: Any = None
    erosion_on: bool = False
    generalized_gtn: bool = False
    formulation: str | None = None
    geometric_stiffness: bool = True
    element_dump_enabled: bool = False
    element_dump_tangent_kind: str = "algorithmic"
    fs_state: bool = False
    constitutive_groups: tuple = ()


def _card_key_without_viscosity(card: Any) -> str:
    """Parameter blocks of ``card`` without its identity and PF explicit_time_viscosity."""
    import json

    raw = card.model_dump(exclude_none=True, exclude={"id", "regions", "orientation"})
    (raw.get("PF_model") or {}).pop("explicit_time_viscosity", None)
    return json.dumps(raw, sort_keys=True, default=str)


def select_mechanical_route(config: SimConfig, sim: Any) -> RouteSelection:
    """Choose the route for ``config`` and raise for any unsupported combination.

    Reads the simulation's material groups and storage layout but builds no integrator. The
    builders only raise for conditions found while binding the laws: a group without its
    prebuilt block, overlapping element sets, a missing law interface, or grouped spall
    erosion owners with different crack-energy scales.
    """
    if config.mesh.element_type == "mesh":
        return RouteSelection(MechanicalRoute.MESH_SELECTED)
    if getattr(config, "composite_boxel", None) is not None:
        # The schema has already refused every combination this route does not run.
        return RouteSelection(
            MechanicalRoute.COMPOSITE_BOXEL, formulation=config.physics.mechanics.formulation
        )

    if has_user_law(config):
        # The schema has refused every setting this route does not run.
        return RouteSelection(MechanicalRoute.USER_LAW, formulation="small_strain")

    _require_implemented_formulation(config)
    integrator_key = _select_integrator_class(config)
    _check_crack_normal_route(config, integrator_key)
    _check_hyperelastic_pf_route(config, integrator_key)
    # The displacement integrator follows the laws that run, not a card without elements.
    integrator_cls = _import_integrator(
        integrator_key, _config_of_owners(config, sim) if integrator_key == "disp" else config
    )
    _check_eos_drive_route(config, integrator_key, integrator_cls)
    if integrator_key != "vpf" and any(
        getattr(m, "EOS", None) is not None for m in getattr(config, "materials", ()) or ()
    ):
        logger.warning(
            "OperatorFactory: an EOS block is set, but the '%s' mechanical route does not "
            "consume it (only the explicit phase-field route returns the EOS pressure); "
            "the volumetric response is the elastic bulk modulus.",
            integrator_key,
        )
    if _hourglass_mode(config) != "none":
        # The vpf key names the PF integrator; its mechanical side is MechanicalVPFIntegrator.
        mech_cls = integrator_cls
        if integrator_key == "vpf":
            from tifem.FE_integrators.FE_integrator_Disp_VPF import MechanicalVPFIntegrator

            mech_cls = MechanicalVPFIntegrator
        if not hasattr(mech_cls, "enable_hourglass_control"):
            raise NotImplementedError(
                f"mesh.hourglass_control='{_hourglass_mode(config)}' is not implemented "
                f"by the selected mechanical integrator ({mech_cls.__name__})."
            )

    fbar_mode = _fbar_mode(config)
    if fbar_mode is not None and integrator_key != "vpf":
        raise NotImplementedError(
            "mesh.volumetric='fbar' is implemented by the explicit phase-field mechanics "
            f"(MechanicalVPFIntegrator) only (selected route: '{integrator_key}')."
        )

    damage = config.physics.damage
    partial_spall = uses_partial_spall_history(config.physics)
    partial_explicit = uses_partial_explicit_spall(config.physics)
    if (
        not (partial_spall or partial_explicit)
        and getattr(damage, "enabled", False)
        and getattr(damage, "model", None) == "auto"
    ):
        raise NotImplementedError("Automatic damage dispatch requires partial spall history")
    has_phase_field = (
        (damage is not None and damage.enabled and damage.model == "phase_field")
        or partial_spall
        or partial_explicit
    )
    erosion_cfg = getattr(damage, "erosion", None) if damage is not None else None
    erosion_on = bool(getattr(erosion_cfg, "enabled", False))
    if erosion_on and not (integrator_key == "vpf" and has_phase_field):
        raise NotImplementedError(
            "damage.erosion is implemented by the explicit phase-field mechanics "
            f"(MechanicalVPFIntegrator) only (selected route: '{integrator_key}')."
        )
    _check_eos_energy_route(config, integrator_key)
    material_groups = _per_material_groups(sim)
    _refuse_cohesive_with_several_bulk_cards(config, sim)
    grouped_gtn = integrator_key == "disp_gtn" and len(material_groups) > 1
    grouped_generalized_gtn = integrator_key == "disp_gtn" and uses_grouped_generalized_gtn(config)
    if grouped_generalized_gtn:
        _require_grouped_generalized_gtn(config, sim, material_groups)
    elif grouped_gtn:
        _require_grouped_explicit_gtn(config, sim, material_groups)
    grouped_explicit_spall = (
        integrator_key == "vpf"
        and len(material_groups) > 1
        and _supports_grouped_explicit_spall(config, sim, material_groups)
    )
    # The schema owns the config-only conditions on owner viscosities.
    owner_viscosity = any(
        getattr(getattr(card, "PF_model", None), "explicit_time_viscosity", None) is not None
        for card in getattr(config, "materials", ())
    )
    if owner_viscosity and not grouped_explicit_spall:
        # The viscosity is not part of a card's parameter row, so cards that differ only
        # in it collapse to one material group and never select the grouped route.
        collapsed = len(config.materials) > len(
            {_card_key_without_viscosity(card) for card in config.materials}
        )
        raise NotImplementedError(
            "PF_model.explicit_time_viscosity is read only by the grouped explicit Zhang-spall "
            "route, and this configuration does not select that route"
            + (
                ": cards that differ only in explicit_time_viscosity share one parameter row "
                "and run as one material, so they need another differing parameter"
                if collapsed
                else ""
            )
        )
    if partial_explicit and not grouped_explicit_spall:
        raise NotImplementedError(
            "Partial explicit spall requires two constant-strength Johnson–Cook owners "
            "with one Zhang-spall law, full standard TL HEX8, global f64 and held motion. "
            "EOS and erosion are unavailable."
        )
    grouped_rate_form = not (grouped_gtn or grouped_explicit_spall) and _multi_material_rate_form(
        config, integrator_key, integrator_cls, has_phase_field, material_groups, sim=sim
    )
    grouped_hyperelastic = _requires_grouped_hyperelastic(
        config, sim, integrator_key, material_groups
    )
    grouped_phase_field = partial_spall or _requires_grouped_phase_field(
        config, sim, integrator_key, material_groups
    )
    if partial_spall and (
        len(material_groups) != 3
        or not _supports_grouped_phase_field_mechanics(config, sim)
        or sim.fields.phase_support is None
    ):
        raise NotImplementedError("Partial spall history requires a validated compact support")
    elastic_models = (
        _stateless_elastic_models(config.materials)
        if integrator_key == "disp" and len(material_groups) > 1
        else set()
    )
    constant_elastic_groups = elastic_models == {"isotropic"}
    constant_limitation = (
        _grouped_elastic_limitation(
            config,
            sim,
            formulations=("small_strain", "total_lagrangian"),
            analyses=(
                _CONSTANT_ELASTIC_TL_ANALYSES
                if config.physics.mechanics.formulation == "total_lagrangian"
                else _CONSTANT_ELASTIC_ANALYSES
            ),
        )
        if constant_elastic_groups
        else None
    )
    grouped_constant_elastic = constant_elastic_groups and constant_limitation is None
    grouped_oriented_elastic = False
    if "anisotropic" in elastic_models:
        # Isotropic cards on this route keep the St.-Venant–Kirchhoff kernel of their own
        # constant stiffness; anisotropic cards evaluate their own eval_pk2.
        oriented_limitation = _grouped_elastic_limitation(
            config,
            sim,
            formulations=("total_lagrangian",),
            analyses=_ORIENTED_ELASTIC_ANALYSES,
            oriented=True,
            checked_mesh_only=True,
        )
        grouped_oriented_elastic = oriented_limitation is None
        if not grouped_oriented_elastic:
            active_ids = {group.param_rows[0]["id"] for group in material_groups}
            stiffnesses = {
                tuple(tuple(row) for row in card.Elastic.C_voigt)
                for card in config.materials
                if card.id in active_ids and card.Elastic.model == "anisotropic"
            }
            if len(elastic_models) > 1 or len(stiffnesses) > 1:
                raise NotImplementedError(
                    f"Distinct oriented elastic laws ({_material_label(material_groups)}) "
                    f"have no per-material route here: {oriented_limitation}."
                )
    if constant_elastic_groups and not grouped_constant_elastic:
        active_ids = {group.param_rows[0]["id"] for group in material_groups}
        moduli = {
            (card.Elastic.E, card.Elastic.nu) for card in config.materials if card.id in active_ids
        }
        if len(moduli) > 1:
            raise NotImplementedError(
                f"Distinct constant elastic stiffnesses ({_material_label(material_groups)}) "
                f"have no per-material route here: {constant_limitation}."
            )
    if getattr(getattr(getattr(sim, "fields", None), "metadata", None), "mode", None) == "compact":
        # Rows are read by the grouped rate-form integrators and by the grouped classical
        # GTN integrators beside them.
        if not (grouped_rate_form or (grouped_gtn and not grouped_generalized_gtn)):
            raise NotImplementedError(
                "Compact GP storage requires the grouped rate-form mechanical operator; "
                f"selected route={integrator_key!r}, "
                f"analysis={config.physics.mechanics.analysis_type!r}, "
                f"material IDs={[material.id for material in config.materials]}"
            )
    # damage_solver enforces irreversibility by the box constraint d >= d_old, so the PF drive
    # uses instantaneous psi, not max(psi, H_old); set before the PF kernel JIT.
    pf_use_instant_drive = bool(has_phase_field and damage.solver_approach == "damage_solver")

    if integrator_key == "thermal":
        kind = MechanicalRoute.THERMAL
    elif grouped_phase_field:
        kind = MechanicalRoute.GROUPED_PHASE_FIELD
    elif grouped_explicit_spall:
        kind = MechanicalRoute.GROUPED_EXPLICIT_SPALL
    elif integrator_key == "vpf" and has_phase_field:
        kind = MechanicalRoute.VPF_PHASE_FIELD
    else:
        kind = None
    common = {
        "integrator_key": integrator_key,
        "integrator_cls": integrator_cls,
        "material_groups": material_groups,
        "has_phase_field": has_phase_field,
        "pf_use_instant_drive": pf_use_instant_drive,
        "fbar_mode": fbar_mode,
        "erosion_cfg": erosion_cfg,
        "erosion_on": erosion_on,
        "generalized_gtn": grouped_generalized_gtn,
    }
    if kind is not None:
        if kind is MechanicalRoute.VPF_PHASE_FIELD:
            _require_one_bound_law(config, sim, material_groups, has_phase_field)
        return RouteSelection(kind, **common)

    # Displacement routes. The route is decided before constructing an integrator: each one
    # places full-mesh (NELM, nGP) scratch SNodes that Taichi never frees.
    formulation = config.physics.mechanics.formulation
    geometric_stiffness = config.physics.mechanics.geometric_stiffness
    elem_dump_cfg = config.output.element_dump
    element_dump_enabled = bool(elem_dump_cfg is not None and elem_dump_cfg.enabled)
    element_dump_tangent_kind = (
        elem_dump_cfg.tangent_kind if elem_dump_cfg is not None else "algorithmic"
    )
    # Finite-strain state route: the config predicate AND the bound brick must agree. Probed
    # on the class: only FiniteStrainMechanicalIntegrator defines the enable hook, so PF / GTN /
    # vpf keys never reach it.
    fs_state = bool(
        formulation == "total_lagrangian"
        and hasattr(integrator_cls, "enable_finite_strain_state_route")
        and has_finite_strain_state_plasticity(config)
        and _constit_has_finite_strain_state(getattr(sim, "Constit", None))
    )
    groups = tuple(getattr(sim, "_constitutive_groups", ()) or ())
    # element dump is not wired for the finite-strain state route (grouped or not): refuse it
    if fs_state and element_dump_enabled:
        raise NotImplementedError(
            "FEOperatorFactory.create: output.element_dump is enabled for "
            "a finite-strain TL config (log_strain_associative), which does "
            "not support it. Ungrouped: _TLDumpMixin.collect_element_dump "
            "refreshes through _tl_store_cmat_kernel, the corotational "
            "store pass, which calls the EVP get_Cep_cpp_alg interface the "
            "finite-strain behaviour brick does not implement. Grouped: the "
            "dump is collected through operator.integrator, which "
            "GroupedMechanicalOperator does not expose, and each "
            "constitutive group would own only its own disjoint slice of "
            "the scratch. Disable output.element_dump for finite-strain "
            "runs."
        )
    if grouped_rate_form:
        if _hourglass_mode(config) != "none":
            raise NotImplementedError(
                "mesh.hourglass_control is not implemented for the per-material "
                "constitutive blocks of the rate-form plastic route "
                f"({_material_label(material_groups)}); use integration: full."
            )
        if element_dump_enabled:
            raise NotImplementedError(
                "output.element_dump is not wired for the per-material constitutive "
                "blocks of the rate-form plastic route "
                f"({_material_label(material_groups)}): the dump reads one integrator."
            )
    grouped_finite_strain = fs_state and bool(groups) and not has_phase_field
    if grouped_finite_strain and not (
        grouped_gtn
        or grouped_rate_form
        or grouped_constant_elastic
        or grouped_oriented_elastic
        or grouped_hyperelastic
    ):
        if _hourglass_mode(config) != "none":
            raise NotImplementedError(
                "mesh.hourglass_control is not implemented for grouped "
                "finite-strain constitutive operators."
            )
        if any(len(group.param_rows) > 1 for group in groups):
            _require_grouped_registered_state_trial(config, sim, material_groups)
    if grouped_gtn:
        kind = MechanicalRoute.GROUPED_GTN
    elif grouped_rate_form:
        kind = MechanicalRoute.GROUPED_RATE_FORM
    elif grouped_constant_elastic:
        kind = MechanicalRoute.GROUPED_CONSTANT_ELASTIC
    elif grouped_oriented_elastic:
        kind = MechanicalRoute.GROUPED_ORIENTED_ELASTIC
    elif grouped_hyperelastic:
        kind = MechanicalRoute.GROUPED_HYPERELASTIC
    elif grouped_finite_strain:
        kind = MechanicalRoute.GROUPED_FINITE_STRAIN_STATE
    else:
        kind = MechanicalRoute.SINGLE
        _require_one_bound_law(config, sim, material_groups, has_phase_field)
    return RouteSelection(
        kind,
        **common,
        formulation=formulation,
        geometric_stiffness=geometric_stiffness,
        element_dump_enabled=element_dump_enabled,
        element_dump_tangent_kind=element_dump_tangent_kind,
        fs_state=fs_state,
        constitutive_groups=groups,
    )


def _build_mesh_selected_route(config: SimConfig, sim: Any, route: RouteSelection) -> dict:
    elastic_ids = {card.id for card in config.materials if card.type == "Elastic"}
    return {"mechanical": _build_mesh_selected_mechanical(sim, elastic_ids=elastic_ids)}


def _build_thermal_route(config: SimConfig, sim: Any, route: RouteSelection) -> dict:
    integrator_cls = route.integrator_cls
    operators: dict[str, Any] = {}
    integrator = integrator_cls(sim)
    operators["thermal"] = _create_thermal_op(sim, integrator, config)
    return operators


def _build_grouped_phase_field_route(config: SimConfig, sim: Any, route: RouteSelection) -> dict:
    return _build_grouped_phase_field(sim, config, route.material_groups)


def _build_grouped_explicit_spall_route(config: SimConfig, sim: Any, route: RouteSelection) -> dict:
    return _build_grouped_explicit_spall(sim, config, route.material_groups)


def _build_vpf_phase_field_route(config: SimConfig, sim: Any, route: RouteSelection) -> dict:
    """Separate mechanical (MechanicalVPFIntegrator) and phase-field integrators."""
    damage = config.physics.damage
    integrator_cls = route.integrator_cls
    fbar_mode = route.fbar_mode
    pf_use_instant_drive = route.pf_use_instant_drive
    erosion_on = route.erosion_on
    erosion_cfg = route.erosion_cfg
    operators: dict[str, Any] = {}
    # Two distinct integrators: ViscoplasticPFIntegrator has PF kernels only, so the mechanical
    # side uses MechanicalVPFIntegrator. Coupled mode adds a second PF integrator for Phi_shear.
    from tifem.FE_integrators.FE_integrator_Disp_VPF import (
        MechanicalVPFIntegrator,
    )

    # plain Python bools, folded by ti.static at JIT
    coupled = damage.pf_type == "coupled"
    # pf_coupling (Zhang 2023 Eq. 11) gates the PF source and stress degradation; only when coupled
    pf_coupling_combined = bool(coupled and damage.pf_coupling == "coupled")
    uses_history = damage.solver_approach == "history" or damage.initial_damage is not None

    mech_integrator = MechanicalVPFIntegrator(sim)
    # kinematic switches set pre-JIT (read by ti.static)
    mech_integrator._formulation = config.physics.mechanics.formulation
    mech_integrator._geometric_stiffness = config.physics.mechanics.geometric_stiffness
    _apply_tl_tangent_variant(type(mech_integrator), config, mech_integrator)
    mech_integrator._coupled_pf = coupled
    mech_integrator._crack_normal = uses_crack_normal_spall_closure(config)
    # F-bar element dilatation (None = standard); the PF integrators read ln J_bar too.
    mech_integrator._fbar_mode = fbar_mode

    # coupled mode degrades stress with d_comb = 1 - (1 - d_t)(1 - d_s); decoupled keeps ws(d_s), wt(d_t)
    constit = getattr(sim, "Constit", None)
    if constit is not None:
        constit._pf_coupling_combined = pf_coupling_combined
        # The integrator's damage brick was built before the flag was set; rebuild it so
        # its combined mode matches the constitutive model's (read by ti.static at JIT).
        from ticonstit.bricks.damage_coupling import PFDamageCoupling

        mech_integrator._pf_damage = PFDamageCoupling.from_constitutive(constit)
    # needs _formulation and the damage brick above; binds before the first JIT
    _configure_hourglass_control(config, sim, mech_integrator)

    # spall PF integrator: Phi / Force_phi / KPF / History (None without the history group);
    # both _drive_* flags stay True in single mode, the coupled branch narrows them
    pf_int_spall = integrator_cls(sim)
    pf_int_spall._pf_use_instant_drive = pf_use_instant_drive
    pf_int_spall._drive_spall = True
    pf_int_spall._drive_shear = True
    pf_int_spall._uses_history = uses_history
    pf_int_spall._fbar_mode = fbar_mode
    # The TL spall drive reads ln J through the mechanics' _volumetric_J seam.
    pf_int_spall._volume_seam = mech_integrator
    pf_int_spall._f_phi = sim.Phi
    # None on the forward-Euler route (no trial increment; allocation_route)
    pf_int_spall._f_dphi = getattr(sim, "dPhi", None)
    pf_int_spall._f_force = sim.Force_phi
    # None on the forward-Euler route, which never assembles K_phi (allocation_route)
    pf_int_spall._f_kpf = getattr(sim, "KPF", None)
    pf_int_spall._f_gdiag = getattr(sim, "PF_GlobalDiag", None)
    pf_int_spall._f_hist = sim.History if uses_history else None
    pf_int_spall._f_hist0 = sim.History0 if uses_history else None
    # The forward-Euler sweep limits its step by the largest local reaction tangent, which
    # PF_R reduces on device (before the first PF_R JIT).
    forward_euler = damage.solver_approach == "explicit"
    if forward_euler:
        pf_int_spall.enable_reaction_max()

    # the _drive_* flags must exist before the first PF kernel JIT
    assert hasattr(pf_int_spall, "_drive_spall")
    assert hasattr(pf_int_spall, "_drive_shear")
    assert hasattr(pf_int_spall, "_uses_history")
    assert hasattr(mech_integrator, "_coupled_pf")

    formulation = config.physics.mechanics.formulation
    operators["mechanical"] = MechanicalOperatorPartial(
        sim, mech_integrator, formulation=formulation
    )
    operators["phase_field"] = PhaseFieldOperatorPartial(sim, pf_int_spall)

    if coupled:
        # coupled: this integrator drives spall only; the shear one is built below
        pf_int_spall._drive_shear = False

        # cross-coupling reads the other driver's field (Phi_shear) read-only
        pf_int_spall._pf_coupling_combined = pf_coupling_combined
        pf_int_spall._f_phi_other = sim.Phi_shear

        # shear PF integrator: Phi_shear / Force_phi_shear / KPF_shear / History_shear
        pf_int_shear = integrator_cls(sim)
        pf_int_shear._pf_use_instant_drive = pf_use_instant_drive
        pf_int_shear._drive_spall = False
        pf_int_shear._drive_shear = True
        pf_int_shear._uses_history = uses_history
        pf_int_shear._fbar_mode = fbar_mode
        pf_int_shear._volume_seam = mech_integrator
        pf_int_shear._f_phi = sim.Phi_shear
        pf_int_shear._f_dphi = getattr(sim, "dPhi_shear", None)
        pf_int_shear._f_force = sim.Force_phi_shear
        pf_int_shear._f_kpf = getattr(sim, "KPF_shear", None)
        pf_int_shear._f_gdiag = getattr(sim, "PF_GlobalDiag_shear", None)
        pf_int_shear._f_hist = sim.History_shear if uses_history else None
        pf_int_shear._f_hist0 = sim.History0_shear if uses_history else None
        if forward_euler:
            pf_int_shear.enable_reaction_max()

        pf_int_shear._pf_coupling_combined = pf_coupling_combined
        pf_int_shear._f_phi_other = sim.Phi

        assert hasattr(pf_int_shear, "_drive_spall")
        assert hasattr(pf_int_shear, "_drive_shear")
        assert hasattr(pf_int_shear, "_uses_history")

        operators["phase_field_shear"] = PhaseFieldOperatorPartial(sim, pf_int_shear)

    if erosion_on:
        pf_ints = [pf_int_spall] + ([pf_int_shear] if coupled else [])
        _configure_erosion(erosion_cfg, mech_integrator, pf_ints, coupled)
    return operators


def _build_grouped_gtn_route(config: SimConfig, sim: Any, route: RouteSelection) -> dict:
    kind = GroupedKind.GENERALIZED_GTN if route.generalized_gtn else GroupedKind.CLASSICAL_GTN
    return {
        "mechanical": build_grouped_mechanical_operator(
            sim,
            route.material_groups,
            kind=kind,
            formulation=route.formulation,
            route_config=config,
            group_kinds=(
                None if route.generalized_gtn else _gtn_group_kinds(config, route.material_groups)
            ),
            guard_elastic_tl_kinematics=not route.generalized_gtn,
        )
    }


def _gtn_group_kinds(config: SimConfig, groups: Any) -> tuple[GroupedKind, ...]:
    """Integrator family of each group of a classical GTN run, chosen from its card.

    A card with a GTN block runs the grouped explicit GTN integrator. A card without one
    runs undamaged on the integrator it has in a run without damage: the constant elastic
    integrator for an Elastic card, the rate-form plastic one otherwise.
    """
    cards = {card.id: card for card in config.materials}
    kinds = []
    for group in groups:
        card = cards[group.param_rows[0]["id"]]
        if card.GTN is not None:
            kinds.append(GroupedKind.CLASSICAL_GTN)
        elif card.type == "Elastic":
            kinds.append(GroupedKind.CONSTANT_ELASTIC)
        else:
            kinds.append(GroupedKind.RATE_FORM)
    return tuple(kinds)


def _build_grouped_rate_form_route(config: SimConfig, sim: Any, route: RouteSelection) -> dict:
    material_groups = route.material_groups
    # warns when tl_tangent='exact' cannot take effect; the value is set per group below
    _apply_tl_tangent_variant(route.integrator_cls, config)
    explicit = config.physics.mechanics.analysis_type == "explicit_dynamic"
    mechanical = build_grouped_mechanical_operator(
        sim,
        material_groups,
        kind=GroupedKind.RATE_FORM,
        formulation=route.formulation,
        geometric_stiffness=route.geometric_stiffness,
        tl_tangent_symmetric=(config.physics.mechanics.tl_tangent != "exact"),
        route_config=config,
        tl_tangent_consistent=(config.physics.mechanics.tl_tangent == "consistent"),
        group_kinds=_rate_form_group_kinds(config, material_groups),
        guard_elastic_tl_kinematics=explicit,
    )
    if explicit:
        mechanical.bind_explicit_failure_flags(
            tuple(group.param_rows[0]["id"] for group in material_groups)
        )
    return {"mechanical": mechanical}


def _rate_form_group_kinds(config: SimConfig, groups: Any) -> tuple[GroupedKind, ...]:
    """Integrator family of each rate-form group, chosen from its card.

    An Elastic card runs the constant elastic integrator, with the same response as on the
    grouped constant-elastic route (St.-Venant–Kirchhoff under total Lagrangian); every other
    card runs the rate-form plastic integrator.
    """
    cards = {card.id: card for card in config.materials}
    return tuple(
        GroupedKind.CONSTANT_ELASTIC
        if cards[group.param_rows[0]["id"]].type == "Elastic"
        else GroupedKind.RATE_FORM
        for group in groups
    )


def _build_grouped_elastic_route(config: SimConfig, sim: Any, route: RouteSelection) -> dict:
    kind = {
        MechanicalRoute.GROUPED_CONSTANT_ELASTIC: GroupedKind.CONSTANT_ELASTIC,
        MechanicalRoute.GROUPED_ORIENTED_ELASTIC: GroupedKind.ORIENTED_ELASTIC,
        MechanicalRoute.GROUPED_HYPERELASTIC: GroupedKind.STATELESS_HYPERELASTIC,
    }[route.kind]
    if route.formulation == "total_lagrangian":
        # warns that tl_tangent='exact' has no effect on the stateless routes
        from tifem.FE_integrators.FE_integrator_Disp_Elastic import MechanicalIntegrator

        _apply_tl_tangent_variant(MechanicalIntegrator, config)
    operator = build_grouped_mechanical_operator(
        sim,
        route.material_groups,
        kind=kind,
        formulation=route.formulation,
        geometric_stiffness=route.geometric_stiffness,
        route_config=config,
    )
    return {"mechanical": operator}


def _build_grouped_finite_strain_route(config: SimConfig, sim: Any, route: RouteSelection) -> dict:
    groups = route.constitutive_groups
    defer_failure = any(len(group.param_rows) > 1 for group in groups)
    if defer_failure:
        groups = route.material_groups
    _apply_tl_tangent_variant(route.integrator_cls, config, finite_strain_state=True)
    return {
        "mechanical": build_grouped_mechanical_operator(
            sim,
            groups,
            kind=GroupedKind.FINITE_STRAIN_STATE,
            formulation=route.formulation,
            geometric_stiffness=route.geometric_stiffness,
            finite_strain_temperature=_isothermal_route_temperature(config),
            defer_finite_strain_failure=defer_failure,
            route_config=config,
        )
    }


def _build_composite_boxel_route(config: SimConfig, sim: Any, route: RouteSelection) -> dict:
    from tifem.Sim_managers.factories.composite_boxel_route import build_composite_boxel_operator

    return build_composite_boxel_operator(config, sim)


def _build_user_law_route(config: SimConfig, sim: Any, route: RouteSelection) -> dict:
    """The ``UserLawIntegrator`` for the one Law card, on the whole mesh."""
    from tifem.FE_integrators.FE_integrator_Disp_UserLaw import UserLawIntegrator

    integrator = UserLawIntegrator(sim, getattr(sim, "Constit", None))
    return {"mechanical": MechanicalOperatorPartial(sim, integrator, formulation="small_strain")}


def _build_single_route(config: SimConfig, sim: Any, route: RouteSelection) -> dict:
    """One integrator for the whole mesh; on the PF path it also serves the phase field."""
    integrator_cls = route.integrator_cls
    formulation = route.formulation
    geometric_stiffness = route.geometric_stiffness
    element_dump_enabled = route.element_dump_enabled
    element_dump_tangent_kind = route.element_dump_tangent_kind
    fs_state = route.fs_state
    operators: dict[str, Any] = {}
    # A plastic card with the quadrature-point tangent keeps its own point values instead of
    # the scratch of the two-pass assembly.
    without_scratch = uses_quadrature_tangent(config) and has_plasticity(config)
    integrator = integrator_cls(sim, **({"allocate_tl_scratch": False} if without_scratch else {}))
    integrator._formulation = formulation
    integrator._geometric_stiffness = geometric_stiffness
    # pre-JIT pull-back stress modulus variant (#929)
    _apply_tl_tangent_variant(
        integrator_cls,
        config,
        integrator,
        finite_strain_state=fs_state,
        constit=getattr(sim, "Constit", None),
    )
    # Stateless finite-strain eval_pk2 route, rotating by R_palette[orient_id[e]] (identity = no-op).
    # Every gate below is a plain bool read by ti.static, so it must be set before the first JIT.
    integrator._gp_indexed_eval_pk2 = bool(
        hasattr(integrator, "_gp_indexed_eval_pk2")
        and formulation == "total_lagrangian"
        and _constit_has_gp_indexed_eval_pk2(getattr(sim, "Constit", None))
    )
    integrator._oriented_eval_pk2 = bool(
        hasattr(integrator, "_oriented_eval_pk2")
        and formulation == "total_lagrangian"
        and (
            _constit_has_finite_strain_eval_pk2(getattr(sim, "Constit", None))
            or integrator._gp_indexed_eval_pk2
        )
    )
    # small-strain per-GP stiffness field: kernels read Constit.get_Lmat_gp(e, gp) (is_eng=2)
    integrator._gp_indexed_small_strain = bool(
        hasattr(integrator, "_gp_indexed_small_strain")
        and formulation == "small_strain"
        and _constit_has_gp_indexed_eval_pk2(getattr(sim, "Constit", None))
    )
    if integrator._gp_indexed_small_strain:
        _is_eng = getattr(getattr(sim, "Constit", None), "is_eng", 2)
        if _is_eng != 2:
            raise ValueError(
                "Elastic.model='field' under small strain needs the tensorial "
                f"Voigt strain convention is_eng=2 (got is_eng={_is_eng}): the "
                "field is stored in Pattern-2 (shear columns x2)."
            )
    # finite-strain HISTORY route (requires_history laws); exclusive with _oriented_eval_pk2
    integrator._oriented_eval_pk1_hist = bool(
        hasattr(integrator, "_oriented_eval_pk1_hist")
        and formulation == "total_lagrangian"
        and _constit_has_finite_strain_history(getattr(sim, "Constit", None))
    )
    # after the tangent and history flags: allocates only on the routes that use the workspace
    if (
        _assembles_tangent(config)
        and not uses_quadrature_tangent(config)
        and hasattr(integrator, "setup_tangent_workspace")
    ):
        integrator.setup_tangent_workspace()
    # GTN element deletion (#537): compile-time constants for the deletion kernels
    if hasattr(integrator, "_gp_failure_fraction"):
        gtn_damage = config.physics.damage
        integrator._gp_failure_fraction = float(
            getattr(gtn_damage, "gp_failure_fraction", 0.45) if gtn_damage is not None else 0.45
        )
        integrator._ramp_window = int(
            getattr(gtn_damage, "ramp_window", 50) if gtn_damage is not None else 50
        )
    # element dump: flags and per-GP F scratch allocated eagerly (late allocation is fragile on Taichi 1.7 arm64)
    integrator._element_dump_enabled = element_dump_enabled
    integrator._element_dump_tangent_kind = element_dump_tangent_kind
    if element_dump_enabled and hasattr(integrator, "_setup_element_dump_scratch"):
        integrator._setup_element_dump_scratch()
    if fs_state:
        integrator.enable_finite_strain_state_route(
            temperature=_isothermal_route_temperature(config)
        )
    # needs the route flags above: it refuses any non-constant-stiffness route
    _configure_hourglass_control(config, sim, integrator)
    # after every route flag (hourglass included): the binding refuses routes it cannot serve
    _bind_route_eigenstrains(config, sim, integrator, _route_cards(config, route.material_groups))
    if uses_quadrature_tangent(config):
        integrator.enable_quadrature_tangent()
    operators["mechanical"] = MechanicalOperatorPartial(sim, integrator, formulation=formulation)

    # the shared integrator carries the PF kernels too; the grouped branch never has PF
    if route.has_phase_field:
        integrator._pf_use_instant_drive = route.pf_use_instant_drive
        operators["phase_field"] = PhaseFieldOperatorPartial(sim, integrator)
    return operators


_ROUTE_BUILDERS = {
    MechanicalRoute.MESH_SELECTED: _build_mesh_selected_route,
    MechanicalRoute.THERMAL: _build_thermal_route,
    MechanicalRoute.GROUPED_PHASE_FIELD: _build_grouped_phase_field_route,
    MechanicalRoute.GROUPED_EXPLICIT_SPALL: _build_grouped_explicit_spall_route,
    MechanicalRoute.VPF_PHASE_FIELD: _build_vpf_phase_field_route,
    MechanicalRoute.GROUPED_GTN: _build_grouped_gtn_route,
    MechanicalRoute.GROUPED_RATE_FORM: _build_grouped_rate_form_route,
    MechanicalRoute.GROUPED_CONSTANT_ELASTIC: _build_grouped_elastic_route,
    MechanicalRoute.GROUPED_ORIENTED_ELASTIC: _build_grouped_elastic_route,
    MechanicalRoute.GROUPED_HYPERELASTIC: _build_grouped_elastic_route,
    MechanicalRoute.GROUPED_FINITE_STRAIN_STATE: _build_grouped_finite_strain_route,
    MechanicalRoute.COMPOSITE_BOXEL: _build_composite_boxel_route,
    MechanicalRoute.USER_LAW: _build_user_law_route,
    MechanicalRoute.SINGLE: _build_single_route,
}


def _route_cards(config: SimConfig, groups: Any) -> list[Any]:
    """Material cards owning the elements of ``groups``.

    No groups (a single integrator over the whole mesh): every card, since every element
    shares that integrator. Groups whose parameter rows name no configured card raise, so an
    eigenstrain is never bound from a card that does not own the elements.
    """
    groups = tuple(groups or ())
    if not groups:
        return list(config.materials)
    ids = []
    for group in groups:
        for row in getattr(group, "param_rows", ()) or ():
            if isinstance(row, dict) and row.get("id") not in ids:
                ids.append(row.get("id"))
    cards = [card for card in config.materials if card.id in ids]
    if not cards or len(cards) != len(ids):
        raise RuntimeError(
            f"the eigenstrain binding cannot resolve the material cards of the route's groups "
            f"(parameter-row ids {ids}, configured cards {[c.id for c in config.materials]})."
        )
    return cards


def _eigenstrain_route_limitation(config: SimConfig, sim: Any, route: RouteSelection) -> str | None:
    """Why the selected route cannot apply the configured eigenstrains, or None when it can."""
    from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
        MechanicalIntegrator as ElasticMechanicalIntegrator,
    )
    from tifem.FE_integrators.FE_integrator_Disp_PF_Elastic import (
        MechanicalPFIntegrator as ElasticMechanicalPFIntegrator,
    )
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
        MechanicalIntegrator as PlasticMechanicalIntegrator,
    )
    from tifem.Sim_managers.allocation.thermal_support import ThermalSupport

    mechanics = config.physics.mechanics
    if mechanics.analysis_type == "explicit_dynamic":
        limitation = _explicit_eigenstrain_limitation(config, route)
        if limitation is not None:
            return limitation
    elif mechanics.analysis_type not in _EIGENSTRAIN_ANALYSES:
        return (
            f"analysis_type='{mechanics.analysis_type}': it is wired for "
            f"{' and '.join(_EIGENSTRAIN_ANALYSES)}, and for explicit_dynamic on the rate-form "
            "plastic routes with the thermal PDE off"
        )
    if ThermalSupport.for_sim(sim) is not None:
        return (
            "a partial thermal support (thermal PDE on some domains only): the mechanics reads "
            "the temperature through the full-mesh connectivity"
        )
    route_name = (
        f"'{route.integrator_key}'" if route.kind is MechanicalRoute.SINGLE else route.kind.value
    )
    rate_form = route.kind is MechanicalRoute.GROUPED_RATE_FORM
    if route.kind is MechanicalRoute.SINGLE:
        cls = route.integrator_cls
        if route.fs_state:
            return "the registered finite-strain behaviour route, which is isothermal"
        if cls is ElasticMechanicalPFIntegrator and mechanics.analysis_type != "quasi_static":
            return (
                f"the degraded-elastic phase-field route ({route_name}) under "
                f"analysis_type='{mechanics.analysis_type}': the eigenstrain-corrected phase-field "
                "drive is checked under quasi-static mechanics only"
            )
        if cls not in (
            ElasticMechanicalIntegrator,
            PlasticMechanicalIntegrator,
            ElasticMechanicalPFIntegrator,
        ):
            return f"the '{route.integrator_key}' mechanical route ({cls.__name__})"
        rate_form = cls is PlasticMechanicalIntegrator
    elif route.kind.value not in _EIGENSTRAIN_GROUPED_ROUTES:
        return f"the {route.kind.value} mechanical route"
    if not rate_form and not getattr(config.physics.thermal, "enabled", False):
        return (
            f"the {route_name} mechanical route without the thermal PDE: the thermal eigenstrain "
            "is then driven by the committed adiabatic Gauss-point temperature El_Temp0, which "
            "only the rate-form plastic routes carry; enable physics.thermal for a nodal "
            "temperature"
        )
    if rate_form:
        from tifem.Sim_managers.config.material_traits import initial_thermal_temperature

        starts = {
            card.id: initial_thermal_temperature(card, config.physics.thermal)
            for card in config.materials
        }
        if len(set(starts.values())) > 1:
            return (
                f"the rate-form plastic route ({route_name}) with per-card initial temperatures "
                f"{starts} K: per-card initial temperatures on a coupled mechanical route are "
                "taken only by the checked grouped mechanics-Fourier step, which does not carry "
                "thermal expansion yet. Give every card the same initial temperature; the "
                "stress-free temperatures may differ"
            )
    return None


def _explicit_eigenstrain_limitation(config: SimConfig, route: RouteSelection) -> str | None:
    """Why explicit dynamics cannot apply the eigenstrain on ``route``, or None when it can.

    Explicit dynamics applies it on the rate-form plastic integrator (single material or
    per-material rate-form groups) with the thermal PDE off, driven by the adiabatic
    Gauss-point temperature of the previous step.
    """
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
        MechanicalIntegrator as PlasticMechanicalIntegrator,
    )

    if getattr(config.physics.thermal, "enabled", False):
        return (
            "analysis_type='explicit_dynamic' with physics.thermal enabled: the staggered "
            "explicit thermo-mechanical step does not commit the rate-form start temperature "
            "EigTemp0 or pass the conducted temperature to the explicit return map; explicit "
            "dynamics applies the thermal eigenstrain with the thermal PDE off, driven by the "
            "adiabatic Gauss-point temperature"
        )
    kind = route.kind
    if kind is MechanicalRoute.VPF_PHASE_FIELD:
        return (
            "the explicit phase-field route (MechanicalVPFIntegrator): its pressure comes from "
            "the equation of state, whose energy and temperature dependence already carries the "
            "thermal pressure, so an added thermal eigenstrain would count it twice"
        )
    if kind is MechanicalRoute.GROUPED_EXPLICIT_SPALL:
        return (
            "the grouped explicit spall route (MechanicalVPFIntegrator): its pressure comes "
            "from the equation of state, which already carries the thermal pressure, so an "
            "added thermal eigenstrain would count it twice"
        )
    if kind is MechanicalRoute.GROUPED_GTN or route.integrator_key == "disp_gtn":
        return (
            "the explicit GTN routes (GTN and generalized GTN): their porous return maps take "
            "no eigenstrain increment"
        )
    if kind is MechanicalRoute.GROUPED_RATE_FORM:
        return None
    if kind is MechanicalRoute.SINGLE and route.integrator_cls is PlasticMechanicalIntegrator:
        if route.fs_state:
            return "the registered finite-strain behaviour route, which is isothermal"
        return None
    name = route.kind.value
    if kind is MechanicalRoute.SINGLE:
        cls = route.integrator_cls
        name = f"'{route.integrator_key}' ({getattr(cls, '__name__', cls)})"
    return (
        f"analysis_type='explicit_dynamic' on the {name} mechanical route: explicit dynamics "
        "applies the thermal eigenstrain on the rate-form plastic routes only"
    )


class UnreadThermalExpansionWarning(UserWarning):
    """A card's thermal expansion has no mechanical effect in this configuration."""


def _warn_unread_thermal_expansion(config: SimConfig) -> None:
    """Warn once per build when cards carry an expansion coefficient that nothing reads.

    tifem passes no temperature increment to a return map or an EOS, so without
    ``physics.mechanics.eigenstrains: [thermal]`` the coefficient changes nothing even when the
    thermal PDE runs.
    """
    from tifem.FE_integrators._eigenstrain import card_has_thermal_expansion

    physics = config.physics
    if "thermal" in physics.mechanics.eigenstrains or not physics.mechanics.enabled:
        return
    if not getattr(physics.thermal, "enabled", False):
        return
    ids = [card.id for card in config.materials if card_has_thermal_expansion(card)]
    if ids:
        warnings.warn(
            f"materials {ids} set Thermal.thermal_expansion, which has no mechanical effect "
            "unless physics.mechanics.eigenstrains lists 'thermal' (tifem passes no temperature "
            "increment to a return map or an EOS).",
            UnreadThermalExpansionWarning,
            stacklevel=2,
        )


def _require_eigenstrain_route(config: SimConfig, sim: Any, route: RouteSelection) -> None:
    """Refuse a configured eigenstrain on a route that would silently drop it."""
    eigenstrains = list(config.physics.mechanics.eigenstrains)
    if not eigenstrains or route.kind is MechanicalRoute.THERMAL:
        return
    limitation = _eigenstrain_route_limitation(config, sim, route)
    if limitation is not None:
        raise NotImplementedError(
            f"physics.mechanics.eigenstrains={eigenstrains} is not wired for {limitation}. It is "
            "applied by the elastic integrator (small strain and St. Venant-Kirchhoff, "
            "quasi-static or implicit-dynamic; anisotropic and stateless finite strain, "
            "quasi-static), the rate-form plastic integrator (quasi-static or implicit-dynamic; "
            "explicit dynamics with the thermal PDE off) "
            "and the degraded-elastic phase-field integrator (small strain and St. "
            "Venant-Kirchhoff; quasi-static), on a single material or on per-material "
            "constant-elastic, oriented-elastic, stateless-hyperelastic and rate-form groups."
        )
    if not getattr(config.physics.thermal, "enabled", False):
        _log_adiabatic_eigenstrain_start(config)


def _log_adiabatic_eigenstrain_start(config: SimConfig) -> None:
    """Log the temperatures an adiabatic eigenstrain starts from (thermal PDE off).

    The adiabatic Gauss-point temperature starts at ``physics.thermal.initial_temperature`` (or a
    card's own ``Thermal.initial_temperature``) even though the thermal PDE is disabled, and the
    expansion is measured from each card's stress-free temperature; a mismatch puts an initial
    eigenstrain into the first step, so both are stated.
    """
    from tifem.FE_integrators._eigenstrain import card_has_thermal_expansion
    from tifem.Sim_managers.config.material_traits import initial_thermal_temperature

    thermal = config.physics.thermal
    starts = sorted({initial_thermal_temperature(card, thermal) for card in config.materials})
    stress_free = {
        card.id: float(card.Thermal.stress_free_temperature)
        for card in config.materials
        if card_has_thermal_expansion(card)
    }
    logger.info(
        "Thermal eigenstrain without the thermal PDE: the committed adiabatic Gauss-point "
        "temperature drives it, starting at %s K (physics.thermal.initial_temperature, used "
        "although physics.thermal.enabled is false); stress-free temperature per card [K]: %s.",
        ", ".join(f"{t:g}" for t in starts),
        stress_free,
    )


def _bind_route_eigenstrains(
    config: SimConfig, sim: Any, integrator: Any, cards: list[Any]
) -> None:
    """Bind the eigenstrain coupling of ``cards`` (which share ``integrator``) before its JIT."""
    from tifem.FE_integrators._eigenstrain import (
        card_eigenstrain_coupling,
        card_eigenstrain_key,
    )
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
        MechanicalIntegrator as PlasticMechanicalIntegrator,
    )

    eigenstrains = tuple(config.physics.mechanics.eigenstrains)
    if not eigenstrains:
        return
    if not hasattr(integrator, "bind_eigenstrain"):
        raise NotImplementedError(
            f"physics.mechanics.eigenstrains={list(eigenstrains)}: the mechanical integrator "
            f"{type(integrator).__name__} has no bind_eigenstrain, so it would drop them."
        )
    keys = {card_eigenstrain_key(card, eigenstrains) for card in cards}
    if len(keys) > 1:
        raise NotImplementedError(
            f"materials {[card.id for card in cards]} share one mechanical integrator on this "
            "route but have different eigenstrains (expansion coefficients or stress-free "
            "temperature); the integrator binds one coupling. Use cards that also differ "
            "mechanically, so each runs as its own constitutive group, or a common eigenstrain."
        )
    if config.physics.mechanics.analysis_type == "implicit_dynamic":
        stateless = getattr(integrator, "_oriented_eval_pk2", False) or getattr(
            integrator, "_checked_stateless_tl", False
        )
        if stateless or getattr(integrator, "_gp_indexed_small_strain", False):
            raise NotImplementedError(
                f"physics.mechanics.eigenstrains={list(eigenstrains)} under "
                "analysis_type='implicit_dynamic' is checked on the constant-stiffness elastic "
                "routes (small strain and St. Venant-Kirchhoff) only; the anisotropic, "
                "hyperelastic and per-point stiffness routes run it quasi-static."
            )
    coupling = card_eigenstrain_coupling(cards[0], eigenstrains, sim.default_fp)
    if isinstance(integrator, PlasticMechanicalIntegrator):
        # Without the thermal PDE the committed adiabatic temperature drives the expansion.
        adiabatic = not getattr(config.physics.thermal, "enabled", False)
        integrator.bind_eigenstrain(coupling, adiabatic=adiabatic)
        # The rate form starts each point from its card's stress-free temperature.
        integrator.init_eigenstrain_state()
    elif not getattr(config.physics.thermal, "enabled", False) and (
        getattr(sim, "El_Temp", None) is not None
    ):
        # An elastic group beside rate-form groups: without the thermal PDE it reads the
        # adiabatic Gauss-point temperature like them (its own elements never heat).
        integrator.bind_eigenstrain(
            coupling, adiabatic=True, adiabatic_live=getattr(sim, "El_Temp0", None) is None
        )
    else:
        integrator.bind_eigenstrain(coupling)


class FEOperatorFactory:
    """Select, instantiate and wrap the FE integrators for every active physics."""

    @staticmethod
    def create(
        config: SimConfig,
        sim: Any,
    ) -> dict[str, Any]:
        """Return operators keyed ``"mechanical"``, ``"phase_field"`` (``"phase_field_shear"``), ``"thermal"``."""
        route = select_mechanical_route(config, sim)
        _require_eigenstrain_route(config, sim, route)
        _warn_unread_thermal_expansion(config)
        mechanics = config.physics.mechanics
        if (
            mechanics is not None
            and mechanics.tl_tangent == "consistent"
            and route.kind.value not in _CONSISTENT_TL_TANGENT_ROUTES
        ):
            raise NotImplementedError(
                "physics.mechanics.tl_tangent='consistent' is not available on the "
                f"'{route.kind.value}' route: it is implemented for the implicit "
                "corotational TL routes only (rate-form J2 plasticity, single or grouped, the "
                "single implicit phase-field plastic integrator and the single implicit "
                "classical GTN integrator)."
            )
        operators = _ROUTE_BUILDERS[route.kind](config, sim, route)
        _enable_residual_floor(config, operators.get("mechanical"))
        _enable_native_gtn_paths(config, sim, operators.get("mechanical"))
        if route.kind is MechanicalRoute.MESH_SELECTED:
            return operators

        thermal = config.physics.thermal
        if thermal is not None and thermal.enabled and config.physics.mechanics.enabled:
            from tifem.FE_integrators.FE_integrator_Thermal import (
                ThermalIntegrator,
            )

            thermal_integ = ThermalIntegrator(sim)
            operators["thermal"] = _create_thermal_op(sim, thermal_integ, config)

        return operators

    @staticmethod
    def available_integrators() -> list[str]:
        """Return names of supported integrator types."""
        return ["disp", "disp_gtn", "disp_pf", "vpf", "thermal"]


def _enable_residual_floor(config: SimConfig, operator: Any) -> None:
    """Assemble the residual round-off scale when ``solver.mechanical.residual_floor_factor`` is set.

    Runs before any force kernel compiles. A route that cannot assemble it logs a warning and
    keeps the plain tolerance test.
    """
    mechanical = getattr(getattr(config, "solver", None), "mechanical", None)
    if getattr(mechanical, "residual_floor_factor", None) is None or operator is None:
        return
    enable = getattr(operator, "enable_residual_scale", None)
    if callable(enable) and enable() is True:
        return
    logger.warning(
        "solver.mechanical.residual_floor_factor is set, but the %s mechanical operator does "
        "not assemble the residual round-off scale (supported: elastic, J2/EVP plastic and "
        "phase-field mechanical integrators without cohesive elements or erosion); Newton uses "
        "its tolerance only.",
        type(operator).__name__,
    )


def _enable_native_gtn_paths(config: SimConfig, sim: Any, operator: Any) -> list[str]:
    """Arm the experimental GTN engine opt-ins on the built mechanical integrators.

    Runs before any GTN kernel compiles, since both switches are read when a kernel is
    compiled. ``optimization.native_gtn_tangent_store`` arms the engine Mandel tangent store
    of the classical GTN integrators only; ``optimization.native_generalized_gtn_lu`` arms the
    engine 9x9 LU of the generalized GTN returns only. Other integrators and laws are left as
    they are. The ``_nw_engine`` path override still takes precedence, and an engine without
    the operation leaves the reference in place. Returns the options armed; an option set on
    a run without the matching GTN integrator logs a warning and has no effect.
    """
    optimization = getattr(config, "optimization", None)
    store = bool(getattr(optimization, "native_gtn_tangent_store", False))
    lu = bool(getattr(optimization, "native_generalized_gtn_lu", False))
    if not (store or lu):
        return []
    from ticonstit.GTN.generalized_stress_return import GeneralizedGTNReturn
    from tifem.FE_integrators.FE_integrator_Disp_Generalized_GTN import (
        GroupedExplicitGeneralizedGTNIntegrator,
    )
    from tifem.FE_integrators.FE_integrator_Disp_Generalized_GTN import (
        MechanicalIntegrator as GeneralizedGTNIntegrator,
    )
    from tifem.FE_integrators.FE_integrator_Disp_GTN import MechanicalIntegrator as GTNIntegrator

    armed = set()
    owners = getattr(operator, "group_operators", (operator,)) if operator is not None else ()
    for owner in owners:
        integrator = getattr(owner, "integrator", None)
        if not isinstance(integrator, GTNIntegrator):
            continue
        generalized = isinstance(
            integrator, (GeneralizedGTNIntegrator, GroupedExplicitGeneralizedGTNIntegrator)
        )
        if store and not generalized:
            integrator._native_tangent_store_opt_in = True
            armed.add("native_gtn_tangent_store")
        if lu and generalized:
            behaviour = (
                getattr(integrator, "_porous", None)
                or getattr(integrator, "_constit", None)
                or getattr(sim, "Constit", None)
            )
            core = getattr(behaviour, "core", None)
            if isinstance(core, GeneralizedGTNReturn):
                core.native_lu9 = True
                armed.add("native_generalized_gtn_lu")
    for name, requested in (
        ("native_gtn_tangent_store", store),
        ("native_generalized_gtn_lu", lu),
    ):
        if requested and name not in armed:
            logger.warning(
                "optimization.%s is set, but this run has no %s integrator; it has no effect.",
                name,
                "classical GTN" if name == "native_gtn_tangent_store" else "generalized GTN",
            )
    return sorted(armed)


def _require_grouped_registered_state_trial(config: SimConfig, sim: Any, groups: Any) -> None:
    """Require the isothermal mechanical route and its registered material interfaces."""
    mode = getattr(getattr(getattr(sim, "fields", None), "metadata", None), "mode", None)
    mechanics = config.physics.mechanics
    if (
        mechanics.analysis_type != "quasi_static"
        or mechanics.formulation != "total_lagrangian"
        or not mechanics.geometric_stiffness
        or mechanics.tl_tangent != "symmetric"
        or config.solver.mechanical.type != "newton_krylov"
        or config.solver.mechanical.load_predictor != "none"
        or config.optimization.ti_type != "f64"
        or mode != "global"
        or config.mesh.element_type != "hex8"
        or config.mesh.dim != 3
        or config.mesh.integration != "full"
        or has_cohesive_interface(config.mesh)
        or getattr(config.physics.thermal, "enabled", False)
        or getattr(config.physics.damage, "enabled", False)
        or getattr(config.output.element_dump, "enabled", False)
    ):
        raise NotImplementedError(
            "Grouped registered finite-strain mechanics requires isothermal f64 quasi-static "
            "total Lagrangian with full 3D HEX8, global fields, geometric stiffness, "
            "tl_tangent='symmetric', solver.mechanical.type='newton_krylov', "
            "load_predictor='none', and no damage, cohesive interfaces or element dumps"
        )
    cards = {card.id: card for card in config.materials}
    for group in groups:
        (row,) = group.param_rows
        card = cards[row["id"]]
        material = card.HyperElastic
        if (
            material is None
            or material.model != "log_strain_associative"
            or getattr(material.Plastic, "type", None) != "PowerLawModel"
            or getattr(material.Criterion, "model", "j2") != "j2"
            or getattr(card.Elastic, "model", None) != "isotropic"
            or card.EOS is not None
            or card.PF_model is not None
            or card.orientation is not None
            or not _constit_has_finite_strain_state(group.constitutive)
        ):
            raise NotImplementedError(
                f"Material ID {card.id} must use the registered log_strain_associative state "
                "interface with J2, PowerLawModel hardening, isotropic elasticity and "
                "identity orientation for grouped finite-strain mechanics"
            )


def _isothermal_route_temperature(config: SimConfig) -> float | None:
    """Uniform absolute temperature (K) for the finite-strain TL route, or None for the integrator default.

    Raises ``NotImplementedError`` for an enabled thermal block: the route is isothermal.
    """
    thermal = getattr(getattr(config, "physics", None), "thermal", None)
    if thermal is None:
        return None
    if bool(getattr(thermal, "enabled", False)):
        raise NotImplementedError(
            "FEOperatorFactory.create: physics.thermal.enabled is True together "
            "with a log_strain_associative material, but the registered "
            "finite-strain TL route is ISOTHERMAL — its state seam "
            "(eval_pk1_state_diagnostics) returns no updated temperature, so it "
            "can neither consume a per-Gauss-point temperature nor feed back "
            "adiabatic self-heating. Running it at the initial temperature would "
            "silently over-predict the flow stress of a thermally softening "
            "hardening card. Disable physics.thermal for this material, or use "
            "the rate-form corotational plastic route, which threads El_Temp."
        )
    return float(getattr(thermal, "initial_temperature", ROOM_TEMPERATURE_K))


def _create_thermal_op(sim: Any, integrator: Any, config: SimConfig) -> Any:
    """Create thermal operator using fe_operators adapters."""
    return create_thermal_operator(sim, integrator, mode="partial")


class GroupedMechanicalOperator(FEOperatorBase):
    """Mechanical operator fanned over one sub-operator per ``ConstitutiveGroup`` (disjoint elements).

    A kernel cannot switch criterion class on a runtime integer, hence one block per group.
    With a ``sim`` handle the composite zeroes the shared ``Force`` / ``GlobalDiag`` / ``Mass``
    once and adds the external load contribution after all groups have run.
    """

    def __init__(
        self,
        group_operators: Any,
        sim: Any = None,
        *,
        tl_kinematic_status=None,
        material_flags=None,
    ) -> None:
        super().__init__()
        ops = tuple(group_operators)
        if not ops:
            raise ValueError(
                "GroupedMechanicalOperator requires at least one group operator "
                "(one per constitutive group); got an empty sequence."
            )
        from ticonstit.EVP_Uni import constitutive_model

        self.group_operators = ops
        self._evp_groups = {
            id(op): (index, constitutive)
            for index, op in enumerate(ops)
            if isinstance(
                constitutive := getattr(getattr(op, "integrator", None), "_constit", None),
                constitutive_model,
            )
        }
        self.explicit_failure_flags: tuple[tuple[int, Any], ...] = ()
        # One failure description per flag; empty means every flag is a return-map failure.
        self.explicit_failure_labels: tuple[str, ...] = ()
        self.explicit_history_names: tuple[str, ...] = ()
        self.erosion = None
        self.explicit_failure_label = "return map failed"
        self._gtn_trial_fields: dict[str, Any] = {}
        self.grouped_generalized_gtn = False
        self._tl_kinematic_status = tl_kinematic_status
        self._material_flags = material_flags
        # with sim: this layer owns the zero of Force / GlobalDiag / Mass and the copy to out_r
        self.sim = sim
        self._external_work = None
        # Scratch for the load-tangent matvec, built on the first matvec with a tangent load.
        self._tangent_work = None
        force = getattr(sim, "Force", None)
        if force is not None:
            from tifem.Sim_managers.allocation.execution_storage import ExecutionStorageRegistry

            self._external_work = ExecutionStorageRegistry.for_simulation(
                sim
            ).external_load_scratch(force)

    @property
    def kinematic_status(self) -> Any:
        """Device flag of the checked stateless TL route (nonzero after an invalid trial), or None."""
        return self._tl_kinematic_status

    def bind_explicit_failure_flags(self, material_ids: tuple[int, ...]) -> None:
        """Collect the device trial-failure flags the groups report, keyed by material ID.

        ``material_ids`` lists the owner of each group in group order. Each group contributes
        what its integrator reports: a group with an EVP law its return-map flag, a
        constant-elastic group with the TL Jacobian guard its kinematic flag, and any other
        group nothing. ``explicit_failure_labels`` names each flag's failure. The strategy
        reduces all flags on the device, so a trial still costs one status read.
        """
        if len(material_ids) != len(self.group_operators):
            raise RuntimeError("Grouped explicit failure flags need one material ID per group")
        flags, labels = [], []
        for material_id, op in zip(material_ids, self.group_operators, strict=True):
            evp = self._evp_groups.get(id(op))
            if evp is not None:
                flags.append((material_id, evp[1].simulation_failed_flag))
                labels.append(self.explicit_failure_label)
            status = getattr(getattr(op, "integrator", None), "_tl_kinematic_status", None)
            if status is not None:
                flags.append((material_id, status))
                labels.append("invalid kinematics or nonfinite response of the TL trial")
        if not flags:
            raise RuntimeError("A grouped explicit trial needs at least one group failure flag")
        self.explicit_failure_flags = tuple(flags)
        self.explicit_failure_labels = tuple(labels)

    def bind_explicit_gtn(
        self, material_ids: tuple[int, ...], *, generalized: bool = False
    ) -> None:
        """Bind the trial status of every group and the GTN rollback fields.

        ``material_ids`` lists the owner of each group in group order. A GTN group reports
        its terminal return status; a group without a GTN law its return-map flag (plastic)
        or its TL kinematic flag (constant elastic). ``explicit_failure_labels`` names each
        flag's failure, and the strategy reduces all of them in one status read.
        """
        self.explicit_failure_label = "GTN trial failed"
        self.explicit_history_names = (
            "VolFrc",
            "Fstar",
            "Hydro",
            "SNUMX",
            "IsNuc",
            "Frac",
            "is_vanished",
            "ramp_counter",
            "Force_snapshot",
        )
        self.grouped_generalized_gtn = generalized
        if generalized:
            view = self.sim.fields.compact_gp_views["generalized_gtn"]
            self.explicit_history_names += view.field_names
        flags, labels = [], []
        for material_id, suboperator in zip(material_ids, self.group_operators, strict=True):
            integrator = suboperator.integrator
            gtn_flag = getattr(integrator, "_gtn_trial_failure", None)
            if gtn_flag is not None:
                flags.append((material_id, gtn_flag))
                labels.append(self.explicit_failure_label)
                self._gtn_trial_fields[f"gtn_trial_failure_{material_id}"] = gtn_flag
                # The law's flag is raised for coalesced points too. An implicit solve rejects a
                # trial at any nonzero field of ``trial_state_fields``, so there it is left out:
                # ``gtn_flag`` holds every failed return and no coalesced point.
                if not generalized and not integrator.has_gtn_committed_history:
                    self._gtn_trial_fields[f"gtn_library_flag_{material_id}"] = (
                        integrator._constit.simulation_failed_flag
                    )
                continue
            # A group without a GTN law reports what its own integrator reports.
            evp = self._evp_groups.get(id(suboperator))
            if evp is not None:
                flags.append((material_id, evp[1].simulation_failed_flag))
                labels.append("return map failed")
            status = getattr(integrator, "_tl_kinematic_status", None)
            if status is not None:
                flags.append((material_id, status))
                labels.append("invalid kinematics or nonfinite response of the TL trial")
        self.explicit_failure_flags = tuple(flags)
        self.explicit_failure_labels = tuple(labels)

    def ndof(self) -> int:
        """Total DOFs — identical across groups (they share one nodal space)."""
        return int(self.group_operators[0].ndof())

    def _validate_assembly(self) -> None:
        """Require a load assembly context and reject unsupported interface physics."""
        loads = getattr(self.bc_context, "loads", None)
        if loads and self._external_work is None:
            raise NotImplementedError(
                "GroupedMechanicalOperator needs a simulation force field for external-load assembly"
            )
        if loads and any(isinstance(load, PressureLoad) for load in loads):
            raise NotImplementedError(
                "Follower pressure has no implicit load tangent. Use the explicit pressure path."
            )
        if self.sim is not None and _resolve_cohesive_element(self.sim) is not None:
            raise NotImplementedError(
                "GroupedMechanicalOperator: cohesive-interface internal force / "
                "tangent / diagonal is not implemented for the grouped composite — "
                "the cohesive contribution would be SILENTLY DROPPED. Use the "
                "ungrouped MechanicalOperatorPartial for cohesive runs."
            )

    def trial_state_fields(self) -> dict[str, Any]:
        """Return material failure fields that the solve observes and rolls back."""
        fields = (
            {
                f"material_failure_{index}": constitutive.simulation_failed_flag
                for index, constitutive in self._evp_groups.values()
            }
            if self._material_flags is None
            else {
                f"material_failure_id_{owner}": flag for owner, flag in self._material_flags.items()
            }
        )
        fields.update(
            (f"material_failure_{index}", integrator._tl_fs_status)
            for index, op in enumerate(self.group_operators)
            if getattr(
                integrator := getattr(op, "integrator", None), "_defer_finite_strain_failure", False
            )
            is True
        )
        if self._tl_kinematic_status is not None:
            fields["kinematic_failure"] = self._tl_kinematic_status
        fields.update(self._gtn_trial_fields)
        if self.erosion is not None:
            fields.update(self.erosion.trial_state_fields())
        return fields

    def update_operator(self, state: Any, policy: dict[str, Any] | None = None) -> None:
        """Zero ``sim.GlobalDiag`` once, then let each group fill its tangent rows and add its diagonal."""
        self._validate_assembly()
        if self.sim is not None:
            gdiag = getattr(self.sim, "GlobalDiag", None)
            if gdiag is not None and hasattr(gdiag, "fill"):
                gdiag.fill(0.0)
        for op in self.group_operators:
            op.update_operator(state, policy)
        if self._tangent_loads():
            self._refresh_load_tangents(self.sim, getattr(self.sim, "GlobalDiag", None))
        self._stats["n_operator_updates"] += 1

    def enable_residual_scale(self) -> bool:
        """Scatter ``|f^e|`` into one shared field when every group's integrator supports it.

        Not with erosion (its forces bypass the integrators) or a sub-operator other than the
        accumulating per-group one.
        """
        if getattr(self, "_abs_scale", None) is not None:
            return True
        if self.sim is None or self.erosion is not None:
            return False
        if not all(isinstance(op, _GroupMechanicalSubOperator) for op in self.group_operators):
            return False
        integrators = tuple(op.integrator for op in self.group_operators)
        if not supports_abs_force(integrators):
            return False
        self._abs_scale = ResidualAbsScale(self.sim.Force, integrators)
        return True

    def residual_scale(self, constraints: Any = None) -> float | None:
        """``||sum_e |f^e| + |f_ext|||_2`` of the last residual over the free DOFs, or ``None``."""
        scale = getattr(self, "_abs_scale", None)
        return None if scale is None else scale.norm(constraints)

    def assemble_residual(self, x: Any, state: Any, out_r: Any) -> None:
        """Accumulate bulk forces and subtract the external force once."""
        self._validate_assembly()
        abs_scale = getattr(self, "_abs_scale", None)
        if self.sim is not None:
            self.sim.Force.fill(0.0)
            if abs_scale is not None:
                abs_scale.begin()
        for op in self.group_operators:
            op.assemble_residual(x, state, out_r)
        if self.sim is not None:
            residual = self.sim.Force if out_r is None else out_r
            if residual is not self.sim.Force:
                residual.copy_from(self.sim.Force)
            if getattr(self.bc_context, "loads", None):
                work_fext = self._external_work
                self.assemble_external_loads(self.sim if state is None else state, work_fext)
                subtract_fields(residual, work_fext, residual)
                if abs_scale is not None:
                    abs_scale.add_abs(work_fext)
        self._stats["n_residual_evals"] += 1

    def apply_A(self, v: Any, state: Any, out_y: Any) -> None:
        """Accumulate the bulk tangent action of every group."""
        self._validate_assembly()
        if self.sim is not None and out_y is not None and hasattr(out_y, "fill"):
            out_y.fill(0.0)
        for op in self.group_operators:
            op.apply_A(v, state, out_y)
        if self._tangent_loads():
            if self._tangent_work is None:
                from tifem.fe_operators.adapters import _make_field_like_force

                self._tangent_work = _make_field_like_force(self.sim.Force)
            self._subtract_load_tangent(v, self.sim, out_y, self._tangent_work)
        self._stats["n_matvec_evals"] += 1

    def apply_precond(self, r: Any, state: Any, out_z: Any) -> None:
        """Delegate to the first group: the Jacobi diagonal ``sim.GlobalDiag`` is shared and fully assembled."""
        self._validate_assembly()
        self.group_operators[0].apply_precond(r, state, out_z)

    def assemble_block_jacobi(self, D: Any) -> None:
        """Scatter the nodal 3x3 diagonal blocks of the shared ``Sim.Ktangent`` into ``D``.

        Every group fills the ``Ktangent`` rows of its own elements, and the scatter runs over the
        whole mesh, so the first group's integrator assembles the full block diagonal. With the
        quadrature-point tangent there is no such field and every group adds the blocks of its
        own elements. The roller blocks of the last :meth:`update_operator` are added once, here.
        """
        self._validate_assembly()
        if getattr(self.sim, "element_blocks", None):
            raise NotImplementedError(
                "Mesh-selected elements require scalar diagonal preconditioning"
            )
        integrator = getattr(self.group_operators[0], "integrator", None)
        if integrator is None or not hasattr(integrator, "assemble_block_jacobi"):
            raise RuntimeError(
                "GroupedMechanicalOperator.assemble_block_jacobi: the group integrators do "
                "not expose assemble_block_jacobi(D)."
            )
        integrator.assemble_block_jacobi(D)
        if getattr(integrator, "_quadrature_tangent", False) is True:
            for op in self.group_operators[1:]:
                op.integrator.assemble_block_jacobi(D)
        self._add_load_tangent_blocks(D)

    def rebuild_lumped_mass(self):
        """Clear the shared nodal mass once and accumulate the active owners."""
        if self.sim is None:
            raise RuntimeError(
                "GroupedMechanicalOperator.compute_lumped_mass() "
                "requires a live sim-backed grouped operator."
            )

        if getattr(self.sim, "element_blocks", None):
            raise NotImplementedError("Mesh-selected quasi-static mechanics has no mass assembly")
        self.sim.Mass.fill(0.0)

        for op in self.group_operators:
            op.accumulate_lumped_mass()

    def compute_lumped_mass(self):
        """Assemble the shared mass and return its per-DOF diagonal."""
        self.rebuild_lumped_mass()
        nodal_mass = np.asarray(
            self.sim.Mass.to_numpy(),
            dtype=np.float64,
        ).reshape(-1)

        try:
            dim = int(self.sim.Displacement.n)
        except Exception:
            disp = np.asarray(self.sim.Displacement.to_numpy())
            dim = int(disp.shape[1]) if disp.ndim > 1 else 1

        return np.repeat(nodal_mass, dim)


class _GroupMechanicalSubOperator(FEOperatorBase):
    """Per-group sub-operator that ACCUMULATES into the shared nodal buffers, never zeroing them.

    Valid only under ``GroupedMechanicalOperator``, which owns the zero and the final copy.
    """

    def __init__(self, sim: Any, integrator: Any) -> None:
        super().__init__()
        self.sim = sim
        self.integrator = integrator
        self._ndof = sim.Nnodes

    def ndof(self) -> int:
        return self._ndof

    def assemble_residual(self, x: Any, state: Any, out_r: Any) -> None:
        """Atomic-add this group's internal force into ``sim.Force`` (no zero, no copy to ``out_r``)."""
        self.integrator.Calc_Inner_Force()
        self._stats["n_residual_evals"] += 1

    def apply_A(self, v: Any, state: Any, out_y: Any) -> None:
        """Atomic-add this group's ``K·v`` into ``out_y`` (no self-zero)."""
        self.integrator.Mat_Vec_Ku(v, out_y)
        self._stats["n_matvec_evals"] += 1

    def update_operator(self, state: Any, policy: dict[str, Any] | None = None) -> None:
        """Fill this group's ``Ktangent`` rows and atomic-add its diagonal (no ``GlobalDiag`` zero)."""
        self.integrator.Calc_Element_Stiffness()
        self._stats["n_operator_updates"] += 1

    def accumulate_lumped_mass(self) -> None:
        """Accumulate this group's mass into the shared sim.Mass field."""
        self.integrator.lumped_mass_matrix()

    def apply_precond(self, r: Any, state: Any, out_z: Any) -> None:
        """Apply the diagonal Jacobi preconditioner over the shared diagonal."""
        self.integrator.Precon_Ku(r, out_z)


def _per_material_groups(sim: Any) -> list[Any]:
    """``sim._constitutive_groups`` split so that each group is one material parameter row.

    The signature grouping puts same-class materials with different parameters (two power-law
    steels) in one group with several ``param_rows``; the kernels bind one concrete block per
    group, so each row becomes its own group with that material's prebuilt block
    (``sim._materials[id]``). Empty without groups (mock sims, mechanics off).
    """
    from tifem.Sim_managers.factories.material_factory import ConstitutiveGroup

    groups = tuple(getattr(sim, "_constitutive_groups", ()) or ())
    materials = getattr(sim, "_materials", None) or {}
    out: list[Any] = []
    for group in groups:
        rows = tuple(getattr(group, "param_rows", ()) or ())
        if len(rows) <= 1:
            out.append(group)
            continue
        element_ids = np.asarray(group.element_ids)
        param_id = np.asarray(group.param_id)
        if param_id.shape != element_ids.shape:
            raise ValueError("Constitutive group parameter IDs must align with element IDs")
        if param_id.dtype.kind not in "iu" or np.any(param_id < 0) or np.any(param_id >= len(rows)):
            raise ValueError("Constitutive group parameter IDs are outside its parameter rows")
        # A stable sort keeps original element order within each row.
        row_of_element = param_id.astype(np.int64)
        ranked = np.argsort(row_of_element, kind="stable")
        bounds = np.cumsum(np.bincount(row_of_element, minlength=len(rows)))[:-1]
        elements_by_row = [element_ids[positions] for positions in np.split(ranked, bounds)]
        for row_index, row in enumerate(rows):
            ids = elements_by_row[row_index]
            if ids.size == 0:
                continue
            constitutive = materials.get(row.get("id")) if isinstance(row, dict) else None
            if constitutive is None:
                raise RuntimeError(
                    f"per-material constitutive groups: no prebuilt block for material id "
                    f"{row.get('id') if isinstance(row, dict) else row!r} "
                    f"(built: {sorted(materials)})."
                )
            out.append(
                ConstitutiveGroup(
                    signature=group.signature,
                    constitutive=constitutive,
                    element_ids=ids,
                    param_rows=(row,),
                    param_id=np.zeros(ids.size, dtype=np.int32),
                )
            )
    return out


def _config_of_owners(config: SimConfig, sim: Any) -> SimConfig:
    """``config`` with the cards that own elements only; ``config`` itself if all do or none is known.

    Its list positions differ from ``config.materials``, so it serves the predicates only.
    """
    owners = owner_indices(getattr(sim, "domain_manager", None))
    if owners is None or len(owners) == len(config.materials):
        return config
    cards = [card for index, card in enumerate(config.materials) if index in owners]
    return config.model_copy(update={"materials": cards})


def _require_one_bound_law(config: SimConfig, sim: Any, groups: Any, phase_field: bool) -> None:
    """Raise when a route that binds one law to every element serves cards with different laws.

    Every such route ends here, so a combination no earlier check names cannot run all elements
    with ``Sim.Constit``. ``groups`` has one entry per distinct card that owns elements. The card
    of ``Sim.Constit`` counts in any case, because its law is the one that runs; other cards
    without elements do not. ``bound_law`` says what cards may differ in.
    """
    counted = {group.param_rows[0]["id"] for group in groups}
    if not counted:
        return
    bound = getattr(sim, "Constit", None)
    built = getattr(sim, "_materials", None) or {}
    counted.update(key for key, law in built.items() if law is bound)
    cards = [card for card in config.materials if getattr(card, "id", None) in counted]
    if len(cards) < 2:
        return
    laws = [bound_law(card, phase_field=phase_field) for card in cards]
    if any(law != laws[0] for law in laws[1:]):
        raise NotImplementedError(
            f"materials {', '.join(card_label(card) for card in cards)} have different laws, but "
            "the mechanical route of this configuration evaluates one law on every element. Give "
            "them the same model and parameters (regions, orientation and, for cards that do not "
            "yield, density may differ), or use cards that have a per-material route."
        )


def _material_label(groups: Any) -> str:
    """``id (type)`` of each group's material, for error messages."""
    labels = []
    for group in groups:
        row = (getattr(group, "param_rows", ()) or ({},))[0]
        if isinstance(row, dict):
            labels.append(f"{row.get('id')!r} ({row.get('type', '?')})")
    return ", ".join(labels)


def _require_grouped_explicit_gtn(config, sim, groups) -> None:
    """Require a flat parameter row in each owned classical GTN block.

    Cards without a GTN block run undamaged beside the GTN cards: isotropic Elastic cards
    and J2 PowerLaw or Johnson–Cook cards, as on the grouped explicit rate-form route.
    """
    import math

    from ticonstit.GTN_Uni import constitutive_model

    physics, mesh = config.physics, config.mesh
    mechanics = physics.mechanics
    options, bc = config.optimization, config.boundary_conditions
    time = config.solver.time
    cards = config.materials

    def flat_card(card):
        # One flat parameter row per card; hardening, rate and nucleation history (strain law
        # through PEEQ, stress law through the running maximum SNUMX) are registered for
        # rollback with the rest of the GTN state.
        gtn = card.GTN
        plastic = card.Plastic
        elastic = card.Elastic
        return (
            card.type == "PowerLawModel"
            and getattr(elastic, "model", None) == "isotropic"
            and math.isfinite(elastic.E)
            and elastic.rho is not None
            and math.isfinite(elastic.rho)
            and plastic is not None
            and gtn is not None
            and gtn.update_flag == "implicit"
            and 0.0 < gtn.initial_void_fraction < gtn.ff < 1.0
            and 0.0 <= gtn.fc < gtn.ff
            and math.isfinite(gtn.q1)
            and gtn.q1 > 0.0
            and gtn.q1 * gtn.fc < 0.9
            and math.isfinite(gtn.q2)
            and gtn.q2 > 0.0
            and all(getattr(gtn, name) is None for name in ("shear", "gld", "eos"))
            and all(
                getattr(card, name) is None
                for name in (
                    "EOS",
                    "PF_model",
                    "Behaviour",
                    "Criterion",
                    "HyperElastic",
                    "Cohesive",
                    "orientation",
                )
            )
            and card.yield_scatter_std == card.yield_scatter_halfwidth == 0.0
        )

    def undamaged_card(card):
        plain = (
            all(
                getattr(card, name) is None
                for name in (
                    "EOS",
                    "PF_model",
                    "Behaviour",
                    "Criterion",
                    "HyperElastic",
                    "Cohesive",
                    "orientation",
                )
            )
            and card.yield_scatter_std == card.yield_scatter_halfwidth == 0.0
            and getattr(card.Elastic, "model", None) == "isotropic"
        )
        if card.type == "Elastic":
            return plain and _stateless_elastic_models([card]) == {"isotropic"}
        return plain and card.type in ("PowerLawModel", "JohnsonCook")

    from tifem.Sim_managers.allocation.field_allocator import is_grouped_hexahedral_mesh

    gtn_ids = {card.id for card in cards if card.GTN is not None}
    # HEX20 is verified with cards without a GTN law beside the GTN cards only.
    mixed_owners = len(gtn_ids) < len(cards)
    explicit = mechanics.analysis_type == "explicit_dynamic"
    # Explicit central difference or quasi-static Newton steps, in small strain or total
    # Lagrangian; the Newton steps use the default tangent of the formulation.
    stepping = (
        (
            mechanics.formulation in ("small_strain", "total_lagrangian")
            and config.solver.mechanical.type == "explicit_central_diff"
            and time.n_steps is None
        )
        if explicit
        else (
            mechanics.analysis_type == "quasi_static"
            and mechanics.formulation in ("small_strain", "total_lagrangian")
            and mechanics.tl_tangent != "consistent"
        )
    )
    supported = (
        mechanics.enabled
        and stepping
        and isinstance(time.dt, (float, int))
        and math.isfinite(time.dt)
        and time.dt > 0.0
        and not time.adaptive.enabled
        and physics.damage is not None
        and physics.damage.model == "gtn"
        and not getattr(physics.thermal, "enabled", False)
        and is_grouped_hexahedral_mesh(mesh)
        and (mesh.element_type == "hex8" or mixed_owners)
        and mesh.volumetric == "standard"
        and not has_cohesive_interface(mesh)
        and _resolve_cohesive_element(sim) is None
        and not getattr(config.output.element_dump, "enabled", False)
        and options.ti_type == "f64"
        and sim.fields.metadata.mode in ("global", "compact")
        and len(groups) == len(cards) >= 2
        and {group.param_rows[0]["id"] for group in groups} == {card.id for card in cards}
        and bool(gtn_ids)
        and all(flat_card(card) if card.id in gtn_ids else undamaged_card(card) for card in cards)
        and all(
            isinstance(group.constitutive, constitutive_model)
            and group.constitutive.GTN_Update_Flag == "Implicit"
            and group.constitutive._n_gtn_groups == group.constitutive._n_gtn_elements == 1
            for group in groups
            if group.param_rows[0]["id"] in gtn_ids
        )
        and not bc.initial_velocity
        and all(load.type == "traction" for load in bc.loads)
        and all(dbc.field == "displacement" and dbc.after_ramp == "hold" for dbc in bc.dirichlet)
    )
    if not supported:
        raise NotImplementedError(
            f"Distinct classical GTN cards ({_material_label(groups)}) require f64 "
            "small-strain or total-Lagrangian explicit central difference or quasi-static "
            "Newton steps with the default tangent, with full 3D HEX8, "
            "a positive "
            "nominal step without adaptive control, and isotropic PowerLaw GTN cards, each "
            "owning elements, with implicit (Aravas) GTN parameters. "
            "Cards without a GTN law beside them must be isotropic Elastic, PowerLaw or "
            "Johnson–Cook cards without EOS, phase field, criterion or orientation; with such "
            "cards the mesh may also be 3D HEX20. "
            "Use held displacement constraints and dead traction only, without coupled physics, "
            "stabilization, material overrides, or element dumps."
        )


def _require_grouped_generalized_gtn(config, sim, groups) -> None:
    """Check that the selected porous history is bound to every concrete owner, once each."""
    from ticonstit.bricks.generalized_gtn_behaviour import GeneralizedAnisotropicGTNBehaviour

    if (
        len(groups) < 2
        or len(groups) != len(config.materials)
        or not all(len(group.param_rows) == 1 for group in groups)
        or {group.param_rows[0]["id"] for group in groups} != {card.id for card in config.materials}
        or not all(
            isinstance(group.constitutive, GeneralizedAnisotropicGTNBehaviour) for group in groups
        )
        or sim.fields.metadata.mode != "global"
        or "generalized_gtn" not in sim.fields.compact_gp_views
        or _resolve_cohesive_element(sim) is not None
    ):
        raise NotImplementedError(
            "Grouped generalized GTN requires one bound material owner per porous card"
        )


def _multi_material_rate_form(
    config: SimConfig,
    integrator_key: str,
    integrator_cls: type,
    has_phase_field: bool,
    material_groups: Any,
    *,
    sim: Any = None,
) -> bool:
    """Select grouped rate-form kernels when distinct owners require concrete blocks."""
    if len(material_groups) <= 1 or not has_plasticity(config):
        return False
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
        MechanicalIntegrator as PlasticMechanicalIntegrator,
    )

    analysis = config.physics.mechanics.analysis_type
    explicit_limitation = None
    mixed_limitation = None
    if (
        integrator_key == "disp"
        and integrator_cls is PlasticMechanicalIntegrator
        and not has_phase_field
    ):
        elastic_cards = _mixed_elastic_cards(config, material_groups)
        if elastic_cards:
            mixed_limitation = _mixed_elastic_limitation(config, sim, elastic_cards)
        if mixed_limitation is None and analysis in ("quasi_static", "implicit_dynamic"):
            return True
        if mixed_limitation is None and analysis == "explicit_dynamic":
            from tifem.Sim_managers.allocation.field_allocator import (
                grouped_explicit_rate_form_limitation,
            )

            explicit_limitation = grouped_explicit_rate_form_limitation(
                config, getattr(sim, "domain_manager", None)
            )
            if explicit_limitation is None:
                return True
    if integrator_key == "disp" and integrator_cls is not PlasticMechanicalIntegrator:
        return False  # the registered finite-strain route groups (and checks rows) itself
    first = (getattr(material_groups[0], "param_rows", ()) or ({},))[0]
    if mixed_limitation is not None:
        reason = (
            " Elastic cards run beside plastic cards on the grouped route only, with the "
            f"clauses of the constant elastic integrator: {mixed_limitation}."
        )
    elif explicit_limitation is not None:
        reason = f" Grouped explicit dynamics is unavailable: {explicit_limitation}."
    else:
        reason = (
            " Use one material on this route, or the quasi-static, implicit-dynamic or "
            "explicit route without phase field, which build one constitutive block per material."
        )
    raise NotImplementedError(
        f"The '{integrator_key}' mechanical route ({analysis}"
        f"{', phase field' if has_phase_field else ''}) binds one constitutive block, "
        f"Sim.Constit (material {first.get('id')!r}), to every element, so the materials "
        f"{_material_label(material_groups)} would all run with material {first.get('id')!r}'s "
        f"law.{reason}"
    )


def _mixed_elastic_cards(config: SimConfig, groups: Any) -> list[Any]:
    """The Elastic cards among the active owners when other owners are not Elastic, else []."""
    active = {group.param_rows[0]["id"] for group in groups}
    cards = [card for card in config.materials if card.id in active]
    elastic = [card for card in cards if card.type == "Elastic"]
    return elastic if len(elastic) < len(cards) else []


def _mixed_elastic_limitation(config: SimConfig, sim: Any, elastic_cards: list[Any]) -> str | None:
    """Return why Elastic cards cannot run beside the rate-form plastic groups, or None.

    Each Elastic card runs the integrator of the grouped constant-elastic route, so its clauses
    apply (no damage, EOS, cohesive interface or contact), with two additions.
    Total-Lagrangian implicit dynamics is admitted: the St.-Venant–Kirchhoff residual and
    tangent are the quasi-static ones and the step adds the mass term. The thermal PDE is
    admitted: the Elastic groups conduct but produce no heat, and read the temperature only
    through a thermal eigenstrain. A thermal eigenstrain with the thermal PDE off reads the
    adiabatic Gauss-point temperature, which the plastic state carries over every element and
    which an Elastic element never heats.
    """
    for card in elastic_cards:
        if (
            _stateless_elastic_models([card]) != {"isotropic"}
            or any(
                getattr(card, name) is not None
                for name in ("EOS", "GTN", "PF_model", "Criterion", "Cohesive")
            )
            or card.yield_scatter_std
            or card.yield_scatter_halfwidth
        ):
            return (
                f"material ID {card.id} must be an isotropic constant-stiffness Elastic card "
                "without EOS, damage, criterion, interface or yield scatter"
            )
    return _grouped_elastic_limitation(
        config,
        sim,
        formulations=("small_strain", "total_lagrangian"),
        analyses=_CONSTANT_ELASTIC_ANALYSES,
        thermal_pde=True,
    )


def _refuse_cohesive_with_several_bulk_cards(config: SimConfig, sim: Any) -> None:
    """Raise when a cohesive block runs beside more than one active bulk card.

    Only the single-integrator route assembles the cohesive terms, and it binds one bulk law;
    the grouped routes refuse a cohesive element. Several bulk cards with a cohesive block
    therefore have no route that computes both. An interface of pre-cracked faces only
    (``mesh.precrack_block`` without ``mesh.cohesive_block``) counts like any other.

    The active cards are the distinct material indices of the bulk elements
    (``domain_manager.mat_id_orig``). The parameter rows of the constitutive groups cannot be
    used: cards with equal parameters share one row. Without a domain manager every bulk
    card counts.
    """
    blocks = cohesive_block_names(getattr(config, "mesh", None))
    if not blocks:
        return
    key, block = blocks[0]
    cards = list(getattr(config, "materials", ()) or ())
    mat_index = getattr(getattr(sim, "domain_manager", None), "mat_id_orig", None)
    if mat_index is not None:
        active = {int(i) for i in np.unique(np.asarray(mat_index).reshape(-1))}
        cards = [card for index, card in enumerate(cards) if index in active]
    bulk = [card for card in cards if getattr(card, "Cohesive", None) is None]
    if len(bulk) > 1:
        names = ", ".join(f"id {card.id} ({card.type})" for card in bulk)
        raise NotImplementedError(
            f"mesh.{key}={block!r} runs with one bulk material card only; got "
            f"{len(bulk)}: {names}. Merge them into one card (per-element orientations "
            "can still differ)."
        )


def _stateless_elastic_models(cards) -> set[str]:
    """Return the constant elastic interfaces when every card uses one.

    See lesson L20261111-m1c9.
    """
    if all(
        getattr(card, "type", None) == "Elastic"
        and getattr(card.Elastic, "model", None) in ("isotropic", "anisotropic")
        and card.Plastic is None
        and card.HyperElastic is None
        and card.Behaviour is None
        for card in cards
    ):
        return {card.Elastic.model for card in cards}
    return set()


def _requires_grouped_hyperelastic(config, sim, integrator_key, groups) -> bool:
    """Refuse distinct stateless laws unless every active card can use the owned PK2 route."""
    if len(groups) <= 1 or not config.physics.mechanics.enabled:
        return False
    active_ids = {group.param_rows[0]["id"] for group in groups}
    cards = [card for card in config.materials if card.id in active_ids]
    laws = [card.HyperElastic for card in cards]
    models = {getattr(law, "model", None) for law in laws}
    checked_models = {"neo_hookean", "stvenant_kirchhoff"}
    if not models.intersection(checked_models | {"hgo"}) or all(law == laws[0] for law in laws):
        return False
    if integrator_key != "disp":
        limitation = f"the '{integrator_key}' route binds one constitutive block"
    elif not models <= checked_models or any(
        card.type != "HyperElastic" or card.Elastic is not None or card.Behaviour is not None
        for card in cards
    ):
        limitation = (
            "every card must be a Neo-Hookean or St.-Venant–Kirchhoff HyperElastic card; "
            "the checked route has no HGO or history law and no mixed Elastic cards"
        )
    elif any(card.orientation is not None for card in cards):
        limitation = "the checked route evaluates each law in the global frame, without orientation"
    else:
        limitation = _grouped_elastic_limitation(
            config,
            sim,
            formulations=("total_lagrangian",),
            analyses=_STATELESS_TL_ANALYSES,
            checked_mesh_only=True,
        )
    if limitation is None and any(
        not _constit_has_finite_strain_eval_pk2(group.constitutive) for group in groups
    ):
        limitation = "a bound law has no stateless eval_pk2"
    if limitation is not None:
        raise NotImplementedError(
            f"Distinct hyperelastic laws ({_material_label(groups)}) have no per-material "
            f"route here: {limitation}."
        )
    return True


def _supports_grouped_explicit_spall(config, sim, groups) -> bool:
    """Check the forward Euler spall route for two concrete material owners."""
    import math

    from ticonstit.EVP_Uni import constitutive_model

    physics, mesh = config.physics, config.mesh
    mechanics, damage = physics.mechanics, physics.damage
    time, cards = config.solver.time, config.materials
    options, bc = config.optimization, config.boundary_conditions
    if len(cards) != 2 or len(groups) != 2:
        return False
    first, second = cards
    partial = uses_partial_explicit_spall(physics)
    erosion = getattr(damage, "erosion", None)
    erosion_on = getattr(erosion, "enabled", False)
    phase_entries = [dbc for dbc in bc.dirichlet if dbc.field == "phase_field"]
    if phase_entries and (partial or erosion_on):
        # The forward-Euler sweep pins held phase values after every sweep; that is verified
        # with two spall owners on one support. A support that ends at an unspalled owner and
        # an eroding mesh are not; refuse instead of falling through to the one-law route.
        raise NotImplementedError(
            "phase_field Dirichlet conditions on the grouped explicit spall route are verified "
            "with two spall owners, without erosion; this run has "
            + ("an owner without a spall phase field" if partial else "damage.erosion enabled")
        )
    spall_by_id = {card.id: card.PF_model is not None for card in cards}
    if partial and sum(spall_by_id.values()) != 1:
        return False
    first_elastic = first.Elastic
    first_eos = first.EOS
    eos_mode = first_eos is not None or second.EOS is not None
    if partial and (erosion_on or eos_mode):
        return False
    walls = tuple(dbc for dbc in bc.dirichlet if dbc.after_ramp == "contact")
    if erosion_on and len(walls) == 1:
        wall = walls[0]
        normal = wall.components[0]
        supported_bcs = all(
            dbc is wall
            or (
                dbc.field == "displacement"
                and dbc.after_ramp == "hold"
                and normal not in (dbc.components or ("x", "y", "z"))
            )
            for dbc in bc.dirichlet
        )
    else:
        # Held phase values are pinned by the forward-Euler sweep (PrescribedPhase).
        supported_bcs = not bc.initial_velocity and all(
            dbc.field in ("displacement", "phase_field") and dbc.after_ramp == "hold"
            for dbc in bc.dirichlet
        )

    def compatible_eos(card):
        eos = card.EOS
        return (
            first_eos is not None
            and eos is not None
            and eos.energy == "full"
            and 0.0 < eos.C0 < math.inf
            and all(math.isfinite(value) for value in (eos.S1, eos.gamma0, eos.a))
            and card.Physical == first.Physical
            and card.Plastic == first.Plastic
            and card.PF_model == first.PF_model
            and eos.C0 == first_eos.C0
            and eos.rho0 == first_eos.rho0
        )

    def compatible_card(card):
        plastic, elastic, physical = card.Plastic, card.Elastic, card.Physical
        pf = card.PF_model
        params = getattr(pf, "params", None)
        drive = getattr(params, "drive", None)
        return (
            card.type == "JohnsonCook"
            and elastic is not None
            and first_elastic is not None
            and elastic.model == "isotropic"
            and elastic.E == first_elastic.E
            and elastic.nu == first_elastic.nu
            and math.isfinite(elastic.E)
            and physical is not None
            and physical.rho is not None
            and 0.0 < physical.rho < math.inf
            and physical.cp is not None
            and 0.0 < physical.cp < math.inf
            and physical.taylor_quinney is not None
            and 0.0 <= physical.taylor_quinney <= 1.0
            and plastic is not None
            and 0.0 < plastic.A < math.inf
            # The EOS composition is verified with constant strength only.
            and (not eos_mode or (plastic.B == plastic.C == 0.0 and plastic.n == plastic.m == 1.0))
            and (not eos_mode or plastic.T_ref == ROOM_TEMPERATURE_K)
            and (
                not eos_mode
                or (plastic.T_melt is not None and ROOM_TEMPERATURE_K < plastic.T_melt < math.inf)
            )
            and all(
                getattr(card, name) is None
                for name in (
                    "GTN",
                    "Behaviour",
                    "Criterion",
                    "HyperElastic",
                    "Cohesive",
                    "Thermal",
                    "orientation",
                )
            )
            and card.yield_scatter_std == card.yield_scatter_halfwidth == 0.0
            and (
                (partial and pf is None)
                or (
                    getattr(pf, "pf_type", None) == "spall"
                    and pf.deviatoric_spall_closure == "none"
                    and getattr(params, "model", None) == "zhang_spall_pfczm"
                    and params.volumetric_tangent == ("eos" if eos_mode else "elastic_bulk")
                    and 0.0 < params.Gf < math.inf
                    and 0.0 < params.ft < math.inf
                    and 0.0 < params.b < math.inf
                    and 0.0 <= params.kappa < 1.0
                    and getattr(drive, "elastic", None) is True
                    and drive.plastic is False
                    and drive.eos_energy == ("full" if eos_mode else None)
                )
            )
            and (compatible_eos(card) if eos_mode else card.EOS is None)
        )

    supported = (
        mechanics.enabled
        and mechanics.analysis_type == "explicit_dynamic"
        and mechanics.formulation == "total_lagrangian"
        and config.solver.mechanical.type == "explicit_central_diff"
        and time.integrator.type == "central_difference"
        and isinstance(time.dt, (float, int))
        and 0.0 < time.dt < math.inf
        and time.n_steps is None
        and not time.adaptive.enabled
        and damage is not None
        and damage.enabled
        and (damage.model == "phase_field" or partial)
        and damage.pf_type == "spall"
        and damage.solver_approach == "explicit"
        and damage.pf_viscosity is not None
        and 0.0 < damage.pf_viscosity < math.inf
        and damage.initial_damage is None
        and (not erosion_on or (not eos_mode and erosion.min_cfl_ratio is None and not bc.loads))
        and not getattr(physics.thermal, "enabled", False)
        and mesh.element_type == "hex8"
        and mesh.dim == 3
        and mesh.integration == "full"
        and mesh.volumetric == "standard"
        and mesh.hourglass_control == "none"
        and not has_cohesive_interface(mesh)
        and _resolve_cohesive_element(sim) is None
        and not getattr(config.output.element_dump, "enabled", False)
        and options.ti_type == "f64"
        and options.field_allocation == "global"
        and sim.fields.metadata.mode == "global"
        and {group.param_rows[0]["id"] for group in groups} == {card.id for card in cards}
        and all(compatible_card(card) for card in cards)
        and (not eos_mode or first_eos != second.EOS)
        and all(
            isinstance(law := group.constitutive, constitutive_model)
            and law.Stress_Update_Flag == "Closest_Point_Projection"
            and law.has_spall == spall_by_id[group.param_rows[0]["id"]]
            and not law.has_asb
            and law.has_eos == eos_mode
            for group in groups
        )
        and all(load.type == "traction" for load in bc.loads)
        and supported_bcs
    )
    return supported


def _build_grouped_explicit_spall(sim, config, groups) -> dict:
    """Bind one concrete mechanical and phase law to each disjoint owner map."""
    import math

    import taichi as ti

    from tifem.FE_integrators._erosion import ErosionState, GroupedErosion
    from tifem.FE_integrators.FE_integrator_Disp_VPF import MechanicalVPFIntegrator
    from tifem.FE_integrators.FE_integrator_Vpf import ViscoplasticPFIntegrator
    from tifem.fe_operators.adapters import OwnedForwardEulerPhaseOperator
    from tifem.Sim_managers.factories.domain_binding import bind_group_execution
    from tifem.Sim_managers.strategies.explicit_dynamic import _damage_reaction_rho
    from tifem.Sim_managers.strategies.explicit_forward_euler_pff import crack_energy_scale

    ids = tuple(np.asarray(group.element_ids, dtype=np.int32) for group in groups)

    bindings = sim.domain_bindings
    executions = bind_group_execution(groups, ids, bindings, config.materials, sim.NELM)
    default_viscosity = config.physics.damage.pf_viscosity
    viscosity_by_id = {
        card.id: (
            default_viscosity
            if card.PF_model.explicit_time_viscosity is None
            else card.PF_model.explicit_time_viscosity
        )
        for card in config.materials
        if card.PF_model is not None
    }
    phase_owners = tuple(
        (law.PF_Spall, viscosity_by_id[group.param_rows[0]["id"]])
        for group, (law, _) in zip(groups, executions, strict=True)
        if law.has_spall
    )
    scales = tuple(crack_energy_scale(law) for law, _ in phase_owners)
    erosion = config.physics.damage.erosion
    if erosion.enabled and len(set(scales)) != 1:
        raise NotImplementedError(
            "Grouped explicit Zhang spall erosion requires identical Gf/(pi b) across owners"
        )
    capacities = tuple(
        viscosity * scale for (_, viscosity), scale in zip(phase_owners, scales, strict=True)
    )
    if not all(0.0 < capacity < math.inf for capacity in capacities):
        raise ValueError("Grouped explicit Zhang spall requires finite positive owner capacities")
    diffusion_pairs = tuple((viscosity, law.Params.ell) for law, viscosity in phase_owners)
    if all(viscosity == default_viscosity for viscosity, _ in diffusion_pairs):
        diffusion_viscosity = default_viscosity
        diffusion_length = max(length for _, length in diffusion_pairs)
    else:
        rates = tuple(length * length / viscosity for viscosity, length in diffusion_pairs)
        if not all(0.0 < rate < math.inf for rate in rates):
            raise ValueError(
                "Grouped explicit Zhang spall requires finite positive owner diffusion rates"
            )
        diffusion_viscosity, diffusion_length = max(
            zip(rates, diffusion_pairs, strict=True), key=lambda item: (item[0], item[1][1])
        )[1]
    reaction_scale = _damage_reaction_rho(sim.nverts) / min(capacities)
    if not 0.0 < reaction_scale < math.inf:
        raise ValueError("Grouped explicit Zhang spall reaction scale must be finite and positive")

    supported_nodes = None
    if len(phase_owners) != len(executions):
        supported_nodes = np.zeros(sim.Mass_phi.shape[0], dtype=bool)
        connectivity = sim.ICON.to_numpy()
        for law, original in executions:
            if law.has_spall:
                supported_nodes[connectivity[original].ravel()] = True

    reaction_max = ti.field(ti.f64, shape=1)
    phase_failure = ti.field(ti.i32, shape=())
    erosion_state = (
        ErosionState(sim.NELM, sim.nverts * sim.dim, sim.default_fp, grouped=True)
        if erosion.enabled
        else None
    )
    mechanical, phase = [], []
    for law, original in executions:
        mech = MechanicalVPFIntegrator(sim)
        mech._formulation = "total_lagrangian"
        if law.has_spall:
            pf = ViscoplasticPFIntegrator(sim, constitutive=law, element_ids=original)
            pf._drive_shear = False
            pf._uses_history = False
            pf.enable_reaction_max(
                shared=reaction_max, trial_failure=phase_failure, scale=reaction_scale
            )
            pf._volume_seam = mech
            owned_ids = pf._owned_ids
            phase.append(pf)
        else:
            owned_ids = ti.field(ti.i32, shape=len(original))
            owned_ids.from_numpy(np.ascontiguousarray(original, dtype=np.int32))
        mech.set_constitutive_group(law, owned_ids)
        if erosion_state is not None and law.has_spall:
            _configure_erosion(erosion, mech, [pf], False, shared_state=erosion_state)
        mechanical.append(_GroupMechanicalSubOperator(sim, mech))

    aggregate = GroupedMechanicalOperator(mechanical, sim)
    aggregate.explicit_failure_label = "VPF trial failed"
    if erosion_state is not None:
        aggregate.erosion = GroupedErosion((sub.integrator for sub in mechanical), erosion_state)
    if all(law.has_eos for law, _ in executions):
        aggregate.explicit_history_names = ("E_int_eos", "psi_vol_eos_full")
    aggregate.bind_explicit_failure_flags(tuple(group.param_rows[0]["id"] for group in groups))
    return {
        "mechanical": aggregate,
        "phase_field": OwnedForwardEulerPhaseOperator(
            sim,
            tuple(phase),
            length_scale=diffusion_length,
            diffusion_viscosity=diffusion_viscosity,
            capacities=capacities,
            reaction_scale=reaction_scale,
            trial_failure=phase_failure,
            supported_nodes=supported_nodes,
        ),
    }


def _requires_grouped_phase_field(config, sim, integrator_key, groups) -> bool:
    """Refuse distinct elastic-PF cards unless the shared spall history route can bind each owner."""
    damage = config.physics.damage
    if (
        len(groups) <= 1
        or damage is None
        or not damage.enabled
        or damage.model != "phase_field"
        or _has_plasticity(config)
    ):
        return False
    active_ids = {group.param_rows[0]["id"] for group in groups}
    cards = [card for card in config.materials if card.id in active_ids]
    laws = [
        (
            getattr(card.Elastic, "model", None),
            getattr(card.Elastic, "E", None),
            getattr(card.Elastic, "nu", None),
            card.PF_model,
        )
        for card in cards
    ]
    if all(law == laws[0] for law in laws) and all(law[0] == "isotropic" for law in laws):
        return False
    solver = config.solver.damage
    if (
        integrator_key != "disp_pf"
        or damage.pf_type != "spall"
        or damage.solver_approach != "history"
        or damage.initial_damage is not None
        or solver is None
        or solver.type != "staggered_iteration"
        or solver.phi_solver.type != "cg"
        or solver.phi_solver.preconditioner not in {"none", "diagonal"}
        or (
            solver.phi_solver.preconditioner == "diagonal"
            and solver.phi_solver.reduction_mode != "kahan"
        )
        or solver.on_stagger_failure != "raise"
        or not _supports_grouped_phase_field_mechanics(config, sim)
        or any(not is_plain_spall_at2(card) for card in cards)
    ):
        raise NotImplementedError(
            f"Distinct elastic phase-field laws ({_material_label(groups)}): cards that own "
            "elements differ in materials[].Elastic or materials[].PF_model (pf_type, "
            "mechanical_degradation and params included). Such cards run only on the "
            "grouped spall history route: isotropic Elastic cards with canonical spall AT2 and "
            "elastic drive on every element, global f64 small-strain quasi-static full HEX8, "
            "Newton–Krylov or Newton–Raphson mechanics with identity, diagonal, block-Jacobi "
            "or hp_multigrid preconditioning, held displacement and phase_field Dirichlet "
            "conditions, staggered history with unpreconditioned CG or Kahan diagonal "
            "PCG for the phase field, and strict stagger convergence."
        )
    if not config.solver.time.cutback.enabled:
        # A failed stagger, Newton or phase solve returns a non-converged step after the
        # history has been raised; only the cutback snapshot restores that state.
        raise NotImplementedError(
            f"Distinct elastic phase-field laws ({_material_label(groups)}) on the grouped "
            "spall history route need solver.time.cutback.enabled=true: the route rolls back "
            "a failed step only through the cutback snapshot, and without it the run would "
            "continue from a failed step with the history already raised."
        )
    return True


def _supports_grouped_phase_field_mechanics(config: SimConfig, sim: Any) -> bool:
    """Check the mechanics options of the grouped elastic phase-field history route."""
    if _grouped_elastic_limitation(
        config, sim, formulations=("small_strain",), analyses=("quasi_static",), phase_field=True
    ):
        return False
    mesh = config.mesh
    mode = getattr(getattr(getattr(sim, "fields", None), "metadata", None), "mode", None)
    bc = config.boundary_conditions
    return (
        mode == "global"
        and config.optimization.ti_type == "f64"
        # Block-Jacobi and smoothed-aggregation AMG read the shared Sim.Ktangent, which every
        # group fills for its own elements; additive Schwarz has no grouped build hook.
        and config.solver.mechanical.preconditioner
        in ("none", "diagonal", "block_jacobi", "hp_multigrid")
        and mesh.element_type == "hex8"
        and mesh.integration == "full"
        and all(load.type in ("traction", "body_force") for load in bc.loads)
        # Held phase values are applied by the phase solve (PrescribedPhase).
        and all(
            dbc.field in ("displacement", "phase_field") and dbc.after_ramp == "hold"
            for dbc in bc.dirichlet
        )
        and all(
            card.orientation is None
            and all(getattr(card, name) is None for name in ("GTN", "Cohesive", "Criterion"))
            for card in config.materials
        )
    )


def _build_grouped_phase_field(sim, config, groups) -> dict:
    from tifem.FE_integrators.FE_integrator_Disp_PF_Elastic import MechanicalPFIntegrator
    from tifem.Sim_managers.factories.domain_binding import bind_group_execution

    ids = tuple(np.asarray(group.element_ids, dtype=np.int32) for group in groups)
    bindings = sim.domain_bindings
    executions = bind_group_execution(groups, ids, bindings, config.materials, sim.NELM)
    support = getattr(sim.fields, "phase_support", None)
    mechanical = []
    phase = []
    for law, original in executions:
        if support is not None and not np.any(support.gp_mask[original, 0]):
            from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
                MechanicalIntegrator as ElasticIntegrator,
            )

            integrator = ElasticIntegrator(sim)
            integrator.set_constitutive_group(law, original)
        else:
            if support is not None and not np.all(support.gp_mask[original, 0]):
                raise ValueError("A material execution group mixes active and inactive phase rows")
            integrator = MechanicalPFIntegrator(
                sim,
                constitutive=law,
                element_ids=original,
                phase_support=support,
            )
            phase.append(integrator)
        mechanical.append(_GroupMechanicalSubOperator(sim, integrator))
    return {
        "mechanical": GroupedMechanicalOperator(mechanical, sim),
        "phase_field": PhaseFieldOperatorPartial(
            sim,
            phase[0],
            owned_integrators=tuple(phase),
            ndof=None if support is None else support.dofs.ndof,
        ),
    }


def _grouped_elastic_limitation(
    config: SimConfig,
    sim: Any,
    *,
    formulations: tuple[str, ...],
    analyses: tuple[str, ...],
    oriented: bool = False,
    phase_field: bool = False,
    checked_mesh_only: bool = False,
    thermal_pde: bool = False,
) -> str | None:
    """Return why stateless elastic groups cannot run ``config``, or None when they can.

    The grouped operator only sums each group's force, K·v, diagonal and mass into shared
    nodal fields, so the Krylov method, preconditioner, load predictor, cutback and the
    values of the cards do not enter here (the schema admits Newton solvers only).
    ``checked_mesh_only`` keeps a route to f64 full-integration HEX8 with held constraints,
    the only setting its oracle covers. Compact storage is refused by the route selector,
    hourglass control, element dumps and Dirichlet entries no solver of the run applies by
    the schema. ``thermal_pde`` admits the thermal PDE without a thermal eigenstrain, for
    elastic groups that run beside heat-producing groups.

    One-point HEX8 is admitted. Hourglass control binds one elastic law, so the schema allows
    it for one material only and warns that with several cards the element's zero-energy modes
    are not resisted; a motion that does not excite them is computed exactly.
    """
    physics = config.physics
    mechanics = physics.mechanics
    domain_manager = getattr(sim, "domain_manager", None)
    if not getattr(domain_manager, "_validated", False) or not getattr(sim, "domain_bindings", ()):
        return "the material domains are not bound to elements"
    if len(domain_manager.conn_per_type) != 1:
        return "one constitutive block per material binds one element type"
    if mechanics.analysis_type not in analyses:
        return f"the route runs {' or '.join(analyses)} analyses only"
    if mechanics.formulation not in formulations:
        return f"the route runs the {' or '.join(formulations)} formulation only"
    if checked_mesh_only:
        if config.optimization.ti_type != "f64":
            return "the route is checked in f64 only"
        if config.mesh.element_type != "hex8" or config.mesh.integration != "full":
            return "the route is checked on full-integration HEX8 only"
        if any(dbc.after_ramp != "hold" for dbc in config.boundary_conditions.dirichlet):
            return "released constraints are not checked on this route"
    release_refusal = hp_multigrid_release_refusal(config)
    if release_refusal is not None:
        return release_refusal
    if oriented and (not hasattr(sim, "R_palette") or not hasattr(sim, "orient_id")):
        return "the orientation palette is not allocated"
    if has_cohesive_interface(config.mesh):
        return "the grouped operator does not assemble cohesive interface forces"
    if (
        not thermal_pde
        and getattr(physics.thermal, "enabled", False)
        and "thermal" not in mechanics.eigenstrains
    ):
        return "the elastic integrators read the temperature only through a thermal eigenstrain"
    if getattr(physics.damage, "enabled", False) and not phase_field:
        return "damage needs the phase-field or GTN integrators"
    if any(card.EOS is not None for card in config.materials):
        return "the elastic integrators have no EOS pressure"
    if mechanics.analysis_type == "explicit_dynamic" and any(
        dbc.after_ramp == "contact" for dbc in config.boundary_conditions.dirichlet
    ):
        return "rigid-wall contact is not wired for per-material elastic blocks"
    return None


def _build_mesh_selected_mechanical(
    sim: Any, *, elastic_ids: set[int]
) -> GroupedMechanicalOperator:
    """Assemble each validated type-local owner into the shared nodal fields.

    The integrator follows each owner's card: an Elastic card runs the elastic integrator,
    every other card the rate-form plastic one, whose failure flag the operator observes.
    """
    from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
        MechanicalIntegrator as ElasticIntegrator,
    )
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
        MechanicalIntegrator as PlasticIntegrator,
    )

    owners = {}
    for binding in sim.domain_bindings:
        owners.setdefault((binding.element_type, binding.material_id), []).append(binding)

    sub_ops = []
    material_flags = {}
    for (element_type, owner), bindings in owners.items():
        ids = np.concatenate([binding.elements.per_type for binding in bindings])
        block = sim.element_blocks[element_type]
        constitutive = bindings[0].constitutive
        if owner not in elastic_ids:
            integrator = PlasticIntegrator(block, allocate_tl_scratch=False)
            material_flags[owner] = constitutive.simulation_failed_flag
        else:
            integrator = ElasticIntegrator(block)
        integrator.set_constitutive_group(constitutive, ids)
        sub_ops.append(_GroupMechanicalSubOperator(sim, integrator))
    return GroupedMechanicalOperator(
        sub_ops, sim=sim, material_flags=dict(sorted(material_flags.items()))
    )


def _grouped_reads_tl_scratch(
    config: SimConfig | None,
    formulation: str,
    *,
    finite_strain_state: bool,
    tl_tangent_consistent: bool,
) -> bool:
    """Whether plastic-family groups read the shared TL tangent scratch (C_mat and S_pk2).

    Two passes read it, both total Lagrangian: the corotational store and contraction of a
    tangent assembly, and the registered finite-strain route, whose force pass also contracts
    the cached PK2. The consistent tangent assembles from its own dP/dF scratch instead, and
    explicit dynamics never assembles a tangent, so neither needs it; small strain never does.
    The quadrature-point tangent keeps its own point values.
    Without a ``SimConfig`` the analysis is unknown and the scratch is kept.
    """
    if formulation != "total_lagrangian":
        return False
    if finite_strain_state:
        return True
    if tl_tangent_consistent or uses_quadrature_tangent(config):
        return False
    return _assembles_tangent(config)


def _assembles_tangent(config: Any) -> bool:
    """False for explicit dynamics, which never assembles an element tangent.

    True when ``config`` carries no analysis type.
    """
    analysis = getattr(
        getattr(getattr(config, "physics", None), "mechanics", None), "analysis_type", None
    )
    return analysis != "explicit_dynamic"


class GroupedKind(Enum):
    """Integrator family bound to every group by ``build_grouped_mechanical_operator``."""

    RATE_FORM = "rate_form"
    FINITE_STRAIN_STATE = "finite_strain_state"
    CONSTANT_ELASTIC = "constant_elastic"
    ORIENTED_ELASTIC = "oriented_elastic"
    STATELESS_HYPERELASTIC = "stateless_hyperelastic"
    CLASSICAL_GTN = "classical_gtn"
    GENERALIZED_GTN = "generalized_gtn"


_ELASTIC_KINDS = frozenset(
    {GroupedKind.CONSTANT_ELASTIC, GroupedKind.ORIENTED_ELASTIC, GroupedKind.STATELESS_HYPERELASTIC}
)


#: Grouped integrator families that bind one eigenstrain coupling per material card.
_EIGENSTRAIN_GROUPED_KINDS = frozenset(
    {
        GroupedKind.CONSTANT_ELASTIC,
        GroupedKind.ORIENTED_ELASTIC,
        GroupedKind.STATELESS_HYPERELASTIC,
        GroupedKind.RATE_FORM,
    }
)


def _grouped_eigenstrain_cards(
    config: SimConfig | None, kind: GroupedKind, groups: Any, n_execution_groups: int
) -> list[list[Any]] | None:
    """The owner cards of each group when ``config`` lists eigenstrains, else None.

    Raises when the eigenstrains cannot be bound per group: an integrator family that does not
    apply them, or execution groups that do not map one to one onto the material groups.
    """
    if config is None or not config.physics.mechanics.eigenstrains:
        return None
    eigenstrains = list(config.physics.mechanics.eigenstrains)
    if kind not in _EIGENSTRAIN_GROUPED_KINDS:
        raise NotImplementedError(
            f"physics.mechanics.eigenstrains={eigenstrains} is not wired for the grouped "
            f"{kind.value} integrators."
        )
    groups = tuple(groups)
    if len(groups) != n_execution_groups:
        raise RuntimeError(
            "grouped eigenstrain binding needs one execution group per material group "
            f"({len(groups)} material groups, {n_execution_groups} execution groups)."
        )
    return [_route_cards(config, (group,)) for group in groups]


def build_grouped_mechanical_operator(
    sim: Any,
    groups: Any,
    *,
    kind: GroupedKind = GroupedKind.RATE_FORM,
    formulation: str = "small_strain",
    geometric_stiffness: bool = False,
    finite_strain_temperature: float | None = None,
    defer_finite_strain_failure: bool = False,
    tl_tangent_symmetric: bool = True,
    route_config: SimConfig | None = None,
    tl_tangent_consistent: bool = False,
    group_kinds: tuple[GroupedKind, ...] | None = None,
    guard_elastic_tl_kinematics: bool = False,
) -> GroupedMechanicalOperator:
    """Build one bound mechanical integrator of family ``kind`` per constitutive group.

    ``formulation`` / ``geometric_stiffness`` / ``tl_tangent_symmetric`` are threaded pre-JIT.
    ``route_config`` is the configuration the operator factory routed (its eigenstrains are
    bound per group); without it ``sim.config`` is read when it is a ``SimConfig``.
    ``tl_tangent_consistent`` (rate-form kind only) arms the consistent TL tangent on every
    group; a group whose law lacks the stress-update Jacobians is refused before any scratch
    is allocated.
    The finite-strain-state kind arms each group's finite-strain TL route after its block is
    bound, at ``finite_strain_temperature`` (K; None = integrator default). Deferred failure
    requires the owning strategy to reset and observe the material flags. Non-PF path only.
    ``group_kinds`` (rate-form and classical GTN kinds) chooses the family of each group
    instead: a constant-elastic group runs the elastic integrator of the constant-elastic kind
    and takes no part in the consistent tangent or the TL scratch; under the classical GTN
    kind a rate-form group runs the plastic integrator beside the GTN groups. ``guard_elastic_tl_kinematics`` gives
    each such group under total Lagrangian its own flag for a nonpositive Jacobian or a
    nonfinite response (``enable_tl_jacobian_guard``), which an explicit trial reads with the
    material flags.
    """
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
        FiniteStrainMechanicalIntegrator,
    )
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
        MechanicalIntegrator as PlasticMechanicalIntegrator,
    )
    from tifem.Sim_managers.allocation.execution_storage import ExecutionStorageRegistry

    if formulation in _UNIMPLEMENTED_FORMULATIONS:
        raise NotImplementedError(
            f"build_grouped_mechanical_operator: formulation '{formulation}' is not "
            "implemented by tifem (no Updated Lagrangian element class exists). The "
            'grouped mechanical kernels gate on `_formulation == "total_lagrangian"` '
            "with an unguarded else, so this would silently assemble the "
            "SMALL-STRAIN force and tangent. Use 'total_lagrangian' or "
            "'small_strain'."
        )

    kind = GroupedKind(kind)
    finite_strain_state = kind is GroupedKind.FINITE_STRAIN_STATE
    constant_elastic = kind is GroupedKind.CONSTANT_ELASTIC
    oriented_elastic = kind is GroupedKind.ORIENTED_ELASTIC
    checked_stateless_tl = kind is GroupedKind.STATELESS_HYPERELASTIC
    explicit_gtn = {
        GroupedKind.CLASSICAL_GTN: "classical",
        GroupedKind.GENERALIZED_GTN: "generalized",
    }.get(kind)
    if constant_elastic and formulation not in ("small_strain", "total_lagrangian"):
        raise ValueError("Constant elastic material groups require small-strain or TL mechanics")
    if oriented_elastic and formulation != "total_lagrangian":
        raise ValueError(
            "Oriented elastic material groups require stateless total-Lagrangian mechanics"
        )
    if checked_stateless_tl and formulation != "total_lagrangian":
        raise ValueError("Checked stateless groups require total-Lagrangian PK2 mechanics")
    if explicit_gtn == "generalized" and formulation != "total_lagrangian":
        raise ValueError("Grouped generalized GTN requires total-Lagrangian porous mechanics")
    if explicit_gtn == "classical" and formulation not in ("small_strain", "total_lagrangian"):
        raise ValueError("Grouped explicit GTN requires small-strain or total-Lagrangian mechanics")
    # the finite-strain route needs the subclass owning the per-GP behaviour store pass
    if finite_strain_state:
        integrator_cls = FiniteStrainMechanicalIntegrator
    elif explicit_gtn == "generalized":
        from tifem.FE_integrators.FE_integrator_Disp_Generalized_GTN import (
            GroupedExplicitGeneralizedGTNIntegrator,
        )

        integrator_cls = GroupedExplicitGeneralizedGTNIntegrator
    elif explicit_gtn == "classical":
        from tifem.FE_integrators.FE_integrator_Disp_GTN import (
            GroupedExplicitGTNIntegrator,
            GroupedImplicitGTNIntegrator,
        )

        # Explicit steps advance history, deletion and force in three passes; a Newton step
        # evaluates the fused residual from the committed state instead.
        gtn_analysis = getattr(
            getattr(getattr(route_config, "physics", None), "mechanics", None),
            "analysis_type",
            "explicit_dynamic",
        )
        integrator_cls = (
            GroupedExplicitGTNIntegrator
            if gtn_analysis == "explicit_dynamic"
            else GroupedImplicitGTNIntegrator
        )
    else:
        integrator_cls = PlasticMechanicalIntegrator
    groups = tuple(groups)
    if not groups:
        raise ValueError("GroupedMechanicalOperator requires at least one group operator")
    if group_kinds is None:
        kinds = (kind,) * len(groups)
    else:
        kinds = tuple(GroupedKind(group_kind) for group_kind in group_kinds)
        if len(kinds) != len(groups):
            raise ValueError("group_kinds needs one integrator family per group")
        allowed = {GroupedKind.RATE_FORM, GroupedKind.CONSTANT_ELASTIC}
        if kind is GroupedKind.CLASSICAL_GTN and GroupedKind.CLASSICAL_GTN in kinds:
            allowed.add(GroupedKind.CLASSICAL_GTN)
        elif kind is not GroupedKind.RATE_FORM:
            allowed = set()
        if not set(kinds) <= allowed:
            raise ValueError(
                "Per-group families mix rate-form plastic and constant elastic groups, and "
                "classical GTN groups when the operator kind is classical GTN"
            )
    elastic = all(group_kind in _ELASTIC_KINDS for group_kind in kinds)
    if defer_finite_strain_failure and not finite_strain_state:
        raise ValueError("Deferred failure requires registered finite-strain state")
    for group in groups:
        # Kernels bind one block per group and do not gather ``constit_param_id``: a group
        # with several parameter rows would silently use the first row everywhere, so it is
        # refused. Each block reads its own card's row from its own fields.
        param_rows = getattr(group, "param_rows", ())
        if len(param_rows) > 1:
            row_ids = [r.get("id") for r in param_rows if isinstance(r, dict)]
            raise NotImplementedError(
                "build_grouped_mechanical_operator: constitutive group "
                f"(signature={getattr(group, 'signature', None)}) carries "
                f"{len(param_rows)} distinct parameter rows (material ids "
                f"{row_ids}), but the grouped mechanical kernels bind only ONE "
                "concrete block per group and do NOT yet gather per-element "
                "constitutive parameters (constit_param_id). Multi-row per-element "
                "constitutive parameter selection is not consumed by the kernels "
                "yet. Configure one parameter row per constitutive group."
            )
    group_ids = []
    for group in groups:
        ids = np.asarray(group.element_ids).reshape(-1)
        if not ids.size or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= sim.NELM:
            raise ValueError("Each constitutive group needs nonempty, valid original element IDs")
        group_ids.append(np.ascontiguousarray(ids, dtype=np.int32))

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.domain_binding import bind_group_execution

    bindings = getattr(sim, "domain_bindings", None)
    config = getattr(sim, "config", None)
    if bindings is not None and isinstance(config, SimConfig):
        execution_groups = bind_group_execution(
            groups, group_ids, bindings, config.materials, sim.NELM
        )
    else:
        visits = np.bincount(np.concatenate(group_ids), minlength=sim.NELM)
        if np.any(visits > 1):
            raise ValueError("Grouped mechanical scratch requires disjoint original element IDs")
        # No group writes the tangent rows of an element left out: they keep an earlier assembly.
        if not np.all(visits):
            raise ValueError("Grouped execution does not cover every original element")
        execution_groups = tuple(
            (group.constitutive, ids) for group, ids in zip(groups, group_ids, strict=True)
        )

    # Every group uses the original element order. The composite serializes
    # assembly, and each store and contraction touches only its own rows.
    # see lesson L20261111-v41c
    pk1_tangent = None
    if tl_tangent_consistent:
        from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
            consistent_tl_tangent_law_refusal,
        )

        if kind is not GroupedKind.RATE_FORM:
            raise NotImplementedError(
                f"tl_tangent='consistent' is not available for '{kind.value}' material groups"
            )
        for index, (constitutive, ids) in enumerate(execution_groups):
            if kinds[index] in _ELASTIC_KINDS:
                # The St.-Venant–Kirchhoff tangent is already the derivative of its force.
                continue
            reason = consistent_tl_tangent_law_refusal(constitutive)
            if reason:
                raise NotImplementedError(
                    f"tl_tangent='consistent' is not available for material group {index} "
                    f"({ids.size} elements, first element {int(ids[0])}): {reason}."
                )
    tl_scratch = None
    if any(group_kind in _ELASTIC_KINDS for group_kind in kinds):
        from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
            MechanicalIntegrator as ElasticMechanicalIntegrator,
        )
    if not elastic:
        shape = (sim.NELM, sim.element.nGP)
        storage = ExecutionStorageRegistry.for_simulation(sim)
        analysis_config = route_config if route_config is not None else config
        if _grouped_reads_tl_scratch(
            analysis_config if isinstance(analysis_config, SimConfig) else None,
            formulation,
            finite_strain_state=finite_strain_state,
            tl_tangent_consistent=tl_tangent_consistent,
        ):
            # The finite-strain residual reads the stress; the quadrature-point tangent keeps
            # its moduli with the points.
            tl_scratch = storage.tl_scratch(
                shape, sim.default_fp, tangent=not uses_quadrature_tangent(analysis_config)
            )
        if tl_tangent_consistent and not uses_quadrature_tangent(analysis_config):
            pk1_tangent = storage.tl_pk1_tangent(shape, sim.default_fp)
    import taichi as ti

    tl_kinematic_status = None
    if checked_stateless_tl:
        tl_kinematic_status = ti.field(ti.i32, shape=())
    sub_ops: list[_GroupMechanicalSubOperator] = []
    eig_config = route_config if route_config is not None else config
    group_cards = _grouped_eigenstrain_cards(
        eig_config if isinstance(eig_config, SimConfig) else None,
        kind,
        groups,
        len(execution_groups),
    )
    for index, (constitutive, ids) in enumerate(execution_groups):
        group_elastic = kinds[index] in _ELASTIC_KINDS
        group_gtn = explicit_gtn is not None and kinds[index] is kind
        group_cls = (
            integrator_cls if explicit_gtn is None or group_gtn else PlasticMechanicalIntegrator
        )
        integrator = (
            ElasticMechanicalIntegrator(sim)
            if group_elastic
            else group_cls(sim, tl_scratch=tl_scratch, allocate_tl_scratch=tl_scratch is not None)
        )
        # kinematics switches before binding, so the first JIT sees them
        integrator._formulation = formulation
        integrator._geometric_stiffness = geometric_stiffness
        integrator._tl_tangent_symmetric = bool(tl_tangent_symmetric)
        if group_gtn:
            damage = config.physics.damage
            integrator._gp_failure_fraction = damage.gp_failure_fraction
            integrator._ramp_window = damage.ramp_window
        if oriented_elastic:
            # Each group picks its own TL stress path: an anisotropic law evaluates its
            # eval_pk2 in the material frame, an isotropic law keeps the St.-Venant–Kirchhoff
            # kernel of its constant stiffness.
            oriented = _constit_has_finite_strain_eval_pk2(constitutive)
            if not oriented and getattr(constitutive, "StressModel", None) is None:
                raise ValueError(
                    "Every oriented elastic group must implement eval_pk2 or carry a constant "
                    "isotropic stiffness"
                )
            integrator._oriented_eval_pk2 = oriented
        if checked_stateless_tl:
            integrator.enable_checked_stateless_tl(tl_kinematic_status)
        if (
            guard_elastic_tl_kinematics
            and kinds[index] is GroupedKind.CONSTANT_ELASTIC
            and kind in (GroupedKind.RATE_FORM, GroupedKind.CLASSICAL_GTN)
            and formulation == "total_lagrangian"
        ):
            integrator.enable_tl_jacobian_guard(ti.field(ti.i32, shape=()))
        integrator.set_constitutive_group(constitutive, ids)
        if tl_tangent_consistent and not group_elastic:
            integrator.enable_consistent_tl_tangent(
                pk1_tangent, stored=not uses_quadrature_tangent(eig_config)
            )
        # arm the finite-strain route after binding, so its validation sees this group's block
        if finite_strain_state:
            integrator.enable_finite_strain_state_route(
                temperature=finite_strain_temperature, defer_failure=defer_finite_strain_failure
            )
        if group_cards is not None:
            # each group binds its own card's coupling (distinct alpha / T_sf per material)
            _bind_route_eigenstrains(eig_config, sim, integrator, group_cards[index])
        # after every route flag; the groups share one workspace, or one kept displacement
        if uses_quadrature_tangent(eig_config):
            kept = [op.integrator._qt_displacement for op in sub_ops]
            integrator.enable_quadrature_tangent(next((u for u in kept if u is not None), None))
        elif _assembles_tangent(eig_config):
            integrator.setup_tangent_workspace()
        sub_ops.append(_GroupMechanicalSubOperator(sim, integrator))

    operator = GroupedMechanicalOperator(sub_ops, sim=sim, tl_kinematic_status=tl_kinematic_status)
    if explicit_gtn is not None:
        operator.bind_explicit_gtn(
            tuple(group.param_rows[0]["id"] for group in groups),
            generalized=explicit_gtn == "generalized",
        )
    return operator
