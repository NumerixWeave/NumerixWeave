"""Which configurations the x-slab decomposition accepts.

A pure function of the config, without Taichi or tidist, so that the schema can call it and every
rank gets the same answer. What has no distributed test is refused by name. What only the running
process knows, the rank count, the Taichi backend and the transport, is checked by
:class:`tifft.parallel.runtime.SlabRun`.

Admitted: a periodic grid in f64, the strain-based Galerkin scheme with every mechanical frequency
scheme and Nyquist rule, and

- at small strain, under prescribed macroscopic strain, isotropic elastic materials without
  orientation. A Krylov solver of tisolvers solves each step, without a preconditioner or, except
  for MINRES, with the reference Green operator;
- at small strain also ``PowerLawSimp`` plasticity with the J2 or the Hill48 criterion, the latter
  with a material orientation;
- at finite strain, under a prescribed macroscopic deformation gradient, Saint Venant-Kirchhoff
  elasticity (``Elastic``) and ``J2FiniteStrain``.

Plasticity and finite strain take Newton steps, whose linear systems GMRES or FGMRES solves without
a preconditioner: ``tisolvers.NewtonKrylov`` is qualified on several ranks with these two only.

Damage is admitted in the staggered loop over linear elastic steps, with the tensile volumetric drive
(``spall``) and isotropic degradation:

- AT2 with irreversibility from the retained history, whose linear phase equation CG solves without
  bounds;
- AT1, AT2 and Wu's cohesive law with the bounded phase solvers, which keep the damage above that of
  the last accepted step, with the KKT certificate, the energy line search and the inner Newton loop;
- crack planes in yarns (``yarn_cohesive``), with or without a fiber-rupture channel, next to other
  phase-field materials. The same bounded solver, with the same options, solves the phase field and
  every fiber channel. The yarns may be anisotropic.
"""

from __future__ import annotations

from typing import Any

DECOMPOSITION = "x_slab"

DEVICE_TRANSPORTS = ("nccl", "nccl_native")
"""Transports that move the blocks of the transform between GPUs, so Taichi has to run on CUDA."""

ADMITTED_LINEAR_SOLVERS = ("cg", "minres", "bicgstab", "gmres", "fgmres")
"""Solvers of tisolvers that reduce every scalar over the ranks."""

ADMITTED_PRECONDITIONERS = ("none", "reference_green")

ADMITTED_NEWTON_SOLVERS = ("gmres", "fgmres")
"""Inner solvers of ``tisolvers.NewtonKrylov`` on several ranks."""

ADMITTED_CRITERIA = ("j2", "hill48")

ADMITTED_FORMATS = ("npz", "vti")

ADMITTED_OUTPUT_FIELDS = ("stress", "strain", "damage", "phase_indicator")
"""Fields that hold one value per voxel. The damage of an undamaged run is zero, as in a serial one."""

ADMITTED_FINITE_STRAIN_OUTPUT_FIELDS = ("F", "P", "phase_indicator")
"""A finite-strain run writes no Cauchy stress and no small strain."""

ADMITTED_PHASE_SOLVERS = ("cg", "fista", "pdas_cg", "pdas_vi", "hybrid", "lbfgs_b")

ADMITTED_FRACTURE_LAWS = ("canonical", "at2_miehe", "wu_pfczm", "smeared_cohesive")
"""The last one is the law of a yarn with crack planes; no other material can have it."""

ADMITTED_PHASE_PRECONDITIONERS = ("none", "diagonal", "history_spectral")

_MATERIAL_BLOCKS = (
    "Plastic",
    "Anisotropic",
    "HGO",
    "Hill",
    "NeoHookeanLogJ",
    "orientation",
    "Behaviour",
    "Criterion",
)


def _yarn_planes(material: Any) -> Any:
    """The ``yarn_cohesive`` block of a material, or ``None``."""
    return getattr(getattr(material.PF_model, "params", None), "yarn_cohesive", None)


def fiber_output_fields(config: Any) -> tuple[str, ...]:
    """The damage fields of the fiber-rupture channels of ``config``."""
    return tuple(
        f"damage_fiber_m{material.id}_full"
        for material in config.materials
        if getattr(_yarn_planes(material), "fiber_rupture", None) is not None
    )


def solves_by_newton(config: Any) -> bool:
    """Whether an x-slab run of ``config`` takes Newton steps.

    One plastic material in the config is enough, also when no voxel has it: the answer follows
    from the config alone, so every rank gets the same one before the voxels are known.
    """
    mechanical = config.solver.mechanical
    return (
        config.physics.mechanics.formulation == "finite_strain"
        or mechanical.type == "newton_krylov"
        or mechanical.nonlinear_mode == "newton"
        or any(material.Plastic is not None for material in config.materials)
    )


def x_slab_refusals(config: Any) -> tuple[str, ...]:
    """One message per reason ``config`` cannot run as ``x_slab``; empty when it can.

    ``config`` is a ``SimConfig``. One without the decomposition gives no refusal.
    """
    if config.parallel.decomposition != DECOMPOSITION:
        return ()
    reasons: list[str] = []

    def only(path: str, value: Any, *admitted: Any) -> None:
        if value not in admitted:
            wanted = " or ".join(repr(v) for v in admitted)
            reasons.append(f"{path}={value!r}: x_slab runs {wanted} only")

    only("grid.periodic", config.grid.periodic, True)
    only("optimization.ti_type", config.optimization.ti_type, "f64")
    physics = config.physics
    only("physics.mechanics.enabled", physics.mechanics.enabled, True)
    only(
        "physics.mechanics.formulation",
        physics.mechanics.formulation,
        "small_strain",
        "finite_strain",
    )
    finite = physics.mechanics.formulation == "finite_strain"
    newton = solves_by_newton(config)
    damaged = bool(physics.damage.enabled)
    only("physics.damage.model", physics.damage.model, "phase_field" if damaged else "none")
    if damaged:
        _damage_refusals(config, only, reasons)
        if newton:
            reasons.append(
                "physics.damage.enabled=True: x_slab runs damage only with one linear solve per "
                "pass, without plasticity, finite strain or Newton steps"
            )
    only("loading.control", config.loading.control, "deformation_gradient" if finite else "strain")
    only("microstructure.type", config.microstructure.type, "random_spheres", "voxel_file")
    if config.composite_boxel is not None:
        reasons.append("composite_boxel: composite voxels have no slab form")

    solver = config.solver
    only("solver.route", solver.route, "residual")
    mechanical = solver.mechanical
    only("solver.mechanical.nonlinear_mode", mechanical.nonlinear_mode, "auto", "linear", "newton")
    only("solver.mechanical.formulation", mechanical.formulation, "strain_galerkin")
    if newton:
        _newton_refusals(mechanical, reasons)
    else:
        only("solver.mechanical.linear_solver", mechanical.linear_solver, *ADMITTED_LINEAR_SOLVERS)
        only(
            "solver.mechanical.preconditioner",
            mechanical.preconditioner,
            *ADMITTED_PRECONDITIONERS,
        )
    if (
        not newton
        and mechanical.linear_solver == "minres"
        and mechanical.preconditioner == "reference_green"
    ):
        reasons.append(
            "solver.mechanical.preconditioner='reference_green' with linear_solver='minres': "
            "MINRES runs without a preconditioner on several ranks"
        )
    only(
        "solver.mechanical.composite_jacobian_policy",
        mechanical.composite_jacobian_policy,
        "exact",
    )
    # The slab transform follows from the Taichi backend; the serial transforms and their Torch
    # device do not exist here.
    only("optimization.torch_device", config.optimization.torch_device, "auto")
    for key in ("backend", "mechanical_backend", "phase_backend"):
        only(f"solver.fft.{key}", getattr(solver.fft, key), "auto")

    for material in config.materials:
        reasons.extend(_material_refusals(material, damaged, finite))

    output = config.output
    only("output.format", output.format, *ADMITTED_FORMATS)
    writable = ADMITTED_FINITE_STRAIN_OUTPUT_FIELDS if finite else ADMITTED_OUTPUT_FIELDS
    if damaged and not finite:
        writable += fiber_output_fields(config)
    unknown = [name for name in output.fields if name not in writable]
    if unknown:
        strain = " at finite strain" if finite else ""
        reasons.append(f"output.fields {unknown}: x_slab writes {', '.join(writable)} only{strain}")
    if config.debug.check_nan_inf:
        # A warning would come from the rank that holds the value, unseen by the others.
        only("debug.nan_inf_raise", config.debug.nan_inf_raise, True)
    return tuple(reasons)


def _newton_refusals(mechanical: Any, reasons: list[str]) -> None:
    why = "plasticity, finite strain and nonlinear_mode='newton' take Newton steps"
    if mechanical.linear_solver not in ADMITTED_NEWTON_SOLVERS:
        reasons.append(
            f"solver.mechanical.linear_solver={mechanical.linear_solver!r}: {why}, which x_slab "
            f"runs with {' or '.join(repr(v) for v in ADMITTED_NEWTON_SOLVERS)} only"
        )
    if mechanical.preconditioner != "none":
        reasons.append(
            f"solver.mechanical.preconditioner={mechanical.preconditioner!r}: {why}, which x_slab "
            "runs without a preconditioner"
        )
    if mechanical.nonlinear_mode == "linear":
        reasons.append(
            "solver.mechanical.nonlinear_mode='linear': plasticity and finite strain take Newton "
            "steps"
        )
    if mechanical.nk_armijo_c1_adapt:
        reasons.append("solver.mechanical.nk_armijo_c1_adapt=True: x_slab keeps nk_armijo_c1 fixed")


def _damage_refusals(config: Any, only: Any, reasons: list[str]) -> None:
    damage = config.physics.damage
    only("physics.damage.frozen", damage.frozen, False)
    only("physics.damage.a1_latch", damage.a1_latch, "live")
    if damage.initial_damage is not None:
        reasons.append("physics.damage.initial_damage: x_slab starts from undamaged material")
    solver = config.solver.damage
    if solver is None:
        reasons.append("solver.damage: x_slab needs this block")
        return
    phase = solver.phi_solver
    only("solver.damage.phi_solver.type", phase.type, *ADMITTED_PHASE_SOLVERS)
    only(
        "solver.damage.phi_solver.preconditioner",
        phase.preconditioner,
        *ADMITTED_PHASE_PRECONDITIONERS,
    )
    whole = all(material.PF_model is not None for material in config.materials)
    if phase.preconditioner == "history_spectral" and not whole:
        reasons.append(
            "solver.damage.phi_solver.preconditioner='history_spectral': x_slab runs it only when "
            "every material has a PF_model"
        )
    only("solver.damage.phi_solver.reduction_mode", phase.reduction_mode, "kahan")
    if phase.type == "cg":  # the bounded solvers resolve to "bounds"
        only("solver.damage.irreversibility", solver.resolved_irreversibility, "history")
    only("solver.damage.on_stagger_failure", solver.on_stagger_failure, "raise")
    only("solver.damage.relinearise_coefficients", solver.relinearise_coefficients, False)
    for name in ("viscosity", "coupled_correction"):
        if getattr(solver, name) is not None:
            reasons.append(f"solver.damage.{name}: it has no slab form")
    if solver.anderson is not None and solver.anderson.enabled:
        reasons.append("solver.damage.anderson: it has no slab form")


def _material_refusals(material: Any, damaged: bool, finite: bool) -> list[str]:
    where = f"materials id {material.id}"
    plastic = "J2FiniteStrain" if finite else "PowerLawSimp"
    # At finite strain this type is another way to write an anisotropic Elastic block, so both
    # get the same refusal.
    anisotropic = finite and material.type == "ElasticAnisotropic"
    if material.type not in ("Elastic", plastic) and not anisotropic:
        strain = "finite" if finite else "small"
        return [
            f"{where}: type={material.type!r}: x_slab runs 'Elastic' or {plastic!r} only at "
            f"{strain} strain"
        ]
    if material.type == plastic:
        own = {"Plastic"} if finite else {"Plastic", "Criterion", "orientation"}
        kind = f"{plastic} materials"
        reasons = [] if material.Plastic is not None else [f"{where}: Plastic is missing"]
        if material.PF_model is not None:
            reasons.append(f"{where}: PF_model: x_slab runs plastic materials without damage only")
        yield_model = "j2" if material.Criterion is None else material.Criterion.model
        if "Criterion" in own and yield_model not in ADMITTED_CRITERIA:
            wanted = " or ".join(repr(name) for name in ADMITTED_CRITERIA)
            reasons.append(f"{where}: Criterion.model={yield_model!r}: x_slab runs {wanted} only")
        if material.orientation is not None and yield_model != "hill48":
            own = own - {"orientation"}
            kind = "materials with an isotropic criterion"
    else:
        own = {"Anisotropic"} if anisotropic else set()
        reasons, kind = [], "plain isotropic elastic materials"
    reasons.extend(
        f"{where}: {name}: x_slab runs {kind} without it"
        for name in _MATERIAL_BLOCKS
        if name not in own and getattr(material, name) is not None
    )
    if finite and material.type == plastic:
        return reasons  # the elastic moduli belong to the Plastic block
    # Only the anisotropic parameter set has a stiffness matrix. A yarn with crack planes may have it.
    matrix = hasattr(material.Elastic, "C_voigt") and _yarn_planes(material) is None
    if anisotropic or material.Elastic is None or matrix:
        reasons.append(f"{where}: Elastic: x_slab needs isotropic parameters, E and nu or K and G")
    if material.type == plastic:
        return reasons
    model = material.PF_model
    if model is None:
        return reasons
    if not damaged:
        reasons.append(f"{where}: PF_model: it needs physics.damage.enabled")
        return reasons
    if model.pf_type != "spall" or model.mechanical_degradation != "isotropic":
        reasons.append(
            f"{where}: PF_model: pf_type={model.pf_type!r} with mechanical_degradation="
            f"{model.mechanical_degradation!r}: x_slab runs 'spall' with 'isotropic' only"
        )
    if model.params is None:
        reasons.append(f"{where}: PF_model: params are missing")
    elif getattr(model.params, "model", None) not in ADMITTED_FRACTURE_LAWS:
        wanted = " or ".join(repr(name) for name in ADMITTED_FRACTURE_LAWS)
        law = getattr(model.params, "model", type(model.params).__name__)
        reasons.append(f"{where}: PF_model.params.model={law!r}: x_slab runs {wanted} only")
    if getattr(model.params, "ell_axes", None) is not None:
        reasons.append(
            f"{where}: PF_model.params.ell_axes: the direction of the length is averaged over the "
            "neighbouring voxels, and a slab does not hold those of the next one"
        )
    return reasons


def refusal_message(reasons: tuple[str, ...]) -> str:
    """The error message for a refused x_slab configuration."""
    return f"parallel.decomposition={DECOMPOSITION!r} cannot run this configuration: " + "; ".join(
        reasons
    )


__all__ = [
    "ADMITTED_CRITERIA",
    "ADMITTED_FINITE_STRAIN_OUTPUT_FIELDS",
    "ADMITTED_FORMATS",
    "ADMITTED_FRACTURE_LAWS",
    "ADMITTED_LINEAR_SOLVERS",
    "ADMITTED_NEWTON_SOLVERS",
    "ADMITTED_OUTPUT_FIELDS",
    "ADMITTED_PHASE_PRECONDITIONERS",
    "ADMITTED_PHASE_SOLVERS",
    "ADMITTED_PRECONDITIONERS",
    "DECOMPOSITION",
    "fiber_output_fields",
    "refusal_message",
    "solves_by_newton",
    "x_slab_refusals",
]
