"""``ComponentFactory.build``: run the factories in dependency order and return a ``ComponentSet``.

Order: element, mesh, materials (then ``sim.Constit``, thermal, domain manager, per-material
and orientation fields), solvers, FE operators, BC context, then post-factory preconditioner wiring.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

# Operators with scalar nodal unknowns: their boundary context keeps the constraints of the
# mechanical one but none of its nodal force-vector loads.
_SCALAR_OPERATORS = frozenset({"thermal", "phase_field", "phase_field_shear"})

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import SimConfig


def _first_positive(*candidates: Any) -> float | None:
    """First candidate that is a strictly positive float, else None.

    Zero means "absent" (constitutive objects default missing rho / Cp to 0); non-numeric
    candidates (test doubles) count as unresolved.
    """
    for candidate in candidates:
        if candidate is None:
            continue
        try:
            value = float(candidate)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0.0:
            return value
    return None


def _card_density(mat_cfg: Any) -> float | None:
    """``Physical.rho``, then ``Elastic.rho``; None when unresolved."""
    return _first_positive(
        getattr(getattr(mat_cfg, "Physical", None), "rho", None),
        getattr(getattr(mat_cfg, "Elastic", None), "rho", None),
    )


def _card_specific_heat(mat_cfg: Any) -> float | None:
    """``Physical.cp``, then ``Thermal.specific_heat``; None when unresolved."""
    return _first_positive(
        getattr(getattr(mat_cfg, "Physical", None), "cp", None),
        getattr(getattr(mat_cfg, "Thermal", None), "specific_heat", None),
    )


def _supports_checked_grouped_fourier(config: SimConfig, sim, operators) -> bool:
    """Check the options and bound return maps for the coupled trial."""
    from tifem.Sim_managers.config.material_traits import supports_checked_grouped_fourier_config
    from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator
    from tifem.Sim_managers.strategies._material_trial import grouped_failure_flags

    if (
        set(operators) != {"mechanical", "thermal"}
        or getattr(getattr(sim.fields, "metadata", None), "mode", None) != "global"
        or not supports_checked_grouped_fourier_config(config)
    ):
        return False
    for card in config.materials:
        rho = _card_density(card)
        cp = _card_specific_heat(card)
        if rho is None or cp is None or not 0.0 < rho * cp < math.inf:
            return False
    mechanical = operators["mechanical"]
    if not isinstance(mechanical, GroupedMechanicalOperator):
        return False
    # Each plastic group reports its return-map flag; an elastic group has none to report.
    from tifem.FE_integrators.FE_integrator_Disp_Elastic import MechanicalIntegrator

    flagged = sum(
        not isinstance(getattr(op, "integrator", None), MechanicalIntegrator)
        for op in mechanical.group_operators
    )
    return flagged > 0 and flagged == len(grouped_failure_flags(mechanical))


def _assert_density_resolved_for_dynamics(*, config: Any, rho_host: list) -> None:
    """Raise ``ConfigError`` when a dynamic analysis has a material whose density field stayed unresolved."""
    mech = getattr(getattr(config, "physics", None), "mechanics", None)
    analysis_type = getattr(mech, "analysis_type", None)
    if analysis_type not in ("explicit_dynamic", "implicit_dynamic"):
        return

    offenders = []
    for i, mat_cfg in enumerate(config.materials):
        rho = rho_host[i] if i < len(rho_host) else None
        if rho is not None and math.isfinite(float(rho)) and rho > 0.0:
            continue
        offenders.append(
            f"Material {i} (id={getattr(mat_cfg, 'id', '?')}, "
            f"type={getattr(mat_cfg, 'type', '?')}) resolved rho={rho!r}"
        )
    if not offenders:
        return

    from tifem.Sim_managers.config.loader import ConfigError

    raise ConfigError(
        f"analysis_type='{analysis_type}' needs a strictly-positive density for "
        "every material, but none was resolved from Physical.rho, the "
        "constitutive object's elastic.rho, or Elastic.rho for: "
        + "; ".join(offenders)
        + ". Declare 'rho' under the material's Physical block. Refusing to "
        "build a mass matrix from a zero density rather than integrating "
        "meaningless dynamics."
    )


def _populate_per_material_elastic_fields(
    *,
    sim: Any,
    config: Any,
    materials: dict[int, Any],
    ti_type: Any,
) -> None:
    """Attach per-material ``K_by_mat`` / ``mu_by_mat`` / ``rho_by_mat`` and per-element ``mat_id_ti``.

    The material fields are indexed by list index into ``config.materials``; ``mat_id_ti``
    is in ORIGINAL element order. Laws without ``StressModel.elastic`` get K = mu = 0.
    """
    import taichi as ti

    dm = getattr(sim, "domain_manager", None)
    if dm is None:
        logger.debug(
            "ComponentFactory: skipping per-material moduli fields (sim.domain_manager is None)."
        )
        return

    n_mat = len(config.materials)
    if n_mat == 0:
        return

    nelm = int(getattr(dm, "NELM", 0))
    if nelm <= 0:
        return

    K_by_mat = ti.field(ti_type, shape=n_mat)
    mu_by_mat = ti.field(ti_type, shape=n_mat)
    rho_by_mat = ti.field(ti_type, shape=n_mat)
    mat_id_ti = ti.field(ti.i32, shape=nelm)

    # bulk laws expose StressModel.elastic.K / .mu; hyperelastic ones do not (feature-detect)
    K_host = [0.0] * n_mat
    mu_host = [0.0] * n_mat
    # None = unresolved (kept distinct from 0.0 until after the dynamics gate)
    rho_host = [None] * n_mat
    for i, mat_cfg in enumerate(config.materials):
        mat_key = getattr(mat_cfg, "id", i)
        constit = materials.get(mat_key)
        cfg_elastic = getattr(mat_cfg, "Elastic", None)
        cfg_physical = getattr(mat_cfg, "Physical", None)
        stress_model = getattr(constit, "StressModel", None) if constit is not None else None
        elastic = getattr(stress_model, "elastic", None) if stress_model else None

        # density: Physical.rho, then the built law's elastic.rho, then the Elastic.rho mirror
        rho_host[i] = _first_positive(
            getattr(cfg_physical, "rho", None) if cfg_physical is not None else None,
            getattr(elastic, "rho", None) if elastic is not None else None,
            getattr(cfg_elastic, "rho", None) if cfg_elastic is not None else None,
        )

        if elastic is None:
            continue
        K_host[i] = float(getattr(elastic, "K", 0.0))
        mu_host[i] = float(getattr(elastic, "mu", 0.0))

    _assert_density_resolved_for_dynamics(config=config, rho_host=rho_host)

    import numpy as np

    K_by_mat.from_numpy(np.asarray(K_host, dtype=np.float64))
    mu_by_mat.from_numpy(np.asarray(mu_host, dtype=np.float64))
    rho_by_mat.from_numpy(np.asarray([0.0 if r is None else r for r in rho_host], dtype=np.float64))

    # ORIGINAL element order, matching ICON / Stress / Strain
    mat_id_src = getattr(dm, "mat_id_orig", None)
    if mat_id_src is None:
        raise RuntimeError(
            "DomainManager is missing mat_id_orig; cannot populate "
            "per-element material-id Taichi field for PF dispatch."
        )
    mat_id_ti.from_numpy(mat_id_src.astype(np.int32))

    sim.K_by_mat = K_by_mat
    sim.mu_by_mat = mu_by_mat
    sim.rho_by_mat = rho_by_mat
    sim.mat_id_ti = mat_id_ti

    fields = getattr(sim, "fields", None)
    if fields is not None and fields.has_field("material") is True:
        from tifem.Sim_managers.factories._material_kernels import initialize_material_rows

        initialize_material_rows(fields.material, mat_id_ti)

    # Yield scatter: factor clip(1 + std * z_e, lo, hi), z_e ~ N(0, 1) from default_rng(seed).
    # Absent field = ti.static guard folds to 1.0.
    _populate_yield_scale_field(
        sim=sim,
        config=config,
        ti_type=ti_type,
        mat_id_src=mat_id_src,
        nelm=nelm,
    )


# Clip bounds of the yield-scatter factor; lo > 0 keeps the scaled yield positive.
_YIELD_SCALE_LO: float = 0.05
_YIELD_SCALE_HI: float = 3.0


def _populate_yield_scale_field(
    *,
    sim: Any,
    config: Any,
    ti_type: Any,
    mat_id_src: Any,
    nelm: int,
) -> None:
    """Set ``sim.yield_scale_by_elem`` (ORIGINAL element order); left unset when no material scatters."""
    import numpy as np
    import taichi as ti

    materials_cfg = list(getattr(config, "materials", []) or [])
    stds = [float(getattr(m, "yield_scatter_std", 0.0) or 0.0) for m in materials_cfg]
    widths = [float(getattr(m, "yield_scatter_halfwidth", 0.0) or 0.0) for m in materials_cfg]
    if not any(s > 0.0 for s in stds + widths):
        logger.debug(
            "ComponentFactory: no material requests yield scatter; "
            "skipping yield_scale_by_elem allocation (byte-identical path)."
        )
        return

    mat_idx = np.asarray(mat_id_src, dtype=np.int64).reshape(-1)
    if mat_idx.shape[0] != nelm:
        raise RuntimeError(
            f"yield-scatter: per-element material-id length ({mat_idx.shape[0]}) != NELM ({nelm})."
        )

    if np.any(mat_idx < 0) or np.any(mat_idx >= len(materials_cfg)):
        raise ValueError("yield-scatter: per-element material index is outside the material list")
    # A stable sort buckets elements by material in one pass, in original order.
    ranked = np.argsort(mat_idx, kind="stable")
    bounds = np.cumsum(np.bincount(mat_idx, minlength=len(materials_cfg)))[:-1]
    elements_by_material = np.split(ranked, bounds)

    # One seeded RNG stream per material, traversed in original element order.
    yield_scale = np.ones(nelm, dtype=np.float64)
    for list_idx, mat_cfg in enumerate(materials_cfg):
        std = stds[list_idx]
        width = widths[list_idx]
        if std <= 0.0 and width <= 0.0:
            continue
        element_ids = elements_by_material[list_idx]
        n_e = len(element_ids)
        if n_e == 0:
            continue
        seed = getattr(mat_cfg, "yield_scatter_seed", None)
        rng = np.random.default_rng(seed)
        if width > 0.0:
            # uniform U[1 - w, 1 + w] (Zhang et al. 2023 sec. 4.1)
            factor = 1.0 + width * (2.0 * rng.random(n_e) - 1.0)
        else:
            z = rng.standard_normal(n_e)
            factor = np.clip(1.0 + std * z, _YIELD_SCALE_LO, _YIELD_SCALE_HI)
        yield_scale[element_ids] = factor

    yield_scale_by_elem = ti.field(ti_type, shape=nelm)
    yield_scale_by_elem.from_numpy(yield_scale)
    sim.yield_scale_by_elem = yield_scale_by_elem
    logger.info(
        "ComponentFactory: allocated yield_scale_by_elem over %d elements "
        "(min=%.4f, max=%.4f, mean=%.4f).",
        nelm,
        float(yield_scale.min()),
        float(yield_scale.max()),
        float(yield_scale.mean()),
    )


def _populate_orientation_fields(
    *,
    sim: Any,
    config: Any,
    ti_type: Any,
) -> None:
    """Fill ``sim.R_palette`` (n_orient, 3, 3) and the allocator-owned ``sim.orient_id`` from orientation blocks.

    Regions map to elements through ``mesh.El_dict[et]["cell_sets"]``; uncovered elements
    get index 0, the identity. Without orientation blocks a one-entry identity palette is used.
    """
    import numpy as np
    import taichi as ti

    from ticonstit.orientation import OrientationPalette
    from tifem.Sim_managers.allocation.mat_phys_id_builder import ConfigError
    from tifem.Sim_managers.config.predicates import uses_grouped_generalized_gtn
    from tifem.Sim_managers.factories.operator_factory import _stateless_elastic_models

    dm = getattr(sim, "domain_manager", None)
    if dm is None:
        logger.debug(
            "ComponentFactory: skipping orientation field allocation "
            "(sim.domain_manager is None — legacy fixture path)."
        )
        _upload_identity_orientation(sim=sim, ti_type=ti_type, nelm=None)
        return

    nelm = int(getattr(dm, "NELM", 0))
    if nelm <= 0:
        logger.debug("ComponentFactory: skipping orientation field allocation (NELM=0).")
        _upload_identity_orientation(sim=sim, ti_type=ti_type, nelm=0)
        return

    # merge every material's entries into one global palette, offsetting its orient_ids
    all_R_matrices: list[np.ndarray] = []
    orient_id_by_elem = np.full(nelm, -1, dtype=np.int32)

    mesh = getattr(sim, "_mesh_ref", None)  # set by ComponentFactory.build below
    cards = getattr(config, "materials", ())
    validate_owners = (
        mesh is not None
        and getattr(dm, "_validated", False)
        and len(cards) > 1
        and (
            "anisotropic" in _stateless_elastic_models(cards)
            or uses_grouped_generalized_gtn(config)
        )
    )
    region_elements = {}

    for material_index, mat_cfg in enumerate(cards):
        orientation = getattr(mat_cfg, "orientation", None)
        if orientation is None:
            continue
        palette_offset = len(all_R_matrices)
        R_matrices = orientation.get_R_matrices()
        all_R_matrices.extend(R_matrices)

        for assignment in orientation.assignments:
            orient_id_val = int(assignment.orient_id) + palette_offset
            for region_id in assignment.regions:
                if region_id not in region_elements:
                    region_elements[region_id] = _orientation_region_elements(mesh, region_id)
                elements = region_elements[region_id]
                if validate_owners:
                    foreign = elements[dm.mat_id_orig[elements] != material_index]
                    if foreign.size:
                        raise ConfigError(
                            f"Material ID {mat_cfg.id} orientation assigns region {region_id}, "
                            f"including original element {foreign[0]} owned by another material"
                        )
                    prior = orient_id_by_elem[elements]
                    for previous in np.unique(prior[prior >= 0]):
                        if not np.array_equal(
                            all_R_matrices[previous], all_R_matrices[orient_id_val]
                        ):
                            raise ConfigError(
                                f"Material ID {mat_cfg.id} has conflicting orientation "
                                f"assignments in region {region_id}"
                            )
                orient_id_by_elem[elements] = orient_id_val

    if not all_R_matrices:
        logger.debug(
            "ComponentFactory: no orientation block found; "
            "uploading identity palette (orient_id=0 for all elements)."
        )
        _upload_identity_orientation(sim=sim, ti_type=ti_type, nelm=nelm)
        return

    if validate_owners and not np.array_equal(all_R_matrices[0], np.eye(3)):
        assigned = orient_id_by_elem >= 0
        if not np.all(assigned):
            all_R_matrices.insert(0, np.eye(3))
            orient_id_by_elem[assigned] += 1

    # Uncovered elements get orient_id 0, so a merged palette must keep identity at index 0.
    if len(all_R_matrices) > 1:
        R0 = all_R_matrices[0]
        if not (np.allclose(R0, np.eye(3), atol=1e-10)):
            raise ConfigError(
                "Orientation palette index 0 must be the identity rotation "
                "whenever elements may be left uncovered (they default to "
                "orient_id=0, meaning no rotation).  "
                f"Got palette[0] =\n{R0}\nwhich is not I₃ (max deviation "
                f"{float(np.max(np.abs(R0 - np.eye(3)))):.3e}).  "
                "Place the identity rotation at position 0 in the first "
                "material's orientation.palette list."
            )

    np.maximum(orient_id_by_elem, 0, out=orient_id_by_elem)
    palette = OrientationPalette(all_R_matrices, orient_ids=orient_id_by_elem)
    n_orient = palette.n_orient
    R_np = palette.R_palette  # (n_orient, 3, 3)

    mat33 = ti.types.matrix(3, 3, ti_type)
    R_palette_field = ti.field(mat33, shape=(n_orient,))
    for i in range(n_orient):
        R_palette_field[i] = ti.Matrix(R_np[i].tolist())
    sim.R_palette = R_palette_field

    orient_ids_np = palette.orient_ids.astype(np.int32)
    existing = getattr(sim, "orient_id", None)
    if existing is not None:
        existing.from_numpy(orient_ids_np)
    else:
        orient_id_field = ti.field(ti.i32, shape=(nelm,))
        orient_id_field.from_numpy(orient_ids_np)
        sim.orient_id = orient_id_field

    logger.info(
        "ComponentFactory: orientation palette uploaded (n_orient=%d, nelm=%d).",
        n_orient,
        nelm,
    )


def _orientation_region_elements(mesh: Any, region_id: int):
    """Resolve a cell set to original bulk element IDs."""
    import numpy as np

    from tifem.Sim_managers.allocation.mat_phys_id_builder import ConfigError

    el_dict = getattr(mesh, "El_dict", None)
    el_type_names = getattr(mesh, "el_type_names", None)
    if el_dict is None or el_type_names is None:
        return np.empty(0, dtype=np.int32)
    indices = []
    for et in el_type_names:
        entry = el_dict.get(et, {})
        cell_sets = entry.get("cell_sets", {})
        if region_id in cell_sets:
            indices.append(
                np.asarray(cell_sets[region_id], dtype=np.int32)
                + int(entry.get("global_offset", 0))
            )
    if not indices:
        raise ConfigError(
            f"Orientation assignment references region_id={region_id!r} "
            "which does not exist in any element type's cell_sets. "
            "Check for a typo in the orientation.assignments[*].regions list."
        )
    return np.concatenate(indices)


def _upload_identity_orientation(
    *,
    sim: Any,
    ti_type: Any,
    nelm: int | None,
) -> None:
    """Upload a one-entry identity palette; ``orient_id`` stays the allocator's zero field."""
    import numpy as np
    import taichi as ti

    mat33 = ti.types.matrix(3, 3, ti_type)
    R_palette_field = ti.field(mat33, shape=(1,))
    R_palette_field[0] = ti.Matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    sim.R_palette = R_palette_field

    _nelm = int(nelm) if nelm is not None else 0
    if _nelm > 0:
        existing = getattr(sim, "orient_id", None)
        if existing is not None:
            pass
        else:
            orient_id_field = ti.field(ti.i32, shape=(_nelm,))
            orient_id_field.from_numpy(np.zeros(_nelm, dtype=np.int32))
            sim.orient_id = orient_id_field
    else:
        # Taichi rejects shape-0 fields; callers test ``sim.orient_id is not None``
        if not hasattr(sim, "orient_id"):
            sim.orient_id = None


def _populate_constit_param_fields(
    *,
    sim: Any,
    config: Any,
    materials: dict[int, Any],
    ti_type: Any,
) -> None:
    """Attach ``sim.constit_param_id`` and ``sim._constitutive_groups``.

    ``constit_param_id`` (parameter row) is independent of ``orient_id`` (rotation); a
    single-signature mesh gives all zeros. Skipped without a domain manager.
    """
    import numpy as np
    import taichi as ti

    from tifem.Sim_managers.factories.material_factory import build_constitutive_groups

    mechanics = getattr(getattr(config, "physics", None), "mechanics", None)
    if mechanics is not None and not bool(getattr(mechanics, "enabled", True)):
        logger.debug("ComponentFactory: mechanics disabled; skipping constit_param_id/groups.")
        return

    dm = getattr(sim, "domain_manager", None)
    if dm is None:
        return
    nelm = int(getattr(dm, "NELM", 0))
    if nelm <= 0:
        return
    mat_id_src = getattr(dm, "mat_id_orig", None)
    if mat_id_src is None:
        logger.debug(
            "ComponentFactory: domain_manager has no mat_id_orig; skipping constit_param_id/groups."
        )
        return

    formulation = str(getattr(mechanics, "formulation", "small_strain") or "small_strain")

    groups, constit_param_id = build_constitutive_groups(
        list(getattr(config, "materials", []) or []),
        np.asarray(mat_id_src),
        strain_formulation=formulation,
        ti_type=ti_type,
        prebuilt=materials,
    )

    constit_param_id = constit_param_id.astype(np.int32)
    existing = getattr(sim, "constit_param_id", None)
    if existing is not None:
        existing.from_numpy(constit_param_id)
    else:
        field = ti.field(ti.i32, shape=(nelm,))
        field.from_numpy(constit_param_id)
        sim.constit_param_id = field

    sim._constitutive_groups = groups
    logger.info(
        "ComponentFactory: built %d constitutive group(s) over %d elements "
        "(max constit_param_id=%d).",
        len(groups),
        nelm,
        int(constit_param_id.max()) if nelm > 0 else 0,
    )


def _allocate_elastic_stiffness_fields(*, sim: Any, materials: Any, element: Any) -> None:
    """Allocate the ``(NELM, nGP)`` field of every ``requires_gp_index`` elastic law (ElasticField)."""
    for constit in (materials or {}).values():
        elastic = getattr(getattr(constit, "StressModel", None), "elastic", None)
        if not getattr(elastic, "requires_gp_index", False):
            continue
        nelm = int(getattr(sim, "NELM", 0) or 0)
        kernel_element = getattr(sim, "element", None) or element
        ngp = int(getattr(kernel_element, "nGP", 0) or 0)
        if nelm <= 0 or ngp <= 0:
            raise ValueError(f"cannot size the per-GP stiffness field: NELM={nelm}, nGP={ngp}")
        elastic.allocate(nelm, ngp)


def mechanical_element_tangents(sim: Any, mech_op: Any) -> Any:
    """Dense element tangents (NELM, ndof, ndof) of the mechanical operator, as a host array.

    ``Sim.Ktangent``, plus the hourglass stiffness K_h when the integrator applies it from its
    factors (``enable_hourglass_factored_tangent``) and so keeps it out of that field.
    """
    ktangent = sim.Ktangent.to_numpy()
    integrator = getattr(mech_op, "integrator", None)
    if getattr(integrator, "_hg_factored_tangent", False) is True:
        ktangent = ktangent + integrator.hourglass_element_stiffness()
    return ktangent


def _build_additive_schwarz_from_operator(
    *,
    op: Any,
    sim: Any,
    mesh: Any,
    opts: Any,
    layout: Any,
    field: str,
) -> Any:
    """Get the additive-Schwarz preconditioner from the operator's (or its integrator's) build hook."""
    builder = getattr(op, "build_additive_schwarz_preconditioner", None)
    if builder is None:
        integrator = getattr(op, "integrator", None)
        builder = getattr(integrator, "build_additive_schwarz_preconditioner", None)
    if builder is None:
        raise RuntimeError(
            "ComponentFactory: solver.preconditioner='additive_schwarz' was requested "
            f"for {field} but the FE operator/integrator does not expose "
            "build_additive_schwarz_preconditioner(...)."
        )

    kwargs = {
        "sim": sim,
        "mesh": mesh,
        "options": opts,
        "layout": layout,
        "field": field,
    }
    try:
        return builder(**kwargs)
    except TypeError:
        try:
            return builder(sim, mesh, opts, layout, field)
        except TypeError:
            return builder(sim, mesh, opts, layout)


def _wire_additive_schwarz_preconditioners(
    *,
    config: Any,
    sim: Any,
    mesh: Any,
    solvers: Any,
    fe_operators: dict[str, Any],
) -> None:
    """Replace AS sentinels with operator-built preconditioners."""
    layouts = getattr(solvers, "layouts", {})

    if getattr(solvers, "preconditioner", None) == "additive_schwarz_pending":
        mech_layout = layouts.get("mechanical") if isinstance(layouts, dict) else None
        mech_op = fe_operators.get("mechanical")
        if mech_layout is None or mech_op is None:
            raise RuntimeError(
                "ComponentFactory: additive_schwarz mechanical preconditioner requires "
                "a mechanical layout and FE operator."
            )
        precond = _build_additive_schwarz_from_operator(
            op=mech_op,
            sim=sim,
            mesh=mesh,
            opts=config.solver.mechanical.additive_schwarz,
            layout=mech_layout,
            field="mechanical",
        )
        solvers.preconditioner = precond
        nonlinear = getattr(solvers, "nonlinear", None)
        if nonlinear is not None:
            nonlinear.preconditioner = precond

    if getattr(solvers, "damage_preconditioner", None) == "additive_schwarz_pending":
        damage_layout = layouts.get("damage") if isinstance(layouts, dict) else None
        pf_op = fe_operators.get("phase_field") or fe_operators.get("phase_field_spall")
        damage_cfg = getattr(config.solver, "damage", None)
        phi_opts = (
            getattr(getattr(damage_cfg, "phi_solver", None), "additive_schwarz", None)
            if damage_cfg is not None
            else None
        )
        if damage_layout is None or pf_op is None:
            raise RuntimeError(
                "ComponentFactory: additive_schwarz phase-field preconditioner requires "
                "a damage layout and phase-field FE operator."
            )
        solvers.damage_preconditioner = _build_additive_schwarz_from_operator(
            op=pf_op,
            sim=sim,
            mesh=mesh,
            opts=phi_opts,
            layout=damage_layout,
            field="phase_field",
        )

    if getattr(solvers, "thermal_preconditioner", None) == "additive_schwarz_pending":
        thermal_layout = layouts.get("thermal") if isinstance(layouts, dict) else None
        thermal_op = fe_operators.get("thermal")
        thermal_cfg = getattr(config.solver, "thermal", None)
        if thermal_layout is None or thermal_op is None:
            raise RuntimeError(
                "ComponentFactory: additive_schwarz thermal preconditioner requires "
                "a thermal layout and thermal FE operator."
            )
        solvers.thermal_preconditioner = _build_additive_schwarz_from_operator(
            op=thermal_op,
            sim=sim,
            mesh=mesh,
            opts=getattr(thermal_cfg, "additive_schwarz", None),
            layout=thermal_layout,
            field="thermal",
        )


def _attach_prescribed_phase(
    config: Any, sim: Any, fields: Any, fe_operators: dict[str, Any], bc_context: Any
) -> None:
    """Give each phase operator of the run its prescribed phase values.

    The ``phase_field`` entries go to the operator of the same name (the single driver, or the
    spall driver of ``pf_type: coupled``) and ``phase_field_shear`` entries to the shear driver;
    each operator gets its own ``PrescribedPhase``, so the no-healing floor is taken per field.
    Every phase solve (implicit history and box solves, the forward-Euler sweep) reads them
    through ``prescribed_phase_of``. The constraint lives on mesh nodes; a compact phase support
    maps it through its node-to-dof map, and a shared-spall support with nodal storage refuses
    nodes outside the support.

    Raises:
        NotImplementedError: an entry names a driver this run does not build.
    """
    get_constraints = getattr(bc_context, "get_constraints", None)
    if not callable(get_constraints):
        return
    import numpy as np

    from tifem.Sim_managers.strategies._prescribed_phase import PrescribedPhase

    for name, phi_name in (("phase_field", "Phi"), ("phase_field_shear", "Phi_shear")):
        constraint = get_constraints(name)
        if constraint is None:
            continue
        op = fe_operators.get(name)
        if op is None:
            built = [key for key in ("phase_field", "phase_field_shear") if key in fe_operators]
            raise NotImplementedError(
                f"a {name} Dirichlet condition needs the {name} phase-field driver; this run "
                f"builds {built or 'none'}"
            )
        phi = getattr(sim, phi_name)
        ndof = int(phi.shape[0])
        node2dof = None
        support = getattr(fields, "phase_support", None)
        if support is not None:
            node2dof = support.dofs.node2dof
        elif getattr(op, "partial_support", False):
            supported = np.asarray(op._supported_nodes, dtype=bool)
            node2dof = np.where(supported, np.arange(supported.size), -1)
        op.prescribed_phase = PrescribedPhase(constraint, ndof, node2dof, phi.dtype)


def _wire_hp_multigrid_preconditioner(
    *,
    config: Any,
    sim: Any,
    mesh: Any,
    solvers: Any,
    bc_context: Any,
    fe_operators: dict[str, Any] | None = None,
) -> None:
    """Resolve ``hp_multigrid_pending`` into a tisolvers ``SmoothedAggregationAMGPreconditioner``.

    The same instance goes to ``solvers.preconditioner`` and ``solvers.nonlinear.preconditioner``.
    It receives a live constrained-tangent CSR provider, the free-DOF selection ``1 - mask``,
    nodal coordinates (rigid-body near-nullspace) and, when available, the operator's
    ``tangent_revision`` so an unchanged tangent is not re-coarsened (#899).

    The mask is copied once here, so a Dirichlet release is refused before anything is built
    (``hp_multigrid_release_refusal``, the same reason the grouped elastic route gives).

    Raises:
        NotImplementedError: a displacement condition has ``after_ramp='release'``.
    """
    import numpy as np
    import taichi as ti

    from tifem.Sim_managers.config.predicates import hp_multigrid_release_refusal

    release_refusal = hp_multigrid_release_refusal(config)
    if release_refusal is not None:
        raise NotImplementedError(release_refusal[0].upper() + release_refusal[1:] + ".")

    from tifem.fe_operators.tangent_csr import assemble_global_tangent_csr
    from tisolvers.linear import LayoutSpec, SmoothedAggregationAMGPreconditioner

    layouts = getattr(solvers, "layouts", {})
    mech_layout = layouts.get("mechanical") if isinstance(layouts, dict) else None
    if mech_layout is None:
        raise RuntimeError(
            "ComponentFactory: solver.preconditioner='hp_multigrid' was requested "
            "but SolverFactory did not populate the mechanical layout required to "
            "build the AMG preconditioner."
        )

    opts = config.solver.mechanical.hp_multigrid
    dim = int(getattr(sim, "dim", 3))
    nnodes = int(sim.Nnodes)

    constraints = getattr(bc_context, "constraints", None)
    # BC mask (1 = constrained), flat node-major x dim
    mask_np = None
    if constraints is not None and getattr(constraints, "mask", None) is not None:
        mask_np = np.ascontiguousarray(constraints.mask.to_numpy())
    # Implicit dynamics holds velocity-prescribed DOFs through the displacement update, so they
    # are constrained for the preconditioner too.
    get_constraints = getattr(bc_context, "get_constraints", None)
    velocity = get_constraints("velocity") if callable(get_constraints) else None
    if getattr(velocity, "mask", None) is not None:
        held = velocity.mask.to_numpy() != 0
        mask_np = held if mask_np is None else (mask_np != 0) | held
        mask_np = np.ascontiguousarray(mask_np.astype(np.int8))

    mech_op = (fe_operators or {}).get("mechanical")

    def _csr_provider():
        """Live Dirichlet-constrained global tangent CSR (float64), pulled every Newton step."""
        return assemble_global_tangent_csr(
            mechanical_element_tangents(sim, mech_op),
            mesh.domain_manager,
            nnodes,
            dim,
            dirichlet_mask=mask_np,
        )

    # selection S = 1 - mask (1 = free) as a (nnodes,) Vector.field(dim), the same kind as
    # the CG work vector it multiplies
    selection = None
    if mask_np is not None:
        free_nd = (1 - mask_np.reshape(nnodes, dim)).astype(np.float64)
        selection = ti.Vector.field(dim, ti.f64, shape=(nnodes,))
        selection.from_numpy(np.ascontiguousarray(free_nd))

    # coordinates for the rigid-body near-nullspace
    coords = None
    if getattr(opts, "near_nullspace", True):
        coords = np.ascontiguousarray(mesh.XYZnp[:, :dim], dtype=np.float64)

    # The apply boundary is vector-native (kind="vector", vec_dim=dim): a scalar layout over a
    # dim-vector work field crashed (#534). use_bsr_fine: the fine operator is a dim x dim BSR
    # SpMV built from the same scalar CSR (coarse levels stay CSR). use_block_smoother: the
    # Chebyshev block-Jacobi fine smoother M^{-1} = R q(B) R, R = G_a^{-1/2}.
    revision_provider = None
    if mech_op is not None and hasattr(mech_op, "tangent_revision"):

        def revision_provider():
            return mech_op.tangent_revision

    amg_layout = LayoutSpec(ndim=1, dims=(nnodes,), kind="vector", vec_dim=dim)
    precond = SmoothedAggregationAMGPreconditioner(
        amg_layout,
        num_levels=int(getattr(opts, "num_levels", 25)),
        smoother_steps=int(getattr(opts, "smoother_steps", 3)),
        theta=float(getattr(opts, "theta", 0.08)),
        max_coarse=int(getattr(opts, "max_coarse", 32)),
        block_size=dim,
        use_bsr_fine=True,
        use_block_smoother=bool(getattr(opts, "use_block_smoother", True)),
        block_smoother_degree=int(getattr(opts, "block_smoother_degree", 3)),
        coords=coords,
        selection=selection,
        csr_provider=_csr_provider,
        revision_provider=revision_provider,
        frozen=getattr(opts, "refresh", "on_change") == "frozen",
    )

    # one instance in both slots so the per-Newton assemble() refresh reaches the inner solve
    solvers.preconditioner = precond
    nonlinear = getattr(solvers, "nonlinear", None)
    if nonlinear is not None:
        nonlinear.preconditioner = precond

    # NewtonKrylov reads use_precond when it lazily builds the inner solver: fail loud now
    from tisolvers.linear.base import PreconditionerBase

    if nonlinear is not None and not isinstance(nonlinear.preconditioner, PreconditionerBase):
        raise RuntimeError(
            "ComponentFactory: hp_multigrid preconditioner was not assigned to "
            "nonlinear.preconditioner before the first step(); NewtonKrylov's cg "
            "branch would silently run unpreconditioned."
        )


def _build_cohesive_element(
    *,
    config: Any,
    sim: Any,
    mesh: Any,
    materials: dict[int, Any],
    ti_type: Any,
) -> None:
    """Build ``sim.cohesive_element`` when ``config.mesh.cohesive_block`` is set.

    Face provider from the block's ``2*nface`` columns (8 -> ``FaceQuad8``, 4 -> ``FaceQuad4``),
    quadrature ``config.mesh.cohesive_quadrature``, tangent form ``config.mesh.cohesive_tangent``;
    connectivity is bottom face then top face.
    A configured block that cannot be resolved, or has no ``CohesiveLaw``, raises
    (see lesson L028).
    """
    mesh_cfg = getattr(config, "mesh", None)
    block = getattr(mesh_cfg, "cohesive_block", None) if mesh_cfg is not None else None
    # a non-str block (mock config) means "not configured"; see lesson L028
    if not block or not isinstance(block, str):
        return

    el_dict = getattr(mesh, "El_dict", None)
    if not isinstance(el_dict, dict):
        el_dict = None

    # MeshFactory normally fills El_dict; fall back to mesh.surfaces, else fail loud
    # (see lesson L028).
    if el_dict is None or block not in el_dict:
        populate = getattr(mesh, "populate_cohesive_block", None)
        populated = bool(populate(block)) if callable(populate) else False
        el_dict = getattr(mesh, "El_dict", None)
        if not isinstance(el_dict, dict):
            el_dict = None
        if not populated or el_dict is None or block not in el_dict:
            surfaces = getattr(mesh, "surfaces", None) or {}
            raise RuntimeError(
                f"Cohesive run misconfigured: config.mesh.cohesive_block="
                f"{block!r} is set, but the block could not be resolved into "
                "mesh.El_dict and is not derivable from mesh.surfaces. "
                f"Searched mesh.El_dict keys="
                f"{sorted(el_dict.keys()) if isinstance(el_dict, dict) else None!r} "
                f"and mesh.surfaces keys={sorted(surfaces.keys())!r}. "
                "Author the cohesive interface as two coincident face sets "
                f"{block!r} (bottom) + {block + '_top'!r} (top), or provide a "
                "single pre-paired (n_elem, 2*nface) block named "
                f"{block!r}. Refusing to silently run bulk-only."
            )

    from ticonstit.Cohesive import CohesiveLaw

    cohesive_law = next((obj for obj in materials.values() if isinstance(obj, CohesiveLaw)), None)
    if cohesive_law is None:
        raise RuntimeError(
            f"Cohesive run misconfigured: config.mesh.cohesive_block={block!r} "
            "is set and the block resolved in mesh.El_dict, but no cohesive "
            "material (a ticonstit CohesiveLaw) was built by MaterialFactory. "
            "Add a Cohesive material to the config whose region covers the "
            "cohesive block. Refusing to silently run bulk-only."
        )

    # the cohesive face block must stay out of the bulk element types (else double-counted)
    bulk_et_names = getattr(mesh, "el_type_names", None)
    if bulk_et_names is not None and block in bulk_et_names:
        raise RuntimeError(
            f"Cohesive block {block!r} appears in mesh.el_type_names "
            f"({list(bulk_et_names)!r}); it must be excluded from the bulk "
            "DomainManager mat/phys-id assignment (it is a cohesive face block, "
            "not a bulk solid element). This indicates the mesh loader registered "
            "the cohesive block as a bulk volume type — fix the loader so the "
            "cohesive block stays out of el_type_names / NELM."
        )

    import numpy as np

    connectivity = np.asarray(el_dict[block]["connectivity"], dtype=np.int32)
    if connectivity.ndim != 2:
        raise RuntimeError(
            f"Cohesive block {block!r} connectivity must be 2-D "
            f"(n_elem, 2*nface); got ndim={connectivity.ndim}, "
            f"shape={connectivity.shape}."
        )
    n_elem, ncols = connectivity.shape
    if ncols % 2 != 0:
        raise RuntimeError(
            f"Cohesive block {block!r} connectivity has an odd column count "
            f"{ncols}; expected 2*nface (bottom-face nodes then top-face nodes)."
        )
    nface = ncols // 2

    from tifem.Ref_elements.face_elements import FaceQuad4, FaceQuad8

    quadrature = getattr(mesh_cfg, "cohesive_quadrature", "newton_cotes") or "newton_cotes"
    if nface == 8:
        face = FaceQuad8(rule=quadrature)
    elif nface == 4:
        face = FaceQuad4(rule=quadrature)
    else:
        raise RuntimeError(
            f"Cohesive block {block!r} has {nface} face nodes per face "
            f"(connectivity width {ncols}); only quad8 (nface=8) and quad4 "
            "(nface=4) cohesive faces are supported."
        )

    from tifem.Elements.CohesiveInterface import CohesiveInterface

    # workspace precision, else an f32 sim gets f64 cohesive fields (#446)
    tangent = getattr(mesh_cfg, "cohesive_tangent", "assembled")
    if not isinstance(tangent, str):
        # a mock config attribute means "not configured"
        tangent = "assembled"
    cohesive_element = CohesiveInterface(
        n_elem, face=face, law=cohesive_law, dtype=ti_type, tangent=tangent
    )
    cohesive_element.set_connectivity(connectivity)
    sim.cohesive_element = cohesive_element
    logger.info(
        "ComponentFactory: built CohesiveInterface for block %r "
        "(n_elem=%d, nface=%d, quadrature=%s).",
        block,
        n_elem,
        nface,
        quadrature,
    )


@dataclass
class ComponentSet:
    """Components of one simulation; ``fields`` is None until allocated."""

    element: Any
    mesh: Any
    materials: dict[int, Any]
    solvers: Any
    fe_operators: dict[str, Any]
    bc_context: Any
    time_bcs: list[Any] = field(default_factory=list)
    fields: Any = None


class ComponentFactory:
    """Run the individual factories in dependency order."""

    @staticmethod
    def build(
        config: SimConfig,
        sim: Any,
        *,
        mesh: Any | None = None,
        fields: Any | None = None,
    ) -> ComponentSet:
        """Build every component; a failing factory is re-raised as ``RuntimeError`` naming it.

        ``mesh`` / ``fields`` may be passed pre-built; otherwise the mesh is loaded from config.
        """
        import taichi as ti

        ti_type = ti.f64 if config.optimization.ti_type == "f64" else ti.f32

        # 1. Element
        try:
            from tifem.Sim_managers.factories.element_factory import ElementFactory

            mesh_selected = config.mesh.element_type == "mesh"
            if mesh_selected:
                if not getattr(sim, "element_blocks", None):
                    raise NotImplementedError(
                        "Mesh-selected elements require UnifiedSimManager's per-type field blocks"
                    )
                element = None
            else:
                element = ElementFactory.create(config.mesh, config.physics, ti_type=ti_type)
        except Exception as exc:
            raise RuntimeError(f"ElementFactory failed: {exc}") from exc

        # 2. Mesh
        try:
            if mesh is None:
                from tifem.Sim_managers.factories.mesh_factory import MeshFactory

                mesh = MeshFactory.create(config)
        except Exception as exc:
            raise RuntimeError(f"Mesh loading failed: {exc}") from exc

        # Standalone factory callers need the same element context as the manager.
        # Keep construction failures attributable to mesh loading; see lessons L20261111-a1dp
        # and L20261111-p037.
        if element is not None and not hasattr(sim, "element"):
            sim.element = element

        _mesh_supports_domains = (
            hasattr(mesh, "El_dict")
            and isinstance(getattr(mesh, "El_dict", None), dict)
            and hasattr(mesh, "NELM")
            and hasattr(mesh, "el_type_names")
            and hasattr(mesh, "build_domain_manager")
        )
        if _mesh_supports_domains:
            from tifem.Sim_managers.config.material_traits import validate_domain_material_routes

            # Whoever builds the domain manager validates its material routes; a manager-built
            # one was validated before field allocation.
            try:
                if getattr(mesh, "domain_manager", None) is None:
                    from tifem.Sim_managers.allocation.mat_phys_id_builder import (
                        build as build_mat_phys_ids,
                    )

                    mat_id, phys_id = build_mat_phys_ids(config, mesh)
                    options = getattr(config, "optimization", None)
                    mesh.build_domain_manager(
                        mat_id,
                        phys_id,
                        enable_permutation=getattr(options, "enable_permutation", True),
                        enable_morton_sort=getattr(options, "enable_morton_sort", True),
                    )
                    validate_domain_material_routes(config, mesh.domain_manager.domains)
                sim.domain_manager = mesh.domain_manager
            except Exception as exc:
                raise RuntimeError(f"Domain material validation failed: {exc}") from exc

        # 3. Materials
        try:
            from tifem.Sim_managers.factories.material_factory import MaterialFactory

            materials = MaterialFactory.create(config.materials, ti_type=ti_type)
        except Exception as exc:
            raise RuntimeError(f"MaterialFactory failed: {exc}") from exc

        # 3b. sim.Constit = first BULK law (integrators read sim.Constit.StressModel); cohesive
        #     laws, built first and co-keyed by id, are skipped.
        if materials:
            from ticonstit.Cohesive import CohesiveLaw

            first_bulk = next(
                (m for m in materials.values() if not isinstance(m, CohesiveLaw)),
                None,
            )
            if first_bulk is not None:
                sim.Constit = first_bulk
            sim._materials = materials

        boundary = getattr(config, "boundary_conditions", None)
        heat_flux = any(
            getattr(load, "type", None) == "heat_flux"
            for load in getattr(boundary, "loads", ()) or ()
        )

        radiation = any(
            getattr(load, "type", None) == "radiation"
            for load in getattr(boundary, "loads", ()) or ()
        )
        # ThermalBase rows use the original material-list indices stored at the Gauss points.
        physics = getattr(config, "physics", None)
        physics_thermal = getattr(physics, "thermal", None) if physics is not None else None
        _thermal_enabled = physics_thermal is not None and bool(physics_thermal.enabled)
        from tifem.Sim_managers.allocation.thermal_support import ThermalSupport

        thermal_support = getattr(fields, "thermal_support", None)
        if not isinstance(thermal_support, ThermalSupport):
            thermal_support = None
        checked_full_fourier = False
        checked_temperature_boundary = False
        regional_initialization = False
        if _thermal_enabled:
            from ticonstit.Thermal.ThermalBase import ThermalBase
            from tifem.Sim_managers.config.material_traits import supports_standalone_fourier
            from tifem.Sim_managers.config.schema import ConductivityTable, SimConfig

            if _mesh_supports_domains and isinstance(config, SimConfig):
                checked_temperature_boundary = supports_standalone_fourier(
                    config, heat_flux=heat_flux, prescribed_temperature=True
                )
                checked_full_fourier = thermal_support is None and (
                    checked_temperature_boundary
                    or supports_standalone_fourier(config, heat_flux=heat_flux, radiation=radiation)
                )
            from tifem.Sim_managers.config.loader import ConfigError

            phase_configs = list(enumerate(config.materials))
            if thermal_support is not None:
                active_phases = set(
                    sim.domain_manager.mat_id_orig[thermal_support.original_element_ids]
                )
                phase_configs = [(i, card) for i, card in phase_configs if i in active_phases]
            for _i, _mat_cfg in phase_configs:
                if _mat_cfg.Thermal is None:
                    _mat_id = getattr(_mat_cfg, "id", _i)
                    raise ConfigError(
                        f"Material {_i} (id={_mat_id}) has no Thermal block but "
                        f"thermal physics is enabled. Add a Thermal section with "
                        f"conductivity/specific_heat or disable thermal physics."
                    )
                if _mat_cfg.Thermal.conductivity is None:
                    _mat_id = getattr(_mat_cfg, "id", _i)
                    raise ConfigError(
                        f"Material {_i} (id={_mat_id}) Thermal block is missing "
                        f"'conductivity' but thermal physics is enabled. Set "
                        f"Thermal.conductivity explicitly — no silent default."
                    )
                # thermal needs a resolved density, not an Elastic block (HyperElastic cards)
                if _card_density(_mat_cfg) is None:
                    _mat_id = getattr(_mat_cfg, "id", _i)
                    raise ConfigError(
                        f"Material {_i} (id={_mat_id}) resolves no density from "
                        f"any source, but thermal physics requires rho. Set "
                        f"'rho' under the material's Physical block."
                    )
                if _card_specific_heat(_mat_cfg) is None:
                    _mat_id = getattr(_mat_cfg, "id", _i)
                    raise ConfigError(
                        f"Material {_i} (id={_mat_id}) resolves no specific heat "
                        f"from any source, but thermal physics requires cp. Set "
                        f"'cp' under the material's Physical block."
                    )

            regional_initialization = any(
                getattr(card.Thermal, "initial_temperature", None) is not None
                for card in config.materials
            )
            nphases = len(config.materials)
            table_entries = max(
                (
                    len(card.Thermal.conductivity.T)
                    for _, card in phase_configs
                    if isinstance(card.Thermal.conductivity, ConductivityTable)
                ),
                default=0,
            )
            if table_entries:
                from ticonstit.Thermal import FourierConduction

                constit_thermal = FourierConduction(
                    nphases=nphases, max_table_entries=table_entries, dtype=ti_type
                )
            else:
                constit_thermal = ThermalBase(nphases=nphases, dtype=ti_type)
            for _phase_idx, _mat_cfg in phase_configs:
                _t = _mat_cfg.Thermal
                assert _t is not None
                assert _t.conductivity is not None
                # rho / Cp from Physical first (Elastic.rho and Thermal.specific_heat are mirrors)
                _rho = _card_density(_mat_cfg)
                _Cp = _card_specific_heat(_mat_cfg)
                assert _rho is not None
                assert _Cp is not None
                _k = _t.conductivity
                if not isinstance(_k, ConductivityTable):
                    _k = float(_k)
                if (
                    thermal_support is not None
                    or regional_initialization
                    or heat_flux
                    or checked_full_fourier
                ) and (
                    (isinstance(_k, float) and not math.isfinite(_k))
                    or not 0.0 < _rho * _Cp < math.inf
                ):
                    raise ConfigError(
                        f"Active thermal material id={_mat_cfg.id} requires finite positive "
                        "conductivity and volumetric heat capacity."
                    )
                tau = float(_t.tau_relaxation or 0.0)
                if isinstance(_k, ConductivityTable):
                    constit_thermal.set_properties_from_dict(
                        _phase_idx,
                        {
                            "conductivity": _k.model_dump(),
                            "rho": _rho,
                            "specific_heat": _Cp,
                            "tau_relaxation": tau,
                        },
                    )
                else:
                    constit_thermal.set_properties(_phase_idx, _k, _rho, _Cp)
                    constit_thermal.tau_relaxation[_phase_idx] = tau
            sim.Constit_Thermal = constit_thermal

        # Material tables use original element order from the validated domain manager.
        if _mesh_supports_domains and materials:
            if not mesh_selected:
                # per-material K / mu / rho fields + mat_id_ti (ORIGINAL element order, list index
                # into config.materials) for the PF kernels; kept off the Taichi-free DomainManager
                try:
                    _populate_per_material_elastic_fields(
                        sim=sim,
                        config=config,
                        materials=materials,
                        ti_type=ti_type,
                    )
                except Exception as exc:
                    raise RuntimeError(f"Per-material elastic field wiring failed: {exc}") from exc

                # R_palette + orient_id; the mesh is parked on sim only for the cell_sets lookup
                _mesh_ref_set = False
                if not hasattr(sim, "_mesh_ref"):
                    sim._mesh_ref = mesh
                    _mesh_ref_set = True
                try:
                    _populate_orientation_fields(
                        sim=sim,
                        config=config,
                        ti_type=ti_type,
                    )
                except Exception as exc:
                    raise RuntimeError(f"Orientation field wiring failed: {exc}") from exc
                finally:
                    if _mesh_ref_set:
                        try:
                            del sim._mesh_ref
                        except AttributeError:
                            pass

            # constitutive groups + per-element parameter-row gather (reuses built materials)
            try:
                _populate_constit_param_fields(
                    sim=sim,
                    config=config,
                    materials=materials,
                    ti_type=ti_type,
                )
                from tifem.Mesh.DomainManager import DomainManager
                from tifem.Sim_managers.factories.domain_binding import build_domain_bindings

                if isinstance(sim.domain_manager, DomainManager):
                    sim.domain_bindings = build_domain_bindings(
                        sim=sim, config=config, materials=materials
                    )
            except Exception as exc:
                raise RuntimeError(
                    f"Constitutive-group / parameter-gather wiring failed: {exc}"
                ) from exc
        else:
            logger.debug(
                "ComponentFactory: skipping DomainManager build (mesh does not expose "
                "the El_dict/NELM/build_domain_manager contract or no materials "
                "were wired). sim.domain_manager will not be set."
            )
            # identity orientation keeps sim.R_palette / sim.orient_id always present
            try:
                _upload_identity_orientation(sim=sim, ti_type=ti_type, nelm=None)
            except Exception as exc:
                logger.debug(
                    "ComponentFactory: identity orientation upload failed "
                    "(likely no Taichi init yet): %s",
                    exc,
                )

        # Per-(element, GP) elastic stiffness fields (Elastic.model: field), filled with
        # C_voigt before any kernel compiles.
        try:
            _allocate_elastic_stiffness_fields(sim=sim, materials=materials, element=element)
        except Exception as exc:
            raise RuntimeError(f"Elastic stiffness-field allocation failed: {exc}") from exc

        # 3e. Cohesive interface element: built only when a CohesiveLaw material and
        #     config.mesh.cohesive_block are both present; otherwise None.
        sim.cohesive_element = None
        try:
            _build_cohesive_element(
                config=config, sim=sim, mesh=mesh, materials=materials, ti_type=ti_type
            )
        except Exception as exc:
            raise RuntimeError(f"Cohesive element wiring failed: {exc}") from exc

        # 4. Solvers
        nnodes = sim.Nnodes
        try:
            from tifem.Sim_managers.factories.solver_factory import SolverFactory

            phase_support = getattr(fields, "phase_support", None)
            ndof_damage = getattr(sim, "ndof_damage", None)
            if phase_support is not None:
                ndof_damage = phase_support.dofs.ndof
            thermal_layout = (
                {"ndof_thermal": thermal_support.dofs.ndof} if thermal_support is not None else {}
            )
            solvers = SolverFactory.create(
                config,
                nnodes=nnodes,
                dim=3,
                ndof_damage=ndof_damage,
                ti_type=ti_type,
                **thermal_layout,
            )
        except Exception as exc:
            raise RuntimeError(f"SolverFactory failed: {exc}") from exc

        # 5. FE operators
        try:
            from tifem.Sim_managers.factories.operator_factory import (
                FEOperatorFactory,
            )

            fe_operators = FEOperatorFactory.create(config, sim)
        except Exception as exc:
            raise RuntimeError(f"FEOperatorFactory failed: {exc}") from exc

        phase_op = fe_operators.get("phase_field")
        if (
            getattr(phase_op, "requires_converged_history", False) is True
            and config.solver.damage.phi_solver.preconditioner == "diagonal"
        ):
            solvers.damage.enable_device_diagonal_pcg()
            solvers.damage_preconditioner = phase_op.integrator.diagonal_preconditioner()

        # 5b. Replace the "diagonal_pending" sentinel by a tisolvers DiagonalPreconditioner
        #     over sim.GlobalDiag, now that sim and the operators exist.
        if solvers.preconditioner == "diagonal_pending":
            layouts = getattr(solvers, "layouts", None)
            mech_layout = layouts.get("mechanical") if isinstance(layouts, dict) else None
            if mech_layout is None:
                raise RuntimeError(
                    "ComponentFactory: solver.preconditioner='diagonal' was "
                    "requested but SolverFactory did not populate the "
                    "mechanical layout required to build the diagonal "
                    "preconditioner."
                )
            if not hasattr(sim, "GlobalDiag"):
                raise RuntimeError(
                    "ComponentFactory: solver.preconditioner='diagonal' was "
                    "requested but sim.GlobalDiag is missing. FieldAllocator "
                    "must allocate GlobalDiag before ComponentFactory.build."
                )

            from tisolvers.linear import DiagonalPreconditioner

            diag_precond = DiagonalPreconditioner(
                mech_layout,
                sim.GlobalDiag,
                eps=1.0e-10,
            )
            solvers.preconditioner = diag_precond

            nonlinear = getattr(solvers, "nonlinear", None)
            if nonlinear is not None:
                nonlinear.preconditioner = diag_precond

            # the Taichi-native fallback calls the linear solver directly, so FGMRES needs the
            # resolved diagonal on its own slot (else it silently runs unpreconditioned)
            mechanical_cfg = getattr(getattr(config, "solver", None), "mechanical", None)
            linear = getattr(solvers, "linear", None)
            if (
                getattr(mechanical_cfg, "linear_solver", None) == "fgmres"
                and linear is not None
                and callable(getattr(linear, "set_preconditioner", None))
                and getattr(linear, "_precond", None) is None
            ):
                linear.set_preconditioner(diag_precond)

        # block-Jacobi assembler callback: the integrator only exists now
        try:
            from tisolvers.linear import (
                BlockJacobiPreconditioner as _BlockJacobiPreconditioner,
            )
        except ImportError:  # pragma: no cover - tisolvers is a hard dep
            _BlockJacobiPreconditioner = None

        if _BlockJacobiPreconditioner is not None and isinstance(
            solvers.preconditioner, _BlockJacobiPreconditioner
        ):
            mech_op = fe_operators.get("mechanical")
            # the per-material grouped operator assembles the shared block diagonal itself
            integrator = getattr(mech_op, "integrator", None) or (
                mech_op if hasattr(mech_op, "assemble_block_jacobi") else None
            )
            if integrator is None or not hasattr(integrator, "assemble_block_jacobi"):
                raise RuntimeError(
                    "ComponentFactory: solver.preconditioner='block_jacobi' was "
                    "requested but the mechanical FE integrator does not expose "
                    "assemble_block_jacobi(D). This callback exists on "
                    "FE_integrator_Disp_{Elastic,Plastic,PF_Plastic,VPF}; "
                    "if you reach this from a different integrator, port the "
                    "assemble_block_jacobi wrapper there too."
                )
            solvers.preconditioner.set_assembler(integrator.assemble_block_jacobi)

        _wire_additive_schwarz_preconditioners(
            config=config,
            sim=sim,
            mesh=mesh,
            solvers=solvers,
            fe_operators=fe_operators,
        )

        # 6. BC context
        scalar_bc_context = None
        try:
            from tifem.Sim_managers.factories.bc_factory import BCContextFactory

            if heat_flux:
                if set(fe_operators) != {"thermal"}:
                    raise NotImplementedError("heat_flux requires a standalone thermal operator")
                bc_context, faces = BCContextFactory.create_heat_flux(
                    config, mesh, thermal_support, ti_type
                )
                thermal_op = fe_operators["thermal"]
                thermal_op.thermal_flux_integration = "exterior_quad4"
                thermal_op.thermal_flux_faces = faces
                time_bcs = []
            elif radiation:
                if not checked_full_fourier or set(fe_operators) != {"thermal"}:
                    raise NotImplementedError(
                        "Radiation requires a checked full standalone thermal operator"
                    )
                bc_context, faces = BCContextFactory.create_radiation(config, mesh, ti_type)
                fe_operators["thermal"].thermal_radiation_faces = faces
                time_bcs = []
            elif checked_temperature_boundary:
                if set(fe_operators) != {"thermal"}:
                    raise NotImplementedError(
                        "Prescribed temperature requires a standalone thermal operator"
                    )
                bc_context, fixed_values = BCContextFactory.create_prescribed_temperature(
                    config, mesh, thermal_support, ti_type
                )
                fe_operators["thermal"].held_temperature_values = fixed_values
                time_bcs = []
            else:
                bc_context, time_bcs = BCContextFactory.create(
                    config, mesh, nnodes=nnodes, dim=3, ti_type=ti_type
                )
                # This context's loads are nodal force vectors (traction, body force, follower
                # pressure); the scalar thermal and phase-field residuals must not assemble them.
                scalar_bc_context = dataclasses.replace(bc_context, loads=None, explicit_loads=None)
        except Exception as exc:
            raise RuntimeError(f"BCContextFactory failed: {exc}") from exc

        checked_coupling = (
            _thermal_enabled
            and thermal_support is None
            and _mesh_supports_domains
            and isinstance(config, SimConfig)
            and _supports_checked_grouped_fourier(config, sim, fe_operators)
        )
        if checked_coupling:
            free, bindings = BCContextFactory.resolve_held_displacement(config, mesh, nnodes)
            checked_coupling = nnodes > 0 and (
                free == 0 or (free == 1 and not regional_initialization)
            )
            if checked_coupling and free == 1:
                fe_operators["mechanical"].coupled_displacement_dirichlet = bindings

        if regional_initialization and config.physics.mechanics.enabled and not checked_coupling:
            raise NotImplementedError(
                "Thermal.initial_temperature in grouped mechanics–Fourier requires a bound "
                "PowerLaw/J2 owner per material and held displacement constraints covering all "
                "mechanical DOFs."
            )
        if checked_coupling or (checked_full_fourier and set(fe_operators) == {"thermal"}):
            from tifem.FE_integrators.FE_integrator_Thermal import ThermalIntegrator
            from tifem.Sim_managers.allocation.execution_storage import ExecutionStorageRegistry

            integrator = getattr(fe_operators["thermal"], "integrator", None)
            if isinstance(integrator, ThermalIntegrator):
                storage = ExecutionStorageRegistry.for_simulation(sim)
                integrator.bind_full_checked_trial(
                    storage.thermal_trial_scratch(nnodes, ti_type), positive_temperature=radiation
                )

        forward_euler_phase = (
            getattr(getattr(config.physics, "mechanics", None), "analysis_type", None)
            == "explicit_dynamic"
            and getattr(getattr(config.physics, "damage", None), "solver_approach", None)
            == "explicit"
        )
        for op_name, op in fe_operators.items():
            # Phase residuals must never consume the vector mechanics loads.
            if forward_euler_phase and op_name in {"phase_field", "phase_field_shear"}:
                continue
            # Owned spall uses natural scalar boundaries. See lesson L20261111-5rpk.
            if (
                op_name != "phase_field"
                or getattr(op, "requires_converged_history", False) is not True
            ):
                op.bc_context = (
                    scalar_bc_context
                    if op_name in _SCALAR_OPERATORS and scalar_bc_context is not None
                    else bc_context
                )

        _attach_prescribed_phase(config, sim, fields, fe_operators, bc_context)

        # 7b. hp_multigrid needs the BC mask and live Sim.Ktangent; it must be on
        #     nonlinear.preconditioner before the first step().
        if getattr(solvers, "preconditioner", None) == "hp_multigrid_pending":
            _wire_hp_multigrid_preconditioner(
                config=config,
                sim=sim,
                mesh=mesh,
                solvers=solvers,
                bc_context=bc_context,
                fe_operators=fe_operators,
            )

        return ComponentSet(
            element=element,
            mesh=mesh,
            materials=materials,
            solvers=solvers,
            fe_operators=fe_operators,
            bc_context=bc_context,
            time_bcs=time_bcs,
            fields=fields,
        )
