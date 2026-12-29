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
    # Absent field = ti.static guard folds to 1.0. A rank's piece takes its elements' entries of
    # the whole mesh's stream.
    run = vars(sim).get("parallel_run")
    _populate_yield_scale_field(
        sim=sim,
        config=config,
        ti_type=ti_type,
        mat_id_src=mat_id_src,
        nelm=nelm,
        global_element_ids=None if run is None else run.local.element_ids,
        global_elements=None if run is None else run.global_elements,
    )


# Clip bounds of the yield-scatter factor; lo > 0 keeps the scaled yield positive.
_YIELD_SCALE_LO: float = 0.05
_YIELD_SCALE_HI: float = 3.0
# Draws taken from the scatter stream at a time: 8 MB of doubles, whatever the mesh size.
_YIELD_DRAW_CHUNK: int = 1 << 20


def _yield_factors(
    *, seed: int | None, std: float, width: float, count: int, rows: Any = None
) -> Any:
    """The scatter factors of ``count`` elements drawn from ``default_rng(seed)`` in order.

    ``rows`` (ascending positions in the stream) returns only those factors. The whole stream is
    still drawn, in chunks: a NumPy generator gives the same doubles whether they are asked for
    in one call or in several, so an entry has the bits it has in the full array, and only
    ``rows`` and one chunk are held in memory.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    out = np.empty(count if rows is None else len(rows), dtype=np.float64)
    for start in range(0, count, _YIELD_DRAW_CHUNK):
        stop = min(start + _YIELD_DRAW_CHUNK, count)
        if width > 0.0:
            # uniform U[1 - w, 1 + w] (Zhang et al. 2023 sec. 4.1)
            factor = 1.0 + width * (2.0 * rng.random(stop - start) - 1.0)
        else:
            z = rng.standard_normal(stop - start)
            factor = np.clip(1.0 + std * z, _YIELD_SCALE_LO, _YIELD_SCALE_HI)
        if rows is None:
            out[start:stop] = factor
        else:
            first, last = np.searchsorted(rows, (start, stop))
            out[first:last] = factor[rows[first:last] - start]
    return out


def _populate_yield_scale_field(
    *,
    sim: Any,
    config: Any,
    ti_type: Any,
    mat_id_src: Any,
    nelm: int,
    global_element_ids: Any = None,
    global_elements: int | None = None,
) -> None:
    """Set ``sim.yield_scale_by_elem`` (ORIGINAL element order); left unset when no material scatters.

    ``global_element_ids`` (ascending) and ``global_elements`` are given on a rank's piece of a
    mesh: element ``e`` of the piece then gets the factor of global element
    ``global_element_ids[e]`` in the whole mesh's stream, bit for bit. One material card only,
    since the position of an element in its card's stream depends on the materials of the
    elements before it, which a piece does not hold.
    """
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
    if global_element_ids is not None and len(materials_cfg) != 1:
        raise ValueError("yield-scatter on a piece of a mesh needs exactly one material card")

    # One seeded RNG stream per material, traversed in original element order.
    yield_scale = np.ones(nelm, dtype=np.float64)
    for list_idx, mat_cfg in enumerate(materials_cfg):
        std = stds[list_idx]
        width = widths[list_idx]
        if std <= 0.0 and width <= 0.0:
            continue
        members = mat_idx == list_idx
        n_e = int(np.count_nonzero(members))
        if n_e == 0:
            continue
        rows = None
        if global_element_ids is not None:
            rows, n_e = np.asarray(global_element_ids, dtype=np.int64), int(global_elements)
        yield_scale[members] = _yield_factors(
            seed=getattr(mat_cfg, "yield_scatter_seed", None),
            std=std,
            width=width,
            count=n_e,
            rows=rows,
        )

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

    Regions map to elements through ``mesh.El_dict[et]["cell_sets"]``. With several cards that
    own elements, an element takes its orientation from its own card only: the assigned entry,
    entry 0 of that card's palette when no assignment covers it, and the identity when the card
    has no orientation; an assignment that reaches into another card's elements is refused.
    With one such card, uncovered elements get entry 0, which must then be the identity unless
    it is the only entry. Orientations of cards without elements are ignored. Without orientation
    blocks a one-entry identity palette is used.
    """
    import numpy as np
    import taichi as ti

    from ticonstit.orientation import OrientationPalette
    from tifem.Sim_managers.allocation.mat_phys_id_builder import ConfigError
    from tifem.Sim_managers.config.predicates import owner_indices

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
    owners = owner_indices(dm) if mesh is not None else None
    several_owners = owners is not None and len(owners) > 1
    region_elements = {}

    for material_index, mat_cfg in enumerate(cards):
        orientation = getattr(mat_cfg, "orientation", None)
        if orientation is None:
            continue
        if owners is not None and material_index not in owners:
            # Not used, but a wrong name in it is still an error. The card's own regions are
            # checked with the materials.
            for region_id in {r for a in orientation.assignments for r in a.regions}:
                if region_id not in mat_cfg.regions:
                    _orientation_region_elements(mesh, region_id)
            continue
        palette_offset = len(all_R_matrices)
        R_matrices = orientation.get_R_matrices()
        all_R_matrices.extend(R_matrices)
        assigned = np.zeros(nelm, dtype=bool)

        for assignment in orientation.assignments:
            orient_id_val = int(assignment.orient_id) + palette_offset
            for region_id in assignment.regions:
                if region_id not in region_elements:
                    region_elements[region_id] = _orientation_region_elements(mesh, region_id)
                elements = region_elements[region_id]
                if several_owners:
                    foreign = elements[dm.mat_id_orig[elements] != material_index]
                    if foreign.size:
                        raise ConfigError(
                            f"Material ID {mat_cfg.id} orientation assigns region {region_id}, "
                            f"including original element {foreign[0]} owned by another material"
                        )
                    for previous in np.unique(orient_id_by_elem[elements[assigned[elements]]]):
                        if not np.array_equal(
                            all_R_matrices[previous], all_R_matrices[orient_id_val]
                        ):
                            raise ConfigError(
                                f"Material ID {mat_cfg.id} has conflicting orientation "
                                f"assignments in region {region_id}"
                            )
                orient_id_by_elem[elements] = orient_id_val
                assigned[elements] = True
        if several_owners:
            orient_id_by_elem[(dm.mat_id_orig == material_index) & ~assigned] = palette_offset

    if not all_R_matrices:
        logger.debug(
            "ComponentFactory: no orientation block found; "
            "uploading identity palette (orient_id=0 for all elements)."
        )
        _upload_identity_orientation(sim=sim, ti_type=ti_type, nelm=nelm)
        return

    if several_owners and not np.array_equal(all_R_matrices[0], np.eye(3)):
        all_R_matrices.insert(0, np.eye(3))
        orient_id_by_elem[orient_id_by_elem >= 0] += 1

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


def _bound_bulk_law(config: Any, dm: Any, materials: dict) -> Any:
    """The law for ``sim.Constit``: the first bulk law whose card owns elements.

    The routes that bind one law read everything from it, the density of the adiabatic heating
    included, so it must not come from a card without elements. If the owners are unknown it is
    the first bulk law.
    """
    from ticonstit.Cohesive import CohesiveLaw
    from tifem.Sim_managers.config.predicates import owner_indices

    bulk = {key: law for key, law in materials.items() if not isinstance(law, CohesiveLaw)}
    owners = owner_indices(dm)
    if owners is not None:
        ids = {card.id for index, card in enumerate(config.materials) if index in owners}
        bulk = {key: law for key, law in bulk.items() if key in ids} or bulk
    return next(iter(bulk.values()), None)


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
    if not indices and region_id in (getattr(mesh, "empty_regions", None) or {}):
        return np.empty(0, dtype=np.int32)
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
    factors (``enable_hourglass_factored_tangent``) and so keeps it out of that field. Cohesive
    elements have their own connectivity and come from ``mech_op.cohesive_element_tangents()``.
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


def mechanical_constraint_mask(bc_context: Any) -> Any:
    """Host mask of the held mechanical DOFs (1 = constrained), or ``None`` without one.

    The Dirichlet mask, plus the velocity-prescribed DOFs that implicit dynamics holds
    through the displacement update. Copied once: a later Dirichlet release is not seen.
    """
    import numpy as np

    constraints = getattr(bc_context, "constraints", None)
    # BC mask (1 = constrained), flat node-major x dim
    mask_np = None
    if constraints is not None and getattr(constraints, "mask", None) is not None:
        mask_np = np.ascontiguousarray(constraints.mask.to_numpy())
    get_constraints = getattr(bc_context, "get_constraints", None)
    velocity = get_constraints("velocity") if callable(get_constraints) else None
    if getattr(velocity, "mask", None) is not None:
        held = velocity.mask.to_numpy() != 0
        mask_np = held if mask_np is None else (mask_np != 0) | held
        mask_np = np.ascontiguousarray(mask_np.astype(np.int8))
    return mask_np


def _wire_block_jacobi_on_ranks(
    *, config: Any, sim: Any, solvers: Any, bc_context: Any, mech_op: Any, run: Any
) -> None:
    """Block Jacobi of a decomposed run: ``BlockJacobiCholesky`` of the constrained blocks.

    The operator completes the nodal stiffness blocks over the ranks. The factor holds the
    constrained components as identity rows and, in implicit dynamics, the Newmark mass shift,
    whose factor ``MechanicalSubSolver`` sets for the time step it solves. It is positive
    definite by construction, so CG accepts it.

    ``preconditioner: block_jacobi_coarse`` adds the coarse correction of the rigid-body modes of
    every rank's piece (``PieceDeflatedPreconditioner``). Its operator is the product Newton
    solves with at that moment: the constrained tangent, in dynamics with the mass term.
    """
    import numpy as np
    import taichi as ti

    from tisolvers.linear import BlockJacobiCholesky

    free = ti.Vector.field(3, ti.f64, shape=(sim.Nnodes,))
    mask = mechanical_constraint_mask(bc_context)
    if mask is None:
        free.fill(1.0)
    else:
        free.from_numpy(1.0 - mask.astype(np.float64))
    dynamic = config.physics.mechanics.analysis_type == "implicit_dynamic"
    precond = BlockJacobiCholesky(
        solvers.layouts["mechanical"],
        selection=free,
        mass_lumped=sim.Mass if dynamic else None,
    )
    precond.set_assembler(mech_op.assemble_block_jacobi)
    nonlinear = solvers.nonlinear
    if config.solver.mechanical.preconditioner == "block_jacobi_coarse":
        from tifem.parallel.runtime import COARSE_VECTOR
        from tisolvers.linear import (
            PieceCoarseSpace,
            PieceDeflatedPreconditioner,
            rigid_body_modes,
        )

        def nodal_vector() -> Any:
            return ti.Vector.field(3, ti.f64, shape=(sim.Nnodes,))

        points = sim.position.to_numpy()
        space = nonlinear.space
        coarse = PieceCoarseSpace(
            apply_A=lambda y, x: nonlinear.jac_vec_product_user(y, x),
            make_field=nodal_vector,
            space=run.nodal_space() if space is None else space,
            modes=rigid_body_modes(points, len(points), 3),
            rank=run.ctx.rank,
            exchange=run.vector_exchange(COARSE_VECTOR),
            selection=free,
        )
        blocks = precond
        # Small strain keeps one elastic tangent for the whole run, and every coarse inverse costs
        # up to six tangent products per rank. In dynamics the mass factor is part of the operator.
        precond = PieceDeflatedPreconditioner(
            blocks,
            coarse=coarse,
            make_field=nodal_vector,
            revision_provider=lambda: (mech_op.tangent_revision, blocks.newmark_a1),
        )
    solvers.preconditioner = precond
    nonlinear.preconditioner = precond


def consistent_tangent_csr_provider(*, sim: Any, mesh: Any, mech_op: Any, mask: Any) -> Any:
    """Zero-argument provider of the constrained consistent tangent CSR of ``mech_op.apply_A``.

    Bulk element tangents (with a factored hourglass stiffness), the consistent cohesive
    element tangents and the full roller node blocks (``tangent_interface_parts``, whatever
    ``preconditioner_matrix`` says), and identity rows and columns on the ``mask`` DOFs:
    the matrix of the projected operator ``P K P + (I - P)`` the Newton and arc-length
    solves use. The pattern does not depend on the values (zeros are stored).

    Raises:
        NotImplementedError: the operator gives no consistent interface parts.
        MixedElementAssemblyError: the mesh mixes element vertex counts (first call).
    """
    from tifem.fe_operators.tangent_csr import assemble_global_tangent_csr

    parts_of = getattr(mech_op, "tangent_interface_parts", None)
    if not callable(parts_of):
        raise NotImplementedError(
            f"the mechanical operator {type(mech_op).__name__} gives no consistent interface "
            "parts (tangent_interface_parts); its assembled tangent is not available"
        )
    dim = int(getattr(sim, "dim", 3))
    nnodes = int(sim.Nnodes)

    def provider():
        parts = list(parts_of())
        return assemble_global_tangent_csr(
            mechanical_element_tangents(sim, mech_op),
            mesh.domain_manager,
            nnodes,
            dim,
            dirichlet_mask=mask,
            interface=parts or None,
        )

    return provider


def _wire_direct_solvers(
    *, config: Any, sim: Any, mesh: Any, solvers: Any, bc_context: Any, fe_operators: Any
) -> None:
    """Give the direct inner solvers of Newton and arc length the consistent tangent CSR.

    Experimental (``solver.mechanical.linear_solver: direct``). Refused here, before the
    provider is built, where the assembled tangent would not be the operator's: a
    mixed-element mesh, an operator without consistent interface parts. (A Dirichlet
    release, which the once-copied mask would miss, is refused by the schema.) On CUDA with
    the engine backend the values are built on the device instead of by the provider; see
    :func:`_select_direct_tangent_route`. With the thermal PDE or damage they are never
    built on the host there.

    The factors are kept while the operator's ``tangent_revision`` stands: it counts every
    assembly of the bulk, cohesive and load tangents, and the mask is fixed. An operator
    without one (grouped by material) is refactorised after every assembly.
    """
    from tifem.fe_operators.tangent_csr import MixedElementAssemblyError

    dm = mesh.domain_manager
    nverts = {int(dm.nverts_per_type[d.etype]) for d in dm.domains}
    if len(nverts) > 1:
        raise MixedElementAssemblyError(
            "solver.mechanical.linear_solver 'direct' assembles the tangent of one element "
            f"type; this mesh mixes vertex counts {sorted(nverts)}"
        )
    mech_op = (fe_operators or {}).get("mechanical")
    mask = mechanical_constraint_mask(bc_context)
    provider = consistent_tangent_csr_provider(sim=sim, mesh=mesh, mech_op=mech_op, mask=mask)
    revision = None
    if hasattr(mech_op, "tangent_revision"):

        def revision():
            return mech_op.tangent_revision

    inners = []
    for owner in (getattr(solvers, "nonlinear", None), getattr(solvers, "path", None)):
        inner = getattr(owner, "linear_solver", None)
        if owner is not None and getattr(type(inner), "IS_DIRECT", False):
            inner.set_csr_provider(provider, revision)
            inners.append(inner)
    physics = config.physics
    coupled = any(
        getattr(getattr(physics, name, None), "enabled", False) is True
        for name in ("thermal", "damage")
    )
    _select_direct_tangent_route(
        inners,
        host_values_on_cuda=not coupled,
        sim=sim,
        mech_op=mech_op,
        domain_manager=dm,
        nnodes=int(sim.Nnodes),
        dim=int(getattr(sim, "dim", 3)),
        dirichlet_mask=mask,
    )


def _select_direct_tangent_route(
    inners: list,
    *,
    sim: Any,
    mech_op: Any,
    domain_manager: Any,
    nnodes: int,
    dim: int,
    dirichlet_mask: Any,
    host_values_on_cuda: bool = True,
) -> str:
    """Choose where the direct solvers' matrix values are built; returns ``"device"`` or ``"host"``.

    ``"device"`` where the solvers' backend takes device values (NW Engine's cuDSS solver) and
    the active arch is CUDA: one ``DeviceTangentAssembly`` plan (CSR values only, consistent
    tangent) is built here from the host pattern, and each solver gets its own values array
    over it (``with_own_values``), which every refresh fills on the device and the engine
    factorises in place. Everywhere else (the Taichi LU on a CPU, the engine on a CPU) the
    host CSR provider stays, unchanged.

    On CUDA the device route is the only one taken for a model it covers. An engine without
    ``sparse.assemble_csr_values_into`` (or the ``tisolvers._nw_engine`` override
    ``"reference"``) keeps the host route, logged with the reason, or is refused with
    ``host_values_on_cuda=False``. A model the device fill cannot cover is refused by name
    rather than run on the host route.

    Raises:
        NotImplementedError: on CUDA with the engine backend, the engine has no assembly op
            and ``host_values_on_cuda`` is False, or the device fill cannot cover
            this model (a switchable mechanical operator, a tangent load without device
            nodal blocks, a ``Sim.Ktangent`` that is not an f64 ``(NELM, nd, nd)`` field, or
            a plan the assembly refuses).
    """
    import taichi as ti

    from tifem.fe_operators.tangent_device import (
        CSR_ASSEMBLY_OPERATIONS,
        QUALIFIED,
        device_tangent_assembly_available,
        device_tangent_assembly_for,
        device_tangent_assembly_path,
    )
    from tisolvers.linear import sparse_direct
    from tisolvers.linear.engine_rap import engine_path

    if not inners:
        return "host"
    on_device = all(
        getattr(inner.backend, "accepts_device_values", False) for inner in inners
    ) and (sparse_direct._current_arch() == ti.cuda)
    if not on_device:
        return "host"
    _path, reason = engine_path(
        CSR_ASSEMBLY_OPERATIONS, QUALIFIED, ti.f64, device_tangent_assembly_available(bsr=False)
    )
    if reason is not None:
        if not host_values_on_cuda:
            raise NotImplementedError(
                "solver.mechanical.linear_solver 'direct' on CUDA with physics.thermal or "
                f"physics.damage builds the tangent values on the device only: {reason}. Run it "
                "on the CPU backend, or use a Krylov linear_solver."
            )
        logger.warning(
            "linear_solver 'direct': the tangent values are built on the host and uploaded at "
            "every refresh (%s).",
            reason,
        )
        return "host"
    refusal = (
        "solver.mechanical.linear_solver 'direct' on CUDA builds the tangent values on the "
        "device, which does not cover this model: {}. Run it on the CPU backend, or use "
        "gmres or fgmres."
    )
    reason = device_tangent_assembly_path(
        sim, mech_op, domain_manager, ti.f64, bsr=False, consistent=True
    )[1]
    if reason is not None:
        raise NotImplementedError(refusal.format(reason))
    try:
        plan = device_tangent_assembly_for(
            sim,
            mech_op,
            domain_manager,
            nnodes,
            dim,
            dirichlet_mask=dirichlet_mask,
            consistent=True,
            bsr=False,
        )
    except ValueError as exc:
        raise NotImplementedError(refusal.format(exc)) from exc
    for k, inner in enumerate(inners):
        inner.set_device_source(plan if k == 0 else plan.with_own_values())
    logger.info("linear_solver 'direct': device tangent values (engine assembly, cuDSS in place).")
    return "device"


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

    mask_np = mechanical_constraint_mask(bc_context)

    mech_op = (fe_operators or {}).get("mechanical")

    interface_parts = getattr(mech_op, "preconditioner_interface_parts", None)
    cohesive_tangents = getattr(mech_op, "cohesive_element_tangents", None)
    load_blocks = getattr(mech_op, "load_tangent_node_blocks", None)

    def _csr_provider():
        """Live Dirichlet-constrained global tangent CSR (float64): bulk, cohesive and rollers.

        Pulled when the tangent revision changes. The pattern keeps the zero entries of the
        cohesive elements and of roller candidates out of contact (their blocks lie on nodal
        diagonal blocks the bulk stores anyway), so a change of opening, damage, contact set
        or roller position refreshes the hierarchy without rebuilding it.
        """
        if callable(interface_parts):
            # The operator picks the form (consistent or secant, see preconditioner_matrix).
            parts = list(interface_parts())
        else:
            parts = [
                part
                for part in (
                    cohesive_tangents() if callable(cohesive_tangents) else None,
                    load_blocks() if callable(load_blocks) else None,
                )
                if part is not None
            ]
        return assemble_global_tangent_csr(
            mechanical_element_tangents(sim, mech_op),
            mesh.domain_manager,
            nnodes,
            dim,
            dirichlet_mask=mask_np,
            interface=parts or None,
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
        smoother_steps=int(getattr(opts, "smoother_steps", 1)),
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

    _select_hp_multigrid_refresh_route(
        precond,
        getattr(opts, "refresh_route", "auto"),
        sim=sim,
        mech_op=mech_op,
        domain_manager=mesh.domain_manager,
        nnodes=nnodes,
        dim=dim,
        dirichlet_mask=mask_np,
    )

    # one instance in every slot so the per-Newton assemble() refresh reaches the inner solve
    solvers.preconditioner = precond
    nonlinear = getattr(solvers, "nonlinear", None)
    if nonlinear is not None:
        nonlinear.preconditioner = precond
    path_solver = getattr(solvers, "path", None)
    if path_solver is not None:
        path_solver.preconditioner = precond

    # NewtonKrylov reads use_precond when it lazily builds the inner solver: fail loud now
    from tisolvers.linear.base import PreconditionerBase

    if nonlinear is not None and not isinstance(nonlinear.preconditioner, PreconditionerBase):
        raise RuntimeError(
            "ComponentFactory: hp_multigrid preconditioner was not assigned to "
            "nonlinear.preconditioner before the first step(); NewtonKrylov's cg "
            "branch would silently run unpreconditioned."
        )


def _select_hp_multigrid_refresh_route(
    precond: Any,
    route: str,
    *,
    sim: Any,
    mech_op: Any,
    domain_manager: Any,
    nnodes: int,
    dim: int,
    dirichlet_mask: Any,
) -> str:
    """Choose how the hp_multigrid preconditioner refreshes; returns ``"device"`` or ``"host"``.

    The device route assembles the constrained tangent on the device
    (``tifem.fe_operators.tangent_device``) and computes the coarse operators with the engine
    SpGEMM (``tisolvers.linear.engine_rap``). It is taken when ``route`` is ``"auto"``, both
    engine paths are selected for the preconditioner's dtype on the current backend (see
    ``tisolvers._nw_engine``), the model is supported, and the device plan builds. Otherwise
    the host route stays: the host CSR from ``csr_provider`` and ``TaichiRAPNumericRefresh``,
    whose ``last_fallback_reason`` records why. The choice is made once, here, before the
    first solve, and logged once. Errors during a refresh on the device route (a nonzero
    engine status, a nonfinite tangent) raise; they never switch routes.
    """
    from tifem.fe_operators.tangent_device import (
        device_tangent_assembly_for,
        device_tangent_assembly_path,
    )
    from tisolvers.linear import EngineSpGEMMNumericRefresh, TaichiRAPNumericRefresh
    from tisolvers.linear.engine_rap import refresh_path

    if route == "host":
        reason = "hp_multigrid.refresh_route is 'host'"
    else:
        reason = (
            refresh_path(precond.dtype)[1]
            or device_tangent_assembly_path(sim, mech_op, domain_manager, precond.dtype)[1]
        )
    if reason is None:
        try:
            plan = device_tangent_assembly_for(
                sim, mech_op, domain_manager, nnodes, dim, dirichlet_mask=dirichlet_mask
            )
        except ValueError as exc:
            reason = f"the device tangent assembly refused this model: {exc}"
    if reason is not None:
        backend = TaichiRAPNumericRefresh()
        backend.last_fallback_reason = reason
        precond.set_numeric_backend(backend)
        precond.set_device_fine_source(None)
        logger.info("hp_multigrid: host refresh route (%s).", reason)
        return "host"
    precond.set_numeric_backend(EngineSpGEMMNumericRefresh())
    precond.set_device_fine_source(plan)
    logger.info("hp_multigrid: device refresh route (engine tangent assembly and SpGEMM).")
    return "device"


def cohesive_law_cards(materials: dict[int, Any]) -> list[tuple[int, Any]]:
    """``(card id, law)`` of every cohesive law in ``materials``, in the order they were built.

    A cohesive interface runs with the first. The interface element and the checkpoint layout
    both read the cards from here, so they agree on which one that is.
    """
    from ticonstit.Cohesive import CohesiveLaw

    return [(card, law) for card, law in materials.items() if isinstance(law, CohesiveLaw)]


def _build_cohesive_element(
    *,
    config: Any,
    sim: Any,
    mesh: Any,
    materials: dict[int, Any],
    ti_type: Any,
) -> None:
    """Build ``sim.cohesive_element`` from ``config.mesh.cohesive_block`` and ``precrack_block``.

    Face provider from the block's ``2*nface`` columns (8 -> ``FaceQuad8``, 4 -> ``FaceQuad4``),
    quadrature ``config.mesh.cohesive_quadrature``, tangent form ``config.mesh.cohesive_tangent``
    and variant ``config.mesh.cohesive_tangent_variant``; connectivity is bottom face then top face.
    The rows of ``cohesive_block`` (intact) come first; the rows of ``precrack_block`` follow in
    the same element and start fully failed. Either block may be given alone: with
    ``precrack_block`` only, every row starts failed.
    A configured block that cannot be resolved, or has no ``CohesiveLaw``, raises
    (see lesson L028). So does a face that both blocks list. With several cohesive cards the
    interface takes the first one built.
    """
    from tifem.Sim_managers.config.predicates import cohesive_block_names

    mesh_cfg = getattr(config, "mesh", None)
    # (config key, block name) of each configured block, intact first. A non-str value (mock
    # config) means "not configured"; see lesson L028
    named = cohesive_block_names(mesh_cfg)
    if not named:
        return
    block = named[0][1]
    precrack_block = dict(named).get("precrack_block")

    # MeshFactory normally fills El_dict; fall back to mesh.surfaces, else fail loud
    # (see lesson L028).
    for key, name in named:
        el_dict = getattr(mesh, "El_dict", None)
        if not isinstance(el_dict, dict):
            el_dict = None
        if el_dict is not None and name in el_dict:
            continue
        populate = getattr(mesh, "populate_cohesive_block", None)
        populated = bool(populate(name)) if callable(populate) else False
        el_dict = getattr(mesh, "El_dict", None)
        if not isinstance(el_dict, dict):
            el_dict = None
        if not populated or el_dict is None or name not in el_dict:
            surfaces = getattr(mesh, "surfaces", None) or {}
            raise RuntimeError(
                f"Cohesive run misconfigured: config.mesh.{key}="
                f"{name!r} is set, but the block could not be resolved into "
                "mesh.El_dict and is not derivable from mesh.surfaces. "
                f"Searched mesh.El_dict keys="
                f"{sorted(el_dict.keys()) if isinstance(el_dict, dict) else None!r} "
                f"and mesh.surfaces keys={sorted(surfaces.keys())!r}. "
                "Author the cohesive interface as two coincident face sets "
                f"{name!r} (bottom) + {name + '_top'!r} (top), or provide a "
                "single pre-paired (n_elem, 2*nface) block named "
                f"{name!r}. Refusing to silently run bulk-only."
            )
    el_dict = mesh.El_dict

    laws = cohesive_law_cards(materials)
    if not laws:
        raise RuntimeError(
            f"Cohesive run misconfigured: config.mesh.{named[0][0]}={block!r} "
            "is set and the block resolved in mesh.El_dict, but no cohesive "
            "material (a ticonstit CohesiveLaw) was built by MaterialFactory. "
            "Add a Cohesive material to the config whose region covers the "
            "cohesive block. Refusing to silently run bulk-only."
        )
    # The interface element applies one law to all its faces: the first cohesive card built
    # (MaterialFactory builds them in deck order).
    law_card, cohesive_law = laws[0]
    if len(laws) > 1:
        logger.warning(
            "ComponentFactory: the deck has cohesive material cards with ids %s; the cohesive "
            "interface runs with card %s, the first in deck order.",
            sorted(card for card, _ in laws),
            law_card,
        )

    import numpy as np

    # the cohesive face blocks must stay out of the bulk element types (else double-counted)
    bulk_et_names = getattr(mesh, "el_type_names", None)
    blocks = []
    n_intact = 0
    for key, name in named:
        if bulk_et_names is not None and name in bulk_et_names:
            raise RuntimeError(
                f"Cohesive block {name!r} appears in mesh.el_type_names "
                f"({list(bulk_et_names)!r}); it must be excluded from the bulk "
                "DomainManager mat/phys-id assignment (it is a cohesive face block, "
                "not a bulk solid element). This indicates the mesh loader registered "
                "the cohesive block as a bulk volume type — fix the loader so the "
                "cohesive block stays out of el_type_names / NELM."
            )
        rows = np.asarray(el_dict[name]["connectivity"], dtype=np.int32)
        if rows.ndim != 2:
            raise RuntimeError(
                f"Cohesive block {name!r} connectivity must be 2-D "
                f"(n_elem, 2*nface); got ndim={rows.ndim}, "
                f"shape={rows.shape}."
            )
        if rows.shape[1] % 2 != 0:
            raise RuntimeError(
                f"Cohesive block {name!r} connectivity has an odd column count "
                f"{rows.shape[1]}; expected 2*nface (bottom-face nodes then top-face nodes)."
            )
        if key == "cohesive_block":
            n_intact = rows.shape[0]
        blocks.append(rows)

    # One element holds both blocks: the intact rows first, then the pre-cracked rows. A block
    # without faces adds no rows, so its column count is not compared.
    filled = [rows for rows in blocks if rows.shape[0] > 0]
    if not filled:
        raise RuntimeError(
            "Cohesive run misconfigured: "
            + " and ".join(f"config.mesh.{key}={name!r}" for key, name in named)
            + " resolved to no faces; a cohesive interface needs at least one."
        )
    if len(filled) == 2 and filled[1].shape[1] != filled[0].shape[1]:
        raise RuntimeError(
            f"Cohesive block {block!r} has {filled[0].shape[1] // 2} nodes per face and "
            f"pre-crack block {precrack_block!r} has {filled[1].shape[1] // 2}; the two blocks "
            "share one cohesive element and must have the same face type."
        )
    if len(filled) == 2:
        # A face listed in both blocks would be assembled twice: bonded by its intact row in
        # tension and carrying the compression penalty twice. Coincident top and bottom nodes
        # make the node set of a face pair unique, whatever the order it is written in.
        per_block = [np.unique(np.sort(pairs, axis=1), axis=0) for pairs in filled]
        pairs, counts = np.unique(np.concatenate(per_block, axis=0), axis=0, return_counts=True)
        shared = pairs[counts > 1]
        if shared.shape[0] > 0:
            raise RuntimeError(
                f"Cohesive run misconfigured: {shared.shape[0]} face pair(s) are listed in both "
                f"config.mesh.cohesive_block={block!r} and config.mesh.precrack_block="
                f"{precrack_block!r} (first: nodes {shared[0].tolist()}). A face is either "
                "intact or pre-cracked; remove it from one of the two blocks."
            )
    connectivity = np.concatenate(filled, axis=0)
    n_elem, ncols = connectivity.shape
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
    variant = getattr(mesh_cfg, "cohesive_tangent_variant", "symmetric")
    if not isinstance(variant, str):
        variant = "symmetric"
    # Regions of the interface (mesh.cohesive_regions): per-element law parameters and start
    # damage. Without the key nothing below changes: no parameter table, no seeds.
    regions = getattr(mesh_cfg, "cohesive_regions", None)
    resolved = None
    if isinstance(regions, list) and regions:
        from tifem.Sim_managers.factories.cohesive_regions import resolve_regions

        resolved = resolve_regions(
            regions,
            law=cohesive_law,
            connectivity=connectivity,
            coords=np.asarray(mesh.XYZnp, dtype=np.float64),
            surfaces=getattr(mesh, "surfaces", None) or {},
            point_sets=getattr(mesh, "point_sets", None) or {},
            precracked_rows=np.arange(n_intact, n_elem),
            mixed_surfaces=getattr(mesh, "mixed_surfaces", None) or {},
        )
    cohesive_element = CohesiveInterface(
        n_elem,
        face=face,
        law=cohesive_law,
        dtype=ti_type,
        tangent=tangent,
        point_params=None if resolved is None else resolved.point_params,
        tangent_variant=variant,
    )
    cohesive_element.set_connectivity(connectivity)
    if n_elem > n_intact:
        cohesive_element.seed_failed(np.arange(n_intact, n_elem))
    if resolved is not None:
        # The same seeding as the pre-crack block: damage in the committed and trial history.
        for rows, damage in resolved.damage_seeds:
            cohesive_element.seed_damage(rows, damage)
        cohesive_element.region_rows = resolved.rows_by_region
        cohesive_element.region_param_rows = resolved.param_rows_by_region
    sim.cohesive_element = cohesive_element
    logger.info(
        "ComponentFactory: built CohesiveInterface for %s (n_elem=%d, nface=%d, quadrature=%s).",
        " and ".join(f"block {name!r}" for _, name in named),
        n_elem,
        nface,
        quadrature,
    )
    if precrack_block is not None:
        logger.info(
            "ComponentFactory: the last %d cohesive elements (block %r) start fully failed.",
            n_elem - n_intact,
            precrack_block,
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
                element = ElementFactory.for_config(config, ti_type=ti_type)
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
            from tifem.Sim_managers.factories.material_factory import (
                MaterialFactory,
                gtn_material_options,
            )

            materials = MaterialFactory.create(
                config.materials, ti_type=ti_type, **gtn_material_options(config)
            )
        except Exception as exc:
            raise RuntimeError(f"MaterialFactory failed: {exc}") from exc

        # 3b. sim.Constit: the law that integrators without per-card laws read.
        if materials:
            bound = _bound_bulk_law(config, getattr(sim, "domain_manager", None), materials)
            if bound is not None:
                sim.Constit = bound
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
        #     config.mesh.cohesive_block or precrack_block are present; otherwise None.
        sim.cohesive_element = None
        try:
            _build_cohesive_element(
                config=config, sim=sim, mesh=mesh, materials=materials, ti_type=ti_type
            )
        except Exception as exc:
            raise RuntimeError(f"Cohesive element wiring failed: {exc}") from exc

        # 4. Solvers
        nnodes = sim.Nnodes
        run = vars(sim).get("parallel_run")
        space = None if run is None else run.solver_space()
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
                **({} if space is None else {"space": space, "damage_space": run.damage_space()}),
            )
        except Exception as exc:
            raise RuntimeError(f"SolverFactory failed: {exc}") from exc

        # 5. FE operators
        try:
            from tifem.Sim_managers.factories.operator_factory import (
                FEOperatorFactory,
            )

            fe_operators = FEOperatorFactory.create(config, sim)
            if space is not None:
                # Before the strategy exists: it reads the operator's failure flags once.
                run.bind_operator(fe_operators["mechanical"], fe_operators.get("phase_field"))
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
            path_solver = getattr(solvers, "path", None)
            if path_solver is not None:
                path_solver.preconditioner = diag_precond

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
            # The operator's own scatter adds the cohesive and roller blocks to the bulk ones.
            assembler = getattr(mech_op, "assemble_block_jacobi", None)
            solvers.preconditioner.set_assembler(assembler or integrator.assemble_block_jacobi)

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
            from tifem.Sim_managers.factories.bc_factory import (
                BCContextFactory,
                bind_face_pressure_loads,
                end_pressure_with_eroded_elements,
            )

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
                end_pressure_with_eroded_elements(bc_context, fe_operators.get("mechanical"))
                bind_face_pressure_loads(bc_context, sim)
                # This context's loads are nodal force vectors (traction, body force, follower
                # pressure); the scalar thermal and phase-field residuals must not assemble them.
                scalar_bc_context = dataclasses.replace(bc_context, loads=None, explicit_loads=None)
        except Exception as exc:
            raise RuntimeError(f"BCContextFactory failed: {exc}") from exc

        # 6b. Rollers: an external load with a tangent, built here because it binds sim fields.
        try:
            from tifem.Sim_managers.factories.contact_factory import build_rollers

            rollers = build_rollers(config, mesh, sim, ti_type)
        except Exception as exc:
            raise RuntimeError(f"Roller contact wiring failed: {exc}") from exc
        if rollers is not None:
            if bc_context.loads:
                bc_context.loads.append(rollers)
            else:
                bc_context.loads = [rollers]
            # Under path following lambda sets the amplitudes; the time updater would reset them.
            if getattr(config.solver, "path", "none") != "arc_length":
                time_bcs.append(rollers)
        sim.rollers = rollers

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

        if space is not None:
            if bc_context.constraints is None:
                # A piece that no condition touches takes the same steps as its peers.
                from tifem.bc_loads import DirichletNodesVector

                bc_context.constraints = DirichletNodesVector(
                    ti.Vector.field(3, ti.i8, shape=(nnodes,)),
                    ti.Vector.field(3, ti_type, shape=(nnodes,)),
                    name="dirichlet_displacement",
                )
        if solvers.preconditioner == "block_jacobi_pending":
            _wire_block_jacobi_on_ranks(
                config=config,
                sim=sim,
                solvers=solvers,
                bc_context=bc_context,
                mech_op=fe_operators["mechanical"],
                run=run,
            )

        # 7a. A direct inner solve needs the BC mask and the live consistent tangent.
        if getattr(solvers, "direct", False) is True:
            _wire_direct_solvers(
                config=config,
                sim=sim,
                mesh=mesh,
                solvers=solvers,
                bc_context=bc_context,
                fe_operators=fe_operators,
            )

        if getattr(config.physics, "coupling_mode", None) == "monolithic":
            from tifem.Sim_managers.factories.monolithic_factory import build_monolithic_solver

            solvers.monolithic = build_monolithic_solver(
                config=config, sim=sim, mesh=mesh, fe_operators=fe_operators, bc_context=bc_context
            )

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
