"""``MaterialFactory``: build ticonstit constitutive objects from material configs.

Also ``build_constitutive_groups``, the host-side partition of bulk elements into one compiled
constitutive block per signature. No constitutive logic lives here (INV-IMP-4).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import taichi as ti

if TYPE_CHECKING:
    from ticonstit.constitutive_palette import ConstitutiveSignature
    from tifem.Sim_managers.config.schema import MaterialConfig


def _material_config_to_dict(mat: MaterialConfig) -> dict[str, Any]:
    """Dump a ``MaterialConfig`` (``exclude_none``) to the raw dict ``Mat_Obj_builder`` expects."""
    d = mat.model_dump(exclude_none=True)
    # A generated law's Plastic block repeats the law name as ``law``; the builder resolves
    # the law from ``type`` and the law reads only its own parameters.
    if isinstance(d.get("Plastic"), dict):
        d["Plastic"].pop("law", None)
    if mat.GTN is not None and mat.Behaviour is not None:
        # The generalized law refuses GTN keys it does not know. The schema writes this one into
        # every card, so only a value the user changed goes on to be refused.
        default = type(mat.GTN).model_fields["coalescence_drop_strain"].default
        if mat.GTN.coalescence_drop_strain == default:
            d["GTN"].pop("coalescence_drop_strain", None)
    if "Thermal" in d:
        thermal = d["Thermal"]
        thermal.pop("initial_temperature", None)
        if isinstance(thermal.get("conductivity"), dict):
            thermal.pop("conductivity")
    # SM_factory reads material["Thermal"] unconditionally: synthesize it from ``Physical``
    # here (ticonstit must not know ``Physical``, INV-DG-1), only when a cp is present so a
    # card with no cp still fails loudly instead of yielding Cp = 0 -> NaN heating.
    if "Thermal" not in d:
        physical = d.get("Physical") or {}
        synthesized = {
            key: physical[src]
            for key, src in (("specific_heat", "cp"), ("QT_factor", "taylor_quinney"))
            if physical.get(src) is not None
        }
        if synthesized:
            d["Thermal"] = synthesized
    if "PF_model" in d and d["PF_model"] is not None:
        pf = d["PF_model"]
        pf.pop("explicit_time_viscosity", None)
        if "params" in pf and pf["params"] is not None:
            pf["params"] = dict(pf["params"])
    # EOS -> {"eos_type": ..., "params": {rho0, C0, S1, ...}, "energy": ...}; the schema's gamma0 is
    # ticonstit's Gamma0 (the other keys share their spelling).
    if "EOS" in d and d["EOS"] is not None:
        eos_raw = d["EOS"]
        eos_type = eos_raw.pop("eos_type", "Gruneisen")
        energy = eos_raw.pop("energy", "plastic_work")
        if "gamma0" in eos_raw:
            eos_raw["Gamma0"] = eos_raw.pop("gamma0")
        d["EOS"] = {"eos_type": eos_type, "params": eos_raw, "energy": energy}
    # CohesiveParams calls it "law"; the builder key is "law_kind".
    if "Cohesive" in d and d["Cohesive"] is not None:
        coh = d["Cohesive"]
        if "law" in coh:
            coh["law_kind"] = coh.pop("law")
    return d


def build_user_law(mat: MaterialConfig, ti_type: Any = ti.f64) -> Any:
    """Resolve a ``type: Law`` card against its registered spec and build the law.

    The card was checked at validation; a problem found here is raised as ``ValueError``.
    """
    from ticonstit import registry
    from ticonstit.user_law import UserLawError

    if ti_type != ti.f64:
        raise ValueError(f"materials[id={mat.id}]: a Law card runs in f64 only")
    rho = mat.Physical.rho if mat.Physical is not None else None
    if rho is None:
        rho = getattr(mat.Elastic, "rho", None)
    physical = {"rho": rho}
    if mat.Physical is not None and mat.Physical.cp is not None:
        physical["cp"] = mat.Physical.cp
    try:
        spec = registry.get_law(mat.Law.name)
        resolved = spec.resolve(
            {"E": mat.Elastic.E, "nu": mat.Elastic.nu}, physical, mat.Law.params, "f64"
        )
        return spec.build(resolved, ti.f64)
    except UserLawError as exc:
        raise ValueError(f"materials[id={mat.id}]: {exc}") from exc


def user_law_record(material_id: int, resolved: Any) -> dict[str, Any]:
    """What ``run_metadata.json`` says about one Law card: name, version, contract and resolved
    parameters, and for a law from an installed package its ``provenance``."""
    record = {
        "material_id": material_id,
        "name": resolved.name,
        "version": resolved.version,
        "contract": resolved.contract,
        "params": dict(resolved.params),
    }
    if resolved.provenance is not None:
        record["provenance"] = resolved.provenance.as_dict()
    return record


def gtn_material_options(config: Any) -> dict[str, Any]:
    """``MaterialFactory.create`` keywords that follow from the analysis, for a deck with GTN cards.

    An explicit step removes a coalesced point with its own force ramp, and the law keeps the
    point frozen meanwhile. The implicit routes remove nothing, so there the law lets the point
    flow on the limit yield surface, whose strength drops to almost nothing over
    ``GTN.coalescence_drop_strain``. Empty when the defaults apply.
    """
    if not any(getattr(card, "GTN", None) is not None for card in config.materials or ()):
        return {}
    mechanics = getattr(getattr(config, "physics", None), "mechanics", None)
    if getattr(mechanics, "analysis_type", None) not in ("quasi_static", "implicit_dynamic"):
        return {}
    return {"gtn_coalesced_response": "limit_surface"}


class MaterialFactory:
    """Build constitutive objects through ``ticonstit.Mat_Obj_builder.build_materials``.

    HyperElastic and Cohesive materials use ``family=``; EVP/JC (optional EOS/GTN) leave it
    to ``build_materials`` to infer.
    """

    @staticmethod
    def create(
        materials: list[MaterialConfig],
        ti_type: Any = ti.f64,
        is_eng: int = 2,
        stress_update_flag: str = "Closest_Point_Projection",
        use_is: bool = False,
        gtn_coalesced_response: str = "frozen",
    ) -> dict[int, Any]:
        """Return ``{material_id: constitutive object}``; ``ValueError`` on duplicate ids.

        ``is_eng``: 2 = tensorial strain (default), 1 = engineering. ``gtn_coalesced_response``:
        see :func:`gtn_material_options`.
        """
        ids = [m.id for m in materials]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate material IDs: {ids}")

        # cohesive laws are traction-separation laws, never part of a StressModel partition
        from tifem.Sim_managers.config.predicates import is_user_law_card

        hyperelastic_mats: list[MaterialConfig] = []
        cohesive_mats: list[MaterialConfig] = []
        evp_mats: list[MaterialConfig] = []
        result: dict[int, Any] = {}
        for m in materials:
            if is_user_law_card(m):
                # never part of the EVP_Uni partition
                result[m.id] = build_user_law(m, ti_type)
            elif m.HyperElastic is not None:
                hyperelastic_mats.append(m)
            elif m.Cohesive is not None:
                cohesive_mats.append(m)
            else:
                evp_mats.append(m)

        if hyperelastic_mats:
            raw_he = [_material_config_to_dict(m) for m in hyperelastic_mats]
            from ticonstit.Mat_Obj_builder import build_materials

            # Laws are built in the MATERIAL frame; the integrator rotates by R_palette[orient_id[e]],
            # so passing an orientation here would apply R twice. ti_type keeps f32 sims f32 (#768).
            result.update(build_materials(raw_he, family="hyperelastic", ti_type=ti_type))

        # Cohesive laws are keyed by material id with the bulk objects (tell apart with isinstance CohesiveLaw).
        if cohesive_mats:
            raw_coh = [_material_config_to_dict(m) for m in cohesive_mats]
            from ticonstit.Mat_Obj_builder import build_materials

            # thread ti_type so CohesiveLaw fields match the sim precision (#446)
            result.update(build_materials(raw_coh, family="cohesive", ti_type=ti_type))

        if evp_mats:
            raw_evp = [_material_config_to_dict(m) for m in evp_mats]
            from ticonstit.Mat_Obj_builder import build_materials

            # no family=: build_materials infers "gtn" vs "evp" from the GTN block
            result.update(
                build_materials(
                    raw_evp,
                    is_eng=is_eng,
                    Stress_Update_Flag=stress_update_flag,
                    Use_Is=use_is,
                    ti_type=ti_type,
                    gtn_coalesced_response=gtn_coalesced_response,
                )
            )

        return result

    @staticmethod
    def create_from_config(
        config: Any,
    ) -> dict[int, Any]:
        """``create`` with ``ti_type`` and the GTN options taken from ``config``."""
        ti_type = ti.f64 if config.optimization.ti_type == "f64" else ti.f32
        return MaterialFactory.create(
            config.materials, ti_type=ti_type, **gtn_material_options(config)
        )


# Host-side constitutive grouping. A Taichi kernel cannot switch criterion class on a runtime
# integer, so elements are partitioned into one compiled block per ConstitutiveSignature;
# per-point ``constit_param_id`` (parameter row) and ``orient_id`` (rotation) vary independently.
# This layer only normalizes configs, partitions elements and builds once per signature.


@dataclass
class ConstitutiveGroup:
    """One constitutive group: a compiled block shared by every material with the same signature.

    ``element_ids`` (ascending int64) partition the bulk elements across groups; ``param_id``
    (int32, aligned with ``element_ids``) indexes ``param_rows``, independent of ``orient_id``.
    """

    signature: ConstitutiveSignature
    constitutive: object
    element_ids: Any
    param_rows: tuple[dict[str, Any], ...]
    param_id: Any


def _constitutive_signature(
    raw: dict[str, Any],
    *,
    strain_formulation: str,
    dtype: Any,
) -> ConstitutiveSignature:
    """Compile-time signature from declared class discriminators only (never parameter values or orientation)."""
    from ticonstit.constitutive_palette import ConstitutiveSignature

    law = raw.get("Law")
    if raw.get("type") == "Law" or law is not None:
        # The law name and its structure (from the resolved card) select the kernels.
        return ConstitutiveSignature.from_mapping(
            {
                "strain_formulation": str(strain_formulation),
                "criterion_class": "user_law",
                "hardening_class": f"Law:{(law or {}).get('name')}",
                "elastic_class": str((raw.get("Elastic") or {}).get("model") or "isotropic"),
                "phase_field_mode": "off",
                "eos_mode": "off",
                "integration_algorithm": f"user_law:{_user_law_structure(raw)}",
                "dtype": dtype,
            }
        )
    criterion = (raw.get("Criterion") or {}).get("model") or "j2"
    hardening = raw.get("type") or "Elastic"
    elastic = (raw.get("Elastic") or {}).get("model") or "isotropic"
    behaviour = (raw.get("Behaviour") or {}).get("model")
    integration = behaviour or "closest_point_projection"
    fields = {
        "strain_formulation": str(strain_formulation),
        "criterion_class": str(criterion),
        "hardening_class": str(hardening),
        "elastic_class": str(elastic),
        "phase_field_mode": "on" if raw.get("PF_model") else "off",
        "eos_mode": "on" if raw.get("EOS") else "off",
        "integration_algorithm": str(integration),
        "dtype": dtype,
    }
    return ConstitutiveSignature.from_mapping(fields)


def _user_law_structure(raw: dict[str, Any]) -> tuple:
    """Structure key of a Law card's resolved law, ``()`` when it does not resolve."""
    from ticonstit import registry
    from ticonstit.user_law import UserLawError

    law = raw.get("Law") or {}
    elastic = raw.get("Elastic") or {}
    physical = dict(raw.get("Physical") or {})
    rho = physical.get("rho", elastic.get("rho"))
    try:
        spec = registry.get_law(law.get("name"))
        resolved = spec.resolve(
            {"E": elastic.get("E"), "nu": elastic.get("nu")},
            {"rho": rho, **({"cp": physical["cp"]} if physical.get("cp") is not None else {})},
            law.get("params") or {},
            "f64",
        )
    except (KeyError, UserLawError):
        return ()
    return resolved.structure


def _param_row_key(raw: dict[str, Any]) -> str:
    """Hashable key of a material's parameter blocks (``id``, ``regions``, ``orientation`` excluded)."""
    filtered = {k: v for k, v in raw.items() if k not in ("id", "regions", "orientation")}
    return json.dumps(filtered, sort_keys=True, default=str)


def build_constitutive_groups(
    materials: list[MaterialConfig],
    mat_id_by_elem: Any,
    *,
    strain_formulation: str,
    ti_type: Any = ti.f64,
    is_eng: int = 2,
    stress_update_flag: str = "Closest_Point_Projection",
    use_is: bool = False,
    prebuilt: dict[int, Any] | None = None,
) -> tuple[list[ConstitutiveGroup], Any]:
    """Partition bulk elements by compile-time ``ConstitutiveSignature``.

    ``mat_id_by_elem`` is the per-element LIST INDEX into ``materials`` in ORIGINAL element
    order (``DomainManager.mat_id_orig``). With ``prebuilt`` ({material_id: object}) the
    group object is reused instead of calling ``build_material`` again.

    Returns ``(groups, constit_param_id_by_elem)``: the non-empty groups in first-seen order
    and the per-element parameter-row index (int32, length NELM), independent of ``orient_id``.
    """
    import numpy as np

    from ticonstit.Mat_Obj_builder import build_material

    mat_idx = np.asarray(mat_id_by_elem, dtype=np.int64).reshape(-1)
    nelm = int(mat_idx.shape[0])
    n_mat = len(materials)
    # Reject duplicate material ids: the prebuilt lookup would silently reuse the wrong object.
    ids = [m.id for m in materials]
    if len(ids) != len(set(ids)):
        raise ValueError(
            "build_constitutive_groups: material ids must be unique (the prebuilt "
            "reuse and per-signature group key select by material id); got "
            f"duplicate ids in {ids}."
        )
    if nelm > 0 and n_mat > 0:
        lo, hi = int(mat_idx.min()), int(mat_idx.max())
        if lo < 0 or hi >= n_mat:
            raise ValueError(
                f"build_constitutive_groups: mat_id_by_elem references material "
                f"list index out of range [0, {n_mat}); got min={lo}, max={hi}."
            )

    raw_by_listidx = [_material_config_to_dict(m) for m in materials]
    sig_by_listidx = [
        _constitutive_signature(raw, strain_formulation=strain_formulation, dtype=ti_type)
        for raw in raw_by_listidx
    ]
    key_by_listidx = [_param_row_key(raw) for raw in raw_by_listidx]

    # materials on no element (cohesive / unused) are dropped
    present = set(map(int, mat_idx))

    order: list[ConstitutiveSignature] = []
    listidx_by_sig: dict[ConstitutiveSignature, list[int]] = {}
    for listidx in range(n_mat):
        if listidx not in present:
            continue
        sig = sig_by_listidx[listidx]
        if sig not in listidx_by_sig:
            listidx_by_sig[sig] = []
            order.append(sig)
        listidx_by_sig[sig].append(listidx)

    # Bucket original element IDs in one stable sort; each signature retains original
    # traversal order. See lesson L20261111-qr85.
    code_by_listidx = np.full(n_mat, -1, dtype=np.int64)
    for code, sig in enumerate(order):
        code_by_listidx[listidx_by_sig[sig]] = code
    codes = code_by_listidx[mat_idx]
    ranked = np.argsort(codes, kind="stable")
    bounds = np.cumsum(np.bincount(codes, minlength=len(order)))[:-1]
    elements_by_sig = dict(zip(order, np.split(ranked, bounds), strict=True)) if order else {}

    constit_param_id = np.zeros(nelm, dtype=np.int32)
    parameter_row_by_material = np.zeros(n_mat, dtype=np.int32)
    groups: list[ConstitutiveGroup] = []

    for sig in order:
        group_listidx = listidx_by_sig[sig]

        param_rows: list[dict[str, Any]] = []
        row_of_key: dict[str, int] = {}
        row_of_listidx: dict[int, int] = {}
        for listidx in group_listidx:
            key = key_by_listidx[listidx]
            if key not in row_of_key:
                row_of_key[key] = len(param_rows)
                param_rows.append(raw_by_listidx[listidx])
            row_of_listidx[listidx] = row_of_key[key]

        element_ids = np.asarray(elements_by_sig[sig], dtype=np.int64)
        for listidx in group_listidx:
            parameter_row_by_material[listidx] = row_of_listidx[listidx]
        group_param_id = parameter_row_by_material[mat_idx[element_ids]]
        constit_param_id[element_ids] = group_param_id

        # one constitutive object per signature: reuse a prebuilt one or build it once
        rep_listidx = group_listidx[0]
        rep_material_id = materials[rep_listidx].id
        if prebuilt is not None and rep_material_id in prebuilt:
            constitutive = prebuilt[rep_material_id]
        elif sig.criterion_class == "user_law":
            constitutive = build_user_law(materials[rep_listidx], ti_type)
        else:
            constitutive = build_material(
                raw_by_listidx[rep_listidx],
                is_eng=is_eng,
                Stress_Update_Flag=stress_update_flag,
                Use_Is=use_is,
                ti_type=ti_type,
            )

        groups.append(
            ConstitutiveGroup(
                signature=sig,
                constitutive=constitutive,
                element_ids=element_ids,
                param_rows=tuple(param_rows),
                param_id=group_param_id,
            )
        )

    return groups, constit_param_id
