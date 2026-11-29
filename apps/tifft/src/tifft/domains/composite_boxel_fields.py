"""Compact composite-boxel domain fields (gather / upload only).

``C_eff`` is computed in ``ticonstit`` (INV-IMP-4); this module reorders bundle
data to ``voxel_indices`` order and uploads compact per-domain storage. Entry
points: ``attach_composite_compact_fields``, ``attach_composite_pf_adapters``,
``attach_composite_cohesive_fields``, ``attach_composite_finite_caches``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import taichi as ti

from ticonstit.CompositeBoxel import (
    COMPOSITE_MIXTURE_FAMILY_FINITE,
    COMPOSITE_PAIR_FAMILY_FINITE,
    FINITE_TAYLOR_FRACTION_SUM_TOL,
    CompositeBoxelMixtureDescriptor,
    CompositeBoxelPairDescriptor,
    linear_composite_boxel_batch,
    linear_composite_boxel_batch_taichi,
    linear_voigt_mixture_batch,
)
from ticonstit.utils.elastic_tensor import (
    bulk_modulus_from_voigt_pattern2_batch,
    isotropic_C4,
    tensor4_to_voigt_pattern2,
)
from tifft.domains.material_domain_manager import (
    CompositeMixtureDomainData,
    CompositeMultiphaseFiniteCache,
    CompositePairDomainData,
    CompositePairFiniteCache,
    MaterialDomainManager,
)
from tifft.Sim_managers.config.schema import MaterialConfig
from tiprpo.pre.microstructure.composite_boxel_bundle import (
    MULTIPHASE_RUNTIME,
    PAIR_RUNTIME,
)

_RUNTIME_SLOT_PHASE = "composite_runtime_slot"


def numpy_dtype_for(ti_type: ti.DataType) -> np.dtype:
    return np.dtype(np.float32 if ti_type == ti.f32 else np.float64)


def unravel_flat_indices(
    idx: np.ndarray, shape: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Invert C-order ``flat = i * ny * nz + j * nz + k``."""
    _nx, ny, nz = shape
    i = idx // (ny * nz)
    rem = idx % (ny * nz)
    j = rem // nz
    k = rem % nz
    return i, j, k


def pad_material_configs_for_composite(
    physical_configs: list[MaterialConfig],
    phases: np.ndarray,
    composite_pf: Any = None,
) -> list[MaterialConfig]:
    """Index-aligned MDM slots for ``0 .. phases.max()``.

    Synthetic runtime IDs get ``Elastic=None`` placeholders (no fake ``E, ν``).
    A non-None ``composite_pf`` also gives each runtime slot a ``PF_model``
    with the interface ``(Gc, ell)``, which makes composite boxels
    ``PHYS_PFF``; ``pf_type='spall'`` there only names a non-coupled carrier,
    it does not select the SPALL drive.
    """
    if phases.size == 0:
        return list(physical_configs)
    pf_model = None
    if composite_pf is not None:
        # Lazy: the PF carrier module builds ticonstit Taichi objects a damage-free run never needs.
        from tifft.domains.composite_boxel_pf import (
            composite_pf_canonical_params,
            composite_pf_params_dict,
        )
        from tifft.Sim_managers.config.schema import PFModelParams, PFParams

        raw = composite_pf_params_dict(composite_pf)
        if raw.get("model") in ("wu_pfczm", "smeared_cohesive", "at2_miehe"):
            # Stamp already-normalized canonical coefficients, not the Wu form:
            # the runtime slots have Elastic=None, so MDM cannot normalize a Wu
            # block itself, and an explicit c_alpha keeps MDM's quadrature
            # c_alpha (3.1416096) from splitting 5.4e-6 against the carrier's pi.
            coeffs = composite_pf_canonical_params(raw)
            params = PFParams(
                model="canonical",
                Gc=coeffs["Gc"],
                ell=coeffs["ell"],
                kappa=coeffs["kappa"],
                xi=coeffs["xi"],
                m=coeffs["m"],
                a1=coeffs["a1"],
                a2=coeffs["a2"],
                a3=coeffs["a3"],
                eta_d=coeffs["eta_d"],
                c_alpha=coeffs["c_alpha"],
            )
        else:
            raw.pop("model", None)
            params = PFParams(**raw)
        pf_model = PFModelParams(pf_type="spall", params=params)
    n_slots = int(np.max(phases)) + 1
    by_id = {int(cfg.id): cfg for cfg in physical_configs}
    padded: list[MaterialConfig] = []
    for slot in range(n_slots):
        existing = by_id.get(slot)
        if existing is not None:
            padded.append(existing)
            continue
        padded.append(
            MaterialConfig(
                id=slot,
                type="Elastic",
                Elastic=None,
                phase=_RUNTIME_SLOT_PHASE,
                PF_model=pf_model,
            )
        )
    return padded


def attach_composite_pf_adapters(
    domain_manager: MaterialDomainManager,
    pf_model: Any,
) -> None:
    """Hang ONE shared PF carrier off every composite :class:`VoxelDomain`.

    Runs after :func:`attach_composite_compact_fields` (composite domains are
    found by stamped kind). One shared carrier means Taichi specialises one
    kernel for the whole composite set.
    """
    if pf_model is None:
        return
    new_domains = []
    n_attached = 0
    for domain in domain_manager.domains:
        if domain.constitutive_kind in ("composite_pair", "composite_multiphase"):
            new_domains.append(replace(domain, composite_pf=pf_model))
            n_attached += 1
        else:
            new_domains.append(domain)
    if n_attached == 0:
        raise RuntimeError(
            "attach_composite_pf_adapters: composite_boxel PF was requested but "
            "no domain carries constitutive_kind in "
            "('composite_pair', 'composite_multiphase'); "
            "attach_composite_compact_fields must run first."
        )
    domain_manager.domains = new_domains


def _allocate_cohesive_fields(n_voxels: int, ti_type: ti.DataType) -> dict[str, ti.Field]:
    """All smeared-cohesive fields of one pair domain on ONE FieldsBuilder.

    Taichi segfaults past 512 SNode trees; see lesson L078.
    """
    n = int(n_voxels)
    scalars = {
        name: ti.field(ti_type)
        for name in (
            "eta_Gamma",
            "K_n",
            "K_s",
            "B_hist",
            "B_hist_new",
            "H_env",
            "H_env_new",
            "gc_scale",
            "a1",
            "a1_accepted",
            "drive_derivative",
            "phase_mass_anchor",
        )
    }
    contact_state = ti.field(ti.i32)
    contact_state_accepted = ti.field(ti.i32)
    a1_locked = ti.field(ti.i32)
    a1_locked_accepted = ti.field(ti.i32)
    acoustic_eff = ti.Matrix.field(3, 3, ti_type)
    normal_unit = ti.Vector.field(3, ti_type)
    builder = ti.FieldsBuilder()
    builder.dense(ti.i, n).place(
        *scalars.values(),
        contact_state,
        contact_state_accepted,
        a1_locked,
        a1_locked_accepted,
        acoustic_eff,
        normal_unit,
    )
    builder.finalize()
    return {
        **scalars,
        "contact_state": contact_state,
        "contact_state_accepted": contact_state_accepted,
        "a1_locked": a1_locked,
        "a1_locked_accepted": a1_locked_accepted,
        "acoustic_eff": acoustic_eff,
        "normal_unit": normal_unit,
    }


def attach_composite_cohesive_fields(
    domain_manager: MaterialDomainManager,
    bundle: Any,
    physical_C4s: dict[int, np.ndarray],
    pair_descriptors: dict[int, CompositeBoxelPairDescriptor],
    spacing_xyz: Sequence[float],
    pf_model: Any,
    ti_type: ti.DataType,
    a1_latch: str = "live",
    snapback_fence_policy: str = "reject",
    cohesive_phase_mass: str = "reduced",
) -> None:
    """Attach the smeared-cohesive compact state to every composite PAIR domain.

    Runs after :func:`attach_composite_pf_adapters`. Per boxel, once on the
    host: acoustic tensor ``n·C_eff·n``, area density ``eta_Gamma`` from the
    per-axis spacing (never ``h^2``), penalty stiffnesses ``K_n``/``K_s``, and
    mode-I seeds of ``gc_scale``/``a1``. Requires the linear laminate family
    and the ``'het'`` PF assembly; multiphase domains are left untouched.
    """
    from ticonstit.CompositeBoxel import linear_laminate_operators_batch
    from ticonstit.CompositeCohesive import (
        a1_latch_mode_code,
        cohesive_a1,
        cohesive_penalty_stiffness_batch,
        gc_scale,
        snapback_fence,
    )
    from tifft.domains.material_domain_manager import CompositeCohesiveDomainData
    from tifft.domains.snapback_fence import enforce_snapback_fence
    from tiprpo.pre.microstructure.interface_area import interface_area_density

    cohesive = getattr(pf_model, "cohesive", None)
    if getattr(pf_model, "family", None) != "smeared_cohesive" or cohesive is None:
        raise ValueError(
            "attach_composite_cohesive_fields requires a composite PF carrier of "
            f"family 'smeared_cohesive' with its interface block; got {pf_model!r}."
        )
    # Numerical stagger policy, baked into the History kernel as a ti.template().
    a1_latch_mode = a1_latch_mode_code(a1_latch)
    h = tuple(float(v) for v in spacing_xyz)
    if len(h) != 3:
        raise ValueError(f"spacing_xyz must be (hx, hy, hz); got {spacing_xyz!r}")
    shape = tuple(int(s) for s in domain_manager._shape)
    params = {
        "sigma_n": float(cohesive["sigma_n"]),
        "sigma_s": float(cohesive["sigma_s"]),
        "G_Ic": float(cohesive["G_Ic"]),
        "G_IIc": float(cohesive["G_IIc"]),
        "bk_eta": float(cohesive["bk_eta"]),
        "beta": float(cohesive["beta"]),
        "kappa_Gamma": float(cohesive["kappa_Gamma"]),
        "ell": float(pf_model.PF_Spall.Params.ell),
        "c_alpha": float(pf_model.PF_Spall.Params.c_alpha),
    }
    if abs(float(pf_model.PF_Spall.Params.xi) - 2.0) > 1e-12:
        raise ValueError("smeared_cohesive carrier must be the xi=2 family")
    new_domains = []
    n_attached = 0
    for domain in domain_manager.domains:
        if domain.constitutive_kind != "composite_pair":
            new_domains.append(domain)
            continue
        if domain.pf_assembly != "het":
            raise ValueError(
                "smeared_cohesive requires the heterogeneous PF assembly ('het') on "
                f"composite domain mat_id={domain.mat_id}; got {domain.pf_assembly!r}. "
                "The homogeneous path applies one constant k0 against |q|^2 and "
                "cannot carry the per-boxel gc_scale. Give the PFF materials "
                "distinct (Gc, ell) so MaterialDomainManager tags the set 'het'."
            )
        desc = pair_descriptors.get(domain.mat_id)
        if desc is None:
            raise ValueError(f"composite pair domain mat_id={domain.mat_id} has no pair descriptor")
        if getattr(desc, "constitutive_family", "") == COMPOSITE_PAIR_FAMILY_FINITE:
            raise NotImplementedError(
                "smeared_cohesive is a small-strain family on the LINEAR laminate "
                f"(closed-form C_eff); pair domain mat_id={domain.mat_id} is the "
                "finite family."
            )
        data = domain.composite_data
        if data is None or data.C_eff_p2 is None:
            raise RuntimeError(
                f"composite pair domain mat_id={domain.mat_id} has no compact C_eff_p2; "
                "attach_composite_compact_fields must run first."
            )
        idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
        i, j, k = unravel_flat_indices(idx, shape)
        c_plus = np.ascontiguousarray(bundle.c_plus[i, j, k], dtype=np.float64)
        normals = np.ascontiguousarray(bundle.normal_xyz[i, j, k], dtype=np.float64)
        ops = linear_laminate_operators_batch(
            physical_C4s[int(desc.phase_plus_id)],
            physical_C4s[int(desc.phase_minus_id)],
            c_plus,
            normals,
        )
        eta = interface_area_density(c_plus, normals, h)
        if np.any(eta <= 0.0):
            bad = int(np.argmin(eta))
            raise ValueError(
                f"composite pair domain mat_id={domain.mat_id}: boxel {bad} has no "
                f"interface (c_plus={c_plus[bad]!r}); a pair boxel must have c_plus "
                "strictly inside (0, 1)."
            )
        K_n, K_s = cohesive_penalty_stiffness_batch(
            ops.acoustic_eff, ops.normal, eta, params["beta"]
        )
        # Interface in series with bulk: below margin 1 the softening branch snaps
        # back and the stagger has no fixed point. Mode I and mode II both checked.
        fence = snapback_fence(
            ops.acoustic_eff,
            ops.normal,
            eta,
            params["G_Ic"],
            params["sigma_n"],
            params["G_IIc"],
            params["sigma_s"],
        )
        margin_i = fence.margin_mode_i
        margin_ii = fence.margin_mode_ii
        margin = np.minimum(margin_i, margin_ii)
        domain_params = {
            **params,
            "snapback_margin_min": float(np.min(margin)),
            "snapback_margin_mode_i_min": float(np.min(margin_i)),
            "snapback_margin_mode_ii_min": float(np.min(margin_ii)),
        }
        enforce_snapback_fence(
            policy=snapback_fence_policy,
            family="smeared_cohesive pair",
            material_id=int(domain.mat_id),
            fence=fence,
            stacklevel=3,
        )
        n_vox = int(c_plus.shape[0])
        fields = _allocate_cohesive_fields(n_vox, ti_type)
        dtype = numpy_dtype_for(ti_type)
        fields["eta_Gamma"].from_numpy(eta.astype(dtype, copy=False))
        fields["K_n"].from_numpy(K_n.astype(dtype, copy=False))
        fields["K_s"].from_numpy(K_s.astype(dtype, copy=False))
        fields["acoustic_eff"].from_numpy(np.ascontiguousarray(ops.acoustic_eff, dtype=dtype))
        fields["normal_unit"].from_numpy(np.ascontiguousarray(ops.normal, dtype=dtype))
        # Mode-I seed (B = 0): G_c = G_Ic, f_t = sigma_n, K_eff = K_n.
        rho0 = np.array(
            [
                gc_scale(e, params["ell"], params["c_alpha"], params["G_Ic"], params["G_Ic"])
                for e in eta
            ]
        )
        a1_0 = np.array([cohesive_a1(kn, params["G_Ic"], params["sigma_n"]) for kn in K_n])
        fields["gc_scale"].from_numpy(rho0.astype(dtype, copy=False))
        fields["a1"].from_numpy(a1_0.astype(dtype, copy=False))
        fields["a1_accepted"].from_numpy(a1_0.astype(dtype, copy=False))
        # History and contact_state rely on Taichi zero-init: un-initiated, tension.
        record = CompositeCohesiveDomainData(
            params=domain_params,
            a1_latch_mode=a1_latch_mode,
            phase_mass_reduced=cohesive_phase_mass == "reduced",
            **fields,
        )
        new_domains.append(replace(domain, composite_cohesive=record))
        n_attached += 1
    if n_attached == 0:
        raise RuntimeError(
            "attach_composite_cohesive_fields: smeared_cohesive was requested but no "
            "domain carries constitutive_kind='composite_pair'."
        )
    domain_manager.domains = new_domains


def physical_c4s_from_models(models: dict[int, Any]) -> dict[int, np.ndarray]:
    """Global-frame 4-tensors of the four built physical elastic models.

    Anisotropic models supply ``C4_tensor_np``; isotropic ones are rebuilt from Lamé.
    """
    out: dict[int, np.ndarray] = {}
    for phase_id in range(4):
        model = models.get(phase_id)
        if model is None or not hasattr(model, "StressModel"):
            continue
        elastic = model.StressModel.elastic
        if hasattr(elastic, "C4_tensor_np"):
            out[phase_id] = np.asarray(elastic.C4_tensor_np, dtype=np.float64)
        else:
            out[phase_id] = isotropic_C4(float(elastic.Lame), float(elastic.mu))
    return out


def descriptors_from_models(
    models: dict[int, Any],
) -> tuple[dict[int, CompositeBoxelPairDescriptor], CompositeBoxelMixtureDescriptor | None]:
    pairs: dict[int, CompositeBoxelPairDescriptor] = {}
    mixture: CompositeBoxelMixtureDescriptor | None = None
    for runtime_id, obj in models.items():
        if isinstance(obj, CompositeBoxelPairDescriptor):
            pairs[int(runtime_id)] = obj
        elif isinstance(obj, CompositeBoxelMixtureDescriptor):
            mixture = obj
    return pairs, mixture


def _validate_finite_pair_c_plus(mat_id: int, c_plus: np.ndarray) -> np.ndarray:
    """``0 < c⁺ < 1`` strictly, per pair boxel: ``1/c^±`` enters the finite local solve."""
    values = np.ascontiguousarray(c_plus, dtype=np.float64).reshape(-1)
    bad = ~(np.isfinite(values) & (values > 0.0) & (values < 1.0))
    if np.any(bad):
        k = int(np.argmax(bad))
        raise ValueError(
            f"finite composite pair domain mat_id={mat_id}: c_plus must be "
            f"strictly inside (0, 1) for every boxel; slot {k} has "
            f"{values[k]!r}."
        )
    return values


def _validate_finite_phase_fractions(mat_id: int, fractions: np.ndarray) -> np.ndarray:
    """Taylor weights ``c_p``: finite, non-negative, rows summing to 1.

    The weights scale the residual stress and ``@ti.func`` cannot raise, so this
    is the last place to reject them; the tolerance is rounding only.
    """
    values = np.ascontiguousarray(fractions, dtype=np.float64).reshape(-1, 4)
    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"finite composite multiphase domain mat_id={mat_id}: non-finite "
            "physical phase fraction in the bundle."
        )
    if np.any(values < 0.0):
        k = int(np.argmax(np.any(values < 0.0, axis=1)))
        raise ValueError(
            f"finite composite multiphase domain mat_id={mat_id}: phase "
            f"fractions must be non-negative; slot {k} has {values[k]!r}."
        )
    sums = values.sum(axis=1)
    bad = np.abs(sums - 1.0) > FINITE_TAYLOR_FRACTION_SUM_TOL
    if np.any(bad):
        k = int(np.argmax(bad))
        raise ValueError(
            f"finite composite multiphase domain mat_id={mat_id}: phase "
            f"fractions must sum to 1 per boxel; slot {k} sums to {sums[k]!r}."
        )
    return values


def _unit_finite_pair_normals(mat_id: int, normals: np.ndarray) -> np.ndarray:
    """Finite, non-degenerate normals, returned unit-normalized for ``finite_local_solve_ti``."""
    values = np.ascontiguousarray(normals, dtype=np.float64).reshape(-1, 3)
    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"finite composite pair domain mat_id={mat_id}: non-finite "
            "interface normal in the bundle."
        )
    norms = np.linalg.norm(values, axis=1)
    if np.any(norms < 1e-14):
        k = int(np.argmax(norms < 1e-14))
        raise ValueError(
            f"finite composite pair domain mat_id={mat_id}: interface normal "
            f"at slot {k} cannot be normalized (|n|={norms[k]!r})."
        )
    return values / norms[:, None]


def _upload_scalar(values: np.ndarray, ti_type: ti.DataType) -> ti.Field:
    field = ti.field(ti_type)
    builder = ti.FieldsBuilder()
    builder.dense(ti.i, int(values.shape[0])).place(field)
    builder.finalize()
    field.from_numpy(np.ascontiguousarray(values))
    return field


def _upload_rank2(values: np.ndarray, ti_type: ti.DataType) -> ti.Field:
    field = ti.field(ti_type)
    builder = ti.FieldsBuilder()
    builder.dense(ti.ij, tuple(int(s) for s in values.shape)).place(field)
    builder.finalize()
    field.from_numpy(np.ascontiguousarray(values))
    return field


def _upload_rank3(values: np.ndarray, ti_type: ti.DataType) -> ti.Field:
    field = ti.field(ti_type)
    builder = ti.FieldsBuilder()
    builder.dense(ti.ijk, tuple(int(s) for s in values.shape)).place(field)
    builder.finalize()
    field.from_numpy(np.ascontiguousarray(values))
    return field


def _upload_effective_bulk_moduli(C_p2_batch: np.ndarray, dtype, ti_type: ti.DataType) -> ti.Field:
    """Per-boxel ``K_eff = (1/9) I : C_eff : I`` as a compact ``(n,)`` field.

    Host-side once so the formula lives only in ticonstit (INV-IMP-4); it stands
    in for the phase bulk modulus in the composite PF drive.
    """
    K_eff = bulk_modulus_from_voigt_pattern2_batch(
        np.ascontiguousarray(C_p2_batch, dtype=np.float64)
    )
    return _upload_scalar(K_eff.astype(dtype, copy=False), ti_type)


def attach_composite_compact_fields(
    domain_manager: MaterialDomainManager,
    bundle: Any,
    physical_C4s: dict[int, np.ndarray],
    pair_descriptors: dict[int, CompositeBoxelPairDescriptor],
    ti_type: ti.DataType,
    *,
    mixture_descriptor: CompositeBoxelMixtureDescriptor | None = None,
    route: str = "A",
) -> None:
    """Gather bundle fields in ``voxel_indices`` order and upload ``C_eff_p2``.

    ``route='A'`` (host batch) is production; ``'B'`` (Taichi batch) is for
    comparison only. Finite families store geometry only (``C_eff_p2=None``).
    """
    if route not in ("A", "B"):
        raise ValueError(f"route must be 'A' or 'B', got {route!r}")
    pair_batch = (
        linear_composite_boxel_batch if route == "A" else linear_composite_boxel_batch_taichi
    )
    shape = tuple(int(s) for s in domain_manager._shape)
    dtype = numpy_dtype_for(ti_type)
    pair_runtime_ids = set(PAIR_RUNTIME.values())
    new_domains = []
    for domain in domain_manager.domains:
        idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
        i, j, k = unravel_flat_indices(idx, shape)
        if domain.mat_id in pair_runtime_ids:
            desc = pair_descriptors.get(domain.mat_id)
            if desc is None:
                raise ValueError(
                    f"composite pair domain mat_id={domain.mat_id} has no pair descriptor"
                )
            c_plus = np.ascontiguousarray(bundle.c_plus[i, j, k], dtype=np.float64)
            normals = np.ascontiguousarray(bundle.normal_xyz[i, j, k], dtype=np.float64)
            family = getattr(desc, "constitutive_family", "")
            if family == COMPOSITE_PAIR_FAMILY_FINITE:
                # No closed-form C_eff: store validated c⁺ and UNIT normals only.
                data = CompositePairDomainData(
                    c_plus=_upload_scalar(
                        _validate_finite_pair_c_plus(domain.mat_id, c_plus), ti_type
                    ),
                    normal_xyz=_upload_rank2(
                        _unit_finite_pair_normals(domain.mat_id, normals), ti_type
                    ),
                    C_eff_p2=None,
                )
            else:
                try:
                    C_plus = physical_C4s[int(desc.phase_plus_id)]
                    C_minus = physical_C4s[int(desc.phase_minus_id)]
                except KeyError as exc:
                    raise ValueError(
                        "composite pair domain is missing a physical C4 for "
                        f"plus={desc.phase_plus_id} minus={desc.phase_minus_id}"
                    ) from exc
                batch = pair_batch(C_plus, C_minus, c_plus, normals)
                data = CompositePairDomainData(
                    c_plus=_upload_scalar(c_plus.astype(dtype, copy=False), ti_type),
                    normal_xyz=_upload_rank2(normals.astype(dtype, copy=False), ti_type),
                    C_eff_p2=_upload_rank3(batch.C_eff_pattern2.astype(dtype, copy=False), ti_type),
                    K_eff=_upload_effective_bulk_moduli(batch.C_eff_pattern2, dtype, ti_type),
                )
            new_domains.append(
                replace(
                    domain,
                    constitutive_kind="composite_pair",
                    composite_data=data,
                )
            )
            continue
        if domain.mat_id == MULTIPHASE_RUNTIME:
            if mixture_descriptor is None:
                raise ValueError("composite multiphase domain mat_id=10 has no mixture descriptor")
            fractions = np.ascontiguousarray(
                bundle.physical_phase_fractions[i, j, k], dtype=np.float64
            )
            if (
                getattr(mixture_descriptor, "constitutive_family", "")
                == COMPOSITE_MIXTURE_FAMILY_FINITE
            ):
                # Taylor mixture: validated fractions only; P̄_T / A_T live in the finite cache.
                data = CompositeMixtureDomainData(
                    phase_fractions=_upload_rank2(
                        _validate_finite_phase_fractions(domain.mat_id, fractions),
                        ti_type,
                    ),
                    C_eff_p2=None,
                )
                new_domains.append(
                    replace(
                        domain,
                        constitutive_kind="composite_multiphase",
                        composite_data=data,
                    )
                )
                continue
            stiffnesses = [physical_C4s[int(pid)] for pid in mixture_descriptor.phase_ids]
            C4 = linear_voigt_mixture_batch(stiffnesses, fractions)
            C_p2 = np.stack([tensor4_to_voigt_pattern2(C) for C in C4])
            data = CompositeMixtureDomainData(
                phase_fractions=_upload_rank2(fractions.astype(dtype, copy=False), ti_type),
                C_eff_p2=_upload_rank3(C_p2.astype(dtype, copy=False), ti_type),
                K_eff=_upload_effective_bulk_moduli(C_p2, dtype, ti_type),
            )
            new_domains.append(
                replace(
                    domain,
                    constitutive_kind="composite_multiphase",
                    composite_data=data,
                )
            )
            continue
        new_domains.append(domain)
    domain_manager.domains = new_domains


#: Element counts (not bytes) per compact slot, by cache record member.
FINITE_PAIR_CACHE_ELEMENTS: dict[str, int] = {
    "a_cache": 3,
    "P_cache": 9,
    "K4_cache": 81,
    "local_iterations": 1,
    "local_converged": 1,
    "backprojection_count": 1,
    "failure_reason": 1,
}

FINITE_MULTIPHASE_CACHE_ELEMENTS: dict[str, int] = {
    "P_cache": 9,
    "K4_cache": 81,
}


def _allocate_finite_pair_cache(n_voxels: int, ti_type: ti.DataType) -> CompositePairFiniteCache:
    """All seven finite pair fields on ONE ``FieldsBuilder``.

    One tree per domain: Taichi segfaults past 512 trees
    (lesson L078). Taichi zero-init is the required
    initial state (``a_cache = 0``, ``failure_reason = 0``).
    """
    n = int(n_voxels)
    a_cache = ti.field(ti_type)
    p_cache = ti.field(ti_type)
    k4_cache = ti.field(ti_type)
    local_iterations = ti.field(ti.i32)
    local_converged = ti.field(ti.i32)
    backprojection_count = ti.field(ti.i32)
    failure_reason = ti.field(ti.i32)

    builder = ti.FieldsBuilder()
    builder.dense(ti.ij, (n, 3)).place(a_cache)
    builder.dense(ti.ijk, (n, 3, 3)).place(p_cache)
    builder.dense(ti.ijk, (n, 9, 9)).place(k4_cache)
    builder.dense(ti.i, n).place(
        local_iterations, local_converged, backprojection_count, failure_reason
    )
    builder.finalize()

    return CompositePairFiniteCache(
        a_cache=a_cache,
        P_cache=p_cache,
        K4_cache=k4_cache,
        local_iterations=local_iterations,
        local_converged=local_converged,
        backprojection_count=backprojection_count,
        failure_reason=failure_reason,
    )


def _allocate_finite_multiphase_cache(
    n_voxels: int, ti_type: ti.DataType
) -> CompositeMultiphaseFiniteCache:
    """The Taylor-fallback cache, also on one ``FieldsBuilder``."""
    n = int(n_voxels)
    p_cache = ti.field(ti_type)
    k4_cache = ti.field(ti_type)
    builder = ti.FieldsBuilder()
    builder.dense(ti.ijk, (n, 3, 3)).place(p_cache)
    builder.dense(ti.ijk, (n, 9, 9)).place(k4_cache)
    builder.finalize()
    return CompositeMultiphaseFiniteCache(P_cache=p_cache, K4_cache=k4_cache)


def attach_composite_finite_caches(
    domain_manager: MaterialDomainManager,
    ti_type: ti.DataType,
) -> None:
    """Allocate compact finite pair / Taylor-fallback caches on composite domains.

    Runs after :func:`attach_composite_compact_fields`; sized per domain, never
    per lattice. Idempotent: domains that already carry a cache are skipped.

    Raises:
        ValueError: ``ti_type`` is not ``ti.f64`` (f32 loses the ``K4`` determinant
            margin), or a composite domain has no ``composite_data``.
    """
    if ti_type != ti.f64:
        raise ValueError(f"finite composite-boxel caches are f64-only; got ti_type={ti_type!r}")
    new_domains = []
    for domain in domain_manager.domains:
        if domain.constitutive_kind == "standard":
            new_domains.append(domain)
            continue
        if domain.composite_finite_cache is not None:
            new_domains.append(domain)
            continue
        if domain.composite_data is None:
            raise ValueError(
                f"composite domain mat_id={domain.mat_id} has no compact "
                "composite_data; attach_composite_compact_fields must run "
                "before attach_composite_finite_caches"
            )
        if domain.constitutive_kind == "composite_pair":
            cache: Any = _allocate_finite_pair_cache(domain.n_voxels, ti_type)
        else:
            cache = _allocate_finite_multiphase_cache(domain.n_voxels, ti_type)
        new_domains.append(replace(domain, composite_finite_cache=cache))
    domain_manager.domains = new_domains


def composite_finite_cache_bytes(cache: Any) -> dict[str, int]:
    """Bytes allocated per member of a finite cache record, plus ``total`` and ``per_boxel``."""
    from dataclasses import fields as dataclass_fields

    out: dict[str, int] = {}
    total = 0
    n_slots = 0
    for member in dataclass_fields(type(cache)):
        field = getattr(cache, member.name)
        shape = tuple(int(s) for s in field.shape)
        n_slots = shape[0] if n_slots == 0 else n_slots
        itemsize = int(np.dtype(ti.lang.util.to_numpy_type(field.dtype)).itemsize)
        size = int(np.prod(shape)) * itemsize
        out[member.name] = size
        total += size
    out["total"] = total
    out["per_boxel"] = total // n_slots if n_slots else 0
    return out
