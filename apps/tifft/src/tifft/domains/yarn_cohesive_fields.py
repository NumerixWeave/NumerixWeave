"""Yarn transverse cohesive plane and fiber-rupture families on pure PFF domains.

Entry points: :func:`attach_yarn_cohesive_fields`, :func:`build_fiber_families`.
A yarn material with a ``yarn_cohesive`` block keeps its exact stiffness and fails
only across one fiber-parallel plane. The host-built fixed-normal reference is
for tests and seeding; kernels rebuild ``A_L``, ``K_n``, ``K_s`` per voxel.
"""

# No ``from __future__ import annotations``: Taichi kernels need live ``ti.template()``.

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import taichi as ti

from ticonstit.AxialFiberPhaseField import wu_nguyen_length_limit
from ticonstit.CompositeBoxel import pure_voxel_operators
from ticonstit.CompositeCohesive import (
    acoustic_tensor_from_apply_C_ti,
    cohesive_a1,
    cohesive_penalty_stiffness,
    cohesive_penalty_stiffness_ti,
    gc_scale,
    interface_residual_stiffness,
    snapback_fence,
)
from ticonstit.CompositeCohesiveTwoPlane import two_plane_operators
from ticonstit.PFF.decomposition_adapter import SPALL
from ticonstit.PFF.normalize_pf_params import normalize_pf_params
from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
from ticonstit.PFF.UniPF_Frac import UniPF_Frac
from ticonstit.utils.elastic_tensor import isotropic_C4
from tifft.domains.fiber_channel_state import FiberFamilyState
from tifft.domains.material_domain_manager import (
    PHYS_PFF,
    PHYS_PLASTIC,
    MaterialDomainManager,
    YarnCohesiveDomainData,
    YarnFiberPlaneData,
)
from tifft.domains.snapback_fence import enforce_snapback_fence


def yarn_cohesive_block_for(material_configs: Sequence[Any], mat_id: int):
    """The ``yarn_cohesive`` block of the material with ``id == mat_id``, or ``None``."""
    from tifft.Sim_managers.config.schema import PFParams

    for cfg in material_configs:
        if int(getattr(cfg, "id", -1)) != int(mat_id):
            continue
        pf = getattr(cfg, "PF_model", None)
        params = getattr(pf, "params", None) if pf is not None else None
        if isinstance(params, PFParams):
            return params.yarn_cohesive
        return None
    return None


def voxel_extent_along(normal_unit: np.ndarray, spacing_xyz: Sequence[float]) -> float:
    """``sum_i |n_i| h_i``: one voxel's width along ``n`` (default crack spacing ``s_c``)."""
    n = np.asarray(normal_unit, dtype=np.float64).reshape(3)
    h = np.asarray([float(v) for v in spacing_xyz], dtype=np.float64)
    return float(np.sum(np.abs(n) * h))


def resolve_crack_density(
    block: Any,
    normal_unit: np.ndarray,
    spacing_xyz: Sequence[float],
    ell: float,
    c_alpha: float,
) -> tuple[float, float, str]:
    """``(eta_Gamma, s_c, mode)`` of one cohesive plane (transverse and fiber planes alike).

    ``mode``: ``"crack_spacing"`` (deck spacing), ``"voxel_band"`` (``eta = 1/h_n``,
    mesh-dependent) or ``"single_surface"`` (``eta = 1/(c_alpha ell)``); not additive.
    """
    spacing = getattr(block, "crack_spacing", None)
    if spacing is not None:
        s_c = float(spacing)
        mode = "crack_spacing"
    elif str(getattr(block, "crack_density", "voxel_band")) == "single_surface":
        s_c = float(c_alpha) * float(ell)
        mode = "single_surface"
    else:
        s_c = voxel_extent_along(normal_unit, spacing_xyz)
        mode = "voxel_band"
    if not np.isfinite(s_c) or s_c <= 0.0:
        raise ValueError(f"yarn_cohesive crack spacing must be finite and > 0; got {s_c!r}")
    return 1.0 / s_c, s_c, mode


def stiffness_tensor_of(elastic: Any) -> np.ndarray:
    """The material's constant lattice-frame 4-tensor (anisotropic or isotropic)."""
    if hasattr(elastic, "C4_tensor_np"):
        return np.asarray(elastic.C4_tensor_np, dtype=np.float64)
    return isotropic_C4(float(elastic.Lame), float(elastic.mu))


@ti.kernel
def _seed_yarn_coefficients(
    idx_list: ti.template(),
    ny: ti.i32,
    nz: ti.i32,
    elastic: ti.template(),
    coh: ti.template(),
    G_Ic: ti.template(),
    sigma_n: ti.template(),
    ell: ti.template(),
    c_alpha: ti.template(),
):
    """Mode-I (``B = 0``) seed of ``gc_scale`` / ``a1`` through the per-voxel providers.

    Read by the first solve, so it must use the kernels' providers, never a host constant.
    """
    for k in range(idx_list.shape[0]):
        flat = idx_list[k]
        I = ti.Vector([flat // (ny * nz), (flat // nz) % ny, flat % nz])
        _n, eta, _A_L, K_n, _K_s = coh.plane_at(I, elastic.apply_C)
        coh.a1[k] = cohesive_a1(K_n, G_Ic, sigma_n)
        coh.gc_scale[k] = gc_scale(eta, ell, c_alpha, G_Ic, G_Ic)


@ti.kernel
def _plane_constants_from_providers(
    idx_list: ti.template(),
    ny: ti.i32,
    nz: ti.i32,
    elastic: ti.template(),
    coh: ti.template(),
    A_out: ti.template(),
    K_out: ti.template(),
):
    """Fixed-normal ``(A_L, K_n, K_s)`` at the first voxel (bitwise equal to the per-voxel path)."""
    flat = idx_list[0]
    I = ti.Vector([flat // (ny * nz), (flat // nz) % ny, flat % nz])
    n = coh.normal_at(I)
    eta = coh.eta_at(I)
    A_L = acoustic_tensor_from_apply_C_ti(elastic.apply_C, n)
    K_n, K_s = cohesive_penalty_stiffness_ti(A_L, n, eta, coh.beta)
    A_out[0] = A_L
    K_out[0] = ti.Vector([K_n, K_s])


def _bake_plane_constants(domain, elastic: Any, record: YarnCohesiveDomainData, shape) -> None:
    """Run :func:`_plane_constants_from_providers` and store the result on the record."""
    A_out = ti.Matrix.field(3, 3, record.a1.dtype)
    K_out = ti.Vector.field(2, record.a1.dtype)
    builder = ti.FieldsBuilder()
    builder.dense(ti.i, 1).place(A_out, K_out)
    builder.finalize()
    _plane_constants_from_providers(
        domain.voxel_indices, int(shape[1]), int(shape[2]), elastic, record, A_out, K_out
    )
    A = A_out.to_numpy()[0]
    K = K_out.to_numpy()[0]
    record.set_plane_constants(A, float(K[0]), float(K[1]))


def _allocate_yarn_fields(n_voxels: int, ti_type: Any) -> dict[str, ti.Field]:
    """The seven per-voxel fields of one yarn domain on ONE FieldsBuilder."""
    n = int(n_voxels)
    scalars = {
        name: ti.field(ti_type)
        for name in (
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
    builder = ti.FieldsBuilder()
    builder.dense(ti.i, n).place(
        *scalars.values(),
        contact_state,
        contact_state_accepted,
        a1_locked,
        a1_locked_accepted,
    )
    builder.finalize()
    return {
        **scalars,
        "contact_state": contact_state,
        "contact_state_accepted": contact_state_accepted,
        "a1_locked": a1_locked,
        "a1_locked_accepted": a1_locked_accepted,
    }


def attach_yarn_cohesive_fields(
    domain_manager: MaterialDomainManager,
    materials: dict[int, Any],
    material_configs: Sequence[Any],
    spacing_xyz: Sequence[float],
    ti_type: Any,
    *,
    formulation: str = "small_strain",
    normal_varies: bool = False,
    a1_latch: str = "live",
    snapback_fence_policy: str = "reject",
    cohesive_phase_mass: str = "reduced",
    slab: Any = None,
) -> int:
    """Attach :class:`YarnCohesiveDomainData` to every pure PFF domain that asks for it.

    Returns the number of domains attached. Raises unless the domain is small-strain,
    pure, non-plastic, ``xi = 2`` spall PF, and not stiffness-split.

    On x slabs (``slab``) the call is a collective; the count is that of this rank's domains.
    """
    h = tuple(float(v) for v in spacing_xyz)
    if len(h) != 3:
        raise ValueError(f"spacing_xyz must be (hx, hy, hz); got {spacing_xyz!r}")
    shape = tuple(int(s) for s in domain_manager._shape)
    families = build_fiber_families(
        domain_manager,
        materials,
        material_configs,
        h,
        shape,
        ti_type,
        formulation=formulation,
        a1_latch=a1_latch,
        snapback_fence_policy=snapback_fence_policy,
        cohesive_phase_mass=cohesive_phase_mass,
        slab=slab,
    )
    domain_manager.fiber_families = families

    def attach() -> int:
        return _attach_planes(
            domain_manager,
            materials,
            material_configs,
            h,
            shape,
            ti_type,
            families,
            formulation=formulation,
            normal_varies=normal_varies,
            a1_latch=a1_latch,
            snapback_fence_policy=snapback_fence_policy,
            cohesive_phase_mass=cohesive_phase_mass,
        )

    return attach() if slab is None else slab.build("the yarn crack planes", attach)


def _attach_planes(
    domain_manager: MaterialDomainManager,
    materials: dict[int, Any],
    material_configs: Sequence[Any],
    h: tuple[float, float, float],
    shape: tuple[int, int, int],
    ti_type: Any,
    families: dict[int, FiberFamilyState],
    *,
    formulation: str,
    normal_varies: bool,
    a1_latch: str,
    snapback_fence_policy: str,
    cohesive_phase_mass: str,
) -> int:
    """The transverse planes of the domains of this process."""
    new_domains = []
    n_attached = 0
    for domain in domain_manager.domains:
        block = (
            yarn_cohesive_block_for(material_configs, domain.mat_id)
            if domain.constitutive_kind == "standard"
            else None
        )
        if block is None:
            new_domains.append(domain)
            continue
        if formulation != "small_strain":
            raise NotImplementedError(
                "yarn_cohesive is a small-strain family (closed-form condensation on "
                f"the constant stiffness); got formulation={formulation!r}."
            )
        if not (domain.phys_flags & PHYS_PFF):
            raise RuntimeError(
                f"yarn_cohesive material id={domain.mat_id} is not PHYS_PFF-flagged; "
                "the material must carry a PF_model."
            )
        if domain.phys_flags & PHYS_PLASTIC:
            raise ValueError(
                f"yarn_cohesive material id={domain.mat_id} must be stateless elastic."
            )
        cm = materials[domain.mat_id]
        if callable(getattr(cm, "eval_spectral_pf", None)):
            raise ValueError(
                f"yarn_cohesive material id={domain.mat_id}: a stiffness-split mechanics "
                "(spectral / modal_amor) cannot be combined with the crack plane."
            )
        pf = getattr(cm, "PF_Spall", None)
        if pf is None or not bool(getattr(cm, "has_spall", False)):
            raise ValueError(
                f"yarn_cohesive material id={domain.mat_id} needs its UniPF_Frac on the "
                "spall slot (pf_type='spall')."
            )
        if abs(float(pf.Params.xi) - 2.0) > 1e-12:
            raise ValueError("yarn_cohesive carrier must be the xi=2 family")
        elastic = cm.StressModel.elastic
        C4 = stiffness_tensor_of(elastic)
        ops = pure_voxel_operators(C4, np.asarray(block.normal, dtype=np.float64))
        n = ops.normal
        eta, s_c, density_mode = resolve_crack_density(
            block, n, h, float(pf.Params.ell), float(pf.Params.c_alpha)
        )
        G_Ic = float(pf.Params.Gc)
        sigma_n = float(block.sigma_n)
        sigma_s = float(block.sigma_s) if block.sigma_s is not None else sigma_n
        G_IIc = float(block.G_IIc) if block.G_IIc is not None else G_Ic
        beta = float(block.beta)
        K_n, K_s = cohesive_penalty_stiffness(ops.acoustic_eff, n, eta, beta)
        fence = snapback_fence(ops.acoustic_eff, n, eta, G_Ic, sigma_n, G_IIc, sigma_s)
        margin_i = float(fence.margin_mode_i)
        margin_ii = float(fence.margin_mode_ii)
        enforce_snapback_fence(
            policy=snapback_fence_policy,
            family="yarn_cohesive",
            material_id=int(domain.mat_id),
            fence=fence,
            stacklevel=5,
        )
        params = {
            "sigma_n": sigma_n,
            "sigma_s": sigma_s,
            "G_Ic": G_Ic,
            "G_IIc": G_IIc,
            "bk_eta": float(block.bk_eta),
            "beta": beta,
            "kappa_Gamma": float(interface_residual_stiffness(float(pf.Params.kappa), beta)),
            "ell": float(pf.Params.ell),
            "c_alpha": float(pf.Params.c_alpha),
            "eta_Gamma": eta,
            "crack_spacing": s_c,
            "crack_density": density_mode,
            "snapback_margin_mode_i": margin_i,
            "snapback_margin_mode_ii": margin_ii,
        }
        n_vox = int(domain.n_voxels)
        fields = _allocate_yarn_fields(n_vox, ti_type)
        # Zero-initialized history = un-initiated, contact_state 0 = tension.
        record = YarnCohesiveDomainData(
            normal_unit=n,
            eta_Gamma=eta,
            beta=beta,
            K_n_ref=float(K_n),
            K_s_ref=float(K_s),
            acoustic_ref=ops.acoustic_eff,
            params=params,
            normal_varies=normal_varies,
            a1_latch=a1_latch,
            cohesive_phase_mass=cohesive_phase_mass,
            fiber=(
                _yarn_fiber_slice(
                    families[int(domain.mat_id)], domain, C4, n, normal_varies=normal_varies
                )
                if int(domain.mat_id) in families
                else None
            ),
            **fields,
        )
        _bake_plane_constants(domain, elastic, record, shape)
        _seed_yarn_coefficients(
            domain.voxel_indices,
            int(shape[1]),
            int(shape[2]),
            elastic,
            record,
            G_Ic,
            sigma_n,
            params["ell"],
            params["c_alpha"],
        )
        record.a1_accepted.copy_from(record.a1)
        new_domains.append(replace(domain, yarn_cohesive=record))
        n_attached += 1
    domain_manager.domains = new_domains
    # The loop replaced the domain records: re-point every family at the live ones.
    for state in families.values():
        state.participants = fiber_family_participants(
            domain_manager,
            materials,
            state.mat_id,
            include_pairs=state.include_pairs,
            include_multiphase=bool(getattr(state, "include_multiphase", False)),
        )
    return n_attached


def _material_pf_params(material_configs: Sequence[Any], mat_id: int):
    from tifft.Sim_managers.config.schema import PFParams

    for cfg in material_configs:
        if int(getattr(cfg, "id", -1)) != int(mat_id):
            continue
        pf = getattr(cfg, "PF_model", None)
        params = getattr(pf, "params", None) if pf is not None else None
        return params if isinstance(params, PFParams) else None
    return None


def build_fiber_pf_model(yarn_pf_params: Any, fib_cfg: Any, X_t: float, E_ref: float, ti_type: Any):
    """The fiber plane's own ``UniPF_Frac`` (Wu ``xi = 2``): ``Gc = G_Ic,F``, ``ell = ell_F``.

    ``E_ref`` (axial modulus) only stamps the reference ``a1``; per-voxel ``a1`` overrides it.
    """
    from tifft.Sim_managers.config.schema import pf_params_for_builder

    raw = dict(pf_params_for_builder(yarn_pf_params))
    formulation = str(getattr(fib_cfg, "formulation", "cohesive_plane"))
    raw["Gc"] = float(fib_cfg.G_Ic)
    if fib_cfg.ell is not None:
        raw["ell"] = float(fib_cfg.ell)
    if fib_cfg.kappa is not None:
        raw["kappa"] = float(fib_cfg.kappa)
    if formulation == "wu_nguyen_axial":
        # Wu--Nguyen (JMPS 119, eqs. 2.37--2.38): calibrated by (E_a, X_t, G_F, ell), no penalty.
        raw["model"] = "wu_pfczm"
        raw["ft"] = float(X_t)
        raw["softening"] = str(fib_cfg.softening)
        for key in ("sigma_n", "sigma_s", "G_IIc", "bk_eta", "beta", "E", "a1"):
            raw.pop(key, None)
    else:
        raw["sigma_n"] = float(X_t)
        raw["beta"] = float(fib_cfg.beta)
        for key in ("sigma_s", "G_IIc", "bk_eta", "E", "ft", "a1"):
            raw.pop(key, None)
    params = normalize_pf_params(raw, elastic_E=float(E_ref))
    decomp = SPALL(StrainEnergyDecomposition(ti_type=ti_type), use_EOS=False)
    return UniPF_Frac(params, decomp_adapter=decomp, drive_mode="vol+", ti_type=ti_type)


def pair_descriptor_for(materials: dict[int, Any], domain) -> Any:
    """The pair descriptor (runtime material slot 4..9) of a linear ``composite_pair`` domain."""
    if getattr(domain, "constitutive_kind", "standard") != "composite_pair":
        return None
    data = getattr(domain, "composite_data", None)
    if data is None or getattr(data, "C_eff_p2", None) is None:
        return None  # finite family: no closed-form condensation to refresh
    desc = materials.get(int(domain.mat_id))
    if desc is None or not hasattr(desc, "phase_plus_id"):
        return None
    return desc


def multiphase_descriptor_for(materials: dict[int, Any], domain) -> Any:
    """Linear Voigt-mixture descriptor of a small-strain multiphase domain."""
    if getattr(domain, "constitutive_kind", "standard") != "composite_multiphase":
        return None
    data = getattr(domain, "composite_data", None)
    if data is None or getattr(data, "C_eff_p2", None) is None:
        return None
    desc = materials.get(int(domain.mat_id))
    if desc is None or not hasattr(desc, "phase_ids"):
        return None
    phase_ids = tuple(int(v) for v in desc.phase_ids)
    fractions = getattr(data, "phase_fractions", None)
    if fractions is None or len(fractions.shape) != 2 or int(fractions.shape[1]) != len(phase_ids):
        return None
    return desc


def fiber_participant_flats(domain, materials: dict[int, Any], mat_id: int) -> np.ndarray:
    """Flat voxels where ``mat_id`` has positive constituent volume."""
    flat = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int64)
    mixture = multiphase_descriptor_for(materials, domain)
    if mixture is None:
        return flat
    phase_ids = tuple(int(v) for v in mixture.phase_ids)
    if int(mat_id) not in phase_ids:
        return np.empty(0, dtype=np.int64)
    column = phase_ids.index(int(mat_id))
    fraction = np.asarray(domain.composite_data.phase_fractions.to_numpy())[:, column]
    return flat[fraction > 0.0]


def fiber_family_participants(
    domain_manager: MaterialDomainManager,
    materials: dict[int, Any],
    mat_id: int,
    *,
    include_pairs: bool,
    include_multiphase: bool = False,
) -> list[Any]:
    """Domains carrying fibers of yarn ``mat_id``: its pure domains plus, optionally,
    linear pair / multiphase domains containing it (one channel across the boundary)."""
    out = []
    for domain in domain_manager.domains:
        if domain.constitutive_kind == "standard" and int(domain.mat_id) == int(mat_id):
            out.append(domain)
            continue
        if not include_pairs:
            continue
        desc = pair_descriptor_for(materials, domain)
        if desc is not None and int(mat_id) in {
            int(desc.phase_plus_id),
            int(desc.phase_minus_id),
        }:
            out.append(domain)
            continue
        if include_multiphase:
            mixture = multiphase_descriptor_for(materials, domain)
            if (
                mixture is not None
                and int(mat_id) in {int(v) for v in mixture.phase_ids}
                and fiber_participant_flats(domain, materials, mat_id).size > 0
            ):
                out.append(domain)
    return out


def unsupported_axial_participants(
    domain_manager: MaterialDomainManager, materials: dict[int, Any], mat_id: int
) -> list[tuple[int, str]]:
    """Composite domains carrying ``mat_id`` without a supported linear-pair route."""
    unsupported: list[tuple[int, str]] = []
    for domain in domain_manager.domains:
        kind = str(getattr(domain, "constitutive_kind", "standard"))
        if kind not in ("composite_pair", "composite_multiphase"):
            continue
        desc = materials.get(int(domain.mat_id))
        phase_ids: tuple[int, ...] = ()
        if desc is not None and hasattr(desc, "phase_plus_id"):
            phase_ids = (int(desc.phase_plus_id), int(desc.phase_minus_id))
        elif desc is not None and hasattr(desc, "phase_ids"):
            phase_ids = tuple(int(v) for v in desc.phase_ids)
        if int(mat_id) not in phase_ids:
            continue
        supported = (
            pair_descriptor_for(materials, domain)
            if kind == "composite_pair"
            else multiphase_descriptor_for(materials, domain)
        )
        if supported is None:
            unsupported.append((int(domain.mat_id), kind))
    return unsupported


def build_fiber_families(
    domain_manager: MaterialDomainManager,
    materials: dict[int, Any],
    material_configs: Sequence[Any],
    h: tuple[float, float, float],
    shape: tuple[int, int, int],
    ti_type: Any,
    *,
    formulation: str = "small_strain",
    include_pairs: bool = True,
    a1_latch: str = "live",
    snapback_fence_policy: str = "reject",
    cohesive_phase_mass: str = "reduced",
    slab: Any = None,
) -> dict[int, FiberFamilyState]:
    """One :class:`FiberFamilyState` per yarn material with a ``fiber_rupture`` block.

    The active set is the union of the participants' voxels as sorted C-order flat
    indices; each participant's record order is a sub-sequence of it. On x slabs (``slab``) the
    call is a collective and every rank gets the same families.
    """
    families: dict[int, FiberFamilyState] = {}
    for cfg in material_configs:
        mat_id = int(getattr(cfg, "id", -1))
        block = yarn_cohesive_block_for(material_configs, mat_id)
        fib_cfg = getattr(block, "fiber_rupture", None) if block is not None else None
        if fib_cfg is None:
            continue

        def arguments(mat_id=mat_id, block=block, fib_cfg=fib_cfg) -> tuple[Any, ...] | None:
            return _fiber_family_arguments(
                domain_manager,
                materials,
                material_configs,
                h,
                shape,
                ti_type,
                mat_id=mat_id,
                block=block,
                fib_cfg=fib_cfg,
                formulation=formulation,
                include_pairs=include_pairs,
                a1_latch=a1_latch,
                snapback_fence_policy=snapback_fence_policy,
                cohesive_phase_mass=cohesive_phase_mass,
                slab=slab,
            )

        what = f"the fiber channel of material {mat_id}"
        prepared = arguments() if slab is None else slab.build(what, arguments)
        if prepared is None:
            continue
        kwargs, participants = prepared
        state = FiberFamilyState(**kwargs)
        state.params["coverage"] = dict(state.coverage)
        state.participants = list(participants)
        state.include_pairs = bool(include_pairs)
        state.include_multiphase = state.is_axial_pf
        families[mat_id] = state
    return families


def _fiber_family_arguments(
    domain_manager: MaterialDomainManager,
    materials: dict[int, Any],
    material_configs: Sequence[Any],
    h: tuple[float, float, float],
    shape: tuple[int, int, int],
    ti_type: Any,
    *,
    mat_id: int,
    block: Any,
    fib_cfg: Any,
    formulation: str,
    include_pairs: bool,
    a1_latch: str,
    snapback_fence_policy: str,
    cohesive_phase_mass: str,
    slab: Any,
) -> tuple[dict[str, Any], list[Any]] | None:
    """The arguments of one :class:`FiberFamilyState` and its participants; ``None`` without any."""
    formulation_F = str(getattr(fib_cfg, "formulation", "cohesive_plane"))
    if formulation_F == "wu_nguyen_axial":
        unsupported = unsupported_axial_participants(domain_manager, materials, mat_id)
        if unsupported:
            details = ", ".join(
                f"runtime material {runtime_id} ({kind})" for runtime_id, kind in unsupported
            )
            raise NotImplementedError(
                f"fiber_rupture material id={mat_id}: wu_nguyen_axial cannot be "
                f"attached to {details}; only pure-yarn, small-strain linear "
                "two-constituent pair, and linear Taylor multiphase domains are supported"
            )
    participants = fiber_family_participants(
        domain_manager,
        materials,
        mat_id,
        include_pairs=include_pairs,
        include_multiphase=formulation_F == "wu_nguyen_axial",
    )
    present = bool(participants)
    if slab is not None:
        # A slab may hold no voxel of the material; every rank has the family still.
        facts = domain_manager.facts
        counts = dict(zip(facts.mat_ids, facts.voxel_counts, strict=True))
        present = mat_id in counts
    if not present:
        if formulation_F == "wu_nguyen_axial":
            raise RuntimeError(
                f"fiber_rupture material id={mat_id}: wu_nguyen_axial has no "
                "pure-yarn or supported linear-composite voxels"
            )
        return None
    if formulation != "small_strain":
        raise NotImplementedError("fiber_rupture is a small-strain family")
    cm = materials[mat_id]
    elastic = cm.StressModel.elastic
    C4 = stiffness_tensor_of(elastic)
    n_T = np.asarray(block.normal, dtype=np.float64)
    n_T = n_T / np.linalg.norm(n_T)
    a = np.asarray(fib_cfg.fiber_axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    if abs(float(a @ n_T)) > 1e-6:
        raise ValueError(
            f"fiber_rupture material id={mat_id}: fiber_axis must be orthogonal to the "
            f"transverse normal; a·n = {float(a @ n_T):.3e}."
        )
    ops2 = two_plane_operators(C4, n_T, a)
    A_FF = ops2.A_FF
    E_axial = float(a @ A_FF @ a)  # C_aaaa, the modulus the plane sees (calibration only)
    yarn_pf_params = _material_pf_params(material_configs, mat_id)
    if yarn_pf_params is None:
        raise RuntimeError(f"fiber_rupture: no PFParams found for material id={mat_id}")
    X_t = float(fib_cfg.X_t)
    pf_F = build_fiber_pf_model(yarn_pf_params, fib_cfg, X_t, E_axial, ti_type)
    ell_F = float(pf_F.Params.ell)
    c_alpha = float(pf_F.Params.c_alpha)
    G_Ic_F = float(pf_F.Params.Gc)
    kappa_F = float(pf_F.Params.kappa)
    beta_F = float(fib_cfg.beta)
    eta_F, s_F, density_mode = resolve_crack_density(fib_cfg, a, h, ell_F, c_alpha)
    if formulation_F == "wu_nguyen_axial":
        # Wu--Nguyen admissibility: a1 >= 3/2 <=> ell <= 8 E_a G_F / (3 pi X_t^2).
        a1 = float(pf_F.Params.a1)
        ell_max = wu_nguyen_length_limit(E_axial, G_Ic_F, X_t)
        if a1 < 1.5:
            raise ValueError(
                f"fiber_rupture material id={mat_id}: wu_nguyen_axial violates "
                f"a1 >= 1.5 (a1={a1:.6g}); ell={ell_F:.6g} mm exceeds "
                f"8 E_axial G_Ic/(3 pi X_t^2)={ell_max:.6g} mm for "
                f"E_axial={E_axial:.6g} MPa, X_t={X_t:.6g} MPa, "
                f"G_Ic={G_Ic_F:.6g} N/mm. Reduce ell or use source-grounded "
                "material data within the admissible regime."
            )
        K_n, K_s = 0.0, 0.0
        margin = a1 / 1.5
        kappa_Gamma = kappa_F
    else:
        K_n, K_s = cohesive_penalty_stiffness(A_FF, a, eta_F, beta_F)
        fence = snapback_fence(A_FF, a, eta_F, G_Ic_F, X_t)
        margin = float(fence.margin_mode_i)
        kappa_Gamma = float(interface_residual_stiffness(kappa_F, beta_F))
    if formulation_F == "cohesive_plane":
        enforce_snapback_fence(
            policy=snapback_fence_policy,
            family="fiber_rupture",
            material_id=mat_id,
            fence=fence,
            mode_ii=False,
            stacklevel=6,
        )
    union = np.unique(
        np.concatenate(
            [
                np.empty(0, dtype=np.int64),
                *(fiber_participant_flats(d, materials, mat_id) for d in participants),
            ]
        )
    )
    params = {
        "formulation": formulation_F,
        "softening": str(getattr(fib_cfg, "softening", "linear")),
        "X_t": X_t,
        "G_Ic": G_Ic_F,
        "ell": ell_F,
        "c_alpha": c_alpha,
        "kappa": kappa_F,
        "kappa_Gamma": kappa_Gamma,
        # Axial PF-CZM has no interface spring: export beta as None.
        "beta": None if formulation_F == "wu_nguyen_axial" else beta_F,
        "eta_F": eta_F,
        "crack_spacing": s_F,
        "crack_density": density_mode,
        "E_axial": E_axial,
        "ell_max": (
            wu_nguyen_length_limit(E_axial, G_Ic_F, X_t)
            if formulation_F == "wu_nguyen_axial"
            else None
        ),
        "snapback_margin": margin,
        "isolated_voxels": str(fib_cfg.isolated_voxels),
        "drive_envelope": str(getattr(fib_cfg, "drive_envelope", "live")),
        "participants": [
            {
                "mat_id": int(d.mat_id),
                "kind": str(d.constitutive_kind),
                "n_voxels": int(d.n_voxels),
            }
            for d in participants
        ]
        if slab is None
        else [{"mat_id": mat_id, "kind": "standard", "n_voxels": counts[mat_id]}],
    }
    arguments = {
        "mat_id": mat_id,
        "formulation": formulation_F,
        "axis_unit": a,
        "eta_F": eta_F,
        "beta": beta_F,
        "K_n_ref": float(K_n),
        "K_s_ref": float(K_s),
        "acoustic_ref": A_FF,
        "kappa_Gamma": kappa_Gamma,
        "X_t": X_t,
        "G_Ic": G_Ic_F,
        "ell": ell_F,
        "c_alpha": c_alpha,
        "pf": pf_F,
        "params": params,
        "active_flat": union,
        "shape": shape,
        "spacing": h,
        "isolated_voxels": str(fib_cfg.isolated_voxels),
        "drive_envelope": str(getattr(fib_cfg, "drive_envelope", "live")),
        "a1_latch": a1_latch,
        "cohesive_phase_mass": cohesive_phase_mass,
        "ti_type": ti_type,
        "slab": slab,
    }
    return arguments, participants


def _yarn_fiber_slice(
    state: FiberFamilyState,
    domain,
    C4: np.ndarray,
    normal_T: np.ndarray,
    *,
    normal_varies: bool,
) -> YarnFiberPlaneData:
    """The pure-yarn slice of family ``state`` on ``domain`` (record order -> channel dof)."""
    n = np.asarray(normal_T, dtype=np.float64)
    ops2 = two_plane_operators(C4, n, state.axis_unit)
    dof = state.dof_map_for(domain.voxel_indices.to_numpy())
    return YarnFiberPlaneData(
        state=state,
        dof=dof,
        cross_acoustic_ref=ops2.A_TF,
        normal_varies=normal_varies,
    )
