"""Compact local-CZM (Chen-2021) interface record of composite pair boxels.

Entry points: ``attach_local_czm_fields``, ``gather_local_czm_strain``,
``solve_local_czm_record``. The surface-jump solve runs on device
(``ticonstit.CompositeLocalCZM_ti``) and writes the record's fields in place;
only diagnostics (``read_local_czm_stats``) and the ``strict`` certificate sync.
"""

# No ``from __future__ import annotations``: it would stringify ``ti.template()`` arguments.

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import taichi as ti

from ticonstit.CohesiveChen2021 import Chen2021HostParams, resolve_chen2021_params
from ticonstit.CompositeLocalCZM import CONSTITUENT_SPLITS
from ticonstit.CompositeLocalCZM_ti import (
    LocalCZMDeviceInputs,
    LocalCZMDeviceSolver,
    LocalCZMDeviceState,
    LocalCZMDeviceStats,
    allocate_device_stats,
    read_device_stats,
    upload_device_inputs,
)
from tifft.domains.composite_boxel_fields import unravel_flat_indices
from tifft.domains.material_domain_manager import MaterialDomainManager


class LocalCZMDeviceHandle:
    """Mutable device solve context of one record; ``inputs``/``state`` alias its fields.

    ``eps_record`` is the ``(n, 3, 3)`` gathered strain; ``stats`` holds the ``STATS_*`` slots.
    """

    def __init__(
        self,
        n_voxels: int,
        solver: LocalCZMDeviceSolver,
        inputs: LocalCZMDeviceInputs,
        state: LocalCZMDeviceState,
        eps_record: ti.Field,
        stats: LocalCZMDeviceStats,
    ):
        self.n_voxels = int(n_voxels)
        self.solver = solver
        self.inputs = inputs
        self.state = state
        self.eps_record = eps_record
        self.stats = stats
        # Export d(recovered drive)/dd each solve; here because LocalCZMDomainData is frozen.
        self.drive_derivative = False


@dataclass(frozen=True)
class LocalCZMDomainData:
    """Per-pair-boxel Chen-2021 interface record (geometry + transaction)."""

    n_unit: ti.Field
    a_gamma: ti.Field
    f_yarn: ti.Field
    f_matrix: ti.Field
    sheet_id: ti.Field
    z_accepted: ti.Field
    #: per-voxel bulk-PF constituent degradations ``g_a(d)``; 1.0 = undegraded
    g_yarn: ti.Field
    g_matrix: ti.Field
    z: ti.Field
    s: ti.Field
    q_cache: ti.Field
    traction: ti.Field
    stress_cache: ti.Field
    C_alg_p2: ti.Field
    #: recovered per-constituent outputs of the last solve (transactional)
    trace_yarn: ti.Field
    trace_matrix: ti.Field
    psi_plus_yarn: ti.Field
    psi_minus_yarn: ti.Field
    psi_plus_matrix: ti.Field
    psi_minus_matrix: ti.Field
    closed_yarn: ti.Field
    closed_matrix: ti.Field
    #: ``dg_a/dd`` in, ``d(recovered drive)/dd`` out; transactional, as the phase mass reads them
    dg_yarn: ti.Field
    dg_matrix: ti.Field
    dtrace_yarn: ti.Field
    dtrace_matrix: ti.Field
    dpsi_plus_yarn: ti.Field
    dpsi_plus_matrix: ti.Field
    params: Chen2021HostParams
    C_yarn: np.ndarray
    C_matrix: np.ndarray
    yarn_phase_id: int
    matrix_phase_id: int
    residual_mode: str = "nonlinear"
    #: ``none`` | ``constituent_degradation`` -- how bulk PF reaches this boxel
    bulk_coupling: str = "none"
    #: each constituent's law in the local solve: ``scalar`` | ``modal_amor``
    split_yarn: str = "scalar"
    split_matrix: str = "scalar"
    device: Any = None

    @property
    def transaction_fields(self) -> tuple[tuple[str, ti.Field], ...]:
        """Fields the load-step transaction snapshots and restores.

        Every field read between solves is here, including the recovered
        traces, split energies and closed-set masks; a rejected trial must not
        leak them. Device outputs rewritten before any read are excluded.
        """
        return (
            ("z_accepted", self.z_accepted),
            ("g_yarn", self.g_yarn),
            ("g_matrix", self.g_matrix),
            ("z", self.z),
            ("s", self.s),
            ("q_cache", self.q_cache),
            ("traction", self.traction),
            ("stress_cache", self.stress_cache),
            ("C_alg_p2", self.C_alg_p2),
            ("trace_yarn", self.trace_yarn),
            ("trace_matrix", self.trace_matrix),
            ("psi_plus_yarn", self.psi_plus_yarn),
            ("psi_minus_yarn", self.psi_minus_yarn),
            ("psi_plus_matrix", self.psi_plus_matrix),
            ("psi_minus_matrix", self.psi_minus_matrix),
            ("closed_yarn", self.closed_yarn),
            ("closed_matrix", self.closed_matrix),
            ("dg_yarn", self.dg_yarn),
            ("dg_matrix", self.dg_matrix),
            ("dtrace_yarn", self.dtrace_yarn),
            ("dtrace_matrix", self.dtrace_matrix),
            ("dpsi_plus_yarn", self.dpsi_plus_yarn),
            ("dpsi_plus_matrix", self.dpsi_plus_matrix),
        )


def _card_raw(card: Any) -> dict:
    return card.model_dump() if hasattr(card, "model_dump") else dict(card)


def _common_setting(interface_cfg: Any, name: str, default: str) -> str:
    """``name`` of a single card, or the one value every card of a per-pair list shares."""
    if isinstance(interface_cfg, (list, tuple)):
        values = {str(_card_raw(card).get(name, default)) for card in interface_cfg}
        if len(values) != 1:
            raise ValueError(
                f"composite_boxel.interface cards set {name} to {sorted(values)}; every card of "
                f"the list must use the same {name}"
            )
        return values.pop()
    return str(_card_raw(interface_cfg).get(name, default))


def _pair_key(card: Any) -> tuple[int, int] | None:
    """Sorted phase pair of a ``pair`` card; ``None`` for the default and for a body card."""
    pair = _card_raw(card).get("pair")
    if pair is None or pair == "default":
        return None
    return tuple(sorted(int(p) for p in pair))


def _is_default(card: Any) -> bool:
    return _card_raw(card).get("pair") == "default"


def _body_key(card: Any) -> tuple[int, int] | None:
    bodies = _card_raw(card).get("bodies")
    return None if bodies is None else tuple(sorted(int(b) for b in bodies))


def refuse_body_cards(interface_cfg: Any) -> None:
    """tifft's pairwise bundle has no body labels yet: a ``bodies`` card is refused by name."""
    if not isinstance(interface_cfg, (list, tuple)):
        return
    listed = sorted(key for key in map(_body_key, interface_cfg) if key is not None)
    if listed:
        raise ValueError(
            f"composite_boxel.interface lists body pair(s) {[list(k) for k in listed]}, but "
            "tifft's pairwise bundle has no body labels yet (its assembler and pair HDF5 files "
            "take phase labels 0-3); key the cards by pair, or run the body-labelled geometry "
            "on tifem"
        )


def interface_card_for_pair(interface_cfg: Any, phase_a: int, phase_b: int) -> Any:
    """The interface card of the unordered phase pair: the single card, or its list entry.

    A list gives the pair's own card or its ``default`` card; ``ValueError`` names the pair when
    it has neither. ``Chen2021HostParams`` and single cards govern every pair.
    """
    if not isinstance(interface_cfg, (list, tuple)):
        return interface_cfg
    key = tuple(sorted((int(phase_a), int(phase_b))))
    default = None
    for card in interface_cfg:
        if _pair_key(card) == key:
            return card
        if _is_default(card):
            default = card
    if default is None:
        raise ValueError(
            f"composite_boxel.interface has no card for phase pair {list(key)} and no "
            "'default' card; add a card with pair: "
            f"{list(key)} or one with pair: default"
        )
    return default


def unused_interface_pairs(interface_cfg: Any, present_pairs) -> list[tuple[int, int]]:
    """Sorted pairs a per-pair list names that are not among ``present_pairs`` (any order)."""
    if not isinstance(interface_cfg, (list, tuple)):
        return []
    present = {tuple(sorted((int(a), int(b)))) for a, b in present_pairs}
    keys = (_pair_key(card) for card in interface_cfg)
    return sorted(key for key in keys if key is not None and key not in present)


def resolve_interface_residual_mode(interface_cfg: Any) -> str:
    """Return the deck's ``composite_boxel.interface.residual`` selector."""
    if isinstance(interface_cfg, Chen2021HostParams):
        return "nonlinear"
    mode = _common_setting(interface_cfg, "residual", "nonlinear")
    if mode not in ("nonlinear", "condensed_linear"):
        raise ValueError(
            "composite_boxel.interface.residual must be 'nonlinear' or "
            f"'condensed_linear'; got {mode!r}"
        )
    return mode


def resolve_interface_bulk_coupling(interface_cfg: Any) -> str:
    """Return ``composite_boxel.interface.bulk_coupling`` (``none`` | ``constituent_degradation``).

    ``constituent_degradation`` lets the bulk phase field degrade each constituent
    inside the local solve.
    """
    if isinstance(interface_cfg, Chen2021HostParams):
        return "none"
    mode = _common_setting(interface_cfg, "bulk_coupling", "none")
    if mode not in ("none", "constituent_degradation"):
        raise ValueError(
            "composite_boxel.interface.bulk_coupling must be 'none' or "
            f"'constituent_degradation'; got {mode!r}"
        )
    return mode


def resolve_interface_law(interface_cfg: Any) -> Chen2021HostParams:
    """Resolve constituent-independent Chen-2021 parameters from one interface card.

    A per-pair list has no single law: pick the pair's card with :func:`interface_card_for_pair`.
    """
    if isinstance(interface_cfg, Chen2021HostParams):
        return interface_cfg
    if isinstance(interface_cfg, (list, tuple)):
        raise ValueError(
            "a per-pair composite_boxel.interface list has one law per phase pair; resolve the "
            "pair's card with interface_card_for_pair"
        )
    if hasattr(interface_cfg, "model_dump"):
        raw = interface_cfg.model_dump()
    else:
        raw = dict(interface_cfg)
    raw = {
        "t0n": raw.get("t0n"),
        "t0t": raw.get("t0t"),
        "GIc": raw.get("GIc"),
        "GIIc": raw.get("GIIc"),
        "eta": raw.get("eta", raw.get("eta_shape")),
        "mu_interface": raw.get("mu_interface", raw.get("mu", 0.0)),
        "viscosity": 0.0,
    }
    return resolve_chen2021_params(raw)


def _allocate_record(n_voxels: int, ti_type: Any) -> tuple[dict, dict]:
    """Dense SoA record, voxel index outermost; returns ``(public, aux)`` field dicts."""
    n = int(n_voxels)
    n_unit = ti.field(ti_type)
    a_gamma = ti.field(ti_type)
    f_yarn = ti.field(ti_type)
    f_matrix = ti.field(ti_type)
    sheet_id = ti.field(ti.i32)
    z_accepted = ti.field(ti_type)
    g_yarn = ti.field(ti_type)
    g_matrix = ti.field(ti_type)
    z = ti.field(ti_type)
    s = ti.field(ti_type)
    q_cache = ti.field(ti_type)
    traction = ti.field(ti_type)
    stress_cache = ti.field(ti_type)
    c_alg = ti.field(ti_type)
    s_basis = ti.field(ti_type)
    t_basis = ti.field(ti_type)
    zhat = ti.field(ti_type)
    opening_q = ti.field(ti_type)
    traction_residual = ti.field(ti_type)
    kinematics_residual = ti.field(ti_type)
    iterations = ti.field(ti.i32)
    status = ti.field(ti.i32)
    trace_yarn = ti.field(ti_type)
    trace_matrix = ti.field(ti_type)
    psi_plus_yarn = ti.field(ti_type)
    psi_minus_yarn = ti.field(ti_type)
    psi_plus_matrix = ti.field(ti_type)
    psi_minus_matrix = ti.field(ti_type)
    closed_yarn = ti.field(ti.i32)
    closed_matrix = ti.field(ti.i32)
    dg_yarn = ti.field(ti_type)
    dg_matrix = ti.field(ti_type)
    dtrace_yarn = ti.field(ti_type)
    dtrace_matrix = ti.field(ti_type)
    dpsi_plus_yarn = ti.field(ti_type)
    dpsi_plus_matrix = ti.field(ti_type)
    eps_record = ti.field(ti_type)
    builder = ti.FieldsBuilder()
    builder.dense(ti.ij, (n, 3)).place(n_unit, s, traction, s_basis, t_basis)
    builder.dense(ti.ij, (n, 6)).place(q_cache)
    builder.dense(ti.ijk, (n, 3, 3)).place(stress_cache, eps_record)
    builder.dense(ti.ijk, (n, 6, 6)).place(c_alg)
    builder.dense(ti.i, n).place(
        a_gamma,
        f_yarn,
        f_matrix,
        z_accepted,
        g_yarn,
        g_matrix,
        z,
        zhat,
        opening_q,
        traction_residual,
        kinematics_residual,
        trace_yarn,
        trace_matrix,
        psi_plus_yarn,
        psi_minus_yarn,
        psi_plus_matrix,
        psi_minus_matrix,
        dg_yarn,
        dg_matrix,
        dtrace_yarn,
        dtrace_matrix,
        dpsi_plus_yarn,
        dpsi_plus_matrix,
    )
    builder.dense(ti.i, n).place(sheet_id, iterations, status, closed_yarn, closed_matrix)
    builder.finalize()
    # g = 1 is bitwise the undamaged path.
    g_yarn.fill(1.0)
    g_matrix.fill(1.0)
    # Zero slopes give bitwise the frozen-H phase mass.
    dg_yarn.fill(0.0)
    dg_matrix.fill(0.0)
    public = {
        "n_unit": n_unit,
        "a_gamma": a_gamma,
        "f_yarn": f_yarn,
        "f_matrix": f_matrix,
        "sheet_id": sheet_id,
        "z_accepted": z_accepted,
        "g_yarn": g_yarn,
        "g_matrix": g_matrix,
        "z": z,
        "s": s,
        "q_cache": q_cache,
        "traction": traction,
        "stress_cache": stress_cache,
        "C_alg_p2": c_alg,
        "trace_yarn": trace_yarn,
        "trace_matrix": trace_matrix,
        "psi_plus_yarn": psi_plus_yarn,
        "psi_minus_yarn": psi_minus_yarn,
        "psi_plus_matrix": psi_plus_matrix,
        "psi_minus_matrix": psi_minus_matrix,
        "closed_yarn": closed_yarn,
        "closed_matrix": closed_matrix,
        "dg_yarn": dg_yarn,
        "dg_matrix": dg_matrix,
        "dtrace_yarn": dtrace_yarn,
        "dtrace_matrix": dtrace_matrix,
        "dpsi_plus_yarn": dpsi_plus_yarn,
        "dpsi_plus_matrix": dpsi_plus_matrix,
    }
    aux = {
        "s_basis": s_basis,
        "t_basis": t_basis,
        "zhat": zhat,
        "opening_q": opening_q,
        "traction_residual": traction_residual,
        "kinematics_residual": kinematics_residual,
        "iterations": iterations,
        "status": status,
        "eps_record": eps_record,
        "q_cache_flag": ti.field(ti.i32, shape=()),
    }
    return public, aux


def build_local_czm_record(
    normals,
    a_gamma,
    f_yarn,
    f_matrix,
    sheet_id,
    c_yarn,
    c_matrix,
    params: Chen2021HostParams,
    *,
    ti_type: Any = ti.f64,
    yarn_phase_id: int = 1,
    matrix_phase_id: int = 0,
    residual_mode: str = "nonlinear",
    bulk_coupling: str = "none",
    split_yarn: str = "scalar",
    split_matrix: str = "scalar",
) -> LocalCZMDomainData:
    """Allocate one record, build its device solver and warm-start it at zero strain.

    The warm start writes the intact condensed tangent ``C_alg_p2``; f64 only.
    """
    for name, split in (("split_yarn", split_yarn), ("split_matrix", split_matrix)):
        if split not in CONSTITUENT_SPLITS:
            raise ValueError(f"{name}={split!r}; expected one of {CONSTITUENT_SPLITS}")
    if ti_type != ti.f64:
        raise ValueError(
            "the local-CZM device solve is f64-only (its gates live at 1e-13); "
            f"got ti_type={ti_type}"
        )
    n_arr = np.ascontiguousarray(normals, dtype=np.float64).reshape(-1, 3)
    n_pts = int(n_arr.shape[0])
    public, aux = _allocate_record(n_pts, ti_type)
    inputs = LocalCZMDeviceInputs(
        n_unit=public["n_unit"],
        a_gamma=public["a_gamma"],
        f_yarn=public["f_yarn"],
        f_matrix=public["f_matrix"],
        z_accepted=public["z_accepted"],
        q_cache=public["q_cache"],
        q_cache_flag=aux["q_cache_flag"],
        g_yarn=public["g_yarn"],
        g_matrix=public["g_matrix"],
        dg_yarn=public["dg_yarn"],
        dg_matrix=public["dg_matrix"],
    )
    state = LocalCZMDeviceState(
        q_l=public["q_cache"],
        s=public["s"],
        s_basis=aux["s_basis"],
        t=public["traction"],
        t_basis=aux["t_basis"],
        z=public["z"],
        zhat=aux["zhat"],
        opening_q=aux["opening_q"],
        stress_bar=public["stress_cache"],
        C_alg_p2=public["C_alg_p2"],
        traction_residual=aux["traction_residual"],
        kinematics_residual=aux["kinematics_residual"],
        iterations=aux["iterations"],
        status=aux["status"],
        trace_yarn=public["trace_yarn"],
        trace_matrix=public["trace_matrix"],
        psi_plus_yarn=public["psi_plus_yarn"],
        psi_minus_yarn=public["psi_minus_yarn"],
        psi_plus_matrix=public["psi_plus_matrix"],
        psi_minus_matrix=public["psi_minus_matrix"],
        closed_yarn=public["closed_yarn"],
        closed_matrix=public["closed_matrix"],
        dtrace_yarn=public["dtrace_yarn"],
        dtrace_matrix=public["dtrace_matrix"],
        dpsi_plus_yarn=public["dpsi_plus_yarn"],
        dpsi_plus_matrix=public["dpsi_plus_matrix"],
        diagnostics=False,
    )
    upload_device_inputs(
        inputs,
        n_arr,
        a_gamma,
        f_yarn,
        f_matrix,
        np.zeros(n_pts, dtype=np.float64),
    )
    public["sheet_id"].from_numpy(np.ascontiguousarray(sheet_id, dtype=np.int32).reshape(n_pts))
    c_y = np.asarray(c_yarn, dtype=np.float64)
    c_m = np.asarray(c_matrix, dtype=np.float64)
    solver = LocalCZMDeviceSolver(
        c_y, c_m, params, split_yarn=split_yarn, split_matrix=split_matrix
    )
    handle = LocalCZMDeviceHandle(
        n_pts, solver, inputs, state, aux["eps_record"], allocate_device_stats()
    )
    record = LocalCZMDomainData(
        **public,
        params=params,
        C_yarn=c_y,
        C_matrix=c_m,
        yarn_phase_id=int(yarn_phase_id),
        matrix_phase_id=int(matrix_phase_id),
        residual_mode=residual_mode,
        bulk_coupling=str(bulk_coupling),
        split_yarn=str(split_yarn),
        split_matrix=str(split_matrix),
        device=handle,
    )
    solve_local_czm_record(record, with_tangent=True, use_q_cache=False)
    return record


@ti.kernel
def _gather_strain_kernel(
    idx_list: ti.template(),
    strain: ti.template(),
    ny: ti.i32,
    nz: ti.i32,
    dst: ti.template(),
):
    """``dst[k] = strain[unflatten(idx_list[k])]``, C-order; unsymmetrised (the solve does it)."""
    for k in range(idx_list.shape[0]):
        flat = idx_list[k]
        x = flat // (ny * nz)
        y = (flat // nz) % ny
        z = flat % nz
        e = strain[x, y, z]
        for a, b in ti.static(ti.ndrange(3, 3)):
            dst[k, a, b] = e[a, b]


def gather_local_czm_strain(record: LocalCZMDomainData, idx_list: ti.Field, strain: ti.Field, dims):
    """Gather the record's voxels of a 3-D ``ti.Matrix.field`` strain (no host round trip)."""
    handle = record.device
    _gather_strain_kernel(idx_list, strain, int(dims[1]), int(dims[2]), handle.eps_record)


def solve_local_czm_record(
    record: LocalCZMDomainData, *, with_tangent: bool, use_q_cache: bool | None = None
) -> None:
    """Local surface-jump solve of every voxel at the gathered strain against accepted ``z_n``.

    ``use_q_cache=None`` warm-starts iff any ``q_cache`` entry is nonzero (decided on
    device). No host sync.
    """
    h = record.device
    h.solver.solve(
        h.n_voxels,
        h.eps_record,
        h.inputs,
        h.state,
        use_q_cache=use_q_cache,
        return_tangent=bool(with_tangent),
        drive_derivative=bool(getattr(h, "drive_derivative", False)),
    )
    h.solver.accumulate_stats(h.n_voxels, h.state, h.stats)


def set_local_czm_degradation_slopes(record: LocalCZMDomainData, dg_yarn, dg_matrix) -> None:
    """Install ``dg_a/dd`` on one record; zeros give exactly the frozen-H phase mass."""
    from ticonstit.CompositeLocalCZM_ti import upload_degradation_slopes

    h = record.device
    upload_degradation_slopes(h.inputs, dg_yarn, dg_matrix, h.n_voxels)


def set_local_czm_constituent_degradation(record: LocalCZMDomainData, g_yarn, g_matrix) -> None:
    """Install the bulk-PF constituent degradations ``g_a(d)`` on one record.

    The pair stress is the constituent mixture, not ``g C_eff``: each constituent
    is degraded through its own law with the same ``UniPF_Frac.degradation``.
    """
    if record.bulk_coupling != "constituent_degradation":
        raise ValueError(
            "set_local_czm_constituent_degradation: this record declares "
            f"bulk_coupling={record.bulk_coupling!r}. Degrading the constituents of a "
            "record that did not declare the coupling would make a bulk damage field "
            "visible to the pair boxels and invisible to every check that validated "
            "the deck."
        )
    h = record.device
    h.solver.set_constituent_degradation(h.n_voxels, h.inputs, g_yarn, g_matrix)


def read_local_czm_constituent_degradation(record: LocalCZMDomainData):
    """``(g_yarn, g_matrix)`` currently on device (two syncs; diagnostics only)."""
    n = int(record.device.n_voxels)
    return (
        np.asarray(record.g_yarn.to_numpy(), dtype=np.float64)[:n].copy(),
        np.asarray(record.g_matrix.to_numpy(), dtype=np.float64)[:n].copy(),
    )


def read_local_czm_stats(record: LocalCZMDomainData) -> dict:
    """The record's accumulated ``STATS_*`` slots (ONE device sync)."""
    return read_device_stats(record.device.stats)


def reset_local_czm_stats(record: LocalCZMDomainData) -> None:
    """Zero the record's counters (a kernel launch, no sync)."""
    record.device.stats.stats.fill(0.0)


def raise_if_local_czm_failed(record: LocalCZMDomainData, mat_id) -> None:
    """The ``strict`` certificate: raise if the last solve left any voxel unconverged (syncs)."""
    stats = read_local_czm_stats(record)
    n_bad = int(stats["last_nonconverged_voxels"])
    if n_bad:
        raise RuntimeError(
            f"local CZM Newton failed on {n_bad} voxels of pair domain "
            f"mat_id={mat_id} (max residual {stats['max_traction_residual']:.3e}; "
            f"{int(stats['last_abnormal_voxels'])} singular/non-finite)"
        )


def attach_local_czm_fields(
    domain_manager: MaterialDomainManager,
    bundle: Any,
    physical_C4s: dict[int, np.ndarray],
    pair_descriptors: dict[int, Any],
    interface_cfg: Any,
    spacing_xyz: tuple[float, float, float] | list[float],
    ti_type: Any,
    *,
    geometry: dict[str, np.ndarray] | None = None,
    yarn_phase_id: int = 1,
    matrix_phase_id: int = 0,
    constituent_splits: dict[int, str] | None = None,
) -> None:
    """Attach compact local-CZM state to every linear composite pair domain.

    ``a_Gamma = A_Gamma / V_voxel``. ``constituent_splits`` maps a PHYSICAL phase
    id to its local law (``scalar`` | ``modal_amor``; default scalar).
    see lesson L318
    """
    splits = {int(k): str(v) for k, v in (constituent_splits or {}).items()}
    for phase, split in splits.items():
        if split not in CONSTITUENT_SPLITS:
            raise ValueError(
                f"constituent_splits[{phase}]={split!r}; expected one of {CONSTITUENT_SPLITS}"
            )
    from tiprpo.pre.microstructure.interface_area import plane_box_cut

    residual_mode = resolve_interface_residual_mode(interface_cfg)
    bulk_coupling = resolve_interface_bulk_coupling(interface_cfg)
    h = tuple(float(v) for v in spacing_xyz)
    vox_vol = float(h[0] * h[1] * h[2])
    shape = tuple(int(s) for s in domain_manager._shape)
    # Each pair's law, resolved before any record is built so a missing or unused card is
    # reported first.
    refuse_body_cards(interface_cfg)
    pair_params = {}
    for domain in domain_manager.domains:
        if domain.constitutive_kind != "composite_pair":
            continue
        desc = pair_descriptors.get(domain.mat_id)
        if desc is None:
            raise ValueError(f"local CZM pair domain mat_id={domain.mat_id} has no descriptor")
        pair = (int(desc.phase_plus_id), int(desc.phase_minus_id))
        card = interface_card_for_pair(interface_cfg, *pair)
        pair_params[domain.mat_id] = resolve_interface_law(card)
    present = [
        (int(desc.phase_plus_id), int(desc.phase_minus_id))
        for mat_id, desc in pair_descriptors.items()
        if mat_id in pair_params
    ]
    unused = unused_interface_pairs(interface_cfg, present)
    if unused:
        beyond = [list(p) for p in unused if p[0] == p[1] or max(p) >= 4]
        note = (
            f"; {beyond} cannot occur in tifft yet: the pairwise bundle holds phases 0-3 and no "
            "same-phase pairs (those need body labels)"
            if beyond
            else ""
        )
        raise ValueError(
            "composite_boxel.interface lists phase pair(s) "
            f"{[list(pair) for pair in unused]} that no pair boxel joins (pairs present: "
            f"{sorted(sorted(pair) for pair in present)}); remove the card(s) or fix the pair"
            f"{note}"
        )
    new_domains = []
    n_attached = 0
    for domain in domain_manager.domains:
        if domain.constitutive_kind != "composite_pair":
            new_domains.append(domain)
            continue
        desc = pair_descriptors.get(domain.mat_id)
        if desc is None:
            raise ValueError(f"local CZM pair domain mat_id={domain.mat_id} has no descriptor")
        idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
        i, j, k = unravel_flat_indices(idx, shape)
        c_plus = np.ascontiguousarray(bundle.c_plus[i, j, k], dtype=np.float64)
        normals = np.ascontiguousarray(bundle.normal_xyz[i, j, k], dtype=np.float64)
        plus_id = int(desc.phase_plus_id)
        minus_id = int(desc.phase_minus_id)
        pair = {plus_id, minus_id}
        if int(matrix_phase_id) in pair and int(yarn_phase_id) in pair:
            slot_yarn, slot_matrix = int(yarn_phase_id), int(matrix_phase_id)
        elif int(matrix_phase_id) in pair:
            # Woven warp/matrix or weft/matrix pair: the non-matrix phase takes the yarn slot.
            slot_matrix = int(matrix_phase_id)
            slot_yarn = minus_id if plus_id == slot_matrix else plus_id
        else:
            # Yarn/yarn boundary: the solve is slot-symmetric, keep the plus/minus order.
            slot_yarn, slot_matrix = plus_id, minus_id
        if plus_id == slot_yarn:
            f_y = c_plus
        else:
            f_y = 1.0 - c_plus
        f_m = 1.0 - f_y
        if geometry is not None and "area" in geometry:
            area = np.ascontiguousarray(geometry["area"][i, j, k], dtype=np.float64)
            sheets = np.ascontiguousarray(geometry["sheet_id"][i, j, k], dtype=np.int32)
        else:
            area, _off = plane_box_cut(c_plus, normals, h)
            sheets = np.zeros(c_plus.shape, dtype=np.int32)
        a_gamma = area / vox_vol
        if np.any(a_gamma <= 0.0):
            raise RuntimeError(
                f"local CZM pair domain mat_id={domain.mat_id} has a non-positive "
                "interface area; unsupported cells must be rejected at generate"
            )
        try:
            c_y = physical_C4s[slot_yarn]
            c_m = physical_C4s[slot_matrix]
        except KeyError as exc:
            raise ValueError("local CZM is missing yarn/matrix C4 tensors") from exc
        record = build_local_czm_record(
            normals,
            a_gamma,
            f_y,
            f_m,
            sheets,
            c_y,
            c_m,
            pair_params[domain.mat_id],
            ti_type=ti_type,
            yarn_phase_id=slot_yarn,
            matrix_phase_id=slot_matrix,
            residual_mode=residual_mode,
            bulk_coupling=bulk_coupling,
            split_yarn=splits.get(slot_yarn, "scalar"),
            split_matrix=splits.get(slot_matrix, "scalar"),
        )
        try:
            raise_if_local_czm_failed(record, domain.mat_id)
        except RuntimeError as exc:
            raise RuntimeError(f"local CZM warm start did not converge: {exc}") from exc
        new_domains.append(replace(domain, local_czm=record))
        n_attached += 1
    if n_attached == 0:
        raise RuntimeError(
            "attach_local_czm_fields: composite_boxel.interface was requested "
            "but no composite_pair domain exists"
        )
    domain_manager.domains = new_domains


def constituent_splits_from_material_configs(material_configs) -> dict[int, str]:
    """Each physical phase's local law: ``modal_amor`` iff its deck degradation is, else scalar."""
    out: dict[int, str] = {}
    for cfg in material_configs:
        pf = getattr(cfg, "PF_model", None)
        if pf is not None and getattr(pf, "mechanical_degradation", "isotropic") == "modal_amor":
            out[int(cfg.id)] = "modal_amor"
    return out
