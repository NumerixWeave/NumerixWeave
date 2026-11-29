"""Linear composite-boxel output: scatter, physical-phase averages, six-load report.

Averages are keyed by physical phase IDs 0-3 only. Off pair voxels
``combo_pair_code = 255`` and ``combo_c_plus`` / ``combo_normal`` are 0.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ticonstit.CompositeBoxel import (
    CompositeBoxelPairDescriptor,
    recover_linear_pair_fields,
)
from ticonstit.utils.elastic_tensor import (
    contract_C4,
    contract_voigt_pattern2,
    tensor4_to_mandel,
    voigt_pattern1_to_tensor4,
)
from tifft.domains.composite_boxel_fields import (
    physical_c4s_from_models,
    unravel_flat_indices,
)
from tiprpo.pre.microstructure.composite_boxel_bundle import (
    KIND_MULTIPHASE,
    KIND_PAIR,
    KIND_PURE,
    MULTIPHASE_RUNTIME,
    PAIR_CODE_NONE,
    PAIR_RUNTIME,
)

PHYSICAL_PHASE_IDS: tuple[int, int, int, int] = (0, 1, 2, 3)
COMBO_OUTPUT_FIELD_NAMES: tuple[str, ...] = (
    "combo_kind",
    "combo_pair_code",
    "combo_c_plus",
    "combo_normal",
    "physical_phase_fractions",
)
LOCAL_CZM_OUTPUT_FIELD_NAMES: tuple[str, ...] = (
    "interface_z",
    "interface_s",
    "interface_traction",
    "interface_sheet_id",
)
COMBO_KIND_SENTINEL = None
COMBO_PAIR_CODE_SENTINEL = int(PAIR_CODE_NONE)
COMBO_C_PLUS_SENTINEL = 0.0
COMBO_NORMAL_SENTINEL = (0.0, 0.0, 0.0)

# f64 tolerances for algebraic identities and the homogenized 6×6.
RTOL_IDENTITY = 1e-10
ATOL_IDENTITY = 1e-12
CEFF_SYMMETRY_RTOL = 1e-10
CEFF_SYMMETRY_ATOL = 1e-10
MANDEL_EIG_IMAG_ATOL = 1e-10
SIX_LOAD_STRAIN_SCALE = 1.0e-3

_VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_SHEAR_COLUMNS = (3, 4, 5)


def voigt6(tensor: np.ndarray) -> np.ndarray:
    """Pattern-1 6-vector ``(00, 11, 22, 01, 02, 12)``."""
    return np.array(
        [
            tensor[0, 0],
            tensor[1, 1],
            tensor[2, 2],
            tensor[0, 1],
            tensor[0, 2],
            tensor[1, 2],
        ],
        dtype=np.float64,
    )


def basis_strain(alpha: int) -> np.ndarray:
    """Unit symmetric strain for Voigt slot ``alpha`` (off-diagonals = 1)."""
    i, j = _VOIGT_PAIRS[int(alpha)]
    strain = np.zeros((3, 3), dtype=np.float64)
    strain[i, j] = 1.0
    strain[j, i] = 1.0
    return strain


def _coarse_shape(bundle: Any) -> tuple[int, int, int]:
    return tuple(int(s) for s in bundle.coarse_shape_xyz)


def scatter_combo_output_fields(
    bundle: Any,
    domain_manager: Any | None = None,
    *,
    names: tuple[str, ...] | list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Scatter compact (or, without ``domain_manager``, bundle) geometry to lattice views."""
    shape = _coarse_shape(bundle)
    kind = np.ascontiguousarray(bundle.kind, dtype=np.uint8).copy()
    pair_code = np.ascontiguousarray(bundle.pair_code, dtype=np.uint8).copy()
    fractions = np.ascontiguousarray(bundle.physical_phase_fractions, dtype=np.float64).copy()
    c_plus = np.full(shape, COMBO_C_PLUS_SENTINEL, dtype=np.float64)
    normal = np.zeros((*shape, 3), dtype=np.float64)

    if domain_manager is None:
        pair_mask = kind == KIND_PAIR
        c_plus[pair_mask] = np.asarray(bundle.c_plus, dtype=np.float64)[pair_mask]
        normal[pair_mask] = np.asarray(bundle.normal_xyz, dtype=np.float64)[pair_mask]
    else:
        for domain in domain_manager.domains:
            idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
            i, j, k = unravel_flat_indices(idx, shape)
            data = getattr(domain, "composite_data", None)
            if domain.constitutive_kind == "composite_pair" and data is not None:
                c_plus[i, j, k] = np.asarray(data.c_plus.to_numpy(), dtype=np.float64)
                normal[i, j, k] = np.asarray(data.normal_xyz.to_numpy(), dtype=np.float64)
            elif domain.constitutive_kind == "composite_multiphase" and data is not None:
                fractions[i, j, k] = np.asarray(data.phase_fractions.to_numpy(), dtype=np.float64)

    fields = {
        "combo_kind": kind,
        "combo_pair_code": pair_code,
        "combo_c_plus": c_plus,
        "combo_normal": normal,
        "physical_phase_fractions": fractions,
    }
    if names is None:
        return fields
    unknown = [name for name in names if name not in fields]
    if unknown:
        raise KeyError(
            f"unknown composite-boxel output field(s) {unknown}; "
            f"available: {list(COMBO_OUTPUT_FIELD_NAMES)}"
        )
    return {name: fields[name] for name in names}


def scatter_local_czm_output_fields(
    domain_manager: Any,
    bundle: Any,
    *,
    names: tuple[str, ...] | list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Full-lattice interface ``z``, ``s``, traction and sheet ids (no PF)."""
    shape = _coarse_shape(bundle)
    z = np.zeros(shape, dtype=np.float64)
    s = np.zeros((*shape, 3), dtype=np.float64)
    traction = np.zeros((*shape, 3), dtype=np.float64)
    sheet = np.full(shape, -1, dtype=np.int32)
    for domain in domain_manager.domains:
        local = getattr(domain, "local_czm", None)
        if local is None:
            continue
        idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
        i, j, k = unravel_flat_indices(idx, shape)
        z[i, j, k] = np.asarray(local.z.to_numpy(), dtype=np.float64)
        s[i, j, k] = np.asarray(local.s.to_numpy(), dtype=np.float64)
        traction[i, j, k] = np.asarray(local.traction.to_numpy(), dtype=np.float64)
        sheet[i, j, k] = np.asarray(local.sheet_id.to_numpy(), dtype=np.int32)
    fields = {
        "interface_z": z,
        "interface_s": s,
        "interface_traction": traction,
        "interface_sheet_id": sheet,
    }
    if names is None:
        return fields
    unknown = [name for name in names if name not in fields]
    if unknown:
        raise KeyError(
            f"unknown local-CZM output field(s) {unknown}; "
            f"available: {list(LOCAL_CZM_OUTPUT_FIELD_NAMES)}"
        )
    return {name: fields[name] for name in names}


def combo_output_field_error(name: str, available: list[str]) -> KeyError:
    """Clear KeyError when a combo diagnostic is requested without a bundle."""
    return KeyError(
        f"SimDataBridge.field_provider: output field {name!r} is a "
        "composite-boxel diagnostic and requires microstructure.type="
        "'composite_boxel_bundle'. Non-ComBo decks do not expose "
        f"{list(COMBO_OUTPUT_FIELD_NAMES)}. Available fields: {available}."
    )


def _empty_phase_maps() -> tuple[dict[int, np.ndarray], dict[int, float]]:
    acc = {p: np.zeros((3, 3), dtype=np.float64) for p in PHYSICAL_PHASE_IDS}
    mass = dict.fromkeys(PHYSICAL_PHASE_IDS, 0.0)
    return acc, mass


def _require_physical_keys(mapping: dict[int, Any]) -> None:
    extra = sorted(set(mapping) - set(PHYSICAL_PHASE_IDS))
    if extra:
        raise ValueError(
            f"physical phase maps must use IDs {list(PHYSICAL_PHASE_IDS)}; "
            f"refusing synthetic runtime IDs {extra}"
        )


@dataclass
class PhysicalPhaseReconstruction:
    """Four physical phase averages plus mixture-identity diagnostics."""

    averages: dict[int, np.ndarray | None]
    mass: dict[int, float]
    stress_bar: np.ndarray
    pair_mixture_error: float
    fallback_mixture_error: float
    n_pair: int
    n_fallback: int
    n_pure: int

    def __post_init__(self) -> None:
        _require_physical_keys(self.averages)
        _require_physical_keys(self.mass)
        if set(self.averages) != set(PHYSICAL_PHASE_IDS):
            raise ValueError(f"averages must have exactly keys {list(PHYSICAL_PHASE_IDS)}")


def _sym33(tensor: np.ndarray) -> np.ndarray:
    a = np.asarray(tensor, dtype=np.float64)
    return 0.5 * (a + a.T)


def recover_physical_phase_fields(
    bundle: Any,
    domain_manager: Any,
    models: dict[int, Any],
    strain: np.ndarray,
    stress: np.ndarray,
    physical_C4s: dict[int, np.ndarray] | None = None,
) -> PhysicalPhaseReconstruction:
    """Recover ``⟨σ⟩_p``, ``p ∈ {0,1,2,3}``; multiphase voxels use ``σ^(p) = C^(p) : ε̄``.

    Zero-mass phases map to ``None``.
    """
    c4s = physical_C4s if physical_C4s is not None else physical_c4s_from_models(models)
    shape = _coarse_shape(bundle)
    acc, mass = _empty_phase_maps()
    pair_err = 0.0
    fallback_err = 0.0
    n_pair = 0
    n_fallback = 0
    n_pure = 0

    for domain in domain_manager.domains:
        idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
        i, j, k = unravel_flat_indices(idx, shape)
        kind = domain.constitutive_kind
        if kind == "standard" and int(domain.mat_id) in PHYSICAL_PHASE_IDS:
            p = int(domain.mat_id)
            for slot in range(domain.n_voxels):
                loc = (int(i[slot]), int(j[slot]), int(k[slot]))
                acc[p] += np.asarray(stress[loc], dtype=np.float64)
                mass[p] += 1.0
                n_pure += 1
            continue
        if kind == "composite_pair":
            desc = models.get(int(domain.mat_id))
            if not isinstance(desc, CompositeBoxelPairDescriptor):
                raise ValueError(f"pair domain mat_id={domain.mat_id} has no pair descriptor")
            plus = int(desc.phase_plus_id)
            minus = int(desc.phase_minus_id)
            if plus not in PHYSICAL_PHASE_IDS or minus not in PHYSICAL_PHASE_IDS:
                raise ValueError(f"pair descriptor phases ({plus}, {minus}) are not physical")
            data = domain.composite_data
            c_plus = np.asarray(data.c_plus.to_numpy(), dtype=np.float64)
            normals = np.asarray(data.normal_xyz.to_numpy(), dtype=np.float64)
            C_plus = c4s[plus]
            C_minus = c4s[minus]
            for slot in range(domain.n_voxels):
                loc = (int(i[slot]), int(j[slot]), int(k[slot]))
                fields = recover_linear_pair_fields(
                    C_plus,
                    C_minus,
                    float(c_plus[slot]),
                    normals[slot],
                    _sym33(strain[loc]),
                )
                cp = float(c_plus[slot])
                cm = 1.0 - cp
                acc[plus] += cp * fields.stress_plus
                acc[minus] += cm * fields.stress_minus
                mass[plus] += cp
                mass[minus] += cm
                mix = fields.stress_bar
                pair_err = max(
                    pair_err,
                    float(np.max(np.abs(mix - np.asarray(stress[loc], dtype=np.float64)))),
                )
                n_pair += 1
            continue
        if kind == "composite_multiphase":
            data = domain.composite_data
            fracs = np.asarray(data.phase_fractions.to_numpy(), dtype=np.float64)
            for slot in range(domain.n_voxels):
                loc = (int(i[slot]), int(j[slot]), int(k[slot]))
                eps = _sym33(strain[loc])
                mix = np.zeros((3, 3), dtype=np.float64)
                for p in PHYSICAL_PHASE_IDS:
                    c_p = float(fracs[slot, p])
                    if c_p == 0.0:
                        continue
                    sig_p = contract_C4(c4s[p], eps)
                    acc[p] += c_p * sig_p
                    mass[p] += c_p
                    mix += c_p * sig_p
                fallback_err = max(
                    fallback_err,
                    float(np.max(np.abs(mix - np.asarray(stress[loc], dtype=np.float64)))),
                )
                n_fallback += 1

    averages: dict[int, np.ndarray | None] = {}
    for p in PHYSICAL_PHASE_IDS:
        if mass[p] == 0.0:
            averages[p] = None
        else:
            averages[p] = acc[p] / mass[p]
    stress_bar = np.mean(np.asarray(stress, dtype=np.float64), axis=(0, 1, 2))
    return PhysicalPhaseReconstruction(
        averages=averages,
        mass=mass,
        stress_bar=stress_bar,
        pair_mixture_error=pair_err,
        fallback_mixture_error=fallback_err,
        n_pair=n_pair,
        n_fallback=n_fallback,
        n_pure=n_pure,
    )


def host_boxel_stress(
    domain_manager: Any,
    models: dict[int, Any],
    strain: np.ndarray,
    physical_C4s: dict[int, np.ndarray] | None = None,
) -> np.ndarray:
    """Boxel Cauchy stress from stored ``C_eff_p2`` / isotropic Hooke."""
    c4s = physical_C4s if physical_C4s is not None else physical_c4s_from_models(models)
    shape = tuple(int(s) for s in domain_manager._shape)
    out = np.zeros((*shape, 3, 3), dtype=np.float64)
    for domain in domain_manager.domains:
        idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
        i, j, k = unravel_flat_indices(idx, shape)
        if domain.constitutive_kind in ("composite_pair", "composite_multiphase"):
            stored = np.asarray(domain.composite_data.C_eff_p2.to_numpy(), dtype=np.float64)
            for slot in range(domain.n_voxels):
                loc = (int(i[slot]), int(j[slot]), int(k[slot]))
                out[loc] = contract_voigt_pattern2(stored[slot], strain[loc])
            continue
        if int(domain.mat_id) in PHYSICAL_PHASE_IDS:
            C4 = c4s[int(domain.mat_id)]
            for slot in range(domain.n_voxels):
                loc = (int(i[slot]), int(j[slot]), int(k[slot]))
                out[loc] = contract_C4(C4, _sym33(strain[loc]))
    return out


def reset_small_strain(sim_data: Any) -> None:
    """Zero the small-strain iterate so the next increment is independent."""
    current = np.asarray(sim_data.strain.to_numpy())
    sim_data.strain.from_numpy(np.zeros_like(current))


def pattern1_to_mandel(C_p1: np.ndarray) -> np.ndarray:
    """Lift a Pattern-1 6×6 to the orthonormal Mandel 6×6."""
    return tensor4_to_mandel(voigt_pattern1_to_tensor4(np.asarray(C_p1, dtype=np.float64)))


def assemble_ceff_pattern1(
    stress_bars: np.ndarray,
    strain_bars: np.ndarray | None = None,
) -> np.ndarray:
    """Pattern-1 ``C_eff`` (plain ``C_ijkl``) from six homogenized ``(σ̄, ε̄)`` pairs.

    Tensorial shear probes yield Pattern-2 columns, so shear columns 3-5 are
    halved. With ``strain_bars``, ``C = Σ E^{-1}`` uses the measured mean strains;
    otherwise the unit Voigt basis is assumed.
    """
    S = np.stack([voigt6(stress_bars[alpha]) for alpha in range(6)], axis=1)
    if strain_bars is None:
        C_p2 = S
    else:
        E = np.stack([voigt6(strain_bars[alpha]) for alpha in range(6)], axis=1)
        C_p2 = S @ np.linalg.inv(E)
    C_p1 = np.array(C_p2, dtype=np.float64, copy=True)
    C_p1[:, _SHEAR_COLUMNS] *= 0.5
    return C_p1


def mandel_symmetry_error(C_mandel: np.ndarray) -> float:
    """Relative Frobenius ``||C - Cᵀ|| / max(||C||, atol)``."""
    C = np.asarray(C_mandel, dtype=np.float64)
    denom = max(float(np.linalg.norm(C)), CEFF_SYMMETRY_ATOL)
    return float(np.linalg.norm(C - C.T) / denom)


@dataclass
class LoadCaseRecord:
    index: int
    applied_strain: np.ndarray
    stress_bar: np.ndarray
    strain_bar: np.ndarray
    newton_iterations: int
    residual: float
    wall_s: float
    converged: bool
    phase_averages: dict[int, np.ndarray | None] = field(default_factory=dict)
    phase_mass: dict[int, float] = field(default_factory=dict)


@dataclass
class SixLoadCaseReport:
    C_eff_pattern1: np.ndarray
    C_eff_mandel: np.ndarray
    symmetry_error: float
    mandel_eigenvalues: np.ndarray
    mandel_eig_imag_max: float
    load_cases: list[LoadCaseRecord]
    populations: dict[str, int]
    runtime_material_id_counts: dict[int, int]
    wall_time_s: float
    pair_mixture_error: float
    fallback_mixture_error: float

    def as_dict(self) -> dict[str, Any]:
        def _arr(value: np.ndarray | None) -> list | None:
            if value is None:
                return None
            return np.asarray(value, dtype=np.float64).tolist()

        return {
            "C_eff_pattern1": _arr(self.C_eff_pattern1),
            "C_eff_mandel": _arr(self.C_eff_mandel),
            "symmetry_error_frobenius_rel": float(self.symmetry_error),
            "ceff_symmetry_rtol": CEFF_SYMMETRY_RTOL,
            "mandel_eigenvalues": _arr(self.mandel_eigenvalues),
            "mandel_eig_imag_max": float(self.mandel_eig_imag_max),
            "phase_ids": list(PHYSICAL_PHASE_IDS),
            "populations": dict(self.populations),
            "runtime_material_id_counts": {
                str(k): int(v) for k, v in sorted(self.runtime_material_id_counts.items())
            },
            "pair_mixture_error": float(self.pair_mixture_error),
            "fallback_mixture_error": float(self.fallback_mixture_error),
            "wall_time_s": float(self.wall_time_s),
            "load_cases": [
                {
                    "index": case.index,
                    "applied_strain": _arr(case.applied_strain),
                    "strain_bar": _arr(case.strain_bar),
                    "stress_bar": _arr(case.stress_bar),
                    "newton_iterations": int(case.newton_iterations),
                    "residual": float(case.residual),
                    "wall_s": float(case.wall_s),
                    "converged": bool(case.converged),
                    "phase_averages": {
                        str(p): _arr(case.phase_averages.get(p)) for p in PHYSICAL_PHASE_IDS
                    },
                    "phase_mass": {
                        str(p): float(case.phase_mass.get(p, 0.0)) for p in PHYSICAL_PHASE_IDS
                    },
                }
                for case in self.load_cases
            ],
        }


def _population_counts(bundle: Any) -> tuple[dict[str, int], dict[int, int]]:
    kind = np.asarray(bundle.kind)
    runtime = np.asarray(bundle.runtime_material_id)
    populations = {
        "pure": int((kind == KIND_PURE).sum()),
        "pair": int((kind == KIND_PAIR).sum()),
        "multiphase": int((kind == KIND_MULTIPHASE).sum()),
    }
    runtime_counts = {int(k): int(v) for k, v in zip(*np.unique(runtime, return_counts=True))}
    return populations, runtime_counts


def run_six_load_cases(
    bridge: Any,
    *,
    models: dict[int, Any] | None = None,
    physical_C4s: dict[int, np.ndarray] | None = None,
) -> SixLoadCaseReport:
    """Drive the six independent symmetric macro-strain states on ``bridge``."""
    bundle = getattr(bridge, "_composite_bundle", None)
    if bundle is None:
        raise ValueError("run_six_load_cases requires a composite_boxel_bundle bridge")
    mats = models if models is not None else dict(bridge._materials)
    c4s = physical_C4s if physical_C4s is not None else physical_c4s_from_models(mats)
    sd = bridge.sim_data
    dm = bridge.domain_manager
    populations, runtime_counts = _population_counts(bundle)

    stress_bars = np.zeros((6, 3, 3), dtype=np.float64)
    strain_bars = np.zeros((6, 3, 3), dtype=np.float64)
    records: list[LoadCaseRecord] = []
    pair_err = 0.0
    fallback_err = 0.0
    t_all = time.perf_counter()
    for alpha in range(6):
        applied = SIX_LOAD_STRAIN_SCALE * basis_strain(alpha)
        reset_small_strain(sd)
        t0 = time.perf_counter()
        result = bridge.mech_step(0, applied, 1.0)
        wall = time.perf_counter() - t0
        if not result.get("converged", False):
            raise RuntimeError(f"six-load-case {alpha} did not converge: {result}")
        stress = np.asarray(sd.stress.to_numpy(), dtype=np.float64)
        strain = np.asarray(sd.strain.to_numpy(), dtype=np.float64)
        recon = recover_physical_phase_fields(bundle, dm, mats, strain, stress, c4s)
        pair_err = max(pair_err, recon.pair_mixture_error)
        fallback_err = max(fallback_err, recon.fallback_mixture_error)
        strain_bar = np.mean(strain, axis=(0, 1, 2))
        stress_bars[alpha] = recon.stress_bar
        strain_bars[alpha] = strain_bar
        records.append(
            LoadCaseRecord(
                index=alpha,
                applied_strain=applied,
                stress_bar=recon.stress_bar,
                strain_bar=strain_bar,
                newton_iterations=int(result.get("newton_iterations", 0)),
                residual=float(result.get("residual", 0.0)),
                wall_s=wall,
                converged=True,
                phase_averages=recon.averages,
                phase_mass=recon.mass,
            )
        )
    wall_all = time.perf_counter() - t_all
    C_p1 = assemble_ceff_pattern1(stress_bars, strain_bars)
    C_m = pattern1_to_mandel(C_p1)
    raw_eigs = np.linalg.eigvals(C_m)
    imag_max = float(np.max(np.abs(np.imag(raw_eigs))))
    eigs = np.sort(np.real(np.linalg.eigvalsh(0.5 * (C_m + C_m.T))))
    return SixLoadCaseReport(
        C_eff_pattern1=C_p1,
        C_eff_mandel=C_m,
        symmetry_error=mandel_symmetry_error(C_m),
        mandel_eigenvalues=eigs,
        mandel_eig_imag_max=imag_max,
        load_cases=records,
        populations=populations,
        runtime_material_id_counts=runtime_counts,
        wall_time_s=wall_all,
        pair_mixture_error=pair_err,
        fallback_mixture_error=fallback_err,
    )


def format_six_load_case_report(report: SixLoadCaseReport) -> str:
    """Human-readable six-load-case summary (four physical phases only)."""
    lines = [
        "Composite-boxel six-load-case homogenization report",
        f"  wall_time_s: {report.wall_time_s:.4f}",
        f"  populations: {report.populations}",
        f"  runtime_material_id_counts (not phases): {report.runtime_material_id_counts}",
        f"  C_eff Mandel symmetry ||C-Cᵀ||/||C||: {report.symmetry_error:.3e}"
        f"  (bar rtol={CEFF_SYMMETRY_RTOL:g})",
        f"  Mandel eigenvalues: {report.mandel_eigenvalues}",
        f"  max |Im(eig C_M)|: {report.mandel_eig_imag_max:.3e}",
        "  C_eff Mandel:",
    ]
    for row in report.C_eff_mandel:
        lines.append("    " + " ".join(f"{v:12.5e}" for v in row))
    last = report.load_cases[-1]
    lines.append("  physical phase averages (last load case; IDs 0–3 only):")
    for p in PHYSICAL_PHASE_IDS:
        mass = last.phase_mass.get(p, 0.0)
        avg = last.phase_averages.get(p)
        if avg is None:
            lines.append(f"    phase {p}: mass={mass:.6g}  <σ>=(undefined, zero mass)")
        else:
            lines.append(f"    phase {p}: mass={mass:.6g}  <σ>={np.array2string(avg, precision=5)}")
    lines.append("  load-case solver:")
    for case in report.load_cases:
        lines.append(
            f"    α={case.index}: iters={case.newton_iterations} "
            f"residual={case.residual:.3e} wall_s={case.wall_s:.4f}"
        )
    return "\n".join(lines)


def cap_output_fields(
    d_used: np.ndarray,
    d_accepted_anchor: np.ndarray,
    z: np.ndarray,
    bounds: Any,
) -> dict[str, np.ndarray]:
    """Separate cap output fields; the accepted anchor is never overwritten, ``z`` never capped."""
    d_used = np.asarray(d_used, dtype=np.float64)
    anchor = np.asarray(d_accepted_anchor, dtype=np.float64)
    signed = np.zeros_like(anchor)
    conflict = np.asarray(bounds.anchor_conflict, dtype=bool)
    signed[conflict] = float(bounds.k_cap) - anchor[conflict]
    return {
        "cap_bulk_damage_applied": d_used,
        "cap_bulk_damage_accepted_anchor": anchor,
        "cap_interface_damage_z": np.asarray(z, dtype=np.float64),
        "cap_effective_lower_bound": np.asarray(bounds.lower, dtype=np.float64),
        "cap_effective_upper_bound": np.asarray(bounds.upper, dtype=np.float64),
        "cap_active": np.asarray(bounds.active, dtype=np.float64),
        "cap_anchor_conflict": conflict.astype(np.float64),
        "cap_signed_anchor_correction": signed,
    }


CAP_OUTPUT_FIELD_NAMES = (
    "cap_bulk_damage_applied",
    "cap_bulk_damage_accepted_anchor",
    "cap_interface_damage_z",
    "cap_effective_lower_bound",
    "cap_effective_upper_bound",
    "cap_active",
    "cap_anchor_conflict",
    "cap_signed_anchor_correction",
)


__all__ = [
    "ATOL_IDENTITY",
    "CAP_OUTPUT_FIELD_NAMES",
    "CEFF_SYMMETRY_ATOL",
    "CEFF_SYMMETRY_RTOL",
    "COMBO_C_PLUS_SENTINEL",
    "COMBO_KIND_SENTINEL",
    "COMBO_NORMAL_SENTINEL",
    "COMBO_OUTPUT_FIELD_NAMES",
    "COMBO_PAIR_CODE_SENTINEL",
    "KIND_MULTIPHASE",
    "KIND_PAIR",
    "KIND_PURE",
    "MANDEL_EIG_IMAG_ATOL",
    "MULTIPHASE_RUNTIME",
    "PAIR_CODE_NONE",
    "PAIR_RUNTIME",
    "PHYSICAL_PHASE_IDS",
    "RTOL_IDENTITY",
    "SIX_LOAD_STRAIN_SCALE",
    "LoadCaseRecord",
    "PhysicalPhaseReconstruction",
    "SixLoadCaseReport",
    "assemble_ceff_pattern1",
    "basis_strain",
    "cap_output_fields",
    "combo_output_field_error",
    "format_six_load_case_report",
    "host_boxel_stress",
    "mandel_symmetry_error",
    "pattern1_to_mandel",
    "recover_physical_phase_fields",
    "reset_small_strain",
    "run_six_load_cases",
    "scatter_combo_output_fields",
    "voigt6",
]
