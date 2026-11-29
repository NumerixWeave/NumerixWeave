"""Finite-strain composite-boxel output: physical-phase averages and diagnostics.

Entry points: ``recover_finite_physical_phase_fields``,
``scatter_finite_combo_diagnostic_fields``, ``finite_combo_diagnostics_report``.
PK1 is averaged over reference volume, Cauchy over current volume; keys are the
physical phase IDs 0-3 only. Off pair voxels the diagnostics carry
``FINITE_COMBO_INT_SENTINEL`` / ``FINITE_COMBO_J_SENTINEL`` and ``combo_a = 0``.
"""

# No ``from __future__ import annotations``: ti.template() kernels import this module.

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ticonstit.CompositeBoxel import (
    FINITE_LOCAL_FAILURE_REASONS,
    FINITE_TAYLOR_REACHABLE_REASONS,
    CompositeBoxelMixtureDescriptor,
    CompositeBoxelPairDescriptor,
    finite_phase_gradients,
)
from tifft.domains.composite_boxel_fields import unravel_flat_indices
from tifft.domains.composite_boxel_output import PHYSICAL_PHASE_IDS

#: Full-lattice diagnostic names; distinct from the compact cache field names.
FINITE_COMBO_DIAGNOSTIC_FIELDS: tuple[str, ...] = (
    "combo_local_iterations",
    "combo_backprojection_count",
    "combo_local_converged",
    "combo_failure_reason",
    "combo_a",
    "combo_J_plus",
    "combo_J_minus",
)

#: "No pair boxel here" for the ``i32`` diagnostics; 0 is a live value for each.
FINITE_COMBO_INT_SENTINEL: int = -1

#: "No pair boxel here" for ``combo_J_plus/minus``; a live phase Jacobian is > 0.
FINITE_COMBO_J_SENTINEL: float = 0.0

#: Reference-volume weight at or below which a phase is absent from a boxel.
_PHASE_PRESENCE_FLOOR: float = 0.0

_KIND_PURE = "standard"
_KIND_PAIR = "composite_pair"
_KIND_TAYLOR = "composite_multiphase"


def _lattice_shape(domain_manager: Any) -> tuple[int, int, int]:
    return tuple(int(s) for s in domain_manager._shape)


def _host_pk1(law: Any, F: np.ndarray) -> np.ndarray:
    """``P(F)`` from the law's host ``stress_pk1`` twin (``eval_pk1`` is device-only)."""
    stress = getattr(law, "stress_pk1", None)
    if stress is None:
        raise TypeError(
            f"{type(law).__name__} does not expose the host PK1 protocol "
            "(stress_pk1) that the finite composite-boxel path requires"
        )
    return np.asarray(stress(np.asarray(F, dtype=np.float64).reshape(3, 3)))


def cauchy_from_pk1(P: np.ndarray, F: np.ndarray) -> np.ndarray:
    """``σ = (1/J) P Fᵀ`` for one phase state; ``P`` and ``F`` must be the same phase's.

    Raises:
        ValueError: ``J ≤ 0`` or non-finite.
    """
    P_arr = np.asarray(P, dtype=np.float64).reshape(3, 3)
    F_arr = np.asarray(F, dtype=np.float64).reshape(3, 3)
    J = float(np.linalg.det(F_arr))
    if not np.isfinite(J) or J <= 0.0:
        raise ValueError(f"cauchy_from_pk1: phase Jacobian must be finite and positive, got {J!r}")
    return (P_arr @ F_arr.T) / J


@dataclass
class FinitePhaseReconstruction:
    """Four physical phase averages, PK1 and Cauchy.

    ``⟨P⟩_p = Σ c_p P / Σ c_p`` (reference volume); ``⟨σ⟩_p = Σ c_p J σ / Σ c_p J``
    (current volume). A phase with zero mass maps to ``None``. The
    ``*_mixture_error`` fields are max |recovered mixture − ``P_cache``|.
    """

    pk1_averages: dict[int, np.ndarray | None]
    pk1_mass: dict[int, float]
    cauchy_averages: dict[int, np.ndarray | None]
    cauchy_mass: dict[int, float]
    P_bar: np.ndarray
    pair_mixture_error: float
    taylor_mixture_error: float
    n_pure: int
    n_pair: int
    n_taylor: int

    def __post_init__(self) -> None:
        for mapping in (
            self.pk1_averages,
            self.pk1_mass,
            self.cauchy_averages,
            self.cauchy_mass,
        ):
            extra = sorted(set(mapping) - set(PHYSICAL_PHASE_IDS))
            if extra:
                raise ValueError(
                    f"finite phase maps must use physical IDs "
                    f"{list(PHYSICAL_PHASE_IDS)}; refusing synthetic runtime "
                    f"IDs {extra}"
                )
            if set(mapping) != set(PHYSICAL_PHASE_IDS):
                raise ValueError(
                    f"finite phase maps must have exactly keys "
                    f"{list(PHYSICAL_PHASE_IDS)}, got {sorted(mapping)}"
                )


class _PhaseAccumulator:
    """Reference- and current-volume accumulators over the four phases."""

    def __init__(self) -> None:
        self.pk1 = {p: np.zeros((3, 3), dtype=np.float64) for p in PHYSICAL_PHASE_IDS}
        self.pk1_mass = dict.fromkeys(PHYSICAL_PHASE_IDS, 0.0)
        self.cauchy = {p: np.zeros((3, 3), dtype=np.float64) for p in PHYSICAL_PHASE_IDS}
        self.cauchy_mass = dict.fromkeys(PHYSICAL_PHASE_IDS, 0.0)

    def add(self, phase: int, c_p: float, P: np.ndarray, F: np.ndarray) -> None:
        """One constituent state: reference weight ``c_p``, current ``c_p·J``."""
        if phase not in PHYSICAL_PHASE_IDS:
            raise ValueError(
                f"refusing to accumulate synthetic runtime ID {phase} as a "
                f"physical phase; physical IDs are {list(PHYSICAL_PHASE_IDS)}"
            )
        if c_p <= _PHASE_PRESENCE_FLOOR:
            return
        F_arr = np.asarray(F, dtype=np.float64).reshape(3, 3)
        P_arr = np.asarray(P, dtype=np.float64).reshape(3, 3)
        self.pk1[phase] += c_p * P_arr
        self.pk1_mass[phase] += c_p
        weight = c_p * float(np.linalg.det(F_arr))
        self.cauchy[phase] += weight * cauchy_from_pk1(P_arr, F_arr)
        self.cauchy_mass[phase] += weight

    def averages(
        self, acc: dict[int, np.ndarray], mass: dict[int, float]
    ) -> dict[int, np.ndarray | None]:
        return {p: (None if mass[p] == 0.0 else acc[p] / mass[p]) for p in PHYSICAL_PHASE_IDS}


def _pair_constituent_states(
    domain: Any,
    models: dict[int, Any],
    F_field: np.ndarray,
    shape: tuple[int, int, int],
):
    """Yield ``(slot, loc, plus, minus, c_plus, F_plus, F_minus, P_plus, P_minus)``.

    ``F^± = F̄ ± a⊗n / c^±`` from the converged ``a_cache``; raises on an
    unconverged slot, whose ``a_cache`` is stale.
    """
    desc = models.get(int(domain.mat_id))
    if not isinstance(desc, CompositeBoxelPairDescriptor):
        raise ValueError(
            f"pair domain mat_id={domain.mat_id} has no pair descriptor (got {type(desc).__name__})"
        )
    plus = int(desc.phase_plus_id)
    minus = int(desc.phase_minus_id)
    if plus not in PHYSICAL_PHASE_IDS or minus not in PHYSICAL_PHASE_IDS:
        raise ValueError(f"pair descriptor phases ({plus}, {minus}) are not physical")
    data = domain.composite_data
    cache = domain.composite_finite_cache
    if data is None or cache is None:
        raise ValueError(
            f"pair domain mat_id={domain.mat_id} has no compact data / finite "
            "cache; the finite attach must run before the output path"
        )
    idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
    i, j, k = unravel_flat_indices(idx, shape)
    c_plus = np.asarray(data.c_plus.to_numpy(), dtype=np.float64)
    normals = np.asarray(data.normal_xyz.to_numpy(), dtype=np.float64)
    a_cache = np.asarray(cache.a_cache.to_numpy(), dtype=np.float64)
    converged = np.asarray(cache.local_converged.to_numpy(), dtype=np.int32)
    law_plus = models[plus]
    law_minus = models[minus]
    for slot in range(int(domain.n_voxels)):
        if int(converged[slot]) != 1:
            raise ValueError(
                f"pair domain mat_id={domain.mat_id} slot {slot} (flat voxel "
                f"{int(idx[slot])}) did not converge; its a_cache is stale "
                "(it is refreshed only after a successful solve), "
                "so no phase average can be reported for it. Re-run the "
                "residual to convergence before the output path."
            )
        loc = (int(i[slot]), int(j[slot]), int(k[slot]))
        F_bar = np.asarray(F_field[loc], dtype=np.float64).reshape(3, 3)
        cp = float(c_plus[slot])
        F_p, F_m = finite_phase_gradients(F_bar, a_cache[slot], cp, normals[slot])
        yield (
            slot,
            loc,
            plus,
            minus,
            cp,
            F_p,
            F_m,
            _host_pk1(law_plus, F_p),
            _host_pk1(law_minus, F_m),
        )


def recover_finite_physical_phase_fields(
    domain_manager: Any,
    models: dict[int, Any],
    F_field: np.ndarray,
) -> FinitePhaseReconstruction:
    """``⟨P⟩_p`` and ``⟨σ⟩_p`` for ``p ∈ {0,1,2,3}`` over pure, pair and Taylor voxels.

    Args:
        models: physical laws at IDs 0–3, composite descriptors at runtime IDs.
        F_field: ``(nx, ny, nz, 3, 3)`` deformation gradient the caches were computed from.
    """
    shape = _lattice_shape(domain_manager)
    F_arr = np.asarray(F_field, dtype=np.float64)
    acc = _PhaseAccumulator()
    pair_err = 0.0
    taylor_err = 0.0
    n_pure = n_pair = n_taylor = 0

    for domain in domain_manager.domains:
        kind = getattr(domain, "constitutive_kind", _KIND_PURE)
        idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
        i, j, k = unravel_flat_indices(idx, shape)

        if kind == _KIND_PURE:
            p = int(domain.mat_id)
            if p not in PHYSICAL_PHASE_IDS:
                raise ValueError(
                    f"standard domain carries non-physical mat_id={p}; a "
                    "runtime composite ID must be stamped with a composite "
                    "constitutive_kind by the attach, never left standard"
                )
            law = models[p]
            for slot in range(int(domain.n_voxels)):
                loc = (int(i[slot]), int(j[slot]), int(k[slot]))
                F_v = F_arr[loc]
                acc.add(p, 1.0, _host_pk1(law, F_v), F_v)
                n_pure += 1
            continue

        if kind == _KIND_PAIR:
            P_cache = np.asarray(domain.composite_finite_cache.P_cache.to_numpy(), dtype=np.float64)
            for state in _pair_constituent_states(domain, models, F_arr, shape):
                slot, _loc, plus, minus, cp, F_p, F_m, P_p, P_m = state
                cm = 1.0 - cp
                acc.add(plus, cp, P_p, F_p)
                acc.add(minus, cm, P_m, F_m)
                mix = cp * P_p + cm * P_m
                pair_err = max(pair_err, float(np.max(np.abs(mix - P_cache[slot]))))
                n_pair += 1
            continue

        if kind == _KIND_TAYLOR:
            desc = models.get(int(domain.mat_id))
            if not isinstance(desc, CompositeBoxelMixtureDescriptor):
                raise ValueError(
                    f"multiphase domain mat_id={domain.mat_id} has no mixture "
                    f"descriptor (got {type(desc).__name__})"
                )
            phase_ids = tuple(int(p) for p in desc.phase_ids)
            extra = sorted(set(phase_ids) - set(PHYSICAL_PHASE_IDS))
            if extra:
                raise ValueError(f"mixture descriptor phases {extra} are not physical")
            fracs = np.asarray(domain.composite_data.phase_fractions.to_numpy(), dtype=np.float64)
            P_cache = np.asarray(domain.composite_finite_cache.P_cache.to_numpy(), dtype=np.float64)
            for slot in range(int(domain.n_voxels)):
                loc = (int(i[slot]), int(j[slot]), int(k[slot]))
                # Taylor: every constituent sees F̄.
                F_bar = F_arr[loc]
                mix = np.zeros((3, 3), dtype=np.float64)
                for column, p in enumerate(phase_ids):
                    c_p = float(fracs[slot, column])
                    if c_p <= _PHASE_PRESENCE_FLOOR:
                        continue
                    P_p = _host_pk1(models[p], F_bar)
                    acc.add(p, c_p, P_p, F_bar)
                    mix += c_p * P_p
                taylor_err = max(taylor_err, float(np.max(np.abs(mix - P_cache[slot]))))
                n_taylor += 1
            continue

        raise ValueError(f"unknown constitutive_kind {kind!r} on the finite path")

    P_bar = _volume_average_pk1(domain_manager, models, F_arr, shape)
    return FinitePhaseReconstruction(
        pk1_averages=acc.averages(acc.pk1, acc.pk1_mass),
        pk1_mass=acc.pk1_mass,
        cauchy_averages=acc.averages(acc.cauchy, acc.cauchy_mass),
        cauchy_mass=acc.cauchy_mass,
        P_bar=P_bar,
        pair_mixture_error=pair_err,
        taylor_mixture_error=taylor_err,
        n_pure=n_pure,
        n_pair=n_pair,
        n_taylor=n_taylor,
    )


def _volume_average_pk1(
    domain_manager: Any,
    models: dict[int, Any],
    F_arr: np.ndarray,
    shape: tuple[int, int, int],
) -> np.ndarray:
    """``P̄`` over the lattice: ``P_cache`` on composite boxels, ``P(F)`` on pure voxels."""
    total = np.zeros((3, 3), dtype=np.float64)
    count = 0
    for domain in domain_manager.domains:
        kind = getattr(domain, "constitutive_kind", _KIND_PURE)
        idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
        i, j, k = unravel_flat_indices(idx, shape)
        if kind == _KIND_PURE:
            law = models[int(domain.mat_id)]
            for slot in range(int(domain.n_voxels)):
                loc = (int(i[slot]), int(j[slot]), int(k[slot]))
                total += _host_pk1(law, F_arr[loc])
                count += 1
            continue
        P_cache = np.asarray(domain.composite_finite_cache.P_cache.to_numpy(), dtype=np.float64)
        total += P_cache.sum(axis=0)
        count += int(domain.n_voxels)
    return total / float(count) if count else total


def scatter_finite_combo_diagnostic_fields(
    domain_manager: Any,
    F_field: np.ndarray,
    *,
    names: tuple[str, ...] | list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Scatter compact pair-solve diagnostics to full-lattice views.

    ``J^±`` are recomputed from ``F_field`` and the converged jump; non-pair
    voxels (pure and Taylor) carry the sentinels. ``names=None`` returns all seven.
    """
    shape = _lattice_shape(domain_manager)
    F_arr = np.asarray(F_field, dtype=np.float64)
    iterations = np.full(shape, FINITE_COMBO_INT_SENTINEL, dtype=np.int32)
    backprojections = np.full(shape, FINITE_COMBO_INT_SENTINEL, dtype=np.int32)
    converged = np.full(shape, FINITE_COMBO_INT_SENTINEL, dtype=np.int32)
    reason = np.full(shape, FINITE_COMBO_INT_SENTINEL, dtype=np.int32)
    a_vec = np.zeros((*shape, 3), dtype=np.float64)
    J_plus = np.full(shape, FINITE_COMBO_J_SENTINEL, dtype=np.float64)
    J_minus = np.full(shape, FINITE_COMBO_J_SENTINEL, dtype=np.float64)

    for domain in domain_manager.domains:
        if getattr(domain, "constitutive_kind", _KIND_PURE) != _KIND_PAIR:
            continue
        cache = domain.composite_finite_cache
        data = domain.composite_data
        if cache is None or data is None:
            raise ValueError(
                f"pair domain mat_id={domain.mat_id} has no compact data / "
                "finite cache; the finite attach must run before output"
            )
        idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
        i, j, k = unravel_flat_indices(idx, shape)
        iterations[i, j, k] = cache.local_iterations.to_numpy()
        backprojections[i, j, k] = cache.backprojection_count.to_numpy()
        converged[i, j, k] = cache.local_converged.to_numpy()
        reason[i, j, k] = cache.failure_reason.to_numpy()
        a_slots = np.asarray(cache.a_cache.to_numpy(), dtype=np.float64)
        a_vec[i, j, k] = a_slots
        c_plus = np.asarray(data.c_plus.to_numpy(), dtype=np.float64)
        normals = np.asarray(data.normal_xyz.to_numpy(), dtype=np.float64)
        for slot in range(int(domain.n_voxels)):
            loc = (int(i[slot]), int(j[slot]), int(k[slot]))
            F_p, F_m = finite_phase_gradients(
                F_arr[loc], a_slots[slot], float(c_plus[slot]), normals[slot]
            )
            J_plus[loc] = float(np.linalg.det(F_p))
            J_minus[loc] = float(np.linalg.det(F_m))

    fields = {
        "combo_local_iterations": iterations,
        "combo_backprojection_count": backprojections,
        "combo_local_converged": converged,
        "combo_failure_reason": reason,
        "combo_a": a_vec,
        "combo_J_plus": J_plus,
        "combo_J_minus": J_minus,
    }
    if names is None:
        return fields
    unknown = [name for name in names if name not in fields]
    if unknown:
        raise KeyError(
            f"unknown finite composite-boxel diagnostic(s) {unknown}; "
            f"available: {list(FINITE_COMBO_DIAGNOSTIC_FIELDS)}"
        )
    return {name: fields[name] for name in names}


def finite_combo_output_field_error(name: str, available: list[str]) -> KeyError:
    """Clear KeyError when a finite diagnostic is requested off the finite path."""
    return KeyError(
        f"SimDataBridge.field_provider: output field {name!r} is a "
        "finite-strain composite-boxel diagnostic and requires a "
        "microstructure.type='composite_boxel_bundle' deck under "
        "physics.mechanics.formulation='finite_strain' with at least one "
        f"finite composite domain. Non-ComBo decks do not expose "
        f"{list(FINITE_COMBO_DIAGNOSTIC_FIELDS)}. Available fields: {available}."
    )


_REASON_NAME_BY_CODE: dict[int, str] = {
    code: name for name, code in FINITE_LOCAL_FAILURE_REASONS.items()
}


@dataclass
class FiniteComboDiagnosticsReport:
    """Pair-solve histograms and populations over one output-cadence lattice state.

    Histograms are keyed by observed value; ``failure_reasons`` by reason name.
    """

    populations: dict[str, int] = field(default_factory=dict)
    local_iterations: dict[int, int] = field(default_factory=dict)
    backprojection_counts: dict[int, int] = field(default_factory=dict)
    failure_reasons: dict[str, int] = field(default_factory=dict)
    J_plus_min: float | None = None
    J_plus_max: float | None = None
    J_minus_min: float | None = None
    J_minus_max: float | None = None
    taylor_failed_reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "populations": dict(self.populations),
            "local_iterations": {str(k): int(v) for k, v in self.local_iterations.items()},
            "backprojection_counts": {
                str(k): int(v) for k, v in self.backprojection_counts.items()
            },
            "failure_reasons": dict(self.failure_reasons),
            "J_plus_min": self.J_plus_min,
            "J_plus_max": self.J_plus_max,
            "J_minus_min": self.J_minus_min,
            "J_minus_max": self.J_minus_max,
            "taylor_failed_reason": self.taylor_failed_reason,
            "taylor_reachable_reasons": list(FINITE_TAYLOR_REACHABLE_REASONS),
        }


def _histogram(values: np.ndarray) -> dict[int, int]:
    if values.size == 0:
        return {}
    keys, counts = np.unique(values, return_counts=True)
    return {int(k): int(c) for k, c in zip(keys, counts, strict=True)}


def finite_combo_diagnostics_report(
    domain_manager: Any,
    F_field: np.ndarray,
    sim_data: Any | None = None,
) -> FiniteComboDiagnosticsReport:
    """Assemble the finite ComBo diagnostics report for the current state.

    The Taylor-fallback population is always reported, even when zero.
    ``sim_data`` only supplies the Taylor path's global failure reason.
    """
    scattered = scatter_finite_combo_diagnostic_fields(domain_manager, F_field)
    pair_mask = scattered["combo_local_converged"] != FINITE_COMBO_INT_SENTINEL

    populations = {"pure": 0, "pair": 0, "multiphase": 0}
    for domain in domain_manager.domains:
        kind = getattr(domain, "constitutive_kind", _KIND_PURE)
        key = {
            _KIND_PURE: "pure",
            _KIND_PAIR: "pair",
            _KIND_TAYLOR: "multiphase",
        }[kind]
        populations[key] += int(domain.n_voxels)

    reasons = _histogram(scattered["combo_failure_reason"][pair_mask])
    taylor_reason = None
    if sim_data is not None:
        code = int(sim_data.composite_taylor_failed_reason[None])
        taylor_reason = _REASON_NAME_BY_CODE.get(code, f"unknown({code})")

    J_p = scattered["combo_J_plus"][pair_mask]
    J_m = scattered["combo_J_minus"][pair_mask]
    return FiniteComboDiagnosticsReport(
        populations=populations,
        local_iterations=_histogram(scattered["combo_local_iterations"][pair_mask]),
        backprojection_counts=_histogram(scattered["combo_backprojection_count"][pair_mask]),
        failure_reasons={
            _REASON_NAME_BY_CODE.get(code, f"unknown({code})"): count
            for code, count in reasons.items()
        },
        J_plus_min=float(J_p.min()) if J_p.size else None,
        J_plus_max=float(J_p.max()) if J_p.size else None,
        J_minus_min=float(J_m.min()) if J_m.size else None,
        J_minus_max=float(J_m.max()) if J_m.size else None,
        taylor_failed_reason=taylor_reason,
    )


def format_finite_phase_report(
    recon: FinitePhaseReconstruction,
    diagnostics: FiniteComboDiagnosticsReport | None = None,
) -> str:
    """Human-readable four-physical-phase report (IDs 0–3 only)."""
    lines = [
        "Finite-strain composite-boxel phase report",
        f"  boxel populations: pure={recon.n_pure} pair={recon.n_pair} taylor={recon.n_taylor}",
        f"  <P> over the lattice:\n    {np.array2string(recon.P_bar, precision=6)}",
        f"  pair mixture self-consistency: {recon.pair_mixture_error:.3e}",
        f"  taylor mixture self-consistency: {recon.taylor_mixture_error:.3e}",
        "  physical phase averages (IDs 0-3 only; runtime IDs are internal):",
    ]
    for p in PHYSICAL_PHASE_IDS:
        pk1 = recon.pk1_averages[p]
        sig = recon.cauchy_averages[p]
        if pk1 is None:
            lines.append(f"    phase {p}: absent from this lattice (zero mass)")
            continue
        lines.append(
            f"    phase {p}: reference mass={recon.pk1_mass[p]:.6g} "
            f"current mass={recon.cauchy_mass[p]:.6g}"
        )
        lines.append(f"      <P>_p = {np.array2string(pk1, precision=6)}")
        lines.append(f"      <sigma>_p = {np.array2string(sig, precision=6)}")
    if diagnostics is not None:
        lines.append("  local-solve diagnostics (pair boxels only):")
        lines.append(f"    populations: {diagnostics.populations}")
        lines.append(f"    local iterations: {diagnostics.local_iterations}")
        lines.append(f"    back-projections: {diagnostics.backprojection_counts}")
        lines.append(f"    failure reasons: {diagnostics.failure_reasons}")
        lines.append(
            f"    J+ in [{diagnostics.J_plus_min}, {diagnostics.J_plus_max}]  "
            f"J- in [{diagnostics.J_minus_min}, {diagnostics.J_minus_max}]"
        )
        lines.append(f"    taylor failure reason: {diagnostics.taylor_failed_reason}")
    return "\n".join(lines)


__all__ = [
    "FINITE_COMBO_DIAGNOSTIC_FIELDS",
    "FINITE_COMBO_INT_SENTINEL",
    "FINITE_COMBO_J_SENTINEL",
    "PHYSICAL_PHASE_IDS",
    "FiniteComboDiagnosticsReport",
    "FinitePhaseReconstruction",
    "cauchy_from_pk1",
    "finite_combo_diagnostics_report",
    "finite_combo_output_field_error",
    "format_finite_phase_report",
    "recover_finite_physical_phase_fields",
    "scatter_finite_combo_diagnostic_fields",
]
