"""Rank-one laminate composite boxels, infinitesimal and finite strain.

Infinitesimal: ``linear_composite_boxel[_batch]`` condense ``C_eff`` (Pattern-2 only at
the result). Finite: ``eval_composite_pair`` solves ``(P+ - P-) n = 0`` for the jump
``F± = F_bar ± (1/c±) a (x) n`` with admissible-interval back-projection (Taichi twin
``finite_local_solve_ti``); 3-4 phase boxels use the Taylor mixture. Stresses and
tangents come from law objects only (``INV-IMP-4``); flat-81 order is ``i*27+j*9+k*3+l``.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from warnings import warn

import numpy as np
import taichi as ti

from .bricks.implicit_local import condensed_tangent, jacobian_is_singular
from .utils import native_inverse3
from .utils.elastic_tensor import (
    VOIGT_INDICES,
    _as_c4,
    contract_C4,
    tensor4_to_voigt_pattern2,
    validate_minor_major_symmetry,
    validate_spd_mandel,
    voigt_mixture_C4,
)
from .utils.math_utils import R4

_DEFAULT_BATCH_CHUNK = 4096

_NORMAL_NORM_MIN = 1e-14
_K_LAM_COND_LIMIT = 1e14

#: Equal to ``bricks.implicit_local._SINGULAR_HADAMARD_RTOL`` so host and device flag the same matrices.
_SINGULAR_HADAMARD_RTOL = 1.0e-12


@dataclass(frozen=True)
class LinearCompositeBoxelResult:
    C_eff_tensor: np.ndarray  # [3, 3, 3, 3]
    C_eff_pattern2: np.ndarray  # [6, 6]
    K_lam: np.ndarray  # [3, 3]


@dataclass(frozen=True)
class LinearCompositeBoxelPairFields:
    strain_plus: np.ndarray  # [3, 3]
    strain_minus: np.ndarray  # [3, 3]
    stress_plus: np.ndarray  # [3, 3]
    stress_minus: np.ndarray  # [3, 3]
    jump_amplitude: np.ndarray  # [3]
    stress_bar: np.ndarray  # [3, 3]


#: ``constitutive_family`` tags; allocation, dispatch and diagnostics branch on these.
COMPOSITE_PAIR_FAMILY_LINEAR: str = "composite_boxel_linear"
COMPOSITE_PAIR_FAMILY_FINITE: str = "composite_boxel_finite_laminate"
COMPOSITE_MIXTURE_FAMILY_LINEAR: str = "composite_boxel_linear_voigt"
COMPOSITE_MIXTURE_FAMILY_FINITE: str = "composite_boxel_finite_taylor"


@dataclass(frozen=True)
class CompositeBoxelPairDescriptor:
    """Runtime pair material descriptor.

    ``local_solver`` overrides :class:`LocalSolverOptions` for the finite family
    (``None`` = defaults); the linear family ignores it.
    """

    phase_plus_id: int
    phase_minus_id: int
    constitutive_family: str = COMPOSITE_PAIR_FAMILY_LINEAR
    local_solver: "LocalSolverOptions | None" = None


@dataclass(frozen=True)
class CompositeBoxelMixtureDescriptor:
    phase_ids: tuple[int, int, int, int]
    constitutive_family: str = COMPOSITE_MIXTURE_FAMILY_LINEAR


@dataclass(frozen=True)
class LinearCompositeBoxelBatchResult:
    C_eff_tensor: np.ndarray  # [N, 3, 3, 3, 3]
    C_eff_pattern2: np.ndarray  # [N, 6, 6]
    K_lam: np.ndarray  # [N, 3, 3]


@dataclass(frozen=True)
class _LaminatePrep:
    C_plus: np.ndarray
    C_minus: np.ndarray
    c_plus: float
    c_minus: float
    n: np.ndarray
    delta_C: np.ndarray
    C_V: np.ndarray
    exact_limit: bool


def _unit_normal(normal_xyz: np.ndarray) -> np.ndarray:
    n = np.asarray(normal_xyz, dtype=np.float64).reshape(-1)
    if n.shape != (3,):
        raise ValueError(f"normal_xyz must have 3 components, got shape {n.shape}")
    if not np.all(np.isfinite(n)):
        raise ValueError("normal_xyz must be finite")
    norm = float(np.linalg.norm(n))
    if norm < _NORMAL_NORM_MIN:
        raise ValueError("normal_xyz must be a non-zero vector")
    return n / norm


def _parse_c_plus(c_plus: float) -> tuple[float, float, bool]:
    c = float(c_plus)
    if not np.isfinite(c):
        raise ValueError("c_plus must be finite")
    if c < 0.0 or c > 1.0:
        raise ValueError("c_plus must lie in [0, 1]; fractions are not clipped")
    if c == 0.0 or c == 1.0:
        return c, 1.0 - c, True
    return c, 1.0 - c, False


def _as_sym33(tensor: np.ndarray, name: str) -> np.ndarray:
    A = np.asarray(tensor, dtype=np.float64)
    if A.shape != (3, 3):
        raise ValueError(f"{name} must have shape (3, 3), got {A.shape}")
    if not np.all(np.isfinite(A)):
        raise ValueError(f"{name} must be finite")
    if not np.allclose(A, A.T, atol=1e-10, rtol=0.0):
        raise ValueError(f"{name} must be symmetric")
    return 0.5 * (A + A.T)


def _validate_constituent(C4: np.ndarray, name: str) -> np.ndarray:
    C4 = _as_c4(C4, name)
    validate_minor_major_symmetry(C4)
    validate_spd_mandel(C4)
    return C4


def _prepare(
    C_plus: np.ndarray,
    C_minus: np.ndarray,
    c_plus: float,
    normal_xyz: np.ndarray,
) -> _LaminatePrep:
    C_p = _validate_constituent(C_plus, "C_plus")
    C_m = _validate_constituent(C_minus, "C_minus")
    c_p, c_m, exact_limit = _parse_c_plus(c_plus)
    n = _unit_normal(normal_xyz)
    return _LaminatePrep(
        C_plus=C_p,
        C_minus=C_m,
        c_plus=c_p,
        c_minus=c_m,
        n=n,
        delta_C=C_p - C_m,
        C_V=c_p * C_p + c_m * C_m,
        exact_limit=exact_limit,
    )


def _acoustic(C4: np.ndarray, n: np.ndarray) -> np.ndarray:
    return np.einsum("q,pqrs,s->pr", n, C4, n)


def _form_K_lam(prep: _LaminatePrep) -> np.ndarray:
    if prep.exact_limit:
        remaining = prep.C_plus if prep.c_plus == 1.0 else prep.C_minus
        return _acoustic(remaining, prep.n)
    mixed = prep.C_plus / prep.c_plus + prep.C_minus / prep.c_minus
    return _acoustic(mixed, prep.n)


def _solve_K(K_lam: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    # Rejects constructed singular/huge-cond matrices; SPD laminates stay ~1e2.
    cond = float(np.linalg.cond(K_lam))
    if not np.isfinite(cond) or cond > _K_LAM_COND_LIMIT:
        raise ValueError(f"K_lam is singular or ill-conditioned (cond={cond!r})")
    try:
        return np.linalg.solve(K_lam, rhs)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"K_lam solve failed (cond={cond!r})") from exc


def _condense_C_eff(prep: _LaminatePrep, K_lam: np.ndarray) -> np.ndarray:
    if prep.exact_limit:
        return prep.C_plus.copy() if prep.c_plus == 1.0 else prep.C_minus.copy()
    if np.allclose(prep.delta_C, 0.0, atol=0.0, rtol=0.0):
        return prep.C_V.copy()
    # (C_eff)_{ijkl} = (C_V)_{ijkl} - (dC_{ijpQ} n_Q) (K^-1)_{pr} (n_S dC_{rSkl});
    # solve K X = L with L_{rkl} = n_S dC_{rSkl}.
    left = np.einsum("ijpq,q->ijp", prep.delta_C, prep.n)
    right = np.einsum("s,rskl->rkl", prep.n, prep.delta_C)
    solved = _solve_K(K_lam, right.reshape(3, 9)).reshape(3, 3, 3)
    correction = np.einsum("ijp,pkl->ijkl", left, solved)
    return prep.C_V - correction


def _ds(n: np.ndarray, a: np.ndarray) -> np.ndarray:
    return 0.5 * (np.outer(a, n) + np.outer(n, a))


def linear_composite_boxel(
    C_plus: np.ndarray,
    C_minus: np.ndarray,
    c_plus: float,
    normal_xyz: np.ndarray,
) -> LinearCompositeBoxelResult:
    """Parameter-free infinitesimal laminate stiffness.

    ``c_plus`` in ``[0, 1]``; the exact endpoints return the surviving constituent.
    ``normal_xyz`` is unitized if slightly off.
    """
    prep = _prepare(C_plus, C_minus, c_plus, normal_xyz)
    K_lam = _form_K_lam(prep)
    if not prep.exact_limit:
        # Solve once so a singular K_lam is rejected even when dC = 0.
        _solve_K(K_lam, np.zeros(3, dtype=np.float64))
    C_eff = _condense_C_eff(prep, K_lam)
    return LinearCompositeBoxelResult(
        C_eff_tensor=C_eff,
        C_eff_pattern2=tensor4_to_voigt_pattern2(C_eff),
        K_lam=K_lam,
    )


def recover_linear_pair_fields(
    C_plus: np.ndarray,
    C_minus: np.ndarray,
    c_plus: float,
    normal_xyz: np.ndarray,
    strain_bar: np.ndarray,
    *,
    laminate: LinearCompositeBoxelResult | None = None,
) -> LinearCompositeBoxelPairFields:
    """Recover ``eps±``, ``sigma±`` and ``a = -K_lam^-1 Ds^T dC : eps_bar``; ``eps± = eps_bar ± (a (x)_s n)/c±``."""
    prep = _prepare(C_plus, C_minus, c_plus, normal_xyz)
    eps_bar = _as_sym33(strain_bar, "strain_bar")
    if laminate is None:
        K_lam = _form_K_lam(prep)
    else:
        K_lam = np.asarray(laminate.K_lam, dtype=np.float64)
        if K_lam.shape != (3, 3):
            raise ValueError("laminate.K_lam must have shape (3, 3)")
    if prep.exact_limit:
        a = np.zeros(3, dtype=np.float64)
        ds_a = np.zeros((3, 3), dtype=np.float64)
    else:
        rhs = np.einsum("q,pqrs,rs->p", prep.n, prep.delta_C, eps_bar)
        a = -_solve_K(K_lam, rhs)
        ds_a = _ds(prep.n, a)
    if prep.exact_limit:
        eps_plus = eps_bar.copy()
        eps_minus = eps_bar.copy()
    else:
        eps_plus = eps_bar + ds_a / prep.c_plus
        eps_minus = eps_bar - ds_a / prep.c_minus
    sig_plus = contract_C4(prep.C_plus, eps_plus)
    sig_minus = contract_C4(prep.C_minus, eps_minus)
    return LinearCompositeBoxelPairFields(
        strain_plus=eps_plus,
        strain_minus=eps_minus,
        stress_plus=sig_plus,
        stress_minus=sig_minus,
        jump_amplitude=a,
        stress_bar=prep.c_plus * sig_plus + prep.c_minus * sig_minus,
    )


def linear_voigt_mixture(
    stiffnesses: list[np.ndarray] | tuple[np.ndarray, ...],
    fractions: list[float] | tuple[float, ...] | np.ndarray,
) -> np.ndarray:
    """Multiphase fallback ``C_V = sum_p c_p C^(p)``."""
    return voigt_mixture_C4(stiffnesses, fractions)


@dataclass(frozen=True)
class LinearLaminateOperators:
    """:class:`LinearCompositeBoxelResult` plus the interface-facing operators.

    ``H_{ikl} = n_j (C_eff)_{ijkl}`` is the perfect-bond traction localization
    ``t = H : eps``; ``acoustic_eff = n.C_eff.n`` is the bulk traction stiffness per unit
    jump strain. ``normal`` is the unit normal actually used.
    """

    C_eff_tensor: np.ndarray  # [3, 3, 3, 3]
    C_eff_pattern2: np.ndarray  # [6, 6]
    K_lam: np.ndarray  # [3, 3]
    H: np.ndarray  # [3, 3, 3]   t_i = H[i, k, l] eps[k, l]
    H_pattern2: np.ndarray  # [3, 6]      t = H_p2 @ eps6 (tensor-shear Voigt)
    acoustic_eff: np.ndarray  # [3, 3]
    normal: np.ndarray  # [3]


@dataclass(frozen=True)
class LinearLaminateOperatorsBatch:
    C_eff_tensor: np.ndarray  # [N, 3, 3, 3, 3]
    C_eff_pattern2: np.ndarray  # [N, 6, 6]
    K_lam: np.ndarray  # [N, 3, 3]
    H: np.ndarray  # [N, 3, 3, 3]
    H_pattern2: np.ndarray  # [N, 3, 6]
    acoustic_eff: np.ndarray  # [N, 3, 3]
    normal: np.ndarray  # [N, 3]


def traction_localization(C_eff: np.ndarray, normal_unit: np.ndarray) -> np.ndarray:
    """``H_{ikl} = n_j C_{ijkl}``: the common traction operator."""
    return np.einsum("j,ijkl->ikl", normal_unit, C_eff)


def _traction_localization_pattern2(H: np.ndarray) -> np.ndarray:
    """3×6 Pattern-2 projection of ``H`` (shear columns weighted 2, storage only)."""
    H_p2 = np.empty((*H.shape[:-3], 3, 6), dtype=np.float64)
    for b, (k, l) in enumerate(VOIGT_INDICES):
        weight = 1.0 if k == l else 2.0
        H_p2[..., :, b] = H[..., :, k, l] * weight
    return H_p2


def linear_laminate_operators(
    C_plus: np.ndarray,
    C_minus: np.ndarray,
    c_plus: float,
    normal_xyz: np.ndarray,
) -> LinearLaminateOperators:
    """:func:`linear_composite_boxel` plus ``H`` and ``A_L`` (byte-stable wrap)."""
    base = linear_composite_boxel(C_plus, C_minus, c_plus, normal_xyz)
    n = _unit_normal(normal_xyz)
    H = traction_localization(base.C_eff_tensor, n)
    return LinearLaminateOperators(
        C_eff_tensor=base.C_eff_tensor,
        C_eff_pattern2=base.C_eff_pattern2,
        K_lam=base.K_lam,
        H=H,
        H_pattern2=_traction_localization_pattern2(H),
        acoustic_eff=_acoustic(base.C_eff_tensor, n),
        normal=n,
    )


def linear_laminate_operators_batch(
    C_plus: np.ndarray,
    C_minus: np.ndarray,
    c_plus: np.ndarray,
    normal_xyz: np.ndarray,
    *,
    chunk_size: int = _DEFAULT_BATCH_CHUNK,
) -> LinearLaminateOperatorsBatch:
    """:func:`linear_composite_boxel_batch` plus per-boxel ``H`` and ``A_L``."""
    base = linear_composite_boxel_batch(C_plus, C_minus, c_plus, normal_xyz, chunk_size=chunk_size)
    _C_p, _C_m, _c, n_all, _n_vox = _prepare_pair_batch(C_plus, C_minus, c_plus, normal_xyz)
    H = np.einsum("bj,bijkl->bikl", n_all, base.C_eff_tensor)
    A_L = np.einsum("bj,bijkl,bl->bik", n_all, base.C_eff_tensor, n_all)
    return LinearLaminateOperatorsBatch(
        C_eff_tensor=base.C_eff_tensor,
        C_eff_pattern2=base.C_eff_pattern2,
        K_lam=base.K_lam,
        H=H,
        H_pattern2=_traction_localization_pattern2(H),
        acoustic_eff=A_L,
        normal=n_all,
    )


def pure_voxel_operators(C4: np.ndarray, normal_xyz: np.ndarray) -> LinearLaminateOperators:
    """Single-phase voxel carrying one embedded crack plane (``c_plus -> 1`` laminate).

    ``C_eff`` is ``C4`` (bit-identical copy), ``H = n.C4`` and ``K_lam = A_L = n.C4.n``,
    so downstream consumers see a degenerate laminate record. ``C4`` is the yarn
    stiffness in the lattice frame and ``n`` the crack-plane normal.
    """
    C = _validate_constituent(C4, "C4")
    n = _unit_normal(normal_xyz)
    H = traction_localization(C, n)
    A_L = _acoustic(C, n)
    return LinearLaminateOperators(
        C_eff_tensor=C.copy(),
        C_eff_pattern2=tensor4_to_voigt_pattern2(C),
        K_lam=A_L,
        H=H,
        H_pattern2=_traction_localization_pattern2(H),
        acoustic_eff=A_L.copy(),
        normal=n,
    )


def pure_voxel_operators_batch(
    C4: np.ndarray, normal_xyz: np.ndarray
) -> LinearLaminateOperatorsBatch:
    """Batched :func:`pure_voxel_operators`; ``C4`` shared ``(3,3,3,3)`` or ``(N,3,3,3,3)``."""
    n_all = np.asarray(normal_xyz, dtype=np.float64)
    if n_all.ndim != 2 or n_all.shape[1] != 3:
        raise ValueError(f"normal_xyz must have shape (N, 3), got {n_all.shape}")
    if not np.all(np.isfinite(n_all)):
        raise ValueError("normal_xyz must be finite")
    n_vox = n_all.shape[0]
    norms = np.linalg.norm(n_all, axis=1)
    if n_vox and np.any(norms < _NORMAL_NORM_MIN):
        raise ValueError("normal_xyz must be non-zero for every voxel")
    n_all = n_all / norms[:, None] if n_vox else n_all
    C = np.asarray(C4, dtype=np.float64)
    if C.ndim == 4:
        C_shared = _validate_constituent(C, "C4")
        C_stack = np.broadcast_to(C_shared, (n_vox, 3, 3, 3, 3)).copy()
        H = np.einsum("bj,ijkl->bikl", n_all, C_shared)
        A_L = _acoustic_shared(C_shared, n_all)
    elif C.ndim == 5 and C.shape == (n_vox, 3, 3, 3, 3):
        for b in range(n_vox):
            _validate_constituent(C[b], f"C4[{b}]")
        C_stack = C.copy()
        H = np.einsum("bj,bijkl->bikl", n_all, C_stack)
        A_L = np.einsum("bj,bijkl,bl->bik", n_all, C_stack, n_all)
    else:
        raise ValueError(f"C4 must have shape (3, 3, 3, 3) or ({n_vox}, 3, 3, 3, 3), got {C.shape}")
    return LinearLaminateOperatorsBatch(
        C_eff_tensor=C_stack,
        C_eff_pattern2=_pattern2_batch(C_stack),
        K_lam=A_L,
        H=H,
        H_pattern2=_traction_localization_pattern2(H),
        acoustic_eff=A_L.copy(),
        normal=n_all,
    )


def _pattern2_batch(C4: np.ndarray) -> np.ndarray:
    """Pattern-2 projection of a stacked 4-tensor. Storage only, not SPD."""
    C6 = np.empty((C4.shape[0], 6, 6), dtype=np.float64)
    for a, (i, j) in enumerate(VOIGT_INDICES):
        for b, (k, l) in enumerate(VOIGT_INDICES):
            weight = 1.0 if k == l else 2.0
            C6[:, a, b] = C4[:, i, j, k, l] * weight
    return C6


def _acoustic_shared(C4: np.ndarray, n: np.ndarray) -> np.ndarray:
    """``K[b,p,r] = n[b,q] C_pqrs n[b,s]`` for one shared 4-tensor."""
    return np.einsum("bq,pqrs,bs->bpr", n, C4, n)


def _prepare_pair_batch(
    C_plus: np.ndarray,
    C_minus: np.ndarray,
    c_plus: np.ndarray,
    normal_xyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Validate one pair family and return unitized compact geometry."""
    C_p = _validate_constituent(C_plus, "C_plus")
    C_m = _validate_constituent(C_minus, "C_minus")
    c = np.asarray(c_plus, dtype=np.float64).reshape(-1)
    n_all = np.asarray(normal_xyz, dtype=np.float64)
    if n_all.ndim != 2 or n_all.shape[1] != 3:
        raise ValueError(f"normal_xyz must have shape (N, 3), got {n_all.shape}")
    n_vox = int(c.shape[0])
    if n_all.shape[0] != n_vox:
        raise ValueError(f"c_plus length {n_vox} does not match normal_xyz rows {n_all.shape[0]}")
    if n_vox > 0:
        if not np.all(np.isfinite(c)):
            raise ValueError("c_plus must be finite")
        if np.any(c < 0.0) or np.any(c > 1.0):
            raise ValueError("c_plus must lie in [0, 1]; fractions are not clipped")
        if not np.all(np.isfinite(n_all)):
            raise ValueError("normal_xyz must be finite")
        norms = np.linalg.norm(n_all, axis=1)
        if np.any(norms < _NORMAL_NORM_MIN):
            raise ValueError("normal_xyz must be a non-zero vector")
        n_all = n_all / norms[:, None]
    return C_p, C_m, c, n_all, n_vox


def linear_composite_boxel_batch(
    C_plus: np.ndarray,
    C_minus: np.ndarray,
    c_plus: np.ndarray,
    normal_xyz: np.ndarray,
    *,
    chunk_size: int = _DEFAULT_BATCH_CHUNK,
) -> LinearCompositeBoxelBatchResult:
    """Chunked vectorized Route-A condensation; ``c_plus`` ``(N,)``, ``normal_xyz`` ``(N, 3)``."""
    C_p, C_m, c, n_all, n_vox = _prepare_pair_batch(C_plus, C_minus, c_plus, normal_xyz)

    if int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size!r}")

    C_eff = np.empty((n_vox, 3, 3, 3, 3), dtype=np.float64)
    K_all = np.empty((n_vox, 3, 3), dtype=np.float64)
    delta_C = C_p - C_m
    delta_zero = bool(np.allclose(delta_C, 0.0, atol=0.0, rtol=0.0))

    for start in range(0, n_vox, int(chunk_size)):
        stop = min(start + int(chunk_size), n_vox)
        c_b = c[start:stop]
        n_b = n_all[start:stop]
        c_m_b = 1.0 - c_b
        exact_plus = c_b == 1.0
        exact_minus = c_b == 0.0
        mixed = ~(exact_plus | exact_minus)

        k_plus = _acoustic_shared(C_p, n_b)
        k_minus = _acoustic_shared(C_m, n_b)
        k_lam = np.empty((stop - start, 3, 3), dtype=np.float64)
        k_lam[exact_plus] = k_plus[exact_plus]
        k_lam[exact_minus] = k_minus[exact_minus]
        if np.any(mixed):
            k_lam[mixed] = (
                k_plus[mixed] / c_b[mixed, None, None] + k_minus[mixed] / c_m_b[mixed, None, None]
            )
            cond = np.linalg.cond(k_lam[mixed])
            if np.any(~np.isfinite(cond)) or np.any(cond > _K_LAM_COND_LIMIT):
                bad = float(np.max(cond)) if cond.size else float("nan")
                raise ValueError(f"K_lam is singular or ill-conditioned (cond={bad!r})")

        c_v = c_b[:, None, None, None, None] * C_p + c_m_b[:, None, None, None, None] * C_m
        chunk = c_v.copy()
        chunk[exact_plus] = C_p
        chunk[exact_minus] = C_m
        if np.any(mixed) and not delta_zero:
            n_m = n_b[mixed]
            left = np.einsum("ijpq,bq->bijp", delta_C, n_m)
            right = np.einsum("bs,rskl->brkl", n_m, delta_C)
            n_mixed = int(n_m.shape[0])
            solved = np.linalg.solve(k_lam[mixed], right.reshape(n_mixed, 3, 9)).reshape(
                n_mixed, 3, 3, 3
            )
            chunk[mixed] = c_v[mixed] - np.einsum("bijp,bpkl->bijkl", left, solved)

        C_eff[start:stop] = chunk
        K_all[start:stop] = k_lam

    return LinearCompositeBoxelBatchResult(
        C_eff_tensor=C_eff,
        C_eff_pattern2=_pattern2_batch(C_eff),
        K_lam=K_all,
    )


def linear_voigt_mixture_batch(
    stiffnesses: list[np.ndarray] | tuple[np.ndarray, ...],
    fractions: np.ndarray,
) -> np.ndarray:
    """Batched Voigt mix ``C_V[b] = Σ_p c[b, p] C^{(p)}``. Returns ``(N, 3, 3, 3, 3)``."""
    C_stack = np.stack([_as_c4(C_p, "mixture stiffness") for C_p in stiffnesses], axis=0)
    weights = np.asarray(fractions, dtype=np.float64)
    if weights.ndim != 2 or weights.shape[1] != C_stack.shape[0]:
        raise ValueError(f"fractions must have shape (N, {C_stack.shape[0]}), got {weights.shape}")
    if not np.all(np.isfinite(weights)):
        raise ValueError("fractions must be finite")
    if np.any(weights < 0.0):
        raise ValueError("fractions must be non-negative")
    return np.einsum("bp,pijkl->bijkl", weights, C_stack)


@ti.kernel
def _condense_pair_route_b(
    C_p: ti.types.ndarray(),
    C_m: ti.types.ndarray(),
    c: ti.types.ndarray(),
    n_in: ti.types.ndarray(),
    delta_zero: ti.i32,
    C_eff: ti.types.ndarray(),
    C_p2: ti.types.ndarray(),
    K_out: ti.types.ndarray(),
):
    """Same 3×3 laminate condensation as Route A, over the compact pair domain."""
    for b in range(c.shape[0]):
        one = ti.f64(1.0)
        zero = ti.f64(0.0)
        two = ti.f64(2.0)
        n = ti.Vector([n_in[b, 0], n_in[b, 1], n_in[b, 2]], dt=ti.f64)
        c_p = c[b]
        c_m = one - c_p
        k_plus = ti.Matrix.zero(ti.f64, 3, 3)
        k_minus = ti.Matrix.zero(ti.f64, 3, 3)
        for p, r, q, s in ti.ndrange(3, 3, 3, 3):
            k_plus[p, r] += n[q] * C_p[p, q, r, s] * n[s]
            k_minus[p, r] += n[q] * C_m[p, q, r, s] * n[s]
        scale_p = one
        scale_m = zero
        if c_p == zero:
            scale_p = zero
            scale_m = one
        elif c_p != one:
            scale_p = one / c_p
            scale_m = one / c_m
        K = scale_p * k_plus + scale_m * k_minus
        for p, r in ti.static(ti.ndrange(3, 3)):
            K_out[b, p, r] = K[p, r]

        if c_p == one:
            for i, j, k, l in ti.ndrange(3, 3, 3, 3):
                C_eff[b, i, j, k, l] = C_p[i, j, k, l]
        elif c_p == zero:
            for i, j, k, l in ti.ndrange(3, 3, 3, 3):
                C_eff[b, i, j, k, l] = C_m[i, j, k, l]
        else:
            for i, j, k, l in ti.ndrange(3, 3, 3, 3):
                C_eff[b, i, j, k, l] = c_p * C_p[i, j, k, l] + c_m * C_m[i, j, k, l]
            if delta_zero == 0:
                Kinv = K.inverse()
                for k, l in ti.static(ti.ndrange(3, 3)):
                    rhs = ti.Vector.zero(ti.f64, 3)
                    for r, s in ti.static(ti.ndrange(3, 3)):
                        rhs[r] += n[s] * (C_p[r, s, k, l] - C_m[r, s, k, l])
                    x = Kinv @ rhs
                    for i, j, p, q in ti.ndrange(3, 3, 3, 3):
                        C_eff[b, i, j, k, l] -= (C_p[i, j, p, q] - C_m[i, j, p, q]) * n[q] * x[p]

        for a in ti.static(range(6)):
            ia, ja = VOIGT_INDICES[a]
            for bb in ti.static(range(6)):
                kb, lb = VOIGT_INDICES[bb]
                weight = one if kb == lb else two
                C_p2[b, a, bb] = C_eff[b, ia, ja, kb, lb] * weight


def linear_composite_boxel_batch_taichi(
    C_plus: np.ndarray,
    C_minus: np.ndarray,
    c_plus: np.ndarray,
    normal_xyz: np.ndarray,
) -> LinearCompositeBoxelBatchResult:
    """Route-B one-time Taichi condensation (not used by production attach).

    Requires an initialized Taichi runtime.
    """
    C_p, C_m, c, n_all, n_vox = _prepare_pair_batch(C_plus, C_minus, c_plus, normal_xyz)
    if n_vox == 0:
        return LinearCompositeBoxelBatchResult(
            C_eff_tensor=np.empty((0, 3, 3, 3, 3), dtype=np.float64),
            C_eff_pattern2=np.empty((0, 6, 6), dtype=np.float64),
            K_lam=np.empty((0, 3, 3), dtype=np.float64),
        )

    delta_C = C_p - C_m
    delta_zero = 1 if bool(np.allclose(delta_C, 0.0, atol=0.0, rtol=0.0)) else 0

    C_p_nd = ti.ndarray(ti.f64, shape=(3, 3, 3, 3))
    C_m_nd = ti.ndarray(ti.f64, shape=(3, 3, 3, 3))
    c_nd = ti.ndarray(ti.f64, shape=n_vox)
    n_nd = ti.ndarray(ti.f64, shape=(n_vox, 3))
    C_eff_nd = ti.ndarray(ti.f64, shape=(n_vox, 3, 3, 3, 3))
    C_p2_nd = ti.ndarray(ti.f64, shape=(n_vox, 6, 6))
    K_nd = ti.ndarray(ti.f64, shape=(n_vox, 3, 3))
    C_p_nd.from_numpy(np.ascontiguousarray(C_p))
    C_m_nd.from_numpy(np.ascontiguousarray(C_m))
    c_nd.from_numpy(np.ascontiguousarray(c))
    n_nd.from_numpy(np.ascontiguousarray(n_all))

    _condense_pair_route_b(C_p_nd, C_m_nd, c_nd, n_nd, delta_zero, C_eff_nd, C_p2_nd, K_nd)

    C_eff = C_eff_nd.to_numpy()
    C_p2 = C_p2_nd.to_numpy()
    K_all = K_nd.to_numpy()
    mixed = (c > 0.0) & (c < 1.0)
    if np.any(mixed):
        cond = np.linalg.cond(K_all[mixed])
        if np.any(~np.isfinite(cond)) or np.any(cond > _K_LAM_COND_LIMIT):
            bad = float(np.max(cond)) if cond.size else float("nan")
            raise ValueError(f"K_lam is singular or ill-conditioned (cond={bad!r})")
    return LinearCompositeBoxelBatchResult(
        C_eff_tensor=C_eff,
        C_eff_pattern2=C_p2,
        K_lam=K_all,
    )


def compare_linear_composite_boxel_routes(
    C_plus: np.ndarray,
    C_minus: np.ndarray,
    c_plus: np.ndarray,
    normal_xyz: np.ndarray,
) -> dict:
    """Time Route A vs Route B setup on one compact batch (diagnostic only)."""
    import time

    t0 = time.perf_counter()
    route_a = linear_composite_boxel_batch(C_plus, C_minus, c_plus, normal_xyz)
    setup_a = time.perf_counter() - t0
    t0 = time.perf_counter()
    route_b = linear_composite_boxel_batch_taichi(C_plus, C_minus, c_plus, normal_xyz)
    setup_b = time.perf_counter() - t0
    return {
        "route_A_setup_s": setup_a,
        "route_B_setup_s": setup_b,
        "C_eff_p2_nbytes": int(route_a.C_eff_pattern2.nbytes),
        "n_voxels": int(route_a.C_eff_pattern2.shape[0]),
        "max_abs_p2_diff": float(np.max(np.abs(route_a.C_eff_pattern2 - route_b.C_eff_pattern2)))
        if route_a.C_eff_pattern2.size
        else 0.0,
        "wired_default": "A",
        "route_C": "not_implemented",
    }


#: ``failure_reason`` codes; 0 = no failure. The post-projection J± recheck reuses 4.
FINITE_LOCAL_FAILURE_REASONS: dict[str, int] = {
    "none": 0,
    "max_iter": 1,
    "singular_K": 2,
    "nonpositive_macro_J": 3,
    "nonpositive_phase_J": 4,
    "nonfinite_input": 5,
}

#: Defaults of the ``CompositeBoxel.local_solver`` YAML block.
FINITE_LOCAL_SOLVER_DEFAULTS: dict[str, float | int | bool] = {
    "rel_tol": 1.0e-10,
    "abs_tol": 0.0,
    "max_iter": 20,
    "warm_start": True,
    "selective_backprojection": True,
}

#: The finite-strain path is f64 only.
FINITE_LOCAL_DTYPE: str = "f64"

#: Codes the solve-free Taylor mixture can report: it runs no Newton, and with
#: ``F^(p) = F_bar`` the macro-J gate already is the phase-J check.
FINITE_TAYLOR_REACHABLE_REASONS: tuple[str, ...] = (
    "none",
    "nonpositive_macro_J",
    "nonfinite_input",
)

#: Fractions are exact rationals ``counts / n_block``; more than a few ulp off 1 is a data error.
FINITE_TAYLOR_FRACTION_SUM_TOL: float = 1.0e-12

#: ``selective_backprojection = False`` (diagnostic, warns) accepts inadmissible trials unprojected.
SELECTIVE_BACKPROJECTION_IMPLEMENTED: bool = True


@dataclass(frozen=True)
class LocalSolverOptions:
    """``CompositeBoxel.local_solver`` options; defaults are :data:`FINITE_LOCAL_SOLVER_DEFAULTS`.

    ``selective_backprojection = False`` is diagnostic only and warns.
    """

    rel_tol: float = 1.0e-10
    abs_tol: float = 0.0
    max_iter: int = 20
    warm_start: bool = True
    selective_backprojection: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "rel_tol", float(self.rel_tol))
        object.__setattr__(self, "abs_tol", float(self.abs_tol))
        object.__setattr__(self, "max_iter", int(self.max_iter))
        object.__setattr__(self, "warm_start", bool(self.warm_start))
        object.__setattr__(self, "selective_backprojection", bool(self.selective_backprojection))
        if not np.isfinite(self.rel_tol) or self.rel_tol < 0.0:
            raise ValueError(f"rel_tol must be finite and >= 0, got {self.rel_tol!r}")
        if not np.isfinite(self.abs_tol) or self.abs_tol < 0.0:
            raise ValueError(f"abs_tol must be finite and >= 0, got {self.abs_tol!r}")
        if self.rel_tol == 0.0 and self.abs_tol == 0.0:
            raise ValueError("rel_tol and abs_tol cannot both be zero")
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter!r}")
        if not self.selective_backprojection:
            warn(
                "selective_backprojection=False is a diagnostic/test setting; "
                "production finite-strain ComBo requires selective back-projection.",
                UserWarning,
                stacklevel=3,
            )

    @classmethod
    def from_mapping(cls, mapping: dict[str, Any] | None) -> "LocalSolverOptions":
        """Build from a YAML ``local_solver`` block; unknown keys are errors."""
        if mapping is None:
            return cls()
        unknown = set(mapping) - set(FINITE_LOCAL_SOLVER_DEFAULTS)
        if unknown:
            raise ValueError(
                f"unknown local_solver keys {sorted(unknown)}; "
                f"accepted: {sorted(FINITE_LOCAL_SOLVER_DEFAULTS)}"
            )
        return cls(**mapping)


@dataclass(frozen=True)
class FiniteCompositeBoxelResult:
    """One local pair solve; field order is ``LOCAL_RESULT_FIELDS``.

    On failure ``P_eff``/``A_eff_flat81`` are all-NaN; kinematics keep the last state.
    """

    converged: bool
    failure_reason: int
    iterations: int
    backprojection_count: int
    a: np.ndarray  # [3]
    F_plus: np.ndarray  # [3, 3]
    F_minus: np.ndarray  # [3, 3]
    P_plus: np.ndarray  # [3, 3]
    P_minus: np.ndarray  # [3, 3]
    J_plus: float
    J_minus: float
    P_eff: np.ndarray  # [3, 3]
    A_eff_flat81: np.ndarray  # [81]
    residual_norm: float
    tolerance_used: float


@dataclass(frozen=True)
class FiniteTaylorMixtureResult:
    """One multiphase Taylor-mixture evaluation (no local solve).

    ``P_phases`` holds ``P^(p)(F_bar)`` in ``fractions`` order; empty on failure.
    """

    converged: bool
    failure_reason: int
    P_eff: np.ndarray  # [3, 3]
    A_eff_flat81: np.ndarray  # [81]
    fractions: np.ndarray  # [n]
    P_phases: tuple[np.ndarray, ...]


def _validate_taylor_fractions(fractions: np.ndarray, n_laws: int) -> np.ndarray:
    """Finite, non-negative fractions summing to 1, one per law."""
    c = np.asarray(fractions, dtype=np.float64).reshape(-1)
    if c.shape[0] != int(n_laws):
        raise ValueError(f"finite_taylor_mixture: {c.shape[0]} fractions for {n_laws} laws")
    if not np.all(np.isfinite(c)):
        raise ValueError("finite_taylor_mixture: fractions must be finite")
    if np.any(c < 0.0):
        raise ValueError("finite_taylor_mixture: fractions must be non-negative")
    total = float(c.sum())
    if abs(total - 1.0) > FINITE_TAYLOR_FRACTION_SUM_TOL:
        raise ValueError(f"finite_taylor_mixture: fractions must sum to 1, got {total!r}")
    return c


def _taylor_failure(reason: str, fractions: np.ndarray) -> FiniteTaylorMixtureResult:
    """A rejected Taylor boxel: zeroed response plus reason code.

    Zeros, not NaN, so host and Taichi twins write the same failed-boxel cache.
    """
    return FiniteTaylorMixtureResult(
        converged=False,
        failure_reason=FINITE_LOCAL_FAILURE_REASONS[reason],
        P_eff=np.zeros((3, 3), dtype=np.float64),
        A_eff_flat81=np.zeros(81, dtype=np.float64),
        fractions=fractions,
        P_phases=(),
    )


def laminate_d_matrix(normal_unit: np.ndarray) -> np.ndarray:
    """``D_{iJ,p} = delta_ip n_J`` as a 9x3 matrix, rows ``3i + J``, so ``D^T vec(P) = P n``."""
    n = np.asarray(normal_unit, dtype=np.float64).reshape(3)
    d = np.zeros((9, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            d[3 * i + j, i] = n[j]
    return d


def finite_phase_gradients(
    F_bar: np.ndarray,
    a: np.ndarray,
    c_plus: float,
    normal_unit: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Average-preserving Hadamard jump ``F± = F_bar ± (1/c±) a (x) n``."""
    F = np.asarray(F_bar, dtype=np.float64).reshape(3, 3)
    a_vec = np.asarray(a, dtype=np.float64).reshape(3)
    n = np.asarray(normal_unit, dtype=np.float64).reshape(3)
    jump = np.outer(a_vec, n)
    return F + jump / float(c_plus), F - jump / (1.0 - float(c_plus))


@dataclass(frozen=True)
class FiniteBetaInterval:
    """Scalar admissible interval at fixed ``(F_bar, c+, n)``, formed once per boxel.

    With ``q = F_bar^-T n``, ``eta = |q|``, ``m_beta = q/eta``, ``beta = a.m_beta``:
    ``J+ = (1 + eta beta/c+) J_bar``, ``J- = (1 - eta beta/c-) J_bar``, so ``J± > 0`` iff
    ``-c+/eta < beta < c-/eta``. ``beta = 0`` is always interior.
    """

    beta_lo: float
    beta_hi: float
    m_beta: np.ndarray  # [3]
    eta: float
    J_bar: float

    def beta_of(self, a: np.ndarray) -> float:
        """Determinant-active component ``β = aᵀm_β`` of a jump amplitude."""
        return float(np.asarray(a, dtype=np.float64).reshape(3) @ self.m_beta)

    def phase_jacobians(self, a: np.ndarray) -> tuple[float, float]:
        """``(J+, J-)`` from the determinant lemma."""
        beta = self.beta_of(a)
        return self.phase_jacobians_of_beta(beta)

    def phase_jacobians_of_beta(self, beta: float) -> tuple[float, float]:
        """``(J+, J-)`` as a function of ``beta`` alone."""
        b = float(beta)
        # c⁺ = −η·β_lo and c⁻ = η·β_hi, so the lemma is expressible in the
        # frozen interval alone: η β / c⁺ = −β/β_lo, η β / c⁻ = β/β_hi.
        return (
            (1.0 - b / self.beta_lo) * self.J_bar,
            (1.0 - b / self.beta_hi) * self.J_bar,
        )

    def contains(self, beta: float) -> bool:
        """Strict interior test: ``beta`` on a bound gives ``J± = 0``."""
        return bool(self.beta_lo < float(beta) < self.beta_hi)

    def is_admissible(self, a: np.ndarray) -> bool:
        """Whether a jump amplitude keeps both phase Jacobians positive."""
        a_vec = np.asarray(a, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(a_vec)):
            return False
        return self.contains(self.beta_of(a_vec))


def finite_beta_interval(
    F_bar: np.ndarray,
    c_plus: float,
    normal_unit: np.ndarray,
) -> FiniteBetaInterval:
    """Build the admissible interval ``(beta_min, beta_max)``; requires ``det F_bar > 0``.

    ``q`` uses ``inv(F_bar)^T n`` (not a solve) to match fixture records exactly.
    """
    F = np.asarray(F_bar, dtype=np.float64).reshape(3, 3)
    n = np.asarray(normal_unit, dtype=np.float64).reshape(3)
    c_p = float(c_plus)
    c_m = 1.0 - c_p
    q = np.linalg.inv(F).T @ n
    eta = float(np.linalg.norm(q))
    return FiniteBetaInterval(
        beta_lo=-c_p / eta,
        beta_hi=c_m / eta,
        m_beta=q / eta,
        eta=eta,
        J_bar=float(np.linalg.det(F)),
    )


def finite_selective_backprojection(
    a_current: np.ndarray,
    a_trial: np.ndarray,
    interval: FiniteBetaInterval,
) -> np.ndarray | None:
    """Midpoint back-projection of an inadmissible trial; ``None`` when none is needed.

    ``beta* = (beta_0 + beta_c)/2``, ``a* = a_1 + (beta* - beta_1) m_beta``: only the
    determinant-active component moves, and ``beta*`` is strictly interior. Pure
    kinematics, no law evaluation. Returns ``None`` for a non-finite ``beta_1`` so
    the ``nonfinite_input`` gate reports it.
    """
    beta1 = interval.beta_of(a_trial)
    if not np.isfinite(beta1):
        return None
    if not (beta1 <= interval.beta_lo or beta1 >= interval.beta_hi):
        return None
    beta_c = interval.beta_lo if beta1 <= interval.beta_lo else interval.beta_hi
    beta_star = 0.5 * (interval.beta_of(a_current) + beta_c)
    trial = np.asarray(a_trial, dtype=np.float64).reshape(3)
    return trial + (beta_star - beta1) * interval.m_beta


def finite_traction_residual(
    P_plus: np.ndarray,
    P_minus: np.ndarray,
    normal_unit: np.ndarray,
) -> np.ndarray:
    """Traction-jump residual ``r = (P+ - P-) n``."""
    n = np.asarray(normal_unit, dtype=np.float64).reshape(3)
    return (
        np.asarray(P_plus, dtype=np.float64).reshape(3, 3)
        - np.asarray(P_minus, dtype=np.float64).reshape(3, 3)
    ) @ n


def finite_laminate_jacobian(
    A_plus_flat81: np.ndarray,
    A_minus_flat81: np.ndarray,
    c_plus: float,
    normal_unit: np.ndarray,
) -> np.ndarray:
    """``K_lam = D^T (A+/c+ + A-/c-) D``, 3x3; flat-81 reshapes to rows ``3i+J``, cols ``3k+L``."""
    c_p = float(c_plus)
    c_m = 1.0 - c_p
    d = laminate_d_matrix(normal_unit)
    mixed = _as_flat81_matrix(A_plus_flat81, "A_plus_flat81") / c_p + (
        _as_flat81_matrix(A_minus_flat81, "A_minus_flat81") / c_m
    )
    return d.T @ mixed @ d


def finite_effective_tangent(
    A_plus_flat81: np.ndarray,
    A_minus_flat81: np.ndarray,
    c_plus: float,
    normal_unit: np.ndarray,
    K_lam: np.ndarray,
) -> np.ndarray:
    """``A_eff = A_V - dA D K_lam^-1 D^T dA`` in flat-81 order.

    Host copy of ``bricks.implicit_local.condensed_tangent`` (a ``@ti.func``) with
    ``sigma_eps = A_V``, ``sigma_Y = dA D``, ``F_Y_inv = K_lam^-1``, ``F_eps = D^T dA``.
    """
    c_p = float(c_plus)
    c_m = 1.0 - c_p
    a_p = _as_flat81_matrix(A_plus_flat81, "A_plus_flat81")
    a_m = _as_flat81_matrix(A_minus_flat81, "A_minus_flat81")
    d = laminate_d_matrix(normal_unit)
    a_v = c_p * a_p + c_m * a_m
    delta_a = a_p - a_m
    sigma_y = delta_a @ d  # 9×3
    f_eps = d.T @ delta_a  # 3×9
    a_eff = a_v - sigma_y @ np.linalg.solve(
        np.asarray(K_lam, dtype=np.float64).reshape(3, 3), f_eps
    )
    return np.ascontiguousarray(a_eff).reshape(81)


def finite_effective_stress(
    P_plus: np.ndarray,
    P_minus: np.ndarray,
    c_plus: float,
) -> np.ndarray:
    """``P_bar = c+ P+ + c- P-``."""
    c_p = float(c_plus)
    return c_p * np.asarray(P_plus, dtype=np.float64).reshape(3, 3) + (1.0 - c_p) * (
        np.asarray(P_minus, dtype=np.float64).reshape(3, 3)
    )


def finite_taylor_mixture(
    F_bar: np.ndarray,
    fractions: np.ndarray,
    laws: Sequence[Any],
) -> FiniteTaylorMixtureResult:
    """Multiphase finite-strain Taylor mixture (NumPy twin).

    ``F^(p) = F_bar``, ``P_T = sum c_p P^(p)``, ``A_T = sum c_p A^(p)``; no local Newton.
    Only ``nonfinite_input`` (5) and ``nonpositive_macro_J`` (3) can fire; failures
    return ``converged=False`` with zeroed tensors, never raise. ``laws`` follow the
    host PK1 protocol (:func:`_host_eval_pk1`) in ``fractions`` order.
    """
    F = np.asarray(F_bar, dtype=np.float64).reshape(3, 3)
    c = _validate_taylor_fractions(fractions, len(laws))
    if not np.all(np.isfinite(F)):
        return _taylor_failure("nonfinite_input", c)
    if float(np.linalg.det(F)) <= 0.0:
        return _taylor_failure("nonpositive_macro_J", c)

    P_eff = np.zeros((3, 3), dtype=np.float64)
    A_eff = np.zeros(81, dtype=np.float64)
    P_phases: list[np.ndarray] = []
    for weight, law in zip(c, laws, strict=True):
        P_p, A_p = _host_eval_pk1(law, F)
        if not (np.all(np.isfinite(P_p)) and np.all(np.isfinite(A_p))):
            return _taylor_failure("nonfinite_input", c)
        P_phases.append(P_p)
        P_eff += weight * P_p
        A_eff += weight * A_p
    return FiniteTaylorMixtureResult(
        converged=True,
        failure_reason=FINITE_LOCAL_FAILURE_REASONS["none"],
        P_eff=P_eff,
        A_eff_flat81=A_eff,
        fractions=c,
        P_phases=tuple(P_phases),
    )


def eval_composite_pair(
    F_bar: np.ndarray,
    c_plus: float,
    normal_xyz: np.ndarray,
    a_seed: np.ndarray | None,
    law_plus: Any,
    law_minus: Any,
    options: LocalSolverOptions | dict[str, Any] | None = None,
) -> FiniteCompositeBoxelResult:
    """Local finite-strain laminate equilibrium at one composite boxel (NumPy reference).

    Newton on the analytic 3x3 Jacobian for the jump ``a``; returns the effective PK1
    stress and the condensed 9x9 tangent (flat-81). ``max_iter`` caps steps; the state
    after the last step is also tested. A non-finite or inadmissible ``a_seed`` resets
    to zero. Numerical failures return ``converged=False`` with a reason code
    (no fallback to Taylor).

    Raises:
        ValueError: un-normalizable normal or ``c_plus`` outside ``(0, 1)``.
    """
    opts = _as_options(options)
    c_p = _finite_c_plus(c_plus)
    F = np.asarray(F_bar, dtype=np.float64).reshape(3, 3)

    # Normalize n first, gate the macro J second.
    if not np.all(np.isfinite(np.asarray(normal_xyz, dtype=np.float64))):
        return _finite_failure("nonfinite_input", F, np.zeros(3))
    n = _unit_normal(normal_xyz)

    if not np.all(np.isfinite(F)):
        return _finite_failure("nonfinite_input", F, np.zeros(3))
    if float(np.linalg.det(F)) <= 0.0:
        return _finite_failure("nonpositive_macro_J", F, np.zeros(3))

    sigma0 = _pair_reference_stress_scale(law_plus, law_minus)
    a = _finite_seed(a_seed, F, c_p, n, warm_start=opts.warm_start)
    backprojections = 0

    for iteration in range(opts.max_iter + 1):
        F_p, F_m = finite_phase_gradients(F, a, c_p, n)
        J_p = float(np.linalg.det(F_p))
        J_m = float(np.linalg.det(F_m))
        if not (np.isfinite(J_p) and np.isfinite(J_m)):
            return _finite_failure("nonfinite_input", F, a, iterations=iteration)
        if J_p <= 0.0 or J_m <= 0.0:
            # Only reachable with backprojection disabled.
            return _finite_failure(
                "nonpositive_phase_J",
                F,
                a,
                iterations=iteration,
                backprojection_count=backprojections,
            )

        P_p, A_p = _host_eval_pk1(law_plus, F_p)
        P_m, A_m = _host_eval_pk1(law_minus, F_m)
        if not (np.all(np.isfinite(P_p)) and np.all(np.isfinite(P_m))):
            return _finite_failure("nonfinite_input", F, a, iterations=iteration)
        if not (np.all(np.isfinite(A_p)) and np.all(np.isfinite(A_m))):
            return _finite_failure("nonfinite_input", F, a, iterations=iteration)

        residual = finite_traction_residual(P_p, P_m, n)
        residual_norm = float(np.linalg.norm(residual))
        tolerance = _finite_tolerance(P_p @ n, P_m @ n, sigma0, opts)

        K_lam = finite_laminate_jacobian(A_p, A_m, c_p, n)
        singular = _jacobian_is_singular_host(K_lam)

        if residual_norm <= tolerance:
            if singular:
                # A converged residual with a singular K_lam still has no
                # tangent to hand the global Krylov action.
                return _finite_failure(
                    "singular_K",
                    F,
                    a,
                    iterations=iteration,
                    backprojection_count=backprojections,
                    F_plus=F_p,
                    F_minus=F_m,
                    P_plus=P_p,
                    P_minus=P_m,
                    J_plus=J_p,
                    J_minus=J_m,
                    residual_norm=residual_norm,
                    tolerance_used=tolerance,
                )
            return FiniteCompositeBoxelResult(
                converged=True,
                failure_reason=FINITE_LOCAL_FAILURE_REASONS["none"],
                iterations=iteration,
                backprojection_count=backprojections,
                a=a.copy(),
                F_plus=F_p,
                F_minus=F_m,
                P_plus=P_p,
                P_minus=P_m,
                J_plus=J_p,
                J_minus=J_m,
                P_eff=finite_effective_stress(P_p, P_m, c_p),
                A_eff_flat81=finite_effective_tangent(A_p, A_m, c_p, n, K_lam),
                residual_norm=residual_norm,
                tolerance_used=tolerance,
            )

        if iteration == opts.max_iter:
            return _finite_failure(
                "max_iter",
                F,
                a,
                iterations=iteration,
                backprojection_count=backprojections,
                F_plus=F_p,
                F_minus=F_m,
                P_plus=P_p,
                P_minus=P_m,
                J_plus=J_p,
                J_minus=J_m,
                residual_norm=residual_norm,
                tolerance_used=tolerance,
            )

        if singular:
            return _finite_failure(
                "singular_K",
                F,
                a,
                iterations=iteration,
                backprojection_count=backprojections,
                F_plus=F_p,
                F_minus=F_m,
                P_plus=P_p,
                P_minus=P_m,
                J_plus=J_p,
                J_minus=J_m,
                residual_norm=residual_norm,
                tolerance_used=tolerance,
            )

        a_trial = a - np.linalg.solve(K_lam, residual)
        projected = _selective_backprojection(a, a_trial, F, c_p, n, opts)
        if projected is not None:
            a_trial, backprojections = projected, backprojections + 1
            # Recheck by direct determinants (not the lemma the projection used);
            # reuses code 4 ``nonpositive_phase_J``.
            F_p_star, F_m_star = finite_phase_gradients(F, a_trial, c_p, n)
            J_p_star = float(np.linalg.det(F_p_star))
            J_m_star = float(np.linalg.det(F_m_star))
            if not (np.isfinite(J_p_star) and np.isfinite(J_m_star)) or (
                J_p_star <= 0.0 or J_m_star <= 0.0
            ):
                return _finite_failure(
                    "nonpositive_phase_J",
                    F,
                    a_trial,
                    iterations=iteration + 1,
                    backprojection_count=backprojections,
                    F_plus=F_p_star,
                    F_minus=F_m_star,
                    J_plus=J_p_star,
                    J_minus=J_m_star,
                )
        a = a_trial

    raise AssertionError("composite-boxel local Newton fell through its loop")


def _as_flat81_matrix(A_flat81: np.ndarray, name: str) -> np.ndarray:
    """Flat-81 ``A_iJkL`` as a 9x9 matrix (rows ``3i+J``, cols ``3k+L``) via C-order reshape."""
    A = np.asarray(A_flat81, dtype=np.float64)
    if A.size != 81:
        raise ValueError(f"{name} must have 81 entries, got {A.size}")
    return np.ascontiguousarray(A).reshape(9, 9)


def _finite_c_plus(c_plus: float) -> float:
    """``0 < c+ < 1`` strictly: a pair domain has two live phases."""
    c = float(c_plus)
    if not np.isfinite(c):
        raise ValueError("c_plus must be finite")
    if not (0.0 < c < 1.0):
        raise ValueError(
            f"c_plus must be strictly inside (0, 1) for a finite pair boxel, got {c!r}"
        )
    return c


def _as_options(
    options: LocalSolverOptions | dict[str, Any] | None,
) -> LocalSolverOptions:
    if options is None:
        return LocalSolverOptions()
    if isinstance(options, LocalSolverOptions):
        return options
    return LocalSolverOptions.from_mapping(options)


def _host_eval_pk1(law: Any, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Host ``(P, A_flat81)`` from a stateless finite-strain law object.

    Uses ``eval_pk1_host(F)`` if present, else ``stress_pk1(F)`` and
    ``tangent_pk1_flat81(F)``; ``eval_pk1`` itself is a ``@ti.func``.
    """
    host = getattr(law, "eval_pk1_host", None)
    if host is not None:
        P, A = host(F)
        return (
            np.asarray(P, dtype=np.float64).reshape(3, 3),
            np.asarray(A, dtype=np.float64).reshape(81),
        )
    stress = getattr(law, "stress_pk1", None)
    tangent = getattr(law, "tangent_pk1_flat81", None)
    if stress is None or tangent is None:
        raise TypeError(
            f"{type(law).__name__} does not expose the host PK1 protocol "
            "(eval_pk1_host, or stress_pk1 + tangent_pk1_flat81)"
        )
    return (
        np.asarray(stress(F), dtype=np.float64).reshape(3, 3),
        np.asarray(tangent(F), dtype=np.float64).reshape(81),
    )


def _pair_reference_stress_scale(law_plus: Any, law_minus: Any) -> float:
    """``sigma0 = max(sigma0+, sigma0-)`` so a soft phase cannot lower the convergence floor."""
    scales = []
    for law, side in ((law_plus, "plus"), (law_minus, "minus")):
        getter = getattr(law, "reference_stress_scale", None)
        if getter is None:
            raise TypeError(
                f"{side}-phase law {type(law).__name__} has no "
                "reference_stress_scale(); required for the stress-scaled convergence floor"
            )
        value = float(getter())
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(
                f"{side}-phase reference stress scale must be finite and positive, got {value!r}"
            )
        scales.append(value)
    return max(scales)


def _finite_tolerance(
    t_plus: np.ndarray,
    t_minus: np.ndarray,
    sigma0: float,
    options: LocalSolverOptions,
) -> float:
    """``abs_tol + rel_tol * max(|t+|, |t-|, sigma0)``; ``sigma0`` is a floor for ``F_bar ~ I``."""
    scale = max(float(np.linalg.norm(t_plus)), float(np.linalg.norm(t_minus)), float(sigma0))
    return options.abs_tol + options.rel_tol * scale


def _finite_seed(
    a_seed: np.ndarray | None,
    F_bar: np.ndarray,
    c_plus: float,
    normal_unit: np.ndarray,
    *,
    warm_start: bool,
) -> np.ndarray:
    """Warm-start seed: zero when absent, non-finite or ``a.m_beta`` outside the interval."""
    if a_seed is None or not warm_start:
        return np.zeros(3, dtype=np.float64)
    a = np.asarray(a_seed, dtype=np.float64).reshape(3).copy()
    if not np.all(np.isfinite(a)):
        return np.zeros(3, dtype=np.float64)
    if not finite_beta_interval(F_bar, c_plus, normal_unit).is_admissible(a):
        return np.zeros(3, dtype=np.float64)
    return a


def _selective_backprojection(
    a_current: np.ndarray,
    a_trial: np.ndarray,
    F_bar: np.ndarray,
    c_plus: float,
    normal_unit: np.ndarray,
    options: LocalSolverOptions,
) -> np.ndarray | None:
    """Options-aware hook around :func:`finite_selective_backprojection`.

    With ``selective_backprojection = False`` it returns ``None``; the inadmissible trial
    is then caught by the next ``J±`` gate as ``nonpositive_phase_J``.
    """
    if not options.selective_backprojection:
        return None
    interval = finite_beta_interval(F_bar, c_plus, normal_unit)
    return finite_selective_backprojection(a_current, a_trial, interval)


def _jacobian_is_singular_host(K: np.ndarray) -> bool:
    """Host twin of ``bricks.implicit_local.jacobian_is_singular``.

    Column-Hadamard ratio ``|det Js| / prod_j |col_j(Js)|`` on the row-equilibrated
    ``Js = diag(1/max(|row_i|, 1e-300)) K``; threshold :data:`_SINGULAR_HADAMARD_RTOL`.
    """
    A = np.asarray(K, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(A)):
        return True
    row_norms = np.maximum(np.linalg.norm(A, axis=1), 1e-300)
    scaled = A / row_norms[:, None]
    hadamard = float(np.prod(np.linalg.norm(scaled, axis=0)))
    return bool(abs(float(np.linalg.det(scaled))) <= _SINGULAR_HADAMARD_RTOL * hadamard)


def _finite_failure(
    reason: str,
    F_bar: np.ndarray,
    a: np.ndarray,
    *,
    iterations: int = 0,
    backprojection_count: int = 0,
    F_plus: np.ndarray | None = None,
    F_minus: np.ndarray | None = None,
    P_plus: np.ndarray | None = None,
    P_minus: np.ndarray | None = None,
    J_plus: float = float("nan"),
    J_minus: float = float("nan"),
    residual_norm: float = float("nan"),
    tolerance_used: float = float("nan"),
) -> FiniteCompositeBoxelResult:
    """Failure record with its reason code; ``P_eff``/``A_eff_flat81`` are NaN."""
    nan33 = np.full((3, 3), np.nan, dtype=np.float64)
    F = np.asarray(F_bar, dtype=np.float64).reshape(3, 3)
    if F_plus is None or F_minus is None:
        F_plus = F.copy() if np.all(np.isfinite(F)) else nan33.copy()
        F_minus = F_plus.copy()
    return FiniteCompositeBoxelResult(
        converged=False,
        failure_reason=FINITE_LOCAL_FAILURE_REASONS[reason],
        iterations=int(iterations),
        backprojection_count=int(backprojection_count),
        a=np.asarray(a, dtype=np.float64).reshape(3).copy(),
        F_plus=np.asarray(F_plus, dtype=np.float64).reshape(3, 3),
        F_minus=np.asarray(F_minus, dtype=np.float64).reshape(3, 3),
        P_plus=nan33.copy() if P_plus is None else np.asarray(P_plus, np.float64),
        P_minus=nan33.copy() if P_minus is None else np.asarray(P_minus, np.float64),
        J_plus=float(J_plus),
        J_minus=float(J_minus),
        P_eff=nan33.copy(),
        A_eff_flat81=np.full(81, np.nan, dtype=np.float64),
        residual_norm=float(residual_norm),
        tolerance_used=float(tolerance_used),
    )


#: ``|x| < 1e300`` stands in for isfinite in Taichi scope: it is False for NaN and
#: ±inf and, unlike ``x != x``, survives ``fast_math`` folding self-compares.
_TI_FINITE_MAGNITUDE_LIMIT: float = 1e300


@ti.func
def _finite_flag_ti(x):
    """``1`` when ``x`` is finite, ``0`` for NaN/±inf (``i32`` so flags multiply)."""
    return ti.cast(ti.abs(x) < _TI_FINITE_MAGNITUDE_LIMIT, ti.i32)


@ti.func
def _finite_flag_mat_ti(m):
    """``1`` when every entry of a ``ti.Matrix`` is finite, else ``0``."""
    ok = 1
    for i, j in ti.static(ti.ndrange(m.n, m.m)):
        ok *= _finite_flag_ti(m[i, j])
    return ok


@ti.func
def _finite_flag_sum_ti(x):
    """``1`` when the sum of a matrix/vector is finite.

    Avoids unrolling 81 per-entry branches inside the Newton loop; any NaN/inf entry
    makes the sum non-finite.
    """
    return _finite_flag_ti(x.sum())


@ti.func
def laminate_d_matrix_ti(normal_unit):
    """``D_{iJ,p} = delta_ip n_J`` as a 9x3 ``ti.Matrix`` (rows ``3i + J``)."""
    d = ti.Matrix.zero(ti.f64, 9, 3)
    for i, j in ti.static(ti.ndrange(3, 3)):
        d[3 * i + j, i] = normal_unit[j]
    return d


@ti.func
def _flat81_to_9x9_ti(A):
    """Flat-81 R4 as a 9x9 ``ti.Matrix``, rows ``3i+J``, columns ``3k+L``.

    Runtime ``ndrange``, not ``ti.static``: unrolling a pure copy only costs compile time.
    """
    m = ti.Matrix.zero(ti.f64, 9, 9)
    for r, c in ti.ndrange(9, 9):
        m[r, c] = A[r * 9 + c]
    return m


@ti.func
def finite_local_solve_ti(
    F_bar,
    c_plus,
    normal_unit,
    a_seed,
    law_plus,
    law_minus,
    sigma0,
    rel_tol,
    abs_tol,
    max_iter,
    warm_start,
    backproject,
):
    """Taichi twin of :func:`eval_composite_pair`, step-for-step the same algorithm.

    Differences: laws via ``@ti.func eval_pk1``, tangent via the ``condensed_tangent``
    brick, 3x3 systems via ``inverse()`` (agrees to round-off, not bitwise), interval
    formed once. Caller guarantees unit ``normal_unit`` and ``0 < c_plus < 1``;
    ``sigma0`` is computed on the host. ``warm_start == 0`` forces the zero seed,
    ``backproject == 0`` disables projection.

    Returns:
        ``(converged, failure_reason, iterations, backprojection_count, a, P_eff,
        A_eff_flat81)``.
    """
    c_p = c_plus
    c_m = 1.0 - c_p

    converged = 0
    reason = FINITE_LOCAL_FAILURE_REASONS["none"]
    iterations = 0
    backprojections = 0
    a = ti.Vector.zero(ti.f64, 3)
    P_eff = ti.Matrix.zero(ti.f64, 3, 3)
    A_eff = R4(0.0)
    done = 0

    # Gate order: finite input, then macro J.
    J_bar = F_bar.determinant()
    if _finite_flag_mat_ti(F_bar) == 0:
        reason = FINITE_LOCAL_FAILURE_REASONS["nonfinite_input"]
        done = 1
    elif J_bar <= 0.0:
        reason = FINITE_LOCAL_FAILURE_REASONS["nonpositive_macro_J"]
        done = 1

    m_beta = ti.Vector.zero(ti.f64, 3)
    beta_lo = 0.0
    beta_hi = 0.0
    if done == 0:
        q = normal_unit * 0
        if ti.static(native_inverse3.use_native(F_bar)):
            q = native_inverse3.native_inverse3(F_bar).transpose() @ normal_unit
        else:
            q = F_bar.inverse().transpose() @ normal_unit
        eta = q.norm()
        m_beta = q / eta
        beta_lo = -c_p / eta
        beta_hi = c_m / eta
        if warm_start != 0:
            beta_seed = a_seed.dot(m_beta)
            if _finite_flag_ti(beta_seed) != 0:
                if beta_seed > beta_lo and beta_seed < beta_hi:
                    a = a_seed

    d_mat = laminate_d_matrix_ti(normal_unit)

    it = 0
    while done == 0:
        jump = a.outer_product(normal_unit)
        F_p = F_bar + jump / c_p
        F_m = F_bar - jump / c_m
        J_p = F_p.determinant()
        J_m = F_m.determinant()

        if _finite_flag_ti(J_p) * _finite_flag_ti(J_m) == 0:
            reason = FINITE_LOCAL_FAILURE_REASONS["nonfinite_input"]
            iterations = it
            done = 1
        elif J_p <= 0.0 or J_m <= 0.0:
            reason = FINITE_LOCAL_FAILURE_REASONS["nonpositive_phase_J"]
            iterations = it
            done = 1
        else:
            P_p, A_p = law_plus.eval_pk1(F_p)
            P_m, A_m = law_minus.eval_pk1(F_m)
            law_output_finite = (
                _finite_flag_sum_ti(P_p)
                * _finite_flag_sum_ti(P_m)
                * _finite_flag_sum_ti(A_p)
                * _finite_flag_sum_ti(A_m)
            )

            residual = (P_p - P_m) @ normal_unit
            residual_norm = residual.norm()
            scale = ti.max((P_p @ normal_unit).norm(), (P_m @ normal_unit).norm(), sigma0)
            tolerance = abs_tol + rel_tol * scale

            a_p9 = _flat81_to_9x9_ti(A_p)
            a_m9 = _flat81_to_9x9_ti(A_m)
            k_lam = d_mat.transpose() @ (a_p9 / c_p + a_m9 / c_m) @ d_mat
            singular = jacobian_is_singular(k_lam)

            if law_output_finite == 0:
                reason = FINITE_LOCAL_FAILURE_REASONS["nonfinite_input"]
                iterations = it
                done = 1
            elif residual_norm <= tolerance:
                iterations = it
                done = 1
                if singular:
                    reason = FINITE_LOCAL_FAILURE_REASONS["singular_K"]
                else:
                    converged = 1
                    P_eff = c_p * P_p + c_m * P_m
                    delta_a = a_p9 - a_m9
                    a_eff9 = condensed_tangent(
                        c_p * a_p9 + c_m * a_m9,
                        delta_a @ d_mat,
                        k_lam.inverse(),
                        d_mat.transpose() @ delta_a,
                    )
                    for r, c in ti.ndrange(9, 9):
                        A_eff[r * 9 + c] = a_eff9[r, c]
            elif it == max_iter:
                reason = FINITE_LOCAL_FAILURE_REASONS["max_iter"]
                iterations = it
                done = 1
            elif singular:
                reason = FINITE_LOCAL_FAILURE_REASONS["singular_K"]
                iterations = it
                done = 1
            else:
                a_trial = a - k_lam.inverse() @ residual
                beta1 = a_trial.dot(m_beta)
                needs_projection = 0
                if _finite_flag_ti(beta1) != 0:
                    if beta1 <= beta_lo or beta1 >= beta_hi:
                        needs_projection = 1
                if backproject != 0 and needs_projection != 0:
                    beta_c = beta_hi
                    if beta1 <= beta_lo:
                        beta_c = beta_lo
                    beta_star = 0.5 * (a.dot(m_beta) + beta_c)
                    a_trial = a_trial + (beta_star - beta1) * m_beta
                    backprojections += 1
                    # Post-projection recheck by direct determinants; both causes report nonpositive_phase_J.
                    jump_s = a_trial.outer_product(normal_unit)
                    j_p_s = (F_bar + jump_s / c_p).determinant()
                    j_m_s = (F_bar - jump_s / c_m).determinant()
                    star_ok = _finite_flag_ti(j_p_s) * _finite_flag_ti(j_m_s)
                    if star_ok == 0 or j_p_s <= 0.0 or j_m_s <= 0.0:
                        reason = FINITE_LOCAL_FAILURE_REASONS["nonpositive_phase_J"]
                        iterations = it + 1
                        done = 1
                a = a_trial
                it += 1

    return converged, reason, iterations, backprojections, a, P_eff, A_eff


@ti.func
def finite_taylor_mixture_ti(F_bar, c0, c1, c2, c3, law0, law1, law2, law3):
    """Taichi twin of :func:`finite_taylor_mixture` with four constituents.

    Fixed at four: Taichi cannot iterate a Python list of law objects, so each is its
    own ``ti.template()``. Every law is evaluated unconditionally (``c_p = 0`` adds
    nothing; branching would serialize the kernel).

    Returns:
        ``(converged, reason, P_eff, A_eff)``; ``converged`` is ``i32``, ``A_eff`` flat-81.
    """
    converged = 0
    reason = FINITE_LOCAL_FAILURE_REASONS["none"]
    P_eff = ti.Matrix.zero(ti.f64, 3, 3)
    A_eff = R4(0.0)
    done = 0

    # Gate order: finite input, then macro J, so the reason distinguishes the two.
    if _finite_flag_mat_ti(F_bar) == 0:
        reason = FINITE_LOCAL_FAILURE_REASONS["nonfinite_input"]
        done = 1
    elif F_bar.determinant() <= 0.0:
        reason = FINITE_LOCAL_FAILURE_REASONS["nonpositive_macro_J"]
        done = 1

    if done == 0:
        P0, A0 = law0.eval_pk1(F_bar)
        P1, A1 = law1.eval_pk1(F_bar)
        P2, A2 = law2.eval_pk1(F_bar)
        P3, A3 = law3.eval_pk1(F_bar)
        law_output_finite = (
            _finite_flag_sum_ti(P0)
            * _finite_flag_sum_ti(P1)
            * _finite_flag_sum_ti(P2)
            * _finite_flag_sum_ti(P3)
            * _finite_flag_sum_ti(A0)
            * _finite_flag_sum_ti(A1)
            * _finite_flag_sum_ti(A2)
            * _finite_flag_sum_ti(A3)
        )
        if law_output_finite == 0:
            reason = FINITE_LOCAL_FAILURE_REASONS["nonfinite_input"]
        else:
            converged = 1
            P_eff = c0 * P0 + c1 * P1 + c2 * P2 + c3 * P3
            # Runtime loop, not ti.static: unrolling a weighted copy only costs compile time.
            for q in range(81):
                A_eff[q] = c0 * A0[q] + c1 * A1[q] + c2 * A2[q] + c3 * A3[q]

    return converged, reason, P_eff, A_eff
