"""Type-II Anderson mixer for multi-channel residual maps (proposal logic only, INV-IMP-4).

Entry point: :class:`AndersonMixer`. With pairs ``(d_j, r_j = d_P - d_j)``:
``gamma = argmin ||W^1/2 (r_k - DeltaR gamma)||^2 + lambda ||gamma||^2`` and
``x = clip(d_k + beta r_k - (DeltaD + beta DeltaR) gamma)``, ``W_c = 1/n_c``.
The Gram is assembled on device; the ``m x m`` solve runs on the host in f64.
See lesson L274.
"""

# No ``from __future__ import annotations``: Taichi kernels below.

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import taichi as ti

from ..utils.backend import resolve_reduce_dtype
from ..utils.layout import Layout

_F32_RANK_TOL = 1.0e-5
_F64_RANK_TOL = 1.0e-12


def _is_f32(dtype) -> bool:
    return dtype in (ti.f32, getattr(ti, "float32", ti.f32))


def default_anderson_rank_tol(dtype) -> float:
    """Relative eigenvalue cutoff for the Gram: ``1e-5`` on f32, ``1e-12`` otherwise."""
    return _F32_RANK_TOL if _is_f32(dtype) else _F64_RANK_TOL


def _itemsize(dtype) -> int:
    return 4 if _is_f32(dtype) else 8


def _dims_product(layout: Layout) -> int:
    n = 1
    for d in layout.dims:
        n *= int(d)
    return n


def _nan() -> float:
    return float("nan")


def check_anderson_window(buf, m: int, lda: int, dtype, rank_tol: float) -> dict:
    """Zero-window / rank / finiteness decision on a packed Gram bank (host, f64).

    The rank / zero-window policy every Anderson proposal shares. ``buf`` holds
    the Gram at ``[p * lda + q]``, the RHS at ``lda*lda + p`` and residual
    energies at ``lda*lda + lda + p``. Zero window: max Gram entry below
    ``(8 eps)^2`` times the largest residual energy. Rank: eigenvalues of the
    max-scaled unregularized Gram above ``rank_tol * lambda_max``; ``rank < m``
    is ``"rank_deficient"``.
    """
    buf = np.asarray(buf, dtype=np.float64)
    if not np.isfinite(buf).all():
        return {"ok": False, "reason": "nonfinite", "rank": 0}
    gram = buf[: lda * lda].reshape(lda, lda)[:m, :m].copy()
    gram = 0.5 * (gram + gram.T)
    rhs = buf[lda * lda : lda * lda + m].copy()
    gram_scale = float(np.max(np.abs(gram)))
    if not math.isfinite(gram_scale):
        return {"ok": False, "reason": "nonfinite", "rank": 0}
    energy_offset = lda * lda + lda
    residual_scale_sq = float(np.max(buf[energy_offset : energy_offset + m + 1]))
    zero_relative = 8.0 * float(np.finfo(np.float32 if _is_f32(dtype) else np.float64).eps)
    zero_cutoff = zero_relative * zero_relative * residual_scale_sq
    if not math.isfinite(residual_scale_sq) or not math.isfinite(zero_cutoff):
        return {"ok": False, "reason": "nonfinite", "rank": 0}
    if gram_scale <= zero_cutoff:
        return {"ok": False, "reason": "zero_window", "rank": 0}

    evals = np.linalg.eigvalsh(gram / gram_scale)
    lam_max = float(evals[-1])
    if not math.isfinite(lam_max):
        return {"ok": False, "reason": "nonfinite", "rank": 0}

    rel = rank_tol * lam_max
    rank = int(np.count_nonzero(evals > rel))
    if rank < m:
        return {"ok": False, "reason": "rank_deficient", "rank": rank}

    lam_min = float(evals[0])
    return {
        "ok": True,
        "reason": None,
        "rank": rank,
        "gram": gram,
        "rhs": rhs,
        "lam_max": lam_max,
        "lam_min": lam_min,
    }


def solve_anderson_coefficients(check: dict, m: int, regularizer: float):
    """``gamma`` from a passed window check (host least squares); ``None`` if nonfinite."""
    system = check["gram"] + float(regularizer) * np.eye(m, dtype=np.float64)
    gamma, _, _, _ = np.linalg.lstsq(system, check["rhs"], rcond=None)
    gamma = np.asarray(gamma, dtype=np.float64).reshape(m)
    return gamma if np.isfinite(gamma).all() else None


@dataclass(frozen=True)
class AndersonProposal:
    """Diagnostics for one :meth:`AndersonMixer.propose`; the candidate lives in mixer-owned buffers."""

    usable: bool
    reason: str  # "" if usable, else a stable token
    rank: int
    conditioning: float  # estimate; nan if unusable
    regularization: float
    coefficient_norm: float  # ||gamma||_2; nan if unusable
    projection_magnitude: float
    # UNPROJECTED extrapolation norm; the box projection's change is ``clipping_change_norm``.
    depth_used: int
    clipping_change_norm: float = float("nan")


@ti.data_oriented
class AndersonMixer:
    """Type-II Anderson mixer on one or more compact scalar channels.

    Args:
        depth: window depth ``m``; ``depth <= 0`` disables mixing.
        beta: mixing parameter, ``0 < beta <= 1``.
        warmup: :meth:`observe` calls required before a usable proposal.
        rank_tol: Gram eigenvalue cutoff; ``None`` uses :func:`default_anderson_rank_tol`.
        regularizer: Tikhonov ``lambda``; does not rescue a zero or rank-deficient window.
        channel_sizes: ``n_c`` in ``W_c = 1/n_c``; must match the layouts.
        reduce_rank_window: on ``"rank_deficient"`` retry at depths ``m-1 .. 1``.
    """

    def __init__(
        self,
        layouts: Sequence[Layout],
        *,
        dtype=ti.f64,
        depth: int = 3,
        beta: float = 1.0,
        warmup: int = 1,
        rank_tol: float | None = None,
        regularizer: float = 0.0,
        channel_sizes: Sequence[int] | None = None,
        name: str = "AndersonMixer",
        disabled: bool = False,
        reduce_rank_window: bool = False,
    ):
        layouts = tuple(layouts)
        if not layouts:
            raise ValueError("AndersonMixer requires at least one channel layout.")
        for i, layout in enumerate(layouts):
            if layout.kind != "scalar":
                raise ValueError(
                    f"AndersonMixer supports scalar layouts only (channel {i} kind={layout.kind!r})."
                )
        if int(depth) < 0:
            raise ValueError(f"depth must be >= 0, got {depth}")
        if not (0.0 < float(beta) <= 1.0):
            raise ValueError(f"beta must satisfy 0 < beta <= 1, got {beta}")
        if int(warmup) < 0:
            raise ValueError(f"warmup must be >= 0, got {warmup}")
        if float(regularizer) < 0.0:
            raise ValueError(f"regularizer must be >= 0, got {regularizer}")

        inferred = tuple(_dims_product(layout) for layout in layouts)
        if channel_sizes is None:
            sizes = inferred
        else:
            sizes = tuple(int(n) for n in channel_sizes)
            if len(sizes) != len(layouts):
                raise ValueError(f"channel_sizes length {len(sizes)} != n_channels {len(layouts)}")
            if any(n <= 0 for n in sizes):
                raise ValueError(f"channel_sizes must be positive, got {sizes}")
            if sizes != inferred:
                raise ValueError(f"channel_sizes {sizes} must match layout dim products {inferred}")
        if rank_tol is not None and not (float(rank_tol) > 0.0):
            raise ValueError(f"rank_tol must be > 0 when given, got {rank_tol}")

        self.layouts = layouts
        self.dtype = dtype
        self.depth = int(depth)
        self.beta = float(beta)
        self.warmup = int(warmup)
        self.regularizer = float(regularizer)
        self.rank_tol = (
            float(rank_tol) if rank_tol is not None else default_anderson_rank_tol(dtype)
        )
        self.name = name
        self.disabled = bool(disabled)
        self.reduce_rank_window = bool(reduce_rank_window)
        self._n_channels = len(layouts)
        self._channel_sizes = sizes
        self._reduce_dtype = resolve_reduce_dtype(self.dtype)
        self._n_slots = self.depth + 1 if self.depth > 0 else 0

        self._d_hist: list[list] = []
        self._r_hist: list[list] = []
        self._candidate: list = []
        self._scratch: list = []
        for c, layout in enumerate(layouts):
            d_slots = []
            r_slots = []
            for s in range(self._n_slots):
                d_slots.append(
                    ti.field(dtype=self.dtype, shape=layout.dims, name=f"{name}_d_c{c}_s{s}")
                )
                r_slots.append(
                    ti.field(dtype=self.dtype, shape=layout.dims, name=f"{name}_r_c{c}_s{s}")
                )
            self._d_hist.append(d_slots)
            self._r_hist.append(r_slots)
            self._candidate.append(
                ti.field(dtype=self.dtype, shape=layout.dims, name=f"{name}_cand_c{c}")
            )
            self._scratch.append(
                ti.field(dtype=self.dtype, shape=layout.dims, name=f"{name}_scr_c{c}")
            )

        # Gram + RHS + retained-residual energies packed for a single device-to-host transfer.
        pack_n = (self.depth + 1) ** 2 if self.depth > 0 else 1
        self._pack = ti.field(dtype=self._reduce_dtype, shape=(pack_n,), name=f"{name}_pack")
        self._red = ti.field(dtype=self._reduce_dtype, shape=(), name=f"{name}_red")
        self._bad = ti.field(dtype=ti.i32, shape=(), name=f"{name}_bad")

        self._count = 0
        self._oldest = 0
        self._n_observe = 0
        self._proposal_open = False

    def observe(self, d_k: Sequence, d_P: Sequence) -> None:
        """Record the retained pair ``(d_k, r_k = d_P - d_k)``; does not mix."""
        d_k = self._require_channels(d_k, "d_k")
        d_P = self._require_channels(d_P, "d_P")
        self._n_observe += 1
        self._proposal_open = False
        if self._n_slots == 0:
            return
        slot = self._write_index()
        for c in range(self._n_channels):
            self._copy_field(self._d_hist[c][slot], d_k[c])
            self._residual_field(self._r_hist[c][slot], d_P[c], d_k[c])
        if self._count < self._n_slots:
            self._count += 1
        else:
            self._oldest = (self._oldest + 1) % self._n_slots

    def propose(self, lower: Sequence, upper: float | Sequence = 1.0) -> AndersonProposal:
        """Type-II candidate into mixer-owned buffers, clipped to ``[lower, upper]``.

        ``upper`` is a scalar or per-channel fields. Neither ``d_P`` nor the history
        is modified; an unusable window returns ``usable=False`` (no damped Picard
        stand-in). The rank / zero-window policy is :func:`check_anderson_window`.
        """
        lower = self._require_channels(lower, "lower")
        upper_fields, upper_scalar = self._resolve_upper(upper)
        return self._propose(lower, upper_fields, upper_scalar, clip=True)

    def propose_unbounded(self) -> AndersonProposal:
        """Type-II candidate without box projection, for unbounded unknowns.

        Affine invariants shared by every retained ``x_j`` and ``x_j + r_j``
        carry over to the candidate up to round-off.
        """
        return self._propose(None, None, None, clip=False)

    def _propose(self, lower, upper_fields, upper_scalar, *, clip: bool) -> AndersonProposal:
        if self.disabled or self.depth <= 0:
            return self._unusable("disabled")
        if self._n_observe < self.warmup:
            return self._unusable("warmup")
        if self._count < 2:
            return self._unusable("empty_window")

        m_start = min(self.depth, self._count - 1)
        if self._window_nonfinite():
            return self._unusable("nonfinite", depth_used=m_start)

        depths = [m_start]
        if self.reduce_rank_window and m_start > 1:
            depths = list(range(m_start, 0, -1))

        m = m_start
        check = None
        for m in depths:
            check = self._assemble_and_check(m)
            if check["ok"]:
                break
            if check["reason"] != "rank_deficient":
                return self._unusable(check["reason"], depth_used=m, rank=check["rank"])
        if not check["ok"]:
            return self._unusable(check["reason"], depth_used=m, rank=check["rank"])

        rank = check["rank"]
        gamma = solve_anderson_coefficients(check, m, self.regularizer)
        if gamma is None:
            return self._unusable("nonfinite", depth_used=m, rank=rank)

        lam_max, lam_min = check["lam_max"], check["lam_min"]
        cond = lam_max / lam_min if lam_min > 0.0 else _nan()
        coeff_norm = float(np.linalg.norm(gamma))
        proj, clip_change = self._write_candidate(
            m, gamma, lower, upper_fields=upper_fields, upper_scalar=upper_scalar, clip=clip
        )
        if self._candidate_nonfinite() or not math.isfinite(proj):
            return self._unusable("nonfinite", depth_used=m, rank=rank)

        self._proposal_open = True
        return AndersonProposal(
            usable=True,
            reason="",
            rank=rank,
            conditioning=float(cond),
            regularization=self.regularizer,
            coefficient_norm=coeff_norm,
            projection_magnitude=float(proj),
            depth_used=m,
            clipping_change_norm=float(clip_change),
        )

    @property
    def history_count(self) -> int:
        """Retained ``(d, r)`` pairs (0 .. depth+1); a usable proposal needs two."""
        return int(self._count)

    def candidate_fields(self) -> Sequence:
        return tuple(self._candidate)

    def accept(self) -> None:
        """Close the proposal; the next :meth:`observe` of the retained state records it."""
        self._proposal_open = False

    def reject(self) -> None:
        """Discard the proposal and clear the window (warm-up restarts too)."""
        self._count = 0
        self._oldest = 0
        self._n_observe = 0
        self._proposal_open = False

    def discard_latest_observation(self) -> None:
        """Discard the open proposal and its newest pair; older secants stay.

        Keeps the next proposal from repeating the rejected trial (see
        lesson L305).
        """
        if self._count > 0:
            self._count -= 1
            self._n_observe = max(self._n_observe - 1, 0)
            if self._count == 0:
                self._oldest = 0
        self._proposal_open = False

    def reset(self) -> None:
        """Clear all attempt-local history (new subincrement, rejected attempt, latch change)."""
        self._count = 0
        self._oldest = 0
        self._n_observe = 0
        self._proposal_open = False

    def memory_bytes(self) -> int:
        """Bytes of mixer buffers: ``m+1`` pairs, candidate and scratch per channel, packed bank."""
        n_sum = int(sum(self._channel_sizes))
        item = _itemsize(self.dtype)
        n_vec = (self._n_slots * 2 + 2) * n_sum
        packed = int(self._pack.shape[0]) if self.depth > 0 else 0
        red_item = _itemsize(self._reduce_dtype)
        return n_vec * item + packed * red_item + red_item + 4

    def _unusable(
        self,
        reason: str,
        *,
        depth_used: int = 0,
        rank: int = 0,
    ) -> AndersonProposal:
        self._proposal_open = False
        return AndersonProposal(
            usable=False,
            reason=reason,
            rank=rank,
            conditioning=_nan(),
            regularization=self.regularizer,
            coefficient_norm=_nan(),
            projection_magnitude=_nan(),
            depth_used=depth_used,
        )

    def _require_channels(self, fields: Sequence, label: str) -> Sequence:
        fields = tuple(fields)
        if len(fields) != self._n_channels:
            raise ValueError(
                f"{label} has {len(fields)} fields, expected {self._n_channels} channels"
            )
        return fields

    def _resolve_upper(self, upper: float | Sequence) -> tuple[Sequence | None, float | None]:
        """Split ``upper`` into per-channel fields (list/tuple) or a scalar cap."""
        if isinstance(upper, (list, tuple)):
            fields = self._require_channels(upper, "upper")
            for c, (uf, layout) in enumerate(zip(fields, self.layouts, strict=True)):
                if tuple(uf.shape) != tuple(layout.dims):
                    raise ValueError(
                        f"upper[{c}] shape {tuple(uf.shape)} != channel shape {tuple(layout.dims)}"
                    )
            return fields, None
        return None, float(upper)

    def _assemble_and_check(self, m: int) -> dict:
        """Assemble the Gram/RHS for depth ``m`` and run :func:`check_anderson_window`."""
        self._assemble_gram(m)
        buf = np.array(self._pack.to_numpy(), dtype=np.float64, copy=True)
        return check_anderson_window(buf, m, self.depth, self.dtype, self.rank_tol)

    def _write_index(self) -> int:
        if self._count < self._n_slots:
            return self._slot(self._count)
        return self._oldest

    def _slot(self, chron: int) -> int:
        return (self._oldest + chron) % self._n_slots

    def _window_nonfinite(self) -> bool:
        self._bad[None] = 0
        for c in range(self._n_channels):
            for k in range(self._count):
                slot = self._slot(k)
                self._count_nonfinite(self._d_hist[c][slot], self._bad)
                self._count_nonfinite(self._r_hist[c][slot], self._bad)
        return int(self._bad[None]) > 0

    def _candidate_nonfinite(self) -> bool:
        self._bad[None] = 0
        for c in range(self._n_channels):
            self._count_nonfinite(self._candidate[c], self._bad)
        return int(self._bad[None]) > 0

    def _assemble_gram(self, m: int) -> None:
        self._zero_pack()
        lda = self.depth
        newest = self._count - 1
        newest_slot = self._slot(newest)
        for c, n_c in enumerate(self._channel_sizes):
            w = 1.0 / float(n_c)
            r_k = self._r_hist[c][newest_slot]
            for p in range(m):
                old_p = self._slot(self._count - m + p - 1)
                new_p = self._slot(self._count - m + p)
                r_old_p = self._r_hist[c][old_p]
                r_new_p = self._r_hist[c][new_p]
                rhs_idx = lda * lda + p
                self._accum_dot_diff_vec(
                    r_new_p,
                    r_old_p,
                    r_k,
                    w,
                    rhs_idx,
                    lda * lda + lda + p,
                    lda * lda + lda + m,
                    p == 0,
                )
                for q in range(m):
                    old_q = self._slot(self._count - m + q - 1)
                    new_q = self._slot(self._count - m + q)
                    self._accum_dot_diff_diff(
                        r_new_p,
                        r_old_p,
                        self._r_hist[c][new_q],
                        self._r_hist[c][old_q],
                        w,
                        p * lda + q,
                    )

    def _write_candidate(
        self,
        m: int,
        gamma,
        lower: Sequence,
        *,
        upper_fields: Sequence | None = None,
        upper_scalar: float | None = None,
        clip: bool = True,
    ) -> tuple[float, float]:
        """Write the candidate; return ``W``-weighted ``(correction_norm, clipping_change_norm)``."""
        newest = self._slot(self._count - 1)
        clip_sq = 0.0
        for c in range(self._n_channels):
            self._zero_field(self._scratch[c])
            for p in range(m):
                old_s = self._slot(self._count - m + p - 1)
                new_s = self._slot(self._count - m + p)
                self._accum_secant(
                    self._scratch[c],
                    self._d_hist[c][new_s],
                    self._d_hist[c][old_s],
                    self._r_hist[c][new_s],
                    self._r_hist[c][old_s],
                    float(gamma[p]),
                    self.beta,
                )
            self._combine_picard(
                self._candidate[c],
                self._d_hist[c][newest],
                self._r_hist[c][newest],
                self.beta,
            )
            self._axpy_field(self._candidate[c], -1.0, self._scratch[c])
            if not clip:
                continue
            if upper_fields is not None:
                self._clip_field_arr(self._candidate[c], lower[c], upper_fields[c], self._red)
            else:
                self._clip_field(self._candidate[c], lower[c], upper_scalar, self._red)
            clip_sq += float(self._red[None]) / float(self._channel_sizes[c])
        clip_norm = math.sqrt(clip_sq) if math.isfinite(clip_sq) and clip_sq >= 0.0 else _nan()
        return self._weighted_norm(self._scratch), clip_norm

    def _weighted_norm(self, fields: Sequence) -> float:
        total = 0.0
        for c, n_c in enumerate(self._channel_sizes):
            self._dot_field(fields[c], fields[c], self._red)
            total += float(self._red[None]) / float(n_c)
        if not math.isfinite(total) or total < 0.0:
            return _nan()
        return math.sqrt(total)

    @ti.kernel
    def _copy_field(self, dst: ti.template(), src: ti.template()):
        for I in ti.grouped(src):
            dst[I] = src[I]

    @ti.kernel
    def _residual_field(self, r: ti.template(), d_p: ti.template(), d_k: ti.template()):
        for I in ti.grouped(r):
            r[I] = d_p[I] - d_k[I]

    @ti.kernel
    def _zero_field(self, f: ti.template()):
        for I in ti.grouped(f):
            f[I] = 0.0

    @ti.kernel
    def _zero_pack(self):
        for i in self._pack:
            self._pack[i] = 0.0

    @ti.kernel
    def _count_nonfinite(self, x: ti.template(), out: ti.template()):
        for I in ti.grouped(x):
            v = x[I]
            if ti.math.isnan(v) or ti.math.isinf(v):
                ti.atomic_add(out[None], 1)

    @ti.kernel
    def _accum_dot_diff_diff(
        self,
        a_new: ti.template(),
        a_old: ti.template(),
        b_new: ti.template(),
        b_old: ti.template(),
        w: float,
        idx: int,
    ):
        for I in ti.grouped(a_new):
            ti.atomic_add(
                self._pack[idx],
                w * (a_new[I] - a_old[I]) * (b_new[I] - b_old[I]),
            )

    @ti.kernel
    def _accum_dot_diff_vec(
        self,
        a_new: ti.template(),
        a_old: ti.template(),
        v: ti.template(),
        w: float,
        idx: int,
        old_energy_idx: int,
        newest_energy_idx: int,
        include_newest_energy: bool,
    ):
        for I in ti.grouped(a_new):
            ti.atomic_add(self._pack[idx], w * (a_new[I] - a_old[I]) * v[I])
            ti.atomic_add(self._pack[old_energy_idx], w * a_old[I] * a_old[I])
            if include_newest_energy:
                ti.atomic_add(self._pack[newest_energy_idx], w * v[I] * v[I])

    @ti.kernel
    def _accum_secant(
        self,
        out: ti.template(),
        d_new: ti.template(),
        d_old: ti.template(),
        r_new: ti.template(),
        r_old: ti.template(),
        gamma_p: float,
        beta: float,
    ):
        for I in ti.grouped(out):
            out[I] += gamma_p * ((d_new[I] - d_old[I]) + beta * (r_new[I] - r_old[I]))

    @ti.kernel
    def _combine_picard(
        self,
        out: ti.template(),
        d: ti.template(),
        r: ti.template(),
        beta: float,
    ):
        for I in ti.grouped(out):
            out[I] = d[I] + beta * r[I]

    @ti.kernel
    def _axpy_field(self, y: ti.template(), a: float, x: ti.template()):
        for I in ti.grouped(y):
            y[I] += a * x[I]

    @ti.kernel
    def _clip_field(self, x: ti.template(), lower: ti.template(), upper: float, out: ti.template()):
        out[None] = 0.0
        for I in ti.grouped(x):
            old = x[I]
            new = ti.max(lower[I], ti.min(upper, old))
            x[I] = new
            ti.atomic_add(out[None], (new - old) * (new - old))

    @ti.kernel
    def _clip_field_arr(
        self, x: ti.template(), lower: ti.template(), upper: ti.template(), out: ti.template()
    ):
        out[None] = 0.0
        for I in ti.grouped(x):
            old = x[I]
            new = ti.max(lower[I], ti.min(upper[I], old))
            x[I] = new
            ti.atomic_add(out[None], (new - old) * (new - old))

    @ti.kernel
    def _dot_field(self, a: ti.template(), b: ti.template(), out: ti.template()):
        out[None] = 0.0
        for I in ti.grouped(a):
            ti.atomic_add(out[None], a[I] * b[I])
