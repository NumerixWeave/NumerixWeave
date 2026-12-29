"""Type-II Anderson mixer for multi-channel residual maps (proposal logic only, INV-IMP-4).

Entry point: :class:`AndersonMixer`. With pairs ``(d_j, r_j = d_P - d_j)``:
``gamma = argmin ||W^1/2 (r_k - DeltaR gamma)||^2 + lambda ||gamma||^2`` and
``x = clip(d_k + beta r_k - (DeltaD + beta DeltaR) gamma)``, ``W_c = 1/n_c``.
The Gram is assembled on device. The small solve uses NW Engine or host NumPy.
See lesson L274.
"""

# No ``from __future__ import annotations``: Taichi kernels below.

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import taichi as ti

from ..utils.backend import as_local, coefficient_kernel, resolve_reduce_dtype
from ..utils.collective import (
    CollectiveSpace,
    _is_scalar_field,
    _is_taichi_field,
    admit_space,
    agree_solve_options,
)
from ..utils.layout import Layout, float_dtype
from ..utils.reductions import finite_as

_F32_RANK_TOL = 1.0e-5
_F64_RANK_TOL = 1.0e-12


_SOLVED, _ZERO_WINDOW, _RANK_DEFICIENT, _NONFINITE = range(4)
_WINDOW_REASONS = ("", "zero_window", "rank_deficient", "nonfinite")
_DeviceReport = ti.types.struct(
    state=ti.i32,
    depth=ti.i32,
    rank=ti.i32,
    conditioning=ti.f64,
    coefficient_norm=ti.f64,
    correction_sq=ti.f64,
    clipping_sq=ti.f64,
)


def _small_solve_backend(request, depth):
    if request not in ("auto", "host", "device"):
        raise ValueError("small_solve_backend must be 'auto', 'host', or 'device'")
    if request == "host":
        return "host"
    if depth > 8:
        if request == "device":
            raise ValueError("device Anderson small solve requires depth <= 8")
        return "host"
    solvers = getattr(getattr(ti, "nw", None), "solvers", None)
    available = all(callable(getattr(solvers, name, None)) for name in ("sym_eigvals", "sym_lstsq"))
    if available and ti.lang.impl.current_cfg().arch in (ti.cpu, ti.cuda):
        return "device"
    if request == "device":
        raise ValueError(
            "device Anderson small solve requires NW Engine small solvers on CPU or CUDA"
        )
    return "host"


def _is_f32(dtype) -> bool:
    return dtype in (ti.f32, getattr(ti, "float32", ti.f32))


def default_anderson_rank_tol(dtype) -> float:
    """Relative eigenvalue cutoff for the Gram: ``1e-5`` on f32, ``1e-12`` otherwise."""
    return _F32_RANK_TOL if _is_f32(dtype) else _F64_RANK_TOL


def _field_misfit(
    value, label: str, dims: tuple, mat_dim: int | None = None, dtype=None
) -> Exception | None:
    """Why ``value`` is not a field over ``dims``, scalar or with ``mat_dim x mat_dim`` entries,
    and of the float type ``dtype`` where that is given."""
    if mat_dim is None:
        kind, fits = "scalar field", _is_scalar_field(value)
    else:
        kind = f"field of {mat_dim}x{mat_dim} matrices"
        shape = (getattr(value, "n", None), getattr(value, "m", None))
        fits = _is_taichi_field(value) and shape == (mat_dim, mat_dim)
    if not fits:
        return TypeError(f"{label} must be a Taichi {kind}, got {type(value).__name__}")
    if tuple(value.shape) != tuple(dims):
        return ValueError(f"{label} has shape {tuple(value.shape)}, expected {tuple(dims)}")
    if dtype is not None:
        try:
            same = float_dtype(value.dtype) == float_dtype(dtype)
        except TypeError:
            same = False
        if not same:
            return ValueError(f"{label} must have the mixer's dtype {dtype}, not {value.dtype}")
    return None


def _itemsize(dtype) -> int:
    return 4 if _is_f32(dtype) else 8


def _dims_product(layout: Layout) -> int:
    n = 1
    for d in layout.dims:
        n *= int(d)
    return n


def _nan() -> float:
    return float("nan")


def _root(squared: float) -> float:
    """Square root of a reduced sum of squares, NaN when the sum is not a finite square."""
    return math.sqrt(squared) if math.isfinite(squared) and squared >= 0.0 else _nan()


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
    zero_cutoff = _zero_window_relative_sq(dtype) * residual_scale_sq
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


def _zero_window_relative_sq(dtype):
    eps = np.finfo(np.float32 if _is_f32(dtype) else np.float64).eps
    return float((8.0 * eps) ** 2)


@ti.func
def _solve_device_window(mixer: ti.template(), full):
    n = ti.static(mixer.depth)
    energy_offset = n * n + n
    mixer._report[None] = _DeviceReport(state=_NONFINITE, depth=full)
    bad = mixer._bad[None]
    ti.loop_config(serialize=True)
    for i in range((mixer.depth + 1) ** 2):
        if not finite_as(mixer._pack[i], mixer._reduce_dtype):
            bad = 1
    m = full
    while m > 0 and bad == 0:
        # Dropping the oldest secant selects the trailing principal block.
        start = full - m
        gram = ti.Matrix.zero(mixer._reduce_dtype, n, n)
        rhs = ti.Vector.zero(mixer._reduce_dtype, n)
        scale = ti.cast(0, mixer._reduce_dtype)
        energy = mixer._pack[energy_offset + full]
        for i in range(m):
            p = start + i
            rhs[i] = mixer._pack[n * n + p]
            energy = ti.max(energy, mixer._pack[energy_offset + p])
            for j in range(m):
                q = start + j
                gram[i, j] = 0.5 * (mixer._pack[p * n + q] + mixer._pack[q * n + p])
                scale = ti.max(scale, ti.abs(gram[i, j]))
        state = _ZERO_WINDOW
        rank = 0
        if not finite_as(scale, mixer._reduce_dtype):
            state = _NONFINITE
        elif scale > mixer._reduce_dtype(mixer._zero_relative_sq) * energy:
            # Use the Gram reduction precision. NumPy always promotes to f64.
            eig, status = ti.nw.solvers.sym_eigvals(gram / scale, active_n=m)
            state = _NONFINITE
            if status == 0:
                for i in range(m):
                    rank += ti.cast(
                        eig[i] > mixer._reduce_dtype(mixer.rank_tol) * eig[m - 1], ti.i32
                    )
                state = _RANK_DEFICIENT
                if rank == m:
                    for i in range(m):
                        gram[i, i] += mixer._reduce_dtype(mixer.regularizer)
                    x, _, solve_status = ti.nw.solvers.sym_lstsq(gram, rhs, active_n=m)
                    state = _NONFINITE
                    if solve_status == 0:
                        state = _SOLVED
                        norm_sq = ti.cast(0, mixer._reduce_dtype)
                        for i in range(m):
                            # Index coefficients by distance from the newest secant.
                            mixer._gamma[m - 1 - i] = x[i]
                            norm_sq += x[i] * x[i]
                        mixer._report[None].conditioning = eig[m - 1] / eig[0]
                        mixer._report[None].coefficient_norm = ti.sqrt(norm_sq)
        mixer._report[None].state = state
        mixer._report[None].rank = rank
        mixer._report[None].depth = m
        if state != _RANK_DEFICIENT or not ti.static(mixer.reduce_rank_window):
            break
        m -= 1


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


class _WindowOverRanks:
    """What an Anderson window needs when its entries are split between ranks.

    A mixer calls :meth:`_open_window` first and then allocates in its ``_configure``. The packed
    bank ends with one spare lane on several ranks, so the products of a window and the flag of a
    nonfinite entry are summed in one collective, on the device where the provider reduces there.
    """

    def _open_window(self, layouts, dtype, space) -> Exception | None:
        """Take ``space``, one for all channels or one per channel, and start an empty window.

        Returns this rank's refusal of the space, if there is one.
        """
        spaces = tuple(space) if isinstance(space, (list, tuple)) else (space,) * len(layouts)
        problem = None
        for layout, channel_space in zip(layouts, spaces, strict=False):
            refusal = admit_space(self, layout, dtype, None, channel_space)[1]
            problem = problem or refusal
        if len(spaces) != len(layouts):
            problem = ValueError(f"{len(spaces)} spaces were given for {len(layouts)} channels")
        providers = {id(getattr(channel_space, "provider", None)) for channel_space in spaces}
        if len(providers) > 1:
            problem = problem or ValueError("the spaces of the channels must share one provider")
        self.dtype = dtype
        self._spaces = spaces
        self.space = next((s for s in spaces if s is not None), None)
        self._distributed = self.space is not None and self.space.provider.world_size() > 1
        self._owned_only = self._distributed or any(
            s is not None and s.excludes_entries for s in spaces
        )
        #: The float type every field of a call must have: one rank with another one would round
        #: its entries alone. None without a space.
        self._space_dtype = None if self.space is None else dtype
        #: The owned entries of all ranks are counted at the first agreement, not here.
        self._weighed = self.space is None
        self._deferred_error = None
        self._call_error = None
        self._count = 0
        return problem

    def _defer(self, problem: Exception | None) -> None:
        """Raise a constructor's ``problem``, on several ranks at the first agreement."""
        self._deferred_error = problem
        if problem is not None and not self._distributed:
            raise problem

    def _admit(self, problem, options: dict, *, what: str, solver: str | None = None) -> None:
        """Raise ``problem``, this rank's refusal of a call, if there is one.

        With a space this is a collective: the ranks also compare ``options``.
        """
        if self.space is None:
            if problem is not None:
                raise problem
            return
        agree_solve_options(
            self.space,
            solver or type(self).__name__,
            resolve_reduce_dtype(self.dtype),
            self._deferred_error or self._call_error or problem,
            {} if self._deferred_error else options,
            what=what,
        )
        if not self._weighed:
            sizes = tuple(space.global_size() for space in self._spaces)
            if min(sizes) < 1:
                raise ValueError(f"{type(self).__name__}: no rank owns an entry of a channel")
            self._weigh(sizes)
            self._weighed = True

    def _sum_over_ranks(self, lanes: int) -> None:
        """Sum the first ``lanes`` packed lanes and the nonfinite flag over the ranks.

        The flag travels in lane ``lanes``, which is overwritten.
        """
        if self._distributed:
            self._flag_to_lane(lanes)
            self.space.provider.reduce_lanes(self._pack, lanes + 1, "sum")
            self._lane_to_flag(lanes)

    @ti.kernel
    def _flag_to_lane(self, lane: ti.i32):
        self._pack[lane] = self._bad[None]

    @ti.kernel
    def _lane_to_flag(self, lane: ti.i32):
        self._bad[None] = ti.cast(self._pack[lane] > 0.0, ti.i32)

    @ti.func
    def _skips(self, c: ti.template(), I) -> ti.i32:
        """1 for an entry of channel ``c`` that this rank stores but does not own."""
        skip = 0
        if ti.static(self._owned_only):
            skip = 1 - self._spaces[c]._is_owned(I)
        return skip


@ti.data_oriented
class AndersonMixer(_WindowOverRanks):
    """Type-II Anderson mixer on one or more compact scalar channels.

    Args:
        depth: window depth ``m``; ``depth <= 0`` disables mixing.
        beta: mixing parameter, ``0 < beta <= 1``.
        warmup: :meth:`observe` calls required before a usable proposal.
        rank_tol: Gram eigenvalue cutoff; ``None`` uses :func:`default_anderson_rank_tol`.
        regularizer: Tikhonov ``lambda``; does not rescue a zero or rank-deficient window.
        channel_sizes: ``n_c`` in ``W_c = 1/n_c``; must match the layouts.
        small_solve_backend: "auto" uses NW Engine on CPU or CUDA for depths up to 8
            when the small solvers are available. "host" selects NumPy and "device"
            requires the NW Engine path.
        reduce_rank_window: on ``"rank_deficient"`` retry at depths ``m-1 .. 1``.
        space: a :class:`~tisolvers.utils.collective.CollectiveSpace` over the rank-local
            storage of the channels, or a sequence with one per channel, all on one provider.
            ``channel_sizes`` is then refused: ``n_c`` is the number of entries that all ranks
            own, counted at the first proposal.

    Distributed use: with a ``space`` the Gram matrix, right-hand side, residual energies,
    norms and nonfinite flags cover the owned entries of all ranks once, so every rank finds
    the same rank, depth and coefficients. :meth:`observe` is local. A proposal is a collective
    and starts with an agreement: ranks that differ in the options, the retained window or the
    kind of bounds, or a wrong argument on one rank (also of the constructor or of
    :meth:`observe`), fail together. ``accept``, ``reject``, ``discard_latest_observation`` and
    ``reset`` are local, so every rank makes the same calls. Entries that a rank does not own are
    mixed from what it stored there; refresh them before use.
    """

    #: See :class:`~tisolvers.damage.base.ConstrainedDamageBase`.
    ROUTES_COLLECTIVE_SPACE = True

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
        small_solve_backend: str = "auto",
        space: CollectiveSpace | Sequence[CollectiveSpace] | None = None,
    ):
        layouts = tuple(layouts)
        if not layouts:
            raise ValueError("AndersonMixer requires at least one channel layout.")
        problem = self._open_window(layouts, dtype, space)
        self._oldest = 0
        self._n_observe = 0
        self._proposal_open = False
        if problem is None:
            try:
                self._configure(
                    layouts,
                    depth,
                    beta,
                    warmup,
                    rank_tol,
                    regularizer,
                    channel_sizes,
                    name,
                    disabled,
                    reduce_rank_window,
                    small_solve_backend,
                )
            except Exception as exc:  # the peers must hear of whatever it is
                problem = exc
        self._defer(problem)

    def _configure(
        self,
        layouts,
        depth,
        beta,
        warmup,
        rank_tol,
        regularizer,
        channel_sizes,
        name,
        disabled,
        reduce_rank_window,
        small_solve_backend,
    ) -> None:
        """Check the options and allocate the window."""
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
        elif self.space is not None:
            raise ValueError("channel_sizes cannot be given with a space, which counts them")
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
        self.depth = int(depth)
        self.small_solve_backend = _small_solve_backend(small_solve_backend, self.depth)
        self.beta = float(beta)
        self.warmup = int(warmup)
        self.regularizer = float(regularizer)
        self.rank_tol = (
            float(rank_tol) if rank_tol is not None else default_anderson_rank_tol(self.dtype)
        )
        self.name = name
        self.disabled = bool(disabled)
        self.reduce_rank_window = bool(reduce_rank_window)
        self._n_channels = len(layouts)
        # Floats: a count over many ranks does not fit the i32 literals of a kernel.
        self._channel_sizes = tuple(float(n) for n in sizes)
        self._reduce_dtype = resolve_reduce_dtype(self.dtype)
        self._n_slots = self.depth + 1 if self.depth > 0 else 0

        self._d_hist = []
        self._r_hist = []
        self._candidate: list = []
        self._scratch: list = []
        for c, layout in enumerate(layouts):
            if self.small_solve_backend == "device" and self.depth:
                shape = (self._n_slots, *layout.dims)
                self._d_hist.append(ti.field(self.dtype, shape=shape))
                self._r_hist.append(ti.field(self.dtype, shape=shape))
            else:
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
            if self.small_solve_backend == "host":
                self._scratch.append(
                    ti.field(dtype=self.dtype, shape=layout.dims, name=f"{name}_scr_c{c}")
                )

        # Gram, RHS and retained-residual energies share one packed bank.
        pack_n = ((self.depth + 1) ** 2 if self.depth > 0 else 1) + self._distributed
        self._pack = ti.field(dtype=self._reduce_dtype, shape=(pack_n,), name=f"{name}_pack")
        self._red = ti.field(dtype=self._reduce_dtype, shape=(), name=f"{name}_red")
        self._bad = ti.field(dtype=ti.i32, shape=(), name=f"{name}_bad")

        if self.small_solve_backend == "device" and self.depth:
            self._gamma = ti.field(self._reduce_dtype, shape=self.depth)
            self._report = _DeviceReport.field(shape=())
            self._zero_relative_sq = _zero_window_relative_sq(self.dtype)

    def _weigh(self, sizes: tuple[int, ...]) -> None:
        """Take ``n_c`` from the owned entries of all ranks."""
        self._channel_sizes = tuple(float(n) for n in sizes)

    def observe(self, d_k: Sequence, d_P: Sequence) -> None:
        """Record the retained pair ``(d_k, r_k = d_P - d_k)``; does not mix.

        On several ranks a wrong argument is raised by the next proposal, on every rank, until
        :meth:`reset` or :meth:`reject`.
        """
        if self._deferred_error is not None:
            return
        try:
            self._record(d_k, d_P)
        except Exception as exc:  # the peers must hear of whatever it is
            if not self._distributed:
                raise
            self._call_error = exc

    def _record(self, d_k: Sequence, d_P: Sequence) -> None:
        d_k = self._require_channels(d_k, "d_k")
        d_P = self._require_channels(d_P, "d_P")
        self._n_observe += 1
        self._proposal_open = False
        if self._n_slots == 0:
            return
        slot = self._write_index()
        for c in range(self._n_channels):
            if self.small_solve_backend == "device":
                self._store_device(c, d_k[c], d_P[c], slot)
            else:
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
        problem = upper_fields = upper_scalar = None
        if self._deferred_error is None:
            try:
                lower = self._require_channels(lower, "lower")
                upper_fields, upper_scalar = self._resolve_upper(upper)
            except Exception as exc:
                problem = exc
        self._admit_proposal(problem, bounds=True, upper=upper_scalar)
        return self._propose(lower, upper_fields, upper_scalar, clip=True)

    def propose_unbounded(self) -> AndersonProposal:
        """Type-II candidate without box projection, for unbounded unknowns.

        Affine invariants shared by every retained ``x_j`` and ``x_j + r_j``
        carry over to the candidate up to round-off.
        """
        self._admit_proposal(None, bounds=False, upper=None)
        return self._propose(None, None, None, clip=False)

    def _admit_proposal(self, problem, **call) -> None:
        """Raise ``problem``; with a space a collective that also compares options and window."""
        options = {}
        if self._deferred_error is None and self.space is not None:
            options = {
                "number of channels": self._n_channels,
                # The counts are taken once per distinct space, so the ranks must share the pattern.
                "space of each channel": str([self._spaces.index(s) for s in self._spaces]),
                "depth": self.depth,
                "beta": self.beta,
                "warmup": self.warmup,
                "rank_tol": self.rank_tol,
                "regularizer": self.regularizer,
                "disabled": self.disabled,
                "reduce_rank_window": self.reduce_rank_window,
                "small_solve_backend": self.small_solve_backend,
                "number of observations": self._n_observe,
                "number of retained pairs": self._count,
                **call,
            }
        self._admit(problem, options, what=f"{type(self).__name__}.propose")

    def _propose(self, lower, upper_fields, upper_scalar, *, clip: bool) -> AndersonProposal:
        if self.disabled or self.depth <= 0:
            return self._unusable("disabled")
        if self._n_observe < self.warmup:
            return self._unusable("warmup")
        if self._count < 2:
            return self._unusable("empty_window")

        m_start = min(self.depth, self._count - 1)
        if self.small_solve_backend == "device":
            return self._device_proposal(m_start, lower, upper_fields, upper_scalar)
        self._flag_nonfinite_history()
        if self._bad[None]:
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
        self._call_error = None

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
        self._call_error = None

    def memory_bytes(self) -> int:
        """Bytes of mixer buffers: ``m+1`` pairs, candidates, host-path scratch and reductions."""
        n_sum = sum(_dims_product(layout) for layout in self.layouts)
        item = _itemsize(self.dtype)
        n_vec = (self._n_slots * 2 + 1 + bool(self._scratch)) * n_sum
        packed = int(self._pack.shape[0]) if self.depth > 0 else 0
        red_item = _itemsize(self._reduce_dtype)
        device_bytes = (
            self.depth * red_item + 3 * 4 + 4 * 8
            if self.small_solve_backend == "device" and self.depth
            else 0
        )
        return device_bytes + n_vec * item + packed * red_item + red_item + 4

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
        for c, (value, layout) in enumerate(zip(fields, self.layouts, strict=True)):
            misfit = _field_misfit(value, f"{label}[{c}]", layout.dims, dtype=self._space_dtype)
            if misfit is not None:
                raise misfit
        return fields

    def _resolve_upper(self, upper: float | Sequence) -> tuple[Sequence | None, float | None]:
        """Split ``upper`` into per-channel fields (list/tuple) or a scalar cap."""
        if isinstance(upper, (list, tuple)):
            return self._require_channels(upper, "upper"), None
        return None, float(upper)

    def _assemble_and_check(self, m: int) -> dict:
        """Assemble the Gram/RHS for depth ``m`` and run :func:`check_anderson_window`."""
        self._assemble_gram(m)
        self._sum_over_ranks((self.depth + 1) ** 2)
        buf = np.array(self._pack.to_numpy(), dtype=np.float64, copy=True)
        return check_anderson_window(buf, m, self.depth, self.dtype, self.rank_tol)

    def _write_index(self) -> int:
        if self._count < self._n_slots:
            return self._slot(self._count)
        return self._oldest

    def _slot(self, chron: int) -> int:
        return (self._oldest + chron) % self._n_slots

    def _flag_nonfinite_history(self):
        self._bad.fill(0)
        for c in range(self._n_channels):
            for k in range(self._count):
                slot = self._slot(k)
                self._count_nonfinite(self._d_hist[c][slot], self._bad, c)
                self._count_nonfinite(self._r_hist[c][slot], self._bad, c)
        self._sum_over_ranks(0)

    def _candidate_nonfinite(self) -> bool:
        self._bad[None] = 0
        for c in range(self._n_channels):
            self._count_nonfinite(self._candidate[c], self._bad, c)
        self._sum_over_ranks(0)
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
                    c,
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
                        c,
                    )

    def _device_proposal(self, m, lower, upper_fields, upper_scalar):
        window = (m, self._oldest)
        bounds = (lower or (), upper_fields or (), upper_scalar or 0.0)
        if self._distributed:
            self._assemble_window(*window)
            self._sum_over_ranks((self.depth + 1) ** 2)
            self._solve_window(*window, *bounds)
            self._sum_over_ranks(2)
            report = self._close_report()
        else:
            report = self._device_candidate(*window, *bounds)
        if report.state != _SOLVED:
            return self._unusable(
                _WINDOW_REASONS[report.state], depth_used=report.depth, rank=report.rank
            )
        self._proposal_open = True
        return AndersonProposal(
            True,
            "",
            report.rank,
            report.conditioning,
            self.regularizer,
            report.coefficient_norm,
            math.sqrt(report.correction_sq),
            report.depth,
            math.sqrt(report.clipping_sq) if math.isfinite(report.clipping_sq) else _nan(),
        )

    @ti.kernel
    def _store_device(self, c: ti.template(), x: ti.template(), fx: ti.template(), slot: int):
        for I in ti.grouped(x):
            idx = ti.Vector([slot] + [I[j] for j in ti.static(range(I.n))])
            self._d_hist[c][idx] = x[I]
            self._r_hist[c][idx] = fx[I] - x[I]

    @ti.func
    def _history_index(self, oldest, chron, I):
        return ti.Vector([(oldest + chron) % self._n_slots] + [I[j] for j in ti.static(range(I.n))])

    @ti.func
    def _window_products(self, m, oldest):
        """Gram, right-hand side, energies and the nonfinite flag of the owned entries."""
        self._bad[None] = 0
        for k in self._pack:
            self._pack[k] = 0
        for c in ti.static(range(self._n_channels)):
            # A bare literal would be default_fp and round the weight of f64 fields.
            w = as_local(ti.f64(ti.static(1.0 / self._channel_sizes[c])), self.dtype)
            for I in ti.grouped(self._candidate[c]):
                if self._skips(c, I):
                    continue
                residual = ti.Vector.zero(self.dtype, self._n_slots)
                for j in range(m + 1):
                    idx = self._history_index(oldest, j, I)
                    residual[j] = self._r_hist[c][idx]
                    if not finite_as(residual[j], self.dtype) or not finite_as(
                        self._d_hist[c][idx], self.dtype
                    ):
                        ti.atomic_or(self._bad[None], 1)
                    ti.atomic_add(
                        self._pack[self.depth**2 + self.depth + j], w * residual[j] * residual[j]
                    )
                for p in range(m):
                    dr = residual[p + 1] - residual[p]
                    ti.atomic_add(self._pack[self.depth**2 + p], w * dr * residual[m])
                    for q in range(m):
                        ti.atomic_add(
                            self._pack[p * self.depth + q], w * dr * (residual[q + 1] - residual[q])
                        )

    @ti.func
    def _write_solved(self, m, oldest, lower: ti.template(), upper: ti.template(), cap):
        """The candidate of a solved window, and the squared norms of its owned entries."""
        for c in ti.static(range(self._n_channels)):
            for I in ti.grouped(self._candidate[c]):
                if self._report[None].state == _SOLVED:
                    idx = self._history_index(oldest, m, I)
                    base = self.dtype(self._d_hist[c][idx] + self.beta * self._r_hist[c][idx])
                    correction = ti.cast(0, self.dtype)
                    for p in range(self._report[None].depth):
                        age = self._report[None].depth - 1 - p
                        new = self._history_index(oldest, m - age, I)
                        old = self._history_index(oldest, m - age - 1, I)
                        dx = self._d_hist[c][new] - self._d_hist[c][old]
                        dr = self._r_hist[c][new] - self._r_hist[c][old]
                        correction += self._gamma[age] * (dx + self.beta * dr)
                    value = base - correction
                    clipped = value
                    if ti.static(len(lower) > 0):
                        limit = self.dtype(cap)
                        if ti.static(len(upper) > 0):
                            limit = upper[c][I]
                        clipped = ti.max(lower[c][I], ti.min(limit, value))
                    self._candidate[c][I] = clipped
                    if self._skips(c, I):
                        continue
                    if not finite_as(clipped, self.dtype):
                        ti.atomic_or(self._bad[None], 1)
                    ti.atomic_add(
                        self._report[None].correction_sq,
                        self._reduce_dtype(correction**2)
                        / self._reduce_dtype(self._channel_sizes[c]),
                    )
                    ti.atomic_add(
                        self._report[None].clipping_sq,
                        self._reduce_dtype((clipped - value) ** 2)
                        / self._reduce_dtype(self._channel_sizes[c]),
                    )

    @ti.func
    def _final_report(self):
        report = self._report[None]
        if self._bad[None] or not finite_as(report.correction_sq, ti.f64):
            report.state = _NONFINITE
        return report

    @ti.kernel
    def _device_candidate(
        self, m: int, oldest: int, lower: ti.template(), upper: ti.template(), cap: ti.f64
    ) -> _DeviceReport:
        self._window_products(m, oldest)
        _solve_device_window(self, m)
        self._write_solved(m, oldest, lower, upper, cap)
        return self._final_report()

    # The parts of _device_candidate, with a reduction over the ranks after each.

    @ti.kernel
    def _assemble_window(self, m: int, oldest: int):
        self._window_products(m, oldest)

    @ti.kernel
    def _solve_window(
        self, m: int, oldest: int, lower: ti.template(), upper: ti.template(), cap: ti.f64
    ):
        _solve_device_window(self, m)
        self._write_solved(m, oldest, lower, upper, cap)
        self._pack[0] = self._report[None].correction_sq
        self._pack[1] = self._report[None].clipping_sq

    @ti.kernel
    def _close_report(self) -> _DeviceReport:
        self._report[None].correction_sq = self._pack[0]
        self._report[None].clipping_sq = self._pack[1]
        return self._final_report()

    def _accumulate_correction(self, c, m, gamma):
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
            self._accumulate_correction(c, m, gamma)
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
                self._clip_field_arr(self._candidate[c], lower[c], upper_fields[c], self._red, c)
            else:
                self._clip_field(self._candidate[c], lower[c], upper_scalar, self._red, c)
            clip_sq += float(self._red[None]) / float(self._channel_sizes[c])
        correction_sq = 0.0
        for c, n_c in enumerate(self._channel_sizes):
            self._dot_field(self._scratch[c], self._scratch[c], self._red, c)
            correction_sq += float(self._red[None]) / float(n_c)
        if self._distributed:
            correction_sq, clip_sq = self.space.provider.sum_floats((correction_sq, clip_sq))
        return _root(correction_sq), _root(clip_sq)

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
    def _count_nonfinite(self, x: ti.template(), out: ti.template(), c: ti.template()):
        for I in ti.grouped(x):
            if self._skips(c, I):
                continue
            if not finite_as(x[I], self.dtype):
                ti.atomic_add(out[None], 1)

    @coefficient_kernel
    def _accum_dot_diff_diff(
        self,
        a_new: ti.template(),
        a_old: ti.template(),
        b_new: ti.template(),
        b_old: ti.template(),
        w: float,
        idx: int,
        c: ti.template(),
    ):
        for I in ti.grouped(a_new):
            if self._skips(c, I):
                continue
            ti.atomic_add(
                self._pack[idx],
                w * (a_new[I] - a_old[I]) * (b_new[I] - b_old[I]),
            )

    @coefficient_kernel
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
        c: ti.template(),
    ):
        for I in ti.grouped(a_new):
            if self._skips(c, I):
                continue
            ti.atomic_add(self._pack[idx], w * (a_new[I] - a_old[I]) * v[I])
            ti.atomic_add(self._pack[old_energy_idx], w * a_old[I] * a_old[I])
            if include_newest_energy:
                ti.atomic_add(self._pack[newest_energy_idx], w * v[I] * v[I])

    @coefficient_kernel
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

    @coefficient_kernel
    def _combine_picard(
        self,
        out: ti.template(),
        d: ti.template(),
        r: ti.template(),
        beta: float,
    ):
        for I in ti.grouped(out):
            out[I] = d[I] + beta * r[I]

    @coefficient_kernel
    def _axpy_field(self, y: ti.template(), a: float, x: ti.template()):
        for I in ti.grouped(y):
            y[I] += a * x[I]

    @ti.kernel
    def _clip_field(
        self,
        x: ti.template(),
        lower: ti.template(),
        upper: float,
        out: ti.template(),
        c: ti.template(),
    ):
        out[None] = 0.0
        for I in ti.grouped(x):
            old = x[I]
            new = ti.max(lower[I], ti.min(upper, old))
            x[I] = new
            if self._skips(c, I):
                continue
            ti.atomic_add(out[None], (new - old) * (new - old))

    @ti.kernel
    def _clip_field_arr(
        self,
        x: ti.template(),
        lower: ti.template(),
        upper: ti.template(),
        out: ti.template(),
        c: ti.template(),
    ):
        out[None] = 0.0
        for I in ti.grouped(x):
            old = x[I]
            new = ti.max(lower[I], ti.min(upper[I], old))
            x[I] = new
            if self._skips(c, I):
                continue
            ti.atomic_add(out[None], (new - old) * (new - old))

    @ti.kernel
    def _dot_field(self, a: ti.template(), b: ti.template(), out: ti.template(), c: ti.template()):
        out[None] = 0.0
        for I in ti.grouped(a):
            if self._skips(c, I):
                continue
            ti.atomic_add(out[None], a[I] * b[I])
