"""Safeguarded Anderson acceleration of ``F(x) = x + g(x)``, ``g = -omega P R(x)``.

Entry point: :class:`SafeguardedAndersonFixedPoint` for an unbounded tensor
unknown; ``P`` is one application of an approximate inverse. Per iteration the
first finite, admissible trial (Anderson if usable, then ``x_k + theta g_k``,
``theta = 1, 1/2, ...``) with ``||R|| <= ratio * max(last M accepted ||R||)``
is accepted; only the caller's fresh true-residual verdict is success.
"""

# No ``from __future__ import annotations``: Taichi kernels below.

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import taichi as ti

from ..utils.backend import resolve_reduce_dtype
from ..utils.snode_trees import finalize_tree
from .anderson import (
    AndersonProposal,
    check_anderson_window,
    default_anderson_rank_tol,
    solve_anderson_coefficients,
)

__all__ = [
    "FixedPointEvaluation",
    "FixedPointOps",
    "SafeguardedAndersonConfig",
    "SafeguardedAndersonFixedPoint",
    "SafeguardedAndersonResult",
    "TensorAndersonMixer",
]


@ti.data_oriented
class TensorAndersonMixer:
    """Unbounded Type-II Anderson on one ``mat_dim x mat_dim`` field, Frobenius weight ``W = 1/n``.

    Same host decision as :class:`~tisolvers.nonlinear.anderson.AndersonMixer`.
    Storage is slot-stacked and kernels take integer slots, so each compiles once
    (template-per-slot JIT dominated the solve, lesson L340).
    """

    def __init__(
        self,
        dims: tuple,
        mat_dim: int,
        *,
        dtype=ti.f64,
        depth: int = 5,
        beta: float = 1.0,
        rank_tol: float | None = None,
        regularizer: float = 0.0,
        reduce_rank_window: bool = True,
        name: str = "TensorAA",
    ):
        if int(depth) < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        if not (0.0 < float(beta) <= 1.0):
            raise ValueError(f"beta must satisfy 0 < beta <= 1, got {beta}")
        if float(regularizer) < 0.0:
            raise ValueError(f"regularizer must be >= 0, got {regularizer}")
        self.dims = tuple(int(v) for v in dims)
        self.nd = len(self.dims)
        self.mat_dim = int(mat_dim)
        self.dtype = dtype
        self.depth = int(depth)
        self.beta = float(beta)
        self.regularizer = float(regularizer)
        self.reduce_rank_window = bool(reduce_rank_window)
        self.rank_tol = (
            float(rank_tol) if rank_tol is not None else default_anderson_rank_tol(dtype)
        )
        n = 1
        for v in self.dims:
            n *= v
        self.n_voxels = n
        self.weight = 1.0 / float(n)
        self._n_slots = self.depth + 1
        self._reduce_dtype = resolve_reduce_dtype(dtype)
        self._x = ti.Matrix.field(
            self.mat_dim,
            self.mat_dim,
            dtype=dtype,
            shape=(self._n_slots, *self.dims),
            name=f"{name}_x",
        )
        self._r = ti.Matrix.field(
            self.mat_dim,
            self.mat_dim,
            dtype=dtype,
            shape=(self._n_slots, *self.dims),
            name=f"{name}_r",
        )
        pack_n = (self.depth + 1) ** 2
        self._pack = ti.field(dtype=self._reduce_dtype, shape=(pack_n,), name=f"{name}_pack")
        # chronological slot order (oldest .. newest)
        self._order = ti.field(dtype=ti.i32, shape=(self._n_slots,), name=f"{name}_order")
        self._gamma = ti.field(dtype=ti.f64, shape=(self.depth,), name=f"{name}_gamma")
        self._bad = ti.field(dtype=ti.i32, shape=(), name=f"{name}_bad")
        self._count = 0
        self._oldest = 0

    def observe(self, x_mat, fx_mat) -> None:
        """Record the pair ``(x_k, F(x_k))``; ``r_k = F(x_k) - x_k``."""
        slot = self._slot(self._count) if self._count < self._n_slots else self._oldest
        self._store(x_mat, fx_mat, slot)
        if self._count < self._n_slots:
            self._count += 1
        else:
            self._oldest = (self._oldest + 1) % self._n_slots

    def propose_into(self, out_mat) -> AndersonProposal:
        """Unbounded Type-II proposal; written into ``out_mat`` only if usable."""
        if self._count < 2:
            return _unusable_proposal("empty_window", self.regularizer)
        m_start = min(self.depth, self._count - 1)
        self._upload_order()
        self._bad[None] = 0
        self._count_nonfinite(self._count)
        if int(self._bad[None]) > 0:
            return _unusable_proposal("nonfinite", self.regularizer, depth_used=m_start)
        depths = [m_start]
        if self.reduce_rank_window and m_start > 1:
            depths = list(range(m_start, 0, -1))
        m, check = m_start, None
        for m in depths:
            self._assemble(self._count, m, self.weight)
            buf = np.array(self._pack.to_numpy(), dtype=np.float64, copy=True)
            check = check_anderson_window(buf, m, self.depth, self.dtype, self.rank_tol)
            if check["ok"] or check["reason"] != "rank_deficient":
                break
        if not check["ok"]:
            return _unusable_proposal(
                check["reason"], self.regularizer, depth_used=m, rank=check["rank"]
            )
        gamma = solve_anderson_coefficients(check, m, self.regularizer)
        if gamma is None:
            return _unusable_proposal(
                "nonfinite", self.regularizer, depth_used=m, rank=check["rank"]
            )
        g = np.zeros(self.depth, dtype=np.float64)
        g[:m] = gamma
        self._gamma.from_numpy(g)
        self._bad[None] = 0
        self._write(out_mat, self._count, m, self.beta)
        if int(self._bad[None]) > 0:
            return _unusable_proposal(
                "nonfinite", self.regularizer, depth_used=m, rank=check["rank"]
            )
        lam_max, lam_min = check["lam_max"], check["lam_min"]
        return AndersonProposal(
            usable=True,
            reason="",
            rank=int(check["rank"]),
            conditioning=float(lam_max / lam_min) if lam_min > 0.0 else float("nan"),
            regularization=self.regularizer,
            coefficient_norm=float(np.linalg.norm(gamma)),
            projection_magnitude=float("nan"),
            depth_used=int(m),
            clipping_change_norm=0.0,
        )

    def accept(self) -> None:
        """Nothing to close: the next :meth:`observe` records the retained state."""

    def reset(self) -> None:
        self._count = 0
        self._oldest = 0

    @property
    def history_count(self) -> int:
        return int(self._count)

    def memory_bytes(self) -> int:
        item = 4 if self.dtype == ti.f32 else 8
        return int(2 * self._n_slots * self.mat_dim**2 * self.n_voxels * item)

    def _slot(self, chron: int) -> int:
        return (self._oldest + chron) % self._n_slots

    def _upload_order(self) -> None:
        order = np.zeros(self._n_slots, dtype=np.int32)
        for c in range(self._count):
            order[c] = self._slot(c)
        self._order.from_numpy(order)

    @ti.func
    def _at(self, f: ti.template(), s, I):
        return f[ti.Vector([s] + [I[d] for d in ti.static(range(self.nd))])]

    @ti.func
    def _frob(self, a, b):
        acc = ti.cast(0.0, self._reduce_dtype)
        for i, j in ti.static(ti.ndrange(self.mat_dim, self.mat_dim)):
            acc += ti.cast(a[i, j] * b[i, j], self._reduce_dtype)
        return acc

    @ti.kernel
    def _store(self, x: ti.template(), fx: ti.template(), slot: ti.i32):
        for I in ti.grouped(x):
            idx = ti.Vector([slot] + [I[d] for d in ti.static(range(self.nd))])
            self._x[idx] = x[I]
            self._r[idx] = fx[I] - x[I]

    @ti.kernel
    def _count_nonfinite(self, count: ti.i32):
        for S in ti.grouped(self._x):
            c = S[0]
            live = 0
            for k in range(count):
                if self._order[k] == c:
                    live = 1
            if live == 1:
                for i, j in ti.static(ti.ndrange(self.mat_dim, self.mat_dim)):
                    a = self._x[S][i, j]
                    b = self._r[S][i, j]
                    if ti.math.isnan(a) or ti.math.isinf(a) or ti.math.isnan(b) or ti.math.isinf(b):
                        ti.atomic_add(self._bad[None], 1)

    @ti.kernel
    def _assemble(self, count: ti.i32, m: ti.i32, w: ti.f64):
        """Gram, RHS and energies in :class:`AndersonMixer`'s packed layout."""
        lda = ti.static(self.depth)
        for k in self._pack:
            self._pack[k] = 0.0
        for I in ti.grouped(ti.ndrange(*self.dims)):
            newest = self._order[count - 1]
            r_k = self._at(self._r, newest, I)
            for p in range(m):
                old_p = self._order[count - m + p - 1]
                new_p = self._order[count - m + p]
                dr_p = self._at(self._r, new_p, I) - self._at(self._r, old_p, I)
                ti.atomic_add(self._pack[lda * lda + p], w * self._frob(dr_p, r_k))
                r_old = self._at(self._r, old_p, I)
                ti.atomic_add(self._pack[lda * lda + lda + p], w * self._frob(r_old, r_old))
                for q in range(m):
                    old_q = self._order[count - m + q - 1]
                    new_q = self._order[count - m + q]
                    dr_q = self._at(self._r, new_q, I) - self._at(self._r, old_q, I)
                    ti.atomic_add(self._pack[p * lda + q], w * self._frob(dr_p, dr_q))
            ti.atomic_add(self._pack[lda * lda + lda + m], w * self._frob(r_k, r_k))

    @ti.kernel
    def _write(self, out: ti.template(), count: ti.i32, m: ti.i32, beta: ti.f64):
        for I in ti.grouped(out):
            newest = self._order[count - 1]
            cand = self._at(self._x, newest, I) + beta * self._at(self._r, newest, I)
            for p in range(m):
                old_p = self._order[count - m + p - 1]
                new_p = self._order[count - m + p]
                dx = self._at(self._x, new_p, I) - self._at(self._x, old_p, I)
                dr = self._at(self._r, new_p, I) - self._at(self._r, old_p, I)
                cand -= self._gamma[p] * (dx + beta * dr)
            for i, j in ti.static(ti.ndrange(self.mat_dim, self.mat_dim)):
                if ti.math.isnan(cand[i, j]) or ti.math.isinf(cand[i, j]):
                    ti.atomic_add(self._bad[None], 1)
            out[I] = cand


def _unusable_proposal(reason, regularizer, *, depth_used=0, rank=0) -> AndersonProposal:
    return AndersonProposal(
        usable=False,
        reason=str(reason),
        rank=int(rank),
        conditioning=float("nan"),
        regularization=float(regularizer),
        coefficient_norm=float("nan"),
        projection_magnitude=float("nan"),
        depth_used=int(depth_used),
    )


@dataclass(frozen=True)
class FixedPointEvaluation:
    """The caller's fresh verdict on ``ops.x``: true residual norm, own convergence test, admissibility."""

    residual_norm: float
    converged: bool
    admissible: bool
    details: dict = field(default_factory=dict)


class FixedPointOps(Protocol):
    """Physics hooks: ``evaluate()`` at the current ``x``; ``increment(out, omega)`` writes ``-omega P R(x)``."""

    x: Any

    def evaluate(self) -> FixedPointEvaluation: ...

    def increment(self, out, omega: float) -> None: ...


@dataclass(frozen=True)
class SafeguardedAndersonConfig:
    depth: int = 5
    omega: float = 1.0
    beta: float = 1.0
    max_iterations: int = 200
    max_evaluations: int = 600
    max_damping_reductions: int = 6
    safeguard_ratio: float = 1.0
    safeguard_window: int = 5
    rank_tol: float | None = None
    regularizer: float = 0.0
    reduce_rank_window: bool = True

    def __post_init__(self):
        if int(self.depth) < 1:
            raise ValueError(f"depth must be >= 1; got {self.depth}")
        if not (math.isfinite(self.omega) and self.omega > 0.0):
            raise ValueError(f"omega must be finite and > 0; got {self.omega}")
        if not (0.0 < float(self.beta) <= 1.0):
            raise ValueError(f"beta must satisfy 0 < beta <= 1; got {self.beta}")
        if int(self.max_iterations) < 1 or int(self.max_evaluations) < 3:
            raise ValueError(
                "max_iterations must be >= 1 and max_evaluations >= 3 (initial, one "
                "trial, and the restore a failure exit reserves)"
            )
        if int(self.max_damping_reductions) < 0:
            raise ValueError("max_damping_reductions must be >= 0")
        if not (math.isfinite(self.safeguard_ratio) and self.safeguard_ratio > 0.0):
            raise ValueError("safeguard_ratio must be finite and > 0")
        if int(self.safeguard_window) < 1:
            raise ValueError("safeguard_window must be >= 1")

    def as_dict(self) -> dict:
        return {
            "depth": int(self.depth),
            "omega": float(self.omega),
            "beta": float(self.beta),
            "max_iterations": int(self.max_iterations),
            "max_evaluations": int(self.max_evaluations),
            "max_damping_reductions": int(self.max_damping_reductions),
            "safeguard_ratio": float(self.safeguard_ratio),
            "safeguard_window": int(self.safeguard_window),
            "rank_tol": None if self.rank_tol is None else float(self.rank_tol),
            "regularizer": float(self.regularizer),
            "reduce_rank_window": bool(self.reduce_rank_window),
            "safeguard": (
                "accept the first finite, locally valid trial whose fresh TRUE residual "
                "satisfies ||R|| <= safeguard_ratio * max(last safeguard_window accepted "
                "||R||); order: Anderson (if usable), then x_k + theta g_k with "
                "theta = 1, 1/2, ..., 2^-max_damping_reductions"
            ),
        }


@dataclass
class SafeguardedAndersonResult:
    converged: bool
    status: str
    iterations: int = 0
    evaluations: int = 0
    reference_actions: int = 0
    anderson_proposals: int = 0
    anderson_accepted: int = 0
    anderson_rejected: int = 0
    anderson_unusable: dict = field(default_factory=dict)
    base_accepted: int = 0
    damped_accepted: int = 0
    damped_evaluations: int = 0
    rejected_trials: int = 0
    window_restarts: int = 0
    map_changes: int = 0
    restore_evaluations: int = 0
    residual_history: list = field(default_factory=list)
    final: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "converged": bool(self.converged),
            "status": self.status,
            "iterations": int(self.iterations),
            "evaluations": int(self.evaluations),
            "reference_actions": int(self.reference_actions),
            "anderson_proposals": int(self.anderson_proposals),
            "anderson_accepted": int(self.anderson_accepted),
            "anderson_rejected": int(self.anderson_rejected),
            "anderson_unusable": dict(self.anderson_unusable),
            "base_accepted": int(self.base_accepted),
            "damped_accepted": int(self.damped_accepted),
            "damped_evaluations": int(self.damped_evaluations),
            "rejected_trials": int(self.rejected_trials),
            "window_restarts": int(self.window_restarts),
            "map_changes": int(self.map_changes),
            "restore_evaluations": int(self.restore_evaluations),
            "residual_history": [float(v) for v in self.residual_history],
            "final": dict(self.final),
        }


@ti.data_oriented
class SafeguardedAndersonFixedPoint:
    """Safeguarded Type-II Anderson on ``F(x) = x - omega P R(x)`` (module docstring)."""

    def __init__(
        self,
        dims: tuple,
        mat_dim: int,
        *,
        dtype=ti.f64,
        config: SafeguardedAndersonConfig | None = None,
        name: str = "SAA",
    ):
        self.config = config or SafeguardedAndersonConfig()
        self.dims = tuple(int(v) for v in dims)
        self.mat_dim = int(mat_dim)
        self.dtype = dtype
        self.mixer = TensorAndersonMixer(
            self.dims,
            self.mat_dim,
            dtype=dtype,
            depth=self.config.depth,
            beta=self.config.beta,
            rank_tol=self.config.rank_tol,
            regularizer=self.config.regularizer,
            reduce_rank_window=self.config.reduce_rank_window,
            name=f"{name}_mix",
        )
        builder = ti.FieldsBuilder()
        self.x_k = ti.Matrix.field(self.mat_dim, self.mat_dim, dtype=dtype, name=f"{name}_xk")
        self.g_k = ti.Matrix.field(self.mat_dim, self.mat_dim, dtype=dtype, name=f"{name}_gk")
        self.f_k = ti.Matrix.field(self.mat_dim, self.mat_dim, dtype=dtype, name=f"{name}_fk")
        builder.dense(ti.axes(*range(len(self.dims))), self.dims).place(
            self.x_k, self.g_k, self.f_k
        )
        self._snode = finalize_tree(builder)
        self._map_changed = False
        #: optional per-trial hook ``(kind, theta, evaluation, accepted) -> None``
        self.trial_hook: Callable | None = None

    def notify_map_changed(self) -> None:
        """The map (``P`` or ``omega``) changed: samples from before are another map's."""
        self._map_changed = True

    def memory_bytes(self) -> int:
        item = 4 if self.dtype == ti.f32 else 8
        n = 1
        for d in self.dims:
            n *= d
        return int(self.mixer.memory_bytes() + 3 * self.mat_dim**2 * n * item)

    def solve(self, ops: FixedPointOps) -> SafeguardedAndersonResult:
        cfg = self.config
        omega = float(cfg.omega)
        out = SafeguardedAndersonResult(converged=False, status="running")
        self.mixer.reset()
        self._map_changed = False
        x = ops.x

        ev = ops.evaluate()
        out.evaluations += 1
        out.residual_history.append(float(ev.residual_norm))
        if not ev.admissible or not math.isfinite(ev.residual_norm):
            out.status = "initial_state_invalid"
            out.final = self._final(ev)
            return out
        if ev.converged:
            out.converged = True
            out.status = "converged_initial"
            out.final = self._final(ev)
            return out

        self._copy(self.x_k, x)
        ops.increment(self.g_k, omega)
        out.reference_actions += 1
        accepted_norms = [float(ev.residual_norm)]

        for _k in range(int(cfg.max_iterations)):
            if self._map_changed:
                self.mixer.reset()
                out.map_changes += 1
                self._map_changed = False
            self._add(self.f_k, self.x_k, self.g_k, 1.0)
            self.mixer.observe(self.x_k, self.f_k)
            out.iterations += 1
            reference = cfg.safeguard_ratio * max(accepted_norms[-int(cfg.safeguard_window) :])

            trials: list[tuple[str, float]] = []
            proposal = self.mixer.propose_into(x)
            if proposal.usable:
                out.anderson_proposals += 1
                trials.append(("anderson", float("nan")))
            else:
                out.anderson_unusable[proposal.reason] = (
                    out.anderson_unusable.get(proposal.reason, 0) + 1
                )
            theta = 1.0
            for r in range(int(cfg.max_damping_reductions) + 1):
                trials.append(("base" if r == 0 else "damped", theta))
                theta *= 0.5

            accepted = None
            for kind, theta in trials:
                # One evaluation is reserved for the restore on a failure exit.
                if out.evaluations >= int(cfg.max_evaluations) - 1:
                    out.status = "evaluation_budget_exhausted"
                    self._restore(ops, out)
                    out.final = self._final(ev)
                    return out
                if kind != "anderson":
                    self._add(x, self.x_k, self.g_k, theta)
                trial = ops.evaluate()
                out.evaluations += 1
                if kind == "damped":
                    out.damped_evaluations += 1
                ok = bool(
                    trial.admissible
                    and math.isfinite(trial.residual_norm)
                    and trial.residual_norm <= reference
                )
                if self.trial_hook is not None:
                    self.trial_hook(kind, theta, trial, ok)
                if ok:
                    accepted = (kind, trial)
                    break
                out.rejected_trials += 1
                if kind == "anderson":
                    # A failed extrapolation restarts the window; the candidate was never observed.
                    out.anderson_rejected += 1
                    out.window_restarts += 1
                    self.mixer.reset()
            if accepted is None:
                out.status = "damping_exhausted"
                self._restore(ops, out)
                out.final = self._final(ev)
                return out

            kind, ev = accepted
            if kind == "anderson":
                out.anderson_accepted += 1
                self.mixer.accept()
            elif kind == "base":
                out.base_accepted += 1
            else:
                out.damped_accepted += 1
            self._copy(self.x_k, x)
            accepted_norms.append(float(ev.residual_norm))
            out.residual_history.append(float(ev.residual_norm))
            if ev.converged:
                out.converged = True
                out.status = "converged"
                out.final = self._final(ev)
                return out
            ops.increment(self.g_k, omega)
            out.reference_actions += 1

        out.status = "iteration_budget_exhausted"
        out.final = self._final(ev)
        return out

    def _restore(self, ops, out) -> None:
        """Put the last ACCEPTED iterate back and refresh the caller's caches there."""
        self._copy(ops.x, self.x_k)
        ops.evaluate()
        out.restore_evaluations += 1
        out.evaluations += 1

    @staticmethod
    def _final(ev: FixedPointEvaluation) -> dict:
        return {
            "residual_norm": float(ev.residual_norm),
            "converged": bool(ev.converged),
            "admissible": bool(ev.admissible),
            **dict(ev.details),
        }

    @ti.kernel
    def _copy(self, dst: ti.template(), src: ti.template()):
        for I in ti.grouped(dst):
            dst[I] = src[I]

    @ti.kernel
    def _add(self, out: ti.template(), a: ti.template(), b: ti.template(), theta: float):
        for I in ti.grouped(out):
            out[I] = a[I] + theta * b[I]
