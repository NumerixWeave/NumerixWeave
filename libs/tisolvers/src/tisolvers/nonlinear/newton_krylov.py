"""Jacobian-free Newton-Krylov for ``F(x) = 0`` on Taichi fields.

Entry point: :class:`NewtonKrylov` (GMRES/fused GMRES/FGMRES/BiCGSTAB/CG/MINRES inner solves,
Eisenstat-Walker forcing, Armijo backtracking, restart escalation). Rebuild
cadences: ``'per_newton'``, ``'per_step'`` (first iteration of a step) or
``'every_N_iters:<N>'``; the preconditioner's must be no finer than the tangent's.

On a :class:`~tisolvers.utils.collective.CollectiveSpace` (``space=``) every norm, the
finite-difference step and the residual round-off scale are global over owned entries, the
inner solver is built on the same space, and every decision (forcing term, line-search
accept or backtrack, invalid residual, inner failure and retry, restart escalation, floor,
convergence) reads values that are the same on every rank. On more than one rank only the
envelope of :attr:`NewtonKrylov.SEVERAL_RANKS_ENVELOPE` is qualified; everything else is
refused by name at the first agreement, on every rank.
"""

import math
import numbers
import operator
import zlib
from collections.abc import Callable
from typing import Any, Literal

import taichi as ti

from ..linear import LinearSolverBase, NonfiniteOperator, PreconditionerBase
from ..linear.base import IdentityPreconditioner, exchanges_ghosts, has_pointwise_apply
from ..utils.collective import (
    CollectiveSpace,
    DistributedReductionsUnsupported,
    _dtype_kind,
    _is_scalar_field,
    _is_taichi_field,
    refuse_distributed_inner_solver,
    require_operand,
)
from ..utils.layout import Layout, float_dtype
from ..utils.partials import InvalidResidual
from ._direct_inner import check_direct_inner, refuse_direct_preconditioner
from ._line_search import armijo_accepts, next_step_length, nonmonotone_reference
from .base import NonlinearBase, NonlinLayout

FREQ_PER_NEWTON: str = "per_newton"

FREQ_PER_STEP: str = "per_step"

FREQ_EVERY_N: str = "every_N_iters"

# per_step is treated as period +inf when comparing coarseness.
_PERIOD_INF: float = float("inf")

#: Values of ``method`` that select the inner Krylov solver NewtonKrylov builds itself.
KRYLOV_METHODS: tuple[str, ...] = ("gmres", "gmres_fused", "fgmres", "bicgstab", "cg", "minres")

# Inner-solver ``info`` codes that mean breakdown: 2 (CG/PCG, BiCGSTAB, GMRES variants),
# 3 / 4 (MINRES: gamma or beta collapse) and -2 (MINRES: r.M^-1 r <= 0 at the start).
_INNER_BREAKDOWN_INFO = frozenset({2, 3, 4, -2})

# A step shorter than this times max(1, ||x||) is below the resolution of x (about 45 f64
# ulps of ||x||): most entries of x do not change. It marks a null Newton direction and is
# the shortest step the line search will try.
_STEP_RESOLUTION_RTOL = 1e-14

# A Newton iteration whose inner solve converged but that leaves ``||F_new|| >= 0.5 ||F_old||``
# made no progress: near a root an inexact Newton step contracts by about its forcing term.
_FLOOR_PROGRESS_RATIO = 0.5

#: Default ``C`` of the residual round-off floor ``C * eps * S`` (see ``set_residual_scale``).
DEFAULT_RESIDUAL_FLOOR_FACTOR = 64.0


def _crc(text) -> int:
    """CRC-32 of ``str(text)``; total: a string that UTF-8 cannot encode (a lone
    surrogate) is escaped, and an object whose ``str`` raises counts as its type."""
    try:
        string = str(text)
    except Exception:
        string = f"<{type(text).__qualname__}>"
    return zlib.crc32(string.encode("utf-8", "backslashreplace"))


def _safe_repr(value) -> str:
    """``repr(value)`` for a message, or the type's name where ``repr`` raises."""
    try:
        return repr(value)
    except Exception:
        return f"<{type(value).__qualname__}>"


def _as_index(value) -> int | None:
    """``operator.index(value)`` (an integer, NumPy's included), or None."""
    try:
        return operator.index(value)
    except Exception:
        return None


def _truth(value) -> bool | None:
    """``bool(value)``, or None where it raises (a NumPy array of several entries)."""
    try:
        return bool(value)
    except Exception:
        return None


def _one_of(value, choices: tuple[str, ...]) -> bool:
    """Whether ``value`` is one of the strings ``choices`` (total, unlike ``in``)."""
    return isinstance(value, str) and value in choices


def _not_qualified(owner: str, what: str) -> ValueError:
    """The by-name refusal of an option outside the several-rank envelope."""
    return ValueError(f"{owner}: {what} is not qualified on several ranks")


def _number(value) -> float:
    """``float(value)``, or NaN where it is not a number (a signature entry never raises)."""
    try:
        return float(value)
    except Exception:
        return math.nan


def _stall_ratio_problem(ratio) -> str | None:
    if ratio is None:
        return None
    value = _number(ratio)
    if math.isfinite(value) and value >= 0.0:
        return None
    return f"krylov_stall_ratio={_safe_repr(ratio)} (must be finite and non-negative, or None)"


def _floor_factor_problem(factor) -> str | None:
    value = _number(factor)
    if math.isfinite(value) and value > 0.0:
        return None
    return f"residual_floor_factor={_safe_repr(factor)} (must be finite and positive)"


def _restart_problem(restart, restart_max) -> str | None:
    """Why ``2 <= restart <= restart_max <= 100`` (integers) fails, or None."""
    low, high = _as_index(restart), _as_index(restart_max)
    if low is not None and high is not None and 2 <= low <= high <= 100:
        return None
    return (
        f"krylov_restart={_safe_repr(restart)}, krylov_restart_max={_safe_repr(restart_max)} "
        "(must be integers with 2 <= krylov_restart <= krylov_restart_max <= 100)"
    )


#: The values ``ls_interp`` and ``eta_choice`` select a behaviour for; anything else falls
#: back (to halving, to Eisenstat-Walker) in a serial solve and is refused on several ranks.
LS_INTERP_CHOICES: tuple[str, ...] = ("halving", "quadratic")
ETA_CHOICES: tuple[str, ...] = ("constant", "eisenstat_walker")

_REDUCTION_MODES: tuple[str, ...] = ("pairwise", "kahan")


def _usable_layout(layout) -> bool:
    """Whether fields can be allocated for ``layout`` (any match with the space aside)."""
    try:
        dims = tuple(operator.index(d) for d in layout.dims)
        return (
            isinstance(layout, Layout)
            and layout.kind in ("scalar", "vector", "matrix")
            and 1 <= len(dims) <= 3
            and operator.index(layout.ndim) == len(dims)
            and all(d >= 1 for d in dims)
            and operator.index(layout.vec_dim) >= 1
            and operator.index(layout.mat_dim) >= 1
        )
    except Exception:
        return False


def _layout_of_space(space: CollectiveSpace) -> Layout:
    """The layout of ``space``'s operands, or one entry if the space has none usable."""
    try:
        dims = tuple(operator.index(d) for d in space._layout_dims)
        layout = Layout(
            ndim=len(dims),
            dims=dims,
            kind=space._kind,
            vec_dim=operator.index(space._vdim or 1),
            mat_dim=operator.index(space._mdim or 1),
        )
        if _usable_layout(layout):
            return layout
    except Exception:
        pass
    return Layout(ndim=1, dims=(1,), kind="scalar")


def _usable_structure(space, layout, dtype, reduction_mode, name, problems: list):
    """On more than one rank: ``(layout, dtype, reduction_mode, name)`` the fields can be
    allocated with. A value that cannot be used is named in ``problems`` (refused by the
    admission of every solve) and replaced by the space's layout or dtype, ``"kahan"`` or
    ``"NewtonKrylov"``, so this rank still reaches the agreement."""
    if not _usable_layout(layout):
        problems.append(f"layout={_safe_repr(layout)} (not a usable Layout)")
        layout = _layout_of_space(space)
    try:
        float_dtype(dtype)
    except Exception:
        problems.append(f"dtype={_safe_repr(dtype)} (not a Taichi float type)")
        dtype = getattr(space, "dtype", ti.f64)
    if not _one_of(reduction_mode, _REDUCTION_MODES):
        problems.append(f"reduction_mode={_safe_repr(reduction_mode)} (pairwise or kahan)")
        reduction_mode = "kahan"
    try:
        usable_name = isinstance(name, str) and bool(name.encode("utf-8"))
    except Exception:
        usable_name = False
    if not usable_name:
        problems.append(f"name={_safe_repr(name)} (a non-empty encodable string)")
        name = "NewtonKrylov"
    return layout, dtype, reduction_mode, name


def _inner_off_space(owner: str, inner: Any, space: CollectiveSpace) -> Exception | None:
    """On a one-rank space, the refusal of an injected inner solver that does not reduce
    over ``space``, or None (on several ranks injection is refused by name).

    The inner solver must be built on the same ``CollectiveSpace`` instance, so it counts
    the same owned entries through the same provider. The one exception is a space that
    owns every stored entry: an inner solver without a space then reduces over the same
    entries (and must not span more ranks itself).
    """
    inner_space = getattr(inner, "space", None)
    if inner_space is space:
        return None
    if inner_space is None and not space.excludes_entries:
        refuse_distributed_inner_solver(owner, inner)
        return None
    return DistributedReductionsUnsupported(
        f"{owner}: its injected inner solver {type(inner).__name__} is not built on the "
        "same CollectiveSpace instance (same space)"
    )


_GMRES_WORK_COUNT_KEYS = (
    "arnoldi_operator_applications",
    "true_residual_verification_applications",
    "estimated_pass_true_fail_events",
    "residual_replacement_restarts",
    "singular_pivot_rejections",
)


def _empty_gmres_work() -> dict[str, int | float | None]:
    """Zeroed Newton-level linear work ledger (inner-solver counts plus restart escalations)."""
    work: dict[str, int | float | None] = dict.fromkeys(_GMRES_WORK_COUNT_KEYS, 0)
    work.update(
        final_true_residual=float("nan"),
        acceptance_threshold=float("nan"),
        restart_escalations=0,
        effective_restart=None,
    )
    return work


def _accumulate_gmres_work(target: dict, source: dict | None) -> None:
    if not source:
        return
    for key in _GMRES_WORK_COUNT_KEYS:
        target[key] += int(source.get(key, 0))
    target["final_true_residual"] = float(source.get("final_true_residual", float("nan")))
    target["acceptance_threshold"] = float(source.get("acceptance_threshold", float("nan")))
    # Escalation fields exist only in NewtonKrylov's own ledgers.
    target["restart_escalations"] = int(target.get("restart_escalations", 0) or 0) + int(
        source.get("restart_escalations", 0) or 0
    )
    if source.get("effective_restart") is not None:
        target["effective_restart"] = int(source["effective_restart"])
    else:
        target.setdefault("effective_restart", None)


def _parse_freq(spec: str) -> tuple[str, float]:
    """``(kind, period)`` from a freq spec: ``per_newton`` -> 1, ``per_step`` -> inf, ``every_N_iters:N`` -> N.

    ``every_N_iters:1`` normalises to ``per_newton``. Raises ``ValueError`` on
    anything else or ``N <= 0``.
    """
    if spec is None:
        raise ValueError(
            "freq spec must be a string, got None. "
            "Valid values: 'per_newton', 'per_step', 'every_N_iters:<N>'"
        )
    if not isinstance(spec, str):
        raise ValueError(
            f"freq spec must be a string, got {type(spec).__name__!r}. "
            "Valid values: 'per_newton', 'per_step', 'every_N_iters:<N>'"
        )
    spec = spec.strip()
    if not spec:
        raise ValueError(
            "freq spec must not be empty. "
            "Valid values: 'per_newton', 'per_step', 'every_N_iters:<N>'"
        )

    if spec == FREQ_PER_NEWTON:
        return (FREQ_PER_NEWTON, 1.0)

    if spec == FREQ_PER_STEP:
        return (FREQ_PER_STEP, _PERIOD_INF)

    if spec.startswith("every_N_iters:"):
        raw_n = spec[len("every_N_iters:") :]
        try:
            n = int(raw_n)
        except ValueError as exc:
            raise ValueError(
                f"freq spec 'every_N_iters:<N>' requires an integer N, "
                f"got {raw_n!r} in spec {spec!r}"
            ) from exc
        if n <= 0:
            raise ValueError(
                f"freq spec 'every_N_iters:<N>' requires N > 0, got N={n} in spec {spec!r}"
            )
        # N=1 is per_newton; canonicalise to one representation.
        if n == 1:
            return (FREQ_PER_NEWTON, 1.0)
        return (FREQ_EVERY_N, float(n))

    raise ValueError(
        f"Unknown freq spec {spec!r}. Valid values: 'per_newton', 'per_step', 'every_N_iters:<N>'"
    )


def _validate_freq_coarseness(
    tangent_spec: str,
    precond_spec: str,
) -> None:
    """Raise ``ValueError`` if the preconditioner period is shorter than the tangent's."""
    _, tangent_period = _parse_freq(tangent_spec)
    _, precond_period = _parse_freq(precond_spec)

    if precond_period < tangent_period:
        raise ValueError(
            f"Preconditioner freq {precond_spec!r} (period={precond_period}) "
            f"is finer than tangent freq {tangent_spec!r} (period={tangent_period}). "
            "The preconditioner must be rebuilt at equal or coarser cadence than the "
            "tangent. Valid fix: use a coarser precond freq (larger period) or set "
            "preconditioner_update_freq=None to mirror the tangent freq."
        )


#: Legacy absolute forward-difference step for f64 (close to sqrt(eps_f64) = 1.49e-8);
#: kept so f64 results stay bitwise-identical.
_F64_FINITE_DIFF_EPSILON = 1e-8


def _active_default_fp():
    """``default_fp`` of the active Taichi runtime (``ti.f64`` before ``ti.init``)."""
    try:
        return ti.lang.impl.current_cfg().default_fp
    except Exception:
        return ti.f64


def machine_epsilon(dtype) -> float:
    """Unit roundoff spacing ``eps`` of ``dtype`` (f64: 2**-52, f32: 2**-23, otherwise f16)."""
    if dtype == ti.f64:
        return 2.0**-52
    return 2.0**-23 if dtype == ti.f32 else 2.0**-10


def default_finite_diff_epsilon(dtype, n_dofs: int) -> float:
    """Default absolute FD step norm ``||x_+ - x||`` of the JVP for ``dtype``.

    f64 keeps the legacy ``1e-8``. Other dtypes use ``sqrt(eps(dtype)) * sqrt(n_dofs)``:
    the RMS per-entry perturbation is ``sqrt(eps)`` (about 3.5e-4 for f32), the textbook
    step for O(1) unknowns. An f64-sized 1e-8 step is below the f32 resolution of
    ``x ~ 1``, so the f32 JVP would be identically zero.
    """
    if dtype == ti.f64:
        return _F64_FINITE_DIFF_EPSILON
    eps_mach = 2.0**-23 if dtype == ti.f32 else 2.0**-10  # f32, else f16
    return math.sqrt(eps_mach) * math.sqrt(max(int(n_dofs), 1))


@ti.data_oriented
class NewtonKrylov(NonlinearBase):
    """Inexact Newton for ``F(x) = 0``: each step solves ``J(x_k) delta = -F(x_k)`` matrix-free.

    Distributed use: with ``space=`` (a ``CollectiveSpace`` over the rank-local storage of
    ``x`` and ``F``) every norm counts owned entries and is reduced over the ranks, so
    ``||F||``, ``||delta||``, ``||x||`` and each line-search trial norm are the same on
    every rank, and so are the forcing term, every accept or backtrack, restart escalation,
    retry, floor and stopping decision. The inner solver is built on the same space. The
    finite-difference product reduces the owned ``v.v`` over the ranks before it forms its
    step, also when ``v`` is zero on this rank, so every rank perturbs by the same step.
    Residual failure flags are reduced with the norm they guard (the space needs that many
    ``flags`` slots), so an invalid residual on one rank is seen by all. Each
    :meth:`solve` starts with one agreement collective over the options that set the
    number or order of collectives (:attr:`NEWTON_SIGNATURE`) and each rank's admission
    error.

    On more than one rank only this envelope is qualified (:attr:`SEVERAL_RANKS_ENVELOPE`):
    :meth:`solve`, and :meth:`solve_linearized` with a user product; an inner solver built
    by ``method`` (any of :data:`KRYLOV_METHODS`); the built-in finite-difference product or
    a user unmasked Jacobian-vector product; f64
    dtype, ``default_fp`` and reduction dtype; the line search on or off with either
    ``ls_interp``, ``ls_nonmonotone_M=1`` and ``armijo_c1_adapt=False``; both
    ``eta_choice`` values with restart escalation and retry; failure flags (which raise, or
    refuse a line-search trial) with a user product only; a number-valued residual scale; a tangent assembler; a
    preconditioner whose class declares ``POINTWISE_APPLY``, or ``COLLECTIVE_APPLY`` with
    ``EXCHANGES_GHOSTS`` (none with ``"minres"``), with
    its data completed on owned entries by its own ``assemble``, which every rank calls at
    the same point and which must not raise on one rank alone. Everything else (a direct
    :meth:`step`, an inner solver other than the one built by ``method`` (injected, or
    assigned to ``linear_solver`` later), any other preconditioner, one set on the inner
    solver only, flags with the finite-difference product, ``masked_apply``,
    ``direction_observer``, a nonmonotone window, adaptive ``c1``, an f32 dtype,
    ``default_fp`` or reduction dtype) is refused by name, and a missing residual, an
    uncallable callback or an invalid or unknown option value is refused as invalid: each
    rank keeps the refusal as its admission error and the agreement raises
    ``CollectiveFailure`` on every rank. Each :meth:`solve` builds that admission first,
    before ``finalize()``, the restart reset or any residual evaluation, from the state the
    solve will use (see :meth:`_several_rank_admission`). A one-rank space is not narrowed.

    Residual contract: the residual callback must be a function of ``x`` and of state the
    application committed (for example the material state of the last converged load
    step): every call, perturbed and trial evaluations included, computes ``F(x)`` from
    those alone, so an evaluation leaves nothing a later one reads. A callback that
    changes application state restores it, or sets it again at the start of every call.
    A finite-difference product evaluates the perturbed point only and restores ``x`` and
    ``F``, not the application: what the callback leaves then belongs to the perturbed
    point, so a preconditioner, observer or caller must not read it as the state at
    ``x``. A user product may read what the last evaluation left, such as a cached
    tangent, only with ``reevaluate_before_retry``. On a space the residual must refresh
    the ghost entries of ``x`` it reads on every call, perturbed evaluations included,
    and write ``F`` on owned entries; whatever it leaves elsewhere is never reduced.

    Read-only workspace. ``step`` keeps the inner right-hand side ``-F(x)`` in ``tmp`` and
    restores ``F`` from it after a rejected line search. An injected inner solver must not
    write its right-hand side ``b``, and ``direction_observer(solver, info)``, which runs
    after each inner solve with the whole solver, must not write any of the solver's
    fields (``tmp``, ``delta``, ``x``, ``F`` and the work fields); it may read them.
    """

    ROUTES_COLLECTIVE_SPACE = True

    #: Names of the entries of the Newton agreement, in order (see :meth:`_newton_signature`).
    NEWTON_SIGNATURE = (
        "solver class",
        "method",
        "inner solver class",
        "line_search",
        "ls_interp",
        "max_ls_iters",
        "armijo_c1",
        "armijo_rho",
        "ls_nonmonotone_M",
        "armijo_c1_adapt",
        "armijo_c1_min",
        "armijo_c1_max",
        "eta_choice",
        "eta_constant",
        "eta_initial",
        "krylov_maxiter",
        "inner restart",
        "inner restart ceiling",
        "krylov_stall_ratio",
        "finite_diff_epsilon",
        "Jacobian-vector product",
        "masked Jacobian-vector product",
        "reevaluate_before_retry",
        "tangent assembler",
        "tangent_update_freq",
        "preconditioner_update_freq",
        "preconditioner",
        "direction observer",
        "residual scale",
        "residual_floor_factor",
        "residual failure flags",
        "retry of flagged trials",
        "iteration limit",
        "tolerance",
        "dtype",
        "default_fp",
        "reduction dtype",
        "entry point",
        "assemble_tangent",
    )

    #: What is qualified on more than one rank (see the class docstring); anything else is
    #: refused by name at the first agreement on every rank.
    SEVERAL_RANKS_ENVELOPE = (
        ("entry point", ("solve", "solve_linearized with a user product")),
        ("method", KRYLOV_METHODS),
        ("product", ("built-in finite difference", "user unmasked Jacobian-vector product")),
        ("dtype, default_fp and reduction dtype", ("f64",)),
        ("ls_nonmonotone_M", (1,)),
        ("armijo_c1_adapt", (False,)),
        ("failure flags", ("raise or backtrack, with a user product only",)),
        ("residual scale", ("number",)),
        ("inner solver", ("the instance built by method, on this space",)),
        (
            "preconditioner",
            (None, "a class with POINTWISE_APPLY or EXCHANGES_GHOSTS, not with minres"),
        ),
    )

    def __init__(
        self,
        layout: NonlinLayout,
        dtype=None,
        reduction_mode: str = "kahan",
        method: Literal[
            "gmres", "gmres_fused", "fgmres", "bicgstab", "cg", "minres", "direct"
        ] = "gmres",
        linear_solver: LinearSolverBase | None = None,
        jac_vec_product: Callable | None = None,
        finite_diff_epsilon: float | None = None,
        line_search: bool = True,
        armijo_c1: float = 1e-4,
        armijo_rho: float = 0.5,
        ls_interp: Literal["halving", "quadratic"] = "quadratic",
        ls_nonmonotone_M: int = 1,
        armijo_c1_adapt: bool = False,
        armijo_c1_min: float = 1e-8,
        armijo_c1_max: float = 0.5,
        max_ls_iters: int = 10,
        eta_choice: Literal["constant", "eisenstat_walker"] = "eisenstat_walker",
        eta_constant: float = 1e-4,
        eta_initial: float = 0.5,
        krylov_maxiter: int = 100,
        krylov_restart: int = 30,
        krylov_restart_max: int | None = None,
        krylov_stall_ratio: float | None = 0.5,
        preconditioner: PreconditionerBase | None = None,
        tangent_update_freq: str = "per_newton",
        preconditioner_update_freq: str | None = None,
        name: str = "NewtonKrylov",
        *,
        reductions=None,
        space: CollectiveSpace | None = None,
        residual_floor_factor: float = DEFAULT_RESIDUAL_FLOOR_FACTOR,
        reevaluate_before_retry: bool = False,
    ):
        """Configure the solver; unlisted arguments are the knobs their names say.

        Args:
            dtype: unknown/residual dtype; ``None`` follows the active ``default_fp``.
            method: inner Krylov solver built when ``linear_solver`` is not given (one of
                :data:`KRYLOV_METHODS`). ``gmres_fused`` allocates its basis at the requested restart
                with no escalation headroom. ``minres`` needs a symmetric Jacobian and, if preconditioned, a
                preconditioner with a true metric (``has_metric()``); see :meth:`step`.
                ``"direct"`` names an injected direct inner solver (below).
            linear_solver: an inner solver to use instead of building one from ``method``.
                It must leave its right-hand side unchanged. On a one-rank space it must be
                built on the same space instance; on more than one rank it is refused.
                A direct one (:class:`~tisolvers.linear.SparseDirectSolver`, ``IS_DIRECT``)
                is refactorised once after every tangent assembly (the
                ``tangent_update_freq`` gate). Any nonzero ``info`` from it rejects the
                direction before the ``direction_observer``, the line search and the
                update (``zero_direction``, ``direct_failure`` in the step record). It takes
                no preconditioner (refused) and no ``krylov_restart_max`` (refused);
                ``krylov_restart``, ``krylov_maxiter`` and ``krylov_stall_ratio`` are
                ignored. Its residual check accepts ``||F + J delta|| <= eta ||F||``
                unless it sets ``residual_rtol`` / ``residual_atol`` of its own.
            jac_vec_product: ``(out, v)`` computing ``J v``; default forward FD.
            finite_diff_epsilon: norm of the forward-difference perturbation;
                ``None`` takes :func:`default_finite_diff_epsilon` (f64: ``1e-8``;
                f32: ``sqrt(eps_f32) * sqrt(n_dofs)``). An explicit value wins.
            ls_interp: ``'quadratic'`` fits ``0.5 ||F(x + a delta)||^2`` with
                ``phi'(0) ~ -||F||^2`` and clamps to ``[0.1 a, 0.5 a]``;
                ``'halving'`` uses ``a *= armijo_rho``.
            armijo_c1_adapt: after each accepted step with ``r = ||F_new|| /
                ||F_old|| < 0.1`` halve ``c1`` (down to ``armijo_c1_min``); for
                ``r >= 0.5`` never exceed the constructor value. Reset every
                :meth:`solve` (see lesson L301).
            ls_nonmonotone_M: GLL window; ``M > 1`` accepts against the max of the
                last ``M`` norms, which can drift without a growth safeguard.
            eta_initial: first Eisenstat-Walker forcing term.
            krylov_restart_max: effective-restart ceiling; default
                ``max(krylov_restart, min(60, krylov_maxiter))``.
            krylov_stall_ratio: widen the restart for the next iteration when the
                inner solve ends ``info == 1`` with ``||F + J delta|| > ratio ||F||``;
                ``None`` disables it. A line-search rejection also retries with a
                wider restart. Escalation is reset each :meth:`solve`
                (see lesson L382).
            tangent_update_freq / preconditioner_update_freq: rebuild cadences;
                the latter defaults to the former and may not be finer.
            residual_floor_factor: ``C`` of the round-off floor ``C * eps * S`` of
                ``||F||``; read only when a scale ``S`` is registered with
                :meth:`set_residual_scale`.
            space: a ``CollectiveSpace`` for a distributed solve; see the class docstring.
            reevaluate_before_retry: evaluate ``F(x)`` again before the restart retry that
                follows a rejected line search, in place of restoring ``F`` from the inner
                right-hand side. A ``jac_vec_product`` that reads state left by the last
                residual evaluation needs it: the last one before the retry is a rejected
                trial. It costs one residual evaluation per such retry.
        """
        if dtype is None:
            dtype = _active_default_fp()
        # On more than one rank nothing a caller passes may raise on this rank before the
        # first agreement (its peers would wait there): what cannot be used is named in
        # these problems, refused by the admission of every solve on every rank, and a
        # usable stand-in is allocated instead.
        construction_problems: list[str] = []
        if isinstance(space, CollectiveSpace) and space.provider.world_size() > 1:
            layout, dtype, reduction_mode, name = _usable_structure(
                space, layout, dtype, reduction_mode, name, construction_problems
            )
        if linear_solver is not None:
            if isinstance(space, CollectiveSpace):
                # On more than one rank an inner solver this solver did not build is refused
                # by the admission of every solve (see _several_rank_admission).
                if space.provider.world_size() == 1:
                    problem = _inner_off_space(type(self).__name__, linear_solver, space)
                    if problem is not None:
                        raise problem
            else:
                refuse_distributed_inner_solver(type(self).__name__, linear_solver)
        try:
            direct = check_direct_inner(type(self).__name__, method, linear_solver, preconditioner)
            if direct and krylov_restart_max is not None:
                raise ValueError(
                    f"{type(self).__name__}: krylov_restart_max sizes a restarted Krylov basis; "
                    "a direct inner solver has none (drop krylov_restart_max)"
                )
        except ValueError as exc:
            # On more than one rank nothing raises before the agreement: the problem is
            # named by the admission of every solve (which also refuses any injected inner
            # solver there), and the Krylov stand-in is built.
            if not (isinstance(space, CollectiveSpace) and space.provider.world_size() > 1):
                raise
            construction_problems.append(f"the direct inner solver ({exc})")
            direct = False
        super().__init__(
            layout=layout,
            dtype=dtype,
            reduction_mode=reduction_mode,
            name=name,
            reductions=reductions,
            space=space,
        )
        self._construction_problems = construction_problems
        # The unmasked product passes its coefficients in f64 where default_fp is narrower.
        self._fd_coefficients_f64 = self._reduce_dtype == ti.f64 and _active_default_fp() != ti.f64
        # The public entry running on this instance ("solve", "step", ...), or None.
        self._running: str | None = None
        # The solve loop's token: set by solve() just around its own call of ``self.step``
        # (the instance attribute, which an application may wrap) and taken by the first
        # step() entered under it. Any other step() while solve() runs is a reentry.
        self._loop_step_token = False
        # The inner solver this solver built by ``method``, and that method; on more than
        # one rank the admission of every solve requires ``linear_solver`` to be it.
        self._method_built_inner: LinearSolverBase | None = None
        self._method_built_for: str | None = None

        self.method = "direct" if direct else method
        #: True with an injected direct inner solver (see ``linear_solver``).
        self._direct = direct
        #: Direct factorisations requested, one per tangent assembly.
        self.direct_refreshes = 0
        self.jac_vec_product_user = jac_vec_product
        # On a space the default step of a non-f64 dtype depends on the global owned
        # count, which takes a collective; it is resolved at the first solve.
        self._fd_epsilon_from_global_size = (
            finite_diff_epsilon is None and self.space is not None and self.dtype != ti.f64
        )
        if finite_diff_epsilon is None and not self._fd_epsilon_from_global_size:
            n_dofs = self._total_elements * {
                "scalar": 1,
                "vector": int(self._vdim or 1),
                "matrix": int(self._mdim or 1) ** 2,
            }.get(self._kind, 1)
            finite_diff_epsilon = default_finite_diff_epsilon(self.dtype, n_dofs)
        self.finite_diff_epsilon = finite_diff_epsilon
        self.use_line_search = line_search
        self.reevaluate_before_retry = self._coerce(bool, reevaluate_before_retry)
        self.armijo_c1 = armijo_c1
        # Baseline c1, restored at the start of every solve().
        self._armijo_c1_initial = armijo_c1
        self.armijo_rho = armijo_rho
        self.ls_interp = ls_interp
        self.ls_nonmonotone_M = self._coerce(lambda m: max(1, int(m)), ls_nonmonotone_M)
        self.armijo_c1_adapt = self._coerce(bool, armijo_c1_adapt)
        self.armijo_c1_min = self._coerce(float, armijo_c1_min)
        self.armijo_c1_max = self._coerce(float, armijo_c1_max)
        # Last M accepted ||F|| (GLL nonmonotone reference); reset per solve().
        self._F_history: list[float] = []
        self.max_ls_iters = max_ls_iters
        self.eta_choice = eta_choice
        self.eta_constant = eta_constant
        self.eta_initial = eta_initial
        self.krylov_maxiter = krylov_maxiter
        # Set by solve(); read by the Eisenstat-Walker oversolving guard.
        self._tol_current: float | None = None
        self.krylov_restart = krylov_restart
        # Effective-restart ceiling for stagnation recovery; the inner basis is
        # pre-allocated to it, clamped to GMRES's hard cap (100) and krylov_maxiter.
        try:
            if krylov_restart_max is None:
                krylov_restart_max = max(krylov_restart, min(60, krylov_maxiter))
            krylov_restart_max = max(krylov_restart, min(100, krylov_restart_max, krylov_maxiter))
        except Exception:
            # Not comparable (a string, None): kept as given and refused by the admission.
            if not self._distributed:
                raise
        self.krylov_restart_max = krylov_restart_max
        # On one rank an invalid value raises here, as it always has. On more than one it
        # is kept as given and refused by the admission of every solve, on every rank.
        if not self._distributed:
            if krylov_stall_ratio is not None:
                krylov_stall_ratio = float(krylov_stall_ratio)
                if not math.isfinite(krylov_stall_ratio) or krylov_stall_ratio < 0.0:
                    raise ValueError("krylov_stall_ratio must be finite and non-negative, or None")
            residual_floor_factor = float(residual_floor_factor)
            if not math.isfinite(residual_floor_factor) or residual_floor_factor <= 0.0:
                raise ValueError("residual_floor_factor must be finite and positive")
        else:
            # On more than one rank a value that is not valid is kept as given and refused
            # by the admission of every solve, on every rank.
            if krylov_stall_ratio is not None and _stall_ratio_problem(krylov_stall_ratio) is None:
                krylov_stall_ratio = float(krylov_stall_ratio)
            if _floor_factor_problem(residual_floor_factor) is None:
                residual_floor_factor = float(residual_floor_factor)
        self.krylov_stall_ratio: float | None = krylov_stall_ratio
        self.residual_floor_factor = residual_floor_factor
        self._residual_scale: Callable[[], float] | None = None

        self.preconditioner: PreconditionerBase | None = preconditioner

        self.tangent_update_freq: str = tangent_update_freq
        self.preconditioner_update_freq: str | None = preconditioner_update_freq

        try:
            self._tangent_freq: tuple[str, float] = _parse_freq(tangent_update_freq)
            if preconditioner_update_freq is None:
                self._precond_freq: tuple[str, float] = self._tangent_freq
            else:
                _validate_freq_coarseness(tangent_update_freq, preconditioner_update_freq)
                self._precond_freq = _parse_freq(preconditioner_update_freq)
        except Exception as exc:
            if not self._distributed:
                raise
            self._construction_problems.append(f"update cadences ({type(exc).__name__}: {exc})")
            self._tangent_freq = self._precond_freq = (FREQ_PER_NEWTON, 1.0)

        self._eval_residual: Callable[[], None] | None = None
        self._residual_failure_flags: tuple = ()
        self._retry_flagged_trials = False

        # Optional fixed-schedule analytic JVP; FGMRES passes a device ``active`` mask.
        self.jac_vec_product_masked_user: Callable | None = None

        self._tangent_assembler: Callable[[], None] | None = None

        # Load-step counter across solve() calls (first solve() gives 0).
        self._step_idx: int = -1

        # Taichi allows one active FieldsBuilder: finalize ours before the child solver's.
        if linear_solver is None:
            self.finalize()
            if not self._distributed:
                self._create_linear_solver()
            else:
                # Refused at the admission if anything is wrong; a GMRES of the smallest
                # basis stands in, so this rank still reaches the agreement.
                stand_in = (
                    not _one_of(self.method, KRYLOV_METHODS)
                    or _restart_problem(self.krylov_restart, self.krylov_restart_max) is not None
                )
                if not stand_in:
                    try:
                        self._create_linear_solver()
                    except Exception as exc:
                        self._construction_problems.append(
                            f"the inner solver ({type(exc).__name__}: {exc})"
                        )
                        stand_in = True
                if stand_in:
                    self._create_linear_solver(method="gmres", restart=2, restart_max=2)
            self._method_built_inner = self.linear_solver
            self._method_built_for = self.method
        else:
            self.linear_solver = linear_solver

        self.x = None
        self.F = None

    def _coerce(self, convert: Callable, value):
        """``convert(value)``; where it raises, raise on one rank (as always) and on more
        than one keep ``value`` as given, refused by the admission of every solve."""
        try:
            return convert(value)
        except Exception:
            if not self._distributed:
                raise
            return value

    def _create_linear_solver(self, method=None, restart=None, restart_max=None):
        layout_spec = self.layout
        # The inner solver reduces over the same space, so its scalars and decisions are
        # global too; without a space it is built exactly as before.
        on_space = {} if self.space is None else {"space": self.space}
        method = self.method if method is None else method
        restart = self.krylov_restart if restart is None else restart
        restart_max = self.krylov_restart_max if restart_max is None else restart_max

        if method == "gmres":
            from ..linear.gmres import GMRESSolver

            self.linear_solver = GMRESSolver(
                layout=layout_spec,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                restart=restart,
                max_restart=restart_max,
                name=f"{self.name}_GMRES",
                **on_space,
            )
        elif method == "fgmres":
            from ..linear.fgmres import FGMRESSolver

            self.linear_solver = FGMRESSolver(
                layout=layout_spec,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                restart=restart,
                max_restart=restart_max,
                name=f"{self.name}_FGMRES",
                **on_space,
            )
        elif method == "bicgstab":
            from ..linear.bicgstab import BiCGSTABSolver

            self.linear_solver = BiCGSTABSolver(
                layout=layout_spec,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                name=f"{self.name}_BiCGSTAB",
                **on_space,
            )
        elif method == "gmres_fused":
            from ..linear.gmres import GMRESSolverFused

            self.linear_solver = GMRESSolverFused(
                layout=layout_spec,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                restart=restart,
                name=f"{self.name}_GMRESFused",
                **on_space,
            )
        elif method == "minres":
            from ..linear.minres import MINRESSolver

            self.linear_solver = MINRESSolver(
                layout=layout_spec,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                name=f"{self.name}_MINRES",
                **on_space,
            )
        elif method == "cg":
            from ..linear.base import PreconditionerBase
            from ..linear.cg_pcg import CGPCGSolver

            self.linear_solver = CGPCGSolver(
                layout=layout_spec,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                name=f"{self.name}_CG",
                use_precond=isinstance(self.preconditioner, PreconditionerBase),
                **on_space,
            )
        else:
            raise ValueError(
                f"Unknown Krylov method: {method!r}; supported: {list(KRYLOV_METHODS)}"
            )

    def _attach_preconditioner(self) -> None:
        """Hand ``self.preconditioner`` to the inner solver.

        MINRES runs Lanczos in the ``M`` inner product and needs ``M x`` as well as
        ``M^-1 x``; a preconditioner whose ``apply_metric`` is the identity stub
        (``has_metric()`` False, e.g. block Jacobi, additive Schwarz, AMG) would give a
        wrong recurrence, so it is refused instead of run.
        """
        from ..linear.minres import MINRESSolver

        precond = self.preconditioner
        if isinstance(self.linear_solver, MINRESSolver):
            has_metric = getattr(precond, "has_metric", None)
            if not (callable(has_metric) and has_metric()):
                raise ValueError(
                    f"MINRES inner solve needs a preconditioner with a metric action "
                    f"(has_metric() True, e.g. DiagonalPreconditioner); got "
                    f"{type(precond).__name__}. Use no preconditioner, a diagonal one, "
                    f"or a non-MINRES inner solver."
                )
        self.linear_solver.set_preconditioner(precond)

    def _should_rebuild(
        self,
        kind: Literal["tangent", "precond"],
        iter_idx: int,
        step_idx: int,
    ) -> bool:
        """Whether the tangent or preconditioner should be rebuilt at ``iter_idx`` (no side effects).

        ``per_newton`` always, ``per_step`` at ``iter_idx == 0``, ``every_N_iters:N``
        when ``iter_idx % N == 0``.
        """
        if kind == "tangent":
            freq_kind, period = self._tangent_freq
        elif kind == "precond":
            freq_kind, period = self._precond_freq
        else:
            raise ValueError(f"kind must be 'tangent' or 'precond', got {kind!r}")

        if freq_kind == FREQ_PER_NEWTON:
            return True
        if freq_kind == FREQ_PER_STEP:
            return iter_idx == 0
        return iter_idx % int(period) == 0

    def allocate_workspace(self):
        self.delta = self.build_field("delta")

        self.x_temp = self.build_field("x_temp")

        self.x_trial = self.build_field("x_trial")
        self.F_trial = self.build_field("F_trial")

        self.place_fields(self.delta, self.x_temp, self.x_trial, self.F_trial)

        # FD scaling state on device: 0 inactive/zero direction, 1 valid, -1 nonfinite.
        self._fd_norm_sq = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_fd_norm_sq")
        self._fd_step = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_fd_step")
        self._fd_inv_step = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_fd_inv_step")
        self._fd_state = ti.field(dtype=ti.i32, name=f"{self.name}_fd_state")
        self.builder.place(self._fd_norm_sq, self._fd_step, self._fd_inv_step, self._fd_state)
        # The owned v.v of the masked product: on more than one rank summed over the ranks
        # in this one-entry lane; on a one-rank space read from the space's dot
        # accumulator, with no launch beyond the dot (chosen at kernel build time).
        self._fd_on_lane = self._distributed and self.space is not None
        self._fd_on_space_acc = self.space is not None and not self._distributed
        if self._fd_on_lane:
            self._fd_lane = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_fd_lane")
            self.builder.dense(ti.i, 1).place(self._fd_lane)

    def set_residual_failure_flags(
        self, flags: tuple, *, retry_flagged_trials: bool = False
    ) -> None:
        """Observe sticky device flags when reading the base or trial residual norm.

        On a space the flags travel in the norm's own reduction, so the space needs
        ``len(flags)`` flag slots, and a flag raised on one rank raises the same
        ``InvalidResidual`` on every rank. On more than one rank flags are qualified with
        a user Jacobian-vector product only: the finite-difference probes do not check
        them.

        With ``retry_flagged_trials`` a flag raised by a line-search trial refuses that trial
        only: the flags are cleared and the step is shortened by ``armijo_rho``. Use it for
        failures that leave no state behind, such as an inverted element of a stateless law.
        A flag at any other iterate still raises.
        """
        self._residual_failure_flags = flags
        self._retry_flagged_trials = retry_flagged_trials

    def _restore_base_residual(self, F) -> None:
        """``F = F(x)`` at the base iterate after line-search trials, without an evaluation.

        :meth:`step` holds ``tmp = -F(x)`` (the inner right-hand side, read-only for the
        inner solvers); negation is exact, so ``F`` is restored bit for bit. Rank-local:
        no collective.
        """
        self.copy(F, self.tmp)
        self.scale(F, -1.0)

    def _residual_norm(self, field) -> float:
        if self._residual_failure_flags:
            return self.norm2_checked(field, self._residual_failure_flags)
        return self.norm2(field)

    def set_residual(self, eval_residual: Callable[[], None]):
        """Register ``eval_residual()``, which writes ``F(x)`` into the solve's ``F`` from
        its ``x`` (see the residual contract in the class docstring)."""
        self._eval_residual = eval_residual

    def set_residual_scale(self, scale: Callable[[], float] | None) -> None:
        """Register the round-off scale of the residual, or ``None`` to drop it (the default).

        ``scale()`` returns ``S = ||a||_2`` for the residual of the last evaluation, where
        ``a_i`` is the sum of the absolute values of the terms summed into ``F_i`` (for a
        finite-element residual ``a_i = sum_e |f^e_i| + |f_ext_i|``), over the same entries
        as ``||F||``. Floating-point assembly loses about ``eps * a_i`` in ``F_i``, so
        ``||F||`` cannot be resolved below ``floor = residual_floor_factor * eps * S``.

        With a scale, :meth:`solve` ends with ``status='converged_at_floor'`` when an
        iteration whose inner solve converged (``krylov_info == 0``) fails to halve
        ``||F||`` (it stagnated below the resolution of ``x``, its line search was rejected,
        or it took a step at the noise level) and ``||F|| <= floor``. Neither condition
        alone is enough: a stall also happens above the floor, and the floor is an upper
        bound of the round-off, not a measurement of it. Without a scale nothing changes.

        On a space the number ``scale()`` returns is taken as this rank's ``||a||`` over
        its owned entries, and ``S = m sqrt(sum over the ranks of (s_r / m)^2)`` with ``m``
        the global maximum (one maximum of two lanes, the value and an invalid indicator,
        then one sum: a finite ``S`` above ``sqrt(DBL_MAX)`` does not overflow); a negative
        or nonfinite number on any rank gives no floor on every rank. These two collectives
        are made only when a scale is registered.
        """
        self._residual_scale = scale

    def _residual_scale_value(self) -> float:
        """``S`` of the registered scale; global on a space (see :meth:`set_residual_scale`)."""
        value = float(self._residual_scale())
        if not self._distributed:
            return value
        valid = math.isfinite(value) and value >= 0.0
        largest, invalid = self.reductions.max_floats(
            (value if valid else 0.0, 0.0 if valid else 1.0)
        )
        # Every rank takes this branch alike: both values are global.
        if invalid > 0.0:
            return math.nan
        ratio = value / largest if largest > 0.0 else 0.0
        (squares,) = self.reductions.sum_floats((ratio * ratio,))
        return largest * math.sqrt(squares)

    def set_jacobian_vector_product(
        self,
        jac_vec_product: Callable,
        *,
        masked_apply: Callable | None = None,
    ):
        """Set ``J v`` as ``(out, v)``; ``masked_apply(out, v, active)`` is the fixed-schedule variant.

        Stateful callbacks need ``masked_apply`` unless an inactive slot may call the
        ordinary one.
        """
        self.jac_vec_product_user = jac_vec_product
        self.jac_vec_product_masked_user = masked_apply

    @ti.kernel
    def _prepare_fd_step(self, active: ti.template(), epsilon: ti.f64):
        # ``epsilon`` is a runtime f64 argument: neither one kernel per value (a template)
        # nor narrowed to ``default_fp`` (a ``float``).
        self._fd_step_body(active, epsilon)

    @ti.kernel
    def _prepare_fd_step_f32(self, active: ti.template(), epsilon: ti.f32):
        # The same where the reduction dtype is f32 (backends without f64).
        self._fd_step_body(active, epsilon)

    @ti.func
    def _fd_step_body(self, active: ti.template(), epsilon):
        self._fd_state[None] = 0
        self._fd_step[None] = 0.0
        self._fd_inv_step[None] = 0.0
        if active[None] != 0:
            norm_sq = self._fd_norm_sq[None]
            if ti.static(self._fd_on_lane):
                norm_sq = self._fd_lane[0]
            elif ti.static(self._fd_on_space_acc):
                norm_sq = ti.cast(self.space.dot_acc[None], self._reduce_dtype)
            invalid_norm = norm_sq < 0.0 or ti.math.isnan(norm_sq) or ti.math.isinf(norm_sq)
            if invalid_norm:
                self._fd_state[None] = -1
            elif norm_sq > 0.0:
                step = epsilon / ti.sqrt(norm_sq)
                # The perturbation is applied in ``self.dtype``; validate that representable step.
                field_step = ti.cast(step, self.dtype)
                field_inv_step = 1.0 / field_step
                if (
                    field_step == 0.0
                    or ti.math.isnan(field_step)
                    or ti.math.isinf(field_step)
                    or ti.math.isnan(field_inv_step)
                    or ti.math.isinf(field_inv_step)
                ):
                    self._fd_state[None] = -1
                else:
                    self._fd_step[None] = field_step
                    self._fd_inv_step[None] = field_inv_step
                    self._fd_state[None] = 1

    @ti.kernel
    def _load_fd_lane(self, src: ti.template()):
        self._fd_lane[0] = ti.cast(src[None], self._reduce_dtype)

    def _fd_direction_norm_sq(self, v) -> None:
        """Owned ``v.v`` into the space's dot accumulator and, on more than one rank, its
        global sum into ``_fd_lane[0]``; no host read of the value.

        Every rank makes the same collective whatever its share, zero included, so the
        step every rank forms from the lane is the same. On one rank the step is formed
        from the accumulator directly.
        """
        space = self.space
        if not space._agreed:
            space._agree()
        space._dot_to_acc(v, v)
        if self._fd_on_lane:
            self._load_fd_lane(space.dot_acc)
            self.reductions.reduce_lanes(self._fd_lane, 1, "sum")

    def _finite_diff_epsilon(self) -> float:
        """``finite_diff_epsilon``; on a space a deferred default is taken from the global
        owned count (a collective on the first call, made at the same point on every rank)."""
        if self.finite_diff_epsilon is None and self._fd_epsilon_from_global_size:
            self.finite_diff_epsilon = default_finite_diff_epsilon(
                self.dtype, self.space.global_size()
            )
        return self.finite_diff_epsilon

    @ti.kernel
    def _perturb_for_fd(self, x: ti.template(), v: ti.template()):
        step = ti.cast(self._fd_step[None], self.dtype)
        for I in ti.grouped(x):
            if self._fd_state[None] == 1:
                x[I] += step * v[I]

    @ti.kernel
    def _finish_masked_fd_jvp(
        self,
        out: ti.template(),
        F_perturbed: ti.template(),
        F_base: ti.template(),
    ):
        state = self._fd_state[None]
        inv_step = ti.cast(self._fd_inv_step[None], self.dtype)
        for I in ti.grouped(out):
            if state == 1:
                out[I] = (F_perturbed[I] - F_base[I]) * inv_step
            elif state == 0:
                if ti.static(self._kind == "scalar"):
                    out[I] = ti.cast(0.0, self.dtype)
                elif ti.static(self._kind == "vector"):
                    out[I] = ti.Vector.zero(self.dtype, self._vdim)
                else:
                    out[I] = ti.Matrix.zero(self.dtype, self._mdim, self._mdim)
            else:
                out[I] = ti.cast(float("nan"), self.dtype)

    def _jacobian_vector_product_masked(self, out, v, active):
        """Fixed-schedule FGMRES JVP with device-side FD scaling.

        One residual evaluation per scheduled slot, inactive ones included; ``x`` and
        ``F`` are restored even if the callback raises.
        """
        self.jvp_calls = getattr(self, "jvp_calls", 0) + 1
        if self.jac_vec_product_user is not None:
            if self.jac_vec_product_masked_user is not None:
                self.jac_vec_product_masked_user(out, v, active)
            else:
                self.jac_vec_product_user(out, v)
            return

        eps = self._finite_diff_epsilon()
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("finite_diff_epsilon must be finite and positive")

        if self.space is not None:
            self._fd_direction_norm_sq(v)
        else:
            self.dot_into(self._fd_norm_sq, v, v)
        if self._reduce_dtype == ti.f64:
            self._prepare_fd_step(active, eps)
        else:
            self._prepare_fd_step_f32(active, eps)

        # The live F is F(x), the base of the difference.
        self.copy(self.x_trial, self.x)
        self.copy(self.F_trial, self.F)
        try:
            self._perturb_for_fd(self.x, v)
            self._eval_F()
            self._finish_masked_fd_jvp(out, self.F, self.F_trial)
        finally:
            self.copy(self.x, self.x_trial)
            self.copy(self.F, self.F_trial)

    def set_tangent_assembler(self, assembler: Callable[[], None]) -> None:
        """Register a zero-arg tangent assembler, run in :meth:`step` under ``tangent_update_freq``."""
        self._tangent_assembler = assembler

    def _eval_F(self):
        assert self._eval_residual is not None, "Residual function not set"
        self.residual_evaluations = getattr(self, "residual_evaluations", 0) + 1
        self._eval_residual()

    def _eval_F_on_field(self, x_field, F_out):
        """Residual at ``x_field`` into ``F_out``; ``x`` is restored."""
        self.copy(self.x_temp, self.x)
        self.copy(self.x, x_field)
        self._eval_F()
        self.copy(F_out, self.F)
        self.copy(self.x, self.x_temp)

    def _jacobian_vector_product(self, out, v):
        """``J v`` by the user product or the forward difference ``(F(x + eps v) - F(x)) / eps``.

        ``eps = finite_diff_epsilon / ||v||``. ``F`` must hold ``F(x)`` on entry: it is the
        base of the difference, so a product costs one residual evaluation (none for
        ``v = 0``). ``x`` and ``F`` are restored even if the residual raises.
        """
        self.jvp_calls = getattr(self, "jvp_calls", 0) + 1
        if self.jac_vec_product_user is not None:
            self.jac_vec_product_user(out, v)
        else:
            eps = self._finite_diff_epsilon()
            if not math.isfinite(eps) or eps <= 0:
                raise ValueError("finite_diff_epsilon must be finite and positive")

            v_norm = self.norm2(v)
            # see lesson L261
            if not math.isfinite(v_norm):
                raise FloatingPointError("nonfinite finite-difference direction norm")
            if v_norm == 0:
                self.zero_fields(out)
                return
            eps = eps / v_norm
            if eps == 0 or not math.isfinite(1.0 / eps):
                raise FloatingPointError("unrepresentable finite-difference step")

            self.copy(self.x_trial, self.x)
            self.copy(self.F_trial, self.F)
            try:
                self._fd_axpy(self.x, eps, v)
                self._eval_F()
                self._fd_axpby(out, 1.0 / eps, self.F, -1.0 / eps, self.F_trial)
            finally:
                self.copy(self.x, self.x_trial)
                self.copy(self.F, self.F_trial)

    @ti.kernel
    def _fd_axpy_f64(self, y: ti.template(), a: ti.f64, x: ti.template()):
        for I in ti.grouped(y):
            y[I] = ti.cast(ti.cast(y[I], ti.f64) + a * ti.cast(x[I], ti.f64), self.dtype)

    @ti.kernel
    def _fd_axpby_f64(
        self, dst: ti.template(), a: ti.f64, x: ti.template(), b: ti.f64, y: ti.template()
    ):
        for I in ti.grouped(dst):
            dst[I] = ti.cast(a * ti.cast(x[I], ti.f64) + b * ti.cast(y[I], ti.f64), self.dtype)

    def _fd_axpy(self, y, a: float, x) -> None:
        """``y += a x`` for the finite-difference step. Where ``default_fp`` is narrower
        than an f64 reduction dtype, ``a`` would be rounded to ``default_fp`` by the
        ``float`` argument of :meth:`axpy` (a step of 1e-48 to 0), so the f64 kernel takes
        it; otherwise :meth:`axpy` (the same arithmetic)."""
        if self._fd_coefficients_f64:
            self._fd_axpy_f64(y, a, x)
        else:
            self.axpy(y, a, x)

    def _fd_axpby(self, dst, a: float, x, b: float, y) -> None:
        """``dst = a x + b y`` for the finite-difference quotient; see :meth:`_fd_axpy`."""
        if self._fd_coefficients_f64:
            self._fd_axpby_f64(dst, a, x, b, y)
        else:
            self.axpby(dst, a, x, b, y)

    def _setup_linear_solver(self):

        def A_apply(out, v):
            self._jacobian_vector_product(out, v)

        from ..linear.fgmres import FGMRESSolver

        if isinstance(self.linear_solver, FGMRESSolver):

            def A_apply_masked(out, v, active):
                self._jacobian_vector_product_masked(out, v, active)

            self.linear_solver.set_operator(A_apply, masked_apply=A_apply_masked)
        else:
            self.linear_solver.set_operator(A_apply)

    def _compute_forcing_term(self, F_norm, F_norm_old, eta_old):
        """Eisenstat-Walker (1996) choice-2 forcing term with the eq. (2.7) and terminal safeguards.

        ``eta = 0.9 (||F_k|| / ||F_{k-1}||)^2``, clamped to ``[1e-10, 0.9]``;
        ``eta_initial`` on the first iteration.
        """
        if self.eta_choice == "constant":
            return self.eta_constant

        if not math.isfinite(F_norm_old) or F_norm_old <= 0:
            return self.eta_initial

        gamma = 0.9
        alpha = 2.0
        eta_max = 0.9
        eta_min = 1e-10
        floor_threshold = 0.1

        eta = gamma * (F_norm / F_norm_old) ** alpha

        # EW96 eq. (2.7) safeguard: floor eta by gamma eta_old^alpha when that floor is non-trivial.
        eta_floor = gamma * eta_old**alpha if eta_old > 0 else 0.0
        if eta_floor > floor_threshold:
            eta = max(eta, eta_floor)

        # EW96 terminal guard: do not ask for better than half the remaining gap to tol.
        if self._tol_current is not None and F_norm > 0:
            eta = max(eta, 0.5 * self._tol_current / F_norm)

        # Absolute floor keeps a zero residual from giving krylov_atol = 0.
        eta = min(max(eta, eta_min), eta_max)

        return eta

    def _backtracking_line_search(
        self, x, F, delta, F_norm, *, delta_norm: float, min_step: float
    ) -> tuple[float, bool, int]:
        """Armijo backtracking on ``||F||``; returns ``(alpha, success, n_backtracks)``.

        Accepts ``||F_trial|| <= (1 - c1 a) F_ref`` with ``||F_trial|| < F_ref``,
        ``F_ref = max(last M ||F||)``; on failure the next ``a`` is the safeguarded
        quadratic minimiser (or ``armijo_rho * a``). Full Newton steps often overshoot
        the quadratic basin in plastic regimes even with an exact tangent.

        On a space every value compared here is global.

        The search fails once ``a * delta_norm < min_step``. Below the resolution of
        ``x`` the trial is ``x`` itself and ``1 - c1 a`` rounds to 1, so without the
        floor and the strict decrease a direction that cannot lower ``||F||`` is
        accepted with an unchanged ``||F||`` and the iteration repeats to ``max_iters``.
        """
        alpha = 1.0
        c1 = self.armijo_c1
        rho = self.armijo_rho
        n_backtracks = 0

        F_ref = nonmonotone_reference(self._F_history, F_norm)

        for _ in range(self.max_ls_iters):
            if alpha * delta_norm < min_step:
                break
            self.copy(self.x_trial, x)
            self.axpy(self.x_trial, alpha, delta)

            self._eval_F_on_field(self.x_trial, self.F_trial)
            # On a space the flags are reduced with the trial norm, so every rank gets
            # the same InvalidResidual here, or none does.
            try:
                F_trial_norm = self._residual_norm(self.F_trial)
            except InvalidResidual:
                if not self._retry_flagged_trials:
                    raise
                for flag in self._residual_failure_flags:
                    if flag is not None:
                        flag.fill(0)
                F_trial_norm = math.nan  # refused, and no value to interpolate with

            if armijo_accepts(F_trial_norm, F_ref, alpha, c1):
                return alpha, True, n_backtracks

            alpha = next_step_length(alpha, F_norm, F_trial_norm, rho, self.ls_interp)
            n_backtracks += 1

        return alpha, False, n_backtracks

    def step(self, x, F, iter_idx: int = 0, step_idx: int = 0) -> dict[str, Any]:
        """One Newton-Krylov iteration: solve ``J delta = -F``, then ``x += alpha delta`` (``x`` updated).

        ``iter_idx`` / ``step_idx`` drive the rebuild gates; direct calls default
        to 0, which rebuilds every time. Returns step diagnostics.

        On a space a direct call starts with the Newton agreement, so an admission error
        raises on every rank before the first residual evaluation; on more than one rank a
        direct call is not qualified and is refused there, on every rank. Inside
        :meth:`solve` that solve's agreement covers it.

        :meth:`solve` calls this through the instance attribute ``self.step``, so an
        application may wrap it per instance; the wrapper must call the original once. That
        call is recognised by a token :meth:`solve` sets just around its own call and the
        first ``step`` under it takes; any other call while the solver runs (from a
        residual, product, assembler, observer or scale callback) is a reentry.

        Raises:
            RuntimeError: called while this solver's ``step``, ``solve`` or
                ``solve_linearized`` runs, other than as the solve loop's own call
                (reentry); nothing has been touched.
        """
        from_loop = self._loop_step_token and self._running == "solve"
        self._loop_step_token = False  # taken: a callback inside this step cannot reuse it
        outer = self._enter("step", inside="solve" if from_loop else None)
        try:
            return self._step(x, F, iter_idx, step_idx, agreed=from_loop)
        finally:
            self._running = outer

    def _enter(self, name: str, inside: str | None = None) -> str | None:
        """Mark ``name`` running; refuse a call made while this solver is running (a
        callback's reentry), except while ``inside`` runs (``step`` as the solve loop's
        own call). Returns the entry that was running, for the caller to restore."""
        running = self._running
        if running is not None and running != inside:
            raise RuntimeError(
                f"NewtonKrylov.{name}: called while {running} is running on the same solver; "
                "a callback must not reenter the solver that calls it"
            )
        self._running = name
        return running

    def _step(self, x, F, iter_idx: int, step_idx: int, *, agreed: bool) -> dict[str, Any]:
        if self.space is not None and not agreed:
            tol = self._tol_current
            self._agree_newton(
                -1,
                -1.0 if tol is None else float(tol),
                "NewtonKrylov.step",
                entry="a direct step()",
            )
        self.x = x
        self.F = F

        self._eval_F()
        check_status = bool(self._residual_failure_flags)
        if not check_status:
            F_norm = self.norm2(F)

        # Tangent rebuild before operator setup, so the assembler updates what it reads.
        rebuild_tangent = self._should_rebuild("tangent", iter_idx, step_idx)
        if self._tangent_assembler is not None and rebuild_tangent:
            self._tangent_assembler()
        if check_status:
            F_norm = self._residual_norm(F)
        if self._direct:
            self._refresh_direct(rebuild_tangent)

        self._setup_linear_solver()

        # Always rebuild the preconditioner on the first iteration of a step; it is
        # re-attached before every linear solve.
        if self.preconditioner is not None:
            if iter_idx == 0 or self._should_rebuild("precond", iter_idx, step_idx):
                self.preconditioner.assemble()
            self._attach_preconditioner()

        eta = self._compute_forcing_term(
            F_norm,
            getattr(self, "_F_norm_old", F_norm),
            getattr(self, "_eta_old", self.eta_constant),
        )

        self.copy(self.tmp, F)
        self.scale(self.tmp, -1.0)

        # eta enters as an absolute target: as rtol it would hit the solver's unit floor.
        krylov_atol = eta * F_norm

        # Retry escalation: if the line search rejects the direction, re-solve the same
        # system with a wider restart. Forward escalation (below) widens it after a
        # stalled solve. EW, nonmonotone and c1 state update once, after this loop
        # (see lesson L382).
        krylov_iters = 0
        restart_escalations = 0
        effective_restart = None
        info = 1
        krylov_res = float("nan")
        linear_work = _empty_gmres_work()
        direct_failure = 0
        can_escalate = self.use_line_search and hasattr(self.linear_solver, "escalate_restart")
        while True:
            self.zero_fields(self.delta)
            effective_restart = getattr(self.linear_solver, "restart", None)
            info, k_iters, krylov_res = self.linear_solver.solve(
                self.tmp,
                self.delta,
                rtol=0.0,
                atol=krylov_atol,
                maxiter=self.krylov_maxiter,
                precond=self.preconditioner,  # explicit, so solve() does not substitute the identity
            )
            krylov_iters += k_iters
            _accumulate_gmres_work(
                linear_work,
                getattr(self.linear_solver, "last_solve_diagnostics", None),
            )
            if self._direct and int(info) != 0:
                # A failed or uncertified direct solve is never a direction: no observer,
                # no line search, no update.
                direct_failure = int(info)
                alpha = 0.0
                ls_success = False
                ls_backtracks = 0
                ls_skipped = True
                zero_direction = True
                small_step = False
                break

            # Observer runs while the linearization is pinned, before the line search.
            observer = getattr(self, "direction_observer", None)
            if observer is not None:
                observer(
                    self,
                    {
                        "eta": eta,
                        "krylov_atol": krylov_atol,
                        "krylov_info": info,
                        "krylov_res": krylov_res,
                    },
                )

            delta_norm = self.norm2(self.delta)
            min_step = 0.0
            if math.isfinite(delta_norm):
                min_step = _STEP_RESOLUTION_RTOL * max(1.0, self.norm2(x))

            ls_backtracks = 0
            ls_ran = False
            ls_skipped = False
            zero_direction = False
            small_step = False
            if not math.isfinite(delta_norm):
                # A non-finite direction (an inner solve that overflowed) is never a step; see lesson L20261108-4frg.
                alpha = 0.0
                ls_success = False
                ls_skipped = True
                zero_direction = True
            elif delta_norm < min_step:
                # A (near-)null step skips the line search. From an inner breakdown (e.g. CG/PCG
                # with p.Ap <= 0 or r.z <= 0 returns delta = 0 with info = 2) it is rejected
                # unless ||F|| is already at tolerance: accepting it would repeat this iteration
                # to max_iters. Any other small step is taken. If it does not lower ||F||
                # (checked after the update), ||F|| sits at its round-off floor when the inner
                # solve converged; after an unconverged one (e.g. info 1, iteration cap) the
                # step is undone and rejected like a breakdown.
                tol_now = self._tol_current
                at_tol = F_norm == 0.0 if tol_now is None else F_norm < tol_now
                alpha = 1.0
                ls_skipped = True
                zero_direction = not at_tol and int(info) in _INNER_BREAKDOWN_INFO
                ls_success = not zero_direction
                small_step = not at_tol and not zero_direction
            elif self.use_line_search:
                ls_ran = True
                alpha, ls_success, ls_backtracks = self._backtracking_line_search(
                    x, F, self.delta, F_norm, delta_norm=delta_norm, min_step=min_step
                )
            else:
                alpha = 1.0
                ls_success = True
                ls_skipped = True

            if can_escalate and not ls_success and self.linear_solver.can_escalate_restart():
                self.linear_solver.escalate_restart()
                restart_escalations += 1
                if ls_ran:
                    # The trials left the last trial residual in F; the retry's products
                    # difference against F, so it must be F(x) again.
                    if self.reevaluate_before_retry:
                        self._eval_F()  # x is the base iterate; this resets the product's state too
                    else:
                        self._restore_base_residual(F)
                continue
            break

        # Forward escalation: the step is kept; the next iteration gets a wider cycle.
        if self._krylov_stalled(info, krylov_res, F_norm):
            self.linear_solver.escalate_restart()
            restart_escalations += 1

        effective_restart = None if effective_restart is None else int(effective_restart)
        linear_work["restart_escalations"] = restart_escalations
        linear_work["effective_restart"] = effective_restart

        stagnated = False
        if zero_direction:
            F_norm_new = F_norm
            alpha = 0.0
        elif ls_success or not self.use_line_search:
            if small_step:
                self.copy(self.x_trial, x)
                self.copy(self.F_trial, F)
            self.axpy(x, alpha, self.delta)
            self._eval_F()
            F_norm_new = self._residual_norm(F)
            if small_step and not F_norm_new < F_norm:
                if int(info) == 0:
                    stagnated = True
                else:
                    self.copy(x, self.x_trial)
                    self.copy(F, self.F_trial)
                    F_norm_new = F_norm
                    alpha = 0.0
                    ls_success = False
                    zero_direction = True
        else:
            # A failed line search: x is the base iterate; F is made F(x) again.
            self._restore_base_residual(F)
            F_norm_new = F_norm
            alpha = 0.0

        self._F_history.append(F_norm_new)
        if len(self._F_history) > self.ls_nonmonotone_M:
            self._F_history.pop(0)

        # Adaptive c1 from the realized contraction r = ||F_new|| / ||F||; skipped on the
        # first iteration of a load step. Never stricter than the constructor's c1.
        _f_old_safe = getattr(self, "_F_norm_old", float("inf"))
        if self.armijo_c1_adapt and ls_success and F_norm > 0.0 and _f_old_safe < float("inf"):
            realized_ratio = F_norm_new / F_norm
            if realized_ratio < 0.1:
                self.armijo_c1 = max(self.armijo_c1 * 0.5, self.armijo_c1_min)
            elif realized_ratio >= 0.5:
                self.armijo_c1 = min(
                    self.armijo_c1,
                    self._armijo_c1_initial,
                    self.armijo_c1_max,
                )
            # else: 0.1 <= r < 0.5, leave c1 alone (good linear rate).

        self._F_norm_old = F_norm
        self._eta_old = eta

        record = {
            "F_norm": F_norm_new,
            "F_norm_old": F_norm,
            "alpha": alpha,
            "eta": eta,
            "krylov_iters": krylov_iters,
            "krylov_info": info,
            "krylov_res": krylov_res,
            "restart_escalations": restart_escalations,
            "effective_restart": effective_restart,
            "ls_success": ls_success,
            "ls_backtracks": int(ls_backtracks),
            "ls_skipped": bool(ls_skipped),
            "zero_direction": bool(zero_direction),
            "stagnated": bool(stagnated),
            "linear_work": linear_work,
        }
        if self._direct:
            record["direct_failure"] = direct_failure
        return record

    def _refresh_direct(self, rebuild_tangent: bool) -> None:
        """Refactorise the direct inner solver once per tangent assembly.

        Without a tangent assembler the Jacobian follows ``x``, so every call refreshes.
        """
        refuse_direct_preconditioner(type(self).__name__, self.preconditioner)
        if rebuild_tangent or self._tangent_assembler is None:
            self.direct_refreshes += 1
            self.linear_solver.factorize()

    def solve_linearized(
        self,
        x,
        F,
        rhs,
        out,
        *,
        atol: float,
        maxiter: int | None = None,
        assemble_tangent: bool = True,
    ) -> dict[str, Any]:
        """Solve the linearized system ``J(x) out = rhs`` once, without a Newton update.

        Uses the same tangent assembler, Jacobian-vector product, inner Krylov method
        and preconditioner as :meth:`step`, so a caller can build a load-step
        predictor (e.g. a Dirichlet lifting ``J_ff du_f = -J_fd du_d``) on exactly
        the operator Newton will use. ``F`` is the residual field the callbacks
        write; it need not hold ``F(x)`` on entry. With the built-in finite-difference
        product ``F(x)`` is evaluated into it once at entry, the base of every product, and
        ``F = F(x)`` on return: one residual evaluation more than the products. ``x`` is
        restored. ``out`` is zeroed first. ``assemble_tangent=False`` skips the tangent
        assembler when the caller has just assembled it at ``x`` (e.g. to form ``rhs``).
        On more than one rank it needs a user product and is refused without one at its
        agreement, on every rank, and every rank passes the same ``assemble_tangent``.

        Returns:
            dict with ``krylov_info``, ``krylov_iters`` and ``krylov_res``.

        Raises:
            ValueError: ``rhs is F`` with the built-in finite-difference product:
                ``F(x)`` is written into ``F`` before the solve reads ``rhs``; pass the
                right-hand side in another field. (A user product never writes ``F``; the
                alias is then accepted.) On a space it is raised at the agreement.
            RuntimeError: called from a callback of this solver while it runs.
        """
        self._enter("solve_linearized")
        try:
            return self._solve_linearized(x, F, rhs, out, atol, maxiter, assemble_tangent)
        finally:
            self._running = None

    def _solve_linearized(self, x, F, rhs, out, atol, maxiter, assemble_tangent):
        alias = None
        if rhs is F and self.jac_vec_product_user is None:
            alias = ValueError(
                "solve_linearized: rhs is the residual field F, which the finite-difference "
                "product overwrites with F(x); pass the right-hand side in another field"
            )
        if self.space is None:
            if alias is not None:
                raise alias
        else:
            limit = self.krylov_maxiter if maxiter is None else maxiter
            # On more than one rank the raw values go to the agreement (which never raises
            # on them); on one rank they are converted here, as before.
            self._agree_newton(
                limit if self._distributed else int(limit),
                atol if self._distributed else float(atol),
                "NewtonKrylov.solve_linearized",
                error=alias or self._wrong_field(x=x, F=F, rhs=rhs, out=out),
                entry=None
                if self.jac_vec_product_user is not None
                else "solve_linearized with the built-in finite-difference product",
                switches=(("assemble_tangent", assemble_tangent),),
                assemble_tangent=assemble_tangent,
            )
        self.x = x
        self.F = F
        self.finalize()
        self.linear_solver.finalize()

        if assemble_tangent and self._tangent_assembler is not None:
            self._tangent_assembler()
        if self._direct:
            self._refresh_direct(True)
        self._setup_linear_solver()
        if self.preconditioner is not None:
            self.preconditioner.assemble()
            self._attach_preconditioner()

        if self.jac_vec_product_user is None:
            # The finite-difference products difference against the live F: make it F(x).
            self._eval_F()

        self.zero_fields(out)
        info, k_iters, krylov_res = self.linear_solver.solve(
            rhs,
            out,
            rtol=0.0,
            atol=float(atol),
            maxiter=int(self.krylov_maxiter if maxiter is None else maxiter),
            precond=self.preconditioner,
        )
        return {
            "krylov_info": int(info),
            "krylov_iters": int(k_iters),
            "krylov_res": float(krylov_res),
        }

    def _newton_signature(
        self,
        max_iters: int,
        tol: float,
        what: str = "NewtonKrylov.solve",
        assemble_tangent: Any = True,
    ) -> tuple:
        """The entries of :attr:`NEWTON_SIGNATURE`: every option that sets the number or
        order of collectives of a solve, or a decision taken on a reduced value, read from
        the state the solve will use.

        Strings travel as CRC-32 values, callbacks as whether they are set, ``None`` as -1,
        a value that is not a number as NaN (building it never raises). A default
        finite-difference step still to be taken from the global size counts as -1. The
        restart entries are the inner solver's: the base restart every solve resets it to
        and the ceiling its basis is allocated for (-1 for an inner solver without them).
        ``what`` names the entry point. ``assemble_tangent`` is the switch of
        :meth:`solve_linearized`: a tangent assembler may be a collective itself.
        """
        precond = self._effective_preconditioner()
        precond_kind = (
            "" if precond is None else f"{type(precond).__module__}.{type(precond).__qualname__}"
        )
        stall = self.krylov_stall_ratio
        eps = self.finite_diff_epsilon
        inner = self.linear_solver
        return (
            _crc(type(self).__name__),
            _crc(self.method),
            _crc(type(inner).__name__),
            int(_truth(self.use_line_search) is True),
            _crc(self.ls_interp),
            _number(self.max_ls_iters),
            _number(self.armijo_c1),
            _number(self.armijo_rho),
            _number(self.ls_nonmonotone_M),
            int(_truth(self.armijo_c1_adapt) is True),
            _number(self.armijo_c1_min),
            _number(self.armijo_c1_max),
            _crc(self.eta_choice),
            _number(self.eta_constant),
            _number(self.eta_initial),
            _number(self.krylov_maxiter),
            _number(getattr(inner, "_base_restart", -1)),
            _number(getattr(inner, "_max_restart", -1)),
            -1.0 if stall is None else _number(stall),
            -1.0 if eps is None else _number(eps),
            int(self.jac_vec_product_user is not None),
            int(self.jac_vec_product_masked_user is not None),
            int(_truth(self.reevaluate_before_retry) is True),
            int(self._tangent_assembler is not None),
            _crc(f"{self._tangent_freq[0]}:{self._tangent_freq[1]}"),
            _crc(f"{self._precond_freq[0]}:{self._precond_freq[1]}"),
            _crc(precond_kind),
            int(getattr(self, "direction_observer", None) is not None),
            int(self._residual_scale is not None),
            _number(self.residual_floor_factor),
            _number(self._flag_count()),
            int(_truth(self._retry_flagged_trials) is True),
            _number(max_iters),
            _number(tol),
            _crc(str(self.dtype)),
            _crc(str(ti.lang.impl.get_runtime().default_fp)),
            _crc(str(self._reduce_dtype)),
            _crc(what),
            int(_truth(assemble_tangent) is True),
        )

    def _flag_count(self) -> int:
        try:
            return len(self._residual_failure_flags)
        except Exception:
            return -1

    def _effective_preconditioner(self):
        """The preconditioner the inner solves apply: ``self.preconditioner``, else the one
        installed on the inner solver (``step`` passes ``None`` through, and the inner
        solver then applies its own). Exactly :class:`IdentityPreconditioner` (which GMRES
        installs for ``None``) counts as none, as in the inner solver's own agreement."""
        precond = self.preconditioner
        if precond is None:
            precond = getattr(self.linear_solver, "_precond", None)
        return None if type(precond) is IdentityPreconditioner else precond

    def _several_rank_admission(
        self, entry: str | None, max_iters=0, tol=0.0, switches=()
    ) -> Exception | None:
        """This rank's admission error on more than one rank, read from the state the
        solve will use (``entry``: ``None`` for an admitted entry point, else the refused one).

        Refused by name (not qualified): the entry point; an inner solver other than the
        instance this solver built by ``method``, or not on this space; ``method`` changed
        since that build; a preconditioner whose apply is neither pointwise nor exchanges its ghosts, any with
        MINRES, or
        one set on the inner solver only; and the rest of :attr:`SEVERAL_RANKS_ENVELOPE`. Invalid: a missing or
        uncallable residual or registered callback; an unknown ``method``, ``ls_interp`` or
        ``eta_choice``; a bad stall ratio, floor factor or restart pair; a value of the wrong
        type for any option or for ``max_iters`` and ``tol`` (an integer where ``range``
        takes it, a real number where arithmetic does, a truth value that ``bool`` cannot
        give) or for the ``switches`` (``(name, value)`` truth values of the entry point);
        failure flags that are not a sequence of integer scalar fields (or ``None``), or
        more than the space has slots for; and what the constructor could not use. Every
        problem is named in one ``ValueError``; nothing here raises or makes a collective.
        """
        unqualified = [] if entry is None else [entry]
        invalid = list(self._construction_problems)
        inner = self.linear_solver
        if inner is None or inner is not self._method_built_inner:
            unqualified.append("an injected or replaced linear_solver")
        elif getattr(inner, "space", None) is not self.space:
            unqualified.append("an inner solver on another space")
        method = _safe_repr(self.method)
        if not _one_of(self.method, KRYLOV_METHODS):
            invalid.append(f"method={method} (one of {', '.join(KRYLOV_METHODS)})")
        elif self._method_built_for is not None and self.method != self._method_built_for:
            invalid.append(
                f"method={method} (the inner solver was built for {self._method_built_for!r})"
            )
        if self.preconditioner is not None:
            identity = type(self.preconditioner) is IdentityPreconditioner
            kind = type(self.preconditioner).__name__
            if not (
                has_pointwise_apply(self.preconditioner) or exchanges_ghosts(self.preconditioner)
            ):
                unqualified.append(
                    f"the preconditioner {kind}, whose apply is neither pointwise nor exchanges "
                    "its ghosts,"
                )
            elif self.method == "minres" and not identity:
                unqualified.append(f"method='minres' with the preconditioner {kind}")
        elif self._effective_preconditioner() is not None:
            unqualified.append("a preconditioner set on the inner solver")
        if self.jac_vec_product_masked_user is not None:
            unqualified.append("masked_apply (a user masked Jacobian-vector product)")
        flags = self._residual_failure_flags
        if not isinstance(flags, (tuple, list)) or not all(
            f is None
            or (
                _is_taichi_field(f)
                and _is_scalar_field(f)
                and tuple(f.shape) == ()
                and _dtype_kind(f.dtype) in ("i", "u")
            )
            for f in flags
        ):
            invalid.append("failure flags (a sequence of 0-d integer fields or None)")
        else:
            if len(flags) > getattr(self.space, "_num_flags", len(flags)):
                invalid.append(f"{len(flags)} failure flags (more than the space's slots)")
            if flags and self.jac_vec_product_user is None:
                unqualified.append("failure flags with the built-in finite-difference product")
        if getattr(self, "direction_observer", None) is not None:
            unqualified.append("direction_observer")
        window = _as_index(self.ls_nonmonotone_M)
        if window is None:
            invalid.append(f"ls_nonmonotone_M={_safe_repr(self.ls_nonmonotone_M)} (an integer)")
        elif window != 1:
            unqualified.append(f"ls_nonmonotone_M={window}")
        adapt = _truth(self.armijo_c1_adapt)
        if adapt is None:
            invalid.append(f"armijo_c1_adapt={_safe_repr(self.armijo_c1_adapt)} (a truth value)")
        elif adapt:
            unqualified.append("armijo_c1_adapt=True")
        for label, dtype in (
            ("dtype", self.dtype),
            ("default_fp", ti.lang.impl.get_runtime().default_fp),
            ("reduction dtype", self._reduce_dtype),
        ):
            if dtype != ti.f64:
                unqualified.append(f"{label} {dtype}")

        if not callable(self._eval_residual):
            invalid.append("the residual callback is missing or not callable (set_residual)")
        for label, callback in (
            ("the Jacobian-vector product", self.jac_vec_product_user),
            ("the residual scale", self._residual_scale),
            ("the tangent assembler", self._tangent_assembler),
        ):
            if callback is not None and not callable(callback):
                invalid.append(f"{label} is not callable")
        if not _one_of(self.ls_interp, LS_INTERP_CHOICES):
            invalid.append(
                f"ls_interp={_safe_repr(self.ls_interp)} (one of {', '.join(LS_INTERP_CHOICES)})"
            )
        if not _one_of(self.eta_choice, ETA_CHOICES):
            invalid.append(
                f"eta_choice={_safe_repr(self.eta_choice)} (one of {', '.join(ETA_CHOICES)})"
            )
        stall, factor = self.krylov_stall_ratio, self.residual_floor_factor
        for problem in (
            _stall_ratio_problem(stall)
            or (
                None
                if stall is None or isinstance(stall, numbers.Real)
                else "krylov_stall_ratio (a real number)"
            ),
            _floor_factor_problem(factor)
            or (
                None
                if isinstance(factor, numbers.Real)
                else "residual_floor_factor (a real number)"
            ),
            _restart_problem(self.krylov_restart, self.krylov_restart_max),
        ):
            if problem is not None:
                invalid.append(problem)
        # The other values the solve computes with: of the type it needs, so no rank raises
        # alone where its peers go on (a NaN or an infinity is compared bit for bit by the
        # agreement and then behaves on every rank as in a serial solve).
        for label, value in (
            ("max_ls_iters", self.max_ls_iters),
            ("krylov_maxiter", self.krylov_maxiter),
            ("max_iters", max_iters),
        ):
            if _as_index(value) is None:
                invalid.append(f"{label}={_safe_repr(value)} (an integer)")
        for label, value in (
            ("armijo_c1", self.armijo_c1),
            ("armijo_rho", self.armijo_rho),
            ("armijo_c1_min", self.armijo_c1_min),
            ("armijo_c1_max", self.armijo_c1_max),
            ("eta_constant", self.eta_constant),
            ("eta_initial", self.eta_initial),
            ("tol", tol),
        ):
            if not isinstance(value, numbers.Real):
                invalid.append(f"{label}={_safe_repr(value)} (a real number)")
        eps = self.finite_diff_epsilon
        if eps is not None and not (
            isinstance(eps, numbers.Real) and math.isfinite(eps) and eps > 0.0
        ):
            invalid.append(f"finite_diff_epsilon={_safe_repr(eps)} (finite and positive, or None)")
        for label, value in (
            ("line_search", self.use_line_search),
            ("reevaluate_before_retry", self.reevaluate_before_retry),
            *switches,
        ):
            if _truth(value) is None:
                invalid.append(f"{label}={_safe_repr(value)} (a truth value)")

        owner = type(self).__name__
        parts = []
        if unqualified:
            parts.append(f"{', '.join(unqualified)} is not qualified on several ranks")
        if invalid:
            parts.append("invalid: " + "; ".join(invalid))
        return ValueError(f"{owner}: " + "; ".join(parts)) if parts else None

    def _wrong_field(self, **fields) -> Exception | None:
        """On more than one rank, why one of ``fields`` does not fit the solver's layout and dtype."""
        if self._distributed:
            try:
                for name, field in fields.items():
                    require_operand(name, field, self.layout, self.dtype)
            except Exception as exc:
                return exc
        return None

    def _agree_newton(
        self,
        max_iters: int,
        tol: float,
        what: str,
        *,
        error: Exception | None = None,
        entry: str | None = None,
        switches: tuple = (),
        assemble_tangent: Any = True,
    ) -> None:
        """One collective before the first residual evaluation: the ranks compare
        :meth:`_newton_signature` and their admission errors (see
        ``CollectiveSpace.agree``): the construction error kept for the agreement, else
        ``error`` (the entry point's own), else, on more than one rank,
        :meth:`_several_rank_admission` (``entry`` names a refused entry point).

        A mismatch or a local error raises ``CollectiveFailure`` on every rank. On one
        rank no provider call is made, nothing is narrowed and only a local error is
        raised.

        On more than one rank nothing here raises on this rank alone: once its admission
        has failed, the signature is a fixed one of the same width (the agreement fails on
        every rank whatever it carries), and a failure to read the admission or the
        signature becomes this rank's admission error.
        """
        if self._deferred_error is not None:
            error = self._deferred_error
        if error is None and self._distributed:
            try:
                error = self._several_rank_admission(entry, max_iters, tol, switches)
            except Exception as exc:
                error = ValueError(
                    f"{type(self).__name__}: invalid: the admission could not be read "
                    f"({type(exc).__name__})"
                )
        signature = None
        if not (self._distributed and error is not None):
            try:
                signature = self._newton_signature(max_iters, tol, what, assemble_tangent)
            except Exception as exc:
                if not self._distributed:
                    raise
                error = ValueError(
                    f"{type(self).__name__}: invalid: the agreement could not be built "
                    f"({type(exc).__name__})"
                )
        if signature is None:
            signature = (0.0,) * len(self.NEWTON_SIGNATURE)
        self.space.agree(signature, error=error, names=self.NEWTON_SIGNATURE, what=what)

    def _krylov_stalled(self, info: int, krylov_res: float, F_norm: float) -> bool:
        """Whether the last inner solve stalled (``info == 1``, residual above ratio) with headroom left."""
        ratio = self.krylov_stall_ratio
        if ratio is None or int(info) != 1:
            return False
        if not hasattr(self.linear_solver, "escalate_restart"):
            return False
        krylov_res = float(krylov_res)
        if not (math.isfinite(krylov_res) and math.isfinite(F_norm)):
            return False
        if krylov_res <= ratio * F_norm:
            return False
        return bool(self.linear_solver.can_escalate_restart())

    def _residual_floor_reached(self, diags: dict[str, Any]) -> tuple[float, float] | None:
        """``(floor, S)`` when the last iteration ended at the round-off floor, else ``None``.

        A rejected line search leaves the last trial residual in ``F``; it is re-evaluated at
        ``x`` first, so ``F`` and the scale belong to the returned iterate.
        """
        if self._residual_scale is None:
            return None
        if int(diags.get("krylov_info", 1)) != 0 or diags.get("zero_direction", False):
            return None
        F_new = float(diags["F_norm"])
        if not F_new >= _FLOOR_PROGRESS_RATIO * float(diags["F_norm_old"]):
            return None
        if diags["alpha"] == 0.0:
            self._eval_F()
        scale = self._residual_scale_value()
        if not (math.isfinite(scale) and scale >= 0.0):
            return None
        floor = self.residual_floor_factor * machine_epsilon(self.dtype) * scale
        if F_new <= floor:
            return floor, scale
        return None

    def solve(
        self,
        x,
        F,
        max_iters: int = 50,
        tol: float = 1e-8,
        verbose: bool = False,
        collect_history: bool = False,
    ) -> dict[str, Any]:
        """Solve ``F(x) = 0`` from ``x`` (updated in place).

        Returns:
            dict with ``status`` (``'converged'``, ``'max_iters'``, ``'failed'``,
            ``'stagnated'``, ``'diverged'``), ``iters``, ``F_norm``, ``total_krylov_iters``,
            ``last_step``, ``linear_work`` and, with ``collect_history``, ``history``.
            ``krylov_cap_hits`` counts the Newton iterations whose inner solve stopped at
            its iteration cap (``krylov_info == 1``, ``krylov_maxiter`` iterations of
            ``krylov_method``) without meeting the forcing-term target ``eta * ||F||``; such
            a step is still taken as an inexact Newton direction.
            ``'failed'`` carries a ``reason``: the line search found no step above the
            resolution of ``x`` that lowers ``||F||``, or the inner solve returned a null or
            non-finite direction above tolerance (a Krylov breakdown, or a below-resolution
            step from an unconverged inner solve that did not lower ``||F||``), or the
            preconditioner's assembly raised ``NonfiniteOperator`` (reason ``'nonfinite
            operator: ...'``). Each would otherwise repeat the same iteration to
            ``max_iters`` or stop the run; ``x`` is left at the last accepted iterate. ``'stagnated'``: the below-resolution step of a converged inner
            solve did not lower ``||F||``, which is at its round-off floor above ``tol``.
            ``'converged_at_floor'`` (only with :meth:`set_residual_scale`): ``||F||`` is
            above ``tol`` but at or below the round-off floor and the last iteration made no
            progress; the result adds ``reason``, ``residual_floor``, ``residual_scale`` and
            ``residual_floor_factor``. It is checked before ``'stagnated'`` and ``'failed'``,
            and ``x`` and ``F`` hold the last accepted iterate and its residual.

        Raises:
            RuntimeError: called from a callback of this solver while it runs (reentry);
                nothing has been touched.
        """
        self._enter("solve")
        try:
            return self._solve(x, F, max_iters, tol, verbose, collect_history)
        finally:
            self._running = None

    def _solve(self, x, F, max_iters, tol, verbose, collect_history) -> dict[str, Any]:
        if self.space is not None:
            # First, before finalize(), the restart reset or any residual evaluation: the
            # admission reads the state this solve will use.
            self._agree_newton(
                max_iters,
                tol,
                "NewtonKrylov.solve",
                error=self._wrong_field(x=x, F=F),
                switches=(("verbose", verbose), ("collect_history", collect_history)),
            )
        self.x = x
        self.F = F
        self.jvp_calls = 0
        self.residual_evaluations = 0

        self.finalize()
        self.linear_solver.finalize()

        # Restart escalations ratchet within a solve() but must not leak into the next.
        if hasattr(self.linear_solver, "reset_effective_restart"):
            self.linear_solver.reset_effective_restart()

        self._step_idx += 1

        self._F_norm_old = float("inf")
        self._eta_old = (
            self.eta_initial if self.eta_choice == "eisenstat_walker" else self.eta_constant
        )
        self._tol_current = tol
        self._F_history = []
        if self.armijo_c1_adapt:
            self.armijo_c1 = self._armijo_c1_initial

        total_krylov_iters = 0
        diagnostics = {
            "last_step": None,
            "linear_work": _empty_gmres_work(),
            "krylov_cap_hits": 0,
            "krylov_maxiter": int(self.krylov_maxiter),
            "krylov_method": str(self.method),
        }
        if collect_history:
            diagnostics["history"] = []

        try:
            for i in range(max_iters):
                try:
                    # The instance attribute, which an application may wrap; the token marks
                    # this one call as the loop's own and is cleared before any other code of
                    # the loop (the scale callback included) runs.
                    self._loop_step_token = True
                    try:
                        diags = self.step(x, F, iter_idx=i, step_idx=self._step_idx)
                    finally:
                        self._loop_step_token = False
                except NonfiniteOperator as error:
                    # The linearization at x cannot be preconditioned: a failed solve, as a
                    # nonfinite direction would be, which a smaller step may cure. Only one rank
                    # gets here: the preconditioners admitted on more ranks do not raise
                    # it. One that does would have to agree on it right after assemble(),
                    # before the inner solve.
                    reason = f"nonfinite operator: {error}"
                    if verbose:
                        print(f"Newton iteration {i} stopped: {reason}")
                    return {
                        "status": "failed",
                        "reason": reason,
                        **diagnostics,
                        "iters": i + 1,
                        "F_norm": self.norm2(F),
                        "total_krylov_iters": total_krylov_iters,
                    }
                diagnostics["last_step"] = dict(diags)
                _accumulate_gmres_work(diagnostics["linear_work"], diags.get("linear_work"))
                if collect_history:
                    diagnostics["history"].append(dict(diags))

                F_norm = diags["F_norm"]
                total_krylov_iters += diags["krylov_iters"]
                if int(diags.get("krylov_info", 0)) == 1:
                    diagnostics["krylov_cap_hits"] += 1

                if verbose:
                    print(
                        f"Newton iter {i}: ||F|| = {F_norm:.6e}, "
                        f"alpha = {diags['alpha']:.4e}, "
                        f"eta = {diags['eta']:.4e}, "
                        f"Krylov iters = {diags['krylov_iters']}"
                    )

                if F_norm < tol:
                    if verbose:
                        print(f"Converged in {i + 1} iterations")
                    return {
                        "status": "converged",
                        **diagnostics,
                        "iters": i + 1,
                        "F_norm": F_norm,
                        "total_krylov_iters": total_krylov_iters,
                    }

                at_floor = self._residual_floor_reached(diags)
                if at_floor is not None:
                    floor, scale = at_floor
                    reason = (
                        f"converged at the round-off floor: ||F|| = {F_norm:.6e} <= floor = "
                        f"{floor:.6e} (C = {self.residual_floor_factor:g}, S = {scale:.6e}) "
                        f"with no progress in the last iteration, tol = {tol:.6e}"
                    )
                    if verbose:
                        print(f"Newton iteration {i} stopped: {reason}")
                    return {
                        "status": "converged_at_floor",
                        "reason": reason,
                        "residual_floor": floor,
                        "residual_scale": scale,
                        "residual_floor_factor": self.residual_floor_factor,
                        **diagnostics,
                        "iters": i + 1,
                        "F_norm": F_norm,
                        "total_krylov_iters": total_krylov_iters,
                    }

                if diags.get("stagnated", False):
                    reason = (
                        "stagnated: a Newton step at the resolution of x did not lower "
                        f"||F|| = {F_norm:.6e} (its round-off floor, tol = {tol:.6e})"
                    )
                    if verbose:
                        print(f"Newton iteration {i} stopped: {reason}")
                    return {
                        "status": "stagnated",
                        "reason": reason,
                        **diagnostics,
                        "iters": i + 1,
                        "F_norm": F_norm,
                        "total_krylov_iters": total_krylov_iters,
                    }

                if diags["alpha"] == 0.0:
                    if diags.get("direct_failure", 0):
                        reason = (
                            "no usable Newton direction: the direct inner solve failed "
                            f"(info={diags['direct_failure']}, 2 = no solution, "
                            "5 = residual check failed) "
                            f"at ||F|| = {F_norm:.6e} above tol = {tol:.6e}"
                        )
                    elif diags.get("zero_direction", False):
                        reason = (
                            "no usable Newton direction: the linear solve returned a null, "
                            "non-finite or unconverged below-resolution step "
                            f"(krylov_info={diags['krylov_info']}, 2 = breakdown, 1 = cap) "
                            f"at ||F|| = {F_norm:.6e} above tol = {tol:.6e}"
                        )
                    else:
                        reason = "line search failed to reduce ||F||"
                    if verbose:
                        print(f"Newton iteration {i} stopped: {reason}")
                    return {
                        "status": "failed",
                        "reason": reason,
                        **diagnostics,
                        "iters": i + 1,
                        "F_norm": F_norm,
                        "total_krylov_iters": total_krylov_iters,
                    }

                if F_norm > 1e10:
                    if verbose:
                        print(f"Diverged at iteration {i}")
                    return {
                        "status": "diverged",
                        **diagnostics,
                        "iters": i + 1,
                        "F_norm": F_norm,
                        "total_krylov_iters": total_krylov_iters,
                    }

            F_norm = self._residual_norm(F)
            return {
                "status": "max_iters",
                **diagnostics,
                "iters": max_iters,
                "F_norm": F_norm,
                "total_krylov_iters": total_krylov_iters,
            }
        finally:
            self._tol_current = None
