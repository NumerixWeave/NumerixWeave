"""Reduction provider protocol: how a solver sums its scalars across ranks.

A solver that runs on one piece of a domain decomposition computes its inner products over
the entries it owns. :class:`ReductionProvider` is the seam that turns those local values
into global ones. tisolvers defines the protocol and the serial identity
(:data:`SERIAL_REDUCTIONS`) and never imports an implementation: a distributed library
implements the protocol structurally (``tidist.reductions.CommReductions``), and the
application, the only member that sees both libraries, passes the instance to the solver
(``MINRESSolver(layout, dtype=..., reductions=ctx.reductions)``).

Contract
    * Every method except :meth:`ReductionProvider.world_size` is a collective: every rank
      calls it, in the same program order, with values of the same length.
    * Every result is bitwise identical on every rank. Solvers branch on these values
      (convergence, breakdown, non-finite checks), and identical results are what make every
      rank take the same branch. A plain floating-point Allreduce does not promise this; an
      allgather followed by the same fold in rank order on every rank does.
    * With ``world_size() == 1`` every method is the identity. Solvers rely on this and do
      not call the provider at all on one rank, so the serial path has no extra host
      synchronization or allocation.
    * Float values are Python floats, reduced in float64.

Device route (optional)
    A provider may also have two methods that are not part of the protocol.
    ``reduces_on_device()`` says, the same on every rank, that ``reduce_lanes`` and
    ``reduce_scalars`` keep the values of Taichi fields on the device.
    ``reduce_scalars(fields, op)`` reduces a tuple of 0-d fields of one dtype in place, in one
    collective. Both must give the bits that the host methods give. Where
    :func:`reduces_on_device` holds, a solver reduces what its kernels wrote in its fields and
    reads only what a decision on the host needs; the host methods then carry only values that
    are on the host already. A provider without these methods is used through the host.

Rank (optional)
    ``rank()`` gives the number of this rank, from 0; it is not a collective. The solvers that
    fill a pseudo-random vector from local indices (FISTA, PDAS-CG and the hybrid) need it on
    more than one rank, and refuse a provider without it (see :func:`provider_rank`).

Which solvers accept a provider with more than one rank
    Only those whose every reduction site, and every decision taken on a reduced value,
    goes through the provider: :class:`~tisolvers.linear.minres.MINRESSolver` with the
    identity preconditioner, given ``reductions=`` (fields without ghosts) or a
    ``space=`` (:class:`CollectiveSpace`, owned entries only), and
    :class:`~tisolvers.linear.cg_pcg.CGPCGSolver`,
    :class:`~tisolvers.linear.bicgstab.BiCGSTABSolver` and
    :class:`~tisolvers.linear.gmres.GMRESSolver` given a ``space=``, with their host
    recurrence (GMRES: its host small solve) and a preconditioner whose apply is pointwise
    (identity, diagonal, block Jacobi), :class:`~tisolvers.linear.fgmres.FGMRESSolver`
    given a ``space=``, and :class:`~tisolvers.nonlinear.newton_krylov.NewtonKrylov`
    given a ``space=``, which builds its inner Krylov solver on the same space and
    refuses by name, at its first agreement, what lies outside its several-rank envelope,
    the damage solvers of :mod:`tisolvers.damage` (FISTA, PDAS-CG, PDAS-VI and the
    hybrid) given a ``space=``, the energy minimisers
    :class:`~tisolvers.nonlinear.fr_ncg.FRNCGOptimizer`,
    :class:`~tisolvers.nonlinear.lbfgs_adapt.LBFGSAdapter` and
    :class:`~tisolvers.nonlinear.lbfgs_box.LBFGSBoxAdapter` given a ``space=``, with the
    host history, the Anderson mixers and fixed point of :mod:`tisolvers.nonlinear` given a
    ``space=``, and :class:`~tisolvers.nonlinear.bound_trust_region.BoundTrustRegion` on
    vectors built with ``collective=``.
    Every other
    solver refuses such a provider, or a
    space, at construction with :class:`DistributedReductionsUnsupported` (fail closed),
    because a reduction left rank-local would silently compute a wrong answer or let ranks
    take different branches.

Layout-aware reductions
    :class:`CollectiveSpace` combines a field layout, the set of entries this rank owns and
    a provider into the global dot, norms, Gram matrices, weighted means and sizes that a
    distributed solver needs. Ghost and replicated entries are stored on several ranks but
    owned by one, so every global quantity counts each entry exactly once.
"""

import math
import operator
import struct
import zlib
from typing import Any, Protocol, runtime_checkable

import numpy as np
import taichi as ti

from .backend import resolve_reduce_dtype
from .layout import float_dtype
from .partials import (
    GRAM_SIGNATURE_LANES,
    InvalidResidual,
    OwnedPartialsMixin,
    _tag_invalid_norm,
)
from .snode_trees import finalize_tree

__all__ = [
    "SERIAL_REDUCTIONS",
    "CollectiveFailure",
    "CollectiveSpace",
    "DistributedReductionsUnsupported",
    "ReductionProvider",
    "SerialReductions",
    "admit_space",
    "agree_solve_options",
    "gram_signature_exact",
    "is_distributed",
    "provider_rank",
    "reduces_on_device",
    "refuse_distributed_inner_solver",
    "refuse_distributed_solver",
    "resolve_reductions",
]


#: The ``op`` values of :meth:`ReductionProvider.reduce_lanes`.
_LANE_OPS = ("sum", "min", "max", "or")
#: :meth:`ReductionProvider.or_bits` takes values in ``[0, 2**63)`` (an int64 lane).
_BITS_LIMIT = 1 << 63


@runtime_checkable
class ReductionProvider(Protocol):
    """Global reductions of rank-local values; results bitwise identical on every rank.

    The protocol has methods only: ``typing.Protocol`` data attributes are invisible to
    ``isinstance`` checks on a runtime-checkable protocol, ``hasattr`` and ``dir``.
    """

    def world_size(self) -> int:
        """Number of ranks taking part in every collective (1 for a serial run)."""
        ...

    def sum_floats(self, values: tuple[float, ...]) -> tuple[float, ...]:
        """Element-wise sum over the ranks; the same tuple on every rank."""
        ...

    def max_floats(self, values: tuple[float, ...]) -> tuple[float, ...]:
        """Element-wise maximum over the ranks; the same tuple on every rank."""
        ...

    def min_floats(self, values: tuple[float, ...]) -> tuple[float, ...]:
        """Element-wise minimum over the ranks; the same tuple on every rank."""
        ...

    def or_bits(self, value: int) -> int:
        """Bitwise OR over the ranks of a non-negative integer; the same on every rank."""
        ...

    def reduce_lanes(self, field: Any, lanes: int, op: str) -> None:
        """Reduce the first ``lanes`` entries of a 1-D field over the ranks, in place.

        ``op`` is ``"sum"``, ``"min"``, ``"max"`` or ``"or"`` (integer fields). After the
        call the reduced entries hold the same values on every rank.
        """
        ...


class SerialReductions:
    """The one-rank identity provider: every reduction returns its input.

    ``sum_floats`` and friends return the input converted to a tuple of floats, so a float
    passes through bitwise unchanged. ``reduce_lanes`` leaves the field untouched.
    ``or_bits`` and ``reduce_lanes`` check their arguments as a multi-rank provider does
    (``tidist.reductions.CommReductions``), so a wrong argument fails on one rank too.
    """

    def __repr__(self) -> str:
        return "SERIAL_REDUCTIONS"

    def world_size(self) -> int:
        """Always 1."""
        return 1

    def sum_floats(self, values: tuple[float, ...]) -> tuple[float, ...]:
        """Identity."""
        return tuple(float(v) for v in values)

    def max_floats(self, values: tuple[float, ...]) -> tuple[float, ...]:
        """Identity."""
        return tuple(float(v) for v in values)

    def min_floats(self, values: tuple[float, ...]) -> tuple[float, ...]:
        """Identity."""
        return tuple(float(v) for v in values)

    def or_bits(self, value: int) -> int:
        """Identity on a non-negative integer below ``2**63``.

        Raises:
            TypeError: ``value`` is not an integer.
            ValueError: ``value`` is negative or does not fit in 63 bits.
        """
        if isinstance(value, float):
            raise TypeError(f"or_bits takes an integer, got {value!r}")
        bits = operator.index(value)
        if not 0 <= bits < _BITS_LIMIT:
            raise ValueError(f"or_bits takes a value in [0, 2**63), got {bits}")
        return bits

    def reduce_lanes(self, field: Any, lanes: int, op: str) -> None:
        """No-op: one rank already holds the global values.

        Checks the field without copying it to the host: a vector or matrix field is
        refused by its type, the dtype by its kind.

        Raises:
            ValueError: unknown ``op``, a field that is not a 1-D scalar field, or
                ``lanes`` outside ``[0, field.shape[0]]``.
            TypeError: a non-integer ``lanes``, a field that is neither float nor
                integer, or ``"or"`` on a float field.
        """
        if op not in _LANE_OPS:
            raise ValueError(f"unknown reduction op {op!r}; expected one of {_LANE_OPS}")
        if isinstance(lanes, (bool, float)):
            raise TypeError(f"lanes must be an int, got {lanes!r}")
        lanes = operator.index(lanes)
        shape = tuple(field.shape)
        if len(shape) != 1 or (_is_taichi_field(field) and not _is_scalar_field(field)):
            raise ValueError(f"reduce_lanes needs a 1-D scalar field, got shape {shape}")
        if not 0 <= lanes <= shape[0]:
            raise ValueError(f"lanes must be in [0, {shape[0]}], got {lanes}")
        kind = _dtype_kind(field.dtype)
        if kind not in ("f", "i", "u"):
            raise TypeError(f"reduce_lanes needs a float or integer field, got {field.dtype}")
        if op == "or" and kind == "f":
            raise TypeError(f"'or' needs an integer field, got {field.dtype}")
        return None


SERIAL_REDUCTIONS: ReductionProvider = SerialReductions()
"""Shared identity provider; the default of every solver's ``reductions`` argument."""


class DistributedReductionsUnsupported(NotImplementedError):
    """A solver or option whose reductions are not routed was given more than one rank."""


def is_distributed(reductions: ReductionProvider) -> bool:
    """True if ``reductions`` spans more than one rank."""
    return reductions.world_size() > 1


def reduces_on_device(reductions: ReductionProvider) -> bool:
    """True if ``reductions`` spans more than one rank and reduces Taichi fields on the device
    (see "Device route" in the module docstring)."""
    probe = getattr(reductions, "reduces_on_device", None)
    return probe is not None and is_distributed(reductions) and bool(probe())


def provider_rank(reductions: ReductionProvider) -> int | None:
    """The number of this rank, or ``None`` if the provider has no ``rank()``."""
    probe = getattr(reductions, "rank", None)
    return int(probe()) if callable(probe) else None


def resolve_reductions(
    reductions: ReductionProvider | None,
    *,
    solver: str,
    routed: bool,
) -> ReductionProvider:
    """Validate a solver's ``reductions`` argument and return the provider to use.

    Args:
        reductions: the caller's provider, or ``None`` for :data:`SERIAL_REDUCTIONS`.
        solver: the solver's name, for the error message.
        routed: whether every reduction site of this solver goes through the provider.

    Returns:
        ``reductions``, or :data:`SERIAL_REDUCTIONS` when it is ``None``.

    Raises:
        TypeError: ``reductions`` does not implement :class:`ReductionProvider`.
        ValueError: ``world_size()`` is not a positive int.
        DistributedReductionsUnsupported: ``world_size() > 1`` and ``routed`` is false.
    """
    if reductions is None:
        return SERIAL_REDUCTIONS
    if not isinstance(reductions, ReductionProvider):
        raise TypeError(
            f"{solver}: reductions must implement tisolvers.utils.collective."
            f"ReductionProvider, got {type(reductions).__name__}"
        )
    size = reductions.world_size()
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError(f"{solver}: reductions.world_size() must be an int >= 1, got {size!r}")
    if size > 1 and not routed:
        refuse_distributed_solver(solver, size)
    return reductions


def refuse_distributed_solver(solver: str, world_size: int, detail: str = "") -> None:
    """Raise :class:`DistributedReductionsUnsupported` for ``solver`` on ``world_size`` ranks."""
    reason = detail or "its global reductions are not routed through the reduction provider"
    raise DistributedReductionsUnsupported(
        f"{solver} cannot run on {world_size} ranks: {reason}. Distributed solves are "
        "qualified for MINRESSolver with the identity preconditioner and, through a "
        "CollectiveSpace (space=), for CGPCGSolver, BiCGSTABSolver, the three GMRES "
        "classes and FGMRESSolver with a pointwise preconditioner, NewtonKrylov "
        "with an inner Krylov solver it builds on the same space, the damage solvers "
        "FISTASolver, PDASCGSolver, PDASVISolver and HybridDamageSolver, FRNCGOptimizer, "
        "LBFGSAdapter and LBFGSBoxAdapter with the host history, AndersonMixer, "
        "TensorAndersonMixer and SafeguardedAndersonFixedPoint, and for BoundTrustRegion on "
        "vectors with collective=; pass reductions=None (or a one-rank provider) to run this "
        "solver serially."
    )


def refuse_distributed_inner_solver(owner: str, inner: Any) -> None:
    """Refuse an injected inner solver whose provider spans more than one rank.

    Without a space of its own an outer solver (Newton, arc length, PDAS) computes its norms
    rank-locally, so it cannot drive a distributed inner solve even when the inner solver
    itself is routed.
    """
    provider = getattr(inner, "reductions", None)
    if provider is not None and is_distributed(provider):
        refuse_distributed_solver(
            owner,
            provider.world_size(),
            f"its injected inner solver {type(inner).__name__} spans "
            f"{provider.world_size()} ranks, but {owner}'s own reductions are rank-local",
        )


# ---------------------------------------------------------------------------
# Layout-aware collective algebra.
# ---------------------------------------------------------------------------

#: Attributes :class:`CollectiveSpace` always reads from its ``layout`` argument; it also
#: reads ``vec_dim`` for a vector and ``mat_dim`` for a matrix layout.
LAYOUT_ATTRIBUTES = ("ndim", "dims", "kind")
_KIND_CODES = {"scalar": 0, "vector": 1, "matrix": 2}
_NORM_KINDS = ("l2", "inf")
#: Local grid points are indexed with i32 in the partial kernels.
_INDEX_LIMIT = 2**31
#: Upper bound of ``lanes``: the partial bank holds ``lanes`` rows of up to 4096 slots.
_MAX_LANES = 128
#: Upper bound of ``flags``; each slot is one float lane of the checked-norm reduction.
_MAX_FLAGS = 1024


class CollectiveFailure(RuntimeError):
    """A collective decision failed; raised on every rank from the same reduced values."""


def _dtype_kind(dtype: Any) -> str:
    """NumPy kind letter (``"f"``, ``"i"``, ``"u"``, ...) of a Taichi or NumPy dtype."""
    try:
        return np.dtype(dtype).kind
    except TypeError:
        pass
    try:
        from taichi.lang.util import to_numpy_type

        return np.dtype(to_numpy_type(dtype)).kind
    except Exception:
        return "?"


def _is_taichi_field(value: Any) -> bool:
    from taichi.lang.field import Field

    return isinstance(value, Field)


def _is_scalar_field(value: Any) -> bool:
    from taichi.lang.field import ScalarField

    return isinstance(value, ScalarField)


def _field_components(field: Any) -> int:
    """Scalars per grid point of a Taichi field; 0 for anything else."""
    if _is_scalar_field(field):
        return 1
    if _is_taichi_field(field) and hasattr(field, "n"):
        return int(field.n) * int(getattr(field, "m", 1) or 1)
    return 0


def _field_component_shape(field: Any) -> tuple[int, ...] | None:
    """``()`` for a scalar field, ``(n,)`` for a vector and ``(n, m)`` for a matrix field; None
    for anything else."""
    if _is_scalar_field(field):
        return ()
    if _is_taichi_field(field) and hasattr(field, "n"):
        return (int(field.n), int(field.m))[: field.ndim]
    return None


def require_operand(name: str, field: Any, layout: Any, dtype: Any = None) -> None:
    """Raise ``ValueError`` unless ``field`` is a Taichi field with the dims, kind and components
    of ``layout`` and, where ``dtype`` is given, that float type.

    A vector field of one component is not a scalar field, and an ``n x 1`` matrix field is not
    a vector field, although both have the number of entries of the right one. A kernel takes
    either float type and refuses neither, but one narrower than the solver's rounds what is
    stored in it, and a wider one is rounded in the solver's own fields.
    """
    dims = tuple(layout.dims)
    components = {
        "scalar": (),
        "vector": (layout.vec_dim,),
        "matrix": (layout.mat_dim, layout.mat_dim),
    }[layout.kind]
    if _field_component_shape(field) != components or tuple(field.shape) != dims:
        raise ValueError(
            f"{name} must be a Taichi field with the solver's dims {dims}, kind {layout.kind} "
            f"and component shape {components}"
        )
    if dtype is None:
        return
    try:
        same = float_dtype(field.dtype) == float_dtype(dtype)
    except TypeError:
        same = False
    if not same:
        raise ValueError(f"{name} must have the solver's dtype {dtype}, not {field.dtype}")


def _owned_box(bounds: Any, dims: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate ``((lo, hi), ...)`` against ``dims`` and return the ``lo`` and ``hi`` tuples."""
    try:
        pairs = [tuple(pair) for pair in bounds]
    except TypeError as exc:
        raise TypeError(
            "owned_mask_or_bounds must be None, a mask (NumPy array or Taichi integer field) "
            f"or one (lo, hi) pair per axis; got {type(bounds).__name__}"
        ) from exc
    if len(pairs) != len(dims) or any(len(pair) != 2 for pair in pairs):
        raise ValueError(f"owned bounds need one (lo, hi) pair per axis of {dims}, got {bounds!r}")
    lo, hi = [], []
    for axis, (a, b) in enumerate(pairs):
        if isinstance(a, (bool, float)) or isinstance(b, (bool, float)):
            raise TypeError(f"owned bounds must be integers, got {pairs[axis]!r} on axis {axis}")
        a, b = operator.index(a), operator.index(b)
        if not 0 <= a <= b <= dims[axis]:
            raise ValueError(
                f"owned bounds {pairs[axis]!r} on axis {axis} must satisfy "
                f"0 <= lo <= hi <= {dims[axis]}"
            )
        lo.append(a)
        hi.append(b)
    return tuple(lo), tuple(hi)


def gram_signature_exact(world: int, lanes: int, components: int, reduce_dtype) -> bool:
    """Whether gram's shape check is exact for ``world`` ranks in ``reduce_dtype``.

    The check compares ``world * sum(v**2)`` with ``sum(v)**2`` for the rows, columns,
    components and output dtype code (1 or 2) of each rank's call. Each value is at most
    ``m = max(lanes, components, 2)``, so every term is an integer of at most
    ``(world * m)**2``; integers up to ``2**24`` (f32) or ``2**53`` (f64) are exact.
    """
    bits = 24 if reduce_dtype == ti.f32 else 53
    largest = max(int(lanes), int(components), 2)
    return (int(world) * largest) ** 2 <= 2**bits


def _signature_mismatch(sums: tuple[float, ...], count: int, world: int) -> list[int]:
    """Indices ``k < count`` whose values differed across ranks.

    ``sums`` holds ``count`` value sums followed by ``count`` sums of squares; the values
    were equal on every rank exactly when ``world * sum(v**2) == sum(v)**2``.
    """
    return [k for k in range(count) if world * sums[count + k] != sums[k] * sums[k]]


@ti.data_oriented
class CollectiveSpace(OwnedPartialsMixin):
    """Global inner products, norms and counts over the entries this rank owns.

    Args:
        layout: the rank-local storage of the operand fields, ghosts and padding included.
            It needs ``ndim`` (1 to 3), ``dims`` (the local grid shape, every extent at
            least 1, fewer than ``2**31`` points), ``kind`` (``"scalar"``, ``"vector"`` or
            ``"matrix"``), and ``vec_dim`` for a vector or ``mat_dim`` (side of a square
            matrix) for a matrix, at least 1. ``tisolvers.linear.LayoutSpec`` is such an
            object; :meth:`~tisolvers.utils.layout.Layout.from_components` builds one from
            a storage shape and a component shape.
        owned_mask_or_bounds: which stored entries this rank owns. ``None``: all of them.
            A sequence of one ``(lo, hi)`` pair per axis: the half-open box
            ``lo <= i < hi``; an empty box is allowed. A NumPy array of shape ``dims``:
            nonzero entries are owned (copied once into the space's own field; without a
            zero it is the same as ``None``). A Taichi
            integer scalar field of shape ``dims``: borrowed, read by every call, so later
            changes to it take effect. A grid point owned by several ranks is counted by
            each of them.
        provider: the :class:`ReductionProvider`, or ``None`` for the serial identity.
        dtype: float type of the operand fields, ``ti.f32``/``ti.f64`` or the NumPy
            equivalents (see :func:`~tisolvers.utils.layout.float_dtype`). When omitted,
            ``layout.dtype`` if the layout has one, else ``ti.f64``.
        flags: number of failure-flag slots :meth:`norm_checked` takes.
        lanes: Gram capacity; :meth:`gram` needs ``len(X) * len(Y) <= lanes`` (at most 128).
        name: prefix of the space's Taichi field names.

    Collectives. With a provider of more than one rank every method is a collective:
    every rank calls it in the same order with the same norm kind, including a rank that
    owns nothing, and gets the same result. A solver must issue the same sequence of
    collective calls on every rank; the space checks call shapes, not the call order. The first such call of each space starts with
    one extra provider call in which the ranks check that they have the same kind,
    components, dtype, ``flags`` and ``lanes``. The constructor itself makes no
    collective call, because it allocates Taichi fields and must not wait for peers while
    doing so. A bad constructor argument on one rank, or a disagreement, makes that first
    call raise :class:`CollectiveFailure` on every rank instead of leaving peers waiting.
    That call also refuses a world size too large for :meth:`gram`'s exact shape check:
    ``(world * max(lanes, components, 2))**2`` must not exceed ``2**53`` (f64 reduction)
    or ``2**24`` (f32 reduction, Metal and Vulkan), see :func:`gram_signature_exact`.

    Precision. Partial sums, folds and Gram lanes are kept in the reduction dtype
    (f64 on CPU and CUDA, also for f32 operands), never in ``default_fp``; operands are
    cast to it before they are multiplied. :meth:`gram` rounds to ``out``'s dtype once,
    after the reduction across ranks.

    One rank. The provider is never called. With every entry owned and ``default_fp``
    equal to the reduction dtype, :meth:`dot`, ``norm(kind="l2")`` and
    :meth:`norm_checked` run the same kernels as ``LinearSolverBase`` in its default
    ``reduction_mode="kahan"``, so the results agree bit for bit when the atomic order
    is fixed (at most one entry per partial slot); otherwise only within rounding. There
    is no ``"pairwise"`` mode here: a solver on one rank keeps its own dispatch.

    Gram symmetry. ``gram(X, X, out)`` computes ``(i, j)`` and ``(j, i)`` in separate
    lanes, which can differ by rounding; symmetrize if the caller needs exact symmetry.

    Operand fields must have the layout's shape and dtype; only their component count is
    checked, by :meth:`gram`. Each call reads back at most one device scalar, except that
    a distributed :meth:`gram` reduces ``lanes + 9`` lanes through
    ``provider.reduce_lanes`` and then reads back one status.

    Device route. With a provider that reduces on the device (``on_device`` is true) the
    partial results stay in their fields through the reduction, and the one number a method
    returns is read after it, so no partial result crosses the host. :meth:`dots_into` reads
    nothing at all. The results are the bits of the host route.

    Raises:
        TypeError: ``provider`` is not a :class:`ReductionProvider` (always local); on one
            rank also a layout without the required attributes, a bad dtype, or an
            ownership argument of the wrong type.
        ValueError: on one rank, bad layout values, bounds outside ``dims``, a mask of
            the wrong shape, or ``flags``/``lanes`` out of range. With more than one rank
            these (except the provider check) are deferred to the first collective call.
    """

    def __init__(
        self,
        layout: Any,
        owned_mask_or_bounds: Any = None,
        provider: ReductionProvider | None = None,
        *,
        dtype: Any = None,
        flags: int = 0,
        lanes: int = 2,
        name: str = "CollectiveSpace",
    ):
        self._tree = None
        self.provider = resolve_reductions(provider, solver="CollectiveSpace", routed=True)
        self._world = self.provider.world_size()
        self._distributed = self._world > 1
        self.name = name

        error = None
        try:
            mask_host = self._configure(layout, owned_mask_or_bounds, dtype, flags, lanes)
        except (TypeError, ValueError) as exc:
            if not self._distributed:
                raise
            error, mask_host = exc, None
        self._construction_error = error
        # The bits of the host route need lanes in float64, the dtype the host folds in.
        self.on_device = (
            error is None and self._reduce_dtype == ti.f64 and reduces_on_device(self.provider)
        )

        immutable = error is None and not self._borrowed_mask
        local_scalars = self._local_points * self._components if immutable else 0
        self._agreed = not self._distributed
        if self._distributed:
            # The agreement is the first collective of the space (see _agree). It is not
            # made here because the constructor allocates Taichi fields, which a process
            # does on its main thread, and must not wait for peers while doing so.
            signature = (
                (
                    _KIND_CODES[self._kind],
                    self._components,
                    self._dtype_bits,
                    self._num_flags,
                    self._gram_cap,
                )
                if error is None
                else (0, 0, 0, 0, 0)
            )
            self._agreement = (
                (
                    *map(float, signature),
                    *(float(v * v) for v in signature),
                    0.0 if immutable or error is not None else 1.0,
                    float(local_scalars),
                    0.0 if error is None else 1.0,
                ),
                error,
            )
            self._global_size = None
            if error is not None:
                return
        else:
            self._global_size = None if self._borrowed_mask else local_scalars

        default_fp = ti.lang.impl.current_cfg().default_fp
        # The solver base's kernels multiply in the operand dtype and accumulate in
        # default_fp; use them only where both are the reduction dtype, so the one-rank
        # arithmetic is theirs and the precision does not depend on how ownership is given.
        self._base_kernels = (
            self._owned_mode == "all"
            and default_fp == self._reduce_dtype
            and self.dtype == self._reduce_dtype
        )

        builder = ti.FieldsBuilder()
        self._init_partials(builder, lanes=max(2, self._gram_cap))
        self.dot_acc = ti.field(dtype=self._reduce_dtype, name=f"{name}_dot_acc")
        self.dot_comp = ti.field(dtype=self._reduce_dtype, name=f"{name}_dot_comp")
        self._max_acc = ti.field(dtype=self._reduce_dtype, name=f"{name}_max_acc")
        self._count_acc = ti.field(dtype=ti.i32, name=f"{name}_count_acc")
        self._zero_flag = ti.field(dtype=ti.i32, name=f"{name}_zero_flag")
        builder.place(self.dot_acc, self.dot_comp, self._max_acc, self._count_acc, self._zero_flag)
        self._gram_buf = ti.field(dtype=self._reduce_dtype, name=f"{name}_gram_buf")
        builder.dense(ti.i, self._gram_cap + GRAM_SIGNATURE_LANES).place(self._gram_buf)
        if self.on_device:
            self._checked_lanes = ti.field(dtype=self._reduce_dtype, name=f"{name}_checked_lanes")
            builder.dense(ti.i, self._num_flags + 2).place(self._checked_lanes)
        if mask_host is not None:
            self._owned_mask = ti.field(dtype=ti.i32, name=f"{name}_owned_mask")
            builder.dense(self._axes, self._layout_dims).place(self._owned_mask)
        self._tree = finalize_tree(builder)
        if mask_host is not None:
            self._owned_mask.from_numpy(mask_host)

    def _configure(self, layout, owned, dtype, flags, lanes):
        """Validate the arguments and set the layout and ownership attributes.

        Returns the NumPy mask to copy after allocation, or ``None``.
        """
        # Defaults first, so a failed validation still leaves a consistent object.
        self._kind, self._components, self._dtype_bits = "scalar", 1, 0
        self._num_flags, self._gram_cap = 0, 1
        self._borrowed_mask, self._local_points = False, 0
        self._owned_mode, self._owned_mask = "all", None

        missing = [attr for attr in LAYOUT_ATTRIBUTES if not hasattr(layout, attr)]
        kind = getattr(layout, "kind", None)
        extra = {"vector": "vec_dim", "matrix": "mat_dim"}.get(kind)
        if extra is not None and not hasattr(layout, extra):
            missing.append(extra)
        if missing:
            raise TypeError(
                f"CollectiveSpace: layout {type(layout).__name__} lacks {', '.join(missing)}"
            )
        if kind not in _KIND_CODES:
            raise ValueError(f"CollectiveSpace: layout kind must be one of {tuple(_KIND_CODES)}")
        ndim = operator.index(layout.ndim)
        dims = tuple(operator.index(d) for d in layout.dims)
        if ndim not in (1, 2, 3) or len(dims) != ndim or any(d < 1 for d in dims):
            raise ValueError(f"CollectiveSpace: invalid layout ndim={ndim}, dims={dims}")
        if math.prod(dims) >= _INDEX_LIMIT:
            raise ValueError(f"CollectiveSpace: {math.prod(dims)} local points exceed 2**31 - 1")
        vdim = mdim = 1
        if kind == "vector":
            vdim = operator.index(layout.vec_dim)
        elif kind == "matrix":
            mdim = operator.index(layout.mat_dim)
        if vdim < 1 or mdim < 1:
            raise ValueError("CollectiveSpace: vec_dim and mat_dim must be >= 1")
        for label, value, low, high in (
            ("flags", flags, 0, _MAX_FLAGS),
            ("lanes", lanes, 1, _MAX_LANES),
        ):
            if isinstance(value, (bool, float)) or not low <= operator.index(value) <= high:
                raise ValueError(f"CollectiveSpace: {label} must be an int in [{low}, {high}]")
        if dtype is None:
            dtype = getattr(layout, "dtype", None)
        self.dtype = ti.f64 if dtype is None else float_dtype(dtype)

        self.layout = layout
        self._layout_dims = dims
        self._axes = (ti.i, ti.ij, ti.ijk)[ndim - 1]
        self._kind, self._vdim, self._mdim = kind, vdim, mdim
        self._components = {"scalar": 1, "vector": vdim, "matrix": mdim * mdim}[kind]
        self._dtype_bits = 32 if self.dtype == ti.f32 else 64
        self._num_flags, self._gram_cap = operator.index(flags), operator.index(lanes)
        self._total_elements = math.prod(dims)
        self._reduce_dtype = resolve_reduce_dtype(self.dtype)

        self._owned_lo, self._owned_hi = (0,) * ndim, dims
        mask_host = None
        if owned is None:
            pass
        elif isinstance(owned, np.ndarray):
            if tuple(owned.shape) != dims:
                raise ValueError(
                    f"CollectiveSpace: owned mask has shape {owned.shape}, layout dims {dims}"
                )
            # A copied mask cannot change, so one without a zero is the unmasked case.
            if not np.all(owned != 0):
                self._owned_mode = "mask"
                mask_host = np.ascontiguousarray(owned != 0, dtype=np.int32)
        elif _is_taichi_field(owned):
            if not _is_scalar_field(owned) or _dtype_kind(owned.dtype) not in ("i", "u"):
                raise TypeError(
                    "CollectiveSpace: an owned mask field must be an integer scalar field"
                )
            if tuple(owned.shape) != dims:
                raise ValueError(
                    f"CollectiveSpace: owned mask field has shape {tuple(owned.shape)}, layout dims {dims}"
                )
            self._owned_mode, self._owned_mask, self._borrowed_mask = "mask", owned, True
        else:
            lo, hi = _owned_box(owned, dims)
            # A box covering the whole storage is the unmasked case.
            if lo != (0,) * ndim or hi != dims:
                self._owned_mode, self._owned_lo, self._owned_hi = "box", lo, hi
        if mask_host is not None:
            self._local_points = int(mask_host.sum())
        else:
            self._local_points = math.prod(
                hi - lo for lo, hi in zip(self._owned_lo, self._owned_hi, strict=True)
            )
        return mask_host

    def _agree(self) -> None:
        """First collective of a distributed space: one ``sum_floats`` call in which every
        rank sends its construction error flag, its kind, components, dtype, ``flags`` and
        ``lanes`` (each with its square), whether it borrows its mask, and its owned count.

        Raises:
            CollectiveFailure: on every rank, if any rank's arguments were invalid or the
                ranks disagree.
        """
        payload, error = self._agreement
        sums = self.provider.sum_floats(payload)
        self._agreed = True
        if sums[12] > 0.0:
            self._agreed = False  # every later call fails the same way
            raise CollectiveFailure(
                "CollectiveSpace: invalid construction arguments on "
                + (f"this rank: {error}" if error is not None else "a peer rank")
            ) from error
        differing = _signature_mismatch(sums, 5, self._world)
        if differing:
            self._agreed = False
            names = ("kind", "components", "dtype", "flags", "lanes")
            raise CollectiveFailure(
                "CollectiveSpace: ranks disagree on " + ", ".join(names[k] for k in differing)
            )
        if not gram_signature_exact(
            self._world, self._gram_cap, self._components, self._reduce_dtype
        ):
            self._agreed = False
            raise CollectiveFailure(
                f"CollectiveSpace: {self._world} ranks with lanes={self._gram_cap} and "
                f"{self._components} components exceed the exact integer range of the "
                "reduction dtype used by gram's shape check"
            )
        if sums[10] == 0.0:
            self._global_size = int(sums[11])

    def matches(self, layout: Any, dtype: Any) -> bool:
        """Whether operands of ``layout`` and ``dtype`` fit this space.

        True when the local dims, the kind (scalar, vector or matrix), the component shape
        (``vec_dim`` or ``mat_dim``) and the float type are the space's. A space whose own
        construction arguments were invalid on this rank (deferred on more than one rank)
        returns True: its first collective then fails on every rank. Local; no collective.
        """
        if self._construction_error is not None:
            return True
        kind = getattr(layout, "kind", None)
        if kind != self._kind or tuple(layout.dims) != tuple(self._layout_dims):
            return False
        if kind == "vector" and int(layout.vec_dim) != self._vdim:
            return False
        if kind == "matrix" and int(layout.mat_dim) != self._mdim:
            return False
        try:
            return float_dtype(dtype) == self.dtype
        except TypeError:
            return False

    @property
    def excludes_entries(self) -> bool:
        """True when some stored entries are not owned by this rank, or may not be: a borrowed
        mask field counts as excluding entries even while it is all ones, because it can
        change. Bounds or a NumPy mask that cover the whole storage exclude nothing."""
        return self._owned_mode != "all"

    def agree(
        self,
        signature: tuple,
        *,
        error: BaseException | None = None,
        names: tuple = (),
        what: str = "agreement",
    ) -> None:
        """Check, in one collective, that every rank passes the same ``signature`` and no
        rank failed locally; raise the same exception on every rank otherwise.

        ``signature`` is a tuple of numbers (ints below ``2**53`` or floats, NaN included)
        of the same length on every rank; entries are compared bit for bit as float64.
        ``error`` is this rank's local failure, if any. On one rank no provider call is
        made and ``error`` is raised as it is. On more than one rank one ``max_floats``
        call carries the entries (as exact 32-bit halves, and negated, so that the maximum
        of both gives the largest and smallest value of each) and two failure lanes; then,
        on every rank:

        * a :class:`DistributedReductionsUnsupported` on some rank raises that type (with
          this rank's own message where it failed, chained to it);
        * any other local failure raises :class:`CollectiveFailure` (chained on the rank
          that failed);
        * differing entries raise :class:`CollectiveFailure` naming them (``names[i]``
          for entry ``i`` where given).

        The first call of a space is preceded by the space's own agreement.
        """
        if not self._agreed:
            self._agree()
        if not self._distributed:
            if error is not None:
                raise error
            return
        codes = []
        for value in signature:
            (bits,) = struct.unpack("<Q", struct.pack("<d", float(value)))
            codes += [float(bits >> 32), float(bits & 0xFFFFFFFF)]
        refused = isinstance(error, DistributedReductionsUnsupported)
        failed = error is not None and not refused
        n = len(codes)
        out = self.provider.max_floats(
            (*codes, float(refused), float(failed), *(-c for c in codes))
        )
        if out[n] > 0.0:
            if refused:
                raise DistributedReductionsUnsupported(f"{what}: {error}") from error
            raise DistributedReductionsUnsupported(f"{what}: refused on a peer rank")
        if out[n + 1] > 0.0:
            if failed:
                raise CollectiveFailure(f"{what}: {error}") from error
            raise CollectiveFailure(f"{what}: failed on a peer rank")
        differing = sorted(
            {k // 2 for k in range(n) if out[k] != -out[n + 2 + k]},
        )
        if differing:
            labels = [names[i] if i < len(names) else f"entry {i}" for i in differing]
            raise CollectiveFailure(f"{what}: ranks disagree on " + ", ".join(labels))

    def agree_values(
        self, values: tuple, flags: tuple = (), *, names: tuple = (), what: str = "agreement"
    ) -> tuple[tuple[float, ...], tuple[bool, ...]]:
        """Settle, in one collective, numbers and truth values that a caller computed itself.

        Every rank passes the value of the whole problem, so the finite values must be equal; a
        difference raises :class:`CollectiveFailure` on every rank. A value that is not finite on
        some rank comes back as NaN on every rank. A flag is true when it is true on some rank.
        One rank gets its own values and flags back.
        """
        if not self._agreed:
            self._agree()
        values = tuple(float(v) for v in values)
        flags = tuple(bool(f) for f in flags)
        if not self._distributed:
            return values, flags
        # A maximum may drop a NaN, so nonfinite values travel as flags.
        bad = tuple(not math.isfinite(v) for v in values)
        sent = tuple(0.0 if b else v for v, b in zip(values, bad, strict=True))
        out = self.provider.max_floats(
            (*sent, *(-v for v in sent), *map(float, bad), *map(float, flags))
        )
        n = len(values)
        bad = [v > 0.0 for v in out[2 * n : 3 * n]]
        differing = [k for k in range(n) if not bad[k] and out[k] != -out[n + k]]
        if differing:
            labels = [names[k] if k < len(names) else f"value {k}" for k in differing]
            raise CollectiveFailure(f"{what}: ranks disagree on " + ", ".join(labels))
        settled = tuple(math.nan if b else v for b, v in zip(bad, out[:n], strict=True))
        return settled, tuple(v > 0.0 for v in out[3 * n :])

    def release(self) -> None:
        """Free the space's Taichi fields; safe to call more than once."""
        tree, self._tree = self._tree, None
        if tree is not None and not tree.destroyed:
            tree.destroy()

    # -- local reductions ---------------------------------------------------

    def _dot_to(self, out, x, y) -> None:
        """Owned ``x:y`` of this rank into the 0-d field ``out``, without reading it back."""
        if self._base_kernels:
            self._dot_two_phase(out, x, y)
        else:
            self._dot_partials_owned(x, y)
            self._reduce_lane(out, self.dot_comp, 0)

    def _dot_to_acc(self, x, y) -> None:
        """Owned ``x:y`` of this rank into ``dot_acc``, without reading it back."""
        self._dot_to(self.dot_acc, x, y)

    # -- collectives --------------------------------------------------------

    def sum_scalars(self, fields: tuple) -> None:
        """Sum 0-d fields of the reduction dtype over the ranks, in place, in one collective.

        On the device route nothing is read; otherwise each field is read and written once.
        One rank: nothing happens.
        """
        self._reduce_scalars(fields, "sum")

    def max_scalars(self, fields: tuple) -> None:
        """:meth:`sum_scalars` with the maximum over the ranks.

        A provider may drop a NaN here; a caller that must see one carries it in a sum.
        """
        self._reduce_scalars(fields, "max")

    def _reduce_scalars(self, fields: tuple, op: str) -> None:
        if not self._agreed:
            self._agree()
        if self.on_device:
            self.provider.reduce_scalars(tuple(fields), op)
        elif self._distributed:
            reduce = self.provider.sum_floats if op == "sum" else self.provider.max_floats
            values = reduce(tuple(float(f[None]) for f in fields))
            for field, value in zip(fields, values, strict=True):
                field[None] = value

    def dots_into(self, outs: tuple, pairs: tuple) -> None:
        """``outs[k][None] = x:y`` for ``(x, y) = pairs[k]``, all in one collective.

        ``outs`` are distinct 0-d fields of the reduction dtype. Each value has the bits that
        :meth:`dot` returns for its pair.
        """
        if not self._agreed:
            self._agree()
        for out, (x, y) in zip(outs, pairs, strict=True):
            self._dot_to(out, x, y)
        self.sum_scalars(outs)

    def dot(self, x, y) -> float:
        """Global ``x:y`` over owned entries and every component (Frobenius for matrices)."""
        if not self._agreed:
            self._agree()
        self._dot_to_acc(x, y)
        if self.on_device:
            self.sum_scalars((self.dot_acc,))
            return float(self.dot_acc[None])
        local = float(self.dot_acc[None])
        if self._distributed:
            return self.provider.sum_floats((local,))[0]
        return local

    def norm(self, x, kind: str = "l2") -> float:
        """Global norm of ``x`` over owned entries.

        ``"l2"``: the square root of the globally summed squares. ``"inf"``: the global
        maximum of ``|x|`` over every component; NaN on every rank when any rank owns a
        nonfinite entry (a separate flag lane carries that, since a maximum cannot).
        Every rank must pass the same ``kind``.

        Raises:
            ValueError: unknown ``kind``.
        """
        if not self._agreed:
            self._agree()
        if kind == "l2":
            return self.dot(x, x) ** 0.5
        if kind != "inf":
            raise ValueError(f"unknown norm kind {kind!r}; expected one of {_NORM_KINDS}")
        self._max_abs_partials_owned(x)
        self._fold_max_abs(self._max_acc)
        if self.on_device:
            self._split_marked_max(self._max_acc, self.dot_acc, self.dot_comp)
            self.provider.reduce_scalars((self.dot_acc, self.dot_comp), "max")
            self._join_marked_max(self._max_acc, self.dot_acc, self.dot_comp)
            largest = float(self._max_acc[None])
            return math.nan if largest < 0.0 else largest
        local = float(self._max_acc[None])
        nonfinite = 1.0 if local < 0.0 else 0.0
        largest = 0.0 if nonfinite else local
        if self._distributed:
            largest, nonfinite = self.provider.max_floats((largest, nonfinite))
        return math.nan if nonfinite > 0.0 else largest

    def norm_checked(self, x, flags: tuple) -> float:
        """Global L2 norm of ``x``, or :class:`InvalidResidual` if any rank raised a flag.

        ``flags`` has exactly the ``flags`` slots given at construction; each is a 0-d
        integer field, nonzero meaning the residual is invalid, or ``None`` for a slot this
        rank has no flag for. Each rank reads back one scalar: its squared norm, or its
        lowest raised flag. The reduction carries the squared norm and one indicator lane
        per slot separately, so a failure on one rank cannot be summed away by the others'
        squares. Every rank raises the same ``InvalidResidual(i)``, ``i`` the lowest slot
        raised on any rank. On one rank this is ``TwoPhasePartialsMixin.norm2_checked``.

        Raises:
            InvalidResidual: a flag is nonzero on some rank.
            ValueError: on one rank, a ``flags`` tuple of the wrong length.
            CollectiveFailure: on more than one rank, a wrong length on some rank.
        """
        if not self._agreed:
            self._agree()
        count = self._num_flags
        wrong_length = len(flags) != count
        if not self._distributed:
            if wrong_length:
                raise ValueError(f"norm_checked takes {count} flags, got {len(flags)}")
            if not flags:
                return self.norm(x)
        if not wrong_length and any(f is None for f in flags):
            flags = tuple(self._zero_flag if f is None else f for f in flags)

        first = -1
        squared = 0.0
        if not wrong_length:
            self._dot_to_acc(x, x)
            if count:
                _tag_invalid_norm(self.dot_acc, flags)
        if self.on_device:
            lanes = self._checked_lanes
            self._fill_checked_lanes(lanes, self.dot_acc, count, int(wrong_length))
            self.provider.reduce_lanes(lanes, count + 2, "sum")
            value = float(self._finish_checked_lanes(lanes, count))
            # Negative: the lowest raised slot plus one, or ``count + 1`` for a wrong length.
            raised = int(-value) if value < 0.0 else 0
            reduced = (value, *(float(raised == k + 1) for k in range(count + 1)))
        else:
            if not wrong_length:
                value = float(self.dot_acc[None])
                # A squared norm cannot be negative; a negative value is the tagged flag index.
                if value < 0.0:
                    first = int(-value) - 1
                else:
                    squared = value
            if not self._distributed:
                if first >= 0:
                    raise InvalidResidual(first)
                return squared**0.5
            reduced = self.provider.sum_floats(
                (
                    squared,
                    *(1.0 if i == first else 0.0 for i in range(count)),
                    1.0 if wrong_length else 0.0,
                )
            )
        if reduced[count + 1] > 0.0:
            raise CollectiveFailure(
                f"norm_checked takes {count} flags; "
                + (
                    f"this rank passed {len(flags)}"
                    if wrong_length
                    else "a peer rank passed another count"
                )
            )
        for index in range(count):
            if reduced[1 + index] > 0.0:
                raise InvalidResidual(index)
        return reduced[0] ** 0.5

    def gram(self, X, Y, out) -> None:
        """``out[i * len(Y) + j] = X[i] : Y[j]`` over owned entries, the same on every rank.

        One pass over the operands fills every product in lanes of the reduction dtype;
        the lanes are reduced across ranks and rounded once into ``out``, a 1-D f32 or f64
        scalar field with at least ``len(X) * len(Y)`` entries of which only that prefix
        is written. With more than one rank the shape ``(len(X), len(Y))``, the operands'
        component count and ``out``'s dtype travel in extra lanes of the same reduction,
        so ranks that call with different shapes or output precisions all fail instead of
        mixing products or rounding them differently.

        Raises:
            ValueError: on one rank, an empty ``X`` or ``Y``, more products than
                ``lanes``, operands with the wrong component count, or a bad ``out``.
            CollectiveFailure: on more than one rank, any of those on some rank, or
                ranks whose shapes differ; ``out`` is then left unchanged.
        """
        if not self._agreed:
            self._agree()
        X = X if isinstance(X, tuple) else tuple(X)
        Y = Y if isinstance(Y, tuple) else tuple(Y)
        rows, cols = len(X), len(Y)
        count = rows * cols
        comps = _field_components(X[0]) if rows else 0
        problem = None
        if count == 0 or count > self._gram_cap:
            problem = f"gram needs 1 <= len(X) * len(Y) <= lanes={self._gram_cap}, got {count}"
        elif comps != self._components or any(_field_components(f) != comps for f in X + Y):
            problem = f"gram operands must have {self._components} components per point"
        elif not (
            _is_scalar_field(out)
            and len(out.shape) == 1
            and out.shape[0] >= count
            and out.dtype in (ti.f32, ti.f64)
        ):
            problem = f"gram needs a 1-D f32 or f64 scalar out with at least {count} entries"
        if problem is not None and not self._distributed:
            raise ValueError(problem)

        if problem is None:
            self._gram_partials_owned(X[0], X, Y)
        out_code = 0 if problem else (1 if out.dtype == ti.f32 else 2)
        self._fold_gram(
            0 if problem else count, rows, cols, comps, out_code, int(problem is not None), 0
        )
        if not self._distributed:
            self._copy_gram(out, count)
            return
        self.provider.reduce_lanes(self._gram_buf, self._gram_cap + GRAM_SIGNATURE_LANES, "sum")
        target, copied = (self._gram_buf, 0) if problem else (out, count)
        if not self._finish_gram(target, copied, self._world):
            raise CollectiveFailure(
                problem or "gram: ranks passed different shapes, or a peer rank's call was invalid"
            )

    def weighted_mean(self, local_numerator: float, local_weight: float) -> float:
        """``sum(numerator) / sum(weight)`` over the ranks, each sum reduced before dividing.

        For a weighted RMS pass ``sum(w * x**2)`` and ``sum(w)`` of this rank's owned
        entries and take the square root of the result; never combine per-rank RMS values.
        A rank that owns nothing passes ``(0.0, 0.0)``.

        Raises:
            CollectiveFailure: on every rank, if any rank's weight is negative or not
                finite, or if the total weight is not a finite positive number.
        """
        if not self._agreed:
            self._agree()
        numerator = float(local_numerator)
        weight = float(local_weight)
        valid = math.isfinite(weight) and weight >= 0.0
        if self._distributed:
            numerator, weight, invalid = self.provider.sum_floats(
                (numerator, weight if valid else 0.0, 0.0 if valid else 1.0)
            )
            valid = invalid == 0.0
        if not valid:
            raise CollectiveFailure("weighted mean: a weight is negative or not finite")
        if not (math.isfinite(weight) and weight > 0.0):
            raise CollectiveFailure(f"weighted mean: total weight {weight!r} is not positive")
        return numerator / weight

    def global_size(self) -> int:
        """Number of owned scalar entries (grid points times components) over every rank.

        Taken at construction when no rank borrows its mask; otherwise counted, and with
        more than one rank reduced, on every call.
        """
        if not self._agreed:
            self._agree()
        if self._global_size is not None:
            return self._global_size
        if self._borrowed_mask:
            self._count_owned(self._count_acc)
            local = int(self._count_acc[None]) * self._components
        else:
            local = self._local_points * self._components
        if not self._distributed:
            return local
        # Exact: the counts stay far below 2**53.
        return int(self.provider.sum_floats((float(local),))[0])


#: Entries of :func:`agree_solve_options`. Every solver class sends this many, so ranks that
#: run different classes fail on the class name and not on the length.
_AGREEMENT_ENTRIES = 28


def admit_space(
    owner: Any, layout: Any, dtype, reductions: ReductionProvider | None, space: Any
) -> tuple[ReductionProvider, Exception | None]:
    """The provider of the solver ``owner``, and an admission error kept for its first solve.

    The rules are those of :class:`~tisolvers.linear.base.LinearSolverBase`: a class takes a
    ``space`` only if it sets ``ROUTES_COLLECTIVE_SPACE`` itself; without a space a provider
    of more than one rank is refused. A space of another layout or dtype, or a second
    provider, is a ``ValueError`` here on one rank. On more than one it is returned, and the
    agreement of the next solve raises it on every rank.
    """
    solver = type(owner).__name__
    if space is None:
        return resolve_reductions(reductions, solver=solver, routed=False), None
    if not isinstance(space, CollectiveSpace):
        raise TypeError(f"{solver}: space must be a CollectiveSpace, got {type(space)}")
    if not type(owner).__dict__.get("ROUTES_COLLECTIVE_SPACE", False):
        refuse_distributed_solver(
            solver,
            space.provider.world_size(),
            "it does not route its reductions and decisions through a CollectiveSpace",
        )
    problem = None
    if reductions is not None and reductions is not space.provider:
        problem = ValueError(f"{solver}: pass the provider through the space only")
    elif not space.matches(layout, dtype):
        problem = ValueError(
            f"{solver}: the space's dims, kind, component shape or dtype differ from the "
            f"solver's ({tuple(layout.dims)}, {layout.kind}, {dtype})"
        )
    if problem is not None and space.provider.world_size() == 1:
        raise problem
    return space.provider, problem


def agree_solve_options(
    space: CollectiveSpace,
    solver: str,
    reduce_dtype,
    error: Exception | None,
    options: dict,
    *,
    what: str | None = None,
) -> None:
    """The first collective of a solve: every rank must run ``solver`` with the same options.

    ``options`` maps a name to None, a number, a truth value or a string. ``error`` is this
    rank's own refusal. A difference or a refusal raises the same exception type on every rank
    (:meth:`CollectiveSpace.agree`), so no rank waits for one that left. ``what`` names the call
    (default ``"<solver>.solve"``). It is compared too, because two methods of one class can take
    the same options and make different collectives.
    """
    what = what or f"{solver}.solve"
    options = {
        "solver class": solver,
        "entry point": what,
        "default_fp": str(ti.lang.impl.get_runtime().default_fp),
        "reduction dtype": str(reduce_dtype),
        "device reductions": space.on_device,
        **options,
    }
    signature: list[float] = []
    names: list[str] = []
    for name, value in options.items():
        # Kind and value, so None differs from every number.
        try:
            if value is None:
                entry = (0.0, 0.0)
            elif isinstance(value, str):
                entry = (1.0, float(zlib.crc32(value.encode("utf-8", "backslashreplace"))))
            else:
                entry = (2.0, float(value))
        except Exception:  # whatever it is, the peers must hear of it
            entry = (3.0, 0.0)
            error = error or TypeError(f"{name} must be a number, got {value!r}")
        signature += entry
        names += (f"type of {name}", name)
    signature += [0.0] * (2 * _AGREEMENT_ENTRIES - len(signature))
    space.agree(tuple(signature), error=error, names=tuple(names), what=what)
