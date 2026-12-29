"""Reductions whose results are bitwise identical on every rank.

:class:`CommReductions` implements the reduction provider protocol that tisolvers defines in
``tisolvers.utils.collective`` (``world_size``, ``sum_floats``, ``max_floats``, ``min_floats``,
``or_bits``, ``reduce_lanes``). It satisfies that protocol structurally: tidist and tisolvers
never import each other (``INV-DG-1``), and the application injects the instance.

How a reduction runs
    Every rank contributes a fixed-length vector to one ``allgather_array``. The transport
    returns the R rows in rank order and bitwise identical on every rank, and every rank then
    folds them with :func:`fold_rank_order`, the same code in the same order. The results are
    therefore bitwise identical everywhere, so every rank takes the same branch on them. They
    are reproducible for a fixed R and partition and differ from a one-rank run only in the
    last bits of a sum (the summation order). This deliberately avoids an Allreduce, whose
    result is not guaranteed to be bitwise identical on every rank.

Fold rules (:func:`fold_rank_order`)
    * ``sum``: ``((row0 + row1) + row2) + ...`` element by element in float64 (or int64, which
      wraps on overflow).
    * ``min`` / ``max``: a later rank replaces the running value only when strictly smaller
      (larger). On ties, including ``0.0`` against ``-0.0``, the lower rank's value is kept.
      A NaN in any row makes that element NaN (the canonical quiet NaN), like
      ``numpy.minimum``.
    * ``or``: bitwise OR of int64 values.

Host values and device values
    ``sum_floats``, ``max_floats``, ``min_floats`` and ``or_bits`` take numbers that are on the
    host already, so they always gather over the host. Values that a kernel wrote should not go
    that way on a device transport: :meth:`CommReductions.reduce_lanes` and
    :meth:`CommReductions.reduce_scalars` reduce them in place in their fields. Built with
    ``device_lanes=True, check_lanes=False``, as every context on a device transport builds it
    (:meth:`CommReductions.reduces_on_device`), both copy the lanes to a buffer of the transport
    with a kernel, run the device allreduce in rank order and copy the result back with a kernel.
    That gives the bits of the host route without a host copy. No agreement is gathered, so
    ranks that call with different lanes, ops or fields may hang until the transport timeout.

Lane allreduce on transport buffers
    :meth:`CommReductions.allreduce_device` reduces lanes that live in a buffer the transport
    allocated (:meth:`CommReductions.lane_buffer`); on ``nccl`` they stay on the GPU
    (:mod:`tidist.transport.allreduce`). With ``device_lanes=True``, ``reduce_lanes`` takes such
    a buffer too. With ``check_lanes=True`` (and more than one rank) every call first gathers an
    agreement over the host, and a rank whose field is no transport buffer sends its lanes in
    that gather, so a local refusal on any rank, or ranks mixing buffers and fields, raises the
    same error on every rank. Every NaN that a float fold writes is the canonical quiet NaN of
    the field's dtype, on every route.

Counting
    :attr:`CommReductions.collectives` counts the calls of this object that communicated, by
    route: ``host`` and ``device``.

Calling convention
    Every method that communicates is a collective: every rank calls it, in the same program
    order, with values of the same length. A length mismatch raises
    :class:`~tidist.transport.TransportError` on every rank. An empty tuple is valid and still
    takes part in the collective, so a rank whose contribution happens to be empty stays in
    step with the others; the result is ``()``. With one rank nothing is communicated and
    each method returns its input converted to the result type (the serial identity).
"""

from __future__ import annotations

import operator
from collections.abc import Sequence
from typing import Any

import numpy as np

from .transport import Transport
from .transport.allreduce import (
    MAX_LANES,
    agree_or_raise,
    check_allreduce,
    finish_lanes,
    fold_payloads,
    fold_rank_order,
)

FLOAT_OPS = ("sum", "min", "max")
"""Fold operations on float64 values."""

LANE_OPS = ("sum", "min", "max", "or")
"""Operations :meth:`CommReductions.reduce_lanes` accepts; ``or`` needs an integer field."""

BITS_LIMIT = 1 << 63
"""``or_bits`` takes values in ``[0, BITS_LIMIT)``: they travel as int64."""

__all__ = ["BITS_LIMIT", "FLOAT_OPS", "LANE_OPS", "CommReductions", "fold_rank_order"]


class CommReductions:
    """Rank-order reductions over a transport; the tisolvers reduction provider.

    Every method that communicates is a collective (see the module docstring). With one rank
    each method is the identity and nothing touches the transport.

    Args:
        transport: the transport every collective runs on.
        device_lanes: let :meth:`reduce_lanes` and :meth:`reduce_scalars` take the device
            route where the allreduce of ``transport`` runs on the device. Off by default.
        check_lanes: on that route, agree on the reduction across the ranks first (one host
            gather), so that a refusal or mismatch raises on every rank instead of hanging.
            A rank whose field is not a transport buffer then sends its lanes in that
            gather, so only a transport buffer stays on the device, and ranks that mix
            buffers and fields raise the same error. ``check_lanes=False`` gives this up and
            keeps the lanes of a Taichi field on the device too. ``device_lanes`` and
            ``check_lanes`` must be the same on every rank.

    Attributes:
        collectives: calls that communicated so far, ``{"host": n, "device": m}``.
    """

    def __init__(
        self, transport: Transport, *, device_lanes: bool = False, check_lanes: bool = True
    ) -> None:
        self._transport = transport
        self._size = transport.size()
        self._device_lanes = bool(device_lanes)
        self._check_lanes = bool(check_lanes)
        self._lane_buffers: dict[np.dtype, Any] = {}
        self.collectives = {"host": 0, "device": 0}

    def __repr__(self) -> str:
        return f"CommReductions(rank={self._transport.rank()}, size={self._size})"

    def world_size(self) -> int:
        """Number of ranks R."""
        return self._size

    def rank(self) -> int:
        """Number of this rank, ``0 <= rank < R``. Not a collective."""
        return int(self._transport.rank())

    def sum_floats(self, values: tuple[float, ...]) -> tuple[float, ...]:
        """Element-wise sum over the ranks, folded in rank order in float64."""
        return self._floats(values, "sum")

    def max_floats(self, values: tuple[float, ...]) -> tuple[float, ...]:
        """Element-wise maximum over the ranks; NaN wins, ties keep the lower rank's value."""
        return self._floats(values, "max")

    def min_floats(self, values: tuple[float, ...]) -> tuple[float, ...]:
        """Element-wise minimum over the ranks; NaN wins, ties keep the lower rank's value."""
        return self._floats(values, "min")

    def or_bits(self, value: int) -> int:
        """Bitwise OR over the ranks of a non-negative integer below ``2**63``.

        Raises:
            TypeError: ``value`` is not an integer.
            ValueError: ``value`` is negative or does not fit in 63 bits.
        """
        if isinstance(value, float):
            raise TypeError(f"or_bits takes an integer, got {value!r}")
        bits = operator.index(value)
        if not 0 <= bits < BITS_LIMIT:
            raise ValueError(f"or_bits takes a value in [0, 2**63), got {bits}")
        if self._size == 1:
            return bits
        self.collectives["host"] += 1
        rows = self._transport.allgather_array(np.array([bits], dtype=np.int64))
        return int(fold_rank_order(rows, "or")[0])

    def reduce_lanes(self, field: Any, lanes: int, op: str) -> None:
        """Reduce the first ``lanes`` entries of a 1-D field over the ranks, in place.

        Args:
            field: a 1-D scalar Taichi field or ndarray (anything with ``shape``,
                ``to_numpy()`` and ``from_numpy()``). Entries from ``lanes`` on are not
                touched.
            lanes: number of leading entries to reduce, ``0 <= lanes <= field.shape[0]``.
            op: one of :data:`LANE_OPS`.

        Float fields are folded in float64 and rounded once to the field's dtype; integer
        fields are folded in int64. Where :meth:`reduces_on_device` holds, the lanes of a
        Taichi field stay on the device, in one allreduce per 128 lanes, with the same bits.
        Otherwise the data goes through the host: one copy to a host array, one gather, one
        copy back, so the call synchronizes with the device. An ndarray that is no buffer of
        the transport always does. With ``device_lanes=True`` a field that is a device buffer
        of the transport takes :meth:`allreduce_device` in rank order, at most 128 lanes.

        Raises:
            ValueError: unknown ``op``, a field that is not 1-D, or ``lanes`` out of range.
            TypeError: ``or`` on a float field, or a non-integer ``lanes``.
        """
        if self._size > 1 and self._device_lanes and self._check_lanes and self._device_op(op):
            self._reduce_lanes_checked(field, lanes, op)
            return
        lanes, shape = _check_lane_args(field, lanes, op)
        if self._size == 1:
            return
        if self._device_route(field, op):
            self.collectives["device"] += 1
            self._transport.allreduce_device(  # type: ignore[attr-defined]
                field, op, lanes=lanes, order="rank", check=self._check_lanes
            )
            return
        if self.reduces_on_device() and _is_scalar_field(field):
            self._reduce_field(field, lanes, op)
            return
        self.collectives["host"] += 1
        host, work = _host_lanes(field, shape, op)
        rows = self._transport.allgather_array(np.ascontiguousarray(host[:lanes], dtype=work))
        host = host.copy()
        host[:lanes] = finish_lanes(fold_rank_order(rows, op), host.dtype)
        field.from_numpy(host)

    def reduce_scalars(self, fields: Sequence[Any], op: str) -> None:
        """Reduce 0-d Taichi fields of one dtype over the ranks, in place, in one collective.

        The fields are the lanes of the reduction: at most 128. Where :meth:`reduces_on_device`
        holds they never reach the host; otherwise each is read, and they are gathered, folded
        and written back, with the same bits.

        Raises:
            ValueError: unknown ``op``, no field, more than 128, or different dtypes.
            TypeError: ``or`` on float fields.
        """
        from .pack import field_dtype

        fields = tuple(fields)
        dtypes = {field_dtype(field) for field in fields}
        if len(dtypes) != 1:
            raise ValueError(f"reduce_scalars needs fields of one dtype, got {len(dtypes)} dtypes")
        dtype = dtypes.pop()
        check_allreduce(op, dtype, len(fields), MAX_LANES, "rank")
        if self._size == 1:
            return
        if self.reduces_on_device():
            from .lane_kernels import load_scalars, store_scalars

            buffer, lanes = self._lane_store(dtype)
            load_scalars(lanes, fields)
            self._allreduce_unchecked(buffer, len(fields), op)
            store_scalars(fields, lanes)
            return
        self.collectives["host"] += 1
        work = np.float64 if dtype.kind == "f" else np.int64
        rows = self._transport.allgather_array(np.array([f[None] for f in fields], dtype=work))
        reduced = finish_lanes(fold_rank_order(rows, op), dtype)
        for field, value in zip(fields, reduced, strict=True):
            field[None] = value.item()

    def _reduce_field(self, field: Any, lanes: int, op: str) -> None:
        """``reduce_lanes`` of a Taichi field on the device, 128 lanes at a time."""
        from .lane_kernels import load_lanes, store_lanes
        from .pack import field_dtype

        buffer, store = self._lane_store(field_dtype(field))
        for begin in range(0, lanes, MAX_LANES):
            count = min(MAX_LANES, lanes - begin)
            load_lanes(store, field, begin, count)
            self._allreduce_unchecked(buffer, count, op)
            store_lanes(field, store, begin, count)

    def _allreduce_unchecked(self, buffer: Any, lanes: int, op: str) -> None:
        self.collectives["device"] += 1
        self._transport.allreduce_device(  # type: ignore[attr-defined]
            buffer, op, lanes=lanes, order="rank", check=False
        )

    def _lane_store(self, dtype: np.dtype) -> tuple[Any, Any]:
        """The kept lane buffer of ``dtype``, and the same as a kernel argument."""
        buffer = self._lane_buffers.get(dtype)
        if buffer is None:
            buffer = self._lane_buffers[dtype] = self.lane_buffer(MAX_LANES, dtype)
        return buffer, getattr(buffer, "kernel_array", buffer)

    def _reduce_lanes_checked(self, field: Any, lanes: Any, op: Any) -> None:
        """``reduce_lanes`` with ``device_lanes=True`` and the check on, R > 1.

        A transport buffer takes the checked device route. Any other field prepares its
        lanes, and every failure on the way becomes its record's error; then one gather
        carries the record and the lanes, so ranks that mix buffers and fields, or that
        refuse locally, raise the same error on every rank.
        """
        self.collectives["host"] += 1  # the agreement
        if self._device_route(field, op):
            self.collectives["device"] += 1
            self._transport.allreduce_device(  # type: ignore[attr-defined]
                field, op, lanes=lanes, order="rank", check=True
            )
            return
        error: BaseException | None = None
        payload = None
        work: Any = "?"
        try:
            lanes, shape = _check_lane_args(field, lanes, op)
            host, work = _host_lanes(field, shape, op)
            payload = np.ascontiguousarray(host[:lanes], dtype=work).tobytes()
        except Exception as exc:
            error = exc
        fields = (op, np.dtype(work) if work != "?" else work, lanes, "rank", "field", 0)
        payloads = agree_or_raise(self._transport, error, fields, payload, None)
        host = host.copy()
        host[:lanes] = finish_lanes(fold_payloads(payloads, np.dtype(work), op), host.dtype)
        field.from_numpy(host)

    def _device_op(self, op: Any) -> bool:
        try:
            return self.allreduce_route(op) == "device"
        except TypeError:  # an unhashable op; refused by the checks
            return False

    def allreduce_route(self, op: str, order: str = "rank") -> str:
        """Where :meth:`allreduce_device` runs ``op``: ``device`` or ``host``."""
        route = getattr(self._transport, "allreduce_route", None)
        return "host" if route is None else route(op, order)

    def allreduce_on_device(self) -> bool:
        """Whether every op of :meth:`allreduce_device` stays on the transport's device in
        rank order (true on ``nccl`` and its CPU stand-in, and on ``nccl_native`` when the
        engine has the rank fold; false on host transports)."""
        return all(self.allreduce_route(op) == "device" for op in LANE_OPS)

    def reduces_on_device(self) -> bool:
        """Whether :meth:`reduce_lanes` and :meth:`reduce_scalars` keep the values of Taichi
        fields on the device. The same on every rank; false with one rank."""
        return (
            self._size > 1
            and self._device_lanes
            and not self._check_lanes
            and self.allreduce_on_device()
        )

    def lane_buffer(self, count: int, dtype: Any) -> Any:
        """A zero-filled 1-D buffer of the transport's kind for :meth:`allreduce_device`.

        Allocate it once and reuse it: on ``nccl`` it is a CUDA tensor that kernels write by
        pointer. For a rank with nothing to contribute, fill its lanes with
        :func:`tidist.transport.allreduce.identity_value`.
        """
        allocate = getattr(self._transport, "allocate_buffer", None)
        if allocate is None:
            return np.zeros(int(count), dtype=np.dtype(dtype))
        return allocate(count, dtype)

    def allreduce_device(
        self,
        buffer: Any,
        op: str,
        *,
        lanes: int | None = None,
        order: str = "rank",
        check: bool = True,
    ) -> None:
        """Reduce the first ``lanes`` entries of a transport buffer over the ranks, in place.

        See :meth:`tidist.transport.BaseTransport.allreduce_device` for the arguments, the
        errors and what each ``order`` promises. A transport without its own allreduce gets
        the host route on a NumPy buffer.
        """
        method = getattr(self._transport, "allreduce_device", None)
        if method is not None:
            method(buffer, op, lanes=lanes, order=order, check=check)
            return
        error: BaseException | None = None
        count: Any = lanes
        payload = None
        try:
            if not isinstance(buffer, np.ndarray) or buffer.ndim != 1:
                raise TypeError("allreduce_device on this transport needs a 1-D numpy.ndarray")
            count = check_allreduce(op, buffer.dtype, lanes, buffer.shape[0], order)
            payload = buffer[:count].tobytes()
        except Exception as exc:
            if self._size == 1:
                raise
            error = exc
        if self._size == 1:
            return
        dtype = getattr(buffer, "dtype", None)
        fields = (op, dtype, count, order, "host", 0)
        payloads = agree_or_raise(self._transport, error, fields, payload, None)
        buffer[:count] = fold_payloads(payloads, buffer.dtype, op)

    def _device_route(self, field: Any, op: str) -> bool:
        """Whether :meth:`reduce_lanes` hands ``field`` to the device route."""
        if not self._device_lanes:
            return False
        accepts = getattr(self._transport, "accepts_buffer", None)
        return bool(accepts is not None and self.allreduce_route(op) == "device" and accepts(field))

    def _floats(self, values: Sequence[float], op: str) -> tuple[float, ...]:
        row = np.asarray(values, dtype=np.float64)
        if row.ndim != 1:
            raise ValueError(f"expected a flat tuple of floats, got shape {row.shape}")
        if self._size == 1:
            return tuple(row.tolist())
        self.collectives["host"] += 1
        rows = self._transport.allgather_array(np.ascontiguousarray(row))
        return tuple(fold_rank_order(rows, op).tolist())


def _is_scalar_field(field: Any) -> bool:
    from taichi.lang.field import ScalarField

    return isinstance(field, ScalarField)


def _check_lane_args(field: Any, lanes: Any, op: Any) -> tuple[int, tuple[int, ...]]:
    """Validate ``reduce_lanes`` arguments on this rank; return ``(lanes, shape)``."""
    if op not in LANE_OPS:
        raise ValueError(f"unknown reduction op {op!r}; expected one of {LANE_OPS}")
    if isinstance(lanes, (bool, float)):
        raise TypeError(f"lanes must be an int, got {lanes!r}")
    lanes = operator.index(lanes)
    shape = tuple(field.shape)
    if len(shape) != 1:
        raise ValueError(f"reduce_lanes needs a 1-D scalar field, got shape {shape}")
    if not 0 <= lanes <= shape[0]:
        raise ValueError(f"lanes must be in [0, {shape[0]}], got {lanes}")
    return lanes, shape


def _host_lanes(field: Any, shape: tuple[int, ...], op: str) -> tuple[np.ndarray, Any]:
    """The field on the host and its work dtype (float64 or int64)."""
    host = np.asarray(field.to_numpy())
    if host.shape != shape:
        raise ValueError(f"reduce_lanes needs a scalar field; to_numpy() gave {host.shape}")
    if host.dtype.kind == "f":
        work = np.float64
    elif host.dtype.kind in "iu":
        work = np.int64
    else:
        raise TypeError(f"reduce_lanes needs a float or integer field, got {host.dtype}")
    if op == "or" and work is np.float64:
        raise TypeError(f"'or' needs an integer field, got {host.dtype}")
    return host, work
