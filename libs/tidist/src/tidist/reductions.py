"""Host reductions whose results are bitwise identical on every rank.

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

FLOAT_OPS = ("sum", "min", "max")
"""Fold operations on float64 values."""

LANE_OPS = ("sum", "min", "max", "or")
"""Operations :meth:`CommReductions.reduce_lanes` accepts; ``or`` needs an integer field."""

BITS_LIMIT = 1 << 63
"""``or_bits`` takes values in ``[0, BITS_LIMIT)``: they travel as int64."""

__all__ = ["BITS_LIMIT", "FLOAT_OPS", "LANE_OPS", "CommReductions", "fold_rank_order"]


def fold_rank_order(rows: np.ndarray, op: str) -> np.ndarray:
    """Fold the rows of ``rows`` (axis 0, one row per rank) in ascending rank order.

    Args:
        rows: array of shape ``(R, ...)`` with R >= 1; float or integer.
        op: ``sum``, ``min``, ``max`` or ``or`` (``or`` for integer rows only).

    Returns:
        A new array of shape ``rows.shape[1:]`` and the dtype of ``rows``. The rules are in
        the module docstring; the result depends only on the values and their rank order.

    Raises:
        ValueError: unknown ``op``, or no rows.
        TypeError: ``or`` on non-integer rows.
    """
    rows = np.asarray(rows)
    if op not in LANE_OPS:
        raise ValueError(f"unknown reduction op {op!r}; expected one of {LANE_OPS}")
    if rows.ndim < 1 or rows.shape[0] < 1:
        raise ValueError(f"fold_rank_order needs at least one row, got shape {rows.shape}")
    is_float = rows.dtype.kind == "f"
    if op == "or" and rows.dtype.kind not in "iu":
        raise TypeError(f"'or' needs integer rows, got {rows.dtype}")
    acc = rows[0].copy()
    if is_float and op in ("min", "max"):
        nan = np.isnan(acc)
    for row in rows[1:]:
        if op == "sum":
            acc = acc + row
        elif op == "or":
            acc = acc | row
        else:
            replace = row < acc if op == "min" else row > acc
            acc = np.where(replace, row, acc)
            if is_float:
                nan = nan | np.isnan(row)
    if is_float and op in ("min", "max"):
        acc = np.where(nan, np.array(np.nan, dtype=acc.dtype), acc)
    return np.asarray(acc, dtype=rows.dtype)


class CommReductions:
    """Rank-order host reductions over a transport; the tisolvers reduction provider.

    Every method except :meth:`world_size` is a collective (see the module docstring). With
    one rank each method is the identity and nothing touches the transport.
    """

    def __init__(self, transport: Transport) -> None:
        self._transport = transport
        self._size = transport.size()

    def __repr__(self) -> str:
        return f"CommReductions(rank={self._transport.rank()}, size={self._size})"

    def world_size(self) -> int:
        """Number of ranks R."""
        return self._size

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
        fields are folded in int64. The data goes through the host: one copy to a host
        array, one gather, one copy back, so the call synchronizes with the device.

        Raises:
            ValueError: unknown ``op``, a field that is not 1-D, or ``lanes`` out of range.
            TypeError: ``or`` on a float field, or a non-integer ``lanes``.
        """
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
        if self._size == 1:
            return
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
        rows = self._transport.allgather_array(np.ascontiguousarray(host[:lanes], dtype=work))
        host = host.copy()
        host[:lanes] = fold_rank_order(rows, op).astype(host.dtype)
        field.from_numpy(host)

    def _floats(self, values: Sequence[float], op: str) -> tuple[float, ...]:
        row = np.asarray(values, dtype=np.float64)
        if row.ndim != 1:
            raise ValueError(f"expected a flat tuple of floats, got shape {row.shape}")
        if self._size == 1:
            return tuple(row.tolist())
        rows = self._transport.allgather_array(np.ascontiguousarray(row))
        return tuple(fold_rank_order(rows, op).tolist())
