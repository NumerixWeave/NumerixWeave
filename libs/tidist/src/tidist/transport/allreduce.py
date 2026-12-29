"""The lane allreduce shared by every transport: argument rules, folds and the host route.

:meth:`BaseTransport.allreduce_device` reduces the first ``lanes`` entries of a one-dimensional
message buffer over the ranks, in place. The buffer comes from the transport's own
:meth:`~tidist.transport.BaseTransport.allocate_buffer`: a NumPy array on a host transport, a
Torch tensor on ``nccl``, a Taichi ndarray view on ``nccl_native``. This module holds what
every transport shares: the table of operations and dtypes, the argument checks, the
agreement check across ranks, the rank-order fold, and the host route that the transports
without a device path use.

Arguments
    ``op`` is ``sum``, ``min``, ``max`` (float32, float64, int32, int64) or ``or`` (int32,
    int64). ``lanes`` is ``0 <= lanes <= min(buffer length, MAX_LANES)``; ``None`` means the
    whole buffer. One call reduces every lane with the same op. ``order`` is ``rank`` (fold
    the R contributions in ascending rank order, the default) or ``any`` (let the
    communication library choose the order).

Results
    * ``order="rank"`` computes :func:`fold_in_work_dtype` of the R contributions, the
      reference of every route: float lanes are folded in float64 in ascending rank order
      and rounded once to the buffer's dtype, integer lanes in int64 (a sum wraps to the
      buffer's width). Every NaN result, of any op, is the canonical quiet NaN of the
      buffer's dtype. Every rank receives the same bytes. A lane with no subnormal input,
      partial sum or result has the reference's bits on every route, and so the same bits
      as :meth:`tidist.reductions.CommReductions.reduce_lanes` on the same values. A lane
      where a subnormal appears as an input, a partial sum or the result may differ between
      routes, for two measured reasons: the engine fold on CUDA
      (``ti.nw.linalg.fold_ranks_into``, the ``nccl_native`` device route) treats subnormals
      in float32 sums differently, and on an arm64 CPU ``ti.init`` turns on flush-to-zero
      for the calling thread, so the host fold itself, run in that process, flushes float32
      and float64 subnormals from then on.
    * ``order="any"`` is exact for integers and for ``min`` and ``max`` of finite floats. A
      float sum is whatever association the library picks, at the buffer's width, so it can
      differ from the rank-order fold in rounding and, when a partial sum leaves the finite
      range at that width (float32 ``[M, M, -M]`` with M the largest finite value), even in
      kind. NaN payloads and the sign of a zero tie in ``min``/``max`` are not promised.
      ``or`` always runs in rank order (NCCL has no bitwise reduction).

Agreement across ranks
    Every rank sends one fixed record (:data:`Record`): its local refusal if any (invalid
    arguments, a stream the fence cannot order, device work that failed earlier), op,
    dtype, lane count, order, route, and its count of posted, un-waited exchanges. With
    ``check=True`` (the default) the records are gathered before anything else and every
    rank raises the same :class:`~tidist.transport.TransportError` if any rank refused or
    any two differ; nothing is sent then. The host route always sends its record in its one
    gather, so it always checks. This agreement is a host collective: the call waits on the
    host for it even under ``fence="stream"``.

    ``check`` itself must be the same on every rank: it is a precondition of the
    collective, not something the agreement can check, because an unchecked device call
    posts NCCL work while a checked one waits in the host gather.

    ``check=False`` on a device route skips that gather and gives all of this up: a rank
    that refuses raises alone, and ranks that disagree on op, dtype, lanes, order, route or
    pending exchanges post mismatched NCCL work, which hangs until the watchdog or reads the
    wrong count.

Order with exchanges
    The device collectives share the NCCL group of the exchanges, and NCCL runs a group's
    work in the order each rank issued it. So every rank must issue its exchanges and its
    allreduces on that group in the same program order, the rule the exchanges already
    follow. A pending exchange (posted, not yet waited) is allowed: every rank has posted it
    before the collective, so each rank's queue holds the same point-to-point batch ahead of
    the collective and both complete. The checked agreement compares the counts of posted,
    un-waited exchanges and refuses when they differ, which catches a rank that posted an
    exchange the others have not. It is a count check, not proof of a matching order (one
    empty post and one unmatched post both count one; a rank that already waited a matched
    exchange counts one fewer): matching exchange order stays the caller's precondition.
"""

from __future__ import annotations

import operator
from typing import Any

import numpy as np

from .base import TransportError

ALLREDUCE_OPS = ("sum", "min", "max", "or")
"""Operations :meth:`~tidist.transport.BaseTransport.allreduce_device` accepts."""

ALLREDUCE_DTYPES: tuple[np.dtype, ...] = tuple(
    np.dtype(t) for t in (np.float32, np.float64, np.int32, np.int64)
)
"""Buffer dtypes of an allreduce; ``or`` takes the integer ones only."""

ALLREDUCE_ORDERS = ("rank", "any")
"""``rank``: fold in ascending rank order (bitwise reproducible); ``any``: library order."""

MAX_LANES = 128
"""Most lanes one allreduce reduces."""

ROUTES = ("device", "host")
"""How a transport runs an allreduce: on the buffer's device, or through the host."""

__all__ = [
    "ALLREDUCE_DTYPES",
    "ALLREDUCE_OPS",
    "ALLREDUCE_ORDERS",
    "MAX_LANES",
    "ROUTES",
    "Record",
    "agree",
    "agree_or_raise",
    "check_allreduce",
    "check_records",
    "finish_lanes",
    "fold_in_work_dtype",
    "fold_payloads",
    "fold_rank_order",
    "identity_value",
    "make_record",
]


def fold_rank_order(rows: np.ndarray, op: str) -> np.ndarray:
    """Fold the rows of ``rows`` (axis 0, one row per rank) in ascending rank order.

    Args:
        rows: array of shape ``(R, ...)`` with R >= 1; float or integer.
        op: ``sum``, ``min``, ``max`` or ``or`` (``or`` for integer rows only).

    Returns:
        A new array of shape ``rows.shape[1:]`` and the dtype of ``rows``. The result depends
        only on the values and their rank order:

        * ``sum``: ``((row0 + row1) + row2) + ...`` element by element in the rows' dtype.
        * ``min`` / ``max``: a later rank replaces the running value only when strictly
          smaller (larger), so on a tie, including ``0.0`` against ``-0.0``, the lower
          rank's value is kept. A NaN in any row makes that element the canonical quiet NaN.
        * ``or``: bitwise OR.

    Raises:
        ValueError: unknown ``op``, or no rows.
        TypeError: ``or`` on non-integer rows.
    """
    rows = np.asarray(rows)
    if op not in ALLREDUCE_OPS:
        raise ValueError(f"unknown reduction op {op!r}; expected one of {ALLREDUCE_OPS}")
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


def fold_in_work_dtype(rows: np.ndarray, op: str) -> np.ndarray:
    """:func:`fold_rank_order` in float64 (float rows) or int64 (integer rows), rounded once
    back to the rows' dtype, with every NaN replaced by the canonical quiet NaN of that dtype.

    This is the reference every ``order="rank"`` route reproduces bit for bit on lanes with
    no subnormal input, partial sum or result (see the module docstring for the exception).
    Its own result on subnormals depends on the thread's floating-point mode: after
    ``ti.init`` on an arm64 CPU it flushes them."""
    rows = np.asarray(rows)
    work = np.float64 if rows.dtype.kind == "f" else np.int64
    return finish_lanes(fold_rank_order(rows.astype(work, copy=False), op), rows.dtype)


def finish_lanes(folded: np.ndarray, dtype: Any) -> np.ndarray:
    """Round a work-dtype fold once to ``dtype`` and write every NaN as the canonical quiet
    NaN of ``dtype``: hardware differs in the sign and payload of a NaN that arithmetic or a
    narrowing cast produces, so this keeps the bytes equal on every route."""
    out = np.asarray(folded).astype(dtype)
    if out.dtype.kind == "f":
        out[np.isnan(out)] = np.array(np.nan, dtype=out.dtype)
    return out


def identity_value(op: str, dtype: Any) -> Any:
    """The value a rank with nothing to contribute puts in a lane: it leaves the result as is.

    ``sum`` and ``or``: 0. ``min``: ``+inf`` (floats) or the dtype's largest value. ``max``:
    ``-inf`` or the dtype's smallest value.
    """
    dt = np.dtype(dtype)
    if op not in ALLREDUCE_OPS:
        raise ValueError(f"unknown reduction op {op!r}; expected one of {ALLREDUCE_OPS}")
    if op in ("sum", "or"):
        return dt.type(0)
    if dt.kind == "f":
        return dt.type(np.inf if op == "min" else -np.inf)
    info = np.iinfo(dt)
    return dt.type(info.max if op == "min" else info.min)


def check_allreduce(op: Any, dtype: Any, lanes: Any, length: int, order: Any) -> int:
    """Validate the arguments of one allreduce on this rank; return the lane count.

    Raises:
        ValueError: unknown ``op`` or ``order``, or ``lanes`` outside
            ``[0, min(length, MAX_LANES)]``.
        TypeError: a dtype outside :data:`ALLREDUCE_DTYPES`, ``or`` on a float buffer, or a
            non-integer ``lanes``.
    """
    if op not in ALLREDUCE_OPS:
        raise ValueError(f"unknown reduction op {op!r}; expected one of {ALLREDUCE_OPS}")
    if order not in ALLREDUCE_ORDERS:
        raise ValueError(f"unknown order {order!r}; expected one of {ALLREDUCE_ORDERS}")
    dt = np.dtype(dtype)
    if dt not in ALLREDUCE_DTYPES:
        names = ", ".join(str(d) for d in ALLREDUCE_DTYPES)
        raise TypeError(f"allreduce buffer dtype {dt} is not one of {names}")
    if op == "or" and dt.kind != "i":
        raise TypeError(f"'or' needs an integer buffer, got {dt}")
    if lanes is None:
        lanes = length
    if isinstance(lanes, (bool, float)):
        raise TypeError(f"lanes must be an int, got {lanes!r}")
    lanes = operator.index(lanes)
    if not 0 <= lanes <= length:
        raise ValueError(f"lanes must be in [0, {length}] for this buffer, got {lanes}")
    if lanes > MAX_LANES:
        raise ValueError(f"an allreduce takes at most {MAX_LANES} lanes, got {lanes}")
    return lanes


Record = tuple[str, str, str, int, str, str, int]
"""What one rank sends to agree on an allreduce: ``(error, op, dtype, lanes, order, route,
pending)``. ``error`` is empty when the call is valid on that rank, else the local refusal;
``pending`` counts this rank's posted, un-waited exchanges on a device route (0 otherwise).
Every field is a plain string or int, so every rank can decode every record."""


def make_record(
    error: str, op: Any, dtype: Any, lanes: Any, order: Any, route: str, pending: int
) -> Record:
    """A :data:`Record` from possibly invalid arguments (each shown as text, cut short)."""

    def text(value: Any) -> str:
        return str(getattr(value, "name", value))[:40]

    count = lanes if isinstance(lanes, int) and not isinstance(lanes, bool) else -1
    return (error[:300], text(op), text(dtype), count, text(order), route, int(pending))


def check_records(gathered: list[Record]) -> None:
    """Raise the same :class:`TransportError` on every rank unless every record is valid and
    all agree.

    The message is built from the rank-ordered list alone, so every rank raises the same
    text: first the local refusals, if any rank had one, else every rank's reduction.
    """
    refusals = [(r, record[0]) for r, record in enumerate(gathered) if record[0]]
    if refusals:
        detail = "; ".join(f"rank {r}: {error}" for r, error in refusals)
        raise TransportError(f"allreduce_device refused on some rank, nothing was sent ({detail})")
    if len({record[1:] for record in gathered}) <= 1:
        return
    detail = "; ".join(
        f"rank {r}: {op} {dtype} x {lanes}, order {order}, route {route}, "
        f"pending exchanges {pending}"
        for r, (_, op, dtype, lanes, order, route, pending) in enumerate(gathered)
    )
    raise TransportError(f"allreduce_device: ranks passed different reductions ({detail})")


def agree(
    transport: Any, record: Record, payload: bytes | None, timeout: float | None
) -> list[bytes | None]:
    """Gather ``(record, payload)`` from every rank, check the records, return the payloads.

    This is the only gather format of the allreduce: the agreement of a device route
    (``payload=None``) and the host route (``payload`` = this rank's lanes) send the same
    pair, so ranks that disagree even about the route decode each other's records and raise
    the same error.
    """
    gathered = transport.allgather_object((record, payload), timeout=timeout)
    check_records([tuple(item[0]) for item in gathered])
    return [item[1] for item in gathered]


def agree_or_raise(
    transport: Any,
    error: BaseException | None,
    fields: tuple[Any, Any, Any, Any, str, int],
    payload: bytes | None,
    timeout: float | None,
) -> list[bytes | None]:
    """:func:`agree` with this rank's local failure (or ``None``) as the record's error.

    ``fields`` is ``(op, dtype, lanes, order, route, pending)``. On a refusing rank the
    common :class:`TransportError` is raised from the local exception.
    """
    message = "" if error is None else f"{type(error).__name__}: {error}"
    try:
        return agree(transport, make_record(message, *fields), payload, timeout)
    except TransportError as exc:
        if error is not None and exc.__cause__ is None:
            raise exc from error
        raise


def fold_payloads(payloads: list[bytes | None], dtype: np.dtype, op: str) -> np.ndarray:
    """The host route's fold of the gathered lanes (every payload present after the check)."""
    rows = np.stack([np.frombuffer(p, dtype=dtype) for p in payloads])  # type: ignore[arg-type]
    return fold_in_work_dtype(rows, op)
