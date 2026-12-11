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

Which solvers accept a provider with more than one rank
    Only those whose every reduction site goes through the provider: today
    :class:`~tisolvers.linear.minres.MINRESSolver` with the identity preconditioner. Every
    other solver refuses such a provider at construction with
    :class:`DistributedReductionsUnsupported` (fail closed), because a reduction left
    rank-local would silently compute a wrong answer or let ranks take different branches.
"""

import operator
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "SERIAL_REDUCTIONS",
    "DistributedReductionsUnsupported",
    "ReductionProvider",
    "SerialReductions",
    "is_distributed",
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

        Raises:
            ValueError: unknown ``op``, a field that is not 1-D, or ``lanes`` outside
                ``[0, field.shape[0]]``.
            TypeError: a non-integer ``lanes``.
        """
        if op not in _LANE_OPS:
            raise ValueError(f"unknown reduction op {op!r}; expected one of {_LANE_OPS}")
        if isinstance(lanes, (bool, float)):
            raise TypeError(f"lanes must be an int, got {lanes!r}")
        lanes = operator.index(lanes)
        shape = tuple(field.shape)
        if len(shape) != 1:
            raise ValueError(f"reduce_lanes needs a 1-D scalar field, got shape {shape}")
        if not 0 <= lanes <= shape[0]:
            raise ValueError(f"lanes must be in [0, {shape[0]}], got {lanes}")
        return None


SERIAL_REDUCTIONS: ReductionProvider = SerialReductions()
"""Shared identity provider; the default of every solver's ``reductions`` argument."""


class DistributedReductionsUnsupported(NotImplementedError):
    """A solver or option whose reductions are not routed was given more than one rank."""


def is_distributed(reductions: ReductionProvider) -> bool:
    """True if ``reductions`` spans more than one rank."""
    return reductions.world_size() > 1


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
        f"{solver} cannot run on {world_size} ranks: {reason}. Only MINRESSolver with the "
        "identity preconditioner supports a distributed reduction provider; pass "
        "reductions=None (or a one-rank provider) to run this solver serially."
    )


def refuse_distributed_inner_solver(owner: str, inner: Any) -> None:
    """Refuse an injected inner solver whose provider spans more than one rank.

    An outer solver (Newton, arc length, PDAS) computes its own norms rank-locally, so it
    cannot drive a distributed inner solve even when the inner solver itself is routed.
    """
    provider = getattr(inner, "reductions", None)
    if provider is not None and is_distributed(provider):
        refuse_distributed_solver(
            owner,
            provider.world_size(),
            f"its injected inner solver {type(inner).__name__} spans "
            f"{provider.world_size()} ranks, but {owner}'s own reductions are rank-local",
        )
