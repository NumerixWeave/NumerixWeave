"""Abstract off-diagonal coupling operators (:class:`CouplingOperatorBase`) for block systems."""

from abc import ABC, abstractmethod


class CouplingOperatorBase(ABC):
    """Off-diagonal block ``A_ij`` mapping a block-``j`` vector into block ``i``.

    ``apply`` must accumulate (``+=``) into ``out_y_i``; :class:`BlockOperator`
    zeroes the output before calling the diagonal and coupling operators.
    """

    def __init__(self, row: str, col: str):
        """Bind the destination (``row``, i) and source (``col``, j) field names."""
        self.row = row
        self.col = col

    @abstractmethod
    def apply(self, v_j, state, out_y_i) -> None:
        """Accumulate ``out_y_i += A_ij v_j``; never zero or overwrite ``out_y_i``."""
        raise NotImplementedError
