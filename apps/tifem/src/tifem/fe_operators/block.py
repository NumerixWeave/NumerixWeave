""":class:`BlockOperator`: diagonal field operators plus off-diagonal couplings as one block system.

Supports staggered (row-subset) application and a block-Jacobi preconditioner.
"""

from typing import Any

import taichi as ti

try:
    from .base import FEOperatorBase
    from .couplings import CouplingOperatorBase
except ImportError:
    pass


Pair = tuple[str, str]


@ti.kernel
def zero_kernel(vec: ti.template()):
    """Zero out a vector."""
    for i in range(vec.shape[0]):
        vec[i] = 0.0


class BlockOperator(FEOperatorBase):
    """Block operator over named fields: ``diag_ops[f]`` on the diagonal, ``couplings[(i, j)]`` off it.

    Works on dicts of per-field vectors; the flat-vector ``FEOperatorBase`` methods
    exist only for ``isinstance`` checks and raise ``NotImplementedError``.
    """

    def __init__(
        self,
        diag_ops: dict[str, "FEOperatorBase"],
        couplings: dict[Pair, "CouplingOperatorBase"] | None = None,
    ):
        """Bind diagonal operators (field -> operator) and couplings ((row, col) -> operator)."""
        super().__init__()
        # Constraints are handled per field by the diagonal operators.
        self.constraints = None
        self.bc_context = None

        self.diag_ops = dict(diag_ops)
        self.couplings = dict(couplings or {})

        for i, j in self.couplings:
            if i not in self.diag_ops:
                raise ValueError(f"Coupling row field '{i}' not in diag_ops")
            if j not in self.diag_ops:
                raise ValueError(f"Coupling col field '{j}' not in diag_ops")

    def fields(self) -> list:
        """Get list of field names."""
        return list(self.diag_ops.keys())

    def ndof(self, field: str | None = None) -> int:
        """DOF count of ``field``, or the total over all fields when ``None``."""
        if field is None:
            return sum(op.ndof() for op in self.diag_ops.values())
        return self.diag_ops[field].ndof()

    def total_ndof(self) -> int:
        """Get total DOF count across all fields."""
        return self.ndof()

    def assemble_residual(self, x, state, out_r) -> None:
        """Not supported: raises ``NotImplementedError``; use :meth:`assemble_residual_blocks`."""
        raise NotImplementedError(
            "BlockOperator requires block-partitioned vectors. "
            "Use assemble_residual_blocks() instead."
        )

    def apply_A(self, v, state, out_y) -> None:
        """Not supported: raises ``NotImplementedError``; use :meth:`apply_A_blocks`."""
        raise NotImplementedError(
            "BlockOperator requires block-partitioned vectors. Use apply_A_blocks() instead."
        )

    def update_operator(self, state, policy: dict[str, Any] | None = None) -> None:
        """Update all diagonal block operators."""
        self._stats["n_operator_updates"] += 1
        self.update_operator_blocks(state, policy)

    def apply_precond(self, r, state, out_z) -> None:
        """Not supported: raises ``NotImplementedError``; use :meth:`apply_precond_blocks`."""
        raise NotImplementedError(
            "BlockOperator requires block-partitioned vectors. Use apply_precond_blocks() instead."
        )

    def energy(self, x, state) -> float | None:
        """Always ``None``: no energy functional at block level."""
        return None

    def apply_A_blocks(
        self,
        v_blocks: dict[str, ti.Field],
        state,
        y_blocks: dict[str, ti.Field],
        *,
        active_row_blocks: set[str] | None = None,
        active_couplings: set[Pair] | None = None,
    ) -> None:
        """Block matvec ``y = A v`` over ``active_row_blocks`` only.

        Active rows are zeroed, then diagonal and coupling contributions accumulate;
        inactive rows are left unchanged.
        """
        rows = active_row_blocks or set(self.fields())

        for i in rows:
            zero_kernel(y_blocks[i])

        for i in rows:
            self.diag_ops[i].apply_A(v_blocks[i], state, y_blocks[i])

        if active_couplings is None:
            active_couplings = set(self.couplings.keys())

        for (i, j), Aij in self.couplings.items():
            if i in rows and (i, j) in active_couplings:
                Aij.apply(v_blocks[j], state, y_blocks[i])

    def assemble_residual_blocks(
        self,
        x_blocks: dict[str, ti.Field],
        state,
        r_blocks: dict[str, ti.Field],
        *,
        active_row_blocks: set[str] | None = None,
    ) -> None:
        """Assemble the residual for each active row block."""
        rows = active_row_blocks or set(self.fields())

        for i in rows:
            self.diag_ops[i].assemble_residual(x_blocks[i], state, r_blocks[i])

    def update_operator_blocks(self, state, policy: dict[str, Any] | None = None) -> None:
        """Update all diagonal block operators."""
        for op in self.diag_ops.values():
            op.update_operator(state, policy)

    def apply_precond_blocks(
        self,
        r_blocks: dict[str, ti.Field],
        state,
        z_blocks: dict[str, ti.Field],
    ) -> None:
        """Block-Jacobi preconditioner ``z = P^{-1} r`` (couplings ignored)."""
        for field in self.fields():
            self.diag_ops[field].apply_precond(r_blocks[field], state, z_blocks[field])

    def stats(self) -> dict[str, int]:
        """Field-prefixed stats from every diagonal block (e.g. ``u.n_matvec_evals``)."""
        stats = {}

        for field, op in self.diag_ops.items():
            for k, v in op.stats().items():
                stats[f"{field}.{k}"] = int(v)

        return stats
