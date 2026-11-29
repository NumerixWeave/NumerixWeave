""":class:`SwitchableFEOperator`: one operator that forwards to a partial-assembly or a matrix-free backend."""

from typing import Any, Literal

from .base import FEOperatorBase, FEOpWork

Mode = Literal["partial", "mf"]


class SwitchableFEOperator(FEOperatorBase):
    """FE operator forwarding every call to the active backend (``mode`` is ``'partial'`` or ``'mf'``)."""

    def __init__(self, partial_op: FEOperatorBase, mf_op: FEOperatorBase, mode: Mode = "mf"):
        """Wrap both backends; they must have equal DOF counts (``AssertionError`` otherwise)."""
        super().__init__()

        assert partial_op.ndof() == mf_op.ndof(), (
            f"DOF mismatch: partial={partial_op.ndof()}, mf={mf_op.ndof()}"
        )

        self.partial_op = partial_op
        self.mf_op = mf_op
        self.mode: Mode = "mf"
        self.set_mode(mode)

    def set_mode(self, mode: Mode) -> None:
        """Switch the active backend; call :meth:`update_operator` afterwards if it may be stale."""
        if mode not in ("partial", "mf"):
            raise ValueError(f"Unknown mode: {mode}. Must be 'partial' or 'mf'")

        self.mode = mode

    def _active(self) -> FEOperatorBase:
        """Get currently active backend operator."""
        return self.partial_op if self.mode == "partial" else self.mf_op

    def ndof(self) -> int:
        """Return total DOF count."""
        return self._active().ndof()

    def assemble_residual(self, x, state, out_r) -> None:
        """Assemble residual using active backend."""
        self._stats["n_residual_evals"] += 1
        self._active().assemble_residual(x, state, out_r)

    def apply_A(self, v, state, out_y) -> None:
        """Apply tangent operator using active backend."""
        self._stats["n_matvec_evals"] += 1
        self._active().apply_A(v, state, out_y)

    def update_operator(self, state, policy: dict[str, Any] | None = None) -> None:
        """Update the tangent on both backends (``policy["update_inactive"]=False`` updates only the active one)."""
        policy = policy or {}
        update_inactive = policy.get("update_inactive", True)

        if update_inactive:
            self.partial_op.update_operator(state, policy)
            self.mf_op.update_operator(state, policy)
        else:
            self._active().update_operator(state, policy)

        self._stats["n_operator_updates"] += 1

    def apply_precond(self, r, state, out_z) -> None:
        """Apply preconditioner using active backend."""
        self._active().apply_precond(r, state, out_z)

    def energy(self, x, state) -> float | None:
        """Compute energy using active backend."""
        return self._active().energy(x, state)

    def stats(self) -> dict[str, int]:
        """Flat int stats: ``partial.*`` and ``mf.*`` backend counters, ``n_operator_updates``, ``mode_is_partial``."""
        s = dict(self._stats)

        for k, v in self.partial_op.stats().items():
            s[f"partial.{k}"] = int(v)

        for k, v in self.mf_op.stats().items():
            s[f"mf.{k}"] = int(v)

        s["mode_is_partial"] = 1 if self.mode == "partial" else 0

        return s

    def assemble_residual_free(
        self, u_hat, state, out_r_free, work: FEOpWork | None = None
    ) -> None:
        """Assemble residual in reduced space using active backend."""
        # stats are counted by the active backend
        self._active().assemble_residual_free(u_hat, state, out_r_free, work)

    def apply_A_free(self, v_hat, state, out_y_free, work: FEOpWork | None = None) -> None:
        """Apply tangent in reduced space using active backend."""
        self._active().apply_A_free(v_hat, state, out_y_free, work)
