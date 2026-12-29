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
        self._updates = 0  # tangent key when the active backend keeps no revision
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

        self._updates += 1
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

    def cohesive_element_tangents(self):
        """The active backend's cohesive element tangents; ``None`` if it has no cohesive part.

        hp_multigrid builds its matrix from this, so a wrapper that did not forward it
        would leave the cohesive terms out of the preconditioner without an error.
        """
        get = getattr(self._active(), "cohesive_element_tangents", None)
        return get() if callable(get) else None

    def load_tangent_node_blocks(self, positive_only: bool | None = None):
        """The active backend's roller (tangent-load) node blocks; ``None`` without them.

        Forwarded for the same reason as :meth:`cohesive_element_tangents`.
        """
        get = getattr(self._active(), "load_tangent_node_blocks", None)
        if not callable(get):
            return None
        return get() if positive_only is None else get(positive_only=positive_only)

    def tangent_interface_parts(self):
        """The active backend's consistent interface parts of ``apply_A`` (``[]`` if none)."""
        get = getattr(self._active(), "tangent_interface_parts", None)
        if callable(get):
            return get()
        parts = (self.cohesive_element_tangents(), self.load_tangent_node_blocks(False))
        return [p for p in parts if p is not None]

    def preconditioner_interface_parts(self):
        """The active backend's interface parts of the preconditioner matrix (``[]`` if none)."""
        get = getattr(self._active(), "preconditioner_interface_parts", None)
        if callable(get):
            return get()
        return [p for p in (self.cohesive_element_tangents(), self.load_tangent_node_blocks()) if p]

    @property
    def tangent_revision(self):
        """A key that changes whenever the tangent hp_multigrid sees may have changed.

        ``(mode, revision)`` of the active backend; switching backends therefore counts as a
        new tangent even at equal assembly counts. A backend that keeps no revision is keyed
        on the mode and this wrapper's :meth:`update_operator` calls instead, so a mode switch
        or an update always gives a new key.
        """
        rev = getattr(self._active(), "tangent_revision", None)
        return (self.mode, rev) if rev is not None else ("updates", self.mode, self._updates)

    def assemble_residual_free(
        self, u_hat, state, out_r_free, work: FEOpWork | None = None
    ) -> None:
        """Assemble residual in reduced space using active backend."""
        # stats are counted by the active backend
        self._active().assemble_residual_free(u_hat, state, out_r_free, work)

    def apply_A_free(self, v_hat, state, out_y_free, work: FEOpWork | None = None) -> None:
        """Apply tangent in reduced space using active backend."""
        self._active().apply_A_free(v_hat, state, out_y_free, work)
