"""Sub-cycled explicit concentration update for an implicit-φ step (issue #977 item 4, option A).

``SubcycledConcentrationStage`` replaces ``compute_c`` in a step plan: it runs the model's own
forward-Euler ``compute_c`` ``n_sub`` times at ``dt / n_sub``, re-solving the per-cell
partition and refreshing ``D_alpha phi_alpha`` (``repartition``) before every sub-step but the
first, with ``antitrapping_current`` frozen at its macro-step value. ``n_sub = ceil(dt / (safety * dt_c))`` keeps
every sub-step at or below the explicit diffusion limit. A sub-cycle that leaves an
inadmissible state (``nonfinite_state_fields``: inf/NaN, or c outside [0, 1]) or, opt-in, an
unconverged partition is rolled back to the step-start ``c`` / ``c_i`` and retried with
``cut_factor`` times more sub-steps up to ``max_substeps``, then raises. The first sub-step reads
``D_alpha phi_alpha`` of the phase before its simplex projection and the later ones that of the
projected phase, so a retry also needs the first one back. It is recomputed on demand
(``restore_coefficient``) rather than kept: a step that does not retry pays nothing for it.

Why this is not ``ticonstit.bricks.substepping.apply_substepped``: that ladder is a per-point
``@ti.func`` (one Gauss point, one thread; a J2-shaped ``step_fn``). A field sub-step needs a
kernel boundary between sub-steps because every cell's stencil reads its neighbours at the
previous sub-step, so the ladder lives on the host and launches whole-field kernels. The
pattern (equal sub-increments with ``dt`` split, restart from the pre-step snapshot, bounded
growth of the count, loud failure on exhaustion) is the same; see lesson L017 for the split.
The snapshots and roll-backs are whole-field copies through ``tisolvers.utils.native_field``.

On an x-slab ``compute_c`` reads ghost planes of three fields, and a sub-step runs in this order:

1. ``repartition`` rewrites ``D_phi_i`` and ``c_i`` on the owned planes (not before the first
   sub-step of a step);
2. the stage refreshes the ghost planes of those two fields. Refreshing before the
   re-partition would hand the neighbour the coefficients of the previous sub-step;
3. ``compute_c`` reads them, then the boundary writeback.

The first sub-step of a step needs no refresh of the stage: the strategy completed the
exchanges its step plan declares, with the pre-advance values. The first sub-step of a retry does,
because the abandoned attempt overwrote both fields and the roll-back restores owned planes. The antitrapping current is frozen, so its
one exchange per step is the strategy's. Whether an attempt is accepted is decided on counts
summed over the ranks, so every rank accepts, retries or raises together.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import taichi as ti

from tisolvers.utils import native_field

#: The fields ``repartition`` rewrites and ``compute_c`` reads at a neighbour.
_REWRITTEN_FIELDS = ("D_phi_i", "c_i")

# Same ceiling as the ticonstit ladder: ``n_sub *= cut_factor`` cannot overflow an i32.
_MAX_SUBSTEPS_CAP = 1 << 20


@dataclass(frozen=True)
class SubcyclePolicy:
    """Host-side sub-cycle knobs.

    ``substeps``: ``"auto"`` takes ``ceil(dt / (safety * dt_c))`` per step; an integer is used
    as is. ``max_substeps`` / ``cut_factor``: the retry ladder on an inadmissible sub-cycle.
    """

    substeps: int | Literal["auto"] = "auto"
    safety: float = 1.0
    max_substeps: int = 1024
    cut_factor: int = 2
    #: Also retry when the per-cell partition Newton reports non-convergence during the
    #: sub-cycle. Off by default: the bounded Newton flags ~2 % of its calls at a 1e-10
    #: tolerance on a finite, in-bounds state, so the count is reported, not acted on.
    retry_on_partition_nonconvergence: bool = False

    def __post_init__(self) -> None:
        if self.substeps != "auto" and (not isinstance(self.substeps, int) or self.substeps < 1):
            raise ValueError(f"substeps must be 'auto' or an integer >= 1, got {self.substeps!r}")
        if not (self.safety > 0.0):
            raise ValueError(f"safety must be > 0, got {self.safety}")
        if self.max_substeps < 1 or self.max_substeps > _MAX_SUBSTEPS_CAP:
            raise ValueError(
                f"max_substeps must be in [1, {_MAX_SUBSTEPS_CAP}], got {self.max_substeps}"
            )
        if self.cut_factor < 2:
            raise ValueError(
                f"cut_factor must be >= 2 for the ladder to terminate, got {self.cut_factor}"
            )


@dataclass(frozen=True)
class SubcycleResult:
    """Outcome of the last :meth:`SubcycledConcentrationStage.__call__`."""

    n_sub: int
    retries: int
    dt: float
    #: Partition-Newton calls that ended unconverged during the accepted sub-cycle, on every
    #: rank together.
    partition_nonconverged: int = 0


class WholeGrid:
    """The rank operations of a stage on one whole grid: nothing to exchange or to sum."""

    def refresh(self, name: str) -> None:
        """No ghost planes."""

    def sum_over_ranks(self, values: tuple[float, ...]) -> tuple[float, ...]:
        return values


@ti.data_oriented
class SubcycledConcentrationStage:
    """Zero-argument post-advance stage: ``compute_c`` sub-cycled at ``dt / n_sub``.

    ``model`` must expose ``dt`` (0-D field), ``dt_c``, ``c``, ``c_i``, ``compute_c``,
    ``repartition``, ``nonfinite_state_fields`` and ``partition_nonconverged_count``
    (``KKSModel``). ``boundary_plan`` (the model's bound runtime) gets ``final_writeback`` after
    every sub-step so Dirichlet ``c`` slabs are current before the next stencil read; with
    ``n_sub == 1`` the stage runs exactly ``compute_c``, ``ti.sync``, ``final_writeback``, so a
    step at or below ``dt_c`` is bitwise the un-sub-cycled one.

    ``ops`` supplies ``refresh(name)``, which makes the ghost planes of a model field current,
    and ``sum_over_ranks(values)``; an x-slab run passes its
    :class:`~tipf.parallel.implicit.SlabImplicitOps`. ``dt`` and ``dt_c`` must be the same on
    every rank, since the sub-step count follows from them. The default is a whole grid.

    ``restore_coefficient()`` puts ``D_phi_i`` back on the owned cells as the first sub-step of
    the step read it, before a retry. A model with a ``D_phi_i`` field needs it.
    """

    def __init__(
        self,
        model: Any,
        policy: SubcyclePolicy,
        *,
        boundary_plan: Any | None = None,
        ops: Any | None = None,
        restore_coefficient: Callable[[], None] | None = None,
    ):
        for name in (
            "dt",
            "dt_c",
            "c",
            "c_i",
            "compute_c",
            "repartition",
            "nonfinite_state_fields",
        ):
            if not hasattr(model, name):
                raise TypeError(
                    f"SubcycledConcentrationStage needs model.{name}; {type(model).__name__} has none."
                )
        if restore_coefficient is None and hasattr(model, "D_phi_i"):
            raise TypeError(
                "SubcycledConcentrationStage needs restore_coefficient for a model with D_phi_i: "
                "a retry would start from the diffusion coefficients of the rejected attempt."
            )
        self._restore_coefficient = restore_coefficient
        self._model = model
        self.policy = policy
        self._boundary_plan = boundary_plan
        self._ops = ops if ops is not None else WholeGrid()
        c, c_i = model.c, model.c_i
        dims = tuple(int(d) for d in c.shape)
        self._c_old = ti.Vector.field(int(getattr(c, "n", 1)), c.dtype, shape=dims)
        self._c_i_old = ti.Matrix.field(int(c_i.n), int(c_i.m), c_i.dtype, shape=dims)
        self.last: SubcycleResult = SubcycleResult(n_sub=0, retries=0, dt=0.0)

    def planned_substeps(self, dt: float) -> int:
        """The sub-step count the policy gives for ``dt`` before any retry."""
        if self.policy.substeps != "auto":
            return int(self.policy.substeps)
        limit = self.policy.safety * float(self._model.dt_c)
        if limit <= 0.0:
            raise ValueError(f"model.dt_c must be > 0, got {self._model.dt_c}")
        # A tiny tolerance so dt == k * limit gives k, not k + 1.
        return max(1, math.ceil(float(dt) / limit - 1e-12))

    def floating_fields(self) -> dict[str, ti.Field]:
        """Snapshots, for the precision registry."""
        prefix = "tipf.integrators.subcycle.SubcycledConcentrationStage"
        return {f"{prefix}._c_old": self._c_old, f"{prefix}._c_i_old": self._c_i_old}

    def snapshot_fields(self) -> dict[str, ti.Field]:
        """The roll-back snapshots by short name, for the allocation records."""
        return {"c_old": self._c_old, "c_i_old": self._c_i_old}

    def __call__(self) -> None:
        model = self._model
        dt = float(model.dt[None])
        n_sub = self.planned_substeps(dt)
        if n_sub == 1:
            self._one_substep(first=True, refresh=False)
            self.last = SubcycleResult(n_sub=1, retries=0, dt=dt)
            return

        native_field.copy(self._c_old, model.c)
        native_field.copy(self._c_i_old, model.c_i)
        retries = 0
        try:
            while True:
                # Partition failures are counted from here: the phi Newton's own partition
                # calls (hundreds per step) must not be charged to the sub-cycle.
                nonconverged_at_entry = self._nonconverged_count()
                model.dt[None] = dt / n_sub
                for q in range(n_sub):
                    self._one_substep(first=(q == 0), refresh=(q > 0 or retries > 0))
                # The counter is int32 and may wrap; the difference modulo 2**32 is exact.
                local = (self._nonconverged_count() - nonconverged_at_entry) % 2**32
                inadmissible, total = self._ops.sum_over_ranks(
                    (float(bool(model.nonfinite_state_fields())), float(local))
                )
                nonconverged = int(total)
                if self._clean(inadmissible > 0.0, nonconverged):
                    break
                # Roll back and refine; the growth test cannot overflow (ticonstit ladder rule).
                native_field.copy(model.c, self._c_old)
                native_field.copy(model.c_i, self._c_i_old)
                cf, ms = self.policy.cut_factor, self.policy.max_substeps
                if n_sub > ms // cf:
                    raise RuntimeError(
                        "SubcycledConcentrationStage: the concentration sub-cycle left a "
                        f"non-finite or out-of-range state or an unconverged partition at n_sub={n_sub} "
                        f"(dt/dt_c={dt / float(model.dt_c):.3g}, retries={retries}, "
                        f"max_substeps={ms}). INV-IMP-4: no hand-rolled fallback; reduce dt or "
                        "raise solver.implicit.subcycle.max_substeps."
                    )
                if self._restore_coefficient is not None:
                    self._restore_coefficient()
                n_sub *= cf
                retries += 1
        finally:
            model.dt[None] = dt
        self.last = SubcycleResult(
            n_sub=n_sub, retries=retries, dt=dt, partition_nonconverged=nonconverged
        )

    def _one_substep(self, *, first: bool, refresh: bool) -> None:
        model = self._model
        if not first:
            model.repartition()
        if refresh:
            # After the re-partition, see the module docstring.
            for name in _REWRITTEN_FIELDS:
                self._ops.refresh(name)
        model.compute_c()
        ti.sync()
        if self._boundary_plan is not None:
            self._boundary_plan.final_writeback()

    def _nonconverged_count(self) -> int:
        counter = getattr(self._model, "partition_nonconverged_count", None)
        return int(counter()) if counter is not None else 0

    def _clean(self, inadmissible: bool, nonconverged: int) -> bool:
        if inadmissible:
            return False
        return nonconverged == 0 or not self.policy.retry_on_partition_nonconvergence


__all__ = ["SubcyclePolicy", "SubcycleResult", "SubcycledConcentrationStage", "WholeGrid"]
