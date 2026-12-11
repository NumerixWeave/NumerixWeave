"""Base contracts for FE operators: :class:`FEOperatorBase` and the :class:`FEOpWork` scratch buffers.

Operators are the solver-facing layer over the element integrators: they form the
physics residual ``r = f_int - f_ext`` and tangent ``K_total = K_int - K_ext``
(external terms from ``bc_context``), and map Dirichlet constraints between full
and free-DOF spaces by lifting/projection. Integrators assemble ``f_int`` only.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import taichi as ti

from .layouts import LayoutSpec

try:
    from tifem.bc_loads import BCContext

    HAS_BC_LOADS = True
except ImportError:
    BCContext = None
    HAS_BC_LOADS = False


@dataclass
class FEOpWork:
    """Two preallocated scratch fields (``tmp0`` lifted vector, ``tmp1`` full-space result) for the ``_free`` methods.

    Create once before the solve loop and reuse; never allocate one on the hot path.
    """

    tmp0: ti.Field
    tmp1: ti.Field

    @staticmethod
    def make(ndof: int, dtype=ti.f64) -> "FEOpWork":
        """Create a work buffer for ``ndof`` scalar DOFs."""
        return FEOpWork(
            tmp0=ti.field(dtype=dtype, shape=(ndof,)),
            tmp1=ti.field(dtype=dtype, shape=(ndof,)),
        )

    @staticmethod
    def _make_field_like(ref: ti.Field, dtype=None) -> ti.Field:
        """Create a field with the same structure (scalar, vector or possibly non-square matrix) as ``ref``."""
        if dtype is None:
            dtype = ref.dtype
        if hasattr(ref, "m") and hasattr(ref, "n"):
            # Matrix field (may be non-square)
            return ti.Matrix.field(ref.n, ref.m, dtype=dtype, shape=ref.shape)
        if hasattr(ref, "n"):
            # Vector field
            return ti.Vector.field(ref.n, dtype=dtype, shape=ref.shape)
        # Scalar field
        return ti.field(dtype=dtype, shape=ref.shape)

    @staticmethod
    def make_like(ref: ti.Field, dtype=None) -> "FEOpWork":
        """Create a work buffer matching a reference Taichi field."""
        return FEOpWork(
            tmp0=FEOpWork._make_field_like(ref, dtype=dtype),
            tmp1=FEOpWork._make_field_like(ref, dtype=dtype),
        )

    @staticmethod
    def make_from_layout(layout: LayoutSpec, dtype=ti.f64) -> "FEOpWork":
        """Create a work buffer matching a nodal layout spec."""
        tmp0 = layout.build_field(dtype=dtype)
        tmp1 = layout.build_field(dtype=dtype)
        return FEOpWork(tmp0=tmp0, tmp1=tmp1)


class FEOperatorBase(ABC):
    """Abstract solver-facing FE operator over an element integrator.

    Subclasses implement :meth:`ndof`, :meth:`assemble_residual` and :meth:`apply_A`;
    :meth:`update_operator`, :meth:`apply_precond` (identity) and :meth:`energy` are
    optional. The ``_free`` methods apply Dirichlet lifting/projection from
    ``bc_context.constraints`` (or the deprecated ``constraints`` attribute).
    ``stats()`` counts residual evals, matvecs and operator updates.
    """

    def __init__(self):
        """Initialize operator with empty constraint policy, external loads, and stats."""
        # Deprecated: use bc_context.constraints.
        self.constraints: Any | None = None

        self.bc_context: BCContext | None = None  # type: ignore

        self._stats: dict[str, int] = {
            "n_residual_evals": 0,
            "n_matvec_evals": 0,
            "n_operator_updates": 0,
        }

    @abstractmethod
    def ndof(self) -> int:
        """Return the total number of DOFs."""
        pass

    @abstractmethod
    def assemble_residual(self, x, state, out_r) -> None:
        """Assemble the physics residual ``r = f_int(x) - f_ext`` into preallocated ``out_r``."""
        pass

    @abstractmethod
    def apply_A(self, v, state, out_y) -> None:
        """Apply the current tangent ``y = K v`` into preallocated ``out_y``."""
        pass

    def assemble_external_loads(self, state, out_fext, add: bool = False) -> None:
        """Assemble ``f_ext`` from ``bc_context`` (to be subtracted by the caller); zeroes first unless ``add``."""
        if self.bc_context is not None and self.bc_context.loads:
            self.bc_context.assemble_fext(state, out_fext, add=add)
        elif not add:
            out_fext.fill(0.0)

    def apply_external_tangent(self, v, state, out_y, add: bool = True) -> None:
        """Add ``K_ext v`` from load-dependent BCs into ``out_y`` (the caller subtracts it); no-op without loads."""
        if self.bc_context is not None:
            self.bc_context.apply_Kext(v, state, out_y, add=add)
        elif not add:
            out_y.fill(0.0)

    def update_operator(self, state, policy: dict[str, Any] | None = None) -> None:
        """Refresh the tangent per ``policy`` (``"force"``, ``"every_k"``); default only counts the update."""
        self._stats["n_operator_updates"] += 1

    def apply_precond(self, r, state, out_z) -> None:
        """Apply the preconditioner ``z = P^{-1} r``; default identity."""
        if out_z is not r:
            out_z.copy_from(r)

    def enable_residual_scale(self) -> bool:
        """Assemble the round-off scale of the residual with it; ``False`` when not supported.

        Call before the first residual assembly. See :meth:`residual_scale`.
        """
        return False

    def residual_scale(self, constraints=None) -> float | None:
        """``||a||_2`` over the free DOFs for the last residual, ``a_i = sum_e |f^e_i| + |f_ext_i|``.

        The scale ``tisolvers.NewtonKrylov.set_residual_scale`` takes; ``None`` when
        :meth:`enable_residual_scale` was not called or is not supported.
        """
        return None

    def energy(self, x, state) -> float | None:
        """Energy functional for line search, or ``None`` (default)."""
        return None

    def stats(self) -> dict[str, int]:
        """Flat dict of integer diagnostic counters."""
        return dict(self._stats)

    def assemble_residual_free(
        self, u_hat, state, out_r_free, work: FEOpWork | None = None
    ) -> None:
        """Residual in the free-DOF space: lift ``u_hat``, assemble, project.

        Forwards to :meth:`assemble_residual` without constraints; ``RuntimeError`` if
        constraints are active and ``work`` is missing.
        """
        self._stats["n_residual_evals"] += 1

        constraints = None
        if self.bc_context is not None and hasattr(self.bc_context, "constraints"):
            constraints = self.bc_context.constraints
        elif self.constraints is not None:
            constraints = self.constraints

        if constraints is None:
            self.assemble_residual(u_hat, state, out_r_free)
            return

        if work is None:
            raise RuntimeError("Constraints enabled: pass a work buffer")

        constraints.lift(u_hat, state, out_full=work.tmp0)
        self.assemble_residual(work.tmp0, state, out_r=work.tmp1)
        constraints.project_free(work.tmp1, out_free=out_r_free)

    def apply_A_free(self, v_hat, state, out_y_free, work: FEOpWork | None = None) -> None:
        """Tangent matvec in the free-DOF space: lift ``v_hat``, apply, project.

        Forwards to :meth:`apply_A` without constraints; ``RuntimeError`` if constraints
        are active and ``work`` is missing.
        """
        self._stats["n_matvec_evals"] += 1

        constraints = None
        if self.bc_context is not None and hasattr(self.bc_context, "constraints"):
            constraints = self.bc_context.constraints
        elif self.constraints is not None:
            constraints = self.constraints

        if constraints is None:
            self.apply_A(v_hat, state, out_y_free)
            return

        if work is None:
            raise RuntimeError("Constraints enabled: pass a work buffer")

        constraints.lift(v_hat, state, out_full=work.tmp0)
        self.apply_A(work.tmp0, state, out_y=work.tmp1)
        constraints.project_free(work.tmp1, out_free=out_y_free)
