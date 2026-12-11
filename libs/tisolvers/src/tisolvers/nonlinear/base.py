"""Base class for layout-aware nonlinear solvers on Taichi fields.

Entry points: :class:`NonlinearBase`, ``NonlinLayout`` (alias of
:class:`~tisolvers.utils.layout.Layout`). Inner products of matrix unknowns
are Frobenius.
"""

from collections.abc import Callable
from typing import Any

import taichi as ti

from ..utils.backend import resolve_reduce_dtype
from ..utils.collective import ReductionProvider, resolve_reductions
from ..utils.layout import Layout
from ..utils.partials import TwoPhasePartialsMixin
from ..utils.snode_trees import finalize_tree, place_each

NonlinLayout = Layout


@ti.data_oriented
class NonlinearBase(TwoPhasePartialsMixin):
    """Base for nonlinear solvers over scalar, vector or matrix unknowns on a grid.

    Subclasses implement :meth:`allocate_workspace` and :meth:`solve` (or
    :meth:`step`); the objective and gradient kernels come from :meth:`set_objective`.
    """

    def __init__(
        self,
        layout: NonlinLayout,
        dtype=ti.f64,
        reduction_mode: str = "kahan",
        name: str = "NonlinearBase",
        *,
        reductions: ReductionProvider | None = None,
    ):
        """
        Args:
            reduction_mode: ``"kahan"`` (two-phase, compensated) or ``"pairwise"`` (one
                atomic scalar).
            reductions: a reduction provider (:mod:`tisolvers.utils.collective`); ``None``
                is the serial identity. This solver's reductions are not routed, so a
                provider with ``world_size() > 1`` raises ``DistributedReductionsUnsupported``
                before anything is allocated.
        """
        self.reductions = resolve_reductions(reductions, solver=type(self).__name__, routed=False)
        assert reduction_mode in ("pairwise", "kahan")
        self.layout = layout
        self._kind = layout.kind
        self._vdim = layout.vec_dim
        self._mdim = layout.mat_dim
        self.dtype = dtype
        self.name = name
        self.reduction_mode = reduction_mode
        self.builder = ti.FieldsBuilder()
        self._finalized = False
        self.fields = None

        self._eval_objective: Callable[[], None] | None = None
        self._eval_gradient: Callable[[], None] | None = None
        self._use_ad: bool = False

        # f64 accumulators on CPU/CUDA; ``self.dtype`` on Metal/Vulkan (no f64 in SPIR-V).
        self._reduce_dtype = resolve_reduce_dtype(self.dtype)
        self.dot_acc = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_dot_acc")
        self.dot_comp = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_dot_comp")

        self._total_elements = 1
        for d in self.layout.dims:
            self._total_elements *= d

        # Three lanes: L-BFGS's fused curvature kernel produces three scalars.
        self._init_partials(self.builder, lanes=3)

        self.builder.place(self.dot_acc, self.dot_comp)
        self.tmp = self.build_field("tmp")
        self.tmp2 = self.build_field("tmp2")
        self.place_fields(self.tmp, self.tmp2)

        self.allocate_workspace()

    def finalize(self):
        if self.builder is not None and not getattr(self.builder, "finalized", False):
            self.fields = finalize_tree(self.builder)
        self._finalized = getattr(self.builder, "finalized", False)
        return self.fields

    def _ensure_open_builder(self):
        if self.builder is None or getattr(self.builder, "finalized", False):
            self.builder = ti.FieldsBuilder()
            self._finalized = False

    def build_field(self, name: str):
        k = self.layout.kind
        d = self.layout.vec_dim
        m = self.layout.mat_dim
        if k == "scalar":
            return ti.field(dtype=self.dtype, name=name)
        if k == "vector":
            return ti.Vector.field(d, dtype=self.dtype, name=name)
        return ti.Matrix.field(m, m, dtype=self.dtype, name=name)

    def place_fields(self, *fields):
        """Place grid fields on the solver's builder, one dense node each (see ``place_each``).

        Reopens a builder if the current one is finalized, so fields placed after
        :meth:`finalize` land in a new tree.
        """
        self._ensure_open_builder()
        place_each(self.builder, self.layout.axes(), self.layout.dims, fields)

    def build_and_place(self, *names):
        fs = [self.build_field(n) for n in names]
        self.place_fields(*fs)
        return fs

    def set_objective(
        self,
        eval_objective: Callable[[], None],
        eval_gradient: Callable[[], None] | None = None,
        use_ad: bool = False,
    ):
        """Set the objective kernel, and the gradient kernel unless ``use_ad``."""
        self._eval_objective = eval_objective
        self._eval_gradient = eval_gradient
        self._use_ad = use_ad

    def allocate_workspace(self):
        pass

    def solve(self, x, **kwargs) -> dict[str, Any]:
        """Solve from initial guess ``x`` (updated in place); returns a diagnostics dict."""
        raise NotImplementedError

    def step(self, x, g, f_val) -> dict[str, Any]:
        """One iteration from iterate ``x``, gradient ``g`` and objective ``f_val``; returns diagnostics."""
        raise NotImplementedError

    @ti.kernel
    def _assign(self, y: ti.template(), x: ti.template()):
        for I in ti.grouped(x):
            y[I] = x[I]

    def copy(self, y, x):
        self._assign(y, x)

    @ti.kernel
    def _axpy(self, y: ti.template(), a: float, x: ti.template()):
        # ``a`` is a runtime float, not ``ti.template()``: a template scalar compiles
        # one kernel variant per call value.
        for I in ti.grouped(y):
            y[I] += a * x[I]

    def axpy(self, y, a: float, x):
        self._axpy(y, a, x)

    @ti.kernel
    def _axpby(
        self,
        dst: ti.template(),
        a: float,
        x: ti.template(),
        b: float,
        y: ti.template(),
    ):
        for I in ti.grouped(dst):
            dst[I] = a * x[I] + b * y[I]

    def axpby(self, dst, a: float, x, b: float, y):
        self._axpby(dst, a, x, b, y)

    @ti.kernel
    def _scale(self, dst: ti.template(), scalar: float):
        for I in ti.grouped(dst):
            dst[I] = dst[I] * scalar

    def scale(self, dst, scalar: float):
        self._scale(dst, scalar)

    @ti.kernel
    def _zero_field(self, f: ti.template()):
        for I in ti.grouped(f):
            f[I] = f[I] * 0.0

    def zero_fields(self, *fs):
        for f in fs:
            self._zero_field(f)

    @ti.kernel
    def _dot_pairwise(self, out: ti.template(), x: ti.template(), y: ti.template()):
        out[None] = 0.0
        for I in ti.grouped(x):
            s = 0.0
            if ti.static(self._kind == "scalar"):
                s = x[I] * y[I]
            elif ti.static(self._kind == "vector"):
                for p in ti.static(range(self._vdim)):
                    s += x[I][p] * y[I][p]
            else:
                for p in ti.static(range(self._mdim)):
                    for q in ti.static(range(self._mdim)):
                        s += x[I][p, q] * y[I][p, q]
            ti.atomic_add(out[None], s)

    def dot(self, x, y) -> float:
        if self.reduction_mode == "pairwise":
            self._dot_pairwise(self.dot_acc, x, y)
        else:
            self._dot_two_phase(self.dot_acc, x, y)
        return float(self.dot_acc[None])

    def dot_into(self, out_scalar, x, y):
        """``out_scalar[None] = <x, y>`` without a host sync."""
        if self.reduction_mode == "pairwise":
            self._dot_pairwise(out_scalar, x, y)
        else:
            self._dot_two_phase(out_scalar, x, y)

    @ti.kernel
    def _copy_scalar(self, dst: ti.template(), src: ti.template()):
        dst[None] = src[None]

    def copy_scalar(self, dst, src):
        """``dst[None] = src[None]`` on device; Python-scope assignment round-trips through the host."""
        self._copy_scalar(dst, src)

    def norm2(self, x) -> float:
        return self.dot(x, x) ** 0.5

    def norm_inf(self, x) -> float:
        self._norm_inf_kernel(x, self.dot_acc)
        return float(self.dot_acc[None])

    @ti.kernel
    def _norm_inf_kernel(self, x: ti.template(), out: ti.template()):
        out[None] = 0.0
        for I in ti.grouped(x):
            val = 0.0
            if ti.static(self._kind == "scalar"):
                val = ti.abs(x[I])
            elif ti.static(self._kind == "vector"):
                for p in ti.static(range(self._vdim)):
                    val = ti.max(val, ti.abs(x[I][p]))
            else:
                for p in ti.static(range(self._mdim)):
                    for q in ti.static(range(self._mdim)):
                        val = ti.max(val, ti.abs(x[I][p, q]))
            ti.atomic_max(out[None], val)
