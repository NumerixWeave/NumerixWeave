"""Base class for layout-aware nonlinear solvers on Taichi fields.

Entry points: :class:`NonlinearBase`, ``NonlinLayout`` (alias of
:class:`~tisolvers.utils.layout.Layout`). Inner products of matrix unknowns
are Frobenius.
"""

import operator
from collections.abc import Callable
from typing import Any

import taichi as ti

from ..utils.backend import as_local, coefficient_kernel, resolve_reduce_dtype
from ..utils.collective import (
    CollectiveSpace,
    DistributedReductionsUnsupported,
    ReductionProvider,
    _field_component_shape,
    agree_solve_options,
    is_distributed,
    refuse_distributed_solver,
    require_operand,
    resolve_reductions,
)
from ..utils.layout import Layout, float_dtype
from ..utils.partials import TwoPhasePartialsMixin
from ..utils.snode_trees import finalize_tree, place_each

NonlinLayout = Layout


def spans_ranks(space: Any) -> bool:
    """Whether ``space`` is a :class:`CollectiveSpace` over more than one rank."""
    return isinstance(space, CollectiveSpace) and is_distributed(space.provider)


def owns_a_part(space: Any) -> bool:
    """Whether reductions must go through ``space``: it has more than one rank, or some
    stored entries are not owned."""
    return isinstance(space, CollectiveSpace) and (
        is_distributed(space.provider) or space.excludes_entries
    )


@ti.data_oriented
class NonlinearBase(TwoPhasePartialsMixin):
    """Base for nonlinear solvers over scalar, vector or matrix unknowns on a grid.

    Subclasses implement :meth:`allocate_workspace` and :meth:`solve` (or
    :meth:`step`); the objective and gradient kernels come from :meth:`set_objective`.
    """

    #: True only on a class that takes every global reduction and every decision on one
    #: through the ``space`` argument. Read from the class itself, not inherited.
    ROUTES_COLLECTIVE_SPACE = False

    def __init__(
        self,
        layout: NonlinLayout,
        dtype=ti.f64,
        reduction_mode: str = "kahan",
        name: str = "NonlinearBase",
        *,
        reductions: ReductionProvider | None = None,
        space: CollectiveSpace | None = None,
    ):
        """
        Args:
            reduction_mode: ``"kahan"`` (two-phase, compensated) or ``"pairwise"`` (one
                atomic scalar).
            reductions: a reduction provider (:mod:`tisolvers.utils.collective`); ``None``
                is the serial identity. Without a ``space`` the reductions are not routed,
                so a provider with ``world_size() > 1`` raises
                ``DistributedReductionsUnsupported`` before anything is allocated.
            space: a :class:`~tisolvers.utils.collective.CollectiveSpace` over the
                rank-local storage of the solver's fields. :meth:`dot`, :meth:`norm2`,
                :meth:`norm2_checked` and :meth:`norm_inf` then count only the entries this
                rank owns and are global, the same on every rank. Only classes that set
                ``ROUTES_COLLECTIVE_SPACE`` take one; the others raise
                ``DistributedReductionsUnsupported``. A space that does not match the
                layout or dtype, or a ``reductions=`` that is not its provider, raises
                ``ValueError`` on one rank and is kept for the first solve's agreement on
                more than one rank.
        """
        solver = type(self).__name__
        self.space = space
        #: A rank-local admission error kept for the next solve's agreement.
        self._deferred_error = None
        if space is not None:
            if not isinstance(space, CollectiveSpace):
                raise TypeError(f"{solver}: space must be a CollectiveSpace, got {type(space)}")
            world = space.provider.world_size()
            if not type(self).__dict__.get("ROUTES_COLLECTIVE_SPACE", False):
                refuse_distributed_solver(
                    solver,
                    world,
                    "it does not route its reductions and decisions through a CollectiveSpace",
                )
            problem = None
            if reductions is not None and reductions is not space.provider:
                problem = ValueError(f"{solver}: pass the provider through the space only")
            elif not space.matches(layout, dtype):
                problem = ValueError(
                    f"{solver}: the space's dims, kind, component shape or dtype differ "
                    f"from the solver's ({tuple(layout.dims)}, {layout.kind}, {dtype})"
                )
            if problem is not None:
                if world == 1:
                    raise problem
                self._deferred_error = problem
            reductions = space.provider
        self.reductions = resolve_reductions(reductions, solver=solver, routed=space is not None)
        # Cached once: on one rank the provider is never called.
        self._distributed = self.reductions.world_size() > 1
        #: The space where it changes a result, else None: one rank that owns every stored
        #: entry runs the serial kernels.
        self._owned_only = owns_a_part(space)
        self._owned_space = space if self._owned_only else None
        #: The space of :meth:`dot`, :meth:`dot_into` and :meth:`norm_inf`.
        self._dot_space = space
        self._solving = False
        if reduction_mode not in ("pairwise", "kahan"):
            self._refuse(AssertionError(f"{solver}: unknown reduction_mode {reduction_mode!r}"))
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

    def _refuse(self, problem: Exception) -> None:
        """Raise ``problem`` on one rank. On more, keep the first one for the agreement of the
        next solve, so that no rank leaves while the others wait in a collective."""
        if not self._distributed:
            raise problem
        self._deferred_error = self._deferred_error or problem

    def _check_arguments(self, options: dict) -> None:
        """Raise for an argument that a kernel or a loop would refuse, or misread, later."""
        if self._use_ad:
            raise DistributedReductionsUnsupported(
                f"{type(self).__name__}: use_ad=True differentiates this rank's share of the "
                "objective only; pass eval_gradient, which completes g on the owned entries"
            )
        for name in ("eval_objective", "eval_gradient"):
            closure = getattr(self, f"_{name}")
            if closure is not None and not callable(closure):
                raise TypeError(f"{name} must be callable, got {closure!r}")
        for name in ("max_iters", "max_ls_iters", "max_ls_evals", "max_consecutive_failures"):
            try:
                operator.index(options.get(name, 0))
            except TypeError as exc:
                raise TypeError(f"{name} must be an integer, got {options[name]!r}") from exc

    def _check_fields(self, fields: dict[str, Any]) -> None:
        """Raise for a field that does not fit the layout, or whose dtype would round the
        solver's values without a message."""
        for name, field in fields.items():
            if name != "loss":
                require_operand(name, field, self.layout, self.dtype)
                continue
            if _field_component_shape(field) != () or tuple(field.shape) != ():
                raise ValueError("loss must be a 0-d scalar Taichi field")
            # A wider loss is allowed on purpose: it keeps the energy of f32 fields in f64.
            if float_dtype(field.dtype) == ti.f32 and self.dtype == ti.f64:
                raise ValueError(
                    f"loss must not be narrower than the solver's dtype {self.dtype}, "
                    f"got {field.dtype}"
                )

    def _admit_solve(
        self,
        check: Callable[[], None] | None = None,
        *,
        fields: dict[str, Any] | None = None,
        verbose: Any = False,
        call: str = "solve",
        **options,
    ) -> None:
        """Refuse an energy minimisation whose arguments are wrong; ``check`` raises for them.

        With a space this is a collective: whatever a wrong argument raises here is sent to
        the other ranks, which also compare ``options`` and how the objective is set
        (:func:`~tisolvers.utils.collective.agree_solve_options`). ``fields`` are the fields of
        the call by name: ``"loss"`` is 0-d, the others are unknowns. They are checked on every
        space; the other arguments only where ownership matters, so that one rank which owns
        every entry otherwise solves as without a space. ``verbose`` may differ
        between the ranks, but must have a truth value. ``call`` names the method in the message.
        """
        problem = self._deferred_error
        try:
            if self._owned_only:
                self._check_arguments(options)
                bool(verbose)
            if self.space is not None:
                self._check_fields(fields or {})
            if check is not None:
                check()
        except Exception as exc:
            problem = problem or exc
        if self.space is not None:
            options |= {
                "reduction_mode": self.reduction_mode,
                "objective set": self._eval_objective is not None,
                "gradient set": self._eval_gradient is not None,
                "use_ad": bool(self._use_ad),
            }
            solver = type(self).__name__
            agree_solve_options(
                self.space, solver, self._reduce_dtype, problem, options, what=f"{solver}.{call}"
            )
        elif problem is not None:
            raise problem

    def _admit_step(self) -> None:
        """Refuse a ``step()`` outside ``solve()`` on more than one rank: only ``solve`` makes
        the ranks agree on their options. On a one-rank space check the fields it works on."""

        def refuse():
            if self._distributed:
                raise DistributedReductionsUnsupported(
                    f"{type(self).__name__}: a direct step() is not qualified on several ranks; "
                    "call solve()"
                )

        if self.space is not None and not self._solving:
            fields = {} if self._distributed else {"x": self.x, "g": self.g, "loss": self.loss}
            self._admit_solve(refuse, call="step", fields=fields)

    def _sum_over_ranks(self, *scalars) -> None:
        """Sum 0-d fields of the reduction dtype over the ranks, in place, in one collective."""
        if self._owned_space is not None:
            self._owned_space.sum_scalars(scalars)

    @ti.kernel
    def _load_dot_acc(self, value: ti.template()):
        self.dot_acc[None] = ti.cast(value[None], self._reduce_dtype)

    def _global_value(self, value) -> float:
        """The 0-d field ``value``, summed over the ranks when there is a space."""
        if self._owned_space is None:
            return float(value[None])
        self._load_dot_acc(value)
        self._sum_over_ranks(self.dot_acc)
        return float(self.dot_acc[None])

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
        """Set the objective kernel, and the gradient kernel unless ``use_ad``.

        With a space whose rank owns only a part of the stored entries, ``eval_objective``
        writes this rank's share of the objective (the solver sums the shares),
        ``eval_gradient`` completes the gradient of the whole objective on the owned entries,
        and both refresh the entries of ``x`` that the rank does not own. ``use_ad`` is then
        refused.
        """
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

    @coefficient_kernel
    def _axpy(self, y: ti.template(), a: float, x: ti.template()):
        # ``a`` is a runtime float, not ``ti.template()``: a template scalar compiles
        # one kernel variant per call value.
        for I in ti.grouped(y):
            y[I] += a * x[I]

    def axpy(self, y, a: float, x):
        self._axpy(y, a, x)

    @coefficient_kernel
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

    @coefficient_kernel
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
            # Typed by its first value: a bare literal would be default_fp and round the product.
            s = ti.cast(0.0, self._reduce_dtype)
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
        """``<x, y>``; with a space the global sum over owned entries, the same on every rank."""
        if self._dot_space is not None:
            return self._dot_space.dot(x, y)
        if self.reduction_mode == "pairwise":
            self._dot_pairwise(self.dot_acc, x, y)
        else:
            self._dot_two_phase(self.dot_acc, x, y)
        return float(self.dot_acc[None])

    def dot_into(self, out_scalar, x, y):
        """``out_scalar[None] = <x, y>`` without a host sync.

        With a space the global value is reduced in place where the space reduces on the
        device; otherwise it is reduced on the host and written back.
        """
        space = self._dot_space
        if space is not None:
            if space.on_device and out_scalar.dtype == space.dot_acc.dtype:
                space.dots_into((out_scalar,), ((x, y),))
            else:
                out_scalar[None] = space.dot(x, y)
            return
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

    def norm2_checked(self, x, flags: tuple) -> float:
        """Norm of ``x``, or ``InvalidResidual`` for the first nonzero device flag.

        With a space this is ``space.norm_checked``: the flags of every rank travel in the
        same reduction as the squared norm, so every rank raises the same
        ``InvalidResidual`` or none does. The space must have ``len(flags)`` flag slots.
        """
        if self.space is not None:
            return self.space.norm_checked(x, flags)
        return super().norm2_checked(x, flags)

    def norm_inf(self, x) -> float:
        """``max |x|``; with a space the global maximum over owned entries (NaN on every
        rank when any rank owns a nonfinite entry)."""
        if self._dot_space is not None:
            return self._dot_space.norm(x, kind="inf")
        self._norm_inf_kernel(x, self.dot_acc)
        return float(self.dot_acc[None])

    @ti.kernel
    def _norm_inf_kernel(self, x: ti.template(), out: ti.template()):
        out[None] = 0.0
        for I in ti.grouped(x):
            val = as_local(0.0, self.dtype)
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
