"""Matrix-free operator adapters feeding tisolvers (INV-IMP-4): stencil Laplacians, the
Helmholtz ``I + c·A``, the Dirichlet lift ``P H P + (I - P)`` and :class:`FieldAdapter`.

A scalar tisolvers ``Layout`` field is the same ``ti.field(dtype, shape=dims)`` as a tipf
grid field, so adapters copy without re-indexing. Periodic ``A = -∇²_h`` is SPSD with the
constant null mode: Poisson callers zero-mean the RHS and gauge-fix the result. No
future-annotations here: kernels take ``ti.template()``; see lesson L062.
"""

import taichi as ti

from tipf.grid.neighbor_map import NeighborMap2D, NeighborMap3D
from tipf.stencils.iso_divergence import (
    iso_divergence_on_gradient_scalar_19pt_3d,
    iso_divergence_on_gradient_scalar_compact_karma,
)
from tipf.stencils.laplacian import laplacian_3pt_2d, laplacian_3pt_3d
from tisolvers.utils.layout import Layout

__all__ = [
    "FieldAdapter",
    "HelmholtzOperator",
    "LiftedDirichletOperator",
    "StencilLaplacianOperator",
    "StencilLaplacianOperator2D",
    "VariableCoefficientHelmholtzOperator",
    "scalar_layout",
]


def _normalize_bc(bc: str) -> str:
    """Return a supported uniform boundary policy before allocating fields."""
    normalized = str(bc).strip().lower()
    if normalized not in ("periodic", "neumann"):
        raise ValueError(f"stencil operator bc must be one of ('periodic', 'neumann'); got {bc!r}.")
    return normalized


def _compiled_map(neighbor_map, dims: tuple[int, ...]):
    """Return a caller-filled neighbor map after checking that it covers ``dims``."""
    shape = tuple(int(d) for d in getattr(neighbor_map, "d_size", ()))
    if shape != dims or int(getattr(neighbor_map, "stencil", 0)) != 3:
        raise ValueError(
            f"neighbor_map must be a width-3 map of shape {dims}; got shape {shape}, "
            f"stencil {getattr(neighbor_map, 'stencil', None)!r}."
        )
    return neighbor_map


def scalar_layout(dims: tuple[int, ...]) -> Layout:
    """Scalar tisolvers ``Layout`` for grid shape ``dims``; serves the linear solvers and NewtonKrylov."""
    dims = tuple(int(d) for d in dims)
    return Layout(ndim=len(dims), dims=dims, kind="scalar")


@ti.data_oriented
class StencilLaplacianOperator:
    """Matrix-free ``A = sign·∇²_h`` (7-point) on a periodic 3-D grid; pass :meth:`apply_A` to tisolvers.

    ``sign = -1`` (default) gives the SPSD ``-∇²_h`` MINRES/CG expect. ``stencil`` must be 3.
    ``dtype`` is required of the operand fields; ``sign`` and ``dx`` enter as kernel
    arguments of that same dtype (f64 kernels for f64 fields, so an f32 ``default_fp``
    cannot demote the arithmetic; f32 kernels for f32 fields, the only kind Metal compiles).

    ``neighbor_map``, when given, is a filled map of shape ``dims`` (for example a boundary
    plan's compiled per-face map) that the operator uses as is; ``bc`` is then metadata only
    and no map of the operator's own is allocated.
    """

    def __init__(
        self,
        dims: tuple[int, ...],
        dx: float,
        *,
        sign: float = -1.0,
        stencil: int = 3,
        bc: str = "periodic",
        dtype=ti.f64,
        neighbor_map=None,
    ) -> None:
        bc = _normalize_bc(bc)
        if bc == "neumann" and neighbor_map is None:
            raise NotImplementedError(
                "3-D homogeneous-Neumann stencil operators are not implemented. "
                "Use bc='periodic' in 3-D, or a 2-D StencilLaplacianOperator2D "
                "for uniform Neumann support; mixed/per-face 3-D semantics require "
                "the boundary neighbor-builder path."
            )
        dims = tuple(int(d) for d in dims)
        if len(dims) != 3:
            raise ValueError(
                "StencilLaplacianOperator wraps the 3-D 7-point stencil; "
                f"expected 3-D dims, got {len(dims)}-D dims={dims}. "
                "Use StencilLaplacianOperator2D for 2-D grids."
            )
        if int(stencil) != 3:
            raise ValueError(
                f"stencil must be 3 (the centered 7-point Laplacian); got {stencil}. "
                "apply_A only implements the 3-point-per-axis stencil — a wider width "
                "would compute a wrong shifted operator (5) or index out of bounds past "
                "the width-5 neighbor vector (>= 7). Wider stencils are not wired (YAGNI)."
            )
        self.dims = dims
        self.ndim = 3
        self.dx = float(dx)
        self.sign = float(sign)
        self.stencil = 3
        self.bc = bc
        self.dtype = dtype
        if neighbor_map is not None:
            self.neighbor_map = _compiled_map(neighbor_map, dims)
        else:
            self.neighbor_map = NeighborMap3D(dims, self.stencil)
            self._fill_neighbors()

    @ti.kernel
    def _fill_neighbors_kernel(self):
        self.neighbor_map.set_neighbors_periodic()

    def _fill_neighbors(self) -> None:
        self._fill_neighbors_kernel()

    def layout(self) -> Layout:
        """Scalar :class:`Layout` the tisolvers solver must be built with."""
        return scalar_layout(self.dims)

    def apply_A(self, y, x) -> None:
        """``y = sign·∇²_h x`` in one grid pass.

        ``y`` and ``x`` must be distinct (the stencil reads neighbors of ``x``) and of :attr:`dtype`.
        """
        if y is x:
            raise ValueError(
                "StencilLaplacianOperator.apply_A requires distinct output/input buffers "
                "(y is x would race: the stencil reads neighbors of x while writing y)."
            )
        # Layout carries no dtype, so this host check is the only enforcement of it.
        if x.dtype != self.dtype or y.dtype != self.dtype:
            raise ValueError(
                f"StencilLaplacianOperator requires operand fields of dtype {self.dtype}, "
                f"but got x.dtype={x.dtype}, y.dtype={y.dtype}. The operator computes in "
                f"{self.dtype} and writes a {self.dtype} result; a mismatched field dtype would silently "
                f"cast on store. Allocate the solver/grid fields with {self.dtype}."
            )
        # Dtype-typed kernel args, not captured floats: a captured 0.1 would round at an f32
        # default_fp. f32 fields take the f32 kernel (Metal compiles no f64 argument).
        if self.dtype == ti.f32:
            self._apply_A_kernel_f32(y, x, self.sign, self.dx)
        else:
            self._apply_A_kernel(y, x, self.sign, self.dx)

    @ti.kernel
    def _apply_A_kernel(self, y: ti.template(), x: ti.template(), sign: ti.f64, dx: ti.f64):
        for I in ti.grouped(x):
            y[I] = sign * laplacian_3pt_3d(x, I, self.neighbor_map.field, dx)

    @ti.kernel
    def _apply_A_kernel_f32(self, y: ti.template(), x: ti.template(), sign: ti.f32, dx: ti.f32):
        for I in ti.grouped(x):
            y[I] = sign * laplacian_3pt_3d(x, I, self.neighbor_map.field, dx)


@ti.data_oriented
class StencilLaplacianOperator2D:
    """Matrix-free ``A = sign·∇²_h`` (5-point) on a 2-D grid with uniform periodic or Neumann ``bc``.

    Same contract as :class:`StencilLaplacianOperator`, including ``neighbor_map``.
    """

    def __init__(
        self,
        dims: tuple[int, ...],
        dx: float,
        *,
        sign: float = -1.0,
        stencil: int = 3,
        bc: str = "periodic",
        dtype=ti.f64,
        neighbor_map=None,
    ) -> None:
        bc = _normalize_bc(bc)
        dims = tuple(int(d) for d in dims)
        if len(dims) != 2:
            raise ValueError(
                "StencilLaplacianOperator2D wraps the 2-D 5-point scalar stencil; "
                f"expected 2-D dims, got {len(dims)}-D dims={dims}. "
                "(Use StencilLaplacianOperator for 3-D grids.)"
            )
        if int(stencil) != 3:
            raise ValueError(
                f"stencil must be 3 (the centered 5-point Laplacian); got {stencil}. "
                "apply_A only implements the 3-point-per-axis stencil; a wider width "
                "would compute a wrong shifted operator or index out of bounds."
            )
        self.dims = dims
        self.ndim = 2
        self.dx = float(dx)
        self.sign = float(sign)
        self.stencil = 3
        self.bc = bc
        self._is_neumann = bc == "neumann"
        self.dtype = dtype
        if neighbor_map is not None:
            self.neighbor_map = _compiled_map(neighbor_map, dims)
        else:
            self.neighbor_map = NeighborMap2D(dims, self.stencil)
            self._fill_neighbors()

    @ti.kernel
    def _fill_neighbors_kernel(self):
        if ti.static(self._is_neumann):
            self.neighbor_map.set_neighbors_newman()
        else:
            self.neighbor_map.set_neighbors_periodic()

    def _fill_neighbors(self) -> None:
        self._fill_neighbors_kernel()

    def layout(self) -> Layout:
        """Scalar :class:`Layout` the tisolvers solver must be built with."""
        return scalar_layout(self.dims)

    def apply_A(self, y, x) -> None:
        """``y = sign·∇²_h x``; same contract as :meth:`StencilLaplacianOperator.apply_A`."""
        if y is x:
            raise ValueError(
                "StencilLaplacianOperator2D.apply_A requires distinct output/input "
                "buffers (y is x would race: the stencil reads neighbors of x while "
                "writing y)."
            )
        if x.dtype != self.dtype or y.dtype != self.dtype:
            raise ValueError(
                f"StencilLaplacianOperator2D requires operand fields of dtype "
                f"{self.dtype}, but got x.dtype={x.dtype}, y.dtype={y.dtype}. The "
                f"operator computes in {self.dtype} and writes a {self.dtype} result; a mismatched "
                f"field dtype would silently cast on store."
            )
        if self.dtype == ti.f32:
            self._apply_A_kernel_f32(y, x, self.sign, self.dx)
        else:
            self._apply_A_kernel(y, x, self.sign, self.dx)

    @ti.kernel
    def _apply_A_kernel(self, y: ti.template(), x: ti.template(), sign: ti.f64, dx: ti.f64):
        for I in ti.grouped(x):
            y[I] = sign * laplacian_3pt_2d(x, I, self.neighbor_map.field, dx)

    @ti.kernel
    def _apply_A_kernel_f32(self, y: ti.template(), x: ti.template(), sign: ti.f32, dx: ti.f32):
        for I in ti.grouped(x):
            y[I] = sign * laplacian_3pt_2d(x, I, self.neighbor_map.field, dx)


@ti.data_oriented
class HelmholtzOperator:
    """Matrix-free SPD ``H = I + coeff·A`` with ``A = -∇²_h`` and ``coeff = Δt·M·C >= 0``.

    Its smallest eigenvalue is 1, so no gauge fix is needed. The wrapped Laplacian must have
    ``sign = -1``; :meth:`set_coeff` resets ``coeff`` every step.
    """

    def __init__(self, laplacian_operator, *, coeff: float = 0.0) -> None:
        lap = laplacian_operator
        if float(getattr(lap, "sign", 0.0)) != -1.0:
            raise ValueError(
                "HelmholtzOperator requires an A = -∇²_h operator (sign = -1.0) so "
                f"that H = I + coeff·A is SPD; got sign={getattr(lap, 'sign', None)}. "
                "Build the StencilLaplacianOperator[2D] with sign=-1.0 (the default)."
            )
        self._lap = lap
        self.dims = tuple(int(d) for d in lap.dims)
        self.ndim = lap.ndim
        self.bc = lap.bc
        self.dtype = lap.dtype
        # Validate before allocating scratch; see lesson L063.
        self.set_coeff(coeff)
        self._scratch = ti.field(dtype=self.dtype, shape=self.dims, name="helmholtz_scratch")

    def set_coeff(self, coeff: float) -> None:
        """Set ``coeff = Δt·M·C`` for the next solve (must be ``≥ 0`` for SPD)."""
        c = float(coeff)
        if c < 0.0:
            raise ValueError(
                f"HelmholtzOperator coeff must be >= 0 for an SPD H = I + coeff·A; "
                f"got {c}. (coeff = dt·M·C; dt and the stiff diffusivity are >= 0.)"
            )
        self._coeff = c

    def layout(self) -> Layout:
        """Scalar :class:`Layout` the tisolvers solver must be built with."""
        return self._lap.layout()

    def apply_A(self, y, x) -> None:
        """``y = x + coeff·(-∇²_h x)`` via one internal scratch buffer; ``y`` and ``x`` must differ."""
        if y is x:
            raise ValueError(
                "HelmholtzOperator.apply_A requires distinct output/input buffers "
                "(the wrapped Laplacian reads neighbors of x while writing)."
            )
        self._lap.apply_A(self._scratch, x)
        if self.dtype == ti.f32:
            self._combine_f32(y, x, self._scratch, self._coeff)
        else:
            self._combine(y, x, self._scratch, self._coeff)

    @ti.kernel
    def _combine(self, y: ti.template(), x: ti.template(), s: ti.template(), coeff: ti.f64):
        for I in ti.grouped(x):
            y[I] = x[I] + coeff * s[I]

    @ti.kernel
    def _combine_f32(self, y: ti.template(), x: ti.template(), s: ti.template(), coeff: ti.f32):
        for I in ti.grouped(x):
            y[I] = x[I] + coeff * s[I]


@ti.data_oriented
class LiftedDirichletOperator:
    """Exact matrix-free Dirichlet lift ``y = P H(Px) + (I - P)x``.

    ``P`` is the bound plan's free projector: constrained rows are identities, free rows
    ``P H P``, so a symmetric ``H`` stays symmetric. ``recover`` and ``lift_scratch`` are
    kept for the plan's factory signature and not used here.
    """

    def __init__(
        self,
        base_operator,
        project_free,
        recover=None,
        lift_scratch=None,
    ) -> None:
        if not callable(getattr(base_operator, "apply_A", None)):
            raise TypeError("base_operator must expose a callable apply_A(y, x).")
        if not callable(project_free):
            raise TypeError("project_free must be callable.")

        try:
            self.dims = tuple(int(d) for d in base_operator.dims)
            self.dtype = base_operator.dtype
        except (AttributeError, TypeError) as exc:
            raise TypeError("base_operator must expose dims and dtype attributes.") from exc
        if not self.dims:
            raise ValueError("base_operator dims must be non-empty.")
        if self.dtype not in (ti.f32, ti.f64):
            raise TypeError(f"LiftedDirichletOperator requires f32 or f64, got {self.dtype}.")

        self._base = base_operator
        self._project_free = project_free
        self.ndim = int(getattr(base_operator, "ndim", len(self.dims)))
        self.bc = getattr(base_operator, "bc", None)
        self.recover = recover
        self.lift_scratch = lift_scratch
        self._x_free = ti.field(dtype=self.dtype, shape=self.dims, name="lifted_x_free")
        self._base_output = ti.field(
            dtype=self.dtype,
            shape=self.dims,
            name="lifted_base_output",
        )

    def layout(self) -> Layout:
        """Return the wrapped operator's scalar solver layout."""
        layout = getattr(self._base, "layout", None)
        if not callable(layout):
            raise TypeError("base_operator must expose a callable layout() method.")
        return layout()

    def floating_fields(self) -> dict[str, ti.Field]:
        """Return both work fields for the precision registry."""
        prefix = "tipf.integrators.operators.LiftedDirichletOperator"
        return {
            f"{prefix}._x_free": self._x_free,
            f"{prefix}._base_output": self._base_output,
        }

    def apply_A(self, y, x) -> None:
        """Apply ``y = P H(Px) + (I-P)x``; operands must not alias each other or the scratch."""
        if y is x:
            raise ValueError(
                "LiftedDirichletOperator.apply_A requires distinct output/input buffers."
            )
        if (
            y is self._x_free
            or y is self._base_output
            or x is self._x_free
            or x is self._base_output
        ):
            raise ValueError("Solver operands must not alias lifted-operator scratch fields.")
        self._check_operand(x, "x")
        self._check_operand(y, "y")

        self._project_free(x, self._x_free)
        self._base.apply_A(self._base_output, self._x_free)
        self._project_free(self._base_output, y)
        self._add_identity_rows(y, x, self._x_free)

    def _check_operand(self, field, role: str) -> None:
        """Validate scalar solver fields before dispatching Taichi kernels."""
        shape = tuple(getattr(field, "shape", ()))
        if shape != self.dims:
            raise ValueError(f"{role} shape {shape} does not match operator dims {self.dims}.")
        if int(getattr(field, "n", 1)) != 1 or int(getattr(field, "m", 1)) != 1:
            raise ValueError(f"{role} must be a scalar field.")
        if getattr(field, "dtype", None) != self.dtype:
            raise TypeError(
                f"{role} dtype {getattr(field, 'dtype', None)} does not match {self.dtype}."
            )

    @ti.kernel
    def _add_identity_rows(
        self,
        y: ti.template(),
        x: ti.template(),
        x_free: ti.template(),
    ):
        for index in ti.grouped(x):
            y[index] += x[index] - x_free[index]


@ti.data_oriented
class FieldAdapter:
    """Bit-exact copies between scalar tipf grid fields and tisolvers solver fields."""

    def __init__(self, dims: tuple[int, ...], dtype=ti.f64) -> None:
        self.dims = tuple(int(d) for d in dims)
        self.dtype = dtype
        self.layout = scalar_layout(self.dims)

    def alloc(self, name: str = ""):
        """Allocate a fresh solver-layout scalar field (e.g. a ``b`` / ``x`` buffer)."""
        return ti.field(dtype=self.dtype, shape=self.dims, name=name)

    def _check(self, field, role: str) -> None:
        """Reject a shape, scalar-ness or dtype mismatch, any of which would break the bit-exact copy."""
        shape = tuple(field.shape)
        if shape != self.dims:
            raise ValueError(
                f"FieldAdapter {role} has shape {shape}, but this adapter is built "
                f"for {self.dims}. Both grid and solver fields must match the grid dims."
            )
        n = getattr(field, "n", 1)
        m = getattr(field, "m", 1)
        if n != 1 or m != 1:
            raise ValueError(
                f"FieldAdapter {role} must be a scalar field (got element dims "
                f"{n}x{m}); FieldAdapter is scalar-only. Split a vector field into "
                "per-component scalar buffers before adapting."
            )
        if field.dtype != self.dtype:
            raise ValueError(
                f"FieldAdapter {role} has dtype {field.dtype}, but this adapter is "
                f"built for {self.dtype}. A dtype mismatch would make the copy a "
                "silent cast and break the bit-exact round-trip."
            )

    @ti.kernel
    def _copy(self, dst: ti.template(), src: ti.template()):
        for I in ti.grouped(src):
            dst[I] = src[I]

    def to_solver(self, grid_field, solver_field) -> None:
        """Copy a tipf grid field into a solver-layout field (bit-exact)."""
        self._check(grid_field, "grid_field")
        self._check(solver_field, "solver_field")
        self._copy(solver_field, grid_field)

    def from_solver(self, solver_field, grid_field) -> None:
        """Copy a solver-layout field back into a tipf grid field (bit-exact)."""
        self._check(solver_field, "solver_field")
        self._check(grid_field, "grid_field")
        self._copy(grid_field, solver_field)


@ti.data_oriented
class VariableCoefficientHelmholtzOperator:
    """Matrix-free SPD ``H = I + coeff·A`` with ``A = −∇·(D ∇·)`` for a per-cell coefficient ``D ≥ 0``.

    The divergence is the conservative face-flux form of the KKS species update
    (:func:`tipf.stencils.iso_divergence.iso_divergence_on_gradient_scalar_compact_karma` in
    2-D, the 19-point form in 3-D) on the given neighbour map, so the periodic/Neumann global
    sum of ``A x`` vanishes and ``Σ (H x − x) = 0`` to roundoff. ``A`` is symmetric positive
    semidefinite (each link adds ``½(D_I + D_J)(x_J − x_I)`` with opposite signs to its two
    nodes), so ``H`` is SPD with smallest eigenvalue 1; pass :meth:`apply_A` to tisolvers CG.
    ``coeff = Δt`` is reset every step with :meth:`set_coeff`. f32 fields take f32 kernel
    arguments (Metal compiles no f64 argument).
    """

    def __init__(
        self, dims: tuple[int, ...], dx: float, *, coefficient, neighbor_map, dtype=ti.f64
    ) -> None:
        dims = tuple(int(d) for d in dims)
        if len(dims) not in (2, 3):
            raise ValueError(
                f"VariableCoefficientHelmholtzOperator supports 2-D or 3-D grids; got {dims}."
            )
        if tuple(coefficient.shape) != dims:
            raise ValueError(
                f"coefficient field shape {tuple(coefficient.shape)} does not match dims {dims}."
            )
        if coefficient.dtype != dtype:
            raise TypeError(
                f"coefficient dtype {coefficient.dtype} does not match operator dtype {dtype}."
            )
        self.dims = dims
        self.ndim = len(dims)
        self.dx = float(dx)
        self.dtype = dtype
        self.coefficient = coefficient
        self.neighbor_map = neighbor_map
        self._coeff = 0.0
        self._scratch = ti.field(dtype=dtype, shape=dims, name="varcoeff_helmholtz_scratch")

    def set_coeff(self, coeff: float) -> None:
        """Set ``coeff = Δt ≥ 0`` for the next solve."""
        c = float(coeff)
        if c < 0.0:
            raise ValueError(f"coeff must be >= 0 for an SPD H = I + coeff·A; got {c}.")
        self._coeff = c

    def layout(self) -> Layout:
        """Scalar :class:`Layout` the tisolvers solver must be built with."""
        return scalar_layout(self.dims)

    def floating_fields(self) -> dict[str, ti.Field]:
        """Scratch buffer, for the precision registry."""
        return {
            "tipf.integrators.operators.VariableCoefficientHelmholtzOperator._scratch": self._scratch
        }

    def apply_A(self, y, x) -> None:
        """``y = x + coeff·(−∇·(D ∇x))``; ``y`` and ``x`` must be distinct fields of :attr:`dtype`."""
        if y is x or y is self._scratch or x is self._scratch:
            raise ValueError(
                "apply_A requires distinct output/input buffers that are not the scratch."
            )
        if x.dtype != self.dtype or y.dtype != self.dtype:
            raise ValueError(
                f"operands must have dtype {self.dtype}; got x.dtype={x.dtype}, y.dtype={y.dtype}."
            )
        if self.dtype == ti.f32:
            self._div_kernel_f32(self._scratch, x, self.dx)
            self._combine_f32(y, x, self._scratch, self._coeff)
        else:
            self._div_kernel(self._scratch, x, self.dx)
            self._combine(y, x, self._scratch, self._coeff)

    @ti.func
    def _div(self, x: ti.template(), I, dx):
        out = ti.cast(0.0, self.dtype)
        if ti.static(self.ndim == 2):
            out = iso_divergence_on_gradient_scalar_compact_karma(
                self.coefficient, x, I, self.neighbor_map, dx
            )
        else:
            out = iso_divergence_on_gradient_scalar_19pt_3d(
                self.coefficient, x, I, self.neighbor_map, dx
            )
        return out

    @ti.kernel
    def _div_kernel(self, s: ti.template(), x: ti.template(), dx: ti.f64):
        for I in ti.grouped(x):
            s[I] = self._div(x, I, dx)

    @ti.kernel
    def _div_kernel_f32(self, s: ti.template(), x: ti.template(), dx: ti.f32):
        for I in ti.grouped(x):
            s[I] = self._div(x, I, dx)

    @ti.kernel
    def _combine(self, y: ti.template(), x: ti.template(), s: ti.template(), coeff: ti.f64):
        for I in ti.grouped(x):
            y[I] = x[I] - coeff * s[I]

    @ti.kernel
    def _combine_f32(self, y: ti.template(), x: ti.template(), s: ti.template(), coeff: ti.f32):
        for I in ti.grouped(x):
            y[I] = x[I] - coeff * s[I]
