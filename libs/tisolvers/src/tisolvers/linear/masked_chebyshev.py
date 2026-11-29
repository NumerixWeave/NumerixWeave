"""Fixed-degree Chebyshev inverse of an SPD operator on an N-D scalar field.

Entry point: :class:`MaskedScalarChebyshevInverse`, an N-D adapter around the
1-D-only :class:`~tisolvers.linear.chebyshev_jacobi.ChebyshevJacobi`. A fixed
polynomial is the same linear map every call (fixed-count CG is not), so it is
admissible to non-flexible GMRES. Pass a magnitude-floored, positive diagonal.
"""

import taichi as ti

from ..utils.layout import Layout
from .base import PreconditionerBase
from .chebyshev_jacobi import ChebyshevJacobi


@ti.data_oriented
class MaskedScalarChebyshevInverse(PreconditionerBase):
    """``M^-1 r`` for an SPD operator over an N-D scalar Taichi field.

    Args:
        operator_apply: ``operator_apply(out, v)``; SPD, fixed between assembles.
        diagonal: strictly positive operator diagonal.
        free_mask: 1.0 free / 0.0 held, read live on every apply. Applied inside
            the operator (``mask A(mask v) + (1 - mask) D v``) so the polynomial
            targets ``(A_FF)^-1``, not ``(A^-1)_FF``.
        lower_edge: proven minimum eigenvalue of ``D^-1/2 A D^-1/2``; ``None``
            keeps the smoother band, which is too narrow for an inverse.
        degree: operator applications per :meth:`apply`.
        corner_mode: probe for :meth:`window_report`; a compact gather of a
            lattice must pass the lattice checkerboard gathered onto its DOFs.
    """

    def __init__(
        self,
        dims,
        operator_apply,
        diagonal,
        *,
        free_mask=None,
        degree: int = 20,
        dtype=ti.f64,
        lower_edge: float | None = None,
        corner_mode=None,
        **chebyshev_kwargs,
    ):
        self.dims = tuple(int(n) for n in dims)
        self.n = 1
        for extent in self.dims:
            self.n *= extent
        self._operator_apply = operator_apply
        self.diagonal = diagonal
        self.lower_edge = None if lower_edge is None else float(lower_edge)
        self.free_mask = free_mask
        self.corner_mode = corner_mode
        self.dtype = dtype
        self.apply_calls = 0
        self.operator_applications = 0

        self._flat_in = ti.field(dtype, shape=self.n)
        self._flat_out = ti.field(dtype, shape=self.n)
        self._nd_in = ti.field(dtype, shape=self.dims)
        self._nd_out = ti.field(dtype, shape=self.dims)
        self._flat_diag = ti.field(dtype, shape=self.n)
        self._flat_mask = ti.field(dtype, shape=self.n) if free_mask is not None else None
        # Allocated now but filled lazily: a kernel launch here would materialise
        # the SNode root before ``ChebyshevJacobi`` places its work vectors.
        self._flat_corner = ti.field(dtype, shape=self.n)

        self._chebyshev = ChebyshevJacobi(
            Layout(ndim=1, dims=(self.n,), kind="scalar"),
            self._flat_operator,
            self._flat_diag,
            degree=int(degree),
            dtype=dtype,
            selection=self._flat_mask,
            **chebyshev_kwargs,
        )
        self.ready = False

    @ti.kernel
    def _flatten(self, flat: ti.template(), nd: ti.template()):
        for I in ti.grouped(nd):
            flat[_flat_index(I, self.dims)] = nd[I]

    @ti.kernel
    def _unflatten(self, nd: ti.template(), flat: ti.template()):
        for I in ti.grouped(nd):
            nd[I] = flat[_flat_index(I, self.dims)]

    @ti.kernel
    def _scatter_masked(self, nd: ti.template(), flat: ti.template(), mask: ti.template()):
        for I in ti.grouped(nd):
            nd[I] = mask[I] * flat[_flat_index(I, self.dims)]

    @ti.kernel
    def _gather_masked(
        self,
        out_flat: ti.template(),
        nd: ti.template(),
        v_flat: ti.template(),
        mask: ti.template(),
        diagonal: ti.template(),
    ):
        for I in ti.grouped(nd):
            index = _flat_index(I, self.dims)
            m = mask[I]
            out_flat[index] = m * nd[I] + (1.0 - m) * diagonal[I] * v_flat[index]

    @ti.kernel
    def _build_corner_mode(self, flat: ti.template(), nd: ti.template()):
        """``e = (-1)^(i+j+k)`` in the flat layout (``(-1)^flat`` has the wrong parity on even grids)."""
        for I in ti.grouped(nd):
            parity = 0
            for axis in ti.static(range(len(self.dims))):
                parity += I[axis]
            flat[_flat_index(I, self.dims)] = 1.0 - 2.0 * (parity % 2)

    def _flat_operator(self, out_flat, v_flat):
        """Caller's N-D operator as a flat one, masked when a free mask is set."""
        if self.free_mask is None:
            self._unflatten(self._nd_in, v_flat)
            self._operator_apply(self._nd_out, self._nd_in)
            self._flatten(out_flat, self._nd_out)
        else:
            self._scatter_masked(self._nd_in, v_flat, self.free_mask)
            self._operator_apply(self._nd_out, self._nd_in)
            self._gather_masked(out_flat, self._nd_out, v_flat, self.free_mask, self.diagonal)
        self.operator_applications += 1

    def assemble(self, lower_edge: float | None = None) -> None:
        """Mirror the diagonal and mask, then estimate the spectrum (once per linearization)."""
        if lower_edge is not None:
            self.lower_edge = float(lower_edge)
        self._flatten(self._flat_diag, self.diagonal)
        if self._flat_mask is not None:
            self._flatten(self._flat_mask, self.free_mask)
        self._chebyshev.assemble()
        self._retarget_lower_edge()
        self.ready = True

    def window_report(self) -> dict:
        """Spectral window built, probed with the corner mode on the free set."""
        if not self.ready:
            raise RuntimeError("assemble the masked Chebyshev inverse before reporting its window")
        if self.corner_mode is None:
            self._build_corner_mode(self._flat_corner, self._nd_in)
        else:
            self._flatten(self._flat_corner, self.corner_mode)
        if self._flat_mask is not None:
            self._flatten(self._flat_mask, self.free_mask)
        return self._chebyshev.window_report(self._flat_corner)

    def _retarget_lower_edge(self) -> None:
        """Widen the polynomial band to ``[lower_edge, beta]`` when a lower edge is given.

        The smoother default ``alpha = 0.1 beta`` leaves the low spectrum untouched. A
        ``lower_edge`` below the true minimum only costs degree; above it is unsafe.
        """
        if self.lower_edge is None:
            return
        cheb = self._chebyshev
        lambda_max = float(getattr(cheb, "lambda_max", 0.0))
        if lambda_max <= 0.0:
            return
        cheb.rho = min(max(self.lower_edge / (cheb.inflate * lambda_max), 1.0e-12), 0.999)
        cheb.set_spectrum(lambda_max)

    def apply(self, z, r) -> None:
        if not self.ready:
            raise RuntimeError("assemble the masked Chebyshev inverse before applying it")
        # Re-read the mask on every application: a stale free set gives a newly
        # freed row no correction, so left-preconditioned GMRES never resolves it.
        if self._flat_mask is not None:
            self._flatten(self._flat_mask, self.free_mask)
        self._flatten(self._flat_in, r)
        self._chebyshev.apply(self._flat_out, self._flat_in)
        self._unflatten(z, self._flat_out)
        self.apply_calls += 1


@ti.func
def _flat_index(I, dims: ti.template()) -> ti.i32:
    """Row-major flat index of a grouped N-D index, for ndim in {1, 2, 3}."""
    index = 0
    if ti.static(len(dims) == 1):
        index = I[0]
    elif ti.static(len(dims) == 2):
        index = I[0] * dims[1] + I[1]
    else:
        index = (I[0] * dims[1] + I[1]) * dims[2] + I[2]
    return index
