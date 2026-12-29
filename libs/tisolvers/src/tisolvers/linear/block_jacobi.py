"""Matrix-free per-node block-Jacobi preconditioners (B = 1 or 3, f64).

Entry points: :class:`BlockJacobiPreconditioner` (closed-form inverse of
``D_a + eps_a I``, ``eps_a = max(eps_rel |tr D_a| / B, eps_abs)``) and
:class:`BlockJacobiCholesky` (on-device nodal Cholesky). Both fill blocks through
``set_assembler(callback)`` then ``assemble()``: zero, scatter, regularize, factor.
"""

from collections.abc import Callable

import taichi as ti

from ..utils.layout import Layout
from .base import PreconditionerBase

LayoutSpec = Layout

_SUPPORTED_BLOCK_SIZES = (1, 3)

# Dtype-aware determinant/denominator floor, well above the smallest normal so
# 1 / floor stays representable (issue #273).
_DET_FLOOR_BY_DTYPE: dict = {
    ti.f64: 1e-300,
    ti.f32: 1e-30,
}


def _resolve_det_floor(ti_type) -> float:
    """Near-zero determinant/denominator floor for ``ti_type``."""
    try:
        return _DET_FLOOR_BY_DTYPE[ti_type]
    except KeyError as exc:
        supported = ", ".join(str(t) for t in _DET_FLOOR_BY_DTYPE)
        raise TypeError(
            f"BlockJacobiPreconditioner has no determinant floor registered "
            f"for dtype {ti_type}; supported: {supported}."
        ) from exc


@ti.data_oriented
class BlockJacobiPreconditioner(PreconditionerBase):
    """Per-node block-Jacobi preconditioner storing ``M[a] = inv(D[a] + eps_a I)``.

    ``block_size`` defaults to ``layout.vec_dim``; only 1 and 3 are supported, f64 only.
    ``M`` is a persistent ``ti.Matrix.field(B, B)`` on its own ``ti.root`` subtree.

    On a distributed solve the assembler must scatter the completed block ``D[a]`` (the sum
    of every rank's contribution) of each owned node; blocks of non-owned nodes are not read
    for owned results.
    """

    POINTWISE_APPLY = True

    def __init__(
        self,
        layout: LayoutSpec,
        block_size: int | None = None,
        eps_rel: float = 1e-10,
        eps_abs: float = 1e-30,
        ti_type=ti.f64,
    ):
        # Kernel args are hard-coded ti.f64; reject other dtypes rather than miscompile.
        if ti_type is not ti.f64:
            raise TypeError(
                f"BlockJacobiPreconditioner currently supports only ti.f64; "
                f"got {ti_type}. ti.f32 / mixed-precision will be added in v2."
            )

        self.layout = layout
        self.eps_rel = float(eps_rel)
        self.eps_abs = float(eps_abs)
        self.ti_type = ti_type
        self._det_floor = _resolve_det_floor(ti_type)

        # Python int, so ti.static(self.B == ...) specializes at compile time.
        B = int(layout.vec_dim) if block_size is None else int(block_size)

        if B not in _SUPPORTED_BLOCK_SIZES:
            raise ValueError(
                f"BlockJacobiPreconditioner: unsupported block_size={B}. "
                f"v1 supports only B in {_SUPPORTED_BLOCK_SIZES} "
                "(scalar PDE -> 1; 3-D mechanics -> 3)."
            )
        self.B = B

        # Own ti.root subtree, independent of any solver's FieldsBuilder.
        self.M = ti.Matrix.field(B, B, dtype=ti_type, name=f"BlockJacobi_M_B{B}")
        ti.root.dense(layout.axes(), layout.dims).place(self.M)

        self._assembler: Callable[[ti.template()], None] | None = None

    def set_assembler(self, callback: Callable[[ti.template()], None]) -> None:
        """Register ``callback(M_buffer)``: scatter ``D[a]`` into the zeroed buffer, never invert."""
        self._assembler = callback

    def assemble(self) -> None:
        """Zero, scatter, regularize and invert: afterwards ``M[a] = inv(D[a] + eps_a I)``."""
        if self._assembler is None:
            raise RuntimeError(
                "BlockJacobiPreconditioner.assemble() called before "
                "set_assembler(callback) — no per-node block source."
            )
        self.M.fill(0.0)
        self._assembler(self.M)
        self._regularize_and_invert_kernel(self.M, self.eps_rel, self.eps_abs)

    def apply(self, z: ti.template(), r: ti.template()) -> None:
        """``z = M^{-1} r`` (per-node block multiply against stored inverse)."""
        self._apply_kernel(z, r, self.M)

    # No apply_metric override: the stored block is the inverse, not M, so the
    # identity stub is correct and has_metric() is False.

    def has_metric(self) -> bool:
        """False: apply_metric is the identity stub."""
        return False

    # Closed-form 3x3 inverse: adjugate / det, det = a(ei - fh) - b(di - fg) + c(dh - eg).
    @ti.func
    def _inv3x3(self, A):
        a = A[0, 0]
        b = A[0, 1]
        c = A[0, 2]
        d = A[1, 0]
        e = A[1, 1]
        f = A[1, 2]
        g = A[2, 0]
        h = A[2, 1]
        i = A[2, 2]

        c00 = e * i - f * h
        c01 = c * h - b * i
        c02 = b * f - c * e
        c10 = f * g - d * i
        c11 = a * i - c * g
        c12 = c * d - a * f
        c20 = d * h - e * g
        c21 = b * g - a * h
        c22 = a * e - b * d

        det = a * c00 + b * c10 + c * c20
        # Signed dtype-aware floor for indefinite blocks with tiny |det|; ti.select
        # because a Python `if` on a Taichi expression does not compile.
        floor_mag = ti.cast(self._det_floor, self.ti_type)
        signed_floor = ti.select(det >= ti.cast(0.0, self.ti_type), floor_mag, -floor_mag)
        det_safe = ti.select(ti.abs(det) < floor_mag, signed_floor, det)
        inv_det = ti.cast(1.0, self.ti_type) / det_safe
        Inv = ti.Matrix.zero(self.ti_type, 3, 3)
        Inv[0, 0] = c00 * inv_det
        Inv[0, 1] = c01 * inv_det
        Inv[0, 2] = c02 * inv_det
        Inv[1, 0] = c10 * inv_det
        Inv[1, 1] = c11 * inv_det
        Inv[1, 2] = c12 * inv_det
        Inv[2, 0] = c20 * inv_det
        Inv[2, 1] = c21 * inv_det
        Inv[2, 2] = c22 * inv_det
        return Inv

    @ti.kernel
    def _regularize_and_invert_kernel(
        self,
        M: ti.template(),
        eps_rel: ti.f64,
        eps_abs: ti.f64,
    ):
        for I in ti.grouped(M):
            if ti.static(self.B == 1):
                d = M[I][0, 0]
                eps_a = ti.max(eps_rel * ti.abs(d), eps_abs)
                denom = d + eps_a
                # Same signed dtype-aware floor as the 3x3 path.
                floor_mag = ti.cast(self._det_floor, self.ti_type)
                signed_floor = ti.select(denom >= ti.cast(0.0, self.ti_type), floor_mag, -floor_mag)
                denom_safe = ti.select(
                    ti.abs(denom) < floor_mag,
                    signed_floor,
                    denom,
                )
                M[I][0, 0] = ti.cast(1.0, self.ti_type) / denom_safe
            else:
                # Register snapshot: without it the inverse write races the regularization reads.
                A = M[I]
                tr = A[0, 0] + A[1, 1] + A[2, 2]
                eps_a = ti.max(
                    eps_rel * ti.abs(tr) / ti.cast(3.0, self.ti_type),
                    eps_abs,
                )
                A[0, 0] += eps_a
                A[1, 1] += eps_a
                A[2, 2] += eps_a
                M[I] = self._inv3x3(A)

    @ti.kernel
    def _apply_kernel(
        self,
        z: ti.template(),
        r: ti.template(),
        M: ti.template(),
    ):
        for I in ti.grouped(r):
            if ti.static(self.B == 1):
                # B = 1: r / z may be scalar or Vector.field(1); the inverse is M[I][0, 0].
                if ti.static(self.layout.kind == "scalar"):
                    z[I] = M[I][0, 0] * r[I]
                else:
                    for k in ti.static(range(1)):
                        z[I][k] = M[I][0, 0] * r[I][k]
            else:
                # B = 3: r / z are Vector.field(3).
                rv = ti.Vector.zero(self.ti_type, 3)
                for k in ti.static(range(3)):
                    rv[k] = r[I][k]
                zv = M[I] @ rv
                for k in ti.static(range(3)):
                    z[I][k] = zv[k]


# Block size of the Cholesky smoother (3-D displacement nodal blocks).
_CHOL_BLOCK_SIZE = 3


@ti.data_oriented
class BlockJacobiCholesky(PreconditionerBase):
    r"""Block-Jacobi smoother with on-device nodal Cholesky ``D_a = L_a L_a^T``.

    ``assemble`` runs ``zero -> assembler -> [+ a1 M_L] -> lift BC -> Cholesky``;
    ``apply`` does forward/back substitution, so ``M^-1`` is SPD by construction.
    Pivots are floored to ``eps_a = max(eps_rel |tr D_a| / m, eps_abs)`` (never NaN).

    Args:
        selection: per-component mask (1 free, 0 constrained); a constrained
            component gets an identity row/col, i.e. a residual passthrough.
        mass_lumped, newmark_a1: per-node lumped mass field and Newmark ``a1``;
            ``a1 M_L`` is added to the block diagonal. None disables it.

    On a distributed solve the assembler, the lumped mass and the selection must hold the
    completed values of each owned node; non-owned nodes are not read for owned results.
    """

    POINTWISE_APPLY = True

    def __init__(
        self,
        layout: LayoutSpec,
        block_size: int | None = None,
        selection: ti.template() = None,
        mass_lumped: ti.template() = None,
        newmark_a1: float = 0.0,
        eps_rel: float = 1e-10,
        eps_abs: float = 1e-30,
        ti_type=ti.f64,
    ):
        if ti_type is not ti.f64:
            raise TypeError(
                f"BlockJacobiCholesky currently supports only ti.f64; got {ti_type}. "
                "ti.f32 / mixed-precision will be added in v2."
            )

        self.layout = layout
        self.eps_rel = float(eps_rel)
        self.eps_abs = float(eps_abs)
        self.ti_type = ti_type
        self.selection = selection
        self.mass_lumped = mass_lumped
        self.newmark_a1 = float(newmark_a1)
        # ``x is not None`` is not legal in Taichi scope: resolve presence on the host.
        self._has_mass = mass_lumped is not None
        self._has_selection = selection is not None

        B = int(layout.vec_dim) if block_size is None else int(block_size)
        if B not in _SUPPORTED_BLOCK_SIZES:
            raise ValueError(
                f"BlockJacobiCholesky: unsupported block_size={B}. "
                f"v1 supports only B in {_SUPPORTED_BLOCK_SIZES} "
                "(scalar PDE -> 1; 3-D mechanics -> 3)."
            )
        self.B = B

        # Holds D_a until factorization, then L_a (only the lower triangle is read).
        self.M = ti.Matrix.field(B, B, dtype=ti_type, name=f"BlockJacobiChol_L_B{B}")
        ti.root.dense(layout.axes(), layout.dims).place(self.M)

        self._assembler: Callable[[ti.template()], None] | None = None

    def set_assembler(self, callback: Callable[[ti.template()], None]) -> None:
        """Register ``callback(M_buffer)``: scatter ``D_a``, never factor."""
        self._assembler = callback

    def assemble(self) -> None:
        """Zero, scatter, add ``a1 M_L``, lift BCs and factor: afterwards ``M[a] = L_a``."""
        if self._assembler is None:
            raise RuntimeError(
                "BlockJacobiCholesky.assemble() called before "
                "set_assembler(callback) — no per-node block source."
            )
        self.M.fill(0.0)
        self._assembler(self.M)
        self._factor_kernel(self.M, self.eps_rel, self.eps_abs, self.newmark_a1)

    def apply(self, z: ti.template(), r: ti.template()) -> None:
        """``z = M^-1 r`` by per-node forward/back substitution on ``L_a``."""
        self._apply_kernel(z, r, self.M)

    def has_metric(self) -> bool:
        return False

    @ti.func
    def _node_mask(self, I, j: ti.template()):
        """Mask of component ``j`` at node ``I``: 1 free, 0 constrained (1 without a selection)."""
        m = ti.cast(1.0, self.ti_type)
        if ti.static(self._has_selection):
            if ti.static(self.layout.kind == "scalar"):
                m = self.selection[I]
            else:
                m = self.selection[I][j]
        return m

    @ti.func
    def _chol3(self, A, eps_a):
        """Lower-triangular ``L`` with ``A ~= L L^T``; pivots floored to ``eps_a``."""
        L = ti.Matrix.zero(self.ti_type, 3, 3)
        for j in ti.static(range(3)):
            d = A[j, j]
            for k in ti.static(range(j)):
                d -= L[j, k] * L[j, k]
            d = ti.max(d, eps_a)
            Ljj = ti.sqrt(d)
            L[j, j] = Ljj
            inv_Ljj = ti.cast(1.0, self.ti_type) / Ljj
            for i in ti.static(range(j + 1, 3)):
                s = A[i, j]
                for k in ti.static(range(j)):
                    s -= L[i, k] * L[j, k]
                L[i, j] = s * inv_Ljj
        return L

    @ti.kernel
    def _factor_kernel(
        self,
        M: ti.template(),
        eps_rel: ti.f64,
        eps_abs: ti.f64,
        newmark_a1: ti.f64,
    ):
        for I in ti.grouped(M):
            if ti.static(self.B == 1):
                d = M[I][0, 0]
                if ti.static(self._has_mass):
                    d += newmark_a1 * self.mass_lumped[I]
                free = self._node_mask(I, 0)
                # Constrained DOF: L[0,0] = 1, a residual passthrough.
                eps_a = ti.max(eps_rel * ti.abs(d), eps_abs)
                d_reg = ti.max(d, eps_a)
                Ljj = ti.select(free > 0.5, ti.sqrt(d_reg), ti.cast(1.0, self.ti_type))
                M[I][0, 0] = Ljj
            else:
                A = M[I]
                if ti.static(self._has_mass):
                    mterm = newmark_a1 * self.mass_lumped[I]
                    A[0, 0] += mterm
                    A[1, 1] += mterm
                    A[2, 2] += mterm
                tr = A[0, 0] + A[1, 1] + A[2, 2]
                eps_a3 = ti.max(
                    eps_rel * ti.abs(tr) / ti.cast(3.0, self.ti_type),
                    eps_abs,
                )
                # Lift BCs before factoring so the block stays symmetric.
                for j in ti.static(range(3)):
                    free = self._node_mask(I, j)
                    is_free = free > 0.5
                    for k in ti.static(range(3)):
                        A[j, k] = ti.select(is_free, A[j, k], ti.cast(0.0, self.ti_type))
                        A[k, j] = ti.select(is_free, A[k, j], ti.cast(0.0, self.ti_type))
                    A[j, j] = ti.select(is_free, A[j, j], ti.cast(1.0, self.ti_type))
                M[I] = self._chol3(A, eps_a3)

    @ti.kernel
    def _apply_kernel(
        self,
        z: ti.template(),
        r: ti.template(),
        M: ti.template(),
    ):
        for I in ti.grouped(r):
            if ti.static(self.B == 1):
                Ljj = M[I][0, 0]
                # z = r / Ljj^2; Ljj = 1 on a constrained DOF (passthrough).
                inv = ti.cast(1.0, self.ti_type) / (Ljj * Ljj)
                if ti.static(self.layout.kind == "scalar"):
                    z[I] = inv * r[I]
                else:
                    for k in ti.static(range(1)):
                        z[I][k] = inv * r[I][k]
            else:
                L = M[I]
                rv = ti.Vector.zero(self.ti_type, 3)
                for k in ti.static(range(3)):
                    rv[k] = r[I][k]

                yv = ti.Vector.zero(self.ti_type, 3)
                for i in ti.static(range(3)):
                    s = rv[i]
                    for k in ti.static(range(i)):
                        s -= L[i, k] * yv[k]
                    yv[i] = s / L[i, i]

                zv = ti.Vector.zero(self.ti_type, 3)
                for ii in ti.static(range(3)):
                    i = ti.static(2 - ii)
                    s = yv[i]
                    for k in ti.static(range(i + 1, 3)):
                        s -= L[k, i] * zv[k]
                    zv[i] = s / L[i, i]

                for k in ti.static(range(3)):
                    z[I][k] = zv[k]
