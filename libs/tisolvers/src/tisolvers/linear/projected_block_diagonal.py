"""Projected per-voxel 6x6 Mandel block inverse ``G B^-1 G`` on a symmetric-tensor field.

Entry point: :class:`ProjectedBlockDiagonalPreconditioner`. Exact on
``range(G)`` for a homogeneous ``A = G C G``. Mandel order ``(xx, yy, zz,
sqrt2 xy, sqrt2 xz, sqrt2 yz)`` keeps the 6x6 symmetric. A block whose
Cholesky fails falls back to the floored diagonal; the count is reported.

The block inverse is formed when the kernel is compiled on one of two paths
(``_nw_engine.select_path``): ``ti.nw.solvers.cholesky_factor`` with the same pivot
threshold followed by six ``cholesky_solve`` calls on the unit vectors (native, the default
on NW_Engine in f32 and f64 on x64, arm64 and CUDA), or the unrolled Cholesky below
(reference: upstream Taichi, other pairs, differentiated kernels and the reference
override). Both read the same symmetrised block and agree to rounding, not
bitwise; the native inverse is symmetric only to rounding. Both paths run the same
finiteness scan and failure counters and apply the same floored-diagonal fallback (written
out once per path).
"""

import taichi as ti

from .. import _nw_engine
from ..utils.backend import as_local, coefficient_kernel
from .base import PreconditionerBase

_SQRT2 = 1.4142135623730951
_N = 6

CHOLESKY_FACTOR = "solvers.cholesky_factor"
CHOLESKY_SOLVE = "solvers.cholesky_solve"

# (operation, dtype, backend) triples that take the native path by default: f32 and f64 on
# x64, arm64 and CUDA.
QUALIFIED = frozenset(
    (operation, dtype, arch)
    for operation in (CHOLESKY_FACTOR, CHOLESKY_SOLVE)
    for dtype in ("f32", "f64")
    for arch in ("x64", "arm64", "cuda")
)


def selected_path(dtype) -> str:
    """``"native"`` when the factor and the solve both take the native path for ``dtype``
    in the kernel being compiled, else ``"reference"``."""
    query = {
        "dtype": str(dtype),
        "arch": _nw_engine.current_arch_name(),
        "differentiated": _nw_engine.compiling_differentiated_kernel(),
    }
    paths = {
        _nw_engine.select_path(operation, QUALIFIED, **query)
        for operation in (CHOLESKY_FACTOR, CHOLESKY_SOLVE)
    }
    return _nw_engine.NATIVE if paths == {_nw_engine.NATIVE} else _nw_engine.REFERENCE


def _use_native(dtype) -> bool:
    return selected_path(dtype) == _nw_engine.NATIVE


@ti.data_oriented
class ProjectedBlockDiagonalPreconditioner(PreconditionerBase):
    """Apply ``G B^-1 G`` with ``B`` the per-voxel 6x6 Mandel tangent block.

    Args:
        blocks: 6x6 matrix field refilled by ``assemble_blocks``; only its
            symmetric part is used.
        shape_field: 3x3 matrix field of the caller's layout, sizes the scratch.
        project: ``project(out, v)`` applies the orthogonal projector.
        relative_floor: fallback ``|diagonal|`` floor relative to the block's max entry.
    """

    def __init__(
        self,
        blocks,
        shape_field,
        project,
        assemble_blocks,
        *,
        relative_floor: float = 1.0e-10,
    ):
        if not 0.0 <= relative_floor < 1.0:
            raise ValueError(f"relative_floor must lie in [0, 1), got {relative_floor!r}")
        if (blocks.n, blocks.m) != (_N, _N):
            raise ValueError(f"blocks must be a 6x6 matrix field; got {blocks.n}x{blocks.m}")
        self.blocks = blocks
        self.project = project
        self.assemble_blocks = assemble_blocks
        self.relative_floor = float(relative_floor)
        self.inverse = ti.Matrix.field(_N, _N, dtype=blocks.dtype, shape=blocks.shape)
        self.scratch = ti.Matrix.field(
            shape_field.n, shape_field.m, dtype=shape_field.dtype, shape=shape_field.shape
        )
        self.fallbacks = ti.field(ti.i32, shape=())
        self.invalid = ti.field(ti.i32, shape=())
        self.ready = False
        self.apply_calls = 0

    def assemble(self):
        self.ready = False
        self.assemble_blocks()
        self._invert_blocks(self.relative_floor)
        if int(self.invalid[None]):
            raise ValueError("block diagonal contains a non-finite entry")
        self.ready = True

    @property
    def fallback_voxels(self) -> int:
        """Voxels whose 6x6 was not positive definite and fell back to the diagonal."""
        return int(self.fallbacks[None])

    def apply(self, z, r):
        if not self.ready:
            raise RuntimeError("Assemble block diagonal before applying it")
        self.project(self.scratch, r)
        self._block_solve()
        self.project(z, self.scratch)
        self.apply_calls += 1

    # ``floor`` meets f64 block entries: under an f32 default an f32 argument would round
    # a small relative floor (2^-150) to zero and the fallback would return 1.
    @coefficient_kernel(dtype=lambda self: self.blocks.dtype)
    def _invert_blocks(self, floor: float):
        self.fallbacks[None] = 0
        self.invalid[None] = 0
        for I in ti.grouped(self.blocks):
            raw = self.blocks[I]
            # Symmetrise: an asymmetric stray entry would make the Cholesky meaningless.
            block = 0.5 * (raw + raw.transpose())

            peak = as_local(0.0, self.blocks.dtype)
            finite = 1
            # A runtime loop: the scan is exact (max, isnan), so it needs no unrolling.
            for a, b in ti.ndrange(_N, _N):
                value = block[a, b]
                if ti.math.isnan(value) or ti.math.isinf(value):
                    finite = 0
                peak = ti.max(peak, ti.abs(value))
            if finite == 0:
                ti.atomic_or(self.invalid[None], 1)

            # Unrolled Cholesky; ``ok`` drops to 0 on a pivot <= 1e-12 * peak.
            lower = ti.Matrix.zero(self.blocks.dtype, _N, _N)
            ok = 1 if (finite == 1 and peak > 0.0) else 0
            tol = as_local(ti.f64(1.0e-12), self.blocks.dtype) * peak
            result = ti.Matrix.zero(self.blocks.dtype, _N, _N)
            if ti.static(_use_native(self.blocks.dtype)):
                # Same threshold; a non-finite block or a pivot <= tol fails the status. The
                # failed factor is all zeros and is not read: the fallback below replaces it.
                # The engine works in the field dtype (``block`` follows default_fp).
                factor = ti.nw.solvers.cholesky_factor(
                    ti.cast(block, self.blocks.dtype), diag_tol=ti.cast(tol, self.blocks.dtype)
                )
                if factor.status != ti.nw.solvers.STATUS_OK:
                    ok = 0
                if ok == 1:
                    # Column b of B^-1 solves B x = e_b.
                    for b in ti.static(range(_N)):
                        unit = ti.Vector.zero(self.blocks.dtype, _N)
                        unit[b] = 1.0
                        column = ti.nw.solvers.cholesky_solve(factor, unit)
                        for a in ti.static(range(_N)):
                            result[a, b] = column[a]
                else:
                    # Not positive definite: magnitude-floored diagonal for this voxel only.
                    ti.atomic_add(self.fallbacks[None], 1)
                    for a in ti.static(range(_N)):
                        magnitude = ti.max(ti.abs(block[a, a]), floor * peak)
                        result[a, a] = 1.0 / magnitude if magnitude > 0.0 else 1.0
            else:
                for i in ti.static(range(_N)):
                    acc = block[i, i]
                    for k in ti.static(range(i)):
                        acc -= lower[i, k] * lower[i, k]
                    if acc <= tol:
                        ok = 0
                    pivot = ti.sqrt(acc) if ok == 1 else 1.0
                    lower[i, i] = pivot
                    for j in ti.static(range(i + 1, _N)):
                        off = block[j, i]
                        for k in ti.static(range(i)):
                            off -= lower[j, k] * lower[i, k]
                        lower[j, i] = off / pivot

                if ok == 1:
                    # B^-1 = L^-T L^-1.
                    linv = ti.Matrix.zero(self.blocks.dtype, _N, _N)
                    for i in ti.static(range(_N)):
                        linv[i, i] = 1.0 / lower[i, i]
                        for j in ti.static(range(i)):
                            acc = as_local(0.0, self.blocks.dtype)
                            for k in ti.static(range(j, i)):
                                acc += lower[i, k] * linv[k, j]
                            linv[i, j] = -acc / lower[i, i]
                    # Unrolled on purpose: as a runtime loop the same sums round differently
                    # (up to 16 ulps on CPU), which would change the reference bits.
                    for a, b in ti.static(ti.ndrange(_N, _N)):
                        acc = as_local(0.0, self.blocks.dtype)
                        for k in ti.static(range(_N)):
                            acc += linv[k, a] * linv[k, b]
                        result[a, b] = acc
                else:
                    # Not positive definite: magnitude-floored diagonal for this voxel only.
                    ti.atomic_add(self.fallbacks[None], 1)
                    for a in ti.static(range(_N)):
                        magnitude = ti.max(ti.abs(block[a, a]), floor * peak)
                        result[a, a] = 1.0 / magnitude if magnitude > 0.0 else 1.0
            self.inverse[I] = result

    @ti.kernel
    def _block_solve(self):
        """``scratch <- B^-1 scratch`` through the Mandel 6-vector."""
        for I in ti.grouped(self.scratch):
            tensor = self.scratch[I]
            # sqrt(2) in the field dtype: a bare literal takes default_fp, so f64 fields under
            # an f32 default were scaled by an f32 sqrt(2) (3e-8 off); f32 fields keep their bits.
            sqrt2 = ti.cast(ti.f64(_SQRT2), self.scratch.dtype)
            rhs = ti.Vector(
                [
                    tensor[0, 0],
                    tensor[1, 1],
                    tensor[2, 2],
                    sqrt2 * 0.5 * (tensor[0, 1] + tensor[1, 0]),
                    sqrt2 * 0.5 * (tensor[0, 2] + tensor[2, 0]),
                    sqrt2 * 0.5 * (tensor[1, 2] + tensor[2, 1]),
                ]
            )
            out = self.inverse[I] @ rhs
            shear_xy = out[3] / sqrt2
            shear_xz = out[4] / sqrt2
            shear_yz = out[5] / sqrt2
            self.scratch[I] = ti.Matrix(
                [
                    [out[0], shear_xy, shear_xz],
                    [shear_xy, out[1], shear_yz],
                    [shear_xz, shear_yz, out[2]],
                ]
            )
