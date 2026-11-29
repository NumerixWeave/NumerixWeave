"""Symmetric two-level additive Schwarz preconditioner (SPD, for CG).

``M^-1 = R0^T A0^-1 R0 + sum_i Ri^T Ai^-1 Ri``: overlapping subdomains with
exact dense local inverses (unweighted, so ``M`` stays symmetric) plus a
piecewise-constant Galerkin coarse space. 1-D scalar CSR only; setup forms
dense inverses on the host, so this is a small-problem reference.
"""

from typing import TYPE_CHECKING

import numpy as np
import taichi as ti

from .._optional import require_scipy
from .base import LayoutSpec, PreconditionerBase

if TYPE_CHECKING:  # type-only; scipy is imported lazily
    import scipy.sparse as sp


@ti.data_oriented
class TwoLevelSchwarzPreconditioner(PreconditionerBase):
    """Two-level (overlapping Schwarz + coarse) SPD preconditioner for CG/PCG.

    Args:
        layout: 1-D ``kind="scalar"`` only.
        indptr, indices, data: CSR of the SPD operator ``A``.
        block_size: nodes per non-overlapping subdomain (= coarsening factor).
        overlap: subdomain overlap half-width in nodes.
    """

    def __init__(
        self,
        layout: LayoutSpec,
        indptr: np.ndarray,
        indices: np.ndarray,
        data: np.ndarray,
        block_size: int,
        overlap: int = 4,
        dtype=ti.f64,
    ):
        if layout.kind != "scalar" or layout.ndim != 1:
            raise NotImplementedError(
                "TwoLevelSchwarzPreconditioner v1 supports 1-D scalar layouts only; "
                f"got ndim={layout.ndim}, kind={layout.kind!r}."
            )
        if block_size < 2:
            raise ValueError("block_size must be >= 2")
        if overlap < 0:
            raise ValueError("overlap must be >= 0")

        self.layout = layout
        self.dtype = dtype
        self.n = int(layout.dims[0])
        self.block_size = int(block_size)
        self.overlap = int(overlap)

        # Lazy scipy import: ``import tisolvers.linear`` must work without scipy.
        sp = require_scipy("scipy.sparse", "TwoLevelSchwarzPreconditioner")

        A = sp.csr_matrix((data, indices, indptr), shape=(self.n, self.n))
        self._build_local_inverses(A)
        self._build_coarse(A)
        self._stage_device_fields()

    def _build_local_inverses(self, A: "sp.csr_matrix") -> None:
        n, bs, ov = self.n, self.block_size, self.overlap
        starts = list(range(0, n, bs))
        self.num_sub = len(starts)
        self.max_len = min(n, bs + 2 * ov)

        sub_start = np.zeros(self.num_sub, dtype=np.int32)
        sub_len = np.zeros(self.num_sub, dtype=np.int32)
        Ainv = np.zeros((self.num_sub, self.max_len, self.max_len), dtype=np.float64)
        for si, s in enumerate(starts):
            lo = max(0, s - ov)
            hi = min(n, s + bs + ov)
            idx = np.arange(lo, hi)
            L = idx.size
            Aii = A[np.ix_(idx, idx)].toarray()
            # Principal submatrices of an SPD A are SPD, so the inverse exists.
            Ainv[si, :L, :L] = np.linalg.inv(Aii)
            sub_start[si] = lo
            sub_len[si] = L
        self._sub_start_np = sub_start
        self._sub_len_np = sub_len
        self._Ainv_np = Ainv

    def _build_coarse(self, A: "sp.csr_matrix") -> None:
        sp = require_scipy("scipy.sparse", "TwoLevelSchwarzPreconditioner")

        n, bs = self.n, self.block_size
        starts = list(range(0, n, bs))
        self.ncoarse = len(starts)
        # R0[c, i] = 1 iff node i lies in non-overlapping block c.
        rows, cols = [], []
        for c, s in enumerate(starts):
            for i in range(s, min(n, s + bs)):
                rows.append(c)
                cols.append(i)
        R0 = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(self.ncoarse, n))
        A0 = (R0 @ A @ R0.T).toarray()
        self._A0inv_np = np.linalg.inv(A0)
        self._block_np = np.minimum(np.arange(n) // bs, self.ncoarse - 1).astype(np.int32)

    def _stage_device_fields(self) -> None:
        """Copy host-built operators into Taichi fields (one-time)."""
        self.f_start = ti.field(ti.i32, shape=(self.num_sub,))
        self.f_len = ti.field(ti.i32, shape=(self.num_sub,))
        self.f_Ainv = ti.field(self.dtype, shape=(self.num_sub, self.max_len, self.max_len))
        self.f_A0inv = ti.field(self.dtype, shape=(self.ncoarse, self.ncoarse))
        self.f_block = ti.field(ti.i32, shape=(self.n,))
        self.f_rc = ti.field(self.dtype, shape=(self.ncoarse,))
        self.f_zc = ti.field(self.dtype, shape=(self.ncoarse,))

        self.f_start.from_numpy(self._sub_start_np)
        self.f_len.from_numpy(self._sub_len_np)
        self.f_Ainv.from_numpy(self._Ainv_np.astype(np.float64))
        self.f_A0inv.from_numpy(self._A0inv_np.astype(np.float64))
        self.f_block.from_numpy(self._block_np)
        del self._Ainv_np, self._A0inv_np

    @ti.kernel
    def _zero(self, z: ti.template()):
        for i in range(self.n):
            z[i] = ti.cast(0.0, self.dtype)

    @ti.kernel
    def _apply_local(self, z: ti.template(), r: ti.template()):
        # One thread per subdomain; overlapping scatter needs atomic_add.
        for s in range(self.num_sub):
            st = self.f_start[s]
            L = self.f_len[s]
            for a in range(L):
                acc = ti.cast(0.0, self.dtype)
                for b in range(L):
                    acc += self.f_Ainv[s, a, b] * r[st + b]
                ti.atomic_add(z[st + a], acc)

    @ti.kernel
    def _restrict(self, r: ti.template()):
        for c in range(self.ncoarse):
            self.f_rc[c] = ti.cast(0.0, self.dtype)
        for i in range(self.n):
            ti.atomic_add(self.f_rc[self.f_block[i]], r[i])

    @ti.kernel
    def _coarse_solve(self):
        for c in range(self.ncoarse):
            acc = ti.cast(0.0, self.dtype)
            for d in range(self.ncoarse):
                acc += self.f_A0inv[c, d] * self.f_rc[d]
            self.f_zc[c] = acc

    @ti.kernel
    def _prolong_add(self, z: ti.template()):
        # z += R0^T z_c; each fine dof reads its unique coarse dof, no atomics.
        for i in range(self.n):
            z[i] += self.f_zc[self.f_block[i]]

    def apply(self, z, r) -> None:
        """``z = M^-1 r`` with device kernels only."""
        self._zero(z)
        self._apply_local(z, r)
        self._restrict(r)
        self._coarse_solve()
        self._prolong_add(z)
