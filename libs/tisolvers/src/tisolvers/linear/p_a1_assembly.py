"""Assembled-sparse p-coarse operator ``A1 = P_p^T A0 P_p`` with an on-device SpMV.

Entry point: :class:`SparseA1Operator`. ``A1`` is column-probed from the
matrix-free :class:`~tisolvers.linear.p_rap.PRapCoarseOperator` on the host
(``coarse_dof`` fine mat-vecs), symmetrised, and staged as CSR so the
h-levels below coarsen a sparse operator. Single coarse space, f64.
"""

from typing import TYPE_CHECKING

import numpy as np
import taichi as ti

from .._optional import require_scipy
from ..utils.reductions import csr_row_dot
from .base import PreconditionerBase
from .p_rap import PRapCoarseOperator

if TYPE_CHECKING:  # type-only; scipy is imported lazily
    import scipy.sparse as sp


@ti.data_oriented
class SparseA1Operator(PreconditionerBase):
    """Assembled-sparse coarse operator ``A1 = P_p^T A0 P_p`` with on-device SpMV.

    Call :meth:`assemble` before the first :meth:`apply`; re-call it per tangent.

    Args:
        rap_operator: matrix-free reference; its ``A0`` must be symmetric.
        drop_tol: entries with ``|A1[i,j]| <= drop_tol`` are dropped from the CSR.
        symmetry_atol_ratio: :meth:`assemble` raises if ``||A1 - A1^T|| / ||A1||``
            exceeds it; the measured value is kept in ``asymmetry_ratio``.
    """

    def __init__(
        self,
        rap_operator: PRapCoarseOperator,
        dtype=ti.f64,
        drop_tol: float = 0.0,
        symmetry_atol_ratio: float = 1e-10,
    ):
        if not isinstance(rap_operator, PRapCoarseOperator):
            raise TypeError(
                "rap_operator must be a PRapCoarseOperator (the matrix-free RAP "
                f"reference to assemble); got {type(rap_operator).__name__}"
            )
        if drop_tol < 0.0:
            raise ValueError(f"drop_tol must be >= 0, got {drop_tol}")

        self._rap = rap_operator
        self.dtype = dtype
        self.drop_tol = float(drop_tol)
        self.symmetry_atol_ratio = float(symmetry_atol_ratio)

        self.coarse_dof = int(rap_operator.coarse_dof)
        if self.coarse_dof < 1:
            raise ValueError(f"coarse space is empty/degenerate (coarse_dof={self.coarse_dof})")

        self.A1_csr: sp.csr_matrix | None = None
        self.nnz: int = 0
        self.asymmetry_ratio: float = float("nan")

        self._indptr = None  # (coarse_dof + 1,)  ti.i32
        self._indices = None  # (nnz,)             ti.i32
        self._data = None  # (nnz,)             dtype
        self._assembled = False

    def _probe_dense_a1(self) -> np.ndarray:
        """Dense ``A1`` from ``A1 e_j`` for every coarse unit vector (host)."""
        nc = self.coarse_dof
        xc = ti.field(self.dtype, shape=(nc,))
        yc = ti.field(self.dtype, shape=(nc,))
        A1 = np.zeros((nc, nc), dtype=np.float64)
        e = np.zeros(nc, dtype=np.float64)
        for j in range(nc):
            e[:] = 0.0
            e[j] = 1.0
            xc.from_numpy(e)
            self._rap.apply(yc, xc)
            A1[:, j] = yc.to_numpy()
        return A1

    def assemble(self) -> None:
        """Probe, check and symmetrise ``A1``, build the CSR and stage it on device."""
        # Lazy scipy import: ``import tisolvers.linear`` must work without scipy.
        sp = require_scipy("scipy.sparse", "SparseA1Operator.assemble")

        A1 = self._probe_dense_a1()

        nrm = np.linalg.norm(A1, "fro")
        asym = np.linalg.norm(A1 - A1.T, "fro")
        self.asymmetry_ratio = float(asym / nrm) if nrm > 0.0 else 0.0
        if self.asymmetry_ratio > self.symmetry_atol_ratio:
            raise ValueError(
                "assembled A1 is non-symmetric beyond tolerance "
                f"(||A1-A1^T||/||A1|| = {self.asymmetry_ratio:.3e} > "
                f"{self.symmetry_atol_ratio:.3e}); the fine operator A0 is not "
                "symmetric, so A1 = P^T A0 P is not a valid SPD coarse operator."
            )
        A1 = 0.5 * (A1 + A1.T)

        if self.drop_tol > 0.0:
            A1 = np.where(np.abs(A1) <= self.drop_tol, 0.0, A1)
        csr = sp.csr_matrix(A1)
        csr.eliminate_zeros()
        self.A1_csr = csr
        self.nnz = int(csr.nnz)

        indptr = np.ascontiguousarray(csr.indptr, dtype=np.int32)
        indices = np.ascontiguousarray(csr.indices, dtype=np.int32)
        data = np.ascontiguousarray(csr.data, dtype=np.float64)

        self._indptr = ti.field(ti.i32, shape=(self.coarse_dof + 1,))
        self._indptr.from_numpy(indptr)
        # nnz may be 0 (zero operator); allocate >= 1 so the fields are valid.
        nnz_alloc = max(self.nnz, 1)
        self._indices = ti.field(ti.i32, shape=(nnz_alloc,))
        self._data = ti.field(self.dtype, shape=(nnz_alloc,))
        if self.nnz > 0:
            self._indices.from_numpy(indices)
            self._data.from_numpy(data)

        self._assembled = True

    def dense_stencil_nnz_bound(self) -> int:
        """``coarse_dof**2``: one coarse element couples every coarse DOF."""
        return self.coarse_dof * self.coarse_dof

    @ti.kernel
    def _spmv(
        self,
        out: ti.template(),
        x: ti.template(),
        indptr: ti.template(),
        indices: ti.template(),
        data: ti.template(),
    ):
        """Race-free per-row-gather CSR SpMV ``out = A x``."""
        ti.loop_config(block_dim=256)
        for i in range(self.coarse_dof):
            out[i] = csr_row_dot(indptr, indices, data, x, i, self.dtype)

    def apply(self, out, x) -> None:
        """``out = A1 x`` via on-device CSR SpMV; requires :meth:`assemble`."""
        if not self._assembled:
            raise RuntimeError(
                "SparseA1Operator.apply called before assemble(); call "
                "assemble() once (host setup) before the first mat-vec."
            )
        self._spmv(out, x, self._indptr, self._indices, self._data)

    def matvec(self, out, x) -> None:
        """Alias for :meth:`apply` reading as an operator mat-vec ``out = A1 x``."""
        self.apply(out, x)
