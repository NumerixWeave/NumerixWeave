"""Block-CSR (3x3) fine-level operator (:class:`BSR3Operator`) with block SpMV and diagonal extraction.

Same operator as the scalar CSR (built from it), with ~9x smaller index arrays and
the loaded x-block reused across B rows; coarse AMG levels stay scalar CSR.
Ordering is node-major: scalar DOF ``= node * B + comp`` and
``block_data[k][a, b] = A[I*B + a, J*B + b]``.
"""

import numpy as np
import taichi as ti

from ..utils.layout import Layout
from ..utils.snode_trees import OwnedFields

# Fine-level block size (3-D elasticity); the kernels unroll over B via ti.static.
BSR_BLOCK_SIZE = 3


def _scalar_csr_to_bsr_numpy(indptr, indices, data, n: int, block_size: int):
    """Pure-numpy port of scipy ``tobsr(blocksize=(B, B)).sort_indices()``.

    A block is stored when any of its scalar entries is present (padded with zeros);
    duplicate scalar entries are summed; blocks come out in sorted order.
    """
    nblock = n // block_size
    nnz = int(indices.shape[0])
    block_indptr = np.zeros(nblock + 1, dtype=np.int32)
    if nnz == 0:
        return block_indptr, np.zeros(0, dtype=np.int32), np.zeros((0, block_size, block_size))

    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr.astype(np.int64)))
    cols = indices.astype(np.int64)
    block_row = rows // block_size
    block_col = cols // block_size
    intra_r = (rows % block_size).astype(np.int64)
    intra_c = (cols % block_size).astype(np.int64)

    block_key = block_row * np.int64(nblock) + block_col
    order = np.argsort(block_key, kind="stable")
    bk_sorted = block_key[order]
    uniq_mask = np.empty(bk_sorted.shape[0], dtype=bool)
    uniq_mask[0] = True
    np.not_equal(bk_sorted[1:], bk_sorted[:-1], out=uniq_mask[1:])
    group_id_sorted = np.cumsum(uniq_mask) - 1
    block_of_entry = np.empty(group_id_sorted.shape[0], dtype=np.int64)
    block_of_entry[order] = group_id_sorted
    n_blocknnz = int(group_id_sorted[-1]) + 1

    uniq_block_keys = bk_sorted[uniq_mask]
    blk_brow = (uniq_block_keys // np.int64(nblock)).astype(np.int64)
    blk_bcol = (uniq_block_keys % np.int64(nblock)).astype(np.int32)
    np.add.at(block_indptr, blk_brow + 1, 1)
    np.cumsum(block_indptr, out=block_indptr)
    block_indices = np.ascontiguousarray(blk_bcol, dtype=np.int32)

    block_data = np.zeros((n_blocknnz, block_size, block_size), dtype=np.float64)
    np.add.at(block_data, (block_of_entry, intra_r, intra_c), data.astype(np.float64))
    return block_indptr, block_indices, np.ascontiguousarray(block_data)


def scalar_csr_to_bsr_arrays(A_csr, block_size: int = BSR_BLOCK_SIZE):
    """Convert a square node-major scalar CSR to BSR ``(block_indptr, block_indices, block_data)``.

    ``block_indptr`` int32 ``(n_blockrows + 1,)``, ``block_indices`` int32 block
    columns, ``block_data`` float64 ``(n_blocknnz, B, B)``; the size must be a
    multiple of ``block_size``.
    """
    A = A_csr.tocsr()
    A.sort_indices()
    n = int(A.shape[0])
    if n != A.shape[1]:
        raise ValueError(f"BSR conversion expects a square operator; got shape {A.shape}.")
    if n % block_size != 0:
        raise ValueError(
            f"operator size {n} is not a multiple of block_size {block_size} "
            "(node-major x dim layout required for a BSR fine operator)."
        )
    return _scalar_csr_to_bsr_numpy(
        np.ascontiguousarray(A.indptr, dtype=np.int64),
        np.ascontiguousarray(A.indices, dtype=np.int64),
        np.ascontiguousarray(A.data, dtype=np.float64),
        n,
        int(block_size),
    )


@ti.data_oriented
class BSR3Operator:
    """On-device block-CSR fine operator; ``matvec`` works on ``ti.Vector.field(B)`` over nodes.

    Each block-row is owned by one loop iteration (no atomics). ``matvec_flat``
    is the same operator on flat scalar fields of size ``ndof``. ``layout`` is the
    vector layout ``(n_blockrows,)``, ``vec_dim = B`` the matvec expects.
    """

    def __init__(self, A_csr, block_size: int = BSR_BLOCK_SIZE, dtype=ti.f64):
        self.dtype = dtype
        self.block_size = int(block_size)
        block_indptr, block_indices, block_data = scalar_csr_to_bsr_arrays(
            A_csr, block_size=self.block_size
        )
        self.n_blockrows = int(block_indptr.shape[0] - 1)
        self.n_blocknnz = int(block_indices.shape[0])
        self.ndof = self.n_blockrows * self.block_size
        self.layout = Layout(
            ndim=1,
            dims=(self.n_blockrows,),
            kind="vector",
            vec_dim=self.block_size,
        )

        # Own tree: release() frees it when a hierarchy is replaced. see lesson L20261105-zh4p
        nnz_alloc = max(self.n_blocknnz, 1)  # keep fields valid on an empty operator
        self._owned = OwnedFields()
        self._block_indptr = self._owned.scalar(ti.i32, self.n_blockrows + 1)
        self._block_indices = self._owned.scalar(ti.i32, nnz_alloc)
        self._block_data = self._owned.matrix(
            self.block_size, self.block_size, self.dtype, nnz_alloc
        )
        self._owned.finalize()
        self._extra_owned: list[OwnedFields] = []
        # Host block pattern, kept for the in-place update_values() check.
        self._ref_block_indptr = block_indptr
        self._ref_block_indices = block_indices
        self._block_indptr.from_numpy(block_indptr)
        if self.n_blocknnz > 0:
            self._block_indices.from_numpy(block_indices)
            self._upload_block_data(block_data)

    def _upload_block_data(self, block_data) -> None:
        # Host copy in the field's precision: an f64 array into an f32 field
        # compiles an f64 copy kernel, which Metal/Vulkan reject.
        np_dt = np.float64 if self.dtype == ti.f64 else np.float32
        self._block_data.from_numpy(np.ascontiguousarray(block_data, dtype=np_dt))

    def update_values(self, A_csr) -> None:
        """Adopt the numbers of ``A_csr`` in place; its block pattern must equal this operator's."""
        block_indptr, block_indices, block_data = scalar_csr_to_bsr_arrays(
            A_csr, block_size=self.block_size
        )
        if not (
            np.array_equal(block_indptr, self._ref_block_indptr)
            and np.array_equal(block_indices, self._ref_block_indices)
        ):
            raise ValueError("BSR3Operator.update_values needs the operator's exact block pattern.")
        if self.n_blocknnz > 0:
            self._upload_block_data(block_data)

    @property
    def block_storage(self):
        """The ``ti.Matrix.field(B, B)`` of block values, one cell per stored block.

        A writer may fill it in place in this operator's block pattern. An empty operator
        keeps one placeholder cell, which is not a block: write nothing then.
        """
        return self._block_data

    def same_block_pattern(self, block_indptr, block_indices) -> bool:
        """True iff the given host block pattern equals this operator's."""
        return np.array_equal(block_indptr, self._ref_block_indptr) and np.array_equal(
            block_indices, self._ref_block_indices
        )

    @ti.kernel
    def _copy_block_data(self, dst: ti.template(), src: ti.types.ndarray(ndim=3), n: ti.i32):
        for k in range(n):
            for a, b in ti.static(ti.ndrange(self.block_size, self.block_size)):
                dst[k][a, b] = src[k, a, b]

    def adopt_block_data(self, block_data) -> None:
        """Copy block values from a device ndarray ``(n_blocknnz, B, B)`` (no host round trip).

        The caller guarantees the values follow this operator's block pattern
        (:meth:`same_block_pattern`); only the shape is checked here.
        """
        want = (self.n_blocknnz, self.block_size, self.block_size)
        if tuple(block_data.shape) != want:
            raise ValueError(
                f"BSR3Operator.adopt_block_data needs shape {want}; got {tuple(block_data.shape)}."
            )
        if self.n_blocknnz > 0:
            self._copy_block_data(self._block_data, block_data, self.n_blocknnz)

    @ti.kernel
    def _extract_scalar_diag(
        self,
        out: ti.template(),
        block_indptr: ti.template(),
        block_indices: ti.template(),
        block_data: ti.template(),
        n_blockrows: ti.i32,
    ):
        for I in range(n_blockrows):
            for a in ti.static(range(self.block_size)):
                out[I * self.block_size + a] = ti.cast(ti.f64(0.0), self.dtype)
            for k in range(block_indptr[I], block_indptr[I + 1]):
                if block_indices[k] == I:
                    for a in ti.static(range(self.block_size)):
                        out[I * self.block_size + a] = block_data[k][a, a]

    def extract_scalar_diagonal(self, out) -> None:
        """Write the scalar diagonal (length ``ndof``) into the scalar field ``out``.

        Equals ``A_csr.diagonal()`` of the operator this view holds: a diagonal entry is
        stored once, so no sum is involved.
        """
        self._extract_scalar_diag(
            out,
            self._block_indptr,
            self._block_indices,
            self._block_data,
            self.n_blockrows,
        )

    def release(self) -> None:
        """Destroy this operator's fields and every block diagonal it allocated (idempotent)."""
        for owned in (self._owned, *self._extra_owned):
            owned.release()
        self._extra_owned = []

    @ti.kernel
    def _block_spmv(
        self,
        out: ti.template(),
        x: ti.template(),
        block_indptr: ti.template(),
        block_indices: ti.template(),
        block_data: ti.template(),
        n_blockrows: ti.i32,
    ):
        """``out[I] = sum_{J in row I} block_data[k] @ x[J]``."""
        # CUDA launch hint; a no-op on CPU.
        ti.loop_config(block_dim=256)
        for I in range(n_blockrows):
            acc = ti.Vector.zero(self.dtype, self.block_size)
            for k in range(block_indptr[I], block_indptr[I + 1]):
                J = block_indices[k]
                acc += block_data[k] @ x[J]
            out[I] = acc

    def matvec(self, out, x) -> None:
        """``out = A x`` on ``ti.Vector.field(B)`` fields; ``x`` is read-only."""
        self._block_spmv(
            out,
            x,
            self._block_indptr,
            self._block_indices,
            self._block_data,
            self.n_blockrows,
        )

    apply = matvec

    @ti.kernel
    def _block_spmv_flat(
        self,
        out: ti.template(),
        x: ti.template(),
        block_indptr: ti.template(),
        block_indices: ti.template(),
        block_data: ti.template(),
        n_blockrows: ti.i32,
    ):
        """``out = A x`` on flat scalar fields (DOF ``I*B + a``)."""
        ti.loop_config(block_dim=256)
        for I in range(n_blockrows):
            base = I * self.block_size
            acc = ti.Vector.zero(self.dtype, self.block_size)
            for k in range(block_indptr[I], block_indptr[I + 1]):
                J = block_indices[k]
                jbase = J * self.block_size
                xj = ti.Vector.zero(self.dtype, self.block_size)
                for b in ti.static(range(self.block_size)):
                    xj[b] = x[jbase + b]
                acc += block_data[k] @ xj
            for a in ti.static(range(self.block_size)):
                out[base + a] = acc[a]

    def matvec_flat(self, out, x) -> None:
        """``out = A x`` on flat scalar fields of size ``ndof``; ``x`` is read-only."""
        self._block_spmv_flat(
            out,
            x,
            self._block_indptr,
            self._block_indices,
            self._block_data,
            self.n_blockrows,
        )

    @ti.kernel
    def _extract_block_diag(
        self,
        diag: ti.template(),
        block_indptr: ti.template(),
        block_indices: ti.template(),
        block_data: ti.template(),
        n_blockrows: ti.i32,
    ):
        """``diag[I]`` = diagonal block of block-row ``I`` (zero if not stored)."""
        ti.loop_config(block_dim=256)
        for I in range(n_blockrows):
            blk = ti.Matrix.zero(self.dtype, self.block_size, self.block_size)
            for k in range(block_indptr[I], block_indptr[I + 1]):
                blk = ti.select(block_indices[k] == I, block_data[k], blk)
            diag[I] = blk

    def extract_block_diagonal(self, diag=None):
        """Diagonal ``B x B`` blocks as a ``ti.Matrix.field(B, B)`` of shape ``(n_blockrows,)``.

        This is the buffer the block-Jacobi preconditioners' assemblers fill; pass
        ``diag`` to fill a caller-owned field in place. An allocated one lives in a
        tree this operator owns and dies with :meth:`release`.
        """
        if diag is None:
            owned = OwnedFields()
            diag = owned.matrix(self.block_size, self.block_size, self.dtype, self.n_blockrows)
            self._extra_owned.append(owned.finalize())
        self._extract_block_diag(
            diag,
            self._block_indptr,
            self._block_indices,
            self._block_data,
            self.n_blockrows,
        )
        return diag
