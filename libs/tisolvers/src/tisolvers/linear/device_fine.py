"""Fine operators whose values already live on the device, for the AMG per-Newton update.

A *device fine source* is an object that fills the values of a fixed-pattern fine CSR (and,
optionally, the block data of its BSR view) on the device. Hand one to
:meth:`~tisolvers.linear.SmoothedAggregationAMGPreconditioner.set_device_fine_source` and the
preconditioner skips the host CSR pull, the pattern and contract checks and the host CSR to
BSR conversion on every refresh. The source owns the pattern: the preconditioner compares it
with its cached topology once per ``pattern_revision``, not per refresh.

The source protocol (attributes and methods the preconditioner reads):

``shape``
    ``(n, n)``.
``indptr``, ``indices``
    Host int32 arrays of the sorted CSR pattern (columns ascending in each row, no
    duplicates). They must not change while ``pattern_revision`` stays the same.
``values``
    Scalar ``ti.ndarray`` of the CSR values, length ``nnz``, in the preconditioner's dtype.
``block_size``, ``block_indptr``, ``block_indices``, ``block_data``
    The BSR view of the same operator: host int32 block pattern as
    :func:`~tisolvers.linear.bsr.scalar_csr_to_bsr_arrays` builds it, and a scalar
    ``ti.ndarray`` of shape ``(n_blocks, B, B)``. ``block_data`` may be ``None``; the fine
    BSR operator is then refreshed from the host values.
``set_block_output(target)``, ``block_output`` (optional)
    The preconditioner hands over the fine ``BSR3Operator.block_storage`` (or ``None``)
    before ``refresh()``; the source packs the blocks there and sets ``block_output`` to
    the storage that holds this refresh's blocks (``None`` when they are in
    ``block_data``).
``pattern_revision``
    Any hashable value that changes whenever ``indptr``/``indices`` (or the block pattern)
    change.
``refresh()``
    Recompute ``values`` (and ``block_data``) for the current tangent. Raises on failure.
``last_timings``
    Optional dict of the source's own per-part wall times of the last ``refresh()``.
"""

import time

import numpy as np
import taichi as ti

from ._csr import NpCSR

__all__ = ["DeviceBackedCSR", "copy_ndarray_to_field"]


@ti.kernel
def _copy_flat(dst: ti.template(), src: ti.types.ndarray(ndim=1), n: ti.i32):
    for i in range(n):
        dst[i] = src[i]


def copy_ndarray_to_field(dst, src) -> None:
    """Copy a one-dimensional scalar ndarray into a scalar field of at least its length."""
    n = int(src.shape[0])
    if n > 0:
        _copy_flat(dst, src, n)


class DeviceBackedCSR(NpCSR):
    """Host CSR whose ``data`` is copied from a device ndarray only when it is read.

    ``indptr`` and ``indices`` are the source's fixed pattern. After :meth:`mark_stale` the
    next read of ``data`` copies the device values back (one ``to_numpy``); reads that need
    only the pattern or ``shape`` never copy. Assigning ``data`` stores a host array and
    clears the stale flag, so code that rewrites the values on the host still works.

    Attributes:
        n_syncs: device-to-host copies done so far.
        sync_s: total wall time of those copies, seconds.
    """

    def __init__(self, source):
        self._source = source
        self.revision = source.pattern_revision
        self.shape = (int(source.shape[0]), int(source.shape[1]))
        self.indptr = np.ascontiguousarray(source.indptr, dtype=np.int32)
        self.indices = np.ascontiguousarray(source.indices, dtype=np.int32)
        self._host = None
        self._stale = True
        self.n_syncs = 0
        self.sync_s = 0.0

    def mark_stale(self) -> None:
        """The device values changed: the next ``data`` read copies them."""
        self._stale = True

    @property
    def data(self):
        if self._stale:
            t0 = time.perf_counter()
            self._host = np.ascontiguousarray(self._source.values.to_numpy(), dtype=np.float64)
            self.sync_s += time.perf_counter() - t0
            self.n_syncs += 1
            self._stale = False
        return self._host

    @data.setter
    def data(self, value):
        self._host = np.ascontiguousarray(value, dtype=np.float64)
        self._stale = False

    def sort_indices(self) -> None:
        """No-op: the source guarantees sorted columns, and checking would cost ``O(nnz)``."""
