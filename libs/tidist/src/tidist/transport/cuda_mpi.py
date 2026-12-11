"""Reserved slot for the CUDA-aware MPI transport.

The ``cuda_mpi`` transport would hand Torch CUDA buffers to a CUDA-aware mpi4py: a
``ti.sync()`` before posting (mpi4py imports device buffers with ``stream=-1`` and cannot see
pending Taichi writes), ``Waitall`` before unpacking, and a collective check of CUDA support
at startup, since an MPI without it can abort on a device pointer.

Selecting ``cuda_mpi`` raises :class:`TransportUnavailable` before any device buffer is
posted. The device-resident exchange is NCCL through torch.distributed
(:mod:`tidist.transport.nccl`). This one is not implemented; it would also need an MPI
built with CUDA support and a working MPI launcher on the machine.
"""

from __future__ import annotations

from typing import NoReturn

from .base import TransportUnavailable

REFUSAL = (
    "the 'cuda_mpi' transport (CUDA-aware MPI on Torch CUDA buffers) is reserved and not "
    "implemented in this version of tidist; use transport='nccl' or 'host'"
)


class CudaMpiTransport:
    """Placeholder that refuses construction."""

    def __init__(self, *args: object, **kwargs: object) -> NoReturn:
        raise TransportUnavailable(REFUSAL)
