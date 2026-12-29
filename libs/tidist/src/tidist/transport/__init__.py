"""Transports: typed point-to-point buffer exchange and small collectives between ranks.

The contract every implementation follows is documented in :mod:`tidist.transport.base`; the
tag layout in :mod:`tidist.transport.tags`.

=========== =====================================================================
Name        Implementation
=========== =====================================================================
serial      :class:`SerialTransport`, R = 1 (local copies only)
loopback    :class:`LoopbackTransport`, multiprocessing pipes on one machine (tests)
host        :class:`GlooTransport` or :class:`MpiTransport`, NumPy buffers
nccl        :class:`NcclTransport`, Torch CUDA buffers over NCCL (device-resident)
nccl_native Direct NCCL over Taichi CUDA buffers with MPI control
cuda_mpi    reserved, refuses selection
=========== =====================================================================

Every transport also reduces lanes of its own buffers in place
(:meth:`BaseTransport.allreduce_device`, :mod:`tidist.transport.allreduce`).

:class:`TorchTensorTransport` with ``device="cpu"`` runs the ``nccl`` code path with CPU
tensors over gloo (name ``torch_gloo``), for tests without a GPU.
"""

from .allreduce import (
    ALLREDUCE_DTYPES,
    ALLREDUCE_OPS,
    ALLREDUCE_ORDERS,
    MAX_LANES,
    identity_value,
)
from .base import (
    DEFAULT_TIMEOUT_S,
    SUPPORTED_DTYPES,
    TIMEOUT_ENV,
    BaseTransport,
    Message,
    PendingExchange,
    Transport,
    TransportError,
    TransportTimeout,
    TransportUnavailable,
    default_timeout,
    segment_messages,
)
from .cuda_mpi import CudaMpiTransport
from .host import GlooTransport, MpiTransport, create_host_transport, launched_under_mpi
from .loopback import LoopbackTransport, loopback_pipes
from .native_nccl import NativeNcclTransport
from .nccl import FENCE_ENV, FENCES, NcclTransport, TorchTensorTransport, fence_from_environment
from .serial import SerialTransport
from .tags import (
    MAX_CHANNEL,
    MAX_SCHEDULE_ID,
    MAX_TAG,
    PHASE_ASSEMBLE,
    PHASE_REFRESH,
    TagKey,
    check_tag,
    message_tag,
    split_tag,
)

__all__ = [
    "ALLREDUCE_DTYPES",
    "ALLREDUCE_OPS",
    "ALLREDUCE_ORDERS",
    "DEFAULT_TIMEOUT_S",
    "FENCES",
    "FENCE_ENV",
    "MAX_CHANNEL",
    "MAX_LANES",
    "MAX_SCHEDULE_ID",
    "MAX_TAG",
    "PHASE_ASSEMBLE",
    "PHASE_REFRESH",
    "SUPPORTED_DTYPES",
    "TIMEOUT_ENV",
    "BaseTransport",
    "CudaMpiTransport",
    "GlooTransport",
    "LoopbackTransport",
    "Message",
    "MpiTransport",
    "NativeNcclTransport",
    "NcclTransport",
    "PendingExchange",
    "SerialTransport",
    "TagKey",
    "TorchTensorTransport",
    "Transport",
    "TransportError",
    "TransportTimeout",
    "TransportUnavailable",
    "check_tag",
    "create_host_transport",
    "default_timeout",
    "fence_from_environment",
    "identity_value",
    "launched_under_mpi",
    "loopback_pipes",
    "message_tag",
    "segment_messages",
    "split_tag",
]
