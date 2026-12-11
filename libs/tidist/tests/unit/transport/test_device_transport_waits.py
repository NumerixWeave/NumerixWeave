"""The CUDA branches of the device transport's wait and fences, with stand-in work handles.

The real ``nccl`` path needs two GPUs (``test_nccl_transport_gpu.py``); these tests pin the
host-side logic around it: ``stream`` orders through ``work.wait()`` without polling or
synchronising and refuses to wait inside a side stream, ``sync`` polls the transfers until
the deadline and raises ``TransportTimeout``, a failed work handle becomes
``TransportError``, and closing a CUDA transport drains the device before its groups go.
"""

from __future__ import annotations

import types

import pytest

from tidist.transport import TorchTensorTransport, TransportError, TransportTimeout
from tidist.transport.nccl import _Posted


class _Work:
    def __init__(self, polls_until_done: int | None = 0, fails: bool = False) -> None:
        self.polls = 0
        self.waits = 0
        self._until = polls_until_done
        self._fails = fails

    def is_completed(self) -> bool:
        self.polls += 1
        return self._until is not None and self.polls > self._until

    def wait(self) -> bool:
        self.waits += 1
        if self._fails:
            raise RuntimeError("NCCL communicator was aborted")
        return True


def _cuda_transport(fence: str, current_stream: str = "default") -> TorchTensorTransport:
    transport = object.__new__(TorchTensorTransport)
    transport._rank = 0
    transport._is_cuda = True
    transport._fence = fence
    synced = []
    transport._device = "cuda:0"
    transport._torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            synchronize=lambda device=None: synced.append(device),
            current_stream=lambda device=None: current_stream,
            default_stream=lambda device=None: "default",
        )
    )
    transport.synced = synced
    return transport


def test_stream_fence_orders_through_work_wait_without_polling_or_syncing():
    transport = _cuda_transport("stream")
    works = [_Work(polls_until_done=None), _Work(polls_until_done=None)]
    transport._wait_remote(_Posted([], works), timeout=0.01)
    assert [w.waits for w in works] == [1, 1]
    assert [w.polls for w in works] == [0, 0]
    assert transport._fence_before_unpack() == 0.0
    assert transport.synced == []


def test_sync_fence_polls_until_done_then_synchronises_before_unpacking():
    transport = _cuda_transport("sync")
    works = [_Work(polls_until_done=3), _Work(polls_until_done=0)]
    transport._wait_remote(_Posted([], works), timeout=5.0)
    assert works[0].polls == 4 and works[1].polls == 1
    assert [w.waits for w in works] == [1, 1]
    assert transport._fence_before_unpack() >= 0.0
    assert transport.synced == ["cuda:0"]


def test_sync_fence_times_out_on_a_transfer_that_never_completes():
    transport = _cuda_transport("sync")
    with pytest.raises(TransportTimeout, match="timed out on an exchange"):
        transport._wait_remote(_Posted([], [_Work(polls_until_done=None)]), timeout=0.05)


@pytest.mark.parametrize("fence", ["stream", "sync"])
def test_a_failed_transfer_is_a_transport_error(fence):
    transport = _cuda_transport(fence)
    with pytest.raises(TransportError, match="exchange failed: NCCL communicator was aborted"):
        transport._wait_remote(_Posted([], [_Work(fails=True)]), timeout=1.0)


def test_stream_fence_refuses_to_wait_inside_a_side_stream():
    transport = _cuda_transport("stream", current_stream="side")
    works = [_Work(polls_until_done=None)]
    with pytest.raises(TransportError, match="default CUDA stream"):
        transport._wait_remote(_Posted([], works), timeout=1.0)
    assert works[0].waits == 0  # the current stream was not ordered after the transfer


def test_sync_fence_waits_inside_a_side_stream():
    transport = _cuda_transport("sync", current_stream="side")
    works = [_Work(polls_until_done=0)]
    transport._wait_remote(_Posted([], works), timeout=1.0)
    assert works[0].waits == 1


@pytest.mark.parametrize(
    ("is_cuda", "has_group", "drained"),
    [
        (True, True, ["cuda:0"]),
        (True, False, []),
        (False, True, []),
    ],
)
def test_close_drains_the_device_before_destroying_the_nccl_group(
    monkeypatch, is_cuda, has_group, drained
):
    from tidist.transport.torchdist import TorchDistributedTransport

    transport = _cuda_transport("stream")
    transport._is_cuda = is_cuda
    transport._p2p = object() if has_group else None
    order = []
    transport._torch.cuda.synchronize = lambda device=None: order.append(("sync", device))
    monkeypatch.setattr(
        TorchDistributedTransport, "_close", lambda self: order.append(("destroy", None))
    )
    transport._close()
    assert order == [*(("sync", d) for d in drained), ("destroy", None)]
