"""``tidist.init`` and ``serial_context``: transport selection, refusals and the context fields."""

from __future__ import annotations

import pytest

import tidist
from tidist import DistributedContext
from tidist.transport import SerialTransport, Transport, TransportError, TransportUnavailable


def test_serial_context_is_the_one_rank_identity():
    with tidist.serial_context() as ctx:
        assert isinstance(ctx, DistributedContext)
        assert (ctx.rank, ctx.size, ctx.local_rank, ctx.transport_name) == (0, 1, 0, "serial")
        assert ctx.is_serial
        assert isinstance(ctx.transport, Transport)
        assert ctx.transport.allgather_object("x") == ["x"]


def test_context_carries_the_service_attachment_fields():
    ctx = tidist.serial_context()
    for name in ("reductions", "status", "schedules"):
        assert hasattr(ctx, name)


@pytest.mark.parametrize("name", ["auto", "serial", "AUTO"])
def test_one_rank_environment_selects_serial(name):
    ctx = tidist.init(name, environ={})
    assert ctx.transport_name == "serial" and ctx.size == 1


def test_reserved_cuda_mpi_transport_refuses_selection():
    with pytest.raises(TransportUnavailable, match="not implemented"):
        tidist.init("cuda_mpi", environ={"RANK": "0", "WORLD_SIZE": "2"})


def test_nccl_without_a_rendezvous_is_unavailable_before_touching_a_device():
    # Without torch the transport names the extra; with it, the missing rendezvous.
    with pytest.raises(TransportUnavailable, match=r"nw-tidist\[torch\]|MASTER_ADDR"):
        tidist.init("nccl", environ={"RANK": "0", "WORLD_SIZE": "2"})


@pytest.mark.parametrize(
    ("value", "name"), [("serial", "serial"), ("auto", "serial"), ("", "serial")]
)
def test_auto_follows_the_transport_environment_variable(value, name):
    ctx = tidist.init("auto", environ={"NW_TIDIST_TRANSPORT": value})
    assert ctx.transport_name == name


def test_transport_environment_variable_selects_nccl_for_auto():
    environ = {"NW_TIDIST_TRANSPORT": "nccl", "RANK": "0", "WORLD_SIZE": "2"}
    with pytest.raises(TransportUnavailable, match=r"nw-tidist\[torch\]|MASTER_ADDR"):
        tidist.init("auto", environ=environ)


def test_native_nccl_requires_explicit_transport_selection(monkeypatch):
    def assert_native(**kwargs):
        assert kwargs["rank"] == 0 and kwargs["size"] == 1
        raise TransportUnavailable("native constructor reached")

    monkeypatch.setattr("tidist.context.NativeNcclTransport", assert_native)
    assert tidist.init("auto", environ={}).transport_name == "serial"
    with pytest.raises(TransportUnavailable, match="native constructor reached"):
        tidist.init("auto", environ={"NW_TIDIST_TRANSPORT": "nccl_native"})


@pytest.mark.parametrize("value", ["loopback", "cuda_mpi", "ucx"])
def test_transport_environment_variable_rejects_other_names(value):
    with pytest.raises(ValueError, match="NW_TIDIST_TRANSPORT"):
        tidist.init("auto", environ={"NW_TIDIST_TRANSPORT": value})


def test_an_explicit_name_ignores_the_transport_environment_variable():
    ctx = tidist.init("serial", environ={"NW_TIDIST_TRANSPORT": "nccl"})
    assert ctx.transport_name == "serial"


def test_loopback_is_refused_outside_the_harness():
    with pytest.raises(TransportUnavailable, match="run_ranks"):
        tidist.init("loopback", environ={})


def test_serial_refuses_a_multi_rank_launch():
    with pytest.raises(TransportError, match="one rank"):
        tidist.init("serial", environ={"RANK": "0", "WORLD_SIZE": "2"})


def test_unknown_names_and_types_are_rejected():
    with pytest.raises(ValueError, match="unknown transport"):
        tidist.init("ucx", environ={})
    with pytest.raises(TypeError):
        tidist.init(42)  # type: ignore[arg-type]


def test_a_built_transport_is_wrapped():
    transport = SerialTransport(timeout=5)
    ctx = tidist.init(transport, environ={})
    assert ctx.transport is transport and ctx.transport.default_timeout() == 5


class _TwoRankNccl(SerialTransport):
    """The first of two ranks on ``nccl_native``, as far as a context looks at its transport."""

    _NAME = "nccl_native"

    def __init__(self, route: str) -> None:
        super().__init__()
        self._route = route

    def size(self) -> int:
        return 2

    def allreduce_route(self, op: str, order: str = "rank") -> str:
        return self._route


@pytest.mark.parametrize("route", ["device", "host"])
def test_a_gpu_transport_that_sums_over_the_host_says_so_once(route, caplog):
    with caplog.at_level("WARNING", logger="tidist"):
        ctx = tidist.init(_TwoRankNccl(route), environ={})
    assert ctx.reduction_route == route
    assert ctx.reductions.reduces_on_device() is (route == "device")
    messages = [r.getMessage() for r in caplog.records if r.name == "tidist"]
    assert len(messages) == (0 if route == "device" else 1)
    assert all("nccl_native" in m and "through the host" in m for m in messages)


def test_one_rank_reduces_nothing_on_a_device():
    ctx = tidist.serial_context()
    assert ctx.reduction_route == "host" and not ctx.reductions.reduces_on_device()


def test_timeout_reaches_the_transport():
    assert tidist.init("serial", timeout=7, environ={}).transport.default_timeout() == 7
