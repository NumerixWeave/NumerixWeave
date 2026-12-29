"""The lane allreduce in one process: argument checks, the identity values, the work-dtype
fold, the device fold against the host fold bit for bit, and the one-rank identity."""

from __future__ import annotations

import types

import numpy as np
import pytest

from tidist.reductions import CommReductions
from tidist.transport import (
    MAX_LANES,
    SerialTransport,
    TransportError,
    identity_value,
)
from tidist.transport.allreduce import (
    agree,
    check_allreduce,
    check_records,
    fold_in_work_dtype,
    fold_payloads,
    make_record,
)


@pytest.mark.parametrize(
    ("args", "error", "match"),
    [
        (("prod", "float64", 2, 4, "rank"), ValueError, "unknown reduction op"),
        (("sum", "float64", 2, 4, "fast"), ValueError, "unknown order"),
        (("sum", "int8", 2, 4, "rank"), TypeError, "dtype int8"),
        (("sum", "uint32", 2, 4, "rank"), TypeError, "dtype uint32"),
        (("or", "float32", 2, 4, "rank"), TypeError, "integer buffer"),
        (("sum", "float64", 5, 4, "rank"), ValueError, r"\[0, 4\]"),
        (("sum", "float64", -1, 4, "rank"), ValueError, r"\[0, 4\]"),
        (("sum", "float64", MAX_LANES + 1, 200, "rank"), ValueError, "at most 128"),
        (("sum", "float64", True, 4, "rank"), TypeError, "lanes must be an int"),
        (("sum", "float64", 2.0, 4, "rank"), TypeError, "lanes must be an int"),
    ],
)
def test_arguments_are_checked_before_anything_moves(args, error, match):
    with pytest.raises(error, match=match):
        check_allreduce(*args)


def test_lanes_default_to_the_whole_buffer_and_may_be_zero():
    assert check_allreduce("or", "int32", None, 7, "any") == 7
    assert check_allreduce("max", "float32", 0, 0, "rank") == 0
    assert check_allreduce("sum", np.dtype("int64"), MAX_LANES, 300, "rank") == MAX_LANES


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64"])
@pytest.mark.parametrize("op", ["sum", "min", "max", "or"])
def test_identity_value_leaves_any_contribution_unchanged(op, dtype):
    if op == "or" and dtype.startswith("float"):
        pytest.skip("or takes integer buffers only")
    values = (
        np.array([-3, 0, 5, 1 << 20], dtype=dtype)
        if op != "or"
        else np.array([0, 3, 64, 7], dtype=dtype)
    )
    rows = np.stack([values, np.full(4, identity_value(op, dtype), dtype=dtype)])
    assert fold_in_work_dtype(rows, op).tobytes() == values.tobytes()
    assert fold_in_work_dtype(rows[::-1], op).tobytes() == values.tobytes()


def test_work_dtype_fold_rounds_once_and_wraps_integers():
    rows = np.array([[1.0], [2.0**-24], [2.0**-24]], dtype=np.float32)
    # In float32 each small term would be lost against 1.0; in float64 they add up first.
    assert fold_in_work_dtype(rows, "sum")[0] == np.float32(1.0 + 2.0**-23)
    assert ((rows[0] + rows[1]) + rows[2])[0] == np.float32(1.0)
    big = np.array([[2**30], [2**30]], dtype=np.int32)
    assert fold_in_work_dtype(big, "sum").tolist() == [-(2**31)]


def _record(op="sum", dtype="float64", lanes=3, order="rank", route="host", error=""):
    return make_record(error, op, np.dtype(dtype), lanes, order, route, 0)


def test_record_mismatch_names_every_rank():
    check_records([_record()] * 3)
    with pytest.raises(TransportError, match=r"rank 1: max float64 x 3, order rank, route host"):
        check_records([_record(), _record(op="max")])
    with pytest.raises(TransportError, match=r"rank 1: sum float64 x 3, order any, route device"):
        check_records([_record(), _record(order="any", route="device")])


def test_a_refusal_on_one_rank_wins_over_a_mismatch():
    records = [_record(error="ValueError: lanes must be in [0, 2]", lanes=-1), _record(op="or")]
    with pytest.raises(TransportError, match=r"refused on some rank.*rank 0: ValueError"):
        check_records(records)


def test_records_of_invalid_arguments_are_plain_values():
    record = make_record("TypeError: x", object, None, True, ["rank"], "host", 0)
    assert all(isinstance(field, (str, int)) for field in record)
    assert record[3] == -1


def test_one_rank_is_the_identity_after_the_checks():
    t = SerialTransport()
    assert t.allreduce_route("sum") == "host"
    buf = t.allocate_buffer(4, "int64")
    buf[:] = [1, 2, 3, 4]
    t.allreduce_device(buf, "or", lanes=2)
    assert buf.tolist() == [1, 2, 3, 4]
    for bad, error in (
        (np.zeros((2, 2)), ValueError),
        (np.zeros(3, dtype=np.int8), TypeError),
        ([1.0, 2.0], TypeError),
        (np.zeros(4)[::2], TypeError),
    ):
        with pytest.raises(error):
            t.allreduce_device(bad, "sum")
    with pytest.raises(ValueError, match="timeout"):
        t.allreduce_device(buf, "sum", timeout=-1)
    t.close()
    with pytest.raises(TransportError, match="closed"):
        t.allreduce_device(buf, "sum")


def test_accepts_buffer_tells_transport_buffers_apart():
    t = SerialTransport()
    assert t.accepts_buffer(t.allocate_buffer(3, "float32"))
    assert not t.accepts_buffer([1.0])
    readonly = np.zeros(3)
    readonly.flags.writeable = False
    assert not t.accepts_buffer(readonly)


class _TwoRanks:
    """A rank-0 transport without ``allreduce_device`` whose peer sends a fixed record."""

    def __init__(self, peer_record, peer_values):
        self.peer = (peer_record, peer_values.tobytes())

    def rank(self):
        return 0

    def size(self):
        return 2

    def allgather_object(self, obj, timeout=None):
        return [obj, self.peer]


def test_comm_reductions_falls_back_to_the_host_route():
    peer = np.array([10.0, 20.0])
    red = CommReductions(_TwoRanks(_record(lanes=2), peer))
    assert red.allreduce_route("sum") == "host" and not red.allreduce_on_device()
    buf = red.lane_buffer(3, "float64")
    buf[:] = [1.0, 2.0, 3.0]
    red.allreduce_device(buf, "sum", lanes=2)
    assert buf.tolist() == [11.0, 22.0, 3.0]
    red = CommReductions(_TwoRanks(_record(op="max", lanes=2), peer))
    with pytest.raises(TransportError, match="different reductions"):
        red.allreduce_device(buf, "sum", lanes=2)
    # With two ranks a local refusal goes through the record and raises on every rank.
    with pytest.raises(TransportError, match=r"rank 0: TypeError"):
        red.allreduce_device([1.0], "sum")


def test_host_route_folds_the_gathered_rows():
    world = _TwoRanks(_record("min", "int32", 3, "any"), np.array([5, -7, 0], dtype=np.int32))
    mine = np.array([3, 4, 0], dtype=np.int32)
    payloads = agree(world, _record("min", "int32", 3, "any"), mine.tobytes(), None)
    got = fold_payloads(payloads, mine.dtype, "min")
    assert got.dtype == np.int32 and got.tolist() == [3, -7, 0]


def test_nan_sums_are_written_as_the_canonical_nan():
    inf = np.float64(np.inf)
    rows = np.array([[inf, -np.nan], [-inf, 1.0]])
    got = fold_in_work_dtype(rows, "sum")
    canonical = np.array(np.nan).tobytes()
    assert got[0].tobytes() == canonical and got[1].tobytes() == canonical
    got32 = fold_in_work_dtype(rows.astype(np.float32), "sum")
    assert got32.tobytes() == np.array([np.nan, np.nan], dtype=np.float32).tobytes()


_SUBNORMAL_PROBE = """
import json, sys
import numpy as np
from tidist.transport.allreduce import fold_in_work_dtype

cases = {
    "f64 subnormal inputs": np.array([[5e-324, 1e-310], [5e-324, 1e-310]]),
    "f32 subnormal inputs": np.array([[1e-45, 1e-40], [1e-45, 1e-40]], dtype=np.float32),
    # Normal inputs and a normal result; the first partial sum is the subnormal 2^-1072.
    "f64 subnormal partial sum": np.array(
        [[2.0**-1020], [-(2.0**-1020 - 2.0**-1072)], [2.0**-1022]]
    ),
    "f64 normal": np.array([[1.5, -2.0, 1e300], [0.25, 3.0, 1e300]]),
    "f32 normal": np.array([[1.5, -2.0], [0.25, 3.0]], dtype=np.float32),
}
before = {k: fold_in_work_dtype(v, "sum").tobytes().hex() for k, v in cases.items()}
import taichi as ti

ti.init(arch=ti.cpu, log_level=ti.ERROR)
after = {k: fold_in_work_dtype(v, "sum").tobytes().hex() for k, v in cases.items()}
print(json.dumps({k: before[k] == after[k] for k in cases}))
"""


def test_the_reference_fold_flushes_subnormals_after_ti_init_on_arm64():
    """The exception of the contract, constructed: on an arm64 CPU ``ti.init`` sets
    flush-to-zero for the thread, so the host fold of a lane with a subnormal input or
    partial sum changes in that process; lanes without one keep their bits."""
    import json
    import os
    import platform
    import subprocess
    import sys

    if platform.machine() not in ("arm64", "aarch64"):
        pytest.skip(f"the flush happens on arm64 CPUs; this is {platform.machine()}")
    pytest.importorskip("taichi")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    out = (
        subprocess.run(
            [sys.executable, "-c", _SUBNORMAL_PROBE],
            capture_output=True,
            text=True,
            env=env,
            check=True,
            timeout=300,
        )
        .stdout.strip()
        .splitlines()[-1]
    )
    same = json.loads(out)
    assert same == {
        "f64 subnormal inputs": False,
        "f32 subnormal inputs": False,
        "f64 subnormal partial sum": False,
        "f64 normal": True,
        "f32 normal": True,
    }


torch = pytest.importorskip("torch")


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64"])
@pytest.mark.parametrize("op", ["sum", "min", "max", "or"])
def test_device_fold_equals_the_host_fold_bit_for_bit(op, dtype):
    from tidist.transport.nccl import fold_rows

    if op == "or" and dtype.startswith("float"):
        pytest.skip("or takes integer buffers only")
    rng = np.random.default_rng(7)
    ranks, lanes = 5, MAX_LANES
    if dtype.startswith("float"):
        rows = rng.standard_normal((ranks, lanes)) * 10.0 ** rng.integers(-12, 12, (ranks, lanes))
        rows[1, :4] = [np.nan, 0.0, -0.0, np.inf]
        rows[3, :4] = [1.0, -0.0, 0.0, -np.inf]
        rows[2, 4] = -np.nan  # a NaN with the sign bit set
    else:
        info = np.iinfo(dtype)
        rows = rng.integers(info.min, info.max, (ranks, lanes), dtype=dtype, endpoint=True)
        if op == "or":
            rows = np.abs(rows // 2)
    rows = rows.astype(dtype)
    if dtype.startswith("float"):
        # The contract's equality: lanes with no subnormal input, partial sum or result.
        tiny = np.finfo(dtype).tiny
        with np.errstate(invalid="ignore"):  # inf + -inf in the planted lanes
            partial = np.cumsum(rows.astype(np.float64), axis=0)
        for values in (rows, partial):
            finite = values[np.isfinite(values)]
            assert not np.any((finite != 0) & (np.abs(finite) < tiny))
    got = fold_rows(torch, torch.from_numpy(rows), op).numpy()
    assert got.dtype == rows.dtype
    assert got.tobytes() == fold_in_work_dtype(rows, op).tobytes()


def _ti(version, stream=None):
    nw = types.SimpleNamespace(CAPABILITIES_VERSION=version, supports=lambda *a, **k: True)
    if stream is not None:
        nw.cuda_stream = lambda: stream
    return types.SimpleNamespace(nw=nw, cuda="cuda")


@pytest.mark.parametrize(
    ("ti", "refused"),
    [
        (None, ""),
        (types.SimpleNamespace(cuda="cuda"), ""),  # stock Taichi: assumed legacy default
        (_ti(7, 0x55), ""),  # cannot report its stream: assumed legacy default
        (_ti(8, 0), ""),  # reports the legacy default stream
        (_ti(8, 0x55), "CUDA stream 0x55"),
        (_ti(8), "kernel stream is unknown"),  # version 8 without the entry
    ],
)
def test_stream_fence_refuses_an_engine_launching_on_another_stream(ti, refused):
    from tidist.transport.nccl import engine_stream_problem

    problem = engine_stream_problem(ti)
    assert (refused in problem) if refused else problem == ""


def _cuda_transport(fence="stream", current="default", ti=None):
    from tidist.transport import TorchTensorTransport

    t = object.__new__(TorchTensorTransport)
    t._rank, t._is_cuda, t._fence, t._device = 1, True, fence, "cuda:0"
    t._device_broken = ""
    t._torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            current_stream=lambda device=None: current,
            default_stream=lambda device=None: "default",
        )
    )
    return t


def test_device_problem_covers_side_streams_engine_streams_and_earlier_failures(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "taichi", _ti(8, 0x55))
    assert _cuda_transport(fence="sync")._device_problem() == ""
    assert "default CUDA stream" in _cuda_transport(current="side")._device_problem()
    assert "CUDA stream 0x55" in _cuda_transport()._device_problem()
    monkeypatch.setitem(sys.modules, "taichi", _ti(8, 0))
    assert _cuda_transport()._device_problem() == ""
    broken = _cuda_transport(fence="sync")
    broken._device_broken = "an earlier allreduce failed (TransportTimeout: late)"
    assert "earlier allreduce failed" in broken._device_problem()
    with pytest.raises(TransportError, match="no device work after an earlier allreduce"):
        broken._fence_before_post()


@pytest.mark.parametrize(("fence", "refused"), [("stream", True), ("sync", False)])
def test_the_start_up_refuses_an_engine_on_another_stream_under_the_stream_fence(
    monkeypatch, fence, refused
):
    import sys

    from tidist.transport import nccl

    monkeypatch.setitem(sys.modules, "taichi", _ti(8, 0x55))
    monkeypatch.setattr(nccl, "_taichi_problems", lambda: [])
    t = _cuda_transport(fence=fence)
    t._dist = types.SimpleNamespace(is_nccl_available=lambda: True)
    t._torch.cuda.is_available = lambda: True
    t._torch.cuda.set_device = lambda device: None
    problems = t._prerequisites()
    assert len(problems) == int(refused)
    assert not refused or "CUDA stream 0x55" in problems[0]


def test_ranks_that_share_a_gpu_are_named():
    from tidist.transport.nccl import _shared_gpus

    a, b = ("node1", "GPU-aa"), ("node1", "GPU-bb")
    assert _shared_gpus([a, b, ("node2", "GPU-aa")]) == []
    assert _shared_gpus([None, None]) == []  # CPU tensors, or a GPU without a known UUID
    [clash] = _shared_gpus([a, b, a])
    assert "ranks 0 and 2 share GPU GPU-aa on node1" in clash


class _Field:
    """A 1-D field stand-in with ``to_numpy``/``from_numpy`` that keeps raw bytes."""

    def __init__(self, values):
        self.values = np.array(values)
        self.shape = self.values.shape

    def to_numpy(self):
        return self.values.copy()

    def from_numpy(self, values):
        self.values = np.array(values)


def test_host_reduce_lanes_writes_the_same_nan_bytes_as_allreduce_device():
    from _helpers.tidist_collective_programs import FakeWorld

    payload_nan = np.array([0x7FF8000000000123], dtype=np.int64).view(np.float64)
    mine = np.array([payload_nan[0], 1.0])
    peer = np.array([0.0, 2.0])
    field = _Field(mine)
    CommReductions(FakeWorld(0, [[mine, peer]])).reduce_lanes(field, 2, "sum")
    buf = mine.copy()
    red = CommReductions(_TwoRanks(_record(lanes=2), peer))
    red.allreduce_device(buf, "sum", lanes=2)
    assert field.values.tobytes() == buf.tobytes()
    assert field.values[:1].tobytes() == np.array([np.nan]).tobytes()
    assert field.values[0:1].view(np.int64)[0] != 0x7FF8000000000123


def test_the_host_fallback_sends_a_local_refusal_through_the_record():
    peer = np.array([10.0, 20.0])
    red = CommReductions(_TwoRanks(_record(lanes=2), peer))
    short = np.zeros(1)
    with pytest.raises(TransportError, match=r"refused on some rank.*rank 0: ValueError") as info:
        red.allreduce_device(short, "sum", lanes=2)
    assert isinstance(info.value.__cause__, ValueError)
    with pytest.raises(TransportError, match=r"rank 0: TypeError"):
        red.allreduce_device([1.0, 2.0], "sum", lanes=2)
    # A refusal on the peer reaches this rank too.
    red = CommReductions(_TwoRanks(_record(lanes=2, error="ValueError: lanes"), peer))
    with pytest.raises(TransportError, match=r"rank 1: ValueError: lanes"):
        red.allreduce_device(np.zeros(2), "sum", lanes=2)


def test_a_failing_sync_fence_after_the_fold_closes_the_device_route():
    from tidist.transport import TorchTensorTransport

    class _Done:
        def is_completed(self):
            return True

        def wait(self):
            return True

    calls = []

    def synchronize(device=None):
        calls.append(device)
        if len(calls) == 2:  # the fence after the collective
            raise RuntimeError("CUDA error: an illegal memory access was encountered")

    t = object.__new__(TorchTensorTransport)
    t._rank, t._size, t._is_cuda, t._fence, t._device = 0, 2, True, "sync", "cuda:0"
    t._timeout, t._p2p, t._device_broken = 5.0, None, ""
    t._reduce_ops = {"sum": "SUM"}
    t._dist = types.SimpleNamespace(all_reduce=lambda *a, **k: _Done())
    t._torch = types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=synchronize))
    with pytest.raises(TransportError, match="illegal memory access"):
        t._allreduce(np.zeros(4), np.dtype(np.float64), 2, "sum", "any", None)
    assert "illegal memory access" in t._device_broken
    with pytest.raises(TransportError, match="no device work after"):
        t._fence_before_post()
