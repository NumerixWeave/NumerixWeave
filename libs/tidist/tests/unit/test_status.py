"""``StatusLayout``, ``StepStatus`` and the abort hook in one process: record layout, the
fold of gathered records, the one-rank path, and ``install_abort_handler``."""

from __future__ import annotations

import io
import math
import sys

import pytest
from _helpers.tidist_collective_programs import Aborted, FakeWorld

import tidist
from tidist.status import (
    MAX_FAILURE_KINDS,
    StatusLayout,
    StatusService,
    StepStatus,
    install_abort_handler,
)
from tidist.transport import SerialTransport

KINDS = {"non_finite": FloatingPointError, "inversion": RuntimeError}


def test_record_layout_is_packed_and_fixed_size():
    layout = StatusLayout.build(KINDS, {"dt": "min", "k2": "max"}, message_bytes=16)
    dtype = layout.record_dtype()
    assert dtype.names == ("failures", "first_kind", "length", "scalars", "message")
    assert dtype.itemsize == 8 + 4 + 4 + 2 * 8 + 16
    assert StatusLayout.build().record_dtype().itemsize == 16 + 512
    status = StepStatus(SerialTransport(), failures=KINDS, scalars={"dt": "min"}, message_bytes=8)
    status.fail("abécdefgh", kind="inversion")  # cut at 8 bytes, not inside the 'é'
    record = status.encode().view(status.layout.record_dtype())[0]
    assert (int(record["failures"]), int(record["first_kind"]), int(record["length"])) == (2, 1, 8)
    assert bytes(record["message"]).decode() == "abécdef"
    assert record["scalars"].tolist() == [math.inf]  # nothing contributed: min's identity


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"failures": {}}, ValueError),
        ({"failures": {f"k{i}": RuntimeError for i in range(MAX_FAILURE_KINDS + 1)}}, ValueError),
        ({"failures": {"x": int}}, TypeError),
        ({"scalars": {"dt": "mean"}}, ValueError),
        ({"failures": {"dt": RuntimeError}, "scalars": {"dt": "min"}}, ValueError),
        ({"message_bytes": 0}, ValueError),
    ],
)
def test_invalid_layouts_are_rejected(kwargs, error):
    with pytest.raises(error):
        StatusLayout.build(**kwargs)


def test_one_rank_check_returns_scalars_and_resets():
    status = StepStatus(SerialTransport(), scalars={"dt": "min", "work": "sum", "k2": "max"})
    status.contribute("dt", 0.3)
    status.contribute("dt", 0.2)
    status.contribute("work", 1.5)
    assert status.check() == {"dt": 0.2, "work": 1.5, "k2": -math.inf}
    assert status.check()["dt"] == math.inf
    with pytest.raises(KeyError):
        status.contribute("nope", 1.0)


def test_one_rank_failure_raises_the_declared_type_from_the_cause():
    status = StepStatus(SerialTransport(), failures=KINDS)
    cause = FloatingPointError("NaN in phi")
    status.fail(cause)
    assert status.failed
    with pytest.raises(FloatingPointError, match=r"^rank 0: NaN in phi$") as info:
        status.check()
    assert info.value.__cause__ is cause and info.value.failing_ranks == (0,)
    assert not status.failed
    with pytest.raises(KeyError):
        status.fail("x", kind="unknown")


def _record(layout_kwargs, *, fail=None, kind=None, **scalars):
    """The encoded record of another rank."""
    other = StepStatus(SerialTransport(), **layout_kwargs)
    if fail is not None:
        other.fail(fail, kind=kind)
    for name, value in scalars.items():
        other.contribute(name, value)
    return other.encode()


def test_lowest_failing_rank_decides_the_exception():
    kw = {"failures": KINDS, "scalars": {"dt": "min"}}
    rows = [
        _record(kw, dt=1.0),
        None,  # this rank (1), which does not fail
        _record(kw, fail="inverted element 7", kind="inversion", dt=0.5),
        _record(kw, fail="NaN in phi", kind="non_finite"),
    ]
    world = FakeWorld(1, [rows])
    status = StepStatus(world, **kw)
    status.contribute("dt", 2.0)
    with pytest.raises(RuntimeError) as info:
        status.check()
    assert str(info.value) == "rank 2: inverted element 7 (also failed: rank 3)"
    assert info.value.failing_ranks == (2, 3)
    assert info.value.__cause__ is None


def test_clean_records_fold_scalars_in_rank_order():
    kw = {"scalars": {"dt": "min", "work": "sum", "k2": "max"}}
    rows = [None, _record(kw, dt=0.25, work=0.2, k2=math.nan), _record(kw, work=0.3)]
    status = StepStatus(FakeWorld(0, [rows]), **kw)
    status.contribute("dt", 0.5)
    status.contribute("work", 0.1)
    got = status.check()
    assert got["dt"] == 0.25 and got["work"] == (0.1 + 0.2) + 0.3 and math.isnan(got["k2"])


def test_context_status_service_makes_records_on_its_transport():
    ctx = tidist.serial_context()
    assert isinstance(ctx.status, StatusService)
    status = ctx.status.step_status(scalars={"dt": "min"})
    status.contribute("dt", 1.0)
    assert status.check() == {"dt": 1.0}
    assert ctx.reductions.world_size() == 1


def test_abort_hook_logs_the_traceback_and_aborts():
    world = FakeWorld(1, [[0, 0, 0]])
    log = io.StringIO()
    previous = sys.excepthook
    uninstall = install_abort_handler(world, errorcode=3, stream=log)
    try:
        assert sys.excepthook is not previous
        try:
            raise ValueError("boom")
        except ValueError:
            with pytest.raises(Aborted):
                sys.excepthook(*sys.exc_info())
    finally:
        uninstall()
    assert sys.excepthook is previous
    assert world.aborted_with == 3
    text = log.getvalue()
    assert "uncaught exception on rank 1 of 3; aborting the job" in text
    assert "ValueError: boom" in text


def test_abort_hook_is_not_installed_on_one_rank():
    previous = sys.excepthook
    uninstall = install_abort_handler(SerialTransport())
    assert sys.excepthook is previous
    uninstall()
    assert sys.excepthook is previous
