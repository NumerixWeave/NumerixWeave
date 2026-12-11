"""The one-rank transport: local copies, matching rules, buffer validation and timeouts."""

from __future__ import annotations

import numpy as np
import pytest

from tidist.transport import (
    DEFAULT_TIMEOUT_S,
    SUPPORTED_DTYPES,
    Message,
    SerialTransport,
    Transport,
    TransportError,
    default_timeout,
)


@pytest.fixture
def serial():
    with SerialTransport() as t:
        yield t


def test_serial_transport_satisfies_the_protocol(serial):
    assert isinstance(serial, Transport)
    assert (serial.name(), serial.rank(), serial.size()) == ("serial", 0, 1)


@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES, ids=str)
def test_self_message_is_copied_at_wait(serial, dtype):
    out = (np.arange(6) % 100).astype(dtype).reshape(2, 3)
    inn = np.zeros(6, dtype=dtype)
    pending = serial.post([Message(0, 4, out)], [Message(0, 4, inn)])
    assert not inn.any()  # nothing lands before wait
    serial.wait(pending)
    assert np.array_equal(inn, out.reshape(-1))
    assert pending.waited


def test_same_tag_messages_match_in_post_order_and_tags_are_independent(serial):
    sends = [
        Message(0, 2, np.array([1.0])),
        Message(0, 1, np.array([9.0])),
        Message(0, 2, np.array([2.0])),
    ]
    recvs = [Message(0, 2, np.zeros(1)), Message(0, 2, np.zeros(1)), Message(0, 1, np.zeros(1))]
    serial.exchange(sends, recvs)
    assert [float(m.buffer[0]) for m in recvs] == [1.0, 2.0, 9.0]


def test_zero_length_self_message(serial):
    serial.exchange([Message(0, 0, np.zeros(0, np.int8))], [Message(0, 0, np.zeros(0, np.int8))])


def test_unmatched_self_messages_are_refused_at_post(serial):
    with pytest.raises(TransportError, match="no matching receive"):
        serial.post([Message(0, 1, np.zeros(1))], [])
    with pytest.raises(TransportError, match="no matching send"):
        serial.post([], [Message(0, 1, np.zeros(1))])


def test_count_or_dtype_mismatch_is_refused(serial):
    with pytest.raises(TransportError, match="receive buffer holds"):
        serial.post([Message(0, 1, np.zeros(3))], [Message(0, 1, np.zeros(4))])
    with pytest.raises(TransportError, match="receive buffer holds"):
        serial.post([Message(0, 1, np.zeros(3))], [Message(0, 1, np.zeros(3, np.float32))])


@pytest.mark.parametrize(
    ("message", "error"),
    [
        (Message(1, 0, np.zeros(1)), ValueError),  # no rank 1
        (Message(0, 40000, np.zeros(1)), ValueError),  # tag above MAX_TAG
        (Message(0, 0, [0.0]), TypeError),  # not an ndarray
        (Message(0, 0, np.zeros(2, np.complex128)), TypeError),  # unsupported dtype
        (Message(0, 0, np.zeros((4, 4))[:, 1]), TypeError),  # not contiguous
    ],
)
def test_invalid_messages_are_rejected(serial, message, error):
    with pytest.raises(error):
        serial.post([message], [])


def test_receive_buffers_must_be_writeable(serial):
    frozen = np.zeros(2)
    frozen.flags.writeable = False
    with pytest.raises(TypeError, match="writeable"):
        serial.post([Message(0, 0, np.zeros(2))], [Message(0, 0, frozen)])
    serial.exchange([Message(0, 0, frozen)], [Message(0, 0, np.zeros(2))])  # sends may be read-only


def test_an_exchange_is_waited_exactly_once(serial):
    pending = serial.post([], [])
    serial.wait(pending)
    with pytest.raises(TransportError, match="already been waited"):
        serial.wait(pending)
    with SerialTransport() as other, pytest.raises(TransportError, match="not posted on this"):
        other.wait(serial.post([], []))


def test_collectives_return_the_own_contribution(serial):
    assert serial.allgather_object({"a": 1}) == [{"a": 1}]
    rows = serial.allgather_array(np.array([1.5, 2.5]))
    assert rows.shape == (1, 2) and rows.dtype == np.float64
    serial.barrier()
    with pytest.raises(TypeError):
        serial.allgather_array(np.zeros(1, np.complex64))


def test_a_closed_transport_refuses_work():
    t = SerialTransport()
    t.close()
    t.close()
    with pytest.raises(TransportError, match="closed"):
        t.post([], [])
    with pytest.raises(TransportError, match="closed"):
        t.allgather_object(1)


def test_timeouts_come_from_the_argument_or_the_environment(monkeypatch):
    monkeypatch.delenv("NW_TIDIST_TIMEOUT", raising=False)
    assert default_timeout() == DEFAULT_TIMEOUT_S == 600.0
    assert default_timeout({"NW_TIDIST_TIMEOUT": "12.5"}) == 12.5
    for bad in ("0", "-1", "soon", "nan", "inf"):
        with pytest.raises(ValueError):
            default_timeout({"NW_TIDIST_TIMEOUT": bad})
    monkeypatch.setenv("NW_TIDIST_TIMEOUT", "30")
    assert SerialTransport().default_timeout() == 30.0
    assert SerialTransport(timeout=2).default_timeout() == 2.0
    with pytest.raises(ValueError):
        SerialTransport(timeout=0)
    t = SerialTransport()
    with pytest.raises(ValueError):
        t.wait(t.post([], []), timeout=-1)
