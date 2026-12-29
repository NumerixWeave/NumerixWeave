"""``fold_rank_order`` and ``CommReductions`` in one process: the fold rules, the serial
identity, argument checks, and the multi-rank path against a fake world."""

from __future__ import annotations

import math

import numpy as np
import pytest
from _helpers.tidist_collective_programs import FakeWorld

from tidist.reductions import CommReductions, fold_rank_order
from tidist.transport import SerialTransport


def _bits(x: float) -> bytes:
    return np.float64(x).tobytes()


def test_sum_folds_in_ascending_rank_order():
    rows = np.array([[1.0, 0.1], [1e16, 0.2], [-1e16, 0.3]])
    got = fold_rank_order(rows, "sum")
    assert got.tolist() == [(1.0 + 1e16) + -1e16, (0.1 + 0.2) + 0.3]
    # Another order gives other bits, so the order is what makes ranks agree.
    assert got.tolist() != [(1e16 + -1e16) + 1.0, (0.2 + 0.3) + 0.1]


def test_min_max_ties_keep_the_lower_rank():
    assert _bits(fold_rank_order(np.array([0.0, -0.0, 0.0]), "min")) == _bits(0.0)
    assert _bits(fold_rank_order(np.array([-0.0, 0.0]), "max")) == _bits(-0.0)
    assert fold_rank_order(np.array([[3.0], [1.0], [2.0]]), "min").tolist() == [1.0]


@pytest.mark.parametrize("op", ["min", "max", "sum"])
def test_nan_in_any_rank_propagates(op):
    rows = np.array([[1.0, 1.0], [math.nan, 2.0], [0.5, 3.0]])
    got = fold_rank_order(rows, op)
    assert math.isnan(got[0]) and not math.isnan(got[1])


def test_or_and_integer_sum():
    rows = np.array([[1, 4], [2, 4], [8, 0]], dtype=np.int64)
    assert fold_rank_order(rows, "or").tolist() == [11, 4]
    assert fold_rank_order(rows, "sum").tolist() == [11, 8]
    with pytest.raises(TypeError):
        fold_rank_order(np.zeros((2, 1)), "or")


def test_one_row_is_returned_unchanged_and_bad_input_is_rejected():
    assert fold_rank_order(np.array([[2.5, -1.0]]), "max").tolist() == [2.5, -1.0]
    with pytest.raises(ValueError, match="unknown"):
        fold_rank_order(np.zeros((2, 1)), "prod")
    with pytest.raises(ValueError, match="at least one row"):
        fold_rank_order(np.zeros((0, 1)), "sum")


def test_one_rank_is_the_identity_without_communication():
    red = CommReductions(SerialTransport())
    assert (red.rank(), red.world_size()) == (0, 1)
    assert red.sum_floats((1.0, 2)) == (1.0, 2.0)
    assert red.max_floats(()) == ()
    nan = red.min_floats((math.nan,))
    assert math.isnan(nan[0])
    assert red.or_bits(5) == 5
    field = _HostField([1.0, 2.0, 3.0])
    red.reduce_lanes(field, 2, "sum")
    assert field.writes == 0


def test_floats_go_through_one_gather_and_the_rank_order_fold():
    world = FakeWorld(1, [[[1.0], [0.0], [-1e16]], [[7.0], [0.0], [3.0]]])
    red = CommReductions(world)
    assert (red.rank(), red.world_size()) == (1, 3)
    assert red.sum_floats((1e16,)) == ((1.0 + 1e16) + -1e16,)
    assert red.max_floats((5.0,)) == (7.0,)
    assert world.gathers == 2


def test_or_bits_checks_its_argument():
    red = CommReductions(FakeWorld(0, [[[0], [6]]]))
    assert red.or_bits(np.int64(1)) == 7
    for bad, error in ((-1, ValueError), (1 << 63, ValueError), (1.0, TypeError)):
        with pytest.raises(error):
            red.or_bits(bad)


class _HostField:
    """A 1-D field stand-in with the Taichi ``to_numpy`` / ``from_numpy`` interface."""

    def __init__(self, values, dtype=np.float64):
        self.data = np.array(values, dtype=dtype)
        self.shape = self.data.shape
        self.writes = 0

    def to_numpy(self):
        return self.data.copy()

    def from_numpy(self, array):
        self.writes += 1
        self.data[...] = array


def test_reduce_lanes_reduces_the_leading_lanes_in_place():
    field = _HostField([0.1, 1.0, 9.0], dtype=np.float32)
    world = FakeWorld(0, [[[0.0, 0.0], [0.2, 2.0]]])
    CommReductions(world).reduce_lanes(field, 2, "sum")
    assert field.data.dtype == np.float32
    # folded in float64, rounded once to float32
    expected = np.float32(np.float64(np.float32(0.1)) + 0.2)
    assert field.data.tolist() == [float(expected), 3.0, 9.0]


def test_reduce_lanes_argument_checks():
    red = CommReductions(FakeWorld(0, []))
    with pytest.raises(ValueError, match="unknown"):
        red.reduce_lanes(_HostField([1.0]), 1, "prod")
    with pytest.raises(ValueError, match="lanes"):
        red.reduce_lanes(_HostField([1.0]), 2, "sum")
    with pytest.raises(ValueError, match="1-D"):
        red.reduce_lanes(_HostField([[1.0]]), 1, "sum")
    with pytest.raises(TypeError, match="integer field"):
        red.reduce_lanes(_HostField([1.0]), 1, "or")
