"""Redistribution between x slabs and y slabs on loopback ranks.

The oracle is the global index: every element's value names its global position, so a wrong
count, offset, axis order or direction changes the result. Data are moved and not computed, so
every comparison is exact.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import tidist_redistribution_programs as prog
from _helpers.hosted_ci import skip_on_hosted_macos

from tidist.testing import RankFailure, RankTimeout, run_ranks

RUN = {"timeout": 120, "transport_timeout": 60}
HOST = {**RUN, "init_taichi": False}


@pytest.mark.parametrize(
    ("ranks", "grid"),
    [
        (1, (4, 3, 5)),
        (2, (7, 5, 4)),
        (3, (7, 5, 4)),
        (3, (3, 4, 2)),  # one x plane per rank
        (5, (3, 5, 4)),  # two ranks without x planes
        (4, (5, 3, 4)),  # one rank without y planes
    ],
)
def test_forward_and_inverse_move_every_element_to_its_global_place(ranks, grid):
    for rank, (failures, *_) in enumerate(
        run_ranks(ranks, prog.move_numpy, grid, 2, np.float64, {}, False, **HOST)
    ):
        assert not failures, (rank, failures)


@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.int64])
def test_other_element_types_move_unchanged(dtype):
    for failures, *_ in run_ranks(2, prog.move_numpy, (7, 5, 4), 1, dtype, {}, True, **HOST):
        assert not failures


def test_rounds_and_split_messages_give_the_bits_of_one_message():
    grid = (7, 5, 4)
    plain = run_ranks(3, prog.move_numpy, grid, 2, np.float64, {}, False, **HOST)
    # Rank 1 receives 40 remote points per channel, two elements each: one channel per round.
    rounds = run_ranks(
        3, prog.move_numpy, grid, 2, np.float64, {"max_staging_elements": 130}, True, **HOST
    )
    split = run_ranks(
        3, prog.move_numpy, grid, 2, np.float64, {"max_message_bytes": 64}, True, **HOST
    )
    for a, b, c in zip(plain, rounds, split, strict=True):
        assert not (a[0] or b[0] or c[0])
        assert a[1] == b[1] == c[1]
        assert (a[3], b[3]) == (1, 3)
        # Two peers and six calls; the split run sends the same bytes in many more messages.
        assert a[2]["messages_sent"] == 12
        assert c[2]["messages_sent"] > 5 * a[2]["messages_sent"]


@pytest.mark.parametrize(
    ("ranks", "grid", "dtype", "limits"),
    [
        (2, (7, 5, 4), "float64", {}),
        (3, (7, 5, 4), "float32", {"max_staging_elements": 130}),
        (4, (3, 5, 4), "float64", {"max_message_bytes": 64}),  # rank 3 has no x planes
    ],
)
def test_taichi_fields_move_like_the_global_index(ranks, grid, dtype, limits):
    results = run_ranks(ranks, prog.move_fields, grid, 2, dtype, limits, **RUN)
    for rank, (failures, empty) in enumerate(results):
        assert not failures, (rank, failures)
        assert empty == [rank >= grid[0], rank >= grid[1]]


def test_the_box_kernels_follow_every_axis_order_and_stay_inside_the_box():
    (failures,) = run_ranks(1, prog.box_kernels, **RUN)
    assert not failures


def test_a_destination_of_the_wrong_axis_order_is_visible():
    # x and z have the same extent, so the wrong order still fits the storage.
    errors = run_ranks(2, prog.wrong_order, (4, 5, 4), **HOST)
    assert min(errors) > 1e-2


@pytest.mark.parametrize(
    ("where", "message"),
    [
        ("argument", "rank 1: ValueError: lead must be at least 1"),
        ("lead", "ranks [1] differ from rank 0"),
        ("order", "ranks [1] differ from rank 0"),
        ("allocation", "rank 1: MemoryError: no room for the second buffer"),
        ("binding", "rank 1: ValueError: the destination must be"),
    ],
)
def test_a_problem_on_one_rank_is_raised_on_every_rank_and_the_next_build_works(where, message):
    results = run_ranks(3, prog.refused, where, **HOST)
    assert len({text for text, _ in results}) == 1, results
    for text, failures in results:
        assert message in text
        assert not failures


def test_the_sequence_word_reveals_a_call_one_rank_left_out():
    first, second = run_ranks(2, prog.skipped_call, **HOST)
    assert first == "no error"
    assert "carries exchange 2" in second
    assert "at exchange 3" in second


def test_an_exception_while_packing_ends_the_job(tmp_path):
    with pytest.raises(RankFailure) as caught:
        run_ranks(3, prog.packing_failure, str(tmp_path), **HOST)
    failure = caught.value
    assert not isinstance(failure, RankTimeout), str(failure)
    assert (tmp_path / "injected").exists()
    assert failure.exitcodes[1] == 1
    for rank in range(3):
        assert (tmp_path / f"rank{rank}-first").exists()
        assert not (tmp_path / f"rank{rank}-second").exists()
        assert rank not in failure.stacks, f"rank {rank} hung and was stopped: {failure}"


@skip_on_hosted_macos
@pytest.mark.parametrize("fields", [False, True])
def test_torch_tensor_buffers_carry_several_messages_per_peer(tmp_path, fields):
    pytest.importorskip("torch.distributed")
    results = run_ranks(
        3, prog.move_torch_gloo, str(tmp_path / "store"), fields, **{**RUN, "init_taichi": fields}
    )
    for failures, name in results:
        assert name == "torch_gloo"
        assert not failures
