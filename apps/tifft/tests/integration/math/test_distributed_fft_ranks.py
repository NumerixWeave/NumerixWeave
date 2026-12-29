"""The slab transform on loopback ranks against the serial NumPy transform and closed forms.

The forward coefficients are compared before any round trip: a round trip also succeeds when
both directions share the same wrong order.
"""

from __future__ import annotations

import numpy as np
import pytest
import tifft_slab_fft_programs as prog

from tidist.testing import RankFailure, RankTimeout, run_ranks

RUN = {"timeout": 300, "transport_timeout": 120, "init_taichi": False}
RTOL = 1e-10

GRIDS = [
    (3, (7, 5, 6)),  # uneven on both axes, even z
    (3, (8, 9, 7)),  # odd z
    (4, (4, 4, 4)),  # one plane per rank
    (5, (3, 5, 6)),  # ranks without x planes
    (4, (5, 3, 8)),  # a rank without y modes
    (2, (2, 7, 1)),  # one z plane
]


@pytest.mark.parametrize(("ranks", "dims"), GRIDS)
def test_coefficients_and_inverse_equal_the_serial_transform(ranks, dims):
    for rank, (errors, untouched, calls) in enumerate(
        run_ranks(ranks, prog.random_fields, dims, np.float64, {}, **RUN)
    ):
        assert max(errors.values()) < RTOL, (rank, errors)
        assert untouched, rank
        assert calls == (6, 6)


def test_single_precision_and_bounded_staging():
    dims = (7, 5, 6)
    # 40 remote points per channel on the busiest rank, times two for complex numbers.
    limits = {"max_staging_elements": 100}
    for errors, untouched, _ in run_ranks(3, prog.random_fields, dims, np.float32, limits, **RUN):
        assert max(errors.values()) < 1e-5
        assert untouched


@pytest.mark.parametrize(("ranks", "dims"), [(3, (7, 5, 6)), (3, (8, 9, 7)), (4, (4, 4, 4))])
def test_plane_waves_and_impulses_have_their_closed_form_coefficients(ranks, dims):
    results = run_ranks(ranks, prog.single_modes, dims, **RUN)
    for rank, cases in enumerate(results):
        for name, (error, _) in cases.items():
            assert error < RTOL, (rank, name)
    cases = results[0]
    assert cases["dc"][1] == 0
    assert cases["oblique"][1] == ranks - 1  # held by a rank other than the first
    assert ("nyquist_z" in cases) == (dims[2] % 2 == 0)


@pytest.mark.parametrize(("ranks", "dims"), [(3, (7, 5, 6)), (3, (8, 9, 7)), (4, (4, 4, 4))])
def test_conjugate_pairs_on_the_boundary_planes_span_the_ranks(ranks, dims):
    for planes, pair_error, self_imag, other_imag in run_ranks(
        ranks, prog.conjugate_planes, dims, **RUN
    ):
        assert planes == ([0] if dims[2] % 2 else [0, dims[2] // 2])
        assert pair_error < RTOL
        assert self_imag < RTOL
        assert other_imag > 1e3 * RTOL  # only the self-conjugate modes are real


def test_a_missing_offset_and_a_double_scale_are_far_outside_the_tolerance():
    for errors in run_ranks(3, prog.broken, (7, 5, 6), **RUN):
        assert min(errors) > 1e3 * RTOL


@pytest.mark.parametrize(
    ("where", "message", "closed"),
    [
        ("factory", "rank 1: MemoryError: no room for the plans", [1, 0, 1]),
        ("backend", "the ranks differ in dims, channels, dtype or local transforms", [1, 1, 1]),
    ],
)
def test_a_problem_on_one_rank_is_raised_on_every_rank(where, message, closed):
    results = run_ranks(3, prog.refused, where, **RUN)
    assert len({text for text, *_ in results}) == 1, results
    assert message in results[0][0]
    assert [count for _, count, _ in results] == closed
    assert all(error < RTOL for *_, error in results)


@pytest.mark.parametrize(
    ("ranks", "dims", "dtype", "staging"),
    [
        (3, (7, 5, 6), np.float64, 2**31 - 1),
        (3, (7, 5, 6), np.float32, 100),  # one channel per round
        (5, (3, 5, 6), np.float64, 2**31 - 1),  # ranks without x planes
        (4, (5, 3, 8), np.float64, 2**31 - 1),  # a rank without y modes
    ],
)
def test_the_cufft_slabs_exchange_taichi_fields(ranks, dims, dtype, staging):
    results = run_ranks(
        ranks, prog.cufft_slabs, dims, dtype, staging, timeout=600, transport_timeout=300
    )
    for rank, (error, empty, messages, held) in enumerate(results):
        assert error < (RTOL if dtype is np.float64 else 1e-5), rank
        assert empty == (rank >= dims[0], rank >= dims[1])
        assert messages > 0 or all(empty)
        assert held == (0, 0)  # plans and contexts after closing


def test_a_missing_library_on_one_rank_is_refused_on_every_rank():
    results = run_ranks(3, prog.cufft_missing_on_one_rank, timeout=600, transport_timeout=300)
    for message, held, error in results:
        assert "rank 1: RuntimeError: Unable to load cuFFT" in message
        assert message == results[0][0]
        assert held == (0, 0)
        assert error < RTOL


def test_a_failure_before_the_first_exchange_is_reported_on_every_rank(tmp_path):
    results = run_ranks(3, prog.promised_action, "before", str(tmp_path), **RUN)
    for rank, (message, errors, actions) in enumerate(results):
        assert message == "step 1: rank 1: local failure before the transform"
        assert len(errors) == 2 and max(errors) < RTOL  # the steps before and after it
        assert actions == (4 if rank == 1 else 3)  # the failing rank repeats the action once


def test_a_failure_between_the_transforms_ends_the_job(tmp_path):
    with pytest.raises(RankFailure) as caught:
        run_ranks(3, prog.promised_action, "multiplier", str(tmp_path), **RUN)
    failure = caught.value
    assert not isinstance(failure, RankTimeout), str(failure)
    assert (tmp_path / "injected").exists()
    assert failure.exitcodes[1] == 1
    for rank in range(3):
        assert (tmp_path / f"rank{rank}-step0").exists()
        assert not (tmp_path / f"rank{rank}-step1").exists()
        assert rank not in failure.stacks, f"rank {rank} hung and was stopped: {failure}"
