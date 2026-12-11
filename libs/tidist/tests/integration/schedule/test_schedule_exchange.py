"""Exchange schedules on loopback ranks: row and slab refresh, deterministic assembly,
assemble-then-refresh ordering, buffer reuse, and the debug sequence word.

Tests that compare an assembled field with the serial rank-order sum bit for bit run Taichi
with ``fast_math=False``: under the default, the CSR add may reassociate a row's additions.
Under the default the guarantee is agreement across ranks, which has its own test.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import tidist_schedule_programs as prog

from tidist.testing import run_ranks

RUN = {"timeout": 90}
EXACT = {**RUN, "ti_init_kwargs": {"fast_math": False}}
TRIALS = 6
EXPECTED_NEIGHBORS = {
    1: [[0, 0]],
    2: [[1, 1], [0, 0]],
    3: [[None, 1], [0, 2], [1, None]],
}


def _serial_assembly(pieces, ncomp, trial):
    """Reference owner sums: the owner's value, then each sharer's, in ascending rank order.

    Returns ``{global ID: (owner rank, sharer ranks, per-component sum)}``.
    """
    rank_of = {label: rank for rank, label in enumerate(prog.RANK_LABELS)}
    holders, owners = {}, {}
    for label, piece in pieces.items():
        for gid, owner in zip(piece.node_ids.tolist(), piece.node_owners.tolist(), strict=True):
            holders.setdefault(gid, []).append(rank_of[label])
            owners[gid] = rank_of[owner]
    reference = {}
    for gid, ranks in holders.items():
        owner = owners[gid]
        sharers = sorted(r for r in ranks if r != owner)
        values = []
        for c in range(ncomp):
            total = prog.contribution(gid, owner, c, trial)
            for r in sharers:
                total = total + prog.contribution(gid, r, c, trial)
            values.append(total)
        reference[gid] = (owner, sharers, values)
    return reference


@pytest.fixture(scope="module")
def three_piece_results():
    return run_ranks(3, prog.node_exchange, TRIALS, **EXACT)


def test_node_refresh_overwrites_every_poisoned_ghost_with_its_owner_sentinel(three_piece_results):
    for result in three_piece_results:
        for ncomp, layout in result["layouts"].items():
            assert layout["refresh_ok"] == [True] * TRIALS, (ncomp, result["node_ids"])


def test_three_rank_shared_owner_sums_bitwise_like_the_serial_rank_order(three_piece_results):
    pieces = prog.quad_pieces()
    order_matters = False
    for ncomp in (1, 3):
        for trial in range(TRIALS):
            reference = _serial_assembly(pieces, ncomp, trial)
            for rank, result in enumerate(three_piece_results):
                layout = result["layouts"][ncomp]
                got = np.frombuffer(layout["assembled"][trial]).reshape(-1, ncomp)
                host = np.frombuffer(layout["host_assembled"][trial]).reshape(-1, ncomp)
                assert got.tobytes() == host.tobytes()  # field kernels == host path, bitwise
                for row, gid in enumerate(result["node_ids"]):
                    owner, sharers, values = reference[gid]
                    if owner == rank:
                        assert got[row].tolist() == values, (gid, ncomp, trial)
                    else:  # a ghost keeps its own contribution on an assemble
                        mine = [prog.contribution(gid, rank, c, trial) for c in range(ncomp)]
                        assert got[row].tolist() == mine
            owner, sharers, values = reference[4]
            assert (owner, sharers) == (1, [0, 2])  # node 4: one owner, two sharers
            swapped = [  # the same terms, the sharers in descending rank order
                (prog.contribution(4, owner, c, trial) + prog.contribution(4, 2, c, trial))
                + prog.contribution(4, 0, c, trial)
                for c in range(ncomp)
            ]
            order_matters |= swapped != values
    assert order_matters, "the contributions should make the summation order visible"


def test_assemble_then_refresh_gives_every_copy_the_owner_sum(three_piece_results):
    pieces = prog.quad_pieces()
    for ncomp in (1, 3):
        for trial in range(TRIALS):
            reference = _serial_assembly(pieces, ncomp, trial)
            for result in three_piece_results:
                got = np.frombuffer(result["layouts"][ncomp]["synced"][trial]).reshape(-1, ncomp)
                for row, gid in enumerate(result["node_ids"]):
                    assert got[row].tolist() == reference[gid][2], (gid, ncomp, trial)


def test_assembled_copies_agree_bitwise_across_ranks_under_default_fast_math():
    results = run_ranks(3, prog.node_exchange, 2, **RUN)
    for ncomp in (1, 3):
        for trial in range(2):
            copies = {}  # global ID -> the distinct bit patterns its copies hold
            holders = {}
            for result in results:
                synced = np.frombuffer(result["layouts"][ncomp]["synced"][trial])
                for gid, row in zip(result["node_ids"], synced.reshape(-1, ncomp), strict=True):
                    copies.setdefault(gid, set()).add(row.tobytes())
                    holders[gid] = holders.get(gid, 0) + 1
            assert holders[4] == 3  # node 4 is held by all three ranks
            assert all(len(bits) == 1 for bits in copies.values()), (ncomp, trial)


def test_csr_add_with_many_contributions_matches_the_serial_sum_without_fast_math():
    (result,) = run_ranks(1, prog.csr_add_against_serial_sum, 64, **EXACT)
    for dtype, checks in result.items():
        assert checks["order_visible"], dtype
        assert checks["serial_bitwise"], dtype


def test_sequence_counts_both_passes_and_the_host_path(three_piece_results):
    # Per trial: refresh, assemble, reduce_to_owners, assemble, refresh.
    for result in three_piece_results:
        for layout in result["layouts"].values():
            assert layout["sequence"] == 5 * TRIALS


def test_explicit_rows_out_of_order_unequal_counts_and_a_rank_without_neighbours():
    results = run_ranks(3, prog.explicit_rows, TRIALS, **EXACT)
    for rank, checks in enumerate(results):
        failed = [name for name, ok in checks.items() if not ok]
        assert not failed, (rank, failed)


@pytest.mark.parametrize(
    ("ranks", "shape", "halo", "periodic"),
    [
        (2, (7, 3, 2), 2, True),  # same peer on both sides, uneven slabs, two-plane faces
        (1, (5, 2, 3), 2, True),  # local wrap through self-messages
        (3, (9, 2, 2), 1, False),  # an interior rank and two domain edges
    ],
    ids=["R2-periodic", "R1-local-wrap", "R3-edges"],
)
def test_slab_refresh_fills_ghost_planes_from_the_right_face(ranks, shape, halo, periodic):
    results = run_ranks(ranks, prog.slab_exchange, shape, halo, periodic, 3, **RUN)
    neighbors = [checks.pop("neighbors") for checks in results]
    assert neighbors == EXPECTED_NEIGHBORS[ranks]
    for rank, checks in enumerate(results):
        failed = [name for name, ok in checks.items() if not ok]
        assert not failed, (rank, failed)


def test_sequence_word_catches_an_assemble_skipped_on_one_rank():
    rank0, rank1 = run_ranks(2, prog.sequence_skip, **RUN)
    assert rank0["double_start"] and rank1["double_start"]
    assert rank0["refresh"] == "no error"  # rank 0 only sends in a refresh
    assert "carries exchange 4" in rank1["refresh"]
    assert "at exchange 5" in rank1["refresh"]
    assert (rank0["sequence"], rank1["sequence"]) == (4, 5)


def test_matrix_and_typed_fields_refresh_and_assemble_through_the_field_path():
    for rank, checks in enumerate(run_ranks(2, prog.layouts_and_dtypes, **RUN)):
        failed = [name for name, ok in checks.items() if not ok]
        assert not failed, (rank, failed)


def test_slab_refresh_along_axes_other_than_zero():
    for rank, checks in enumerate(run_ranks(2, prog.slab_axes, **RUN)):
        assert checks and all(checks.values()), (rank, checks)


def test_a_planning_exception_on_one_rank_fails_every_rank():
    results = run_ranks(2, prog.planning_error_on_one_rank, init_taichi=False, **RUN)
    for name, message in results:
        assert name == "ScheduleError"
        assert "rank 1: TypeError" in message
