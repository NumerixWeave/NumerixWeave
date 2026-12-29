"""The compact fiber operator and the fiber damage channels on x slabs against one process.

The ranks are loopback processes on the CPU; 7 x planes give slabs of 4 and 3, or 3, 2 and 2.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import tifft_slab_fiber_programs as prog
from tifft_restart_programs import launch

from tidist.testing import RankFailure
from tifft.Operators.compact_fd_neumann import connected_components, edge_masks

ROUND_OFF = 1e-14
"""Relative to the largest entry. A row adds at most six products of three factors."""


def _joined(by_rank, *path):
    parts = []
    for found in by_rank:
        for key in path:
            found = found[key]
        parts.append(found)
    return np.concatenate(parts)


def _edges_across(active, periodic, cuts):
    """Voxels at an end of an active x edge between planes ``p - 1`` and ``p`` for ``p`` in cuts."""
    along_x = edge_masks(active, periodic)[0]
    ends = np.zeros_like(active)
    for p in cuts:
        ends[p - 1] |= along_x[p - 1]
        ends[p % len(active)] |= along_x[p - 1]
    return int(ends.sum())


CUTS = {1: (), 2: (4, 7), 3: (3, 5, 7)}


def test_the_operator_on_ranks_is_the_serial_matrix(kernels):
    [serial] = launch(kernels, 1, prog.matrices, False)
    for ranks in (1, 2, 3):
        by_rank = launch(kernels, ranks, prog.matrices)
        for name, (active, periodic, _) in prog.MASKS.items():
            want, case = serial[name], (ranks, name)
            every = np.flatnonzero(active)
            np.testing.assert_array_equal(_joined(by_rank, name, "rows"), every)
            matrix = _joined(by_rank, name, "matrix")
            scale = np.abs(want["dense"]).max()
            # Entry by entry against the matrix that NumPy assembles from the whole grid.
            assert np.abs(matrix - want["dense"]).max() <= ROUND_OFF * scale, case
            np.testing.assert_array_equal(matrix != 0.0, want["dense"] != 0.0, err_msg=str(case))

            # A constant on one component has differences of exactly zero across every edge.
            labels = connected_components(active, periodic)
            assert labels.max() + 1 == len(want["constants"])
            for c in range(labels.max() + 1):
                assert not np.concatenate([r[name]["constants"][c] for r in by_rank]).any(), case
            # What leaves the voxels of a rank enters those of the others: the image of any vector
            # sums to zero over a component, up to the round-off of the sum.
            image = _joined(by_rank, name, "image")
            np.testing.assert_array_equal(image, want["image"])
            np.testing.assert_array_equal(_joined(by_rank, name, "added"), want["added"])
            for c in range(labels.max() + 1):
                part = image[labels.reshape(-1)[every] == c]
                assert abs(part.sum()) <= ROUND_OFF * len(image) * np.abs(image).max(), case

            bounds = {found[name]["bound"] for found in by_rank}
            assert bounds == {want["bound"]}, case
            assert want["bound"] >= np.linalg.eigvalsh(want["dense"]).max()
            assert all(found[name]["coverage"] == want["coverage"] for found in by_rank)
            assert not np.concatenate([found[name]["unused"] for found in by_rank]).any(), case
            if len(active) == 7:
                sent = sum(found[name]["sent"] for found in by_rank)
                assert sent == _edges_across(active, periodic, CUTS[ranks]), case

        if ranks > 1:
            # The pair whose only edge is the periodic wrap: the two fluxes cancel in every bit.
            rows = np.flatnonzero(prog.MASKS["wrapped"][0])
            image = _joined(by_rank, "wrapped", "image")
            low, high = (np.flatnonzero(rows == p * 12 + 11)[0] for p in (0, 6))
            assert image[low] == -image[high] != 0.0
        if ranks == 3:
            assert [len(found["bare slabs"]["rows"]) for found in by_rank] == [9, 0, 0]
    # The masks hold what the cases are about.
    labels = connected_components(prog.wrapped(), (True, True, True))
    assert labels.max() == 2 and set(labels[:, 0, 0]) == {0}
    assert serial["mixed"]["coverage"][0]["n_isolated"] > 0


def test_a_wrong_argument_on_one_rank_is_refused_on_every_rank(kernels):
    results = launch(kernels, 3, prog.refusals)
    for outcomes in results:
        assert outcomes == results[0]
    kinds = {name: kind for name, (kind, _) in results[0].items()}
    text = {name: message for name, (_, message) in results[0].items()}
    assert kinds == {
        "isolated": "ValueError",
        "empty": "ValueError",
        "shape": "SlabStateError",
        "coefficient": "SlabStateError",
        "spacing": "SlabStateError",
        "no spacing": "SlabStateError",
    }
    # The voxel (3, 2, 2) of the whole grid, whichever rank holds it.
    assert (
        "1 active voxel(s)" in text["isolated"] and f"({3 * 12 + 2 * 3 + 2},)" in text["isolated"]
    )
    assert "the active set is empty" in text["empty"]
    assert "rank 2: ValueError: the active mask has the shape (2, 2, 3)" in text["shape"]
    assert "rank 2: ValueError: q must be finite and >= 0" in text["coefficient"]
    assert "ranks [2] differs" in text["spacing"]
    assert "rank 2: ValueError: could not convert string to float" in text["no spacing"]


@pytest.mark.parametrize(
    ("part", "error"),
    [
        ("edges", "SlabStateError"),
        ("lists", "SlabStateError"),
        ("buffers", "ScheduleError"),
        ("maps", "SlabStateError"),
    ],
)
def test_an_exchange_without_room_on_one_rank_is_refused_on_every_rank(kernels, part, error):
    results = launch(kernels, 3, prog.no_room_for_the_exchange, part)
    for kind, message in results:
        assert kind == error
        assert "rank 2: MemoryError: no room" in message


def test_a_wrong_fiber_family_on_one_rank_is_refused_on_every_rank(kernels):
    results = launch(kernels, 3, prog.family_refusals)
    for outcomes in results:
        assert outcomes == results[0]
    text = {name: message for name, (_, message) in results[0].items()}
    assert {kind for kind, _ in results[0].values()} == {"SlabStateError"}
    assert "rank 2: ValueError: fiber family fiber_m1: active voxels must be" in text["unsorted"]
    assert "rank 2: IndexError" in text["outside"]
    assert "rank 2: ValueError: fiber family fiber_m1: unknown formulation" in text["formulation"]
    assert "ranks [2] differs" in text["toughness"]


PHI_TOLERANCE = 1e-9
"""Absolute, of a damage between 0 and 1. A solve stops at a residual of 1e-10 a0, and the stiffness
of every voxel is above a0, so two solves may differ by a few 1e-10 where they take another path."""

MINIMISER_TOLERANCE = 1e-5
"""The same for the solves that end on a certificate of 1e-6 a0 and look at the energy: near 1e-8 it no
longer resolves a step."""

NUMBERS = ("max_abs", "relative_l2", "phi_max")


def _check_channel_solves(serial, by_rank, exact):
    for case, steps in serial.items():
        first = by_rank[0][case]
        certified = case[1] in ("lbfgs_b", "fista, certified")
        tolerance = MINIMISER_TOLERANCE if certified else PHI_TOLERANCE
        for k, (want, reference) in enumerate(steps):
            got = np.concatenate([found[case][k][0] for found in by_rank])
            assert np.isfinite(got).all() and got.min() >= 0.0 and got.max() <= 1.0
            if exact:
                np.testing.assert_array_equal(got, want, err_msg=str(case))
            else:
                assert np.abs(got - want).max() <= tolerance, case
            for found in by_rank:
                assert found[case][k][1] == first[k][1], case
            assert first[k][1]["converged"], (case, k, sorted(first[k][1].items()))
            assert first[k][1]["n_active"] == reference["n_active"] == len(want)
            for own in (first[k][1], reference):
                if "certificate" in own:
                    # The maximum and the RMS over the voxels of the yarn, not over the grid.
                    found = own["certificate"]
                    assert found["kkt_over_a0"] < 1e-6, case
                    assert case[0] != "wrapped" or found["kkt_over_a0"] > 0.0, case
                    rms = found["kkt_l2_over_a0"] / math.sqrt(len(want))
                    assert found["kkt_rms_over_a0"] == pytest.approx(rms, rel=1e-14), case
            for name in NUMBERS:
                assert first[k][1][name] == pytest.approx(reference[name], abs=tolerance), case
        # One linearised step from intact fibers stops short of the solution of the inner loop.
        assert steps[0][0].max() > (0.3 if case[1] == "fista, newton" or certified else 0.02), case
        # The bound of the second solve holds the voxels whose drive is gone, and others go on.
        before, after = steps[0][0], steps[1][0]
        assert (after >= before).all(), case


def test_every_damage_solver_gives_the_serial_fiber_damage(kernels):
    [serial] = launch(kernels, 1, prog.channel_solves, False)
    solved = {name for _, name in serial}
    assert solved == set(prog.SOLVERS)
    held = serial["wrapped", "fista"]
    assert (held[1][0] == held[0][0]).any() and (held[1][0] > held[0][0] + 1e-3).any()
    for ranks in (1, 2, 3):
        by_rank = launch(kernels, ranks, prog.channel_solves)
        _check_channel_solves(serial, by_rank, exact=ranks == 1)
    for solver in prog.SOLVERS:
        assert [len(found["bare slabs", solver][0][0]) for found in by_rank] == [9, 0, 0]


def test_the_exchange_over_tensors_follows_the_unknown_and_the_coefficient(kernels, tmp_path):
    """Two ranks, so each is the neighbour of the other across the cut and across the wrap."""
    pytest.importorskip("torch.distributed")
    want = launch(kernels, 2, prog.wrapped_yarn_solves)
    got = launch(kernels, 2, prog.wrapped_yarn_solves, str(tmp_path / "store"))
    for own, expected in zip(got, want, strict=True):
        np.testing.assert_array_equal(own, expected)
    last = np.concatenate([found[-1] for found in want])
    assert np.ptp(last) > 0.1
    for stale in ("refresh", "refresh_coefficient"):
        # Old values of the neighbours either spoil the damage or keep the solve from converging.
        try:
            old = launch(
                kernels, 2, prog.wrapped_yarn_solves, str(tmp_path / f"store {stale}"), stale
            )
        except RankFailure as failure:
            assert "converge" in str(failure), stale
            continue
        assert np.abs(np.concatenate([found[-1] for found in old]) - last).max() > 1e-3, stale


def test_the_fiber_modal_channel_on_ranks_is_the_serial_one(kernels):
    [serial] = launch(kernels, 1, prog.modal_solves, False)
    for ranks in (1, 2, 3):
        by_rank = launch(kernels, ranks, prog.modal_solves)
        for name, want in serial.items():
            got = [found[name] for found in by_rank]
            np.testing.assert_array_equal(
                np.concatenate([g["residual"] for g in got]), want["residual"]
            )
            phi = np.concatenate([g["phi"] for g in got])
            if ranks == 1:
                np.testing.assert_array_equal(phi, want["phi"])
            # The frozen matrix is at least 2 H, of the size of S_F; the solve stops at 1e-11 S_F.
            assert np.abs(phi - want["phi"]).max() <= PHI_TOLERANCE
            for g in got:
                for key in ("map", "majorizer", "record", "work", "describe"):
                    assert g[key] == got[0][key], (name, key)
                assert g["map"]["max"] == want["map"]["max"]
                assert g["map"]["rms"] == pytest.approx(want["map"]["rms"], rel=ROUND_OFF)
                assert g["majorizer"] == want["majorizer"]
                assert g["describe"] == want["describe"]
                assert g["record"]["passed"] and g["record"]["status"] == "converged"
                assert g["record"]["bound_activity"] == want["record"]["bound_activity"]
                inverse, view, wrong = g["refused"]
                assert inverse[0] == view[0] == "NotImplementedError"
                assert "not available on x slabs" in inverse[1]
                assert wrong[0] == "SlabStateError" and "rank 0: ValueError" in wrong[1]
            assert want["record"]["bound_activity"]["at_lower"] > 0
