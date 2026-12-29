"""Element erosion on a decomposed mesh against the serial run.

The decks and the script of eroded elements are in ``_helpers/parallel_erosion``. Compared with
the serial run at every step (the shell: after its last):

- exactly: the erosion latch, the frozen degrees of freedom, the event counts and the steps of
  the ledger rows; between ranks every step size and every ghost row (0 ulp);
- within 1e-10 (relative, plus 1e-10 of the field's largest value): nodal and Gauss-point
  fields, the three lumped masses, the element works and the step sizes; the ledger energies
  within 1e-10 of the largest one. See ``test_parallel_explicit_coupled.py`` for why these cannot
  be bitwise.

The cases of ``KEPT`` run in ``mode: compression_only``.
"""

import csv

import numpy as np
import pytest
import taichi as ti
from _helpers.parallel_coupled import EDGE, PRESSURE, write_mesh
from _helpers.parallel_erosion import (
    CUT_EDGE,
    CUT_TOP,
    DRIVE,
    ELEMENT,
    EXACT,
    KEPT,
    LOG_INTERVAL,
    SCRIPTS,
    STEPS,
    erosion_program,
    last_step,
    latch_after,
)

from tidist.testing import run_ranks

RTOL = 1e-10
COUNTS = ("step", "n_eroded", "n_new", "n_deleted", "n_frozen_nodes")


def _ranks(count, directory, script, fault=None, steps=None):
    return run_ranks(
        count,
        erosion_program,
        directory,
        script,
        fault,
        steps,
        ti_init_kwargs={"default_fp": ti.f64},
        timeout=1800,
    )


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    """The box's directory and its serial runs by script, each made once."""
    directory = tmp_path_factory.mktemp("erosion_box")
    write_mesh(directory, "box")
    runs = {}

    def serial(script):
        if script not in runs:
            (runs[script],) = _ranks(1, directory, script)
        return runs[script]

    return directory, serial


def _worst(serial, pieces):
    """The largest ``|d - s| / (rtol |s| + rtol max|s|)`` over the steps the pieces ran, and its
    record; ``inf`` where an exact field differs or a value is not finite."""
    worst = (0.0, None)
    for piece in pieces:
        assert piece["history"]
        for name, value in piece["history"].items():
            reference, field = serial["history"][name], name.split("/")[1]
            expected = reference[piece["elements" if field in ELEMENT else "nodes"]]
            scale = float(np.max(np.abs(reference)))
            if field in EXACT or scale == 0.0:
                ratio = 0.0 if np.array_equal(value, expected) else np.inf
            elif not np.all(np.isfinite(value)):
                ratio = np.inf
            else:
                ratio = float(
                    np.max(np.abs(value - expected) / (RTOL * (np.abs(expected) + scale)))
                )
            worst = max(worst, (ratio, name), key=lambda item: item[0])
    return worst


def _ledger_error(serial, rows):
    """The largest difference of an energy of ``rows`` over the largest energy of the run."""
    assert len(rows) == len(serial["rows"]) > 0
    energies = [k for k in rows[0] if k not in (*COUNTS, "time", "balance_rel")]
    scale = max(abs(row[k]) for row in serial["rows"] for k in energies)
    return max(
        abs(row[k] - expected[k]) / scale
        for row, expected in zip(rows, serial["rows"], strict=True)
        for k in energies
    )


def _check(serial, pieces):
    worst, name = _worst(serial, pieces)
    ledger = _ledger_error(serial, pieces[0]["rows"])
    print("largest ratio to the tolerance", worst, name, "ledger", ledger)
    print("events", serial["events"])
    assert worst <= 1.0, name
    assert ledger <= RTOL
    for piece in pieces:
        assert piece["ulp"] == 0
        assert piece["sweeps"] == serial["sweeps"]
        np.testing.assert_array_equal(piece["dt"], pieces[0]["dt"])
        np.testing.assert_array_equal(piece["dt_base"], pieces[0]["dt_base"])
        np.testing.assert_allclose(piece["dt"], serial["dt"], rtol=RTOL, atol=0.0)
        np.testing.assert_allclose(piece["dt_base"], serial["dt_base"], rtol=RTOL, atol=0.0)
        assert piece["rows"] == pieces[0]["rows"]
        for run in ("rows", "events"):
            counts = [
                [{k: v for k, v in r.items() if k in COUNTS or k.startswith("n_")} for r in x[run]]
                for x in (piece, serial)
            ]
            assert counts[0] == counts[1]


def _eroded(run, step):
    return run["history"][f"{step}/eroded"] != 0


def _check_closure(*runs):
    """The energy balance of every row, over the largest energy so far."""
    worst = max(abs(row["balance_rel"]) for run in runs for row in run["rows"])
    print("largest relative energy balance", worst)
    assert worst <= RTOL


@pytest.mark.parametrize(("script", "size"), [("tear", 2), ("tear", 3), ("kept_tear", 3)])
def test_a_block_that_erodes_by_damage_across_the_cut_matches_serial(box, script, size):
    directory, serial = box
    reference = serial(script)
    gone = _eroded(reference, STEPS)
    first = min(step for step in range(1, STEPS + 1) if _eroded(reference, step).any())
    print("first event in step", first, "eroded", np.flatnonzero(gone))
    assert gone[[2, 3]].any() and gone[[4, 5]].any()  # both sides of the cut of two ranks
    assert not gone.all()
    assert first <= STEPS - 5  # and steps after it
    pieces = _ranks(size, directory, script)
    _check(reference, pieces)
    _check_files(reference, pieces)
    if script in KEPT:
        _check_closure(reference, *pieces)
        assert pieces[0]["rows"][-1]["n_eroded"] > pieces[0]["rows"][-1]["n_deleted"]


def _check_files(serial, pieces):
    """Every rank writes ``eroded`` of its elements in every dump, and rank 0 the one log."""
    root = pieces[0]["output"]
    for rank, piece in enumerate(pieces):
        for step in range(1, STEPS + 1):
            path = root / f"rank{rank:04d}" / f"step_{step - 1:08d}" / "eroded.npy"
            latch = serial["history"][f"{step}/eroded"]
            np.testing.assert_array_equal(np.load(path), latch[piece["elements"]])
    assert list(root.rglob("erosion_log.csv")) == [root / "erosion_log.csv"]
    with (root / "erosion_log.csv").open(newline="", encoding="utf-8") as handle:
        logged = list(csv.DictReader(handle))
    assert [int(row["step"]) for row in logged] == [row["step"] for row in serial["rows"]]
    assert float(logged[-1]["KE"]) == pieces[0]["rows"][-1]["KE"]


def _at(piece, step, name, nodes):
    return piece["history"][f"{step}/{name}"][np.isin(piece["nodes"], nodes)]


def _check_one_rank(pieces):
    """The peer erodes nothing, keeps its mass while the event is away from the cut and takes the
    new shared mass when it is at the cut."""
    peer = pieces[1]
    assert not _eroded(peer, STEPS).any()
    masses = [_at(peer, step, "Mass", CUT_EDGE) for step in (5, 6, 9, 10)]
    np.testing.assert_array_equal(masses[0], masses[1])
    assert np.all(masses[3] < masses[2])
    assert not _at(peer, STEPS, "frozen", CUT_EDGE).any()


def _check_staggered(pieces):
    """A shared edge is frozen when its last element goes, on the rank that lost its own first
    too."""
    for piece in pieces:
        assert not _at(piece, 9, "frozen", CUT_EDGE).any()
        assert _at(piece, 10, "frozen", CUT_EDGE).all()
        np.testing.assert_array_equal(_at(piece, 10, "Phi", CUT_EDGE), 1.0)
        np.testing.assert_array_equal(_at(piece, STEPS, "Velocity", CUT_EDGE), 0.0)


def _check_collapse(pieces):
    """Rank 0 loses the collapsed element, and the shortest live element of rank 1 sets the step
    both regrow, between the halved step they ran with and the start step."""
    base = pieces[0]["dt_base"]
    ((mine, used),), ((other, agreed),) = (piece["lengths"] for piece in pieces)
    print("dt_base", base[:4], "lengths over the edge", mine / EDGE, other / EDGE)
    assert used == agreed == other < 0.99 * mine
    halved, start = base[2], 2.0 * base[2]
    assert 1.2 * halved < base[3] < 0.99 * start
    np.testing.assert_allclose(base[3], start * other / EDGE, rtol=1e-9)


def _check_lost_piece(pieces):
    """Rank 0 goes on without a live element; the nodes it shares stay live."""
    assert _eroded(pieces[0], 8).all()
    assert len(pieces[0]["dt"]) == STEPS
    assert not _at(pieces[0], STEPS, "frozen", CUT_EDGE).any()
    assert np.abs(_at(pieces[0], STEPS, "Velocity", CUT_EDGE)).max() > 0.0


def _global(pieces, step, name, component):
    """One component of a nodal field over the whole mesh (ghost rows equal their owner's)."""
    values = np.zeros(1 + max(piece["nodes"].max() for piece in pieces))
    for piece in pieces:
        values[piece["nodes"]] = piece["history"][f"{step}/{name}"][:, component]
    return values


def _check_loaded(pieces):
    """The pressure on the deleted element's face is gone from the next step on; the face beside
    it, on the other rank, still loads the two nodes they share.

    The internal forces of an element sum to zero and the block keeps its thickness ``EDGE``, so
    the ``y`` residual of all nodes sums to ``PRESSURE * EDGE`` times the pressed length along x.
    """
    top = 4 + 6 * np.arange(5)[:, None] + np.arange(2)  # [x plane, z plane]
    assert tuple(top[2]) == CUT_TOP
    for step in range(1, STEPS + 1):
        moved = _global(pieces, step, "Displacement", 0)[top].mean(axis=1)
        lengths = EDGE + np.diff(moved)
        pressed = lengths.sum() if step <= 6 else lengths[[0, 2, 3]].sum()
        total = _global(pieces, step, "Force", 1).sum()
        np.testing.assert_allclose(total, PRESSURE * EDGE * pressed, rtol=1e-8, err_msg=str(step))
    for piece in pieces:
        assert not _at(piece, STEPS, "frozen", CUT_TOP).any()


def _check_driven(pieces):
    """A node that moved at a prescribed velocity stays where it lost its last element."""
    for piece in pieces:
        path = [_at(piece, step, "Displacement", CUT_TOP) for step in range(1, STEPS + 1)]
        np.testing.assert_allclose(path[8][:, 1], DRIVE * np.sum(piece["dt"][:9]), rtol=1e-12)
        assert _at(piece, 9, "Velocity", CUT_TOP)[:, 1].min() == DRIVE
        for step in range(10, STEPS + 1):
            np.testing.assert_array_equal(path[step - 1], path[9])
            np.testing.assert_array_equal(_at(piece, step, "Velocity", CUT_TOP), 0.0)


def _check_split(pieces):
    """Rank 1 erodes in the step its own tangent splits, rank 0 in the last step of the run."""
    print("sub-sweeps", pieces[0]["sweeps"])
    assert pieces[0]["sweeps"][0] > 1  # the spall sweep of step 1
    assert _eroded(pieces[1], 1).any() and not _eroded(pieces[0], 1).any()
    last = last_step("split")
    for piece in pieces:
        assert not _at(piece, last - 1, "frozen", CUT_EDGE).any()
        assert _at(piece, last, "frozen", CUT_EDGE).all()


@pytest.mark.parametrize(
    ("script", "check"),
    [
        ("one_rank", _check_one_rank),
        ("staggered", _check_staggered),
        ("collapse", _check_collapse),
        ("lost_piece", _check_lost_piece),
        ("loaded", _check_loaded),
        ("driven", _check_driven),
        ("split", _check_split),
    ],
)
def test_scripted_deletions_match_serial_on_two_ranks(box, script, check):
    directory, serial = box
    reference = serial(script)
    expected = np.zeros(8, dtype=bool)
    for elements in SCRIPTS[script].values():
        expected[elements] = True
    np.testing.assert_array_equal(_eroded(reference, last_step(script)), expected)
    assert [row["step"] for row in reference["rows"] if row["n_new"]] == list(SCRIPTS[script])
    pieces = _ranks(2, directory, script)
    np.testing.assert_array_equal(pieces[0]["elements"], [0, 1, 2, 3])
    _check(reference, pieces)
    check(pieces)


def _check_reload(pieces):
    """An element pressed on after it eroded answers with a pressure alone, on either rank."""
    for element, step in ((2, 4), (5, 8)):
        (piece,) = (p for p in pieces if element in p["elements"])
        row = int(np.flatnonzero(piece["elements"] == element)[0])
        np.testing.assert_array_equal(piece["history"][f"{step}/Stress"][row], 0.0)
        stress = piece["history"][f"{step + 1}/Stress"][row]
        print("element", element, "pressure", -stress[:, 0])
        assert np.all(stress[:, 0] < 0.0)
        np.testing.assert_array_equal(stress[:, 1:3], stress[:, [0, 0]])
        np.testing.assert_array_equal(stress[:, 3:], 0.0)
        work = [piece["history"][f"{s}/W_e"][row] for s in (step + 1, step + 2)]
        assert work[0] != work[1]
    for piece in pieces:
        assert not piece["history"][f"{STEPS}/frozen"].any()
        first, last = (piece["history"][f"{s}/Mass"] for s in (1, STEPS))
        np.testing.assert_array_equal(first, last)
        assert _at(piece, STEPS, "Phi", CUT_EDGE).max() < 1.0


def _check_guard(pieces):
    """The shared edge loses its phase field first, a part of its mass when rank 0 deletes and
    the rest when rank 1 does; it moves until then."""
    for piece in pieces:
        assert _at(piece, 3, "Phi", CUT_EDGE).max() < 1.0
        np.testing.assert_array_equal(_at(piece, 4, "Phi", CUT_EDGE), 1.0)
        np.testing.assert_array_equal(_at(piece, 4, "Phi_shear", CUT_EDGE), 1.0)
        masses = [_at(piece, step, "Mass", CUT_EDGE) for step in (3, 5, 6)]
        np.testing.assert_array_equal(masses[0], masses[1])
        assert np.all(masses[2] < masses[1])
        assert not _at(piece, 9, "frozen", CUT_EDGE).any()
        assert np.abs(_at(piece, 9, "Velocity", CUT_EDGE)).max() > 0.0
        assert _at(piece, 10, "frozen", CUT_EDGE).all()
        np.testing.assert_array_equal(_at(piece, STEPS, "Velocity", CUT_EDGE), 0.0)


def _check_handover(pieces):
    """The shared edge leaves the phase field with the last element that has one and goes on
    moving with the pressure-only element of rank 0."""
    for piece in pieces:
        assert _at(piece, 9, "Phi", CUT_EDGE).max() < 1.0
        np.testing.assert_array_equal(_at(piece, 10, "Phi", CUT_EDGE), 1.0)
        assert np.all(_at(piece, 10, "Mass", CUT_EDGE) < _at(piece, 9, "Mass", CUT_EDGE))
        assert not _at(piece, STEPS, "frozen", CUT_EDGE).any()
        moved = [_at(piece, step, "Displacement", CUT_EDGE) for step in (10, STEPS)]
        assert not np.array_equal(*moved)


def _check_exchanges(pieces, script):
    """An event sums the phase count and the damage masses once, and the mechanical count and the
    mass only when an element of some rank is deleted; a step without an event sums none."""
    names = ("phase-live element count", "Mass_phi", "Mass_phi_shear", "live element count", "Mass")
    for piece in pieces:
        calls = np.array([[done[name] for name in names] for done in piece["assemblies"]])
        for step, added in enumerate(np.diff(calls, axis=0), start=2):
            entry = KEPT[script].get(step, {})
            deleted = "guard" in entry or "collapse" in entry
            assert list(added) == [bool(entry)] * 3 + [deleted] * 2, step


@pytest.mark.parametrize(
    ("script", "size", "check"),
    [
        ("reload", 2, _check_reload),
        ("guard", 2, _check_guard),
        ("handover", 2, _check_handover),
        ("kept_collapse", 2, _check_collapse),
        ("mixed", 2, None),
        ("mixed", 3, None),
        ("mixed", 4, None),
    ],
)
def test_scripted_events_that_keep_the_mass_match_serial(box, script, size, check):
    directory, serial = box
    reference = serial(script)
    last = last_step(script)
    for step in range(1, last + 1):
        latch = reference["history"][f"{step}/eroded"]
        np.testing.assert_array_equal(latch, latch_after(script, step))
    events = [row for row in reference["rows"] if row["n_new"]]
    assert [row["step"] for row in events] == list(KEPT[script])
    for row in events:
        latch = latch_after(script, row["step"])
        assert row["n_eroded"] == np.count_nonzero(latch)
        assert row["n_deleted"] == np.count_nonzero(latch == 2)
    pieces = _ranks(size, directory, script)
    if size == 4:  # one column of the box each, so the event of step 6 spares rank 0
        assert [list(piece["elements"]) for piece in pieces] == [[0, 1], [2, 3], [4, 5], [6, 7]]
    _check(reference, pieces)
    _check_closure(reference, *pieces)
    _check_exchanges(pieces, script)
    if check is not None:
        check(pieces)


def test_a_block_crushed_at_the_cut_matches_serial_under_the_real_guard(box):
    """The criterion on ``det F`` makes the cells at the cut pressure-only and the inversion guard
    deletes them, on both ranks, with no scripted latch."""
    directory, serial = box
    reference = serial("crush")
    latches = np.array([reference["history"][f"{s}/eroded"] for s in range(1, STEPS + 1)])
    print("latches by step", latches.tolist())
    for element in (2, 4):  # on either side of the cut
        assert (latches[:, element] == 1).any() and latches[-1, element] == 2
    assert sum(event["n_distortion"] for event in reference["events"]) >= 2
    assert sum(event["n_inverted"] for event in reference["events"]) >= 2
    pieces = _ranks(2, directory, "crush")
    _check(reference, pieces)
    _check_closure(reference, *pieces)


@pytest.mark.parametrize(("script", "reads"), [("staggered", [10]), ("guard", [4, 10])])
def test_what_one_rank_meets_alone_changes_no_result(box, script, reads):
    """Rank 0 finds a drifted mass in the first event that removes mass, so both restate every
    node; the buffers of rank 1 overflow, so it reads its new elements and its changed nodes in
    full."""
    directory, serial = box
    pieces = _ranks(2, directory, script, "one_sided")
    _check(serial(script), pieces)
    assert pieces[0]["full"] == [(True, True), (False, False)]
    assert pieces[1]["full"] == [(False, True), (False, False)]
    assert pieces[0]["reads"] == [] and pieces[1]["reads"] == reads


def test_a_ledger_that_counts_shared_nodes_twice_misses_the_serial_one(box):
    directory, serial = box
    pieces = _ranks(2, directory, "staggered", "ghosts_counted")
    error = _ledger_error(serial("staggered"), pieces[0]["rows"])
    print("ledger error", error)
    assert error > 1e3 * RTOL


@pytest.mark.parametrize(
    ("script", "fault"),
    [("staggered", "no_count"), ("staggered", "no_mass"), ("handover", "no_phase_count")],
)
def test_an_event_without_a_sum_over_the_ranks_misses_the_serial_run(box, script, fault):
    directory, serial = box
    worst, name = _worst(serial(script), _ranks(2, directory, script, fault, 12))
    print("largest ratio to the tolerance", worst, name)
    assert worst > 1e3


def test_a_collapse_without_a_minimum_over_the_ranks_misses_the_serial_step(box):
    """The run ends with the step of the collapse: ranks with different steps cannot go on."""
    directory, serial = box
    expected = serial("collapse")["dt_base"][3]
    pieces = _ranks(2, directory, "collapse", "no_min", 4)
    alone = [piece["dt_base"][3] for piece in pieces]
    print("regrown step", expected, "alone", alone)
    assert alone[0] > 1.01 * expected
    np.testing.assert_allclose(alone[1], expected, rtol=RTOL)


@pytest.mark.parametrize(
    ("script", "fault", "message", "finished"),
    [
        ("one_rank", "fail_in_check", "local criterion failure", 1),
        ("one_rank", "fail_in_event", "local failure inside the event", 5),
        ("guard", "fail_in_event", "local failure inside the event", 5),
    ],
)
def test_a_failure_inside_the_pass_on_one_rank_ends_every_rank(
    box, script, fault, message, finished
):
    directory, _ = box
    results = _ranks(2, directory, script, fault)
    assert results[0] == results[1]
    text, steps = results[0]
    assert "rank 1" in text and message in text
    assert steps == finished


@pytest.mark.parametrize("script", ["quiet", "kept_quiet"])
def test_a_step_without_an_event_adds_one_status_check_and_no_exchange(box, script):
    directory, _ = box
    quiet, off = (_ranks(2, directory, name)[0] for name in (script, "off"))
    rows = [step % LOG_INTERVAL == 0 for step in range(1, STEPS + 1)]
    added = np.array(quiet["checks"]) - np.array(off["checks"])
    np.testing.assert_array_equal(added, 1 + np.array(rows, dtype=int))
    assert {"Mass", "live element count"} <= quiet["assemblies"][0].keys()
    assert not {"Mass", "live element count"} & off["assemblies"][0].keys()
    for with_erosion, without in zip(quiet["assemblies"], off["assemblies"], strict=True):
        assert {name: with_erosion[name] for name in without} == without
        assert with_erosion["Mass"] == 0
        assert with_erosion["live element count"] == 1  # at the start
        # Exchanged in mode compression_only alone.
        assert with_erosion.get("phase-live element count") == (0 if script in KEPT else None)


@pytest.mark.parametrize(("script", "latches"), [("shell", {0, 1}), ("kept_shell", {0, 1, 2})])
def test_the_expanding_shell_demo_with_its_erosion_block_matches_serial_on_four_ranks(
    tmp_path, script, latches
):
    write_mesh(tmp_path, "shell")
    (reference,) = _ranks(1, tmp_path, script)
    pieces = _ranks(4, tmp_path, script)
    for piece in pieces:
        (state,) = (v for k, v in piece["history"].items() if k.endswith("/eroded"))
        assert set(np.unique(state)) == latches
    _check(reference, pieces)
    if script in KEPT:
        _check_closure(reference, *pieces)
