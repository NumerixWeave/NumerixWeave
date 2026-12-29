"""Distributed coupled spall and shear damage with an EOS against the serial run.

The decks (``_helpers/parallel_coupled``) are the 3-D expanding-shell demo with erosion off: a
small box torn apart at the plane two ranks share, compared at every step, and the demo's own
shell on a coarse mesh, compared after its last step.

What is compared, and how closely:

- bit for bit: the per-element yield scale, the reference element length, the stable Courant
  number of the start mesh, the two diffusion limits, the number of steps and of damage
  sub-sweeps, and between ranks every step size and the force at every shared node;
- to the round-off of their updates (``_helpers/ghost_copies``): the copies that the ranks
  advance of the displacement, velocity, acceleration and both damages of a shared node;
- within 1e-10 of the serial run (relative, plus 1e-10 of the field's largest value): every
  nodal and Gauss-point field and the step sizes. These cannot be bitwise. The serial run adds
  the element contributions of a node in element order; the owner of a shared node adds its own
  elements first and then the partial sums of its peers, and a floating-point sum depends on
  that order. The rounding reaches ``Phi`` and ``Phi_shear``, their reaction tangents and,
  through the largest tangent, the step.
"""

import numpy as np
import pytest
import taichi as ti
from _helpers.ghost_copies import assert_copies_agree
from _helpers.parallel_coupled import (
    BOX_STEPS,
    CUT,
    ELEMENT,
    FAST_STEPS,
    SHELL_STEPS,
    coupled_program,
    write_mesh,
)

from tidist.testing import run_ranks

RTOL = 1e-10


def _ranks(count, directory, deck, fault=None):
    return run_ranks(
        count,
        coupled_program,
        directory,
        deck,
        fault,
        ti_init_kwargs={"default_fp": ti.f64},
        timeout=1800,
    )


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    """The box's directory and its serial run."""
    directory = tmp_path_factory.mktemp("coupled_box")
    write_mesh(directory, "box")
    ((_, _, reference, controls, _),) = _ranks(1, directory, "box")
    return directory, reference, controls


def _worst(reference, pieces):
    """The largest ``|d - s| / (rtol |s| + rtol max|s|)`` and the record that has it.

    A field whose serial values are all zero must be exactly zero on every rank.
    """
    worst = (0.0, None)
    for nodes, elements, fields, _, _ in pieces:
        assert fields.keys() == reference.keys()
        for name, value in fields.items():
            serial = reference[name][elements if name.split("/")[1] in ELEMENT else nodes]
            assert np.all(np.isfinite(value)), name
            scale = float(np.max(np.abs(reference[name])))
            if scale == 0.0:
                ratio = 0.0 if np.array_equal(value, serial) else np.inf
            else:
                ratio = float(np.max(np.abs(value - serial) / (RTOL * (np.abs(serial) + scale))))
            worst = max(worst, (ratio, name), key=lambda item: item[0])
    return worst


def _check_copies_and_controls(reference, serial, pieces):
    assert_copies_agree(
        reference,
        [(nodes, elements, fields, ulp) for nodes, elements, fields, _, ulp in pieces],
        {"Phi": serial["sweeps"][::2], "Phi_shear": serial["sweeps"][1::2]},
    )
    first = pieces[0][3]
    for nodes, elements, _, controls, _ in pieces:
        for name in ("steps", "h0", "courant", "dt_diff"):
            assert controls[name] == serial[name], name
        # Measured, not the single-element fallback, which takes no stiffness products.
        assert 0.0 < controls["courant"] < np.inf
        assert controls["products"] == first["products"] > 0
        np.testing.assert_array_equal(controls["sweeps"], serial["sweeps"])
        np.testing.assert_array_equal(controls["dt"], first["dt"])
        np.testing.assert_allclose(controls["dt"], serial["dt"], rtol=RTOL, atol=0.0)
        np.testing.assert_array_equal(controls["yield_scale"], serial["yield_scale"][elements])
        for name in ("mass_phi", "mass_phi_shear"):
            np.testing.assert_allclose(
                controls[name], serial[name][nodes], rtol=1e-12, err_msg=name
            )


@pytest.mark.parametrize("size", [2, 3])
def test_box_matches_serial_with_both_damages_growing_at_the_cut(box, size):
    directory, reference, serial = box
    assert serial["steps"] == BOX_STEPS > 20  # two deformed-mesh CFL refreshes
    assert np.ptp(serial["yield_scale"]) > 0.05
    pieces = _ranks(size, directory, "box")
    if size == 2:
        shared = np.intersect1d(pieces[0][0], pieces[1][0])
        assert len(shared) == 6
        points = _box_points()
        np.testing.assert_allclose(points[shared, 0], CUT)
        for name, least in (("Phi", 1e-2), ("Phi_shear", 1e-4)):
            damage = reference[f"{BOX_STEPS}/{name}"]
            print(name, "at the cut", damage[shared], "largest", damage.max())
            assert least < damage[shared].min(), name
            assert damage[shared].min() < 1.0, name
            assert not np.array_equal(damage, reference[f"{BOX_STEPS // 2}/{name}"])
        assert reference[f"{BOX_STEPS}/PEEQ"].max() > 0.0
        assert reference[f"{BOX_STEPS}/E_int_eos"].max() > 0.0
    _check_copies_and_controls(reference, serial, pieces)
    worst, name = _worst(reference, pieces)
    print("largest ratio to the tolerance", worst, name, "sweeps", serial["sweeps"].max())
    assert worst <= 1.0, name


def _box_points():
    from _helpers.parallel_coupled import CELLS, EDGE
    from _helpers.parallel_programs import box_mesh

    return box_mesh(*CELLS, spacing=(EDGE,) * 3)[0]


def test_unpublished_shear_sums_miss_the_serial_run(box):
    """The comparison sees a ghost row of the shear residual left at its partial sum."""
    directory, reference, _ = box
    worst, name = _worst(reference, _ranks(2, directory, "box", "unpublished"))
    print("largest ratio to the tolerance", worst, name)
    assert worst > 1e3


def test_split_sweeps_match_serial(tmp_path):
    """The tangent that splits a sweep is the largest of all ranks: the drive jumps in the cells
    of rank 1 alone, and both ranks run the serial number of sub-sweeps, each with its sums."""
    write_mesh(tmp_path, "fast_box")
    ((_, _, reference, serial, _),) = _ranks(1, tmp_path, "fast_box")
    assert serial["steps"] == FAST_STEPS
    spall, shear = serial["sweeps"][::2], serial["sweeps"][1::2]
    print("sub-sweeps per step: spall", spall, "shear", shear, "dt", serial["dt"])
    assert spall[0] > 1
    pieces = _ranks(2, tmp_path, "fast_box")
    _check_copies_and_controls(reference, serial, pieces)
    worst, name = _worst(reference, pieces)
    print("largest ratio to the tolerance", worst, name)
    assert worst <= 1.0, name
    # After a split update each rank has read the tangent of its own elements. The end of the step
    # replaces it by the largest of all ranks, before anything sizes the next step with it.
    first, second = (piece[3]["tangents"] for piece in pieces)
    print("tangents after the split update", first[0, 0], second[0, 0], "agreed", first[0, 1])
    assert first[0, 0, 0] != second[0, 0, 0]
    np.testing.assert_array_equal(first[:, 1], second[:, 1])
    np.testing.assert_array_equal(first[:, 1], np.maximum(first[:, 0], second[:, 0]))
    np.testing.assert_allclose(first[:, 1], serial["tangents"][:, 1], rtol=RTOL)


def test_a_failure_inside_the_shear_sweep_ends_every_rank(box):
    """The promised shear assembly runs once more on both ranks, so neither waits in it."""
    directory, _, _ = box
    (text, finished, entered), other = _ranks(2, directory, "box", "shear_abort")
    assert other == (text, finished, entered)
    assert "rank 1" in text and "local shear residual failure" in text
    assert entered == finished + 1 > 1


def test_a_refused_shear_promise_ends_every_rank_before_the_assembly(box):
    """Rank 1 fails between its two sweeps: the peer learns of it in the check of the shear
    promise, and no rank enters the shear assembly of that step."""
    directory, _, _ = box
    (text, finished, entered), other = _ranks(2, directory, "box", "shear_rejected")
    assert other == (text, finished, entered)
    assert "rank 1" in text and "local failure before the shear promise" in text
    assert entered == finished > 0


def test_a_nan_drive_on_one_rank_ends_every_rank(box):
    """Only rank 1 meets the NaN; both ranks finish the step's exchanges and raise its report."""
    directory, _, _ = box
    (text, finished, entered), other = _ranks(2, directory, "box", "nan_drive")
    assert other == (text, finished, entered)
    assert "rank 1" in text and "nonfinite" in text and "Phi (Force_phi)" in text
    assert entered == finished > 1


def test_the_expanding_shell_demo_without_erosion_matches_serial_on_four_ranks(tmp_path):
    write_mesh(tmp_path, "shell")
    ((_, _, reference, serial, _),) = _ranks(1, tmp_path, "shell")
    assert serial["steps"] == SHELL_STEPS
    pieces = _ranks(4, tmp_path, "shell")
    _check_copies_and_controls(reference, serial, pieces)
    worst, name = _worst(reference, pieces)
    last = {key: float(np.abs(reference[f"{SHELL_STEPS}/{key}"]).max()) for key in
            ("Velocity", "PEEQ", "Phi", "Phi_shear")}  # fmt: skip
    print("time", serial["dt"].sum(), "largest", last, "ratio to the tolerance", worst, name)
    assert last["Velocity"] > 10.0 and last["PEEQ"] > 0.0
    assert worst <= 1.0, name
