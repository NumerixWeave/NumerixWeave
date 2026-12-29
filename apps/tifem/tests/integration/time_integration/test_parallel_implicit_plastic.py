"""Plastic and porous cards on several ranks against the serial run of the same deck.

The far face of the body of ``parallel_implicit`` is pulled, let back and pulled again on three
loopback ranks, quasi-static and (plastic cards) with Newmark, with both forms of the tangent.
Displacement, velocity, acceleration, reaction, stress, strain and the plastic history of every step
equal those of the serial run. So does the tangent action at a further yielding step. A local
return that fails on one rank only is cut back on every rank.
"""

import re

import numpy as np
import pytest
from _helpers.parallel_implicit import (
    capped_program,
    check,
    gathered,
    implicit_program,
    launch,
)

RTOL = 1.0e-9
"""The solves end at 1e-11 of the first residual; a factor of 100 is left for the conditioning of
the distorted mesh and of the plastic tangent."""
GTN_RTOL = 1.0e-9
"""The local GTN return ends at 1e-12 of the flow stress in its own system of two unknowns, and
its solves end at 1e-9 of the first residual."""

CYCLE = [[0.0, 0.0], [0.5, 0.03], [0.75, 0.027], [1.0, 0.04]]
"""Load in two steps to one percent of the length of the body, ten times the yield strain, unload by
a strain of about the yield strain, so without plastic flow at most points, and reload."""
CYCLED = {"cycle": CYCLE, "steps": 4, "force": (0.0, 0.0, 0.0)}
SMALL = {"formulation": "small_strain"}
DYNAMIC = {"analysis": "implicit_dynamic"}
QUADRATURE = {"tangent": "quadrature"}
EXACT = {"mechanics": {"tl_tangent": "exact"}, "solver": {"linear_solver": "bicgstab"}}
CONSISTENT = {"mechanics": {"tl_tangent": "consistent"}, "solver": {"linear_solver": "bicgstab"}}
HOURGLASS = {"hourglass": "deviatoric_fluctuation"}
LOOSE = {"solver": {"rtol": 1.0e-9, "atol": 1.0e-11}}

CASES = [
    pytest.param("hex8", {**SMALL, "law": "plastic"}, id="hex8-small"),
    pytest.param("hex8", {**SMALL, **HOURGLASS, "law": "plastic"}, id="hex8-hourglass"),
    pytest.param("hex8", {**QUADRATURE, "law": "swift_voce"}, id="hex8-quadrature"),
    pytest.param("hex20", {**SMALL, **QUADRATURE, "law": "voce"}, id="hex20-small-quadrature"),
    pytest.param("tet4", {**CONSISTENT, "law": "viscoplastic"}, id="tet4-consistent"),
    pytest.param(
        "tet10",
        {**EXACT, **QUADRATURE, "law": "johnson_cook"},
        id="tet10-exact-quadrature",
    ),
    pytest.param("hex8", {**DYNAMIC, "law": "viscoplastic"}, id="dynamic-hex8"),
    pytest.param(
        "tet10",
        {**DYNAMIC, **SMALL, **QUADRATURE, "law": "viscoplastic"},
        id="dynamic-tet10-small-quadrature",
    ),
    pytest.param("tet4", {**DYNAMIC, **CONSISTENT, "law": "plastic"}, id="dynamic-tet4-consistent"),
    pytest.param("hex8", {**LOOSE, "law": "gtn"}, id="gtn-hex8"),
    pytest.param(
        "tet4",
        {
            **QUADRATURE,
            "mechanics": {"tl_tangent": "consistent"},
            "solver": {**LOOSE["solver"], "linear_solver": "bicgstab"},
            "law": "gtn",
        },
        id="gtn-tet4-consistent-quadrature",
    ),
]


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("kernels")


@pytest.mark.parametrize(("family", "options"), CASES)
def test_ranks_reproduce_the_load_cycle(tmp_path, cache, family, options):
    options = {**CYCLED, **options}
    rtol = GTN_RTOL if options["law"] == "gtn" else RTOL
    (serial,) = launch(cache, 1, implicit_program, tmp_path, family, options)
    parts = launch(cache, 3, implicit_program, tmp_path, family, options)
    check(serial, parts, rtol)

    # Points on both sides of a cut yield, and some unload elastically. (In dynamics the inertia
    # carries the flow on.)
    peeq = [[part["history"][f"{step}/PEEQ"] for part in parts] for step in range(1, 5)]
    assert sum((values > 0.0).any() for values in peeq[1]) >= 2
    if options.get("analysis") != "implicit_dynamic":
        assert any(
            ((after == before) & (before > 0.0)).any()
            for before, after in zip(peeq[1], peeq[2], strict=True)
        )
    assert gathered(parts, "4/PEEQ").max() > gathered(parts, "3/PEEQ").max()

    _check_the_further_step(serial, parts, rtol, options)


def _check_the_further_step(serial, parts, rtol, options):
    """``K v`` at a step in which points of every rank yield, the nodes of the cut included."""
    assert min(part["seam"]["yielding"] for part in parts) > 0.5
    order = np.concatenate([part["ids"] for part in parts])
    for name in ("action", "quotient", "unsummed"):
        expected = serial["seam"]["action" if name == "unsummed" else name]
        value = np.empty_like(expected)
        value[order] = np.concatenate([part["seam"][name] for part in parts])
        error = np.abs(value - expected).max() / np.abs(expected).max()
        if name == "unsummed":
            # Without the sums over the cut the action is far off, so the bound means something.
            assert error > 1.0e3 * rtol
            break
        # The difference of two forces over 2e-7 loses seven digits.
        assert error <= (rtol if name == "action" else 1.0e-6), name
        if name == "action":
            action = value
        else:
            quotient = value
    consistent = options.get("mechanics", {}).get("tl_tangent") == "consistent"
    if consistent or options.get("formulation") == "small_strain":
        # These tangents are the derivative of the residual, up to the step of the difference.
        assert np.abs(action - quotient).max() <= 1.0e-4 * np.abs(quotient).max()


def test_one_rank_gives_the_bits_of_the_serial_run(tmp_path, cache):
    options = {**CYCLED, "law": "viscoplastic"}
    (serial,) = launch(cache, 1, implicit_program, tmp_path, "hex8", options)
    options["decomposition"] = "centroid_slab"
    (single,) = launch(cache, 1, implicit_program, tmp_path, "hex8", options)
    for key, expected in serial["history"].items():
        if key.endswith("/step"):
            assert single["history"][key] == expected
        else:
            np.testing.assert_array_equal(single["history"][key], expected, err_msg=key)


LIMIT = 3.0e-3
"""The first step brings a plastic strain of up to 2.3e-3, 0 and 3.6e-3 on the three ranks; its halves
stay below."""


def test_a_return_map_that_fails_on_one_rank_is_cut_on_all(tmp_path, cache):
    """The law of the card has no return beyond a plastic strain increment, which the first load
    step exceeds in one piece only. The serial run meets the same failure and the same cuts."""
    options = {**CYCLED, **SMALL}
    (serial,) = launch(cache, 1, capped_program, tmp_path, "hex8", options, LIMIT)
    parts = launch(cache, 3, capped_program, tmp_path, "hex8", options, LIMIT)
    check(serial, parts, RTOL)
    cuts = [serial["history"][f"{step}/step"]["cuts"] for step in range(1, 5)]
    assert cuts[0] == 1
    assert [parts[0]["history"][f"{step}/step"]["cuts"] for step in range(1, 5)] == cuts
    # Every rank reports the count of all ranks, though the points of one failed.
    counts, texts = zip(*[part["failed"][0] for part in parts], strict=True)
    assert sorted(count > 0 for count in counts) == [False, False, True]
    assert len(set(texts)) == 1
    assert int(re.match(r"\d+", texts[0]).group()) == sum(counts) == serial["failed"][0][0]


@pytest.mark.parametrize(
    ("family", "options"),
    [
        ("tet4", {**DYNAMIC, "law": "viscoplastic"}),
        ("hex8", {**LOOSE, "law": "gtn"}),
    ],
    ids=["dynamic", "gtn"],
)
def test_a_flag_on_one_rank_rejects_the_step_on_all(tmp_path, cache, family, options):
    """The flag of the return map, or the GTN flag of the accepted state, is raised by hand on
    rank 1 in the first attempt. Displacement, velocity, acceleration, stress and the plastic history
    start again from the last step, as in a serial run whose first attempt is rejected."""
    options = {**CYCLED, **options}
    rtol = GTN_RTOL if options["law"] == "gtn" else RTOL
    (serial,) = launch(cache, 1, _cut_program, tmp_path, family, options)
    parts = launch(cache, 3, _cut_program, tmp_path, family, options)
    assert serial["history"]["1/step"]["cuts"] == 1
    assert {part["history"]["1/step"]["cuts"] for part in parts} == {1}
    # The rejected attempt of the serial run made its own choice of a start.
    starts = {tuple(part["starts"]) for part in parts}
    assert len(starts) == 1
    for part in (serial, *parts):
        part["starts"] = []
    check(serial, parts, rtol)


def _cut_program(ctx, directory, family, options):
    return implicit_program(ctx, directory, family, options, fail_first=True)
