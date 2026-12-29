"""Decomposed quasi-static and Newmark runs against the serial run of the same deck.

Every element family runs on three loopback ranks of a distorted mesh, with St.
Venant-Kirchhoff, small-strain and hyperelastic cards, hourglass control, both tangents and the
admitted Krylov methods and preconditioners. The owned rows of the displacement, velocity,
acceleration and reaction and the stresses and strains of every step equal those of the serial
run. The solves end at 1e-11 of the first residual, and the comparison allows 1e-9 of the largest
value of a field, for the conditioning of the distorted mesh.
"""

from functools import partial
from pathlib import Path

import numpy as np
import pytest
from _helpers.parallel_implicit import (
    PULL,
    STEPS,
    broken_program,
    check,
    implicit_program,
    stiffness_program,
    worst,
)
from _helpers.rank_launch import launch

from tidist.testing import RankFailure

RTOL = 1.0e-9
SMALL = {"formulation": "small_strain"}
DYNAMIC = {"analysis": "implicit_dynamic"}
HOURGLASS = {"hourglass": "deviatoric_fluctuation"}


def _solver(linear_solver, preconditioner):
    return {"solver": {"linear_solver": linear_solver, "preconditioner": preconditioner}}


@pytest.fixture(scope="module")
def ranks(tmp_path_factory):
    """``launch`` with one cache of compiled kernels for the file."""
    return partial(launch, tmp_path_factory.mktemp("kernels"))


def _check(serial, parts):
    check(serial, parts, RTOL)


CASES = [
    pytest.param("hex8", {}, id="hex8"),
    pytest.param("hex8", {**SMALL, **_solver("minres", "none")}, id="hex8-small-minres"),
    pytest.param("hex8", {**HOURGLASS, **_solver("cg", "diagonal")}, id="hex8-hourglass"),
    pytest.param(
        "hex8",
        {**HOURGLASS, **SMALL, "hourglass_tangent": "factored"},
        id="hex8-hourglass-small-factored",
    ),
    pytest.param(
        "hex8",
        {"law": "hgo", "tangent": "quadrature", **_solver("gmres", "block_jacobi")},
        id="hex8-hgo-quadrature",
    ),
    pytest.param("hex20", {}, id="hex20"),
    pytest.param("hex20", {**SMALL, "tangent": "quadrature"}, id="hex20-small-quadrature"),
    pytest.param(
        "tet4", {"law": "neo_hookean", **_solver("fgmres", "diagonal")}, id="tet4-neo-hookean"
    ),
    pytest.param(
        "tet4",
        {"law": "stvenant_kirchhoff", **_solver("gmres_fused", "block_jacobi")},
        id="tet4-hyperelastic-svk",
    ),
    pytest.param("tet10", _solver("bicgstab", "diagonal"), id="tet10"),
    pytest.param("tet10", SMALL, id="tet10-small"),
    pytest.param("hex8", {**DYNAMIC, "initial_velocity": True}, id="dynamic-hex8"),
    pytest.param(
        "hex8", {**DYNAMIC, **HOURGLASS, "pulled": "velocity"}, id="dynamic-hex8-hourglass"
    ),
    pytest.param("hex20", {**DYNAMIC, **SMALL}, id="dynamic-hex20-small"),
    pytest.param(
        "tet4",
        {**DYNAMIC, "law": "neo_hookean", **_solver("gmres", "diagonal")},
        id="dynamic-tet4-neo-hookean",
    ),
    pytest.param(
        "tet10", {**DYNAMIC, "pulled": "velocity", "tangent": "quadrature"}, id="dynamic-tet10"
    ),
]


@pytest.mark.parametrize(("family", "options"), CASES)
def test_ranks_reproduce_the_serial_run(tmp_path, ranks, family, options):
    (serial,) = ranks(1, implicit_program, tmp_path, family, options)
    parts = ranks(3, implicit_program, tmp_path, family, options)
    _check(serial, parts)
    pulled = serial["history"][f"{STEPS}/Displacement"][:, 0].max()
    assert pulled >= PULL * (1.0 - 1.0e-6)


@pytest.mark.parametrize("options", [{"pulled": "free"}, {**DYNAMIC, "pulled": "free"}])
@pytest.mark.parametrize("decomposition", ["centroid_slab", "recursive_bisection"])
def test_a_rank_without_conditions_takes_part(tmp_path, ranks, options, decomposition):
    """Only the nodes at ``x = 0`` are held, so one rank of two or three has no condition."""
    (serial,) = ranks(1, implicit_program, tmp_path, "hex8", options)
    count = 2 if decomposition == "centroid_slab" else 3
    options = {**options, "decomposition": decomposition}
    parts = ranks(count, implicit_program, tmp_path, "hex8", options)
    _check(serial, parts)


@pytest.mark.parametrize("options", [{}, {**DYNAMIC, "pulled": "velocity"}])
def test_one_rank_gives_the_bits_of_the_serial_run(tmp_path, ranks, options):
    (serial,) = ranks(1, implicit_program, tmp_path, "hex8", options)
    options = {**options, "decomposition": "centroid_slab"}
    (single,) = ranks(1, implicit_program, tmp_path, "hex8", options)
    for key, expected in serial["history"].items():
        if key.endswith("/step"):
            assert single["history"][key] == expected
        else:
            np.testing.assert_array_equal(single["history"][key], expected, err_msg=key)
    files = sorted(Path(serial["output"]).rglob("displacement.npy"))
    assert len(files) == STEPS
    for path in files:
        other = Path(single["output"]) / path.relative_to(serial["output"])
        np.testing.assert_array_equal(np.load(other), np.load(path))


def test_missing_sums_miss_the_serial_run(tmp_path, ranks):
    options = {**DYNAMIC, **SMALL, **_solver("gmres", "none")}
    (serial,) = ranks(1, implicit_program, tmp_path, "hex8", options)
    program = _unsummed_program
    parts = ranks(3, program, tmp_path, "hex8", options)
    assert worst(serial, parts, RTOL) > 1.0e3


def _unsummed_program(ctx, directory, family, options):
    return implicit_program(ctx, directory, family, options, unsummed=True)


def _cut_program(ctx, directory, family, options):
    return implicit_program(ctx, directory, family, options, fail_first=True)


@pytest.mark.parametrize("options", [{}, {**DYNAMIC, "initial_velocity": True}])
def test_a_trial_that_fails_on_one_rank_is_cut_on_all(tmp_path, ranks, options):
    """The rolled-back step is repeated in two halves, as in a serial run whose first attempt is
    rejected: displacement, velocity, acceleration and loads start again from the last step."""
    (serial,) = ranks(1, _cut_program, tmp_path, "tet4", options)
    parts = ranks(3, _cut_program, tmp_path, "tet4", options)
    assert serial["history"]["1/step"]["cuts"] == 1
    assert {part["history"]["1/step"]["cuts"] for part in parts} == {1}
    # The rejected attempt of the serial run made its own choice of a start.
    starts = {tuple(part["starts"]) for part in parts}
    assert len(starts) == 1 and serial["starts"][-len(*starts) :] == list(*starts)
    for part in (serial, *parts):
        part["starts"] = []
    _check(serial, parts)


def test_the_newton_start_is_chosen_alike(tmp_path, ranks):
    """A force on one node of a light body: at the first step the predictor differs from the last
    displacement on the rank that owns the node only, and every rank leaves the predictor, which
    inverts an element."""
    options = {**DYNAMIC, "pulled": "free", "density": 1.0e-5}
    (serial,) = ranks(1, implicit_program, tmp_path, "hex8", options)
    parts = ranks(3, implicit_program, tmp_path, "hex8", options)
    moving = [np.abs(part["history"]["0/Acceleration"]).max() > 0.0 for part in parts]
    assert sum(moving) == 1
    assert serial["starts"][0] is True
    _check(serial, parts)


PUSHED = {"time": {"cutback": {"enabled": False}}, "pulled": "free", "push": 2.0}
"""The nodes at ``x = 0`` advance by more than the length of their elements in each step, and the
rest of the body follows them."""


@pytest.mark.parametrize(("family", "law"), [("hex8", "isotropic"), ("tet4", "neo_hookean")])
def test_a_load_step_may_be_longer_than_an_element(tmp_path, ranks, family, law):
    """With the new boundary values alone the elements at ``x = 0`` are inverted. The predicted
    start is valid, so the step is solved whole, as in a serial run."""
    options = {**PUSHED, "law": law}
    (serial,) = ranks(1, implicit_program, tmp_path, family, options)
    parts = ranks(3, implicit_program, tmp_path, family, options)
    assert min(part["refused"] for part in parts) > 0
    _check(serial, parts)


def test_the_newmark_predictor_is_kept_when_the_last_displacement_inverts(tmp_path, ranks):
    """A light body moves with its driven nodes. The last displacement with these nodes at their
    new place is inverted, the predictor is not."""
    velocity = [
        {"region": "all", "components": ["x"], "value": PUSHED["push"] / 0.08},
        {"region": "all", "components": ["y"], "value": 0.0, "gradient": [0.3, 0.0, 0.1]},
    ]
    options = {**DYNAMIC, **PUSHED, "density": 1.0e-5, "force": (0.0, 0.0, 0.0)}
    options["initial_velocity"] = velocity
    (serial,) = ranks(1, implicit_program, tmp_path, "hex8", options)
    parts = ranks(3, implicit_program, tmp_path, "hex8", options)
    assert serial["starts"][0] is False
    assert min(part["refused"] for part in parts) > 0
    _check(serial, parts)


def test_the_line_search_shortens_a_step_that_inverts_an_element(tmp_path, ranks):
    """The first full Newton step under a large force on one node inverts an element. Half of it
    does not, and Newton converges in the uncut step, as in a serial run."""
    options = {
        "law": "neo_hookean",
        "pulled": "free",
        "force": (-600.0, -600.0, 0.0),
        "time": {"cutback": {"enabled": False}},
        # The second step has no new load and starts converged.
        "solver": {"load_predictor": "none", "atol": 1.0e-8},
    }
    (serial,) = ranks(1, implicit_program, tmp_path, "hex8", options)
    parts = ranks(3, implicit_program, tmp_path, "hex8", options)
    assert [part["refused"] for part in parts] == [1, 1, 1]
    assert serial["backtracks"][0] == 1 and {part["backtracks"][0] for part in parts} == {1}
    _check(serial, parts)


@pytest.mark.parametrize("dt", [0.04, 0.0004])
@pytest.mark.parametrize("hourglass", ["none", "deviatoric_fluctuation"])
def test_the_factored_blocks_are_those_of_the_effective_stiffness(tmp_path, ranks, dt, hourglass):
    """``L L^T`` of every held node, a node of three ranks included, against the dense
    ``diag_3(K + M / (beta dt^2))`` with unit rows at the constrained components."""
    options = {**DYNAMIC, **SMALL, "hourglass": hourglass}
    ((K, mass, mask),) = ranks(1, stiffness_program, tmp_path, "hex8", options)
    options["time"] = {"total": STEPS * dt, "dt": dt}
    parts = ranks(3, implicit_program, tmp_path, "hex8", options)
    assert len(set.intersection(*(set(part["held"].tolist()) for part in parts))) > 0
    for part in parts:
        shift = part["mass_factor"]
        assert shift == pytest.approx(1.0 / (0.25 * dt * dt), rel=1.0e-12)
        for node, L in zip(part["held"], part["factor"], strict=True):
            block = K[3 * node : 3 * node + 3, 3 * node : 3 * node + 3] + shift * mass[
                node
            ] * np.eye(3)
            for c in np.flatnonzero(mask[node]):
                block[c, :] = block[:, c] = 0.0
                block[c, c] = 1.0
            L = np.tril(L)
            assert np.abs(L @ L.T - block).max() <= 1.0e-10 * np.abs(block).max()
    total = sum(part["mass"].sum() for part in parts)
    assert total == pytest.approx(mass.sum(), rel=1.0e-12)


def test_a_failure_inside_a_solve_ends_the_job(tmp_path, ranks):
    with pytest.raises(RankFailure) as failure:
        ranks(2, broken_program, tmp_path, "tet4", "solve")
    assert "exited with code 1" in failure.value.tracebacks[1]


def test_a_failure_in_the_output_reaches_every_rank(tmp_path, ranks):
    results = ranks(2, broken_program, tmp_path, "tet4", "output")
    for name, message, step in results:
        assert name == "ParallelFailure" and step == 1
        assert "rank 1: " in message and "rank 1 alone" in message
