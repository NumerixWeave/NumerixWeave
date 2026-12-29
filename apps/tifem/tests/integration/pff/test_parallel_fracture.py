"""Decomposed quasi-static phase-field fracture against the serial run of the same deck.

The staggered runs of three loopback ranks equal the serial ones on every element family, for AT1,
AT2 and PF-CZM cards, the drives with one phase field, the tension/compression splits, both ways
to keep the damage irreversible and every damage solver.

Counts. The ranks agree on every count. The Newton iterations of every pass, the passes and the
cut-backs are also those of the serial run: a wrong tangent at a shared node shows in the Newton
iterations long before it shows in the converged fields. The iterations inside a damage solve are
not compared with the serial run, because PDAS-CG and FISTA estimate the scale of the operator
from a vector that depends on the partition, and round-off changes when a long CG solve ends.

Tolerances. The solves end far below the bound of 1e-10 of a field's largest value. The KKT
conditions hold to :data:`KKT_TOL` of the terms that cancel in the residual: the damage solvers
end at 1e-12 and the passes when the damage moves by less than 1e-7, but the shear drive undoes
the degradation of a stress with the damage of the pass before. FISTA ends at 1e-6 of its step
residual, whatever the config asks for, which is the residual over the largest eigenvalue. The
conditions are not checked for the linear history solve (``cg``), which clamps its result to the
bounds and does not solve the bounded problem.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from _helpers.parallel_fracture import (
    AT1,
    AT2,
    CZM,
    NODAL,
    SPALL_CZM,
    SPALL_ZHANG,
    STEPS,
    failing_program,
    fracture_program,
    launch,
)

from tidist.testing import RankFailure

RTOL = 1.0e-10
KKT_TOL = 1.0e-6
FISTA_KKT_TOL = 1.0e-4
TL = {"formulation": "total_lagrangian"}
HISTORY = {"approach": "history"}


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("kernels")


def _steps(run):
    return range(1, sum(key.endswith("/step") for key in run["history"]) + 1)


def _gathered(parts, key):
    """The rows of ``key`` in global order: owned nodes, or elements."""
    ids = "ids" if key.partition("/")[2] in NODAL else "elements"
    rows = np.concatenate([part["history"][key] for part in parts])
    order = np.concatenate([part[ids] for part in parts])
    assert np.array_equal(np.sort(order), np.arange(len(order)))
    out = np.empty_like(rows)
    out[order] = rows
    return out


def _worst(serial, parts):
    """The largest difference of any field and step over its bound, with the field's name."""
    worst = (0.0, None)
    largest = max(abs(serial["history"][f"{step}/energy"]) for step in _steps(serial))
    for key, expected in serial["history"].items():
        if key.endswith("/step"):
            continue
        if key.endswith("/energy"):
            energies = {part["history"][key] for part in parts}
            assert len(energies) == 1
            worst = max(worst, (abs(energies.pop() - expected) / (RTOL * largest), key))
            continue
        value = _gathered(parts, key)
        assert np.isfinite(value).all(), key
        # At the solution the damage residual is zero but for round-off and the bounds; it is
        # compared on the scale of the terms that cancel in it.
        scale = serial["history"][key.replace("residual", "action")]
        worst = max(worst, (np.abs(value - expected).max() / (RTOL * np.abs(scale).max()), key))
    return worst


def _check_kkt(parts, tol, moves_back):
    """The damage never falls. Its residual is zero where the damage is free, not negative where the
    last step holds it and not positive at full damage. The step back holds some of it when the
    drive ``moves_back`` with the load."""
    previous = np.zeros_like(_gathered(parts, "1/Phi"))
    for step in _steps(parts[0]):
        phi = _gathered(parts, f"{step}/Phi")
        residual = _gathered(parts, f"{step}/residual")
        bound = tol * np.abs(_gathered(parts, f"{step}/action")).max()
        assert (phi >= previous).all() and phi.max() <= 1.0
        # A solver leaves damage at a bound to its tolerance.
        above, below = phi > previous + 1.0e-8, phi < 1.0 - 1.0e-8
        assert np.abs(residual[above & below]).max(initial=0.0) <= bound
        assert residual[~above & below].min(initial=0.0) >= -bound
        assert residual[above & ~below].max(initial=0.0) <= bound
        if step == STEPS - 1:
            assert (above & below).any() and phi.max() > 0.1
        elif step == STEPS:
            assert not moves_back or not above.all()
        previous = phi


def _check(serial, parts, same_newton=True):
    for step in _steps(serial):
        records = [part["history"][f"{step}/step"] for part in parts]
        assert records == [records[0]] * len(records)
        expected = serial["history"][f"{step}/step"]
        assert records[0]["converged"] and expected["converged"]
        assert len(records[0]["changes"]) == len(expected["changes"])
        print("step", step, "damage iterations", records[0]["inner"], expected["inner"])
        if same_newton:
            assert records[0]["newton"] == expected["newton"]
        assert records[0]["cuts"] == expected["cuts"]
    assert {part["ghost_ulp"] for part in parts} == {0}
    worst, key = _worst(serial, parts)
    print("largest ratio to the tolerance", worst, key)
    assert worst <= 1.0, key


CASES = [
    pytest.param({"params": CZM}, id="hex8-czm-pdas-cg"),
    pytest.param(
        {**TL, "params": AT1, "phi": {"type": "pdas_vi", "inner_method": "gmres"}},
        id="hex8-large-strain-at1-pdas-vi-gmres",
    ),
    pytest.param(
        {
            **HISTORY,
            "pf_type": "spectral",
            "degradation": "spectral",
            "phi": {"type": "cg"},
            "solver": {"preconditioner": "diagonal"},
        },
        id="hex8-spectral-at2-history-cg",
    ),
    pytest.param(
        {
            **HISTORY,
            "pf_type": "modal_amor",
            "degradation": "modal_amor",
            "params": {**AT2, "dev_degradation_beta": 2.0},
            "phi": {"type": "hybrid"},
            "cut": "recursive_bisection",
        },
        id="hex8-modal-amor-at2-history-hybrid",
    ),
    pytest.param({"family": "hex20", "params": AT1}, id="hex20-at1-pdas-cg"),
    pytest.param(
        {
            **HISTORY,
            "family": "hex20",
            "pf_type": "spall",
            "params": SPALL_ZHANG,
            "phi": {"type": "pdas_vi", "inner_method": "minres"},
        },
        id="hex20-zhang-spall-history-pdas-vi-minres",
    ),
    pytest.param(
        {
            **TL,
            "family": "tet4",
            "pf_type": "spall",
            "params": SPALL_CZM,
            "phi": {"type": "pdas_vi"},
        },
        id="tet4-large-strain-czm-spall-pdas-vi-cg",
    ),
    pytest.param(
        {"family": "tet10", "params": {**AT1, "Gc": 12.0}, "phi": {"type": "fista"}},
        id="tet10-at1-fista",
    ),
    pytest.param(
        {**TL, **HISTORY, "family": "tet10", "phi": {"type": "cg"}},
        id="tet10-large-strain-at2-history-cg",
    ),
]


@pytest.mark.parametrize("options", CASES)
def test_ranks_reproduce_the_serial_run(tmp_path, cache, options):
    options = dict(options)
    decomposition = options.pop("cut", "centroid_slab")
    (serial,) = launch(cache, 1, fracture_program, tmp_path, options)
    options["decomposition"] = decomposition
    parts = launch(cache, 3, fracture_program, tmp_path, options)
    _check(serial, parts)
    solver = options.get("phi", {}).get("type")
    if solver != "cg":
        moves_back = options.get("approach") != "history"
        _check_kkt(parts, FISTA_KKT_TOL if solver == "fista" else KKT_TOL, moves_back)
    metadata = json.loads((tmp_path / "out" / "run_metadata.json").read_text(encoding="utf-8"))
    assert "parallel.decomposition" in metadata["experimental_options"]


def test_the_coarse_correction_follows_the_damage(tmp_path, cache):
    """The tangent changes with the damage in every pass, also in small strain, and the coarse
    inverse of block Jacobi with it. A stale one would cost iterations and not change the result,
    so their number is counted: at least one for every pass whose Newton solve iterates.

    The serial run has another preconditioner, so its Krylov solves end at another place inside
    the tolerance, and in the elastic step back Newton may have an iteration less. The Newton
    iterations are therefore not compared, and both runs solve to 1e-12 of the first residual. At
    1e-10 the difference of the ends shows in the small stress after the step back.
    """
    tight = {"rtol": 1.0e-12}
    options = {"params": AT1, "solver": {**tight, "preconditioner": "block_jacobi"}}
    (serial,) = launch(cache, 1, fracture_program, tmp_path, options)
    options["solver"] = {**tight, "preconditioner": "block_jacobi_coarse"}
    parts = launch(cache, 3, fracture_program, tmp_path, options)
    _check(serial, parts, same_newton=False)
    records = [parts[0]["history"][f"{step}/step"]["newton"] for step in _steps(serial)]
    passes = sum(count > 0 for record in records for count in record)
    assert {part["coarse_inverses"] for part in parts} == {parts[0]["coarse_inverses"]}
    assert parts[0]["coarse_inverses"] >= passes > STEPS


def test_one_rank_gives_the_bits_of_the_serial_run(tmp_path, cache):
    options = {"params": AT1}
    (serial,) = launch(cache, 1, fracture_program, tmp_path, options)
    options["decomposition"] = "recursive_bisection"
    (single,) = launch(cache, 1, fracture_program, tmp_path, options)
    for key, expected in serial["history"].items():
        np.testing.assert_array_equal(single["history"][key], expected, err_msg=key)
    for name in ("displacement", "phi"):
        files = sorted(Path(serial["output"]).rglob(f"{name}.npy"))
        assert len(files) == STEPS
        for path in files:
            other = Path(single["output"]) / path.relative_to(serial["output"])
            np.testing.assert_array_equal(np.load(other), np.load(path))


def test_missing_sums_of_the_damage_show(tmp_path, cache):
    options = {**HISTORY, "phi": {"type": "cg", "maxiter": 100}}
    options["damage"] = {"max_stagger": 3, "on_stagger_failure": "accept_last"}
    (serial,) = launch(cache, 1, fracture_program, tmp_path, options)
    parts = launch(cache, 3, fracture_program, tmp_path, options, True)
    assert _worst(serial, parts)[0] > 1.0e3


def test_a_failed_stagger_is_rolled_back_on_all_ranks(tmp_path, cache):
    """The first Newton solve of the whole step needs four iterations and may take three. The
    passes go on and damage the body before the step is given up. Every rank restores the damage
    and its history and takes the step in two halves, as a serial run."""
    options = {**TL, **HISTORY, "path": ((0.0, 0.0), (1.0, 0.3)), "solver": {"maxiter": 3}}
    (serial,) = launch(cache, 1, fracture_program, tmp_path, options)
    parts = launch(cache, 3, fracture_program, tmp_path, options)
    for run in (serial, *parts):
        assert run["history"]["1/step"]["cuts"] == 1 and len(run["attempts"]) > 1
        (start, failed), (again, _) = run["attempts"][:2]
        assert np.abs(failed - start).max() > 0.1
        np.testing.assert_array_equal(again, start)
    _check(serial, parts)


def test_a_phase_solve_that_fails_stops_every_rank_with_one_error(tmp_path, cache):
    """The damage solver may take one iteration, and its retry two. The error is the same on
    every rank, and the damage is that of the start of the solve, ghosts included."""
    options = {"params": AT1, "phi": {"maxiter": 1}}
    results = launch(cache, 3, failing_program, tmp_path, options)
    for name, message, start, phi in results:
        assert name == "ParallelFailure" and message == results[0][1]
        assert "rank 0: Phi box solve did not converge on its retry" in message
        np.testing.assert_array_equal(phi, start)


def test_a_stagger_that_does_not_end_stops_every_rank(tmp_path, cache):
    options = {"params": AT1, "damage": {"max_stagger": 2}}
    results = launch(cache, 3, failing_program, tmp_path, options)
    assert len({result[1] for result in results}) == 1
    assert "PF stagger did not converge in 2 iterations" in results[0][1]


def test_a_failure_of_one_rank_inside_the_stagger_ends_the_job(tmp_path, cache):
    with pytest.raises(RankFailure) as failure:
        launch(cache, 2, failing_program, tmp_path, {"params": AT1}, True)
    assert "exited with code 1" in failure.value.tracebacks[1]
