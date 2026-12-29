"""``solver.mechanical.preconditioner: block_jacobi_coarse`` in implicit runs on several ranks.

The rigid-body modes of every rank's piece are added to block Jacobi. The converged steps are
those of the serial run with block Jacobi alone, with fewer Krylov iterations than block Jacobi
takes on the same ranks.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from _helpers.parallel_implicit import check, implicit_config, implicit_program, launch

RTOL = 1.0e-9
"""The solves end at 1e-11 of the first residual whatever the preconditioner; a factor of 100 is
left for the conditioning of the distorted mesh."""
SMALL = {"formulation": "small_strain"}
# A step far above the periods of the body: the stiffness, not the mass, decides the iterations.
DYNAMIC = {"analysis": "implicit_dynamic", "density": 1.0e-3}
CYCLED = {
    "cycle": [[0.0, 0.0], [0.5, 0.03], [1.0, 0.0]],
    "steps": 2,
    "force": (0.0, 0.0, 0.0),
    "law": "viscoplastic",
}


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("kernels")


def _with(options, preconditioner):
    return {
        **options,
        "solver": {**options.get("solver", {}), "preconditioner": preconditioner},
    }


@pytest.mark.parametrize(
    ("family", "options"),
    [
        pytest.param("hex8", {}, id="hex8"),
        pytest.param("hex8", {"law": "neo_hookean"}, id="hex8-hyperelastic"),
        pytest.param("hex8", {**CYCLED, "tangent": "quadrature"}, id="hex8-plastic-quadrature"),
        pytest.param("hex8", {**CYCLED, **SMALL, **DYNAMIC}, id="hex8-plastic-dynamic"),
        pytest.param("tet10", {**DYNAMIC, "pulled": "velocity"}, id="tet10-dynamic"),
        pytest.param("hex20", {**SMALL, "decomposition": "recursive_bisection"}, id="hex20"),
        # On HEX20 GMRES stalls between its restarts, which are at most 100 iterations apart.
        pytest.param("hex8", {**SMALL, "solver": {"linear_solver": "gmres"}}, id="hex8-gmres"),
    ],
)
def test_the_same_steps_with_fewer_iterations(tmp_path, cache, family, options):
    plain = {key: value for key, value in options.items() if key != "decomposition"}
    (serial,) = launch(cache, 1, implicit_program, tmp_path, family, _with(plain, "block_jacobi"))
    counts = {}
    for name in ("block_jacobi", "block_jacobi_coarse"):
        parts = launch(cache, 3, implicit_program, tmp_path, family, _with(options, name))
        check(serial, parts, RTOL)
        assert len({tuple(part["krylov"]) for part in parts}) == 1
        # Per solve: round-off can add a Newton iteration at the end of a step.
        counts[name] = np.mean(parts[0]["krylov"])
    assert counts["block_jacobi_coarse"] < 0.9 * counts["block_jacobi"], counts
    built = {len(part["not_positive"]) for part in parts}
    if options.get("formulation") == "small_strain" and "law" not in options:
        assert built == {1}  # one tangent for the load predictors and all iterates of the run
    else:
        assert built.pop() > 1 and not built


def test_a_softening_gtn_bar_leaves_the_correction_out(tmp_path, cache):
    """A bar in uniaxial strain past its peak: the axial motion of a piece has negative energy.

    The run then goes on with block Jacobi alone and ends every step in the state of the serial
    run. The small force on one node keeps the strain from being uniform,
    which the load predictor would solve exactly.
    """
    options = {
        "bar": True,
        "law": "softening",
        "cycle": [[0.0, 0.0], [1.0, 0.045]],
        "steps": 6,
        "force": (1.0e-3, 0.0, 0.0),
        "solver": {"linear_solver": "gmres", "rtol": 1.0e-9, "atol": 1.0e-11},
    }
    (serial,) = launch(cache, 1, implicit_program, tmp_path, "hex8", _with(options, "block_jacobi"))
    coarse = _with(options, "block_jacobi_coarse")
    parts = launch(cache, 3, implicit_program, tmp_path, "hex8", coarse)
    check(serial, parts, RTOL)
    axial = [serial["history"][f"{step}/Stress"][..., 0].mean() for step in range(1, 7)]
    assert axial[-1] < 0.7 * max(axial)
    flags = [part["not_positive"] for part in parts]
    assert flags[0] == flags[1] == flags[2]
    assert not flags[0][0] and any(flags[0])


def test_a_decomposed_run_on_one_rank(tmp_path, cache):
    """One piece, the whole body, which the held nodes keep from moving as a rigid body: the coarse
    space still removes its softest motions."""
    options = {"decomposition": "centroid_slab"}
    (serial,) = launch(cache, 1, implicit_program, tmp_path, "hex8", _with({}, "block_jacobi"))
    counts = {}
    for name in ("block_jacobi", "block_jacobi_coarse"):
        parts = launch(cache, 1, implicit_program, tmp_path, "hex8", _with(options, name))
        check(serial, parts, RTOL)
        counts[name] = sum(parts[0]["krylov"])
    assert counts["block_jacobi_coarse"] < counts["block_jacobi"], counts


def _rebuilt_program(ctx, directory):
    """How often the coarse inverse was built: in a run, and after each change of the operator."""
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    options = _with({**SMALL, **DYNAMIC, "decomposition": "centroid_slab"}, "block_jacobi_coarse")
    manager = UnifiedSimManager(config=implicit_config(directory, "hex8", **options), context=ctx)
    manager.run()
    precond = manager.components.solvers.nonlinear.preconditioner
    counts = [precond.coarse.assemblies]
    precond.assemble()
    counts.append(precond.coarse.assemblies)
    precond.base.newmark_a1 *= 4.0  # half the time step
    precond.assemble()
    counts.append(precond.coarse.assemblies)
    manager.components.fe_operators["mechanical"].update_operator(None, {"force": True})
    precond.assemble()
    counts.append(precond.coarse.assemblies)
    return counts


def test_the_coarse_inverse_is_built_once_per_operator(tmp_path, cache):
    """The operator of a small-strain Newmark run changes with the time step alone."""
    assert launch(cache, 2, _rebuilt_program, tmp_path) == [[1, 1, 2, 3]] * 2


def _recorded_program(ctx, directory):
    """The run's option list, the warnings of rank 0 and the class of the preconditioner."""
    import warnings

    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    options = _with({**SMALL, "decomposition": "centroid_slab"}, "block_jacobi_coarse")
    config = implicit_config(directory, "hex8", **options)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        manager = UnifiedSimManager(config=config, context=ctx)
    precond = manager.components.solvers.nonlinear.preconditioner
    texts = [str(w.message) for w in caught if "experimental" in type(w.message).__name__.lower()]
    return type(precond).__name__, texts, str(config.output.directory)


def test_the_run_records_the_experimental_choice(tmp_path, cache):
    results = launch(cache, 2, _recorded_program, tmp_path)
    assert {name for name, _, _ in results} == {"PieceDeflatedPreconditioner"}
    path = "solver.mechanical.preconditioner"
    assert [len(texts) for _, texts, _ in results] == [1, 0]
    assert path in results[0][1][0]
    metadata = json.loads((Path(results[0][2]) / "run_metadata.json").read_text())
    assert any(path in entry for entry in metadata["experimental_options"])
