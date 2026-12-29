"""x-slab ``imex_fd`` with GMRES and FGMRES against dense elimination and the serial run.

- One lifted IMEX step per ``dt`` on R = 2 and R = 3 ranks equals the dense Dirichlet
  elimination, with cycles of four columns so each solve restarts several times: a candidate
  accepted or a restart taken from one rank's values would part the ranks. The residual norm
  the stopping rule uses is the global one.
- On one rank the slab step equals the serial one bit for bit, the serial solver reducing
  over a one-rank space.
- A solve cut at two iterations raises the same error on every rank and leaves the state.
- Through the manager, 3-D f64 in check mode, 2-D f64 and 2-D f32 follow the serial run, and
  the allocation records list the solver's basis.

The R = 3 cases carry the ``slow`` marker.
"""

from __future__ import annotations

import numpy as np
import pytest
from dense_boundary_reference import (
    assemble_dense_helmholtz,
    dense_dirichlet_elimination,
    face_kinds,
    numpy_g_and_mask,
)
from tipf_imex_slab_programs import (
    IMEX_SCENARIOS,
    IMEX_STEPS,
    imex_precision,
    rank_imex_cases,
    rank_imex_krylov_compare,
)
from tipf_slab_programs import run_ranks_by_precision, ti_init_kwargs, violation

from tidist.testing import run_ranks

STIFF = 0.75
RESTART = 4
SOLVERS = ("gmres", "fgmres")
RANKS = [2, pytest.param(3, marks=pytest.mark.slow)]
_N, _P = ("neumann", None), ("periodic", None)

LIFTED = {
    # At R = 3 the slabs are 3, 2, 2 planes: rank 1 owns no constrained cell.
    "dirichlet_x": (
        (7, 5),
        {"x_min": ("dirichlet", [1.25]), "x_max": ("dirichlet", [-0.5]), "y_min": _N, "y_max": _N},
        [0.9, 1.7],
    ),
    # At R = 3 the slabs are 2, 1, 1 planes.
    "width1": (
        (4, 5),
        {"x_min": ("dirichlet", [1.0]), "x_max": ("dirichlet", [0.6]), "y_min": _P, "y_max": _P},
        [1.3],
    ),
    "mixed_3d": (
        (5, 4, 3),
        {
            "x_min": _P,
            "x_max": _P,
            "y_min": ("dirichlet", [0.3]),
            "y_max": ("dirichlet", [0.7]),
            "z_min": _N,
            "z_max": _N,
        },
        [1.1],
    ),
}


def _data(name: str) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(sum(map(ord, name)))
    shape = LIFTED[name][0]
    return rng.standard_normal(shape), rng.standard_normal(shape)


def _solve(ranks: int, solver: str) -> list[list[dict]]:
    """Per rank: one result per lifted case, then the solve cut at two iterations."""
    cases = []
    for name, (shape, faces, dts) in LIFTED.items():
        phi, rate = _data(name)
        cases.append(
            ((shape, faces, phi, rate, dts, STIFF), {"solver": solver, "restart": RESTART})
        )
    shape, faces, dts = LIFTED["dirichlet_x"]
    phi, rate = _data("dirichlet_x")
    cut = {"solver": solver, "maxiter": 2, "serial": False}
    cases.append(((shape, faces, phi, rate, dts[:1], STIFF), cut))
    return run_ranks(
        ranks, rank_imex_cases, cases, ti_init_kwargs=ti_init_kwargs("f64"), timeout=600
    )


@pytest.mark.parametrize("ranks", RANKS)
@pytest.mark.parametrize("solver", SOLVERS)
def test_lifted_steps_match_dense_elimination(solver: str, ranks: int) -> None:
    results = _solve(ranks, solver)
    for index, (name, (shape, faces, dts)) in enumerate(LIFTED.items()):
        per_rank = [r[index] for r in results]
        phi, rate = _data(name)
        g, free = numpy_g_and_mask(shape, 1, faces)
        state = np.where(free == 0, g, phi).reshape(-1)
        serial = per_rank[0]["serial"]["steps"]
        for k, dt in enumerate(dts):
            h_mat = assemble_dense_helmholtz(shape, 1.0, dt * STIFF, face_kinds(faces))
            b = state + dt * rate.reshape(-1)
            projected = free.reshape(-1) * (b - h_mat @ g.reshape(-1))
            state = dense_dirichlet_elimination(h_mat, b, free.reshape(-1), g.reshape(-1))
            steps = [p["steps"][k] for p in per_rank]
            actual = np.concatenate([s["state"] for s in steps], axis=0).reshape(-1)
            np.testing.assert_allclose(actual, state, rtol=1e-9, atol=1e-10, err_msg=name)
            for key in ("status", "iters", "residual", "rhs_norm"):
                assert len({s[key] for s in steps}) == 1, (name, k, key)
            assert steps[0]["status"] == 0
            assert steps[0]["iters"] > RESTART, name  # more than one cycle
            assert steps[0]["rhs_norm"] == pytest.approx(np.linalg.norm(projected), rel=1e-12)
            assert abs(steps[0]["iters"] - serial[k]["iters"]) <= RESTART, name

    errors = [r[-1]["error"] for r in results]
    assert all(e == errors[0] for e in errors), errors
    assert errors[0]["type"] == "RuntimeError"
    assert "did not converge" in errors[0]["message"]
    shape, faces, _dts = LIFTED["dirichlet_x"]
    g, free = numpy_g_and_mask(shape, 1, faces)
    np.testing.assert_array_equal(
        np.concatenate([r[-1]["state_after_error"] for r in results], axis=0),
        np.where(free == 0, g, _data("dirichlet_x")[0]),
    )


@pytest.mark.parametrize("solver", SOLVERS)
def test_one_rank_equals_the_serial_step_bit_for_bit(solver: str, bit_identity_env) -> None:
    (cases,) = _solve(1, solver)
    for name, case in zip(LIFTED, cases, strict=False):
        for slab, serial in zip(case["steps"], case["serial"]["steps"], strict=True):
            np.testing.assert_array_equal(slab["state"], serial["state"], err_msg=name)
            for key in ("status", "iters", "residual", "rhs_norm"):
                assert slab[key] == serial[key], (name, key)


@pytest.mark.parametrize("ranks", RANKS)
def test_manager_runs_follow_the_serial_run(ranks: int, tmp_path) -> None:
    names = ["imex_2d_dirichlet_x_f64", "imex_3d_mixed_f64", "imex_2d_mixed_f32"]
    results = run_ranks_by_precision(
        ranks,
        rank_imex_krylov_compare,
        names,
        str(tmp_path),
        list(SOLVERS),
        precision=imex_precision,
        timeout=600,
    )
    for name in names:
        shape, _kinds, ti_type = IMEX_SCENARIOS[name]
        # f32 solves stop at a relative residual of 1e-5, which bounds each step's error.
        rtol = 1.0e-10 if ti_type == "f64" else 1.0e-4
        for solver in SOLVERS:
            key = f"{solver}/{name}"
            serial = results[0]["serial"][key]
            for k in range(IMEX_STEPS):
                dist = np.concatenate([r["slab"][key]["phis"][k] for r in results], axis=0)
                assert violation(dist, serial["phis"][k], rtol) <= 1.0, (key, k)
                solves = [r["slab"][key]["solve"][k] for r in results]
                assert all(s == solves[0] for s in solves), (key, k, solves)
                assert solves[0]["status"] == serial["solve"][k]["status"] == 0
                assert abs(solves[0]["iters"] - serial["solve"][k]["iters"]) <= 1, (key, k)
            owned = [-(-shape[0] // ranks), *shape[1:]]
            # Scalar layouts: GMRES keeps its 21 vectors as components, FGMRES as a leading axis.
            expected = (owned, 21) if solver == "gmres" else ([21, *owned], 1)
            for r in results:
                assert r["buffers"][key][f"imex.{solver}.V"] == expected, key
