"""One x-slab IMEX step (MINRES over loopback ranks) against dense elimination and serial.

Each case runs :class:`~tipf.parallel.imex.SlabIMEXIntegrator` on R = 2 and R = 3 ranks,
and rank 0 also runs the serial :class:`~tipf.integrators.IMEXIntegrator` on the same data.
The references are dense NumPy matrices assembled independently of tipf
(:mod:`dense_boundary_reference`):

- lifted Dirichlet: ``Hg``, the projected right-hand side ``P(b - Hg)``, the recovered state
  and the stopping rule, at the existing lifted fixture's tolerances (rtol 1e-9, atol
  1e-10), with unequal Dirichlet values and an interior rank without constrained cells,
  width-one slabs beside a nonzero remote Dirichlet plane, mixed periodic/Dirichlet axes,
  and a changed coefficient between steps (``Hg`` recomputed only then);
- periodic Fourier modes decay by exactly ``1/λ``; a constant is the Neumann null mode of
  the Laplacian, so it is preserved, and a constant forcing adds ``dt·r``;
- a zero right-hand side converges in zero iterations with no relative residual; a rank
  whose own right-hand side is zero while another rank carries the forcing gets the dense
  solution;
- a solve that cannot meet its tolerance in ``maxiter`` iterations raises the same error on
  every rank and leaves the state unchanged; recorded instead, its reported residual is the
  dense true residual of the lifted system at its iterate.

The R = 3 parametrisations carry the ``slow`` marker; R = 2 stays in the default run.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from dense_boundary_reference import (
    assemble_dense_helmholtz,
    dense_dirichlet_elimination,
    face_kinds,
    numpy_g_and_mask,
)
from tipf_imex_slab_programs import rank_imex_cases
from tipf_slab_programs import ti_init_kwargs

from tidist.testing import run_ranks

_N = ("neumann", None)
_P = ("periodic", None)
STIFF = 0.75
RTOL_LIFT, ATOL_LIFT = 1.0e-9, 1.0e-10


def _uniform(kind: tuple[str, None], ndim: int) -> dict:
    names = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")[: 2 * ndim]
    return dict.fromkeys(names, kind)


def _random(shape, seed):
    return np.random.default_rng(seed).standard_normal(shape)


def _fourier(shape, modes):
    grids = np.meshgrid(*(np.arange(n, dtype=np.float64) for n in shape), indexing="ij")
    phase = sum(2.0 * math.pi * m * g / n for m, g, n in zip(modes, grids, shape, strict=True))
    eigen = sum(4.0 * math.sin(math.pi * m / n) ** 2 for m, n in zip(modes, shape, strict=True))
    return np.cos(phase), eigen


_FOURIER_2D, _EIG_2D = _fourier((8, 6), (1, 2))
_FOURIER_3D, _EIG_3D = _fourier((6, 4, 5), (1, 1, 2))
_ZERO_LEFT = _random((7, 5), 11)
_ZERO_LEFT[:4] = 0.0  # zero on every plane rank 0 owns at R = 2 and at R = 3

LIFTED = {
    # At R = 3 the slabs are 3, 2, 2 planes: rank 1 owns no constrained cell.
    "dirichlet_x_interior_rank": (
        (7, 5),
        {"x_min": ("dirichlet", [1.25]), "x_max": ("dirichlet", [-0.5]), "y_min": _N, "y_max": _N},
        [0.4, 0.4, 0.7],
    ),
    # At R = 3 the slabs are 2, 1, 1 planes: a nonzero Dirichlet plane next to a remote free
    # row, so that row's right-hand side needs the exchanged g.
    "width1_dirichlet": (
        (4, 5),
        {"x_min": ("dirichlet", [1.0]), "x_max": ("dirichlet", [0.6]), "y_min": _P, "y_max": _P},
        [0.5, 0.9],
    ),
    "mixed_axes_3d": (
        (5, 4, 3),
        {
            "x_min": _P,
            "x_max": _P,
            "y_min": ("dirichlet", [0.3]),
            "y_max": ("dirichlet", [0.7]),
            "z_min": _N,
            "z_max": _N,
        },
        [0.4, 0.6],
    ),
}

PLAIN = {
    "fourier_2d": ((8, 6), _uniform(_P, 2), _FOURIER_2D, None, [0.7]),
    "fourier_3d": ((6, 4, 5), _uniform(_P, 3), _FOURIER_3D, None, [0.3]),
    "neumann_constant_mode": ((7, 4), _uniform(_N, 2), np.full((7, 4), 0.6), None, [0.9]),
    "constant_forcing": (
        (5, 4, 3),
        _uniform(_N, 3),
        np.full((5, 4, 3), 0.3),
        np.full((5, 4, 3), 0.2),
        [0.5],
    ),
    "zero_rhs": ((6, 4), _uniform(_P, 2), np.zeros((6, 4)), None, [1.0]),
    "zero_local_rhs": ((7, 5), _uniform(_N, 2), _ZERO_LEFT, 0.5 * _ZERO_LEFT[:, ::-1], [0.6]),
}


def _cases() -> tuple[list[str], list[tuple]]:
    names, cases = [], []
    for name, (shape, faces, dts) in LIFTED.items():
        seed = sum(map(ord, name))
        args = (shape, faces, _random(shape, seed), _random(shape, seed + 1), dts, STIFF)
        names.append(name)
        cases.append((args, {}))
    for name, (shape, faces, phi, rate, dts) in PLAIN.items():
        names.append(name)
        cases.append(((shape, faces, phi, rate, dts, STIFF), {}))
    failing = LIFTED["dirichlet_x_interior_rank"]
    for name, raise_it in (("maxiter_raise", True), ("maxiter_record", False)):
        shape, faces, _dts = failing
        args = (shape, faces, _random(shape, 1), _random(shape, 2), [0.4], STIFF)
        kwargs = {
            "rtol": 1e-16,
            "atol": 0.0,
            "maxiter": 2,
            "raise_on_nonconvergence": raise_it,
            "serial": False,
        }
        names.append(name)
        cases.append((args, kwargs))
    return names, cases


#: R = 2 is the default-run case; R = 3 is marked slow.
RANKS = [2, pytest.param(3, marks=pytest.mark.slow)]

_RESULTS: dict[int, dict[str, list[dict]]] = {}


@pytest.fixture(scope="module")
def solved():
    def get(ranks: int) -> dict[str, list[dict]]:
        if ranks not in _RESULTS:
            names, cases = _cases()
            results = run_ranks(
                ranks,
                rank_imex_cases,
                cases,
                ti_init_kwargs=ti_init_kwargs("f64"),
                timeout=600,
            )
            _RESULTS[ranks] = {name: [r[i] for r in results] for i, name in enumerate(names)}
        return _RESULTS[ranks]

    yield get
    _RESULTS.clear()


def _stack(per_rank: list[dict], step: int, key: str) -> np.ndarray:
    return np.concatenate([p["steps"][step][key] for p in per_rank], axis=0)


def _same_on_every_rank(per_rank: list[dict], step: int, key: str) -> object:
    values = [p["steps"][step][key] for p in per_rank]
    assert all(v == values[0] for v in values), (key, values)
    return values[0]


@pytest.mark.parametrize("ranks", RANKS)
@pytest.mark.parametrize("name", list(LIFTED))
def test_lifted_step_matches_dense_elimination(name: str, ranks: int, solved) -> None:
    shape, faces, dts = LIFTED[name]
    per_rank = solved(ranks)[name]
    seed = sum(map(ord, name))
    phi, rate = _random(shape, seed), _random(shape, seed + 1)
    g, free = numpy_g_and_mask(shape, 1, faces)
    g_flat, free_flat = g.reshape(-1), free.reshape(-1)
    state = np.where(free == 0, g, phi).reshape(-1)  # the initial writeback
    serial = per_rank[0]["serial"]["steps"]
    previous_coeff = None
    refreshes = 0
    for k, dt in enumerate(dts):
        coeff = dt * STIFF
        refreshes += coeff != previous_coeff
        previous_coeff = coeff
        h_mat = assemble_dense_helmholtz(shape, 1.0, coeff, face_kinds(faces))
        b = state + dt * rate.reshape(-1)
        hg = h_mat @ g_flat
        projected = free_flat * (b - hg)
        state = dense_dirichlet_elimination(h_mat, b, free_flat, g_flat)

        np.testing.assert_allclose(
            _stack(per_rank, k, "hg").reshape(-1), hg, rtol=RTOL_LIFT, atol=ATOL_LIFT
        )
        np.testing.assert_allclose(
            _stack(per_rank, k, "rhs").reshape(-1), projected, rtol=RTOL_LIFT, atol=ATOL_LIFT
        )
        actual = _stack(per_rank, k, "state").reshape(-1)
        np.testing.assert_allclose(actual, state, rtol=RTOL_LIFT, atol=ATOL_LIFT)
        constrained = free_flat == 0
        np.testing.assert_array_equal(actual[constrained], g_flat[constrained])

        # At this tolerance the residual sits at the rounding floor of forming b' - A w, so
        # only the stopping rule is checked here; the maxiter test compares the reported
        # residual with the dense one where it is far above rounding.
        reported = _same_on_every_rank(per_rank, k, "residual")
        rhs_norm = _same_on_every_rank(per_rank, k, "rhs_norm")
        assert rhs_norm == pytest.approx(np.linalg.norm(projected), rel=1e-12)
        assert reported <= max(1e-16, 1e-13 * rhs_norm) * (1 + 1e-6)
        free_rows = free_flat == 1
        reduced = h_mat[np.ix_(free_rows, free_rows)] @ state[free_rows] - (
            b[free_rows] - h_mat[np.ix_(free_rows, ~free_rows)] @ g_flat[~free_rows]
        )
        assert np.linalg.norm(reduced) <= 1e-8 * (np.linalg.norm(b) + 1.0)

        # Hg is recomputed only when the coefficient changes.
        assert _same_on_every_rank(per_rank, k, "lift_refreshes") == refreshes
        # Against the serial integrator: decomposition only (f64 rtol 1e-10).
        np.testing.assert_allclose(
            actual, serial[k]["state"].reshape(-1), rtol=1e-10, atol=1e-10 * np.abs(state).max()
        )
        iters = _same_on_every_rank(per_rank, k, "iters")
        assert abs(iters - serial[k]["iters"]) <= 1, (iters, serial[k]["iters"])
        assert _same_on_every_rank(per_rank, k, "status") == 0


@pytest.mark.parametrize("ranks", RANKS)
def test_periodic_fourier_modes_decay_by_their_eigenvalue(ranks: int, solved) -> None:
    for name, eigen in (("fourier_2d", _EIG_2D), ("fourier_3d", _EIG_3D)):
        _shape, _faces, phi, _rate, (dt,) = PLAIN[name]
        per_rank = solved(ranks)[name]
        expected = phi / (1.0 + dt * STIFF * eigen)
        np.testing.assert_allclose(_stack(per_rank, 0, "state"), expected, rtol=0, atol=1e-11)


@pytest.mark.parametrize("ranks", RANKS)
def test_neumann_constant_mode_and_constant_forcing(ranks: int, solved) -> None:
    per_rank = solved(ranks)["neumann_constant_mode"]
    np.testing.assert_allclose(_stack(per_rank, 0, "state"), 0.6, rtol=0, atol=1e-14)
    per_rank = solved(ranks)["constant_forcing"]
    np.testing.assert_allclose(_stack(per_rank, 0, "state"), 0.3 + 0.5 * 0.2, rtol=0, atol=1e-14)


@pytest.mark.parametrize("ranks", RANKS)
def test_zero_rhs_converges_without_iterating(ranks: int, solved) -> None:
    per_rank = solved(ranks)["zero_rhs"]
    assert _same_on_every_rank(per_rank, 0, "status") == 0
    assert _same_on_every_rank(per_rank, 0, "iters") == 0
    assert _same_on_every_rank(per_rank, 0, "residual") == 0.0
    assert _same_on_every_rank(per_rank, 0, "rhs_norm") == 0.0
    assert _same_on_every_rank(per_rank, 0, "relative") is None
    assert np.all(_stack(per_rank, 0, "state") == 0.0)


@pytest.mark.parametrize("ranks", RANKS)
def test_rank_with_zero_local_rhs_gets_the_dense_solution(ranks: int, solved) -> None:
    shape, faces, phi, rate, (dt,) = PLAIN["zero_local_rhs"]
    per_rank = solved(ranks)["zero_local_rhs"]
    assert per_rank[0]["stop"] <= 4  # rank 0's whole right-hand side is zero
    assert np.all(per_rank[0]["steps"][0]["rhs"] == 0.0)
    h_mat = assemble_dense_helmholtz(shape, 1.0, dt * STIFF, face_kinds(faces))
    expected = np.linalg.solve(h_mat, (phi + dt * rate).reshape(-1)).reshape(shape)
    actual = _stack(per_rank, 0, "state")
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(actual[: per_rank[0]["stop"]])) > 1e-3  # the coupling reached rank 0


@pytest.mark.parametrize("ranks", RANKS)
def test_maxiter_failure_is_raised_on_every_rank(ranks: int, solved) -> None:
    shape, faces, _dts = LIFTED["dirichlet_x_interior_rank"]
    g, free = numpy_g_and_mask(shape, 1, faces)
    before = np.where(free == 0, g, _random(shape, 1))

    raised = solved(ranks)["maxiter_raise"]
    errors = [p["error"] for p in raised]
    assert all(e == errors[0] for e in errors), errors
    assert errors[0]["type"] == "RuntimeError"
    assert "status=1" in errors[0]["message"] and "iters=2" in errors[0]["message"]
    np.testing.assert_array_equal(
        np.concatenate([p["state_after_error"] for p in raised], axis=0), before
    )

    recorded = solved(ranks)["maxiter_record"]
    assert all("error" not in p for p in recorded)
    assert _same_on_every_rank(recorded, 0, "status") == 1
    assert _same_on_every_rank(recorded, 0, "iters") == 2
    np.testing.assert_array_equal(_stack(recorded, 0, "state"), before)

    # The reported residual is the true residual of the solved lifted system at the
    # two-iteration iterate, recomputed densely (far above rounding here).
    dt = 0.4
    g_flat, free_flat = g.reshape(-1), free.reshape(-1).astype(np.float64)
    h_mat = assemble_dense_helmholtz(shape, 1.0, dt * STIFF, face_kinds(faces))
    b = before.reshape(-1) + dt * _random(shape, 2).reshape(-1)
    projected = free_flat * (b - h_mat @ g_flat)
    np.testing.assert_allclose(
        _stack(recorded, 0, "rhs").reshape(-1), projected, rtol=RTOL_LIFT, atol=ATOL_LIFT
    )
    p = np.diag(free_flat)
    lifted = p @ h_mat @ p + (np.eye(len(b)) - p)
    w = _stack(recorded, 0, "solution").reshape(-1)
    dense_residual = float(np.linalg.norm(projected - lifted @ w))
    reported = _same_on_every_rank(recorded, 0, "residual")
    assert dense_residual > 1e-3 * np.linalg.norm(projected)
    assert reported == pytest.approx(dense_residual, rel=1e-6)
    assert _same_on_every_rank(recorded, 0, "rhs_norm") == pytest.approx(
        np.linalg.norm(projected), rel=1e-12
    )
