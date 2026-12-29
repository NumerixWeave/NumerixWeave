"""The slab operator of the linearly implicit concentration solve against a dense matrix.

``H = I - dt ∇·(D ∇·)`` with a cell-wise random ``D`` is applied to every global unit vector;
the owned rows, stacked in rank order, must equal an independently assembled matrix, or its
lifted form ``P H P + (I - P)``. With the exchange of ``D`` left out the rows next to a cut are
wrong, and the columns no longer sum to one: such an operator does not conserve the species.
"""

from __future__ import annotations

import numpy as np
import pytest
from dense_boundary_reference import (
    assemble_dense_variable_helmholtz,
    face_kinds,
    numpy_g_and_mask,
)
from tipf_kks_implicit_programs import rank_c_operator_cases
from tipf_slab_programs import ti_init_kwargs

from tidist.testing import run_ranks

_N = ("neumann", None)
_P = ("periodic", None)


def _faces(x_min, x_max, y, z=None) -> dict:
    faces = {"x_min": x_min, "x_max": x_max, "y_min": y, "y_max": y}
    return faces if z is None else {**faces, "z_min": z, "z_max": z}


#: name -> (global shape, face policy, coefficient, lifted). (4, 5) at R = 3 has slabs of 2, 1
#: and 1 planes.
CASES = {
    "2d_neumann": ((7, 5), _faces(_N, _N, _N), 0.35, False),
    "2d_periodic": ((4, 5), _faces(_P, _P, _P), 0.8, False),
    "2d_dirichlet_lifted": (
        (7, 5),
        _faces(("dirichlet", [0.4]), _N, _P),
        0.35,
        True,
    ),
    "3d_neumann_periodic_z": ((5, 4, 3), _faces(_N, _N, _N, _P), 0.5, False),
}


def _diffusivity(shape: tuple[int, ...]) -> np.ndarray:
    return 10.0 ** np.random.default_rng(11).uniform(-2.0, 0.0, shape)


def _reference(name: str) -> np.ndarray:
    shape, faces, coeff, lifted = CASES[name]
    matrix = assemble_dense_variable_helmholtz(_diffusivity(shape), 0.5, coeff, face_kinds(faces))
    if not lifted:
        return matrix
    _, free = numpy_g_and_mask(shape, 1, faces)
    p = np.diag(free.reshape(-1).astype(np.float64))
    return p @ matrix @ p + np.eye(len(matrix)) - p


def _matrices(ranks: int, stale: bool) -> dict[str, tuple[np.ndarray, list[dict]]]:
    cases = [(*case, _diffusivity(case[0])) for case in CASES.values()]
    results = run_ranks(
        ranks,
        rank_c_operator_cases,
        cases,
        stale,
        ti_init_kwargs=ti_init_kwargs("f64"),
        timeout=600,
    )
    return {
        name: (np.concatenate([r[k]["columns"] for r in results], axis=0), [r[k] for r in results])
        for k, name in enumerate(CASES)
    }


@pytest.mark.parametrize("ranks", [2, pytest.param(3, marks=pytest.mark.slow)])
def test_operator_equals_the_dense_matrix(ranks: int) -> None:
    for name, (matrix, per_rank) in _matrices(ranks, stale=False).items():
        np.testing.assert_allclose(matrix, _reference(name), rtol=0, atol=1e-12, err_msg=name)
        np.testing.assert_allclose(matrix, matrix.T, rtol=0, atol=1e-13, err_msg=name)
        for r in per_rank:
            assert r["padding_kept"], name
            assert r["operand_refreshes"] == matrix.shape[1], name
            assert r["coefficient_refreshes"] == 1, name
        if not CASES[name][3]:
            np.testing.assert_allclose(matrix.sum(axis=0), 1.0, rtol=0, atol=1e-13, err_msg=name)


def test_a_coefficient_without_its_exchange_is_wrong_at_the_cut() -> None:
    for name, (matrix, per_rank) in _matrices(2, stale=True).items():
        shape, faces, _, lifted = CASES[name]
        error = np.abs(matrix - _reference(name)).max(axis=1).reshape(shape)
        cut = per_rank[1]["start"]
        planes = error.reshape(shape[0], -1).max(axis=1)
        assert planes[cut - 1] > 1e-3 and planes[cut] > 1e-3, name
        if faces["x_min"][0] != "periodic":
            assert np.delete(planes, [cut - 1, cut]).max() <= 1e-12, name
        if not lifted:
            assert np.abs(matrix.sum(axis=0) - 1.0).max() > 1e-4, name
