"""The distributed Helmholtz operator of x-slab IMEX against the dense 5/7-point matrix.

Every rank builds its slab, the compiled boundary plan and
:class:`~tipf.parallel.imex.SlabHelmholtzOperator`; the operator is applied to every global
unit vector (each application exchanges the operand's ghost planes), and the owned rows,
stacked in rank order, must equal the independently assembled dense ``H = I + c·(-Δ_h)``
or, lifted, ``P H P + (I - P)``. Cases cover 2-D and 3-D, uneven slabs, an interior rank,
width-one slabs next to a Dirichlet plane, unequal Dirichlet values and mixed
periodic/Dirichlet/Neumann axes. The same runs check linearity, symmetry and positive
energy (every eigenvalue at least 1), the identity on padding rows and one operand
exchange per application. The R = 3 run carries the ``slow`` marker.
"""

from __future__ import annotations

import numpy as np
import pytest
from dense_boundary_reference import assemble_dense_helmholtz, face_kinds, numpy_g_and_mask
from tipf_imex_slab_programs import rank_operator_cases
from tipf_slab_programs import ti_init_kwargs

from tidist.testing import run_ranks


def _faces(**kinds: tuple[str, list[float] | None]) -> dict[str, tuple[str, list[float] | None]]:
    return kinds


_N = ("neumann", None)
_P = ("periodic", None)

#: name -> (global shape, face policy, coefficient, lifted)
CASES = {
    "2d_dirichlet_x_bare": (
        (7, 5),
        _faces(x_min=("dirichlet", [1.25]), x_max=("dirichlet", [-0.5]), y_min=_N, y_max=_N),
        0.35,
        False,
    ),
    "2d_dirichlet_x_lifted": (
        (7, 5),
        _faces(x_min=("dirichlet", [1.25]), x_max=("dirichlet", [-0.5]), y_min=_N, y_max=_N),
        0.35,
        True,
    ),
    "2d_periodic": ((9, 5), _faces(x_min=_P, x_max=_P, y_min=_P, y_max=_P), 0.8, False),
    "3d_mixed_lifted": (
        (5, 4, 3),
        _faces(
            x_min=_P,
            x_max=_P,
            y_min=("dirichlet", [0.3]),
            y_max=("dirichlet", [0.7]),
            z_min=_N,
            z_max=_N,
        ),
        0.5,
        True,
    ),
    # (4, 3, 3) at R = 3: slabs of 2, 1 and 1 planes, the last one a Dirichlet plane.
    "3d_width1_lifted": (
        (4, 3, 3),
        _faces(
            x_min=("dirichlet", [1.0]),
            x_max=("dirichlet", [0.0]),
            y_min=_P,
            y_max=_P,
            z_min=_N,
            z_max=_N,
        ),
        0.6,
        True,
    ),
    "3d_neumann": (
        (5, 4, 3),
        _faces(x_min=_N, x_max=_N, y_min=_N, y_max=_N, z_min=_N, z_max=_N),
        1.2,
        False,
    ),
}


def _reference(shape, faces, coeff, lifted) -> np.ndarray:
    h_mat = assemble_dense_helmholtz(shape, 1.0, coeff, face_kinds(faces))
    if not lifted:
        return h_mat
    _g, free = numpy_g_and_mask(shape, 1, faces)
    p = np.diag(free.reshape(-1).astype(np.float64))
    return p @ h_mat @ p + (np.eye(h_mat.shape[0]) - p)


def _symmetric(faces, lifted) -> bool:
    """Inward Dirichlet reflection makes bare H unsymmetric; the lift removes those rows."""
    return lifted or all(kind != "dirichlet" for kind, _ in faces.values())


@pytest.mark.parametrize("ranks", [2, pytest.param(3, marks=pytest.mark.slow)])
def test_operator_equals_the_dense_matrix_column_by_column(ranks: int) -> None:
    names = list(CASES)
    results = run_ranks(
        ranks,
        rank_operator_cases,
        [CASES[name] for name in names],
        ti_init_kwargs=ti_init_kwargs("f64"),
        timeout=600,
    )
    report = []
    for index, name in enumerate(names):
        shape, faces, coeff, lifted = CASES[name]
        per_rank = [r[index] for r in results]
        assert [p["start"] for p in per_rank] == sorted(p["start"] for p in per_rank)
        assert per_rank[-1]["stop"] == shape[0]
        matrix = np.concatenate([p["columns"] for p in per_rank], axis=0)
        reference = _reference(shape, faces, coeff, lifted)
        diff = float(np.max(np.abs(matrix - reference)))
        report.append(f"{name}: max|A-A_dense|={diff:.1e}")
        np.testing.assert_allclose(matrix, reference, rtol=1e-12, atol=1e-12, err_msg=name)

        for p in per_rank:
            assert p["linearity"] <= 1e-13 * max(p["linearity_scale"], 1.0), name
            # Padding rows (ranks owning fewer than ceil(Nx/R) planes) are identity rows.
            np.testing.assert_array_equal(p["padding_rows"], 3.25)
            # One operand exchange per application.
            assert p["refreshes"] == p["applications"] == np.prod(shape) + 4, name

        if _symmetric(faces, lifted):
            np.testing.assert_allclose(matrix, matrix.T, rtol=0, atol=1e-13, err_msg=name)
            # Positive energy: H = I + c·(SPSD), so every eigenvalue is at least 1.
            assert np.linalg.eigvalsh(0.5 * (matrix + matrix.T)).min() >= 1.0 - 1e-12, name
        if lifted:
            _g, free = numpy_g_and_mask(shape, 1, faces)
            constrained = np.flatnonzero(free.reshape(-1) == 0)
            for c in constrained:
                assert matrix[c, c] == 1.0
                assert np.count_nonzero(matrix[c]) == 1 and np.count_nonzero(matrix[:, c]) == 1
    print(f"\nR={ranks}: " + "; ".join(report))
