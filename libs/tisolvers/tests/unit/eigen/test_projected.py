"""``ProjectedJacobi``: certified eigenpairs of the projected matrix, fail-closed rejection, the symmetry gate and agreement of local and field storage."""

import numpy as np
import pytest
import taichi as ti

from tisolvers.eigen import ProjectedJacobi

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("scale", [0.0, 1e-150, 1.0, 1e150])
def test_scaled_indefinite_projected_eigenpairs(scale):
    rng = np.random.default_rng(77)
    q, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    matrix = (q * np.array([-3, -3, -1, 0, 0, 1, 1 + 1e-10, 2, 4, 5, 6, 9])) @ q.T * scale
    solver = ProjectedJacobi(12)
    order = ti.field(ti.i32, shape=())
    order[None] = 12
    solver.matrix.from_numpy(matrix)
    solver.solve_device(order)
    assert solver.status[None] == 1
    z = solver.vectors.to_numpy()
    values = solver.values.to_numpy()
    np.testing.assert_allclose(z.T @ z, np.eye(12), atol=1e-12)
    if scale:
        np.testing.assert_allclose(values / scale, np.linalg.eigvalsh(matrix / scale), atol=1e-11)
        np.testing.assert_allclose(matrix / scale @ z, z * (values / scale), atol=1e-11)
    else:
        assert np.all(values == 0)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_projected_matrix_fails_under_fast_math(bad):
    solver = ProjectedJacobi(3)
    order = ti.field(ti.i32, shape=())
    order[None] = 3
    solver.matrix.from_numpy(np.full((3, 3), bad))
    solver.solve_device(order)
    assert solver.status[None] != 1


def test_empty_order_and_sweep_exhaustion_fail():
    solver = ProjectedJacobi(8, sweeps=1, tolerance=1e-15)
    order = ti.field(ti.i32, shape=())
    solver.solve_device(order)
    assert solver.status[None] != 1
    rng = np.random.default_rng(99)
    a = rng.normal(size=(8, 8))
    solver.matrix.from_numpy(a + a.T)
    order[None] = 8
    solver.solve_device(order)
    assert solver.status[None] != 1


def test_nonsymmetric_projected_matrix_rejected():
    solver = ProjectedJacobi(3)
    order = ti.field(ti.i32, shape=())
    order[None] = 3
    a = np.eye(3)
    a[0, 1] = 0.2
    solver.matrix.from_numpy(a)
    solver.solve_device(order)
    assert solver.status[None] != 1


def test_capacity_ninety_six_and_invalid_order_are_certified():
    n = 96
    rng = np.random.default_rng(481)
    a = rng.normal(size=(n, n))
    a = (a + a.T) / 2
    solver = ProjectedJacobi(n)
    order = ti.field(ti.i32, shape=())
    solver.matrix.from_numpy(a)
    order[None] = n
    solver.solve_device(order)
    assert solver.status[None] == 1
    z, values = solver.vectors.to_numpy(), solver.values.to_numpy()
    np.testing.assert_allclose(values, np.linalg.eigvalsh(a), atol=2e-11)
    np.testing.assert_allclose(z.T @ z, np.eye(n), atol=2e-12)
    np.testing.assert_allclose(a @ z, z * values, atol=2e-11)
    order[None] = n + 1
    solver.solve_device(order)
    assert solver.status[None] != 1


def _skewed(n, relative_asymmetry, seed=5):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    symmetric = (q * np.linspace(1.0, 4.0, n)) @ q.T
    skew = np.zeros((n, n))
    skew[0, 1], skew[1, 0] = 0.5, -0.5  # M01 - M10 = relative_asymmetry * max|M|
    return symmetric, symmetric + relative_asymmetry * np.abs(symmetric).max() * skew


def test_symmetry_gate_default_rejects_and_knob_admits_rounding_asymmetry():
    # 5e-12 relative asymmetry: above the default gate (10 * 1e-13), the size
    # rounding in a dense L^T D L projected operator produces.
    symmetric, matrix = _skewed(6, 5e-12)
    order = ti.field(ti.i32, shape=())
    order[None] = 6
    strict = ProjectedJacobi(6)
    assert strict.symmetry_tolerance == pytest.approx(1e-12)
    strict.matrix.from_numpy(matrix)
    strict.solve_device(order)
    assert strict.status[None] == 3
    assert strict.asymmetry[None] == pytest.approx(5e-12, rel=1e-3)

    loose = ProjectedJacobi(6, symmetry_tolerance=1e-10)
    loose.matrix.from_numpy(matrix)
    loose.solve_device(order)
    assert loose.status[None] == 1
    assert loose.asymmetry[None] == pytest.approx(5e-12, rel=1e-3)
    # Jacobi decomposes the symmetric part (M + M^T) / 2 == the unperturbed matrix.
    np.testing.assert_allclose(
        loose.values.to_numpy(), np.linalg.eigvalsh(0.5 * (matrix + matrix.T)), atol=1e-12
    )
    np.testing.assert_allclose(loose.values.to_numpy(), np.linalg.eigvalsh(symmetric), atol=1e-12)


def test_asymmetry_is_a_running_maximum_until_reset():
    order = ti.field(ti.i32, shape=())
    order[None] = 6
    solver = ProjectedJacobi(6, symmetry_tolerance=1e-10)
    for relative in (3e-12, 1e-13):
        solver.matrix.from_numpy(_skewed(6, relative)[1])
        solver.solve_device(order)
    assert solver.asymmetry[None] == pytest.approx(3e-12, rel=1e-3)
    solver.reset_asymmetry()
    solver.solve_device(order)
    assert solver.asymmetry[None] == pytest.approx(1e-13, rel=1e-2)


@pytest.mark.parametrize("bad", [0.0, -1e-12, float("nan"), float("inf")])
def test_symmetry_tolerance_must_be_finite_positive(bad):
    with pytest.raises(ValueError):
        ProjectedJacobi(3, symmetry_tolerance=bad)


def _projected_cases():
    rng = np.random.default_rng(77)
    q, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    spread = (q * np.array([-3, -3, -1, 0, 0, 1, 1 + 1e-10, 2, 4, 5, 6, 9])) @ q.T
    yield "scaled_down", spread * 1e-150, 12
    yield "scaled_up", spread * 1e150, 12
    dense = rng.normal(size=(12, 12))
    yield "dense_symmetric", dense + dense.T, 12
    yield "partial_order", dense + dense.T, 7
    skew = dense + dense.T
    skew[0, 1] += 1e-3
    yield "asymmetric_rejected", skew, 12
    nan = np.eye(12)
    nan[3, 3] = np.nan
    yield "nonfinite", nan, 12
    yield "zero", np.zeros((12, 12)), 12


def _project(matrix, order_value, **options):
    solver = ProjectedJacobi(12, **options)
    order = ti.field(ti.i32, shape=())
    order[None] = order_value
    solver.matrix.from_numpy(matrix)
    solver.solve_device(order)
    return {
        "status": int(solver.status[None]),
        "defect": float(solver.defect[None]),
        "asymmetry": float(solver.asymmetry[None]),
        "values": solver.values.to_numpy(),
        "vectors": solver.vectors.to_numpy(),
    }


@pytest.mark.parametrize(
    "name, matrix, order_value",
    list(_projected_cases()),
    ids=lambda v: v if isinstance(v, str) else "",
)
@pytest.mark.bit_identity
def test_projected_local_and_field_storage_agree_bitwise(name, matrix, order_value):
    local = _project(matrix, order_value)
    fields = _project(matrix, order_value, local=False)
    assert ProjectedJacobi(12).local and not ProjectedJacobi(12, local=False).local
    assert not ProjectedJacobi(17).local  # above LOCAL_CAPACITY
    assert local["status"] == fields["status"]
    assert local["defect"] == fields["defect"]
    assert local["asymmetry"] == fields["asymmetry"]
    np.testing.assert_array_equal(local["vectors"], fields["vectors"])
    if local["status"] == 1:
        np.testing.assert_array_equal(local["values"][:order_value], fields["values"][:order_value])
    expected = {
        "asymmetric_rejected": 3,
        "nonfinite": 3,
        "zero": 1,
    }.get(name, 1)
    assert local["status"] == expected


@pytest.mark.bit_identity
def test_projected_sweep_exit_matches_the_fixed_sweep_schedule():
    rng = np.random.default_rng(5)
    a = rng.normal(size=(12, 12))
    a = a + a.T
    exit_early = _project(a, 12, sweeps=40)
    exhaustive = _project(a, 12, sweeps=400)
    assert exit_early["status"] == exhaustive["status"] == 1
    np.testing.assert_array_equal(exit_early["values"], exhaustive["values"])
    np.testing.assert_array_equal(exit_early["vectors"], exhaustive["vectors"])
    np.testing.assert_allclose(exit_early["values"], np.linalg.eigvalsh(a), atol=1e-12)
