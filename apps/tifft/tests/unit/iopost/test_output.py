"""``IOPost.Output``: folder handling, homogenized time histories, npz dumps,
von Mises measures and the secant stiffness from stress/strain increments.
"""

import os

import numpy as np
import pytest
import taichi as ti

from tifft.IOPost.output import Output

_VOIGT_IJ = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


@pytest.fixture
def output_obj(tmp_path):
    return Output(10, (4, 4, 4), output_folder=str(tmp_path / "out"), sim_name="test")


def _uniform_fields(dims, stress, strain, damage):
    stress_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=dims)
    strain_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=dims)
    damage_field = ti.field(dtype=ti.f64, shape=dims)
    stress_field.from_numpy(np.broadcast_to(stress, (*dims, 3, 3)).copy())
    strain_field.from_numpy(np.broadcast_to(strain, (*dims, 3, 3)).copy())
    damage_field.fill(damage)
    return stress_field, strain_field, damage_field


def _isotropic_stress(lam, mu, strain):
    return lam * np.trace(strain) * np.eye(3) + 2.0 * mu * strain


def test_construction_creates_folder_and_zeroed_histories(tmp_path):
    folder = tmp_path / "new_output"
    output = Output(5, (4, 6, 8), output_folder=str(folder), sim_name="test")
    assert os.path.isdir(folder)
    assert (output.steps, output.dims, output.Nvoxels) == (5, (4, 6, 8), 4 * 6 * 8)
    assert output.stress_out.shape == output.strain_out.shape == output.D_out.shape == (5,)
    for i in range(5):
        assert np.all(output.stress_out[i].to_numpy() == 0.0)
        assert np.all(output.strain_out[i].to_numpy() == 0.0)
        assert output.D_out[i] == 0.0


def test_non_empty_folder_is_cleared_only_with_delete_files(tmp_path):
    folder = tmp_path / "busy"
    folder.mkdir()
    dummy = folder / "dummy.txt"
    dummy.write_text("test")
    with pytest.raises(ValueError, match="output folder is not empty"):
        Output(5, (4, 4, 4), output_folder=str(folder), delete_files=False)
    Output(5, (4, 4, 4), output_folder=str(folder), delete_files=None)
    assert dummy.read_text() == "test"
    Output(5, (4, 4, 4), output_folder=str(folder), delete_files=True)
    assert not dummy.exists()


def test_homogenize_writes_only_the_given_time_slot(output_obj):
    fields = _uniform_fields(output_obj.dims, np.eye(3) * 10.0, np.eye(3) * 0.1, 0.25)
    output_obj.homogenize(3, *fields)
    np.testing.assert_allclose(output_obj.stress_out[3].to_numpy(), np.eye(3) * 10.0, atol=1e-10)
    np.testing.assert_allclose(output_obj.strain_out[3].to_numpy(), np.eye(3) * 0.1, atol=1e-10)
    assert output_obj.D_out[3] == pytest.approx(0.25, abs=1e-10)
    assert np.all(output_obj.stress_out[0].to_numpy() == 0.0)


def test_homogenize_tensor_and_scalar_are_lattice_means(output_obj):
    dims = output_obj.dims
    tensor = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 6.0]])
    tensor_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=dims)
    tensor_field.from_numpy(np.broadcast_to(tensor, (*dims, 3, 3)).copy())
    np.testing.assert_allclose(output_obj.homogenize_tensor(tensor_field), tensor, atol=1e-10)

    ramp = np.add.outer(np.add.outer(np.arange(dims[0]), np.arange(dims[1])), np.arange(dims[2]))
    scalar_field = ti.field(dtype=ti.f64, shape=dims)
    scalar_field.from_numpy(ramp.astype(np.float64))
    assert output_obj.homogenize_scalar(scalar_field) == pytest.approx(ramp.mean(), abs=1e-10)


def test_dump_fields_and_single_field_write_npz(output_obj):
    dims = output_obj.dims
    fields = _uniform_fields(dims, np.eye(3) * 100.0, np.eye(3) * 0.01, 0.5)
    output_obj.dump_fields(*fields, 0)
    data = np.load(f"{output_obj.output_folder}/test_t0.npz")
    assert data["stress"].shape == (*dims, 3, 3)
    assert data["strain"].shape == (*dims, 3, 3)
    np.testing.assert_allclose(data["damage"], np.full(dims, 0.5))

    field = ti.field(dtype=ti.f64, shape=dims)
    field.fill(42.0)
    output_obj.dump_single_field(field, "temperature", 0)
    data = np.load(f"{output_obj.output_folder}/test_t0_temperature.npz")
    np.testing.assert_allclose(data["field"], np.full(dims, 42.0), atol=1e-10)


@pytest.mark.parametrize(
    ("stress", "expected"),
    [
        ([[0.0, 100.0, 0.0], [100.0, 0.0, 0.0], [0.0, 0.0, 0.0]], np.sqrt(3.0) * 100.0),
        (np.eye(3) * 100.0, 0.0),
        ([[100.0, 50.0, 0.0], [50.0, 100.0, 0.0], [0.0, 0.0, 50.0]], 100.0),
    ],
)
def test_get_mises_stress(output_obj, stress, expected):
    mises_stress, _ = output_obj.get_mises(np.asarray(stress), np.zeros((3, 3)))
    assert mises_stress == pytest.approx(expected, abs=1e-8)


def test_stiffness_tensor_recovers_isotropic_lame_moduli(output_obj):
    """Uniaxial and shear probes give C_1111 = lam + 2 mu, C_1122 = lam, C_1212 = mu."""
    lam, mu, e0 = 60.0, 80.0, 1e-3
    zero = np.zeros((3, 3))
    for (i, j), slot, expected in [
        ((0, 0), (0, 0, 0, 0), lam + 2.0 * mu),
        ((1, 1), (0, 0, 1, 1), lam),
        ((0, 1), (0, 1, 0, 1), mu),
    ]:
        eps = np.zeros((3, 3))
        eps[i, j] = eps[j, i] = e0 if i == j else e0 / 2.0
        C = output_obj.calculate_stiffness_tensor(zero, _isotropic_stress(lam, mu, eps), zero, eps)
        assert C.shape == (3, 3, 3, 3)
        assert np.all(np.isfinite(C))
        assert C[slot] == pytest.approx(expected, rel=1e-10)


def test_stiffness_tensor_is_a_consistent_voigt_projection(output_obj):
    """The rank-1 Voigt stiffness maps the strain increment back onto the stress increment."""
    rng = np.random.default_rng(42)
    zero = np.zeros((3, 3))
    for _ in range(10):
        A = rng.standard_normal((3, 3))
        deps = 0.5 * (A + A.T) * 1e-3 + np.eye(3) * 1e-4
        B = rng.standard_normal((3, 3))
        dsig = 0.5 * (B + B.T)
        C = output_obj.calculate_stiffness_tensor(zero, dsig, zero, deps)
        sigma_v = np.array([dsig[i, j] for (i, j) in _VOIGT_IJ])
        eps_v = np.array([deps[i, j] * (1.0 if i == j else 2.0) for (i, j) in _VOIGT_IJ])
        C_voigt = np.array([[C[i, j, k, l] for (k, l) in _VOIGT_IJ] for (i, j) in _VOIGT_IJ])
        assert np.max(np.abs(C_voigt @ eps_v - sigma_v)) < 1e-10
