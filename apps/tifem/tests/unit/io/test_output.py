"""``tifem.IOPost`` re-exports the tiprpo post-processing classes; ``Output`` homogenises voxel
fields, computes von Mises measures and writes .npz / .vtk dumps."""

import importlib

import numpy as np
import pytest
import taichi as ti

from tifem.IOPost.Output import Output


@pytest.mark.parametrize(
    ("name", "tiprpo_module"),
    [
        ("Output", "tiprpo.post.output_manager"),
        ("FastDumpManager", "tiprpo.post.fast_dump"),
        ("VTUAssembler", "tiprpo.post.mesh.vtu_assembler"),
        ("MeshTopology", "tiprpo.pre.mesh.topology"),
    ],
)
def test_iopost_reexports_tiprpo_objects(name, tiprpo_module):
    import tifem.IOPost as iopost

    assert getattr(iopost, name) is getattr(importlib.import_module(tiprpo_module), name)


def test_iopost_submodule_paths_and_star_import():
    import tifem.IOPost as iopost
    from tifem.IOPost.AssembleVTU import VTUAssembler
    from tifem.IOPost.mesh_topology import MeshTopology
    from tifem.IOPost.Output_New import FastDumpManager
    from tifem.IOPost.vtu_writer import VTUWriter

    assert VTUAssembler is iopost.VTUAssembler
    assert FastDumpManager is iopost.FastDumpManager
    assert MeshTopology is iopost.MeshTopology
    assert VTUWriter is iopost.VTUWriter
    namespace: dict = {}
    exec("from tifem.IOPost import *", namespace)
    expected = {
        "FastDumpManager",
        "MeshTopology",
        "Output",
        "QuadratureTable",
        "SPRMethod",
        "SPRRecovery",
        "VTUAssembler",
        "VTUWriter",
    }
    assert expected <= set(namespace)


def _output(tmp_path, dims=(2, 2, 2), **kwargs) -> Output:
    return Output(steps=5, dims=dims, output_folder=str(tmp_path), delete_files=True, **kwargs)


def test_initialization_zeroes_history(tmp_path):
    output = _output(tmp_path, dims=(5, 5, 5), sim_name="test_sim")
    assert (output.steps, output.dims, output.Nvoxels) == (5, (5, 5, 5), 125)
    assert (output.output_folder, output.sim_name) == (str(tmp_path), "test_sim")
    for t in range(5):
        assert np.allclose(output.stress_out[t].to_numpy(), 0.0)
        assert np.allclose(output.strain_out[t].to_numpy(), 0.0)
        assert output.D_out[t] == 0.0


def test_output_folder_created_or_emptied(tmp_path):
    new_folder = tmp_path / "new_folder"
    _output(new_folder)
    assert new_folder.is_dir()

    existing = tmp_path / "existing"
    existing.mkdir()
    dummy = existing / "dummy.txt"
    dummy.write_text("test")
    _output(existing)
    assert not dummy.exists()


def test_nonempty_folder_without_delete_raises(tmp_path):
    (tmp_path / "dummy.txt").write_text("test")
    with pytest.raises(ValueError, match=r"output folder is not empty.*delete_files=True"):
        Output(steps=5, dims=(2, 2, 2), output_folder=str(tmp_path), delete_files=False)


def test_homogenize_averages_fields(tmp_path):
    dims = (2, 2, 2)
    output = _output(tmp_path, dims=dims)
    stress = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    strain = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    damage = ti.field(ti.f64, shape=dims)

    @ti.kernel
    def fill():
        for i, j, k in ti.ndrange(2, 2, 2):
            val = ti.cast(i + j + k, ti.f64)
            stress[i, j, k] = ti.Matrix.identity(ti.f64, 3) * val
            strain[i, j, k] = ti.Matrix.identity(ti.f64, 3) * val * 0.01
            damage[i, j, k] = val * 0.1

    fill()
    output.homogenize(0, stress, strain, damage)
    # mean of i + j + k over the 2x2x2 grid is 1.5
    np.testing.assert_allclose(
        output.stress_out[0].to_numpy(), 1.5 * np.eye(3), rtol=1e-10, atol=1e-14
    )
    np.testing.assert_allclose(
        output.strain_out[0].to_numpy(), 0.015 * np.eye(3), rtol=1e-10, atol=1e-14
    )
    assert output.D_out[0] == pytest.approx(0.15, rel=1e-10)


def test_homogenize_tensor_and_scalar(tmp_path):
    dims = (3, 3, 3)
    output = _output(tmp_path, dims=dims)
    tensor = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    scalar = ti.field(ti.f64, shape=dims)

    @ti.kernel
    def fill():
        for I in ti.grouped(tensor):
            tensor[I] = ti.Matrix([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
            scalar[I] = 10.0

    fill()
    np.testing.assert_allclose(
        output.homogenize_tensor(0, tensor).to_numpy(), np.diag([1.0, 2.0, 3.0]), rtol=1e-10
    )
    assert output.homogenize_scalar(0, scalar) == pytest.approx(10.0, abs=1e-10)


_GENERAL = np.array([[100.0, 20.0, 0.0], [20.0, 50.0, 0.0], [0.0, 0.0, 25.0]])
_GENERAL_DEV = _GENERAL - np.trace(_GENERAL) / 3 * np.eye(3)


@pytest.mark.parametrize(
    ("stress", "expected"),
    [
        (np.diag([100.0, 0.0, 0.0]), 100.0),
        (np.array([[0.0, 50.0, 0.0], [50.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), np.sqrt(3) * 50.0),
        (100.0 * np.eye(3), 0.0),
        (_GENERAL, np.sqrt(1.5 * np.sum(_GENERAL_DEV**2))),
    ],
    ids=["uniaxial", "pure_shear", "hydrostatic", "general"],
)
def test_get_mises_stress(tmp_path, stress, expected):
    strain = np.array([[0.01, 0.001, 0.0], [0.001, 0.005, 0.0], [0.0, 0.0, 0.003]])
    mises_stress, mises_strain = _output(tmp_path).get_mises(stress, strain)
    assert mises_stress == pytest.approx(expected, rel=1e-10, abs=1e-8)
    assert mises_strain > 0


def test_calculate_stiffness_tensor_is_static_and_finite():
    stress_t = np.array([[100.0, 10.0, 0.0], [10.0, 50.0, 0.0], [0.0, 0.0, 25.0]])
    strain_t = np.array([[0.01, 0.001, 0.0], [0.001, 0.005, 0.0], [0.0, 0.0, 0.003]])
    C = Output.calculate_stiffness_tensor(stress_t, 1.2 * stress_t, strain_t, 1.2 * strain_t)
    assert isinstance(C, np.ndarray)
    assert C.shape == (3, 3, 3, 3)
    assert np.all(np.isfinite(C))


def test_dump_fields_writes_npz(tmp_path):
    dims = (3, 3, 3)
    output = _output(tmp_path, dims=dims, sim_name="dump_test")
    stress = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    strain = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    damage = ti.field(ti.f64, shape=dims)
    stress.fill(100.0)
    damage.fill(0.5)
    output.dump_fields(stress, strain, damage, 1)
    data = np.load(tmp_path / "dump_test_t1.npz")
    assert data["stress"].shape == (3, 3, 3, 3, 3)
    assert data["strain"].shape == (3, 3, 3, 3, 3)
    np.testing.assert_allclose(data["damage"], 0.5)


def test_output2vtk_writes_cell_data(tmp_path):
    output = _output(tmp_path, sim_name="vtk_test")
    stress = np.zeros((2, 2, 2, 3, 3))
    stress[..., 0, 0] = 100.0
    strain = np.zeros((2, 2, 2, 3, 3))
    strain[..., 1, 1] = 0.01
    output.output2vtk(stress, strain, np.full((2, 2, 2), 0.3), np.full((2, 2, 2), 2, dtype=int), 0)

    pv = pytest.importorskip("pyvista")
    grid = pv.read(tmp_path / "vtk_test_t0.vtk")
    assert grid.n_cells > 0
    np.testing.assert_allclose(grid.cell_data["stress_xx"], 100.0, rtol=1e-6)
    np.testing.assert_allclose(grid.cell_data["strain_yy"], 0.01, rtol=1e-6)
    np.testing.assert_allclose(grid.cell_data["damage"], 0.3, rtol=1e-6)
    assert np.all(grid.cell_data["phase"] == 2)
