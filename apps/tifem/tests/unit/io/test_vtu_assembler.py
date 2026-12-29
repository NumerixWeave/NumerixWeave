"""VTUAssembler and its components (QuadratureTable, MeshTopology, VTUWriter, SPRMethod)
turn fast-dump steps into VTU files and a time-stamped PVD series."""

import json

import numpy as np
import pytest

from tifem.IOPost.AssembleVTU import VTUAssembler
from tifem.IOPost.mesh_topology import MeshTopology
from tifem.IOPost.quadrature_table import QuadratureTable
from tifem.IOPost.spr_recovery import SPRMethod
from tifem.IOPost.vtu_writer import VTUWriter

# Two HEX8 elements sharing the face (4, 5, 6, 7).
_CONN = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [4, 5, 6, 7, 8, 9, 10, 11]], dtype=np.int32)
_NP = 12


def test_hex20_quadrature_table():
    qt = QuadratureTable(nv=20, nGP=8)
    assert qt.Ng.shape == (8, 20)
    assert qt.GPs.shape == (8, 4)
    np.testing.assert_allclose(qt.Ng.sum(axis=1), 1.0, atol=1e-5)
    assert qt.basis_at_gp(0).shape == (20,)
    np.testing.assert_array_equal(qt.basis_at_gp(3), qt.evaluate_basis(3))


def test_quadrature_table_rejects_unsupported_element():
    with pytest.raises(NotImplementedError):
        QuadratureTable(nv=4, nGP=1)


def test_node_patches_list_adjacent_elements():
    topo = MeshTopology(_CONN, _NP)
    np.testing.assert_array_equal(topo.element_connectivity(), _CONN)
    node_ptr, flat = topo.build_node_patches()
    assert node_ptr.shape == (_NP + 1,)
    assert (node_ptr[0], node_ptr[-1]) == (0, flat.size)
    for node in range(_NP):
        expected = {0, 1} if 4 <= node <= 7 else ({0} if node < 4 else {1})
        assert set(flat[node_ptr[node] : node_ptr[node + 1]]) == expected
    p1, f1 = topo.build_patches(k_ring=1)
    p2, f2 = topo.build_node_patches_k_ring(k_ring=1)
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_array_equal(f1, f2)


def test_element_patches_1ring():
    ele_ptr, ele_patch = MeshTopology(_CONN, _NP).build_element_patches_1ring()
    assert ele_ptr.shape == (3,)
    assert set(ele_patch[ele_ptr[0] : ele_ptr[1]]) == {0, 1}
    assert set(ele_patch[ele_ptr[1] : ele_ptr[2]]) == {0, 1}


def test_write_vtu_with_point_and_cell_data(tmp_path):
    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    pd = {"temperature": np.array([[100], [200], [300], [400]], dtype=np.float32)}
    cd = {"pressure": np.array([[42.0]], dtype=np.float32)}
    out = tmp_path / "test_data.vtu"
    VTUWriter.write_vtu(
        out, pts, np.array([[0, 1, 2, 3]], dtype=np.int32), np.array([9], dtype=np.uint8), pd, cd
    )
    content = out.read_bytes()
    for token in (b"VTKFile", b"UnstructuredGrid", b"temperature", b"pressure"):
        assert token in content


def test_write_vtu_declares_the_number_type_of_each_array(tmp_path):
    meshio = pytest.importorskip("meshio")
    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]], np.float32)
    conn = np.array([[0, 1, 2, 3], [1, 4, 5, 2]], dtype=np.int32)
    ids = np.arange(1, 7, dtype=np.int32)[:, None]
    cell = {"q": np.array([[0.5], [1.5]]), "flag": np.array([[1], [0]], dtype=np.int8)}
    out = tmp_path / "types.vtu"
    VTUWriter.write_vtu(out, pts, conn, np.array([9, 9], dtype=np.uint8), {"id": ids}, cell)
    back = meshio.read(out)
    np.testing.assert_array_equal(np.ravel(back.point_data["id"]), ids.ravel())
    np.testing.assert_array_equal(np.ravel(back.cell_data["q"][0]), [0.5, 1.5])
    np.testing.assert_array_equal(np.ravel(back.cell_data["flag"][0]), [1, 0])


def test_write_pvd_lists_entries(tmp_path):
    pvd = tmp_path / "series.pvd"
    VTUWriter.write_pvd(pvd, [(0.0, "step_000000.vtu"), (1.0, "step_000001.vtu")])
    content = pvd.read_text()
    assert "Collection" in content
    assert "step_000000.vtu" in content
    assert "step_000001.vtu" in content


def _write_hex_dump(dump_dir, steps):
    from tifem.IOPost.Output_New import FastDumpManager

    writer = FastDumpManager(dump_dir, nGP=8, use_async=False)
    X0 = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        dtype=np.float32,
    )
    writer.write_mesh_once(X0, _CONN[:1], np.array([12], dtype=np.uint8))
    for step, time, dt in steps:
        writer.begin_step(step, time=time, dt=dt)
        writer.dump_field(np.zeros((8, 3), dtype=np.float32), "U")
        writer.end_step()
    writer.close()


def test_pvd_carries_step_times(tmp_path):
    dump_dir = tmp_path / "dump"
    _write_hex_dump(dump_dir, [(15, 2.0e-6, 1.333e-7), (30, 4.0e-6, 1.333e-7)])
    out_dir = VTUAssembler(dump_dir).assemble(do_SPR=False)

    pvd_text = (out_dir / "series.pvd").read_text(encoding="utf-8")
    assert 'timestep="2e-06"' in pvd_text
    assert 'timestep="4e-06"' in pvd_text
    meta = json.loads((dump_dir / "step_000015" / "meta.json").read_text(encoding="utf-8"))
    assert meta["time"] == pytest.approx(2.0e-6)
    assert meta["dt"] == pytest.approx(1.333e-7)


def test_vtu_files_named_by_time_and_step(tmp_path):
    dump_dir = tmp_path / "dump"
    _write_hex_dump(dump_dir, [(15, 2.0e-6, 1.0e-7)])
    out_dir = VTUAssembler(dump_dir).assemble(do_SPR=False, gp_mode="none")

    expected_name = "time_2.000000000000e-06_step_000015.vtu"
    assert (out_dir / expected_name).exists()
    assert not (out_dir / "step_000000.vtu").exists()
    assert expected_name in (out_dir / "series.pvd").read_text(encoding="utf-8")


def _drop_from_manifest(dump_dir, key):
    manifest = dump_dir / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data.pop(key)
    manifest.write_text(json.dumps(data), encoding="utf-8")


def test_a_manifest_without_the_node_count_is_refused(tmp_path):
    dump_dir = tmp_path / "dump"
    _write_hex_dump(dump_dir, [(0, 1.0, 1.0)])
    _drop_from_manifest(dump_dir, "nverts")
    with pytest.raises(ValueError, match="does not give nverts"):
        VTUAssembler(dump_dir)


def test_an_old_dump_of_hexahedra_without_the_point_count_converts_with_a_warning(tmp_path):
    """Dumps written before the manifest gave ``nGP`` hold 8-point hexahedra: the files are
    the same as with the count."""
    dump_dir = tmp_path / "dump"
    _one_element_dump(dump_dir, "hex8")
    now = VTUAssembler(dump_dir, tmp_path / "now").assemble()
    _drop_from_manifest(dump_dir, "nGP")
    with pytest.warns(UserWarning, match="does not give nGP; its 8-node hexahedra are read"):
        assembler = VTUAssembler(dump_dir, tmp_path / "old")
    assert assembler.nGP == 8
    old = assembler.assemble()
    names = sorted(path.name for path in now.iterdir())
    assert len(names) == 3  # the cells, the point cloud and the series
    assert sorted(path.name for path in old.iterdir()) == names
    assert b'Name="q_cell_spr"' in (now / "time_0.000000000000e00_step_000000.vtu").read_bytes()
    for name in names:
        assert (old / name).read_bytes() == (now / name).read_bytes()


def test_a_dump_of_other_cells_without_the_point_count_is_refused(tmp_path):
    dump_dir = tmp_path / "dump"
    _one_element_dump(dump_dir, "wedge6")
    _drop_from_manifest(dump_dir, "nGP")
    with pytest.raises(ValueError, match="does not give nGP, the number of integration points"):
        VTUAssembler(dump_dir)


@pytest.mark.parametrize("name", ["stress", "p", "q_gp", "strain_gp"])
def test_the_spr_array_never_takes_the_name_of_the_cell_average(name):
    assembler = VTUAssembler.__new__(VTUAssembler)
    assembler.Ne, assembler.nGP = 2, 8
    averages = assembler._gp_to_cell_avg(name, np.ones((2, 8, 6), dtype=np.float32))
    (spr,) = VTUAssembler._spr_names([name]).values()
    assert set(averages) and spr not in averages
    assert spr.endswith("_cell_spr")


def test_the_spr_name_of_a_field_leaves_the_names_of_other_fields_alone():
    names = ["p", "p_cell_spr", "p_gp", "p_gp_gp"]
    spr = VTUAssembler._spr_names(names, reserved=["p_gp_cell_spr"])
    assert len(set(spr.values())) == len(names)
    assert not set(spr.values()) & {*names, "p_cell", "p_gp_cell", "p_gp_cell_spr"}


def test_the_spr_arrays_of_p_and_p_gp_have_names_of_their_own():
    assembler = VTUAssembler.__new__(VTUAssembler)
    assembler.Ne, assembler.nGP = 2, 6
    names = ["p", "p_gp", "stress_gp", "q"]
    spr = VTUAssembler._spr_names(names)
    assert spr == {
        "p": "p_cell_spr",
        "p_gp": "p_gp_cell_spr",
        "stress_gp": "stress_cell_spr",
        "q": "q_cell_spr",
    }
    averages = [
        key
        for name in names
        for key in assembler._gp_to_cell_avg(name, np.ones((2, 6), dtype=np.float32))
    ]
    assert len({*spr.values(), *averages}) == 2 * len(names)


def test_expand_voigt6_to_9_is_row_major_symmetric():
    out9 = VTUAssembler._expand_voigt6_to_9(np.array([[1, 2, 3, 4, 5, 6]], dtype=np.float32))
    np.testing.assert_array_equal(out9, [[1, 4, 5, 4, 2, 6, 5, 6, 3]])


def test_expand_voigt6_to_9_batch_round_trip():
    mats = np.array(
        [
            [[10.0, 20.0, 30.0], [20.0, 40.0, 50.0], [30.0, 50.0, 60.0]],
            [[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 6.0]],
        ],
        dtype=np.float32,
    )
    v6 = np.stack([[m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[0, 2], m[1, 2]] for m in mats])
    out9 = VTUAssembler._expand_voigt6_to_9(v6)
    assert out9.shape == (2, 9)
    np.testing.assert_allclose(out9.reshape(2, 3, 3), mats, atol=1e-6)


def test_singleton_gp_voigt_cell_arrays_expand_to_nine():
    assembler = VTUAssembler.__new__(VTUAssembler)
    stress = np.array([[[1, 2, 3, 4, 5, 6]], [[7, 8, 9, 10, 11, 12]]], dtype=np.float32)
    normalized = assembler._normalize_point_or_cell(stress)
    assert normalized.shape == (2, 9)
    np.testing.assert_array_equal(normalized[0], [1, 4, 5, 4, 2, 6, 5, 6, 3])


@pytest.mark.parametrize(
    ("name", "method"),
    [
        ("ne", SPRMethod.NE),
        ("linear_ne", SPRMethod.LINEAR_NE),
        ("linear_ne_unweighted", SPRMethod.LINEAR_NE_UNWEIGHTED),
        ("lin_ne_unweighted", SPRMethod.LINEAR_NE_UNWEIGHTED),
        ("wls", SPRMethod.WLS_QR),
        ("zz", SPRMethod.ZZ),
    ],
)
def test_spr_method_from_string(name, method):
    from tifem.IOPost.AssembleVTU import SPRMethod as FacadeSPRMethod

    assert FacadeSPRMethod is SPRMethod
    assert SPRMethod.from_string(name) == method


def test_spr_method_unknown_string_raises():
    with pytest.raises(ValueError, match="Unknown SPR method"):
        SPRMethod.from_string("invalid_method")


def _one_element_dump(dump_dir, cell):
    """A dump of one HEX8 or one 6-node wedge with a point field ``q`` linear in ``x``;
    returns the number of points of the element. The wedge carries its point rule, written
    for its nodes in the order of the connectivity."""
    from _helpers import wedge_mesh as wm

    from tifem.IOPost.Output_New import FastDumpManager

    if cell == "hex8":
        nodes = np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 1, 1],
            ],
            dtype=float,
        )
        conn, code, quadrature = np.arange(8)[None, :], 12, None
        points = QuadratureTable(nv=8, nGP=8).Ng.astype(float) @ nodes
    else:
        nodes, conn, _ = wm.wedge_grid(1, 1, 1)
        nodes, conn, code = nodes[conn[0]], np.arange(6)[None, :], 13
        shapes = [wm.shape(*point) for point in wm.POINTS]
        quadrature = {
            "points": wm.POINTS,
            "weights": [1.0 / 6.0] * 6,
            "N": [N for N, _ in shapes],
            "dN": [dN for _, dN in shapes],
        }
        points = np.array([N for N, _ in shapes]) @ nodes
    n_points = len(points)
    writer = FastDumpManager(dump_dir, nGP=n_points, use_async=False, quadrature=quadrature)
    writer.write_mesh_once(nodes, conn, np.array([code], dtype=np.uint8))
    writer.begin_step(0, time=0.0, dt=1.0)
    writer.dump_field((1.0 + points[:, 0])[None, :], "q")
    writer.end_step()
    writer.close()
    return n_points


@pytest.mark.parametrize("cell", ["hex8", "wedge6"])
def test_spr_runs_on_a_mesh_of_one_element(tmp_path, capsys, cell):
    """The patch statistics have a buffer of their own: on a mesh of fewer than three
    elements they do not write past the per-element one (Taichi's debug mode checks)."""
    import taichi as ti

    ti.reset()
    ti.init(arch=ti.cpu, debug=True)
    try:
        n_points = _one_element_dump(tmp_path / "dump", cell)
        assembler = VTUAssembler(tmp_path / "dump")
        out_dir = assembler.assemble(deformed=False, gp_mode="none")
        # every node lies in the one element: its patch holds that element's points
        assert assembler._spr.patch_row_stats() == (n_points, n_points, n_points)
        assert f"patch rows (max/min/avg): {n_points} {n_points} {float(n_points)}" in (
            capsys.readouterr().out
        )
        assert len(list(out_dir.glob("*.vtu"))) == 1
        # the recovered values of the last field, written as q_cell_spr
        assert np.isfinite(assembler.cell_out.to_numpy()).all()
    finally:
        ti.reset()
