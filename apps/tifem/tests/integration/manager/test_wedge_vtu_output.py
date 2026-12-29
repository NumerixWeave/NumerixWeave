"""VTU output of 6-node wedges, read back from the written files.

The dump writes each wedge in the order of the table's ``vtk.permutation`` and records the
table's point rule with its shape functions in that order; the converter (``tifem-to-vtu``,
tiprpo's ``VTUAssembler``) writes ``.vtu`` files. VTK has numbered its wedge two ways: before
9.7 the first triangle runs clockwise seen from the second, from 9.7 counter-clockwise, and a
file carries no mark of which. So nothing here takes a volume's sign from VTK, pyvista or
meshio: the files are checked by their geometry (which node sits at which position of each
cell, absolute volumes and their sum) and by the orientation the table's own permutation
gives, with the table holding either order. The tables are the example one and the same wedge
renumbered (``wedge_mesh.ROTATION``, ``wedge_mesh.INTERLEAVED``), whose permutations include
some that are not their own inverse, so a fixed permutation, or one applied the wrong way
round, fails.

* the dump and its conversion: cell type 13, the cells' nodes, the volumes, the points, every
  point value at its own point, a linear field recovered at the nodes and the cell averages
  equal to volume averages, also on a tapered wedge; with as many nodes as elements every
  field keeps its place;
* a quasi-static run from a config file with the default output: a linear displacement at the
  nodes and the uniform stress exact (to single precision, the dump's);
* an explicit run from a config file with the default output: the state variable ``p``,
  plastic and far from uniform, equals the values in memory at every point.
"""

from __future__ import annotations

import json
from copy import deepcopy
from types import SimpleNamespace

import meshio
import numpy as np
import pytest
import yaml
from _helpers import wedge_mesh as wm
from _helpers.law_package import law_packages

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

WEDGE6_FILE = law_packages.root_of(law_packages.ELEMENT_PROJECT) / "elements/wedge6.json"
H = 1.0e-3
RHO = 7850.0
E_YOUNG = 200.0e9
NU = 0.3
LAME = E_YOUNG * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
MU = E_YOUNG / (2.0 * (1.0 + NU))
LAW = {
    "name": "Chaboche",
    "params": {
        "sigma0": 200.0e6,
        "Q": 100.0e6,
        "b": 10.0,
        "backstress": [{"C": 60.0e9, "gamma": 600.0}, {"C": 2.0e9, "gamma": 10.0}],
    },
}
#: Single precision: the dump stores points and fields as float32.
F32 = 2.0e-6


IDENTITY = (0, 1, 2, 3, 4, 5)
BEFORE, FROM_9_7 = "VTK before 9.7", "VTK 9.7"
#: (node order of the table, VTK order it holds) by test id.
TABLES = {
    f"{name}, {vtk}": (order, vtk)
    for name, order in (("example", IDENTITY), ("rotated", wm.ROTATION),
                        ("interleaved", wm.INTERLEAVED))
    for vtk in (BEFORE, FROM_9_7)
}  # fmt: skip
#: The tables of the runs from a config file: both VTK orders, and the two permutations that
#: are not their own inverse.
RUN_TABLES = {
    key: TABLES[key]
    for key in (f"example, {BEFORE}", f"example, {FROM_9_7}", f"interleaved, {BEFORE}",
                f"rotated, {FROM_9_7}")
}  # fmt: skip


def test_the_tables_include_permutations_that_are_not_their_own_inverse(monkeypatch):
    permutations = [list(_table(order, vtk, monkeypatch).vtk[1]) for order, vtk in TABLES.values()]
    assert len({tuple(p) for p in permutations}) == len(TABLES)
    assert sum(any(p[p[i]] != i for i in range(6)) for p in permutations) >= 3


def _table(order, vtk, monkeypatch):
    """The example table renumbered by ``order``, holding the VTK order ``vtk``."""
    from ticonstit.user_law.element_table import ElementTable

    wm.use_vtk_order(monkeypatch, vtk)
    document = wm.relabelled_document(json.loads(WEDGE6_FILE.read_text("utf-8")), order, vtk)
    return ElementTable.from_bytes(json.dumps(document).encode(), name="wedge6")


def _vtu_files(folder):
    """The cell files of a converted dump, in step order."""
    files = [p for p in folder.glob("*.vtu") if not p.name.endswith("_gp.vtu")]
    return sorted(files, key=lambda p: int(p.stem.rsplit("_step_", 1)[1]))


def _check_cells(path, nodes, wedges, table, order):
    """The ``.vtu`` at ``path`` holds the wedges of the mesh at their reference points.

    ``wedges`` are in the Abaqus order and ``order`` is the table's renumbering, so the
    reader gave the element ``wedges[:, order]``. Checked: VTK type 13; the points; each
    cell's nodes, as a set by meshio (whatever order it hands them over in) and position by
    position in the dump's connectivity and by pyvista (which hands VTK's connectivity over
    as written), position ``i`` holding the table node ``vtk.permutation[i]``; the absolute
    volume of every cell and their sum; and, with the nodes put back in the table's order by
    the table's own permutation, every ``det J`` of the table's rule positive. No sign comes
    from VTK. (The converter moves the points only by a field named ``U``.)
    """
    element = wedges[:, list(order)]
    permutation = list(table.vtk[1])
    expected = element[:, permutation]
    sizes = np.abs(wm.volume(nodes, wedges))
    mesh = meshio.read(path)
    (block,) = mesh.cells
    assert block.type == "wedge"
    np.testing.assert_array_equal(np.sort(block.data, axis=1), np.sort(wedges, axis=1))
    np.testing.assert_allclose(mesh.points, nodes, rtol=0, atol=F32 * np.abs(nodes).max())
    read = np.abs(wm.volume(mesh.points.astype(float), block.data))
    np.testing.assert_allclose(read, sizes, rtol=10 * F32)
    assert abs(read.sum() / sizes.sum() - 1.0) <= 10 * F32
    rows = [np.fromfile(path.parent.parent / "conn.bin", dtype=np.int32).reshape(-1, 6)]
    try:
        import pyvista as pv
    except ImportError:
        grid = None
    else:
        grid = pv.read(path)
        assert set(np.asarray(grid.celltypes).tolist()) == {13}
        rows.append(grid.cells_dict[13])
        volumes = grid.compute_cell_sizes(length=False, area=False, volume=True)["Volume"]
        np.testing.assert_allclose(np.abs(volumes), sizes, rtol=10 * F32)
        assert abs(np.abs(volumes).sum() / sizes.sum() - 1.0) <= 10 * F32
    for written in rows:
        np.testing.assert_array_equal(written, expected)
        back = np.empty_like(written)
        back[:, permutation] = written
        jacobians = np.einsum("eai,qak->eqik", nodes[back], table.stiffness.dN)
        assert np.linalg.det(jacobians).min() > 0.0
    return mesh, grid


# -- the dump and its conversion -----------------------------------------------------------


@pytest.mark.parametrize(("order", "vtk"), list(TABLES.values()), ids=list(TABLES))
def test_the_dump_and_its_vtu_hold_the_wedges_in_the_tables_vtk_order(
    tmp_path, monkeypatch, order, vtk
):
    from tifem.Elements import TableElement
    from tifem.IOPost.AssembleVTU import VTUAssembler
    from tifem.Sim_managers.strategies.base import OutputManager, _DumpMeshView

    table = _table(order, vtk, monkeypatch)
    nodes, wedges, _ = wm.wedge_grid(3, 2, 2, h=H, perturb=0.2, seed=6)
    conn = wedges[:, list(order)]  # the reader's table order
    points = np.einsum("qa,eai->eqi", table.stiffness.N, nodes[conn])
    gradient, offset = np.array([3.0e3, -2.0e3, 5.0e3]), 1.5
    linear = offset + points @ gradient
    stress = np.broadcast_to([1.0e8, -2.0e7, 3.0e7, 4.0e6, -5.0e6, 6.0e6], (*points.shape[:2], 6))
    u = nodes @ np.array([[1.0, 0.2, 0.0], [0.0, -0.5, 0.3], [0.1, 0.0, 0.4]]).T * 1.0e-3

    sim = SimpleNamespace(position=nodes, ICON=conn, element=TableElement(table))
    view = _DumpMeshView(sim=sim, mesh=SimpleNamespace(El_dict={}))
    config = SimpleNamespace(
        directory=str(tmp_path / "dump"),
        frequency=1,
        format="vtu",
        fields=["q_gp", "stress", "displacement"],
    )
    output = OutputManager(config)
    output.write_step(
        0, 0.0, {"q_gp": linear, "stress": np.array(stress), "displacement": u}, mesh=view
    )
    output.close()

    manifest = json.loads((tmp_path / "dump" / "manifest.json").read_text())
    assert (manifest["nverts"], manifest["nGP"]) == (6, 6)
    assert set(np.fromfile(tmp_path / "dump" / "types.bin", dtype=np.uint8).tolist()) == {13}

    assembler = VTUAssembler(tmp_path / "dump", SPR_order="Linear")
    assembler.assemble(deformed=False, gp_mode="gp_points", spr_fields=["q_gp"])
    # every point value sits at its own point
    np.testing.assert_allclose(assembler.gp_xyz.to_numpy(), points, rtol=0.0, atol=F32 * H)
    # a linear field is recovered at every node whose patch holds two wedges or more
    incident = np.bincount(wedges.reshape(-1), minlength=len(nodes))
    full = incident >= 2
    recovered = assembler.nodal_out.to_numpy()
    expected = offset + nodes @ gradient
    error = np.abs(recovered - expected)[full].max() / np.abs(expected).max()
    print(f"RESULT linear field at {full.sum()} of {len(nodes)} nodes: {error:.3e}")
    assert error <= 1e-5

    (vtu,) = _vtu_files(tmp_path / "dump" / "vtu")
    mesh, grid = _check_cells(vtu, nodes, wedges, table, order)
    np.testing.assert_allclose(
        mesh.point_data["displacement"], u, rtol=0, atol=F32 * np.abs(u).max()
    )
    sigma = np.array(stress[0, 0])
    tensor = sigma[[0, 3, 4, 3, 1, 5, 4, 5, 2]]
    np.testing.assert_allclose(
        mesh.cell_data["stress"][0],
        np.broadcast_to(tensor, (len(wedges), 9)),
        rtol=0,
        atol=F32 * np.abs(sigma).max(),
    )
    # the cell average is the volume average, here the value at the volume centroid
    average = wm.volume_average(nodes, wedges, lambda x: offset + x @ gradient)
    np.testing.assert_allclose(
        mesh.cell_data["q_cell"][0].reshape(-1),
        average.reshape(-1),
        rtol=0,
        atol=F32 * np.abs(linear).max(),
    )
    if grid is not None:
        np.testing.assert_allclose(grid.points, nodes, rtol=0, atol=F32 * H)
    # the point cloud puts every value at its own point
    (cloud,) = (tmp_path / "dump" / "vtu").glob("*_gp.vtu")
    cloud = meshio.read(cloud)
    np.testing.assert_allclose(cloud.points, points.reshape(-1, 3), rtol=0, atol=F32 * H)
    np.testing.assert_allclose(
        cloud.point_data["q_gp"].reshape(-1),
        linear.reshape(-1),
        rtol=0,
        atol=F32 * np.abs(linear).max(),
    )


@pytest.mark.parametrize(("order", "vtk"), list(TABLES.values()), ids=list(TABLES))
def test_a_cell_average_is_the_volume_average_on_a_tapered_wedge(tmp_path, monkeypatch, order, vtk):
    """A wedge whose top triangle is twice its base, with a point field equal to the height:
    the volume average is 17/28 (the mean of the points is 1/2)."""
    from tifem.Elements import TableElement
    from tifem.IOPost.AssembleVTU import VTUAssembler
    from tifem.Sim_managers.strategies.base import OutputManager, _DumpMeshView

    table = _table(order, vtk, monkeypatch)
    nodes = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 1), (0, 2, 1)], float)
    wedges = np.arange(6)[None, :]
    conn = wedges[:, list(order)]  # the reader's table order
    height = np.einsum("qa,ea->eq", table.stiffness.N, nodes[conn][:, :, 2])
    sim = SimpleNamespace(position=nodes, ICON=conn, element=TableElement(table))
    config = SimpleNamespace(directory=str(tmp_path / "dump"), frequency=1, format="vtu",
                             fields=["q_gp"])  # fmt: skip
    output = OutputManager(config)
    output.write_step(0, 0.0, {"q_gp": height}, mesh=_DumpMeshView(sim=sim, mesh=None))
    output.close()
    assembler = VTUAssembler(tmp_path / "dump")
    (dumped,) = assembler._collect_fields(tmp_path / "dump" / "step_000000", None, set())[
        2
    ].values()
    average = float(assembler._gp_to_cell_avg("q_gp", dumped)["q_cell"][0, 0])
    print(f"RESULT volume average on the tapered wedge: {average:.7f} (exact 17/28)")
    assert abs(average - 17.0 / 28.0) <= 10 * F32
    assert abs(height.mean() - 0.5) <= 1e-12  # the plain mean differs


def test_fields_keep_their_place_with_as_many_nodes_as_elements(tmp_path, monkeypatch):
    """A 3 x 5 x 4 grid of bricks split into wedges has 120 nodes and 120 wedges of 6 points:
    the dump records where each field lives, so the stress (120, 6, 6) and the state
    ``p`` (120, 6) stay cell data and the displacement (120, 3) point data."""
    from tifem.Elements import TableElement
    from tifem.IOPost.AssembleVTU import VTUAssembler
    from tifem.Sim_managers.strategies.base import OutputManager, _DumpMeshView

    table = _table(IDENTITY, BEFORE, monkeypatch)
    nodes, wedges, _ = wm.wedge_grid(3, 5, 4, h=H, perturb=0.2, seed=2)
    assert len(nodes) == len(wedges) == 120
    rng = np.random.default_rng(4)
    sigma = np.array([1.0e8, -2.0e7, 3.0e7, 4.0e6, -5.0e6, 6.0e6])
    fields = {
        "displacement": rng.normal(size=(120, 3)) * 1.0e-6,
        "stress": np.array(np.broadcast_to(sigma, (120, 6, 6))),
        "p": rng.uniform(0.0, 1.0e-2, size=(120, 6)),
    }
    sim = SimpleNamespace(position=nodes, ICON=wedges, element=TableElement(table))
    view = _DumpMeshView(sim=sim, mesh=SimpleNamespace(El_dict={}), point_fields=frozenset({"p"}))
    config = SimpleNamespace(
        directory=str(tmp_path / "dump"), frequency=1, format="vtu", fields=list(fields)
    )
    output = OutputManager(config)
    output.write_step(0, 0.0, fields, mesh=view)
    output.close()
    meta = json.loads((tmp_path / "dump" / "step_000000" / "meta.json").read_text())
    assert {name: record["location"] for name, record in meta["fields"].items()} == {
        "displacement": "node",
        "stress": "point",
        "p": "point",
    }

    VTUAssembler(tmp_path / "dump").assemble(deformed=False, gp_mode="none", do_SPR=False)
    (vtu,) = _vtu_files(tmp_path / "dump" / "vtu")
    written = meshio.read(vtu)
    assert set(written.point_data) == {"displacement"}
    assert set(written.cell_data) == {"stress", "p"}
    np.testing.assert_allclose(
        written.point_data["displacement"], fields["displacement"], rtol=0, atol=F32 * 1.0e-5
    )
    tensor = sigma[[0, 3, 4, 3, 1, 5, 4, 5, 2]]
    np.testing.assert_allclose(
        written.cell_data["stress"][0],
        np.broadcast_to(tensor, (120, 9)),
        rtol=0,
        atol=F32 * np.abs(sigma).max(),
    )
    assert written.cell_data["p"][0].shape in ((120,), (120, 1))


# -- runs from a config file ---------------------------------------------------------------

GRADIENT = 1.0e-4 * np.array([[1.0, 0.4, -0.3], [-0.2, 0.7, 0.5], [0.6, -0.1, -0.8]])
OFFSET = 1.0e-7 * np.array([0.3, -0.2, 0.5])


def _card(law):
    return {
        "type": "Law",
        "Physical": {"rho": RHO},
        "Elastic": {"E": E_YOUNG, "nu": NU},
        "Law": deepcopy(law),
    }


def _run(path, *, before_conversion=None):
    """Read the config file, run it and convert its output. ``before_conversion(manager)``
    reads the run's fields: the converter starts Taichi anew, which frees them."""
    from tifem.cli.to_vtu import main as to_vtu
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    config = SimConfig(**yaml.safe_load(path.read_text("utf-8")))
    assert config.output.format == "vtu"  # the default
    manager = UnifiedSimManager(config=config)
    manager.run()
    if before_conversion is not None:
        before_conversion(manager)
    assert to_vtu([str(config.output.directory), "--gp-mode", "none"]) == 0


@pytest.mark.parametrize(("order", "vtk"), list(RUN_TABLES.values()), ids=list(RUN_TABLES))
def test_a_quasi_static_run_writes_a_linear_displacement_and_uniform_stress(
    tmp_path, monkeypatch, order, vtk
):
    wm.install_wedge_table(tmp_path / "site", monkeypatch, order, vtk)
    n = (3, 3, 2)
    nodes, wedges, labels = wm.wedge_grid(*n, h=H, perturb=0.25, seed=5)
    boundary = np.flatnonzero(((labels == 0) | (labels == np.asarray(n))).any(axis=1))
    mesh = wm.write_inp(
        tmp_path / "patch.inp", nodes, wedges, nsets={f"n{i}": [i] for i in boundary}
    )
    u = nodes @ GRADIENT.T + OFFSET
    dirichlet = [
        {
            "field": "displacement",
            "region": f"n{i}",
            "components": [c],
            "value": {"type": "tabular", "table": [[0.0, 0.0], [1.0, float(u[i, k])]]},
        }
        for i in boundary
        for k, c in enumerate("xyz")
    ]
    elastic = {**LAW, "params": {**LAW["params"], "sigma0": 1.0e15}}
    config = {
        "name": "wedge_vtu_qs",
        "allow_experimental": True,
        "mesh": {"file": str(mesh), "element_type": "wedge6", "table_element": "wedge6"},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            }
        },
        "materials": [{"id": 0, "regions": [0], **_card(elastic)}],
        "boundary_conditions": {"dirichlet": dirichlet, "loads": []},
        "solver": {
            "time": {"total": 1.0, "dt": 0.5, "n_steps": 2},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "gmres",
                "preconditioner": "diagonal",
                "rtol": 1.0e-13,
                "atol": 1.0e-12,
            },
        },
        "output": {
            "directory": str(tmp_path / "out"),
            "frequency": 1,
            "fields": ["displacement", "stress", "strain"],
        },
        "optimization": {"ti_type": "f64"},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    _run(path)
    files = _vtu_files(tmp_path / "out" / "vtu")
    assert len(files) == 2
    vtu, grid = _check_cells(files[-1], nodes, wedges, _table(order, vtk, monkeypatch), order)
    np.testing.assert_allclose(
        vtu.point_data["displacement"], u, rtol=0, atol=F32 * np.abs(u).max()
    )
    eps = 0.5 * (GRADIENT + GRADIENT.T)
    sigma = 2.0 * MU * eps + LAME * np.trace(eps) * np.eye(3)
    stress = vtu.cell_data["stress"][0].reshape(-1, 3, 3)
    error = np.abs(stress - sigma).max() / np.abs(sigma).max()
    print(f"RESULT quasi-static run: uniform stress in the VTU against C:eps {error:.3e}")
    assert error <= F32
    if grid is not None:
        np.testing.assert_allclose(
            grid.point_data["displacement"], u, rtol=0, atol=F32 * np.abs(u).max()
        )


@pytest.mark.parametrize(("order", "vtk"), list(RUN_TABLES.values()), ids=list(RUN_TABLES))
def test_an_explicit_run_writes_the_state_of_every_point(tmp_path, monkeypatch, order, vtk):
    wm.install_wedge_table(tmp_path / "site", monkeypatch, order, vtk)
    nodes, wedges, _ = wm.wedge_grid(1, 2, 6, h=H, perturb=0.2, seed=9)
    mesh = wm.write_inp(tmp_path / "bar.inp", nodes, wedges)
    length = 6 * H
    config = {
        "name": "wedge_vtu_explicit",
        "allow_experimental": True,
        "mesh": {"file": str(mesh), "element_type": "wedge6", "table_element": "wedge6"},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "explicit_dynamic",
                "geometric_stiffness": False,
            }
        },
        "materials": [{"id": 0, "regions": [0], **_card(LAW)}],
        "boundary_conditions": {
            "dirichlet": [],
            "initial_velocity": [
                {
                    "region": "all",
                    "components": ["z"],
                    "value": 60.0,
                    "gradient": [0, 0, -60.0 / length],
                }
            ],
            "loads": [],
        },
        "solver": {
            "time": {"total": 4.0e-6, "dt": 1.0e-6, "cfl_factor": 0.8},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {
            "directory": str(tmp_path / "out"),
            "mode": "time_interval",
            "time_interval": 4.0e-6,
            "fields": ["displacement", "stress", "p"],
        },
        "optimization": {"ti_type": "f64"},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    held = {}

    def read_p(manager):
        integrator = manager.components.fe_operators["mechanical"].integrator
        held["p"] = integrator.state_output("p")

    _run(path, before_conversion=read_p)
    p = held["p"]
    assert p.max() > 0.0 and p.min() < 0.5 * p.max()  # plastic and far from uniform

    output = tmp_path / "out"
    manifest = json.loads((output / "manifest.json").read_text())
    last = output / f"step_{max(manifest['steps']):06d}"
    meta = json.loads((last / "meta.json").read_text())
    dumped = np.fromfile(last / "p.bin", dtype=np.float32).reshape(meta["fields"]["p"]["shape"])
    np.testing.assert_allclose(dumped, p, rtol=0, atol=F32 * p.max())
    (vtu,) = _vtu_files(output / "vtu")[-1:]
    table = _table(order, vtk, monkeypatch)
    mesh_read, _grid = _check_cells(vtu, nodes, wedges, table, order)
    # the cell array is the volume average of the points: weight times |det J|
    jacobians = np.einsum("eai,qak->eqik", nodes[wedges[:, list(order)]], table.stiffness.dN)
    parts = np.asarray(table.stiffness.weights) * np.abs(np.linalg.det(jacobians))
    average = (parts * p).sum(axis=1) / parts.sum(axis=1)
    np.testing.assert_allclose(
        mesh_read.cell_data["p"][0].reshape(-1), average, rtol=0, atol=F32 * p.max()
    )
    print(f"RESULT explicit run: p from {p.min():.3e} to {p.max():.3e}, written as in memory")
