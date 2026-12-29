"""``TableElement`` from the example HEX8 table equals the class HEX8: point tables, weights,
shape functions anywhere in the cell, Jacobians, mass rule, faces; f64 only.

The table lists the class's 2x2x2 Gauss points in another order; values at the points are
compared after mapping each table point to the class point at the same place.

VTU output of a table element records the table's point rule, and the converter puts each
per-point value at its own point, for that order and for a rule of 27 points.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from _helpers.law_package import law_packages

from ticonstit.user_law.element_table import ElementTable
from tifem.Elements import Element, TableElement
from tifem.Ref_elements.HEX8 import Hexahedron8R
from tifem.Ref_elements.table import TableReferenceElement

HEX8_FILE = law_packages.root_of(law_packages.ELEMENT_PROJECT) / "elements/hex8_table.json"
WEDGE6_FILE = law_packages.root_of(law_packages.ELEMENT_PROJECT) / "elements/wedge6.json"


@pytest.fixture(scope="module")
def table():
    return ElementTable.from_file(HEX8_FILE)


@pytest.fixture
def elements(table):
    return TableElement(table), Element(Hexahedron8R(reducedI=False))


def _order(table_points, class_points) -> np.ndarray:
    """``order[t]``: the class point at the place of table point ``t``."""
    distance = np.abs(table_points[:, None, :3] - class_points[None, :, :3]).max(axis=2)
    assert np.all(distance.min(axis=1) == 0.0)
    order = distance.argmin(axis=1)
    assert sorted(order.tolist()) == list(range(len(order)))
    return order


def test_sizes_rules_and_faces(table, elements):
    element, reference = elements
    assert (element.nverts, element.nGP, element.nGP_full, element.d) == (8, 8, 8, 3)
    assert element.ndof == 24
    assert element.table is table
    np.testing.assert_array_equal(element.verts.to_numpy(), reference.verts.to_numpy())
    # the faces of the table are the class's faces, each outward and counter-clockwise
    class_faces = {frozenset(f) for f in reference.RefE.Faceid.to_numpy().tolist()}
    assert {frozenset(nodes) for _, nodes in element.faces} == class_faces
    class_edges = {frozenset(e) for e in reference.RefE.Edgeid.to_numpy().tolist()}
    assert {frozenset(e) for e in element.edges} == class_edges


def test_point_tables_and_weights_equal_the_class_to_1e_15(elements):
    element, reference = elements
    points, class_points = element.GPs.to_numpy(), reference.GPs.to_numpy()
    order = _order(points, class_points)
    assert not np.array_equal(order, np.arange(8)), "the table orders its points differently"
    np.testing.assert_allclose(points, class_points[order], rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(element.N_qp.to_numpy(), reference.N_qp.to_numpy()[order],
                               rtol=0.0, atol=1e-15)  # fmt: skip
    np.testing.assert_allclose(element.dN_qp.to_numpy(), reference.dN_qp.to_numpy()[order],
                               rtol=0.0, atol=1e-15)  # fmt: skip
    # the mass rule of this table is the same 2x2x2 rule, in the same order
    full = element.GPs_Full.to_numpy()
    np.testing.assert_allclose(full, class_points[_order(full, class_points)], rtol=0.0,
                               atol=1e-15)  # fmt: skip
    np.testing.assert_allclose(element.RefE.N_qp_mass.to_numpy(), element.N_qp.to_numpy(),
                               rtol=0.0, atol=1e-15)  # fmt: skip


def test_shape_functions_anywhere_and_jacobians_equal_the_class(elements):
    element, reference = elements
    rng = np.random.default_rng(7)
    points = np.vstack([rng.uniform(-1.0, 1.0, (16, 3)), element.RefE.verts.to_numpy()])
    nodes = element.verts.to_numpy() * 0.5e-3 + rng.uniform(-0.1e-3, 0.1e-3, (8, 3))
    n = len(points)
    P = ti.Vector.field(3, ti.f64, shape=n)
    X = ti.Matrix.field(8, 3, ti.f64, shape=())
    N = ti.field(ti.f64, shape=(2, n, 8))
    dN = ti.field(ti.f64, shape=(2, n, 8, 3))
    grad = ti.field(ti.f64, shape=(2, 8, 8, 3))
    det = ti.field(ti.f64, shape=(2, 8))
    mass = ti.field(ti.f64, shape=(8, 8))
    P.from_numpy(points)
    X[None] = ti.Matrix(nodes.tolist(), dt=ti.f64)

    @ti.kernel
    def evaluate():
        for q in range(n):
            for k, e in ti.static(enumerate((element, reference))):
                values = e.SF(P[q][0], P[q][1], P[q][2])
                gradients = e.get_dN(P[q][0], P[q][1], P[q][2])
                for a in range(8):
                    N[k, q, a] = values[a]
                    for c in ti.static(range(3)):
                        dN[k, q, a, c] = gradients[a, c]
        for g in range(8):
            for k, e in ti.static(enumerate((element, reference))):
                J, dN_dx = e.Jacobian_mat(g, X[None])
                det[k, g] = J.determinant()
                for a in range(8):
                    for c in ti.static(range(3)):
                        grad[k, g, a, c] = dN_dx[a, c]
            values = element.mass_SF_at_GP(g)
            for a in range(8):
                mass[g, a] = values[a]

    evaluate()
    N, dN = N.to_numpy(), dN.to_numpy()
    np.testing.assert_allclose(N[0], N[1], rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(dN[0], dN[1], rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(N[0, 16:], np.eye(8), rtol=0.0, atol=1e-15)
    order = _order(element.GPs.to_numpy(), reference.GPs.to_numpy())
    grad, det = grad.to_numpy(), det.to_numpy()
    scale = np.abs(grad[1]).max()
    np.testing.assert_allclose(grad[0], grad[1][order], rtol=0.0, atol=1e-15 * scale)
    np.testing.assert_allclose(det[0], det[1][order], rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(mass.to_numpy(), element.N_qp.to_numpy(), rtol=0.0, atol=0.0)


def test_a_table_element_runs_in_f64_only(table):
    with pytest.raises(ValueError, match="runs in f64 only"):
        TableReferenceElement(table, ti.f32)


def test_any_checked_table_gives_its_own_sizes():
    wedge = TableElement(ElementTable.from_file(WEDGE6_FILE))
    assert (wedge.nverts, wedge.nGP, wedge.ndof) == (6, 6, 18)
    assert sorted(len(nodes) for _, nodes in wedge.faces) == [3, 3, 4, 4, 4]
    np.testing.assert_allclose(wedge.GPs.to_numpy()[:, 3].sum(), 1.0, rtol=1e-15)


# VTU output and conversion


def _gauss27_table_bytes() -> bytes:
    """The example HEX8 table with a 3x3x3 Gauss stiffness rule, its points shuffled."""
    document = json.loads(HEX8_FILE.read_text("utf-8"))
    x, w = np.polynomial.legendre.leggauss(3)
    points = np.array([[a, b, c] for a in x for b in x for c in x])
    weights = np.array([p * q * r for p in w for q in w for r in w])
    order = np.random.default_rng(11).permutation(27)
    points, weights = points[order], weights[order]
    N, dN = ElementTable.from_file(HEX8_FILE).shape_functions(points)
    document["rules"]["stiffness"] = {
        "points": points.tolist(), "weights": weights.tolist(), "exact_degree": 5,
        "N": N.tolist(), "dN": dN.tolist(),
    }  # fmt: skip
    return json.dumps(document).encode()


def _grid(table, n=2, h=1.0e-3, seed=4):
    """A distorted ``n^3`` grid of HEX8 cells, local nodes in the table's order."""
    rng = np.random.default_rng(seed)
    ijk = np.array([(i, j, k) for k in range(n + 1) for j in range(n + 1) for i in range(n + 1)])
    nodes = ijk * h + rng.uniform(-0.15, 0.15, ijk.shape) * h
    number = {tuple(v): a for a, v in enumerate(ijk.tolist())}
    corners = ((np.asarray(table.node_coords) + 1.0) / 2.0).astype(int)
    cells = [(i, j, k) for k in range(n) for j in range(n) for i in range(n)]
    conn = np.array([[number[(i + a, j + b, k + c)] for a, b, c in corners] for i, j, k in cells])
    return nodes, conn


@pytest.mark.parametrize("rule", ["hex8_table", "gauss27"])
def test_vtu_conversion_puts_each_point_value_at_its_own_point(tmp_path, rule):
    from tifem.IOPost.AssembleVTU import VTUAssembler
    from tifem.Sim_managers.strategies.base import OutputManager, _DumpMeshView

    if rule == "gauss27":
        table = ElementTable.from_bytes(_gauss27_table_bytes(), name="gauss27")
    else:
        table = ElementTable.from_file(HEX8_FILE)
    element = TableElement(table)
    nodes, conn = _grid(table)
    rule_N, n_gp = table.stiffness.N, table.stiffness.size
    # a linear field of the position, evaluated at each point in the table's order
    gradient, offset = np.array([3.0e3, -2.0e3, 5.0e3]), 1.5
    points = np.einsum("qa,eai->eqi", rule_N, nodes[conn])
    value = offset + points @ gradient

    sim = SimpleNamespace(position=nodes, ICON=conn, element=element)
    mesh = SimpleNamespace(El_dict={"hexahedron": {"num_els": len(conn), "global_offset": 0}})
    view = _DumpMeshView(sim=sim, mesh=mesh)
    config = SimpleNamespace(directory=str(tmp_path / "dump"), frequency=1, fields=["q_gp"],
                             format="vtu")  # fmt: skip
    output = OutputManager(config)
    output.write_step(0, 0.0, {"q_gp": value}, mesh=view)
    output.close()

    manifest = json.loads((tmp_path / "dump" / "manifest.json").read_text())
    assert manifest["nGP"] == n_gp
    np.testing.assert_array_equal(manifest["quadrature"]["points"], table.stiffness.points)

    assembler = VTUAssembler(tmp_path / "dump", SPR_order="Linear")
    assembler.assemble(deformed=False, gp_mode="none", spr_fields=["q_gp"])
    # every value sits at its own point, so a linear field is recovered exactly at the nodes
    scale = np.abs(points).max()
    np.testing.assert_allclose(assembler.gp_xyz.to_numpy(), points, rtol=0.0, atol=1e-6 * scale)
    recovered = assembler.nodal_out.to_numpy()
    expected = offset + nodes @ gradient
    np.testing.assert_allclose(recovered, expected, rtol=0.0, atol=1e-4 * np.abs(expected).max())
