"""Pressure on the triangle and quadrilateral faces of a 6-node wedge mesh.

The faces are listed here from the grid of ``_helpers.wedge_mesh``, each with the orientation
the grid gives it, and the reference load is integrated independently: the area vector and its
moment ``c x A`` for a flat triangle, a 5 x 5 Gauss rule for a warped quadrilateral.

* total force and moment about a point equal ``-p`` times the area vector and its moment, for
  triangles, quadrilaterals and a mixed set on a distorted mesh, 1e-12 relative;
* faces listed in the file with the other orientation give the same load; a closed surface
  under a uniform pressure gives zero force and moment;
* a face of no wedge, an inner face of two wedges and a face listed twice are refused;
* a node set gives the faces of the face set of the same surface; a node set whose faces are
  ambiguous (a triangle across a corner of the block) or that holds a node on no face is
  refused with the reason;
* the load follows the deformation as HEX8's does, its tangent equals central differences of
  the force, and the kernels give the same force under ``default_fp=ti.f32``.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti
from _helpers import wedge_mesh as wm
from _helpers.law_package import law_packages

from ticonstit.user_law.element_table import ElementTable
from tifem.bc_loads.face_pressure import TableFacePressureLoad, node_set_faces, owned_faces

WEDGE6_FILE = law_packages.root_of(law_packages.ELEMENT_PROJECT) / "elements/wedge6.json"
P = 3.0e6
N = (3, 2, 2)


@pytest.fixture(scope="module")
def table():
    return ElementTable.from_file(WEDGE6_FILE)


def _grid(perturb=0.2, seed=3):
    return wm.wedge_grid(*N, h=1.0e-3, perturb=perturb, seed=seed)


def _number(i, j, k):
    return i + (N[0] + 1) * (j + (N[1] + 1) * k)


def _surface(side):
    """Faces of one side of the block, counter-clockwise seen from outside, from the grid."""
    nx, ny, nz = N
    faces = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                p = [
                    _number(i, j, k),
                    _number(i + 1, j, k),
                    _number(i + 1, j + 1, k),
                    _number(i, j + 1, k),
                ]
                q = [
                    _number(i, j, k + 1),
                    _number(i + 1, j, k + 1),
                    _number(i + 1, j + 1, k + 1),
                    _number(i, j + 1, k + 1),
                ]
                if side == "z+" and k == nz - 1:
                    faces += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
                if side == "z-" and k == 0:
                    faces += [[p[0], p[2], p[1]], [p[0], p[3], p[2]]]
                if side == "x+" and i == nx - 1:
                    faces.append([p[1], p[2], q[2], q[1]])
                if side == "x-" and i == 0:
                    faces.append([p[3], p[0], q[0], q[3]])
                if side == "y-" and j == 0:
                    faces.append([p[0], p[1], q[1], q[0]])
                if side == "y+" and j == ny - 1:
                    faces.append([p[2], p[3], q[3], q[2]])
    return faces


def _by_type(faces):
    out = {}
    for f in faces:
        out.setdefault("tri3" if len(f) == 3 else "quad4", []).append(f)
    return {k: np.array(v) for k, v in out.items()}


def _reference(x, faces, centre):
    """``(int n da, int (x - centre) x n da)`` over the faces, independently integrated."""
    area, moment = np.zeros(3), np.zeros(3)
    g, w = np.polynomial.legendre.leggauss(5)
    for f in faces:
        p = x[np.asarray(f)]
        if len(f) == 3:
            a = 0.5 * np.cross(p[1] - p[0], p[2] - p[0])
            area += a
            moment += np.cross(p.mean(axis=0) - centre, a)
            continue
        for xi, wx in zip(g, w, strict=True):
            for eta, we in zip(g, w, strict=True):
                N4 = 0.25 * np.array(
                    [
                        (1 - xi) * (1 - eta),
                        (1 + xi) * (1 - eta),
                        (1 + xi) * (1 + eta),
                        (1 - xi) * (1 + eta),
                    ]
                )
                dxi = 0.25 * np.array([-(1 - eta), 1 - eta, 1 + eta, -(1 + eta)])
                deta = 0.25 * np.array([-(1 - xi), -(1 + xi), 1 + xi, 1 - xi])
                n = np.cross(dxi @ p, deta @ p)
                area += wx * we * n
                moment += wx * we * np.cross(N4 @ p - centre, n)
    return area, moment


class _Sim:
    def __init__(self, xyz, u=None):
        self.position = ti.Vector.field(3, ti.f64, shape=len(xyz))
        self.Displacement = ti.Vector.field(3, ti.f64, shape=len(xyz))
        self.position.from_numpy(np.asarray(xyz, float))
        self.Displacement.from_numpy(np.zeros_like(xyz) if u is None else np.asarray(u, float))


def _force(load, sim):
    out = ti.Vector.field(3, ti.f64, shape=sim.position.shape[0])
    load.assemble_fext(sim, out, add=False)
    return out.to_numpy()


def _load(table, conn, faces, p=P):
    owned = owned_faces(conn, table, _by_type(faces), where="test")
    return TableFacePressureLoad({k: v for k, (v, _o) in owned.items()}, lambda t: p)


@pytest.mark.parametrize(
    "sides",
    [("z+",), ("x+", "y-"), ("z+", "x+", "y+")],
    ids=["triangles", "quadrilaterals", "mixed"],
)
def test_total_force_and_moment_are_pressure_times_area_and_its_moment(table, sides):
    x, conn, _ = _grid()
    faces = [f for side in sides for f in _surface(side)]
    force = _force(_load(table, conn, faces), _Sim(x))
    centre = np.array([0.3, -0.2, 0.7]) * 1.0e-3
    area, moment = _reference(x, faces, centre)
    total = force.sum(axis=0)
    turning = np.cross(x - centre, force).sum(axis=0)
    force_error = np.abs(total + P * area).max() / (P * np.abs(area).max())
    moment_error = np.abs(turning + P * moment).max() / (P * np.abs(moment).max())
    print(f"RESULT {'+'.join(sides)}: force {force_error:.3e}, moment {moment_error:.3e}")
    assert force_error <= 1e-12 and moment_error <= 1e-12
    # the faces of a distorted mesh are warped: the test is not one of flat faces only
    if "x+" in sides:
        q = x[np.array(_surface("x+"))]
        warp = np.abs(
            np.einsum("ij,ij->i", q[:, 3] - q[:, 0], np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]))
        )
        assert warp.max() > 1e-12


def test_faces_listed_the_other_way_round_give_the_same_load(table):
    x, conn, _ = _grid()
    faces = [f for side in ("z+", "x+", "y-") for f in _surface(side)]
    reversed_faces = [f[::-1] for f in faces]
    rotated = [f[1:] + f[:1] for f in reversed_faces]
    sim = _Sim(x)
    reference = _force(_load(table, conn, faces), sim)
    for other in (reversed_faces, rotated):
        np.testing.assert_allclose(
            _force(_load(table, conn, other), sim),
            reference,
            rtol=0,
            atol=1e-15 * np.abs(reference).max(),
        )


def test_a_closed_surface_under_uniform_pressure_has_no_force_or_moment(table):
    x, conn, _ = _grid(perturb=0.3, seed=8)
    faces = [f for side in ("z+", "z-", "x+", "x-", "y+", "y-") for f in _surface(side)]
    load = _load(table, conn, faces)
    assert load.n_tri == 2 * 2 * N[0] * N[1] and load.n_quad == 2 * N[2] * (N[0] + N[1])
    force = _force(load, _Sim(x))
    centre = np.array([5.0, -3.0, 2.0]) * 1.0e-3
    size = np.abs(force).sum()  # the sum of the sizes of the nodal forces
    total = np.abs(force.sum(axis=0)).max() / size
    turning = np.abs(np.cross(x - centre, force).sum(axis=0)).max() / (size * 1.0e-2)
    print(f"RESULT closed surface: force {total:.3e}, moment {turning:.3e} (of the sums)")
    assert total <= 1e-14 and turning <= 1e-14


def test_faces_of_no_wedge_of_two_wedges_or_listed_twice_are_refused(table):
    _x, conn, _ = _grid()
    top = _surface("z+")
    inner = [_number(0, 0, 0), _number(1, 1, 0), _number(1, 1, 1), _number(0, 0, 1)]
    layer = [_number(0, 0, 1), _number(1, 0, 1), _number(1, 1, 1)]
    for faces, message in (
        ([*top, [_number(0, 0, 0), _number(1, 0, 0), _number(1, 1, 2)]], "belong to no element"),
        ([*top, inner], "are inner faces of two elements"),
        ([*top, layer], "are inner faces of two elements"),
        ([*top, top[1][::-1]], "listed twice"),
    ):
        with pytest.raises(ValueError, match=message):
            owned_faces(conn, table, _by_type(faces), where="pressure load on 'side'")


def _sorted_faces(owned):
    return sorted(tuple(sorted(f)) for nodes, _o in owned.values() for f in nodes.tolist())


def test_a_node_set_gives_the_faces_of_its_surface(table):
    x, conn, labels = _grid()
    for sides, nodes in (
        (("z+",), labels[:, 2] == N[2]),
        (("x+", "y+"), (labels[:, 0] == N[0]) | (labels[:, 1] == N[1])),
    ):
        found = node_set_faces(conn, table, x, np.flatnonzero(nodes), where="test")
        faces = [f for side in sides for f in _surface(side)]
        assert _sorted_faces(found) == sorted(tuple(sorted(f)) for f in faces)
        # and in the owner's outward order: the same load as the face set
        load = TableFacePressureLoad({k: v for k, (v, _o) in found.items()}, lambda t: P)
        reference = _force(_load(table, conn, faces), _Sim(x))
        np.testing.assert_allclose(
            _force(load, _Sim(x)), reference, rtol=0, atol=1e-12 * np.abs(reference).max()
        )


def test_a_node_set_with_ambiguous_or_loose_faces_is_refused(table):
    x, conn, labels = _grid()
    # x = 1 and y = 0: the top and bottom triangles of the corner brick have all three
    # corners in the set, on the two loaded sides
    corner = np.flatnonzero((labels[:, 0] == N[0]) | (labels[:, 1] == 0))
    with pytest.raises(ValueError, match="ambiguous: 2 selected face"):
        node_set_faces(conn, table, x, corner, where="pressure load on 'corner'")
    top = np.flatnonzero(labels[:, 2] == N[2])
    with pytest.raises(ValueError, match="lie on no boundary face whose nodes are all in the set"):
        node_set_faces(conn, table, x, np.append(top, 0), where="pressure load on 'top'")
    with pytest.raises(ValueError, match="no boundary face of the mesh has all its nodes"):
        node_set_faces(conn, table, x, top[:2], where="pressure load on 'top'")


def test_a_face_set_satisfies_a_pressure_load_only():
    """A Dirichlet condition, an initial velocity or another load on the name of a face set
    needs a node set of that name, also when a pressure names the face set."""
    from types import SimpleNamespace

    from tifem.Sim_managers.factories.bc_factory import _validate_bc_regions

    node_sets = {"x0": np.arange(4)}
    mesh = SimpleNamespace(
        _table=object(),
        surfaces={"top": np.array([[0, 1, 2]])},
        mixed_surfaces={},
        get_nodes_by_region=node_sets.get,
        get_region_names=lambda: ["top", "x0"],
    )

    def conditions(dirichlet=(), loads=(), initial_velocity=()):
        return SimpleNamespace(
            dirichlet=list(dirichlet), loads=list(loads), initial_velocity=list(initial_velocity)
        )

    pressure = SimpleNamespace(type="pressure", region="top")
    fixed = SimpleNamespace(region="x0")
    _validate_bc_regions(conditions(dirichlet=[fixed], loads=[pressure]), mesh)
    for refused in (
        conditions(dirichlet=[fixed, SimpleNamespace(region="top")], loads=[pressure]),
        conditions(loads=[pressure, SimpleNamespace(type="traction", region="top")]),
        conditions(loads=[pressure], initial_velocity=[SimpleNamespace(region="top")]),
        conditions(loads=[SimpleNamespace(type="body_force", region="top")]),
    ):
        with pytest.raises(ValueError, match=r"not found in mesh: \['top'\]"):
            _validate_bc_regions(refused, mesh)


def test_the_load_follows_the_deformation_as_on_hex8(table):
    x, conn, _ = wm.wedge_grid(1, 1, 1)
    load = _load(table, conn, _surface_of_unit_brick())
    u = np.zeros_like(x)
    u[:, 0] = x[:, 0]  # x stretched twice
    total = _force(load, _Sim(x, u)).sum(axis=0)
    np.testing.assert_allclose(total, [0.0, 0.0, -2.0 * P], rtol=1e-14, atol=1e-6)


def _surface_of_unit_brick():
    return [[4, 5, 7], [4, 7, 6]]  # the top of one brick split into two wedges


def test_the_tangent_equals_differences_of_the_force(table):
    x, conn, _ = _grid()
    faces = [f for side in ("z+", "x+", "y-") for f in _surface(side)]
    load = _load(table, conn, faces)
    rng = np.random.default_rng(2)
    u = 1.0e-5 * rng.standard_normal(x.shape)
    v = rng.standard_normal(x.shape)
    sim = _Sim(x, u)
    vf = ti.Vector.field(3, ti.f64, shape=len(x))
    vf.from_numpy(v)
    Kv = ti.Vector.field(3, ti.f64, shape=len(x))
    load.apply_Kext(vf, sim, Kv)
    h = 1.0e-7
    f = {s: _force(load, _Sim(x, u + s * h * v)) for s in (-1, 1)}
    fd = (f[1] - f[-1]) / (2.0 * h)
    error = np.abs(Kv.to_numpy() - fd).max() / np.abs(fd).max()
    print(f"RESULT tangent against central differences: {error:.3e}")
    # the force is quadratic in u: the central difference is exact up to round-off
    assert error <= 1e-8
    # its diagonal is zero: each term is a cross product with the direction it acts along
    for node in np.unique(np.concatenate([np.ravel(f) for f in faces])):
        for c in range(3):
            e = np.zeros_like(x)
            e[node, c] = 1.0
            vf.from_numpy(e)
            Kv.fill(0.0)
            load.apply_Kext(vf, sim, Kv)
            assert Kv.to_numpy()[node, c] == 0.0


def test_the_force_is_the_same_under_f32_defaults(table):
    x, conn, _ = _grid()
    faces = [f for side in ("z+", "x+") for f in _surface(side)]
    reference = _force(_load(table, conn, faces), _Sim(x))
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32, offline_cache=False, log_level=ti.WARN)
    force = _force(_load(table, conn, faces), _Sim(x))
    np.testing.assert_allclose(force, reference, rtol=0, atol=1e-14 * np.abs(reference).max())
