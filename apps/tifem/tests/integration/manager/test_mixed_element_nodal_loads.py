"""Nodal traction and body-force loads on disconnected mesh-selected element pairs.

The elastic references assemble the small-strain stiffness from independent shape functions
and quadrature, add each authored load vector once per listed node, and solve the reduced
system with NumPy. The PowerLaw case uses a statically determinate uniaxial bar: equilibrium
fixes the stress without any constitutive input, and the independent PowerLaw oracle checks
the strain the solver found for each owner.
"""

from itertools import product

import meshio
import numpy as np
import pytest
import yaml
from _helpers.higher_order_mixed_reference import element_terms as quadratic_terms
from _helpers.higher_order_mixed_reference import geometry as quadratic_geometry
from _helpers.powerlaw_reference import (
    CONSTITUTIVE_RTOL,
    KINEMATIC_RTOL,
    advance_powerlaw,
    initial_state,
)

from tifem.Sim_managers.config.loader import ConfigError
from tifem.Sim_managers.config.predicates import ROOM_TEMPERATURE_K
from tifem.Sim_managers.unified_manager import UnifiedSimManager

_RTOL = 1.0e-10
_MODULI = {7: (2.0, 0.25), 101: (3.6, 0.30)}
_MESH_TYPES = {
    "hex8": "hexahedron",
    "tet4": "tetra",
    "hex20": "hexahedron20",
    "tet10": "tetra10",
}
_HEX_CORNERS = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ]
)
_TRACTION = [0.03, 0.02, -0.01]
_HEX_BODY = [0.0, -0.005, 0.004]
_TET_BODY = [0.002, 0.001, -0.003]


def _linear_geometry():
    """A three-brick HEX8 column and a disjoint three-tetrahedron triangular prism."""
    h = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in range(4)], dtype=float)
    hc = np.array([0, 1, 5, 4, 8, 9, 13, 12]) + np.arange(2, -1, -1)[:, None]
    t = np.array([[5, 0, 0], [5, 1, 0], [5, 0, 1], [6, 0, 0], [6, 1, 0], [6, 0, 1]], dtype=float)
    tc = np.array([[0, 1, 2, 5], [0, 4, 1, 5], [0, 3, 4, 5]]) + len(h)
    return np.vstack((h, t)), {"hex8": hc, "tet4": tc}


def _geometry(pair):
    return _linear_geometry() if pair == "linear" else quadratic_geometry()


def _linear_terms(kind, xyz):
    """Reference engineering B and measure per quadrature point for HEX8 (2x2x2) and TET4."""
    if kind == "tet4":
        rule = [(np.vstack((-np.ones(3), np.eye(3))), 1.0 / 6.0)]
    else:
        g = 1.0 / np.sqrt(3.0)
        rule = []
        for point in product((-g, g), repeat=3):
            factors = 1.0 + _HEX_CORNERS * np.asarray(point)
            natural = np.column_stack(
                [
                    _HEX_CORNERS[:, axis] * np.prod(np.delete(factors, axis, axis=1), axis=1) / 8
                    for axis in range(3)
                ]
            )
            rule.append((natural, 1.0))
    for natural, weight in rule:
        J = xyz.T @ natural
        grad = natural @ np.linalg.inv(J)
        B = np.zeros((6, xyz.size))
        for axis in range(3):
            B[axis, axis::3] = grad[:, axis]
        for row, (i, j) in enumerate(((0, 1), (0, 2), (1, 2)), 3):
            B[row, i::3] = grad[:, j]
            B[row, j::3] = grad[:, i]
        yield B, weight * np.linalg.det(J)


def _element_terms(kind, xyz):
    if kind in ("hex8", "tet4"):
        return _linear_terms(kind, xyz)
    return quadratic_terms(kind, xyz, 27)


def _elasticity(young, poisson):
    lam = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    mu = young / (2 * (1 + poisson))
    C = np.diag([2 * mu] * 3 + [mu] * 3)
    C[:3, :3] += lam
    return C


def _node_sets(points, blocks):
    sets = {}
    for kind, conn in blocks.items():
        nodes = np.unique(conn)
        coords = points[nodes]
        for axis in range(3):
            sets[f"{kind}_zero_{axis}"] = nodes[coords[:, axis] == coords[:, axis].min()]
        sets[f"{kind}_right"] = nodes[coords[:, 0] == coords[:, 0].max()]
        sets[f"{kind}_all"] = nodes
    return sets


def _write_case(path, pair, owners, loads, *, steps=1, permutation=False, node_sets=None):
    """Write the mesh and config; ``owners`` lists one material ID per element of each block."""
    points, blocks = _geometry(pair)
    hex_kind, tet_kind = blocks
    sets = _node_sets(points, blocks) if node_sets is None else node_sets
    regions = {owner: [] for owner in dict.fromkeys(owners)}
    cell_sets = {}
    for block_index in range(len(blocks)):
        for owner_index, (owner, region_ids) in enumerate(regions.items()):
            region = 10 * (block_index + 1) + owner_index
            region_ids.append(region)
            rows = [np.empty(0, dtype=int) for _ in blocks]
            rows[block_index] = np.flatnonzero(np.asarray(owners) == owner)
            cell_sets[str(region)] = rows
    mesh_path = path.with_suffix(".inp")
    meshio.write(
        mesh_path,
        meshio.Mesh(
            points,
            [(_MESH_TYPES[kind], conn) for kind, conn in blocks.items()],
            point_sets=sets,
            cell_sets=cell_sets,
        ),
    )
    stretch = {"type": "ramp", "start": 0.0, "end": 0.02, "t_end": float(steps)}
    dirichlet = [
        {"field": "displacement", "region": f"{kind}_zero_{axis}", "components": [c], "value": 0.0}
        for kind in blocks
        for axis, c in enumerate("xyz")
    ]
    dirichlet.append(
        {
            "field": "displacement",
            "region": f"{tet_kind}_right",
            "components": ["x"],
            "value": stretch if steps > 1 else 0.02,
        }
    )
    return {
        "name": path.stem,
        "mesh": {"file": str(mesh_path), "element_type": "mesh", "integration": "full"},
        "physics": {"mechanics": {"formulation": "small_strain"}},
        "materials": [
            {
                "id": owner,
                "regions": region_ids,
                "type": "Elastic",
                "Elastic": {"E": _MODULI[owner][0], "nu": _MODULI[owner][1], "rho": 1.0},
            }
            for owner, region_ids in regions.items()
        ],
        "boundary_conditions": {
            "dirichlet": dirichlet,
            "loads": [
                {"type": kind, "region": region.format(hex=hex_kind, tet=tet_kind), "value": value}
                for kind, region, value in loads
            ],
        },
        "solver": {
            "time": {"total": float(steps), "dt": 1.0, "n_steps": steps},
            "mechanical": {"load_predictor": "none", "rtol": 1.0e-13, "atol": 1.0e-15},
        },
        "optimization": {"field_allocation": "global", "enable_permutation": permutation},
        "output": {
            "directory": str(path.with_suffix("")),
            "format": "npz",
            "fields": ["displacement", "stress", "strain"],
        },
    }


def _manager(path, data):
    path.write_text(yaml.safe_dump(data))
    return UnifiedSimManager(path)


def _external_force(data, points):
    mesh = meshio.read(data["mesh"]["file"])
    force = np.zeros_like(points)
    for load in data["boundary_conditions"]["loads"]:
        value = np.asarray(load["value"], dtype=float)
        for node in mesh.point_sets[load["region"]]:
            force[node] += value
    return force


def _reference(data, pair, owners, *, time=1.0):
    """Stiffness, external force and the solved displacement at ``time``."""
    points, blocks = _geometry(pair)
    K = np.zeros((points.size, points.size))
    for kind, conn in blocks.items():
        for owner, nodes in zip(owners, conn, strict=True):
            C = _elasticity(*_MODULI[owner])
            dofs = (3 * nodes[:, None] + np.arange(3)).ravel()
            K[np.ix_(dofs, dofs)] += sum(
                (B.T @ C @ B) * measure for B, measure in _element_terms(kind, points[nodes])
            )
    mesh = meshio.read(data["mesh"]["file"])
    fixed = np.zeros(points.shape, dtype=bool)
    u = np.zeros_like(points)
    for bc in data["boundary_conditions"]["dirichlet"]:
        nodes = mesh.point_sets[bc["region"]]
        axis = "xyz".index(bc["components"][0])
        value = bc["value"]
        if isinstance(value, dict):
            value = value["end"] * time / value["t_end"]
        fixed[nodes, axis] = True
        u[nodes, axis] = value
    f = _external_force(data, points).ravel()
    free = ~fixed.ravel()
    u.ravel()[free] = np.linalg.solve(K[np.ix_(free, free)], (f - K @ u.ravel())[free])
    return K, f, u


def _assert_displacement(sim, expected):
    scale = np.abs(expected).max()
    np.testing.assert_allclose(sim.Displacement.to_numpy(), expected, rtol=0.0, atol=_RTOL * scale)


def _assert_residual_assembly(sim, K, f):
    """``Force = K u - f_ext`` at an arbitrary displacement, over every DOF."""
    points = sim.position.to_numpy()
    probe = 0.013 * np.sin(points + np.arange(3))
    sim.Displacement.from_numpy(probe)
    op = sim.components.fe_operators["mechanical"]
    op.update_operator(sim)
    op.assemble_residual(sim.Displacement, sim, sim.Force)
    expected = K @ probe.ravel() - f
    np.testing.assert_allclose(
        sim.Force.to_numpy().ravel(), expected, rtol=0.0, atol=_RTOL * np.abs(expected).max()
    )


_LOADS = (
    ("traction", "{hex}_right", _TRACTION),
    ("body_force", "{hex}_all", _HEX_BODY),
    ("body_force", "{tet}_all", _TET_BODY),
)


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
@pytest.mark.parametrize(
    ("pair", "permutation"),
    [
        pytest.param("linear", False, id="hex8_tet4"),
        pytest.param("linear", True, id="hex8_tet4_permuted"),
        pytest.param("quadratic", False, id="hex20_tet10"),
    ],
)
def test_mixed_nodal_loads_match_discrete_reference(tmp_path, pair, permutation):
    owners = [7, 101, 7]
    path = tmp_path / "loaded.yaml"
    data = _write_case(path, pair, owners, _LOADS, permutation=permutation)
    K, f, expected = _reference(data, pair, owners)
    sim = _manager(path, data)
    assert sorted(block.name for block in sim.element_blocks.values()) == sorted(_geometry(pair)[1])
    sim.run()
    _assert_displacement(sim, expected)

    # Every listed load acts on the free DOFs of the solution.
    unloaded = _reference(_write_case(tmp_path / "unloaded.yaml", pair, owners, ()), pair, owners)[
        2
    ]
    assert np.abs(expected - unloaded).max() > 1.0e3 * _RTOL * np.abs(expected).max()

    _assert_residual_assembly(sim, K, f)


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
def test_mixed_traction_on_the_other_block_changes_the_solution(tmp_path):
    owners = [7, 101, 7]
    moved = (("traction", "{tet}_right", _TRACTION), *_LOADS[1:])
    original = _reference(
        _write_case(tmp_path / "hex.yaml", "linear", owners, _LOADS), "linear", owners
    )[2]
    path = tmp_path / "tet.yaml"
    data = _write_case(path, "linear", owners, moved)
    expected = _reference(data, "linear", owners)[2]
    sim = _manager(path, data)
    sim.run()
    _assert_displacement(sim, expected)
    difference = np.abs(sim.Displacement.to_numpy() - original).max()
    assert difference > 1.0e6 * _RTOL * np.abs(original).max()


@pytest.mark.parametrize(
    ("kind", "value", "error", "message"),
    [
        pytest.param(
            "pressure",
            0.1,
            ConfigError,
            "requires analysis_type='explicit_dynamic'",
            id="pressure",
        ),
        pytest.param(
            "heat_flux",
            0.1,
            NotImplementedError,
            "heat_flux on 'hex8_right' is not supported",
            id="heat_flux",
        ),
    ],
)
def test_mixed_integrated_loads_are_refused_before_allocation(
    tmp_path, monkeypatch, kind, value, error, message
):
    monkeypatch.setattr(
        "tifem.Sim_managers.allocation.field_allocator.FieldAllocator.allocate",
        lambda **kwargs: pytest.fail("Unsupported mixed load reached field allocation"),
    )
    path = tmp_path / f"{kind}.yaml"
    data = _write_case(path, "linear", [7, 7, 7], ((kind, "{hex}_right", value),))
    with pytest.raises(error, match=message):
        _manager(path, data)


@pytest.mark.parametrize("nodes", [None, np.array([], dtype=np.int32)], ids=["missing", "empty"])
def test_mixed_load_region_must_resolve_before_allocation(tmp_path, monkeypatch, nodes):
    from tifem.Mesh.Mesh_base import MeshClass_base

    path = tmp_path / "unresolved.yaml"
    data = _write_case(path, "linear", [7, 7, 7], _LOADS)
    resolve = MeshClass_base.get_nodes_by_region

    def unresolved(mesh, name):
        return nodes if name == "tet4_all" else resolve(mesh, name)

    monkeypatch.setattr(MeshClass_base, "get_nodes_by_region", unresolved)
    monkeypatch.setattr(
        "tifem.Sim_managers.allocation.field_allocator.FieldAllocator.allocate",
        lambda **kwargs: pytest.fail("Unresolved load region reached field allocation"),
    )
    with pytest.raises(ValueError, match="body_force load region 'tet4_all' must resolve"):
        _manager(path, data)


def _restart_data(data, tmp_path, name):
    resumed = yaml.safe_load(yaml.safe_dump(data))
    resumed["name"] = name
    resumed["output"]["directory"] = str(tmp_path / name)
    resumed["restart"] = {
        "restart_from": data["restart"]["checkpoint_directory"],
        "restart_step": 1,
    }
    return resumed


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
def test_mixed_load_identity_guards_restart(tmp_path):
    owners = [7, 101, 7]
    path = tmp_path / "full.yaml"
    data = _write_case(path, "linear", owners, _LOADS, steps=2)
    data["restart"] = {
        "checkpoint_frequency": 1,
        "checkpoint_directory": str(tmp_path / "checkpoints"),
    }
    full = _manager(path, data)
    full.run()
    final = full.Displacement.to_numpy()
    _assert_displacement(full, _reference(data, "linear", owners, time=2.0)[2])

    resumed = _manager(tmp_path / "same.yaml", _restart_data(data, tmp_path, "same"))
    resumed.run()
    np.testing.assert_array_equal(resumed.Displacement.to_numpy(), final)

    changed_value = _restart_data(data, tmp_path, "value")
    changed_value["boundary_conditions"]["loads"][0]["value"] = [0.03, 0.02, -0.02]
    sim = _manager(tmp_path / "value.yaml", changed_value)
    with pytest.raises(ValueError, match="layout mismatch for boundary_hash"):
        sim.run()

    # Same mesh coordinates, connectivity and set name; only the set membership moves.
    points, blocks = _linear_geometry()
    sets = _node_sets(points, blocks)
    sets["hex8_right"] = sets["hex8_right"][:-1]
    moved_path = tmp_path / "moved.yaml"
    moved = _write_case(moved_path, "linear", owners, _LOADS, steps=2, node_sets=sets)
    moved_restart = _restart_data({**moved, "restart": data["restart"]}, tmp_path, "moved")
    sim = _manager(moved_path, moved_restart)
    named = r"the nodes of boundary_conditions\.loads\[0\] \(traction, region 'hex8_right'\) differ"
    with pytest.raises(ValueError, match=named):
        sim.run()


def _bar_geometry():
    """Unit-square HEX8 column and triangular-prism TET4 bar with ``x``-normal loaded ends."""
    points, blocks = _linear_geometry()
    sets = _node_sets(points, blocks)
    return points, blocks, sets


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
@pytest.mark.parametrize("swap", [False, True], ids=["hex7_tet101", "hex101_tet7"])
def test_mixed_powerlaw_uniaxial_load_matches_statics_and_oracle(tmp_path, swap):
    """Each block is a statically determinate bar under an end load of axial stress ``P``.

    Consistent end forces are ``P A / n`` per node (unit square, four nodes; half-unit
    triangle, three nodes), so every Gauss point carries ``sigma = (P, 0, 0, 0, 0, 0)``
    independent of the material. The independent oracle must reproduce that stress from the
    strain the solver found, with the owner of each block.
    """
    stress = {"hex8": 900.0, "tet4": 700.0}
    hex_owner, tet_owner = (101, 7) if swap else (7, 101)
    points, blocks, sets = _bar_geometry()
    path = tmp_path / "bar.yaml"
    mesh_path = path.with_suffix(".inp")
    cell_sets = {
        "11": [np.arange(3), np.empty(0, dtype=int)],
        "22": [np.empty(0, dtype=int), np.arange(3)],
    }
    meshio.write(
        mesh_path,
        meshio.Mesh(
            points,
            [(_MESH_TYPES[kind], conn) for kind, conn in blocks.items()],
            point_sets=sets,
            cell_sets=cell_sets,
        ),
    )
    plastic = {
        7: {"sigma0": 300.0, "m": 0.06},
        101: {"sigma0": 450.0, "m": 0.10},
    }
    owner_of = {"hex8": hex_owner, "tet4": tet_owner}
    region_of = {"hex8": 11, "tet4": 22}
    data = {
        "name": path.stem,
        "mesh": {"file": str(mesh_path), "element_type": "mesh", "integration": "full"},
        "physics": {"mechanics": {"formulation": "small_strain", "analysis_type": "quasi_static"}},
        "materials": [
            {
                "id": owner,
                "regions": [region_of[kind] for kind in blocks if owner_of[kind] == owner],
                "type": "PowerLawModel",
                "Elastic": {"E": 2.0e5, "nu": 0.3, "rho": 7800.0},
                "Plastic": {
                    "sigma0": plastic[owner]["sigma0"],
                    "eps0": 1.0e-3,
                    "n": 0.3,
                    "edot0": 1.0e-4,
                    "m": plastic[owner]["m"],
                    "k": 1.0,
                    "T_ref": 293.0,
                    "T_melt": 1793.0,
                },
                "Thermal": {"specific_heat": 0.5, "QT_factor": 0.9},
            }
            for owner in (7, 101)
        ],
        "boundary_conditions": {
            "dirichlet": [
                {
                    "field": "displacement",
                    "region": f"{kind}_zero_{axis}",
                    "components": [c],
                    "value": 0.0,
                }
                for kind in blocks
                for axis, c in enumerate("xyz")
            ],
            "loads": [
                {"type": "traction", "region": "hex8_right", "value": [stress["hex8"] / 4, 0, 0]},
                {
                    "type": "traction",
                    "region": "tet4_right",
                    "value": [stress["tet4"] * 0.5 / 3, 0, 0],
                },
            ],
        },
        "solver": {
            "time": {"total": 0.2, "dt": 0.1, "n_steps": 2, "cutback": {"enabled": False}},
            "mechanical": {"load_predictor": "none", "rtol": 1.0e-13, "atol": 1.0e-12},
        },
        "optimization": {"field_allocation": "global", "enable_permutation": False},
        "output": {
            "directory": str(path.with_suffix("")),
            "format": "npz",
            "fields": ["displacement", "stress", "strain", "peeq"],
        },
    }
    sim = _manager(path, data)
    cards = {card.id: card for card in sim.config.materials}
    previous = {}
    for block in sim.element_blocks.values():
        shape = (3, block.element.nGP)
        previous[block.name] = initial_state(np.zeros(shape), np.full(shape, ROOM_TEMPERATURE_K))
    real_advance = sim.strategy._advance
    checked = []

    def check_advance():
        result = real_advance()
        assert result.converged
        for block in sim.element_blocks.values():
            name = block.name
            live_stress = block.Stress.to_numpy()
            live_strain = block.Strain.to_numpy()
            statics = np.zeros_like(live_stress)
            statics[..., 0] = stress[name]
            np.testing.assert_allclose(live_stress, statics, rtol=0.0, atol=_RTOL * stress[name])
            # A uniform stress in a homogeneous bar gives one strain at every Gauss point.
            np.testing.assert_allclose(
                live_strain,
                np.broadcast_to(live_strain[0, 0], live_strain.shape),
                rtol=0.0,
                atol=KINEMATIC_RTOL * np.abs(live_strain).max(),
            )
            np.testing.assert_allclose(live_strain[..., 3:], 0.0, atol=1e-14)
            assert np.all(block.PEEQ.to_numpy() > 0.0)
            owners = [owner_of[name]] * 3
            oracle = advance_powerlaw(previous[name], live_strain, 1.0, cards, owners)
            np.testing.assert_allclose(
                oracle["Stress"] / stress[name],
                statics / stress[name],
                rtol=0.0,
                atol=CONSTITUTIVE_RTOL,
            )
            # The other card's law cannot carry the same stress at this strain.
            other = [7 if owner_of[name] == 101 else 101] * 3
            wrong = advance_powerlaw(previous[name], live_strain, 1.0, cards, other)
            assert np.abs(wrong["Stress"][..., 0] - stress[name]).max() > 1.0e3 * (
                CONSTITUTIVE_RTOL * stress[name]
            )
            previous[name] = oracle
            checked.append((result.time, name))
        return result

    sim.strategy._advance = check_advance
    sim.run()
    assert len(checked) == 4
