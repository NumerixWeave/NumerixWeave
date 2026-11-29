"""Assembly and restart for disconnected HEX20 and TET10 mechanics."""

import json
from pathlib import Path

import meshio
import numpy as np
import pytest
import taichi as ti
import yaml
from _helpers.higher_order_mixed_reference import (
    assembled,
    boundary_regions,
    constraints,
    elasticity,
    element_terms,
    geometry,
    gradients,
    reference_quadrature,
    write_mesh,
)

from tifem.Sim_managers.config.schema import MeshConfig
from tifem.Sim_managers.factories.element_factory import ElementFactory
from tifem.Sim_managers.unified_manager import UnifiedSimManager

_RTOL = 1.0e-10
_ATOL = 1.0e-12
_MODULI = {7: (2.0, 0.25), 101: (3.6, 0.30)}
_RULES = {"hex20": (20, 27), "tet10": (10, 4)}


def test_affine_hex20_full_rule_controls_six_additional_modes():
    points, blocks = geometry()
    C = elasticity(*_MODULI[7])

    def stiffness(kind, points_per_hex):
        xyz = points[blocks[kind][0]]
        return sum((B.T @ C @ B) * weight for B, weight in element_terms(kind, xyz, points_per_hex))

    reduced = stiffness("hex20", 8)
    full = stiffness("hex20", 27)
    tet = stiffness("tet10", 27)
    assert (np.linalg.matrix_rank(reduced), np.linalg.matrix_rank(full)) == (48, 54)
    assert np.linalg.matrix_rank(tet) == 24
    _, basis = np.linalg.eigh(reduced)
    nullspace = basis[:, :12]
    recovered = np.linalg.eigvalsh(nullspace.T @ full @ nullspace)
    np.testing.assert_allclose(recovered[:6], 0.0, atol=_ATOL)
    assert np.all(recovered[6:] > 0)


def _fixture(path, owners, reversed_permuted, steps):
    mesh = path.with_suffix(".inp")
    points, blocks, regions = write_mesh(mesh, owners)
    bcs = []
    for name, _, axis, value in boundary_regions(points, blocks):
        if steps > 1 and value:
            value = {"type": "ramp", "start": 0.0, "end": value, "t_end": float(steps)}
        bcs.append(
            {"field": "displacement", "region": name, "components": ["xyz"[axis]], "value": value}
        )
    order = list(regions)
    if reversed_permuted:
        order.reverse()
    return {
        "name": path.stem,
        "mesh": {"file": str(mesh), "element_type": "mesh", "integration": "full"},
        "physics": {"mechanics": {"formulation": "small_strain"}},
        "materials": [
            {
                "id": card,
                "regions": regions[card],
                "type": "Elastic",
                "Elastic": {"E": _MODULI[card][0], "nu": _MODULI[card][1], "rho": 1.0},
            }
            for card in order
        ],
        "boundary_conditions": {"dirichlet": bcs},
        "solver": {
            "time": {"total": float(steps), "dt": 1.0, "n_steps": steps},
            "mechanical": {"load_predictor": "none"},
        },
        "optimization": {"field_allocation": "global", "enable_permutation": reversed_permuted},
        "output": {
            "directory": str(path.with_suffix("")),
            "format": "npz",
            "fields": ["displacement", "stress", "strain"],
        },
    }


def _manager(path, data):
    path.write_text(yaml.safe_dump(data))
    return UnifiedSimManager(path)


def _reference(owners):
    points, blocks = geometry()
    cards = {card: elasticity(*_MODULI[card]) for card in set(owners)}
    K, local = assembled(points, blocks, cards, owners)
    displacement, fixed = constraints(points, blocks)
    free = ~fixed.ravel()
    Kff = K[np.ix_(free, free)]
    displacement.ravel()[free] = np.linalg.solve(Kff, -(K @ displacement.ravel())[free])
    return K, local, displacement, fixed


def _assert_equilibrium(sim, K, exact, fixed, previous=None):
    u = sim.Displacement.to_numpy().ravel()
    exact = exact.ravel()
    fixed = fixed.ravel()
    free = ~fixed
    np.testing.assert_array_equal(u[fixed], exact[fixed])
    start = np.where(fixed, exact, 0.0 if previous is None else previous.ravel())
    solver = sim.config.solver.mechanical
    threshold = max(solver.atol, solver.rtol * np.linalg.norm((K @ start)[free]))
    residual = np.linalg.norm((K @ u)[free])
    assert residual <= threshold
    eigenvalue = np.linalg.eigvalsh(K[np.ix_(free, free)])[0]
    assert eigenvalue > 0
    oracle_residual = np.linalg.norm((K @ exact)[free])
    assert np.linalg.norm(u[free] - exact[free]) <= (residual + oracle_residual) / eigenvalue


def _assert_routes(sim, owners, expected_domains):
    op = sim.components.fe_operators["mechanical"]
    assert sim._execution_storage._tl_scratch is None
    assert len(sim.domain_bindings) == expected_domains
    assert len(op.group_operators) == 2 * len(set(owners))
    assert [
        sim.config.materials[index].id for index in sim.domain_manager.mat_id_orig
    ] == owners * 2
    assert {block.name for block in sim.element_blocks.values()} == set(_RULES)
    for block in sim.element_blocks.values():
        nverts, nqp = _RULES[block.name]
        assert (block.nverts, block.element.nGP) == (nverts, nqp)
        expected_rule = np.array(
            [(*xyz, weight) for xyz, weight in reference_quadrature(block.name)]
        )
        np.testing.assert_allclose(
            block.element.GPs.to_numpy(), expected_rule, rtol=_RTOL, atol=_ATOL
        )
        assert all(tuple(field.shape) == (3, nqp) for field in block.state_fields.values())
        for name in ("position", "Displacement", "Force", "GlobalDiag"):
            assert getattr(block, name) is getattr(sim, name)
        groups = [sub.integrator for sub in op.group_operators if sub.integrator.Sim is block]
        visits = np.zeros(block.NELM, dtype=int)
        for integrator in groups:
            ids = integrator._group_elem.to_numpy()
            owner = owners[ids[0]]
            assert integrator._group_constit is sim.components.materials[owner]
            np.testing.assert_array_equal(
                ids,
                np.concatenate(
                    [
                        binding.elements.per_type
                        for binding in sim.domain_bindings
                        if sim.element_blocks[binding.element_type] is block
                        and binding.material_id == owner
                    ]
                ),
            )
            np.testing.assert_array_equal(np.sort(ids), np.flatnonzero(np.array(owners) == owner))
            np.add.at(visits, ids, 1)
        np.testing.assert_array_equal(visits, 1)


def _assert_assembly(sim, K, local, owners):
    points, _ = geometry()
    probe = 0.013 * np.sin(points + np.arange(3))
    direction = np.cos(points)
    action = ti.Vector.field(3, ti.f64, shape=sim.Nnodes)
    vector = ti.Vector.field(3, ti.f64, shape=sim.Nnodes)
    vector.from_numpy(direction)
    sim.Displacement.from_numpy(probe)
    op = sim.components.fe_operators["mechanical"]
    op.update_operator(sim)
    op.assemble_residual(sim.Displacement, sim, sim.Force)
    op.apply_A(vector, sim, action)
    force = sim.Force.to_numpy().ravel()
    for actual, expected in (
        (force, K @ probe.ravel()),
        (sim.GlobalDiag.to_numpy().ravel(), np.diag(K)),
        (action.to_numpy().ravel(), K @ direction.ravel()),
    ):
        np.testing.assert_allclose(actual, expected, rtol=_RTOL, atol=_ATOL)

    for block in sim.element_blocks.values():
        strain, stress = [], []
        by_owner = {owner: np.zeros(points.size) for owner in set(owners)}
        incident = {owner: set() for owner in set(owners)}
        for owner, (dofs, ke, C, terms) in zip(owners, local[block.name], strict=True):
            assert all(weight > 0 for _, weight in terms)
            local_u = probe.ravel()[dofs]
            engineering = np.array([B @ local_u for B, _ in terms])
            stress.append(engineering @ C.T)
            engineering[:, 3:] *= 0.5
            strain.append(engineering)
            by_owner[owner][dofs] += ke @ local_u
            incident[owner].update(dofs)
        np.testing.assert_allclose(block.Strain.to_numpy(), strain, rtol=_RTOL, atol=_ATOL)
        np.testing.assert_allclose(block.Stress.to_numpy(), stress, rtol=_RTOL, atol=_ATOL)
        if len(by_owner) == 2:
            shared = sorted(incident[7] & incident[101])
            assert shared and np.any(by_owner[7][shared]) and np.any(by_owner[101][shared])
            np.testing.assert_allclose(
                force[shared], (by_owner[7] + by_owner[101])[shared], rtol=_RTOL, atol=_ATOL
            )


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime")
def test_quadratic_mixed_one_card_matches_uniaxial_patch(tmp_path):
    owners = [7, 7, 7]
    path = tmp_path / "single.yaml"
    sim = _manager(path, _fixture(path, owners, False, 1))
    legacy = ElementFactory.create(
        MeshConfig(file=sim.config.mesh.file, element_type="hex20", integration="full"),
        sim.config.physics,
    )
    assert (legacy.nGP, legacy.nGP_full) == (8, 27)
    _assert_routes(sim, owners, 2)
    K, local, exact, fixed = _reference(owners)
    points, blocks = geometry()
    for kind, conn in blocks.items():
        ids = np.unique(conn)
        xyz = points[ids]
        axial = (0.04 if kind == "hex20" else 0.02) / np.ptp(xyz[:, 0])
        np.testing.assert_allclose(
            exact[ids],
            (xyz - xyz.min(axis=0)) * [axial, -0.25 * axial, -0.25 * axial],
            rtol=_RTOL,
            atol=_ATOL,
        )
    sim.run()
    _assert_equilibrium(sim, K, exact, fixed)
    _assert_assembly(sim, K, local, owners)


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime")
@pytest.mark.parametrize(
    "reversed_permuted", [False, True], ids=["original_order", "reversed_permuted"]
)
def test_quadratic_mixed_restarts_reordered(tmp_path, monkeypatch, reversed_permuted):
    owners = [7, 101, 7]
    K, local, exact, fixed = _reference(owners)
    path = tmp_path / "writer.yaml"
    data = _fixture(path, owners, reversed_permuted, 3)
    data["solver"]["time"]["cutback"] = {"enabled": True}
    directory = tmp_path / "checkpoints"
    data["restart"] = {"checkpoint_frequency": 1, "checkpoint_directory": str(directory)}
    writer = _manager(path, data)
    order = [101, 7] if reversed_permuted else [7, 101]
    assert [card.id for card in writer.config.materials] == order
    _assert_routes(writer, owners, 4 if reversed_permuted else 6)

    trial_times = []
    original_solve = writer.strategy._newton_solve

    def fail_first_trial(r_ref=None):
        trial_times.append(writer.strategy._step_end_time())
        if len(trial_times) == 1:
            writer.Displacement.from_numpy(exact)
            sub = writer.components.fe_operators["mechanical"].group_operators[0]
            sub.assemble_residual(writer.Displacement, writer, writer.Force)
            touched = sub.integrator.Sim
            ids = sub.integrator._group_elem.to_numpy()
            assert np.any(touched.Stress.to_numpy()[ids])
            assert not np.any(touched.Stress.to_numpy()[np.setdiff1d(np.arange(3), ids)])
            for block in writer.element_blocks.values():
                block.Stress0.fill(9.0)
            writer.strategy._last_newton_diagnostics = {"status": "max_iters"}
            return False, 1, 1.0
        if len(trial_times) == 2:
            for field in (writer.Displacement, writer.Displacement0, writer.Force):
                np.testing.assert_array_equal(field.to_numpy(), 0.0)
            for block in writer.element_blocks.values():
                for field in block.state_fields.values():
                    np.testing.assert_array_equal(field.to_numpy(), 0.0)
        return original_solve(r_ref=r_ref)

    writer_rows = {}
    original_save = writer.strategy._checkpoint_save

    def capture_writer_rows(step):
        if step == 1:
            for block in writer.element_blocks.values():
                writer_rows.update(
                    (name, field.to_numpy()) for name, field in block.state_fields.items()
                )
        original_save(step)

    monkeypatch.setattr(writer.strategy, "_newton_solve", fail_first_trial)
    monkeypatch.setattr(writer.strategy, "_checkpoint_save", capture_writer_rows)
    writer.run()
    assert trial_times[:3] == [1.0, 0.5, 1.0]
    checkpoint = directory / "step_00000001"
    metadata = json.loads((checkpoint / "metadata.json").read_text())
    assert metadata["layout_version"] == 2
    from tifem.Sim_managers.strategies.checkpoint import identity_array_digest

    assert metadata["identity"]["material_ids"] == identity_array_digest(owners * 2)
    assert metadata["identity"]["quadrature"] == {
        "hex20": {"integration": "full", "gauss_points": 27, "vertices": 20},
        "tet10": {"integration": "standard", "gauss_points": 4, "vertices": 10},
    }
    with np.load(checkpoint / "fields.npz") as source:
        accepted = {name: source[name] for name in source.files}
    assert {name for name in accepted if "." in name} == set(writer_rows)
    for name, field in writer_rows.items():
        np.testing.assert_array_equal(accepted[name], field)
    _assert_equilibrium(writer, K, exact, fixed, previous=accepted["Displacement"])

    data["name"] = "reader"
    data["materials"].reverse()
    data["optimization"]["enable_permutation"] = not reversed_permuted
    data["output"]["directory"] = str(tmp_path / "reader")
    data["restart"] = {"restart_from": str(directory), "restart_step": 1}
    reader = _manager(tmp_path / "reader.yaml", data)
    assert [card.id for card in reader.config.materials] == order[::-1]
    assert not np.array_equal(writer.domain_manager.perm2orig, reader.domain_manager.perm2orig)
    _assert_routes(reader, owners, 6 if reversed_permuted else 4)
    original_step = reader.strategy._step
    loaded = False

    def check_restored():
        nonlocal loaded
        if not loaded:
            assert reader.strategy._time == 2.0
            for field in ("Displacement", "Displacement0"):
                np.testing.assert_array_equal(getattr(reader, field).to_numpy(), accepted[field])
            for block in reader.element_blocks.values():
                for name, field in block.state_fields.items():
                    np.testing.assert_array_equal(field.to_numpy(), accepted[name])
            loaded = True
        return original_step()

    monkeypatch.setattr(reader.strategy, "_step", check_restored)
    reader.run()
    assert loaded
    _assert_equilibrium(reader, K, exact, fixed, previous=accepted["Displacement"])
    for block in reader.element_blocks.values():
        ids = np.load(tmp_path / "reader" / "step_00000002" / f"element_ids_{block.name}.npy")
        np.testing.assert_array_equal(ids, block.original_ids)
        assert metadata["identity"]["state_blocks"][block.name][
            "original_element_ids"
        ] == identity_array_digest(ids)
        for quantity in ("stress", "strain"):
            filename = f"{quantity}_{block.name}.npy"
            actual = np.load(tmp_path / "reader" / "step_00000002" / filename)
            baseline = np.load(tmp_path / "writer" / "step_00000002" / filename)
            assert actual.shape == (3, _RULES[block.name][1], 6)
            np.testing.assert_allclose(actual, baseline, rtol=_RTOL, atol=_ATOL)
    _assert_assembly(reader, K, local, owners)


@pytest.mark.parametrize(
    "invalid_mesh", ["reduced_rule", "shared_node"], ids=["reduced_rule", "shared_node"]
)
def test_quadratic_mixed_rejects_unsupported_mesh_before_allocation(
    tmp_path, monkeypatch, invalid_mesh
):
    path = tmp_path / "invalid.yaml"
    data = _fixture(path, [7, 7, 7], False, 1)
    if invalid_mesh == "reduced_rule":
        data["mesh"]["integration"] = "reduced"
        message = "full HEX20"
    else:
        mesh_path = Path(data["mesh"]["file"])
        mesh = meshio.read(mesh_path)
        hex_block, tet_block = mesh.cells
        tet_block.data[0, 0] = hex_block.data[0, 0]
        meshio.write(mesh_path, mesh)
        message = "disjoint node IDs"
    monkeypatch.setattr(
        "tifem.Sim_managers.allocation.field_allocator.FieldAllocator.allocate",
        lambda **kwargs: pytest.fail("Unsupported route reached field allocation"),
    )
    with pytest.raises(NotImplementedError, match=message):
        _manager(path, data)


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("folded_tet", "tetrahedron10 original element ID 5.*Gauss point 1"),
        ("nonfinite_hex", "hexahedron20 original element ID 0.*determinant nan"),
    ],
)
@pytest.mark.usefixtures("fresh_taichi_cpu_runtime")
def test_quadratic_mixed_rejects_invalid_reference_geometry(tmp_path, monkeypatch, damage, message):
    path = tmp_path / "invalid_geometry.yaml"
    data = _fixture(path, [7, 7, 7], False, 1)
    mesh_path = Path(data["mesh"]["file"])
    mesh = meshio.read(mesh_path)
    hex_block, tet_block = mesh.cells
    if damage == "folded_tet":
        row = tet_block.data[-1]
        mesh.points[row[4]] += mesh.points[row[1]] - mesh.points[row[0]]
        det = [
            np.linalg.det(mesh.points[row].T @ gradients("tet10", xi))
            for xi, _ in reference_quadrature("tet10")
        ]
        assert det[1] < 0.0 and min(det[0], *det[2:]) > 0.0
    else:
        mesh.points[hex_block.data[0, 8], 0] = np.nan
    meshio.write(mesh_path, mesh)
    monkeypatch.setattr(
        "tifem.Sim_managers.allocation.field_allocator.FieldAllocator.allocate",
        lambda **kwargs: pytest.fail("Invalid geometry reached field allocation"),
    )
    with pytest.raises(ValueError, match=message):
        _manager(path, data)
