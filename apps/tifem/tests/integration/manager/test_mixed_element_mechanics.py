"""Normal-manager checks for disconnected full HEX8 and standard TET4 bodies."""

import json
import shutil
from itertools import product
from pathlib import Path

import meshio
import numpy as np
import pytest
import taichi as ti
import yaml

from tifem.Sim_managers.unified_manager import UnifiedSimManager

_RTOL = 1.0e-10
_ATOL = 1.0e-12
_E = 2.0
_NU = 0.25
_HEX_STRAIN = 0.02
_TET_STRAIN = 0.03

_HEX_POINTS = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1, 2)])
_TET_POINTS = np.array([[4, 0, 0], [5, 0, 0], [4, 1, 0], [4, 0, 1]])
_HEX_CONN = np.array([[1, 2, 5, 4, 7, 8, 11, 10], [0, 1, 4, 3, 6, 7, 10, 9]])
_TET_CONN = np.array([[0, 1, 2, 3]])


def _write_fixture(
    path: Path,
    kind: str,
    *,
    permutation: bool = True,
    connected: bool = False,
    nonuniform_hex: bool = False,
) -> dict:
    points = []
    cells = []
    node_sets = {}
    regions = []
    bcs = []
    bodies = [
        ("hex8", "hexahedron", _HEX_POINTS, _HEX_CONN, _HEX_STRAIN, 7),
        ("tet4", "tetra", _TET_POINTS, _TET_CONN, _TET_STRAIN, 11),
    ]
    for name, cell_type, coords, conn, axial, region_id in bodies:
        if kind not in ("mesh", name):
            continue
        offset = sum(len(body) for body in points)
        points.append(coords)
        global_conn = conn + offset
        if connected and name == "tet4":
            global_conn[0, 0] = 0
        cells.append((cell_type, global_conn))
        regions.append(region_id)
        for region, axis, loc, value in (
            ("left", 0, coords[:, 0].min(), 0.0),
            ("right", 0, coords[:, 0].max(), axial * np.ptp(coords[:, 0])),
            ("plane_y", 1, 0, 0.0),
            ("plane_z", 2, 0, 0.0),
        ):
            key = f"{name}_{region}"
            node_sets[key] = np.flatnonzero(coords[:, axis] == loc) + offset
            bcs.append(
                {
                    "field": "displacement",
                    "region": key,
                    "components": ["xyz"[axis]],
                    "value": float(value),
                }
            )
        if nonuniform_hex and name == "hex8":
            node_sets["hex8_tip"] = np.flatnonzero(np.all(coords == [2, 1, 1], axis=1)) + offset
            bcs.append(
                {
                    "field": "displacement",
                    "region": "hex8_tip",
                    "components": ["y"],
                    "value": 0.003,
                }
            )
    mesh_path = path.with_suffix(".inp")
    meshio.write(
        mesh_path,
        meshio.Mesh(
            np.concatenate(points),
            cells,
            point_sets=node_sets,
            cell_sets={
                str(region): [
                    np.arange(len(conn)) if index == owner else np.array([], dtype=int)
                    for index, (_, conn) in enumerate(cells)
                ]
                for owner, region in enumerate(regions)
            },
        ),
    )
    return {
        "name": path.stem,
        "mesh": {"file": str(mesh_path), "element_type": kind},
        "physics": {"mechanics": {"formulation": "small_strain"}},
        "materials": [
            {
                "id": 101,
                "regions": regions,
                "type": "Elastic",
                "Elastic": {"E": _E, "nu": _NU, "rho": 1.0},
            }
        ],
        "boundary_conditions": {"dirichlet": bcs},
        "solver": {
            "time": {"total": 1.0, "dt": 1.0, "n_steps": 1, "cutback": {"enabled": False}},
            "mechanical": {"load_predictor": "none"},
        },
        "optimization": {"field_allocation": "global", "enable_permutation": permutation},
        "output": {
            "directory": str(path.with_suffix("")),
            "format": "npz",
            "fields": ["displacement"],
        },
    }


def _write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data))
    return path


def _elastic_matrix(young: float, poisson: float) -> np.ndarray:
    lam = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    mu = young / (2 * (1 + poisson))
    elasticity = np.diag([2 * mu] * 3 + [mu] * 3)
    elasticity[:3, :3] += lam
    return elasticity


def _reference_element_terms(points: np.ndarray, conn: np.ndarray):
    """Return original element DOFs and reference engineering B/measure for each GP."""
    nverts = conn.shape[1]
    if nverts == 4:
        gradients = [(np.vstack((-np.ones(3), np.eye(3))), 1 / 6)]
    else:
        corners = np.array(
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
        gradients = []
        gauss = 1.0 / np.sqrt(3.0)
        for qp in product((-gauss, gauss), repeat=3):
            dN = np.empty((nverts, 3))
            for axis in range(3):
                other = [i for i in range(3) if i != axis]
                factors = 1 + corners[:, other] * np.asarray(qp)[other]
                dN[:, axis] = corners[:, axis] * np.prod(factors, axis=1) / 8
            gradients.append((dN, 1.0))

    for nodes in conn:
        dofs = (3 * nodes[:, None] + np.arange(3)).ravel()
        terms = []
        for natural, weight in gradients:
            J = points[nodes].T @ natural
            grad = natural @ np.linalg.inv(J)
            B = np.zeros((6, 3 * nverts))
            for axis in range(3):
                B[axis, axis::3] = grad[:, axis]
            for row, (i, j) in enumerate(((0, 1), (0, 2), (1, 2)), start=3):
                B[row, i::3] = grad[:, j]
                B[row, j::3] = grad[:, i]
            terms.append((B, weight * np.linalg.det(J)))
        yield dofs, terms


def _reference_tangent(points: np.ndarray, conn: np.ndarray) -> np.ndarray:
    """Assemble the small-strain tangent from reference shape functions and Hooke's law."""
    K = np.zeros((points.size, points.size))
    elasticity = _elastic_matrix(_E, _NU)
    for dofs, terms in _reference_element_terms(points, conn):
        for B, measure in terms:
            K[np.ix_(dofs, dofs)] += (B.T @ elasticity @ B) * measure
    return K


def _manufactured_state(points: np.ndarray, axial: float) -> tuple[np.ndarray, np.ndarray]:
    exact = (points - points.min(axis=0)) * [axial, -_NU * axial, -_NU * axial]
    fixed = points == points.min(axis=0)
    fixed[:, 0] |= points[:, 0] == points[:, 0].max()
    return exact, fixed


def _check_equilibrium(manager, K, exact, fixed, *, previous=None):
    u = manager.Displacement.to_numpy().ravel()
    exact = exact.ravel()
    fixed = fixed.ravel()
    free = ~fixed
    np.testing.assert_array_equal(u[fixed], exact[fixed])
    start = np.where(fixed, exact, 0.0 if previous is None else previous.ravel())
    solver = manager.config.solver.mechanical
    threshold = max(solver.atol, solver.rtol * np.linalg.norm((K @ start)[free]))
    residual = np.linalg.norm((K @ u)[free])
    assert residual <= threshold

    # Kff maps the free displacement error to the residual error.
    eigenvalue = np.linalg.eigvalsh(K[np.ix_(free, free)])[0]
    reference_residual = np.linalg.norm((K @ exact)[free])
    assert eigenvalue > 0.0
    assert np.linalg.norm(u[free] - exact[free]) <= (residual + reference_residual) / eigenvalue


def _assembly(manager, displacement) -> tuple[np.ndarray, ...]:
    manager.Displacement.from_numpy(displacement)
    op = manager.components.fe_operators["mechanical"]
    op.update_operator(manager)
    op.assemble_residual(manager.Displacement, manager, manager.Force)
    vec = ti.Vector.field(3, ti.f64, shape=manager.Nnodes)
    result = ti.Vector.field(3, ti.f64, shape=manager.Nnodes)
    vec.from_numpy(np.cos(manager.position.to_numpy()))
    op.apply_A(vec, manager, result)
    return tuple(field.to_numpy() for field in (manager.Force, manager.GlobalDiag, result))


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
@pytest.mark.parametrize("permutation", [True, False])
def test_disconnected_hex8_tet4_matches_separate_managers(tmp_path, permutation):
    path = tmp_path / "mixed.yaml"
    data = _write_fixture(path, "mesh", permutation=permutation)
    mixed = UnifiedSimManager(_write_yaml(path, data))
    assert mixed.domain_manager.perm2orig.tolist() == ([1, 0, 2] if permutation else [0, 1, 2])
    bindings = mixed.domain_bindings
    np.testing.assert_array_equal(
        np.sort(np.concatenate([binding.elements.original for binding in bindings])), [0, 1, 2]
    )
    assert all(binding.constitutive is mixed.components.materials[101] for binding in bindings)
    names = {
        binding.element_type: mixed.element_blocks[binding.element_type].name
        for binding in bindings
    }
    assert set(names.values()) == {"hex8", "tet4"}
    for binding in bindings:
        is_hex = names[binding.element_type] == "hex8"
        original = ([1, 0] if permutation else [0, 1]) if is_hex else [2]
        np.testing.assert_array_equal(binding.elements.original, original)
        np.testing.assert_array_equal(binding.elements.per_type, original if is_hex else [0])

    hex_u, hex_fixed = _manufactured_state(_HEX_POINTS, _HEX_STRAIN)
    tet_u, tet_fixed = _manufactured_state(_TET_POINTS, _TET_STRAIN)
    exact = np.concatenate((hex_u, tet_u))
    fixed = np.concatenate((hex_fixed, tet_fixed))
    hex_K = _reference_tangent(_HEX_POINTS, _HEX_CONN)
    tet_K = _reference_tangent(_TET_POINTS, _TET_CONN)
    mixed_K = np.zeros((exact.size, exact.size))
    mixed_K[: hex_u.size, : hex_u.size] = hex_K
    mixed_K[hex_u.size :, hex_u.size :] = tet_K

    mixed.run()
    _check_equilibrium(mixed, mixed_K, exact, fixed)
    np.testing.assert_array_equal(
        np.load(Path(data["output"]["directory"]) / "step_00000000" / "displacement.npy"),
        mixed.Displacement.to_numpy(),
    )
    blocks = {block.name: block for block in mixed.element_blocks.values()}
    for block in blocks.values():
        np.testing.assert_array_equal(block.Stress0.to_numpy(), block.Stress.to_numpy())
        np.testing.assert_array_equal(block.Strain0.to_numpy(), block.Strain.to_numpy())
    mixed_outputs = _assembly(mixed, exact)

    bodies = [
        ("hex8", _HEX_POINTS, _HEX_CONN, _HEX_STRAIN, 0, 8, hex_K, hex_u, hex_fixed),
        ("tet4", _TET_POINTS, _TET_CONN, _TET_STRAIN, len(_HEX_POINTS), 1, tet_K, tet_u, tet_fixed),
    ]
    for name, points, conn, axial, offset, ngp, K, body_u, body_fixed in bodies:
        block = blocks[name]
        assert block.Displacement is mixed.Displacement
        assert block.Force is mixed.Force
        assert block.GlobalDiag is mixed.GlobalDiag
        np.testing.assert_array_equal(block.ICON.to_numpy(), conn + offset)
        nverts = conn.shape[1]
        assert block.Ktangent.shape == (len(conn), 3 * nverts, 3 * nverts)
        assert block.Stress.shape == (len(conn), ngp)
        assert block.Strain.shape == (len(conn), ngp)

        single_path = tmp_path / f"{name}.yaml"
        single_data = _write_fixture(single_path, name, permutation=permutation)
        single = UnifiedSimManager(_write_yaml(single_path, single_data))
        single.run()
        _check_equilibrium(single, K, body_u, body_fixed)

        nodes = slice(offset, offset + len(points))
        reference_outputs = (
            K @ body_u.ravel(),
            np.diag(K),
            K @ np.cos(points).ravel(),
        )
        for mixed_value, single_value, reference in zip(
            mixed_outputs, _assembly(single, body_u), reference_outputs, strict=True
        ):
            np.testing.assert_allclose(mixed_value[nodes], single_value, rtol=_RTOL, atol=_ATOL)
            np.testing.assert_allclose(
                mixed_value[nodes].ravel(), reference, rtol=_RTOL, atol=_ATOL
            )

        expected_stress = np.broadcast_to([_E * axial, 0, 0, 0, 0, 0], (len(conn), ngp, 6))
        expected_strain = np.broadcast_to(
            [axial, -_NU * axial, -_NU * axial, 0, 0, 0], (len(conn), ngp, 6)
        )
        for mixed_field, single_field, expected in (
            (block.Stress, single.Stress, expected_stress),
            (block.Strain, single.Strain, expected_strain),
        ):
            actual = mixed_field.to_numpy()
            np.testing.assert_allclose(actual, single_field.to_numpy(), rtol=_RTOL, atol=_ATOL)
            np.testing.assert_allclose(actual, expected, rtol=_RTOL, atol=_ATOL)


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
@pytest.mark.parametrize(
    "mechanical",
    [
        {"linear_solver": "gmres", "preconditioner": "none"},
        {"linear_solver": "bicgstab", "preconditioner": "diagonal", "load_predictor": "tangent"},
        {"type": "newton_raphson"},
    ],
    ids=["gmres_identity", "bicgstab_tangent_predictor", "newton_raphson"],
)
def test_disconnected_hex8_tet4_solver_options_reach_equilibrium(tmp_path, mechanical):
    path = tmp_path / "mixed.yaml"
    data = _write_fixture(path, "mesh", permutation=False)
    data["solver"]["mechanical"].update(mechanical)
    mixed = UnifiedSimManager(_write_yaml(path, data))
    hex_u, hex_fixed = _manufactured_state(_HEX_POINTS, _HEX_STRAIN)
    tet_u, tet_fixed = _manufactured_state(_TET_POINTS, _TET_STRAIN)
    exact = np.concatenate((hex_u, tet_u))
    fixed = np.concatenate((hex_fixed, tet_fixed))
    mixed_K = np.zeros((exact.size, exact.size))
    mixed_K[: hex_u.size, : hex_u.size] = _reference_tangent(_HEX_POINTS, _HEX_CONN)
    mixed_K[hex_u.size :, hex_u.size :] = _reference_tangent(_TET_POINTS, _TET_CONN)
    mixed.run()
    _check_equilibrium(mixed, mixed_K, exact, fixed)


def test_mixed_block_jacobi_is_refused(tmp_path):
    path = tmp_path / "mixed.yaml"
    data = _write_fixture(path, "mesh")
    data["solver"]["mechanical"]["preconditioner"] = "block_jacobi"
    with pytest.raises(NotImplementedError, match="identity or diagonal preconditioning"):
        UnifiedSimManager(_write_yaml(path, data))


@pytest.mark.parametrize(
    ("section", "setting", "value", "message"),
    [
        ("mesh", "integration", "reduced", "full HEX8"),
        ("output", "format", "vtu", "support NPZ output"),
        ("output", "fields", ["temperature"], "per-type stress and strain"),
        ("optimization", "ti_type", "f32", "global f64"),
    ],
)
def test_mixed_options_fail_before_field_allocation(
    tmp_path, monkeypatch, section, setting, value, message
):
    path = tmp_path / "mixed.yaml"
    data = _write_fixture(path, "mesh")
    data.setdefault(section, {})[setting] = value
    monkeypatch.setattr(
        "tifem.Sim_managers.allocation.field_allocator.FieldAllocator.allocate",
        lambda **kwargs: pytest.fail("Unsupported route reached field allocation"),
    )
    with pytest.raises(NotImplementedError, match=message):
        UnifiedSimManager(_write_yaml(path, data))


def test_mixed_connected_mesh_is_refused(tmp_path):
    path = tmp_path / "connected.yaml"
    data = _write_fixture(path, "mesh", connected=True)
    with pytest.raises(NotImplementedError, match="disjoint node IDs"):
        UnifiedSimManager(_write_yaml(path, data))


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
def test_mixed_cutback_and_checkpoint_resume_with_per_type_output(tmp_path, monkeypatch):
    source_path = tmp_path / "full.yaml"
    data = _write_fixture(source_path, "mesh", nonuniform_hex=True)
    data["solver"]["time"].update(total=3.0, n_steps=3, cutback={"enabled": True})
    for dbc in data["boundary_conditions"]["dirichlet"]:
        if dbc["value"]:
            dbc["value"] = {"type": "ramp", "start": 0.0, "end": dbc["value"], "t_end": 3.0}
    data["output"]["fields"] = ["displacement", "stress", "strain"]
    checkpoint_directory = tmp_path / "checkpoints"
    data["restart"] = {"checkpoint_frequency": 1, "checkpoint_directory": str(checkpoint_directory)}

    full = UnifiedSimManager(_write_yaml(source_path, data))
    mixed = full.components.fe_operators["mechanical"]
    real_newton = full.strategy._newton_solve
    first, second = (operator.integrator.Sim for operator in mixed.group_operators)
    hex_owner, tet_owner = full.domain_bindings
    np.testing.assert_array_equal(hex_owner.elements.per_type, [1, 0])
    np.testing.assert_array_equal(tet_owner.elements.per_type, [0])
    trial_times = []
    restored = False

    def fail_first_trial(r_ref=None):
        nonlocal restored
        trial_times.append(full.strategy._step_end_time())
        if len(trial_times) == 1:
            affine, _ = _manufactured_state(_HEX_POINTS, _HEX_STRAIN)
            full.Displacement.from_numpy(np.vstack((affine, np.zeros_like(_TET_POINTS))))
            mixed.group_operators[0].assemble_residual(full.Displacement, full, full.Force)
            assert np.any(first.Stress.to_numpy())
            assert not np.any(second.Stress.to_numpy())
            first.Stress0.fill(7.0)
            first.Strain0.fill(9.0)
            full.strategy._last_newton_diagnostics = {"status": "stagnated"}
            return False, 1, 1.0
        if len(trial_times) == 2:
            for field in (*first.state_fields.values(), *second.state_fields.values()):
                np.testing.assert_array_equal(field.to_numpy(), 0.0)
            np.testing.assert_array_equal(full.Displacement.to_numpy(), 0.0)
            np.testing.assert_array_equal(full.Displacement0.to_numpy(), 0.0)
            np.testing.assert_array_equal(full.Force.to_numpy(), 0.0)
            restored = True
        return real_newton(r_ref=r_ref)

    original_gp = {}
    save = full.strategy._checkpoint_save

    def record_checkpoint_original_rows(step):
        if step == 1:
            for block in (first, second):
                for name, field in block.state_fields.items():
                    original_gp[name] = field.to_numpy()
        save(step)

    monkeypatch.setattr(full.strategy, "_checkpoint_save", record_checkpoint_original_rows)
    monkeypatch.setattr(full.strategy, "_newton_solve", fail_first_trial)
    full.run()
    assert restored
    assert trial_times[:3] == [1.0, 0.5, 1.0]
    checkpoint = checkpoint_directory / "step_00000001"
    metadata = json.loads((checkpoint / "metadata.json").read_text())
    assert metadata["layout_version"] == 2
    assert metadata["identity"]["quadrature"] == {
        "hex8": {"integration": "full", "gauss_points": 8, "vertices": 8},
        "tet4": {"integration": "standard", "gauss_points": 1, "vertices": 4},
    }
    from tifem.Sim_managers.strategies.checkpoint import identity_array_digest

    blocks = metadata["identity"]["state_blocks"]
    assert blocks["hex8"]["original_element_ids"] == identity_array_digest([0, 1])
    assert blocks["tet4"]["original_element_ids"] == identity_array_digest([2])
    assert metadata["identity"]["material_ids"] == identity_array_digest([101, 101, 101])
    with np.load(checkpoint / "fields.npz") as source:
        checkpoint_fields = {name: source[name] for name in source.files}
    typed_fields = {*first.state_fields, *second.state_fields}
    assert {name for name in checkpoint_fields if "." in name} == typed_fields
    assert not np.allclose(*original_gp["hex8.Stress"], rtol=_RTOL, atol=_ATOL)
    for name, values in original_gp.items():
        np.testing.assert_array_equal(checkpoint_fields[name], values)

    resume_path = tmp_path / "resume.yaml"
    data["name"] = "resume"
    data["optimization"]["enable_permutation"] = False
    data["output"]["directory"] = str(tmp_path / "resume-output")
    data["restart"] = {"restart_from": str(checkpoint_directory), "restart_step": 1}
    resumed = UnifiedSimManager(_write_yaml(resume_path, data))
    assert resumed.domain_manager.perm2orig.tolist() == [0, 1, 2]
    hex_owner, tet_owner = resumed.domain_bindings
    np.testing.assert_array_equal(hex_owner.elements.per_type, [0, 1])
    np.testing.assert_array_equal(tet_owner.elements.per_type, [0])
    for manager in (full, resumed):
        for block in manager.element_blocks.values():
            for name in ("position", "Displacement", "Force", "GlobalDiag"):
                assert getattr(block, name) is getattr(manager, name)

    invalid_root = tmp_path / "invalid"
    invalid_checkpoint = invalid_root / checkpoint.name
    invalid_checkpoint.mkdir(parents=True)
    missing = "tet4.Stress0"
    metadata["field_names"].remove(missing)
    metadata["n_fields"] -= 1
    (invalid_checkpoint / "metadata.json").write_text(json.dumps(metadata))
    np.savez(
        invalid_checkpoint / "fields.npz",
        **{name: field for name, field in checkpoint_fields.items() if name != missing},
    )
    resumed_fields = {
        "Displacement": resumed.Displacement,
        "Displacement0": resumed.Displacement0,
        **{
            name: field
            for block in resumed.element_blocks.values()
            for name, field in block.state_fields.items()
        },
    }
    for field in resumed_fields.values():
        field.fill(4.0)
    resumed.config.restart.restart_from = invalid_root
    with pytest.raises(ValueError, match=r"missing=\['tet4\.Stress0'\]"):
        resumed.strategy._checkpoint_load()
    for field in resumed_fields.values():
        np.testing.assert_array_equal(field.to_numpy(), 4.0)
    resumed.config.restart.restart_from = checkpoint_directory

    real_step = resumed.strategy._step
    loaded = False

    def check_loaded_trial_start():
        nonlocal loaded
        if not loaded:
            assert resumed.strategy._time == 2.0
            for name, field in resumed_fields.items():
                np.testing.assert_array_equal(field.to_numpy(), checkpoint_fields[name])
            loaded = True
        return real_step()

    monkeypatch.setattr(resumed.strategy, "_step", check_loaded_trial_start)
    resumed.run()
    assert loaded
    for name, field in resumed_fields.items():
        full_fields = {**first.state_fields, **second.state_fields}
        full_field = full_fields[name] if name in full_fields else getattr(full, name)
        np.testing.assert_allclose(field.to_numpy(), full_field.to_numpy(), rtol=_RTOL, atol=_ATOL)

    uninterrupted = tmp_path / "full" / "step_00000002"
    restarted = tmp_path / "resume-output" / "step_00000002"
    assert not (restarted / "stress.npy").exists()
    for block, ids in zip((first, second), ([0, 1], [2]), strict=True):
        np.testing.assert_array_equal(np.load(restarted / f"element_ids_{block.name}.npy"), ids)
        for quantity, field in (("stress", block.Stress), ("strain", block.Strain)):
            filename = f"{quantity}_{block.name}.npy"
            values = np.load(restarted / filename)
            assert values.shape == (block.NELM, block.element.nGP, 6)
            np.testing.assert_allclose(
                values, np.load(uninterrupted / filename), rtol=_RTOL, atol=_ATOL
            )
            np.testing.assert_allclose(values, field.to_numpy(), rtol=_RTOL, atol=_ATOL)


@pytest.mark.parametrize("nodes", [None, np.array([], dtype=np.int32)], ids=["missing", "empty"])
def test_mixed_dirichlet_region_must_resolve_before_field_allocation(tmp_path, monkeypatch, nodes):
    from tifem.Mesh.Mesh_base import MeshClass_base

    path = tmp_path / "mixed.yaml"
    data = _write_fixture(path, "mesh")
    resolve = MeshClass_base.get_nodes_by_region

    def unresolved_region(mesh, name):
        return nodes if name == "tet4_right" else resolve(mesh, name)

    monkeypatch.setattr(MeshClass_base, "get_nodes_by_region", unresolved_region)
    monkeypatch.setattr(
        "tifem.Sim_managers.allocation.field_allocator.FieldAllocator.allocate",
        lambda **kwargs: pytest.fail("Unresolved displacement region reached field allocation"),
    )
    with pytest.raises(ValueError, match="Displacement region 'tet4_right' must resolve"):
        UnifiedSimManager(_write_yaml(path, data))


def _mixed_material_geometry():
    hex_points = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in range(4)])
    hex_conn = np.array([0, 1, 5, 4, 8, 9, 13, 12]) + np.arange(2, -1, -1)[:, None]
    tet_points = np.array([[5, 0, 0], [6, 0, 0], [5, 1, 0], [5, 0, 1], [6, 1, 1], [6, 1, 0]])
    tet_conn = np.array([[0, 1, 2, 3], [1, 2, 3, 4], [1, 2, 4, 5]]) + len(hex_points)
    return np.vstack((hex_points, tet_points)), (
        ("hex8", "hexahedron", hex_conn),
        ("tet4", "tetra", tet_conn),
    )


def _write_mixed_material_fixture(path, *, material_mode, permutation, steps=1):
    points, blocks = _mixed_material_geometry()
    node_sets = {}
    cell_sets = {}
    bcs = []
    regions = {7: [], 101: []}
    material_ids = [7, 7, 7] if material_mode == "one" else [7, 101, 7]
    for block_index, (name, _, conn) in enumerate(blocks):
        nodes = np.unique(conn)
        coords = points[nodes]
        for region, axis, loc, value in (
            ("left", 0, coords[:, 0].min(), 0.0),
            ("right", 0, coords[:, 0].max(), 0.04 if name == "hex8" else 0.02),
            ("plane_y", 1, 0, 0.0),
            ("plane_z", 2, 0, 0.0),
        ):
            key = f"{name}_{region}"
            node_sets[key] = nodes[coords[:, axis] == loc]
            if steps > 1 and value:
                value = {"type": "ramp", "start": 0.0, "end": value, "t_end": float(steps)}
            bcs.append(
                {
                    "field": "displacement",
                    "region": key,
                    "components": ["xyz"[axis]],
                    "value": value,
                }
            )
        for region_index, material_id in enumerate(dict.fromkeys(material_ids)):
            region = 10 * (block_index + 1) + region_index
            regions[material_id].append(region)
            cells = [np.empty(0, dtype=int) for _ in blocks]
            cells[block_index] = np.flatnonzero(np.asarray(material_ids) == material_id)
            cell_sets[str(region)] = cells

    mesh_path = path.with_suffix(".inp")
    meshio.write(
        mesh_path,
        meshio.Mesh(
            points,
            [(cell_type, conn) for _, cell_type, conn in blocks],
            point_sets=node_sets,
            cell_sets=cell_sets,
        ),
    )
    moduli = {7: (_E, _NU), 101: (3.6, 0.30) if material_mode == "distinct" else (_E, _NU)}
    data = {
        "name": path.stem,
        "mesh": {"file": str(mesh_path), "element_type": "mesh"},
        "physics": {"mechanics": {"formulation": "small_strain"}},
        "materials": [
            {
                "id": material_id,
                "regions": card_regions,
                "type": "Elastic",
                "Elastic": {"E": moduli[material_id][0], "nu": moduli[material_id][1], "rho": 1.0},
            }
            for material_id, card_regions in regions.items()
            if card_regions
        ],
        "boundary_conditions": {"dirichlet": bcs},
        "solver": {
            "time": {"total": float(steps), "dt": 1.0, "n_steps": steps},
            "mechanical": {"load_predictor": "none"},
        },
        "optimization": {"field_allocation": "global", "enable_permutation": permutation},
        "output": {
            "directory": str(path.with_suffix("")),
            "format": "npz",
            "fields": ["displacement", "stress", "strain"],
        },
    }
    return data, material_ids


def _mixed_material_reference(data, material_ids):
    points, blocks = _mixed_material_geometry()
    stiffness = np.zeros((points.size, points.size))
    cards = {
        card["id"]: _elastic_matrix(card["Elastic"]["E"], card["Elastic"]["nu"])
        for card in data["materials"]
    }
    local = {}
    for name, _, conn in blocks:
        local[name] = []
        for material_id, (dofs, terms) in zip(
            material_ids, _reference_element_terms(points, conn), strict=True
        ):
            C = cards[material_id]
            k = sum((B.T @ C @ B) * measure for B, measure in terms)
            stiffness[np.ix_(dofs, dofs)] += k
            local[name].append((material_id, dofs, k, C, terms))

    fixed = np.zeros(points.shape, dtype=bool)
    exact = np.zeros(points.shape)
    mesh = meshio.read(data["mesh"]["file"])
    for dbc in data["boundary_conditions"]["dirichlet"]:
        nodes = mesh.point_sets[dbc["region"]]
        axis = "xyz".index(dbc["components"][0])
        value = dbc["value"]
        fixed[nodes, axis] = True
        exact[nodes, axis] = value["end"] if isinstance(value, dict) else value
    free = ~fixed.ravel()
    exact.ravel()[free] = np.linalg.solve(
        stiffness[np.ix_(free, free)], -(stiffness @ exact.ravel())[free]
    )
    return stiffness, local, exact, fixed


def _assert_mixed_material_owners(sim, material_ids, expected_domains):
    op = sim.components.fe_operators["mechanical"]
    assert len(sim.domain_bindings) == expected_domains
    assert len(op.group_operators) == 2 * len(set(material_ids))
    assert sim._execution_storage._tl_scratch is None
    actual_owners = [sim.config.materials[index].id for index in sim.domain_manager.mat_id_orig]
    assert actual_owners == material_ids * 2
    seen = {}
    for sub in op.group_operators:
        integrator = sub.integrator
        block = integrator.Sim
        for name in ("position", "Displacement", "Force", "GlobalDiag"):
            assert getattr(block, name) is getattr(sim, name)
        local_ids = integrator._group_elem.to_numpy()
        material_id = material_ids[local_ids[0]]
        assert integrator._group_constit is sim.components.materials[material_id]
        np.testing.assert_array_equal(
            np.sort(local_ids), np.flatnonzero(np.asarray(material_ids) == material_id)
        )
        np.testing.assert_array_equal(
            local_ids,
            np.concatenate(
                [
                    binding.elements.per_type
                    for binding in sim.domain_bindings
                    if sim.element_blocks[binding.element_type] is block
                    and binding.material_id == material_id
                ]
            ),
        )
        visits = seen.setdefault(block.name, np.zeros(block.NELM, dtype=int))
        np.add.at(visits, local_ids, 1)
    for visits in seen.values():
        np.testing.assert_array_equal(visits, 1)


def _assert_mixed_material_assembly(sim, reference, local):
    points, _ = _mixed_material_geometry()
    probe = 0.013 * np.sin(points + np.arange(3))
    force, diagonal, action = _assembly(sim, probe)
    np.testing.assert_allclose(force.ravel(), reference @ probe.ravel(), rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(diagonal.ravel(), np.diag(reference), rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(
        action.ravel(), reference @ np.cos(points).ravel(), rtol=_RTOL, atol=_ATOL
    )

    for block in sim.element_blocks.values():
        by_id = {}
        incident = {}
        expected_strain = []
        expected_stress = []
        for material_id, dofs, k, C, terms in local[block.name]:
            local_u = probe.ravel()[dofs]
            strain = np.array([B @ local_u for B, _ in terms])
            expected_stress.append(strain @ C.T)
            strain[:, 3:] *= 0.5
            expected_strain.append(strain)
            nodal_force = by_id.setdefault(material_id, np.zeros(points.size))
            nodal_force[dofs] += k @ local_u
            incident.setdefault(material_id, set()).update(dofs)
        np.testing.assert_allclose(
            block.Stress.to_numpy(), np.asarray(expected_stress), rtol=_RTOL, atol=_ATOL
        )
        np.testing.assert_allclose(
            block.Strain.to_numpy(), np.asarray(expected_strain), rtol=_RTOL, atol=_ATOL
        )

        if len(by_id) == 2:
            shared = sorted(incident[7] & incident[101])
            assert shared and np.any(by_id[7][shared]) and np.any(by_id[101][shared])
            np.testing.assert_allclose(
                force.ravel()[shared], (by_id[7] + by_id[101])[shared], rtol=_RTOL, atol=_ATOL
            )
    return force, diagonal, action


def _check_mixed_material_hot_pass(sim, monkeypatch):
    from taichi.lang import impl
    from taichi.lang.field import ScalarField
    from taichi.lang.matrix import MatrixField

    op = sim.components.fe_operators["mechanical"]
    action = ti.Vector.field(3, ti.f64, shape=sim.Nnodes)

    def assembly_pass():
        op.update_operator(sim)
        op.assemble_residual(sim.Displacement, sim, sim.Force)
        op.apply_A(sim.Displacement, sim, action)

    assembly_pass()
    runtime = impl.get_runtime()
    tree_count = runtime.prog.get_snode_tree_size()

    def fail_on_host_access(*args, **kwargs):
        pytest.fail("Warmed mixed assembly accessed host field data or synchronized")

    with monkeypatch.context() as patch:
        for cls in (ScalarField, MatrixField):
            for method in ("to_numpy", "from_numpy", "__getitem__", "__setitem__"):
                patch.setattr(cls, method, fail_on_host_access)
        patch.setattr(type(runtime), "sync", fail_on_host_access)
        assembly_pass()
        assembly_pass()
    assert runtime.prog.get_snode_tree_size() == tree_count


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
@pytest.mark.parametrize(
    "reversed_permuted", [False, True], ids=["original_order", "reversed_permuted"]
)
def test_mixed_distinct_elastic_rolls_back_and_restarts_reordered(
    tmp_path, monkeypatch, reversed_permuted
):
    full_path = tmp_path / "full.yaml"
    data, ids = _write_mixed_material_fixture(
        full_path, material_mode="distinct", permutation=reversed_permuted, steps=3
    )
    if reversed_permuted:
        data["materials"].reverse()
    writer_order = [101, 7] if reversed_permuted else [7, 101]
    reference, local, exact, fixed = _mixed_material_reference(data, ids)
    checkpoint_dir = tmp_path / "checkpoints"
    data["restart"] = {"checkpoint_frequency": 1, "checkpoint_directory": str(checkpoint_dir)}
    full = UnifiedSimManager(_write_yaml(full_path, data))
    assert [card.id for card in full.config.materials] == writer_order
    _assert_mixed_material_owners(full, ids, expected_domains=4 if reversed_permuted else 6)

    op = full.components.fe_operators["mechanical"]
    original_solve = full.strategy._newton_solve
    trials = []
    restored = False

    def fail_first(r_ref=None):
        nonlocal restored
        trials.append(full.strategy._step_end_time())
        if len(trials) == 1:
            full.Displacement.from_numpy(exact)
            first = op.group_operators[0]
            first.assemble_residual(full.Displacement, full, full.Force)
            block = first.integrator.Sim
            assert np.any(block.Stress.to_numpy()[0])
            assert not np.any(block.Stress.to_numpy()[1])
            block.Stress0.fill(9.0)
            full.strategy._last_newton_diagnostics = {"status": "max_iters"}
            return False, 1, 1.0
        if len(trials) == 2:
            for name in ("Displacement", "Displacement0", "Force"):
                np.testing.assert_array_equal(getattr(full, name).to_numpy(), 0.0)
            for block in full.element_blocks.values():
                for field in block.state_fields.values():
                    np.testing.assert_array_equal(field.to_numpy(), 0.0)
            restored = True
        return original_solve(r_ref=r_ref)

    original_save = full.strategy._checkpoint_save
    writer_rows = {}

    def capture_writer_rows(step):
        if step == 1:
            for block in full.element_blocks.values():
                writer_rows.update(
                    (name, field.to_numpy()) for name, field in block.state_fields.items()
                )
        original_save(step)

    monkeypatch.setattr(full.strategy, "_newton_solve", fail_first)
    monkeypatch.setattr(full.strategy, "_checkpoint_save", capture_writer_rows)
    full.run()
    assert restored and trials[:3] == [1.0, 0.5, 1.0]
    checkpoint = checkpoint_dir / "step_00000001"
    metadata = json.loads((checkpoint / "metadata.json").read_text())
    from tifem.Sim_managers.strategies.checkpoint import identity_array_digest

    assert metadata["identity"]["material_ids"] == identity_array_digest(ids * 2)
    with np.load(checkpoint / "fields.npz") as arrays:
        accepted = {name: arrays[name] for name in arrays.files}
    _check_equilibrium(full, reference, exact, fixed, previous=accepted["Displacement"])
    for name, rows in writer_rows.items():
        np.testing.assert_array_equal(accepted[name], rows)
    assert not np.allclose(*accepted["hex8.Stress"][:2], rtol=_RTOL, atol=_ATOL)

    data["name"] = "resumed"
    data["materials"].reverse()
    data["optimization"]["enable_permutation"] = not reversed_permuted
    data["output"]["directory"] = str(tmp_path / "resumed")
    data["restart"] = {"restart_from": str(checkpoint_dir), "restart_step": 1}
    resume_path = tmp_path / "resumed.yaml"
    resumed = UnifiedSimManager(_write_yaml(resume_path, data))
    assert [card.id for card in resumed.config.materials] == writer_order[::-1]
    assert not np.array_equal(full.domain_manager.perm2orig, resumed.domain_manager.perm2orig)
    _assert_mixed_material_owners(resumed, ids, expected_domains=6 if reversed_permuted else 4)

    invalid_root = tmp_path / "invalid_ownership"
    invalid_checkpoint = invalid_root / checkpoint.name
    invalid_checkpoint.mkdir(parents=True)
    metadata["identity"]["material_ids"] = [101, *(ids * 2)[1:]]
    (invalid_checkpoint / "metadata.json").write_text(json.dumps(metadata))
    shutil.copyfile(checkpoint / "fields.npz", invalid_checkpoint / "fields.npz")
    resumed.Displacement0.fill(4.0)
    resumed.config.restart.restart_from = invalid_root
    with pytest.raises(ValueError, match="layout mismatch for material_ids"):
        resumed.strategy._checkpoint_load()
    np.testing.assert_array_equal(resumed.Displacement0.to_numpy(), 4.0)
    resumed.config.restart.restart_from = checkpoint_dir

    original_step = resumed.strategy._step
    loaded = False

    def check_restored():
        nonlocal loaded
        if not loaded:
            assert resumed.strategy._time == 2.0
            for name in ("Displacement", "Displacement0"):
                np.testing.assert_array_equal(getattr(resumed, name).to_numpy(), accepted[name])
            for block in resumed.element_blocks.values():
                for name, field in block.state_fields.items():
                    np.testing.assert_array_equal(field.to_numpy(), accepted[name])
            loaded = True
        return original_step()

    monkeypatch.setattr(resumed.strategy, "_step", check_restored)
    resumed.run()
    assert loaded
    _check_equilibrium(resumed, reference, exact, fixed, previous=accepted["Displacement"])

    for block in resumed.element_blocks.values():
        output = tmp_path / "resumed" / "step_00000002"
        baseline = tmp_path / "full" / "step_00000002"
        np.testing.assert_array_equal(
            np.load(output / f"element_ids_{block.name}.npy"), block.original_ids
        )
        for quantity in ("stress", "strain"):
            filename = f"{quantity}_{block.name}.npy"
            np.testing.assert_allclose(
                np.load(output / filename), np.load(baseline / filename), rtol=_RTOL, atol=_ATOL
            )

    _assert_mixed_material_assembly(full, reference, local)
    _assert_mixed_material_assembly(resumed, reference, local)
    _check_mixed_material_hot_pass(full, monkeypatch)


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
def test_mixed_equal_parameter_cards_subdivide_execution_without_changing_physics(tmp_path):
    outcomes = []
    solutions = []
    for material_mode, domains in (("one", 2), ("equal", 6)):
        path = tmp_path / f"{material_mode}.yaml"
        data, ids = _write_mixed_material_fixture(
            path, material_mode=material_mode, permutation=False
        )
        reference, local, exact, fixed = _mixed_material_reference(data, ids)
        sim = UnifiedSimManager(_write_yaml(path, data))
        _assert_mixed_material_owners(sim, ids, expected_domains=domains)
        sim.run()
        _check_equilibrium(sim, reference, exact, fixed)
        solutions.append(sim.Displacement.to_numpy().ravel())
        outcomes.append(_assert_mixed_material_assembly(sim, reference, local))
    free = ~fixed.ravel()
    error = solutions[0] - solutions[1]
    eigenvalue = np.linalg.eigvalsh(reference[np.ix_(free, free)])[0]
    assert np.linalg.norm(error[free]) <= np.linalg.norm((reference @ error)[free]) / eigenvalue
    for unsplit, split in zip(*outcomes, strict=True):
        np.testing.assert_allclose(unsplit, split, rtol=_RTOL, atol=_ATOL)


def test_mixed_three_material_cards_fail_before_field_allocation(tmp_path, monkeypatch):
    path = tmp_path / "mixed.yaml"
    data, _ = _write_mixed_material_fixture(path, material_mode="distinct", permutation=False)
    third = {**data["materials"][0], "id": 203, "regions": [999]}
    data["materials"].append(third)
    monkeypatch.setattr(
        "tifem.Sim_managers.allocation.field_allocator.FieldAllocator.allocate",
        lambda **kwargs: pytest.fail("Unsupported material count reached field allocation"),
    )
    with pytest.raises(NotImplementedError, match="one or two isotropic Elastic"):
        UnifiedSimManager(_write_yaml(path, data))
