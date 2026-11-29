"""Verify concrete elastic material ownership through the YAML manager."""

import contextlib
import dataclasses
import re
import warnings
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
import yaml
from _helpers.tiny_hex8_mesh import hex8_box
from taichi.lang import impl
from taichi.lang.field import ScalarField
from taichi.lang.matrix import MatrixField

from tifem.Sim_managers.config.loader import ConfigError
from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator
from tifem.Sim_managers.strategies._initial_state import PrescribedVelocityKinkWarning
from tifem.Sim_managers.unified_manager import UnifiedSimManager

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

_MATERIALS = {7: (1.8e5, 0.23, 5100.0), 101: (4.7e5, 0.34, 8300.0)}
_OWNERS = (7, 101, 7)
_END_DISPLACEMENT = 0.006
_FORCE = 14.0
_RTOL, _ATOL = 1e-10, 1e-12


# Kuhn split of a hexahedron (corner numbering of hex8_box) into six positive tetrahedra.
_KUHN = ((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6))


def _write_bar(directory: Path, element: str, owners: tuple[int, ...]) -> Path:
    """1 x 1 x 3 column, one element layer per entry of ``owners``, with node sets z0..z3."""
    mesh = hex8_box((1, 1, 3), (1.0, 1.0, 3.0), {})
    xyz = mesh.XYZnp
    hexes = mesh.get_connectivity_per_type()[0]
    if element == "hex20":
        meshio = pytest.importorskip("meshio")
        from _helpers.erosion_bar import hex20_column

        path = directory / "bar.inp"
        column = meshio.read(hex20_column(path, len(owners)))
        column.points = column.points / column.points[:, 2].max() * len(owners)
        column.cell_sets = {
            str(owner): [np.flatnonzero(np.asarray(owners) == owner)] for owner in set(owners)
        }
        for level in range(len(owners) + 1):
            column.point_sets[f"z{level}"] = np.flatnonzero(np.isclose(column.points[:, 2], level))
        meshio.write(path, column, file_format="abaqus")
        return path
    if element == "tet4":
        cells, layer, kind = (
            [hx[list(t)] for hx in hexes for t in _KUHN],
            np.repeat(np.arange(len(hexes)), len(_KUHN)),
            "C3D4",
        )
    else:
        cells, layer, kind = list(hexes), np.arange(len(hexes)), "C3D8"
    lines = ["*NODE"]
    lines.extend(f"{i}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(xyz, 1))
    lines.append(f"*ELEMENT, TYPE={kind}")
    lines.extend(", ".join(map(str, (i, *(cell + 1)))) for i, cell in enumerate(cells, 1))
    for owner in sorted(set(owners)):
        members = np.flatnonzero(np.isin(layer, np.flatnonzero(np.asarray(owners) == owner))) + 1
        lines.extend((f"*ELSET, ELSET={owner}", ", ".join(map(str, members))))
    for level in range(4):
        nodes = np.flatnonzero(xyz[:, 2] == level) + 1
        lines.extend((f"*NSET, NSET=z{level}", ", ".join(map(str, nodes))))
    path = directory / "bar.inp"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _manager(
    directory: Path,
    reverse: bool,
    allocation: str,
    permute: bool,
    *,
    element_dump: bool = False,
    formulation: str = "small_strain",
    same_moduli: bool = False,
    solver_type: str = "newton_krylov",
    materials: dict | None = None,
    owners: tuple[int, ...] = _OWNERS,
    element: str = "hex8",
    analysis: str = "quasi_static",
    mechanical: dict | None = None,
    time: dict | None = None,
    ti_type: str = "f64",
    dirichlet_end: object = _END_DISPLACEMENT,
    loads: bool = True,
    integration: str | None = "full",
    extra_dirichlet: tuple = (),
    top_field: str = "displacement",
):
    directory.mkdir()
    materials = _MATERIALS if materials is None else materials
    mesh_path = _write_bar(directory, element, owners)

    cards = [
        {
            "id": material,
            "regions": [material],
            "type": "Elastic",
            "Elastic": {"E": young, "nu": nu, "rho": rho},
        }
        for material, (young, nu, rho) in materials.items()
    ]
    if same_moduli:
        cards[1]["Elastic"].update(E=cards[0]["Elastic"]["E"], nu=cards[0]["Elastic"]["nu"])
    if reverse:
        cards.reverse()
    mesh = {"file": str(mesh_path), "element_type": element}
    if integration is not None:
        mesh["integration"] = integration
    raw = {
        "name": "two_card_constant_elastic",
        "mesh": mesh,
        "physics": {"mechanics": {"analysis_type": analysis, "formulation": formulation}},
        "materials": cards,
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0},
                {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
                {
                    "field": top_field,
                    "region": "z3",
                    "components": ["z"],
                    "value": dirichlet_end,
                },
                *extra_dirichlet,
            ],
            "loads": (
                [{"type": "traction", "region": "z1", "value": [0.0, 0.0, _FORCE]}] if loads else []
            ),
        },
        "solver": {
            "time": {"total": 1.0, "dt": 1.0} if time is None else time,
            "mechanical": {
                "type": solver_type,
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "load_predictor": "tangent",
                "atol": 1e-10,
                "rtol": 1e-10,
                "maxiter": 20,
                **(mechanical or {}),
            },
        },
        "optimization": {
            "ti_type": ti_type,
            "field_allocation": allocation,
            "enable_permutation": permute,
            "enable_morton_sort": permute,
        },
        "output": {"directory": str(directory / "out"), "format": "npz"},
    }
    if element_dump:
        raw["output"]["element_dump"] = {"enabled": True, "steps": [0]}
    config_path = directory / "bar.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return UnifiedSimManager(config_path=config_path)


def _bar_reference(
    materials=_MATERIALS, owners=_OWNERS, plane_force=4 * _FORCE, end=_END_DISPLACEMENT
):
    young, nu, rho = np.array([materials[owner] for owner in owners]).T
    shear = young / (2 * (1 + nu))
    lame = young * nu / ((1 + nu) * (1 - 2 * nu))
    longitudinal = lame + 2 * shear
    k = np.zeros((4, 4))
    for element, value in enumerate(longitudinal):
        k[element : element + 2, element : element + 2] += value * np.array([[1, -1], [-1, 1]])
    loads = np.array([0.0, plane_force, 0.0, 0.0])
    uz = np.array([0.0, 0.0, 0.0, end])
    uz[1:3] = np.linalg.solve(k[1:3, 1:3], loads[1:3] - k[1:3, 3] * uz[3])
    strain = np.diff(uz)
    stress = np.column_stack(
        (lame * strain, lame * strain, longitudinal * strain, np.zeros((3, 3)))
    )
    return k, loads, uz, strain, stress, (longitudinal + 2 * shear) / 9, rho / 8


@pytest.mark.parametrize(
    ("reverse", "allocation", "permute"),
    [(False, "global", False), (True, "adaptive", True)],
    ids=["original_order", "reversed_permuted"],
)
def test_layered_constant_elastic_uses_concrete_cards(
    tmp_path, monkeypatch, record_property, reverse, allocation, permute
):
    directory = tmp_path / "model"
    sim = _manager(directory, reverse, allocation, permute)
    op = sim.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)
    assert not op.trial_state_fields()
    assert sim._execution_storage._tl_scratch is None
    assert sim.fields.metadata.mode == "global"
    assert sim.domain_manager.enable_permutation is permute
    assert len(sim.domain_bindings) == (2 if permute else 3)
    assert (
        tuple(sim.config.materials[index].id for index in sim.domain_manager.mat_id_orig) == _OWNERS
    )
    for sub in op.group_operators:
        integrator = sub.integrator
        owner_ids = integrator._group_elem.to_numpy()
        material = _OWNERS[owner_ids[0]]
        assert integrator._group_constit is sim._materials[material]
        np.testing.assert_array_equal(owner_ids, np.flatnonzero(np.asarray(_OWNERS) == material))

    monkeypatch.setattr(sim.strategy.output_manager, "should_write", lambda *_: False)
    sim.run()
    assert sim.strategy.time == 1.0
    k, loads, uz, strain, stress, elem_diag, elem_mass = _bar_reference()
    z = sim.position.to_numpy()[:, 2].astype(int)
    np.testing.assert_allclose(sim.Displacement.to_numpy()[:, 2], uz[z], rtol=_RTOL, atol=_ATOL)
    actual_strain = sim.Strain.to_numpy()
    expected_strain = np.zeros_like(actual_strain)
    expected_strain[..., 2] = strain[:, None]
    np.testing.assert_allclose(actual_strain, expected_strain, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(
        sim.Stress.to_numpy() / max(np.abs(stress).max(), 1.0),
        np.broadcast_to(stress[:, None, :], actual_strain.shape) / max(np.abs(stress).max(), 1.0),
        rtol=_RTOL,
        atol=_ATOL,
    )

    action = ti.Vector.field(3, ti.f64, shape=sim.Nnodes)
    op.update_operator(sim)
    op.assemble_residual(None, sim, None)
    op.apply_A(sim.Displacement, sim, action)
    runtime = impl.get_runtime()
    trees = runtime.prog.get_snode_tree_size()

    def forbid_host_access(*args, **kwargs):
        pytest.fail("Grouped elastic assembly accessed host field data or synchronized")

    with monkeypatch.context() as patch:
        for cls in (ScalarField, MatrixField):
            for method in ("to_numpy", "from_numpy", "__getitem__", "__setitem__"):
                patch.setattr(cls, method, forbid_host_access)
        patch.setattr(type(runtime), "sync", forbid_host_access)
        for _ in range(3):
            op.update_operator(sim)
            op.assemble_residual(None, sim, None)
            op.apply_A(sim.Displacement, sim, action)
    assert runtime.prog.get_snode_tree_size() == trees
    record_property("warmed_snode_trees", trees)
    force_scale = np.max(np.abs(k @ uz))
    np.testing.assert_allclose(
        sim.Force.to_numpy()[:, 2] / force_scale,
        ((k @ uz - loads) / 4)[z] / force_scale,
        rtol=_RTOL,
        atol=_ATOL,
    )
    np.testing.assert_allclose(
        action.to_numpy()[:, 2] / force_scale,
        (k @ uz / 4)[z] / force_scale,
        rtol=_RTOL,
        atol=_ATOL,
    )
    expected_diag = np.pad(elem_diag, (1, 0)) + np.pad(elem_diag, (0, 1))
    np.testing.assert_allclose(
        sim.GlobalDiag.to_numpy()[:, 2] / expected_diag.max(),
        expected_diag[z] / expected_diag.max(),
        rtol=_RTOL,
        atol=_ATOL,
    )

    # Quasi-static allocation has no dynamic mass field. Verify the assembly in a diagnostic buffer.
    sim.Mass = ti.field(ti.f64, shape=sim.Nnodes)
    expected_mass = np.pad(elem_mass, (1, 0)) + np.pad(elem_mass, (0, 1))
    np.testing.assert_allclose(
        op.compute_lumped_mass(), np.repeat(expected_mass[z], 3), rtol=_RTOL, atol=_ATOL
    )


def _run(sim, monkeypatch):
    monkeypatch.setattr(sim.strategy.output_manager, "should_write", lambda *_: False)
    sim.run()
    return sim


def _assert_bar_displacement(sim, uz, rtol=1e-9):
    z = sim.position.to_numpy()[:, 2]
    expected = np.interp(z, np.arange(4.0), uz)
    actual = sim.Displacement.to_numpy()
    np.testing.assert_allclose(actual[:, 2], expected, rtol=rtol, atol=rtol * abs(uz).max())
    np.testing.assert_allclose(actual[:, :2], 0.0, atol=rtol * abs(uz).max())


@pytest.mark.parametrize(
    "mechanical",
    [
        {"linear_solver": "gmres", "preconditioner": "none", "load_predictor": "none"},
        {"linear_solver": "bicgstab", "preconditioner": "block_jacobi"},
        {"linear_solver": "minres", "preconditioner": "diagonal", "load_predictor": "none"},
        {"preconditioner": "hp_multigrid", "hp_multigrid": {}},
        {"type": "newton_raphson", "load_predictor": "none"},
    ],
    ids=[
        "gmres_none",
        "bicgstab_block_jacobi",
        "minres",
        "hp_multigrid",
        "newton_raphson",
    ],
)
def test_constant_elastic_solver_options_match_bar_reference(tmp_path, monkeypatch, mechanical):
    sim = _manager(tmp_path / "model", False, "global", False, mechanical=mechanical)
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    _run(sim, monkeypatch)
    _assert_bar_displacement(sim, _bar_reference()[2], rtol=1e-7)


def test_three_constant_elastic_cards_match_bar_reference(tmp_path, monkeypatch):
    materials = {7: _MATERIALS[7], 101: _MATERIALS[101], 205: (2.9e5, 0.12, 2700.0)}
    owners = (205, 7, 101)
    sim = _manager(tmp_path / "model", False, "global", False, materials=materials, owners=owners)
    op = sim.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator) and len(op.group_operators) == 3
    _run(sim, monkeypatch)
    _, _, uz, _, stress, _, _ = _bar_reference(materials, owners)
    _assert_bar_displacement(sim, uz)
    scale = np.abs(stress).max()
    np.testing.assert_allclose(
        sim.Stress.to_numpy() / scale,
        np.broadcast_to(stress[:, None, :], (*sim.Stress.shape, 6)) / scale,
        rtol=_RTOL,
        atol=1e-10,
    )


@pytest.mark.parametrize("element", ["hex20", "tet4"])
def test_constant_elastic_element_types_match_bar_reference(tmp_path, monkeypatch, element):
    # Displacement-driven only: a uniform stress per layer is exact on any element, while
    # equal nodal loads are not the consistent load of a HEX20 or split-TET4 face.
    sim = _manager(tmp_path / "model", False, "global", False, element=element, loads=False)
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    _run(sim, monkeypatch)
    _assert_bar_displacement(sim, _bar_reference(plane_force=0.0)[2])


def test_constant_elastic_f32_matches_bar_reference(tmp_path, monkeypatch):
    sim = _manager(
        tmp_path / "model",
        False,
        "global",
        False,
        ti_type="f32",
        mechanical={"atol": 1e-6, "rtol": 1e-6},
    )
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    _run(sim, monkeypatch)
    _assert_bar_displacement(sim, _bar_reference()[2], rtol=1e-5)


def test_constant_elastic_release_unloads_the_released_layers(tmp_path, monkeypatch):
    ramp = {"type": "ramp", "start": 0.0, "end": _END_DISPLACEMENT, "t_start": 0.0, "t_end": 0.5}
    sim = _manager(
        tmp_path / "model",
        False,
        "global",
        False,
        time={"total": 1.0, "dt": 0.25},
        dirichlet_end=ramp,
    )
    for bc in sim.config.boundary_conditions.dirichlet:
        if bc.region == "z3":
            assert bc.after_ramp == "hold"
    raw = yaml.safe_load((tmp_path / "model" / "bar.yaml").read_text())
    raw["boundary_conditions"]["dirichlet"][2]["after_ramp"] = "release"
    raw["output"]["directory"] = str(tmp_path / "released_out")
    released = tmp_path / "released.yaml"
    released.write_text(yaml.safe_dump(raw), encoding="utf-8")
    sim = UnifiedSimManager(config_path=released)
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    _run(sim, monkeypatch)
    young, nu, _ = _MATERIALS[_OWNERS[0]]
    longitudinal = young * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
    lift = 4 * _FORCE / longitudinal
    _assert_bar_displacement(sim, np.array([0.0, lift, lift, lift]))


def test_constant_elastic_release_with_hp_multigrid_is_refused(tmp_path):
    """hp_multigrid keeps the Dirichlet mask from setup, so a release would leave it stale."""
    ramp = {"type": "ramp", "start": 0.0, "end": _END_DISPLACEMENT, "t_start": 0.0, "t_end": 0.5}
    _manager(
        tmp_path / "model",
        False,
        "global",
        False,
        time={"total": 1.0, "dt": 0.25},
        dirichlet_end=ramp,
        mechanical={"preconditioner": "hp_multigrid", "hp_multigrid": {}},
    )
    raw = yaml.safe_load((tmp_path / "model" / "bar.yaml").read_text())
    raw["boundary_conditions"]["dirichlet"][2]["after_ramp"] = "release"
    raw["output"]["directory"] = str(tmp_path / "released_out")
    released = tmp_path / "released.yaml"
    released.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(RuntimeError, match="stale constraints after the release") as err:
        UnifiedSimManager(config_path=released)
    assert isinstance(err.value.__cause__, NotImplementedError)
    assert "hp_multigrid" in str(err.value)


def test_constant_elastic_release_retry_starts_constrained(tmp_path, monkeypatch):
    """A failed step that crossed the release time is retried with the constraint in place."""
    ramp = {"type": "ramp", "start": 0.0, "end": _END_DISPLACEMENT, "t_start": 0.0, "t_end": 0.5}
    sim = _manager(
        tmp_path / "model",
        False,
        "global",
        False,
        time={
            "total": 1.5,
            "dt": 0.75,
            "cutback": {"enabled": True, "factor": 0.5, "max_cuts": 2},
        },
        dirichlet_end=ramp,
    )
    raw = yaml.safe_load((tmp_path / "model" / "bar.yaml").read_text())
    raw["boundary_conditions"]["dirichlet"][2]["after_ramp"] = "release"
    raw["output"]["directory"] = str(tmp_path / "released_out")
    released = tmp_path / "released.yaml"
    released.write_text(yaml.safe_dump(raw), encoding="utf-8")
    sim = UnifiedSimManager(config_path=released)
    strategy = sim.strategy
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    constraints = sim.components.fe_operators["mechanical"].bc_context.get_constraints(
        "displacement"
    )
    top = np.flatnonzero(sim.position.to_numpy()[:, 2] == 3)
    step = strategy._step
    attempts = []

    def fail_first_attempt():
        result = step()
        top_mask = constraints.mask.to_numpy()[top, 2].copy()
        attempts.append((result.time, top_mask, sim.Displacement.to_numpy()[top, 2].copy()))
        if len(attempts) == 1:
            # The step ran past the release time, so the updater has already freed the DOFs.
            assert not top_mask.any()
            return dataclasses.replace(result, converged=False, solver_failed=True)
        return result

    monkeypatch.setattr(strategy, "_step", fail_first_attempt)
    _run(sim, monkeypatch)
    times = [attempt[0] for attempt in attempts]
    assert times[:3] == pytest.approx([0.75, 0.375, 0.75])
    _, retry_mask, retry_top = attempts[1]
    np.testing.assert_array_equal(retry_mask, 1)
    np.testing.assert_allclose(retry_top, _END_DISPLACEMENT * 0.375 / 0.5, rtol=1e-12)
    young, nu, _ = _MATERIALS[_OWNERS[0]]
    longitudinal = young * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
    lift = 4 * _FORCE / longitudinal
    _assert_bar_displacement(sim, np.array([0.0, lift, lift, lift]))


def _single_and_grouped(tmp_path, **options):
    """The same column with one card, and with two identical cards owning alternate layers."""
    # Identical cards share one parameter row, so the copy differs in E by 1e-12 relative.
    young, nu, rho = _MATERIALS[7]
    same = {7: _MATERIALS[7], 101: (young * (1 + 1e-12), nu, rho)}
    single = _manager(
        tmp_path / "single",
        False,
        "global",
        False,
        materials={7: _MATERIALS[7]},
        owners=(7, 7, 7),
        **options,
    )
    grouped = _manager(tmp_path / "grouped", False, "global", False, materials=same, **options)
    return single, grouped


_RAMP = {"type": "ramp", "start": 0.0, "end": _END_DISPLACEMENT, "t_start": 0.0, "t_end": 1.0}


@pytest.mark.parametrize(
    "options",
    [
        {"formulation": "total_lagrangian"},
        {
            "analysis": "implicit_dynamic",
            "time": {"total": 1.0, "dt": 0.25},
            "dirichlet_end": _RAMP,
        },
    ],
    ids=["total_lagrangian", "implicit_dynamic"],
)
def test_identical_grouped_cards_match_one_card(tmp_path, monkeypatch, options):
    single, grouped = _single_and_grouped(tmp_path, **options)
    assert not isinstance(single.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    assert isinstance(grouped.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    reference = {}
    for name, sim in (("single", single), ("grouped", grouped)):
        _run(sim, monkeypatch)
        fields = ["Displacement", "Stress", "Strain"]
        if options.get("analysis", "quasi_static") != "quasi_static":
            fields.append("Velocity")
        state = {field: getattr(sim, field).to_numpy() for field in fields}
        if name == "single":
            reference = state
            continue
        assert sim.strategy.time == pytest.approx(single.strategy.time)
        for field, expected in reference.items():
            scale = max(np.abs(expected).max(), 1e-30)
            np.testing.assert_allclose(
                state[field] / scale, expected / scale, rtol=1e-10, atol=1e-11, err_msg=field
            )


_HOURGLASS_WARNING = "hourglass control is not available with several material cards"


def _hourglass_warning(integration):
    """Expect the schema's missing-hourglass-control warning for one-point HEX8."""
    if integration == "reduced":
        return pytest.warns(UserWarning, match=_HOURGLASS_WARNING)
    return contextlib.nullcontext()


def _newmark_bar_reference(materials, owners, times, top, beta=0.25, gamma=0.5):
    """Average-acceleration history of the uniaxial-strain column, one DOF per level.

    Lateral DOFs are held, so each level moves as one and every element is a 1-D bar of
    longitudinal modulus lambda + 2 mu. Lumped mass is rho / 2 per element per level, as the
    HEX8 row sum gives rho V / 8 at each of the four nodes. The scheme matches the manager:
    zero initial acceleration, predictor u + dt v + (1 - 2 beta) dt^2 a / 2, and corrected
    a and v on every DOF.
    """
    young, nu, rho = np.array([materials[owner] for owner in owners]).T
    longitudinal = young * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
    stiffness = np.zeros((4, 4))
    mass = np.zeros(4)
    for element in range(3):
        rows = np.s_[element : element + 2]
        stiffness[rows, rows] += longitudinal[element] * np.array([[1, -1], [-1, 1]])
        mass[rows] += rho[element] / 2
    free = np.array([1, 2])
    u, v, a = np.zeros(4), np.zeros(4), np.zeros(4)
    history = []
    previous = 0.0
    for time, end in zip(times, top, strict=True):
        dt = time - previous
        previous = time
        u_pred = u + dt * v + 0.5 * (1 - 2 * beta) * dt**2 * a
        v_pred = v + (1 - gamma) * dt * a
        new = u_pred.copy()
        new[0], new[3] = 0.0, end
        effective = stiffness + np.diag(mass) / (beta * dt**2)
        rhs = np.diag(mass)[np.ix_(free, free)] @ u_pred[free] / (beta * dt**2)
        rhs -= stiffness[np.ix_(free, [0, 3])] @ new[[0, 3]]
        new[free] = np.linalg.solve(effective[np.ix_(free, free)], rhs)
        a = (new - u_pred) / (beta * dt**2)
        v = v_pred + gamma * dt * a
        u = new
        history.append((u.copy(), v.copy()))
    return history


@pytest.mark.parametrize("integration", ["full", "reduced"])
def test_distinct_constant_elastic_implicit_dynamics_matches_newmark_bar(
    tmp_path, monkeypatch, integration
):
    """Two clearly different cards against an independent lumped-mass Newmark column.

    The ramp is short against the column's period, so inertia and stiffness both shape the
    history, and swapping the owners' cards moves it far outside the tolerance. The one-point
    HEX8 (``reduced``) has no hourglass control with several cards, but the laterally held
    column moves each level as one, a constant-strain field that excites none of its
    zero-energy modes, so it gives the same answer; the schema warns about the missing control.
    """
    dt, total, ramp_end = 0.05, 1.0, 0.3
    ramp = {
        "type": "ramp",
        "start": 0.0,
        "end": _END_DISPLACEMENT,
        "t_start": 0.0,
        "t_end": ramp_end,
    }
    with _hourglass_warning(integration):
        sim = _manager(
            tmp_path / "model",
            False,
            "global",
            False,
            analysis="implicit_dynamic",
            time={"total": total, "dt": dt},
            dirichlet_end=ramp,
            loads=False,
            mechanical={"load_predictor": "none", "atol": 1e-12, "rtol": 1e-12},
            integration=integration,
        )
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    strategy = sim.strategy
    advance = strategy._advance
    observed = []

    def record():
        result = advance()
        assert result.converged
        observed.append(
            (result.time, sim.Displacement.to_numpy().copy(), sim.Velocity.to_numpy().copy())
        )
        return result

    monkeypatch.setattr(strategy, "_advance", record)
    # The ramp ends inside the run, a kink of the prescribed displacement: warned once.
    with pytest.warns(PrescribedVelocityKinkWarning, match="a displacement on 'z3'") as kinks:
        _run(sim, monkeypatch)
    assert len([w for w in kinks if w.category is PrescribedVelocityKinkWarning]) == 1
    times = np.array([entry[0] for entry in observed])
    np.testing.assert_allclose(times, dt * np.arange(1, round(total / dt) + 1), rtol=1e-12)
    top = _END_DISPLACEMENT * np.minimum(times / ramp_end, 1.0)
    reference = _newmark_bar_reference(_MATERIALS, _OWNERS, times, top)
    swapped = _newmark_bar_reference(_MATERIALS, (101, 7, 101), times, top)
    z = sim.position.to_numpy()[:, 2].astype(int)
    free = (z == 1) | (z == 2)
    scale_u = _END_DISPLACEMENT
    scale_v = max(np.abs(v[1:3]).max() for _, v in reference)
    worst_swap = 0.0
    for (_, u, v), (u_ref, v_ref), (u_swap, _) in zip(observed, reference, swapped, strict=True):
        np.testing.assert_allclose(u[:, 2] / scale_u, u_ref[z] / scale_u, rtol=0, atol=1e-9)
        np.testing.assert_allclose(
            v[free, 2] / scale_v, v_ref[z[free]] / scale_v, rtol=0, atol=1e-9
        )
        np.testing.assert_allclose(u[:, :2], 0.0, atol=1e-12)
        worst_swap = max(worst_swap, np.abs(u_swap - u_ref).max() / scale_u)
    assert worst_swap > 1e-3
    # Inertia matters: the free levels lag the quasi-static (linear) profile.
    static_gap = max(
        np.abs(u_ref[1:3] - _bar_reference(plane_force=0.0, end=end)[2][1:3]).max()
        for (u_ref, _), end in zip(reference, top, strict=True)
    )
    assert static_gap > 0.05 * _END_DISPLACEMENT


def _newmark_velocity_bar_reference(
    materials, owners, times, top_velocity, top_rate, beta=0.25, gamma=0.5
):
    """Newmark history of the uniaxial-strain column with a prescribed top velocity.

    Same column and lumped mass as ``_newmark_bar_reference``. The top level moves at
    ``top_velocity(t)``: its acceleration at each step end solves the Newmark velocity update
    ``v_{n+1} = v_n + dt ((1 - gamma) a_n + gamma a_{n+1})`` for that velocity, and its
    displacement follows from ``u_{n+1} = u_n + dt v_n + dt^2 ((1/2 - beta) a_n + beta a_{n+1})``.
    The start state is at rest except the top, which starts at ``top_velocity(0)`` with
    acceleration ``top_rate`` (the rate of the prescribed velocity at ``t = 0``). Returns
    ``(u, v, a)`` per step, one value per level.
    """
    young, nu, rho = np.array([materials[owner] for owner in owners]).T
    longitudinal = young * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
    stiffness = np.zeros((4, 4))
    mass = np.zeros(4)
    for element in range(3):
        rows = np.s_[element : element + 2]
        stiffness[rows, rows] += longitudinal[element] * np.array([[1, -1], [-1, 1]])
        mass[rows] += rho[element] / 2
    free = np.array([1, 2])
    u, v, a = np.zeros(4), np.zeros(4), np.zeros(4)
    v[3], a[3] = top_velocity(0.0), top_rate
    history = []
    previous = 0.0
    for time in times:
        dt = time - previous
        previous = time
        a_top = (top_velocity(time) - v[3] - (1 - gamma) * dt * a[3]) / (gamma * dt)
        u_top = u[3] + dt * v[3] + dt**2 * ((0.5 - beta) * a[3] + beta * a_top)
        u_pred = u + dt * v + (0.5 - beta) * dt**2 * a
        new = u_pred.copy()
        new[0], new[3] = 0.0, u_top
        effective = stiffness + np.diag(mass) / (beta * dt**2)
        rhs = mass[free] * u_pred[free] / (beta * dt**2)
        rhs -= stiffness[np.ix_(free, [0, 3])] @ new[[0, 3]]
        new[free] = np.linalg.solve(effective[np.ix_(free, free)], rhs)
        a_new = (new - u_pred) / (beta * dt**2)
        a_new[0], a_new[3] = 0.0, a_top
        v = v + dt * ((1 - gamma) * a + gamma * a_new)
        u, a = new, a_new
        history.append((u.copy(), v.copy(), a.copy()))
    return history


_TOP_RATE = 0.012  # [m/s^2] slope of the linear velocity ramp: u_top = 0.006 at t = 1
_TOP_SPEED = 0.007  # [m/s] end value of the cosine velocity ramp


@pytest.mark.parametrize(
    ("cards", "value", "velocity", "rate"),
    [
        (
            "distinct",
            {"type": "ramp", "start": 0.0, "end": _TOP_RATE, "t_start": 0.0, "t_end": 1.0},
            lambda t: _TOP_RATE * min(t, 1.0),
            _TOP_RATE,
        ),
        (
            "single",
            {"type": "cosine_ramp", "start": 0.0, "end": _TOP_SPEED, "t_start": 0.0, "t_end": 0.3},
            lambda t: _TOP_SPEED * 0.5 * (1.0 - np.cos(np.pi * min(t / 0.3, 1.0))),
            0.0,
        ),
        (
            "single",
            {"type": "ramp", "start": 0.0, "end": _TOP_SPEED, "t_start": 0.0, "t_end": 0.3},
            lambda t: _TOP_SPEED * min(t / 0.3, 1.0),
            _TOP_SPEED / 0.3,
        ),
    ],
    ids=["distinct_linear_ramp", "single_cosine_ramp_hold", "single_linear_ramp_hold"],
)
def test_velocity_driven_implicit_dynamics_matches_newmark_bar(
    tmp_path, monkeypatch, cards, value, velocity, rate
):
    """A velocity Dirichlet top under implicit dynamics against the Newmark column.

    The prescribed velocity enters each step as the displacement whose Newmark corrector
    returns it, so the top velocity equals the prescribed one at every step end and its
    acceleration is the Newmark acceleration of that history. The linear ramp starts with
    acceleration ``_TOP_RATE``; a start from zero acceleration would make the top
    acceleration alternate between 0 and twice the rate, which the acceleration check
    catches. With distinct cards the history with the owners exchanged must differ by more
    than 1e-3 of the displacement scale. A linear ramp that then holds has a kink inside the
    run: the run warns once (``PrescribedVelocityKinkWarning``) and its top acceleration
    swings to either side of zero after the kink exactly as the reference does.
    """
    kinked = value["type"] == "ramp" and value["t_end"] < 1.0
    dt, total = 0.05, 1.0
    if cards == "distinct":
        materials, owners = _MATERIALS, _OWNERS
    else:
        materials, owners = {7: _MATERIALS[7]}, (7, 7, 7)
    sim = _manager(
        tmp_path / "model",
        False,
        "global",
        False,
        materials=materials,
        owners=owners,
        analysis="implicit_dynamic",
        time={"total": total, "dt": dt},
        dirichlet_end=value,
        top_field="velocity",
        loads=False,
        mechanical={"load_predictor": "none", "atol": 1e-12, "rtol": 1e-12},
    )
    grouped = isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    assert grouped == (cards == "distinct")
    strategy = sim.strategy
    advance = strategy._advance
    observed = []

    def record():
        result = advance()
        assert result.converged
        observed.append(
            (
                result.time,
                sim.Displacement.to_numpy().copy(),
                sim.Velocity.to_numpy().copy(),
                sim.Acceleration.to_numpy().copy(),
            )
        )
        return result

    monkeypatch.setattr(strategy, "_advance", record)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PrescribedVelocityKinkWarning)
        _run(sim, monkeypatch)
    kink_warnings = [w for w in caught if issubclass(w.category, PrescribedVelocityKinkWarning)]
    assert len(kink_warnings) == (1 if kinked else 0)
    times = np.array([entry[0] for entry in observed])
    np.testing.assert_allclose(times, dt * np.arange(1, round(total / dt) + 1), rtol=1e-12)
    reference = _newmark_velocity_bar_reference(materials, owners, times, velocity, rate)
    if kinked:
        after = [state[2][3] for state, time in zip(reference, times, strict=True) if time > 0.3]
        assert np.abs(after).min() > 0.5 * rate  # swings to either side of the new rate (0)
        assert np.all(np.sign(after[1:]) == -np.sign(after[:-1]))
    z = sim.position.to_numpy()[:, 2].astype(int)
    scales = [max(np.abs(state[k]).max() for state in reference) for k in range(3)]
    for (time, *state), expected in zip(observed, reference, strict=True):
        for field, ref, scale in zip(state, expected, scales, strict=True):
            np.testing.assert_allclose(field[:, 2] / scale, ref[z] / scale, rtol=0, atol=1e-9)
            np.testing.assert_allclose(field[:, :2], 0.0, atol=1e-12)
        # The top moves exactly at the prescribed velocity.
        assert expected[1][3] == pytest.approx(velocity(time), rel=1e-12, abs=1e-15)
    if cards == "distinct":
        # A start from rest acceleration would alternate; this one stays on the ramp's rate.
        np.testing.assert_allclose([state[2][3] for state in reference], _TOP_RATE, rtol=1e-12)
        swapped = _newmark_velocity_bar_reference(materials, (101, 7, 101), times, velocity, rate)
        worst_swap = max(
            np.abs(u_swap - u_ref).max() / scales[0]
            for (u_ref, _, _), (u_swap, _, _) in zip(reference, swapped, strict=True)
        )
        assert worst_swap > 1e-3


def test_tl_constant_elastic_implicit_dynamics_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="quasi_static or explicit_dynamic analyses only"):
        _manager(
            tmp_path / "model",
            False,
            "global",
            False,
            formulation="total_lagrangian",
            analysis="implicit_dynamic",
            time={"total": 1.0, "dt": 0.25},
            dirichlet_end=_RAMP,
        )


_EXPLICIT_DT, _EXPLICIT_STEPS, _EXPLICIT_SPEED = 0.01, 20, 0.01


def _explicit_column(
    directory: Path,
    formulation: str,
    reverse: bool,
    top_speed: float | None = None,
    integration: str = "full",
    materials: dict | None = None,
    owners: tuple[int, ...] = _OWNERS,
) -> UnifiedSimManager:
    """The layered column under explicit dynamics: lateral motion held, base fixed, initial
    axial velocity growing linearly with height, no loads. ``top_speed`` adds a constant axial
    velocity Dirichlet condition on the top plane."""
    directory.mkdir()
    mesh_path = _write_bar(directory, "hex8", owners)
    cards = [
        {
            "id": material,
            "regions": [material],
            "type": "Elastic",
            "Elastic": {"E": young, "nu": nu, "rho": rho},
        }
        for material, (young, nu, rho) in (materials or _MATERIALS).items()
    ]
    if reverse:
        cards.reverse()
    raw = {
        "name": "explicit_constant_elastic",
        "mesh": {"file": str(mesh_path), "element_type": "hex8", "integration": integration},
        "physics": {"mechanics": {"analysis_type": "explicit_dynamic", "formulation": formulation}},
        "materials": cards,
        "boundary_conditions": {
            "initial_velocity": [
                {
                    "region": f"z{level}",
                    "components": ["z"],
                    "value": _EXPLICIT_SPEED * level / 3.0,
                }
                for level in range(1, 4)
            ],
            "dirichlet": [
                {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0},
                {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
                *(
                    []
                    if top_speed is None
                    else [
                        {
                            "field": "velocity",
                            "region": "z3",
                            "components": ["z"],
                            "value": top_speed,
                        }
                    ]
                ),
            ],
            "loads": [],
        },
        "solver": {
            "time": {
                "total": _EXPLICIT_DT * _EXPLICIT_STEPS,
                "dt": _EXPLICIT_DT,
                "cfl_factor": 0.8,
                "cutback": {"enabled": False},
            },
            "mechanical": {"type": "explicit_central_diff"},
        },
        "optimization": {
            "field_allocation": "adaptive" if reverse else "global",
            "enable_permutation": reverse,
            "enable_morton_sort": reverse,
        },
        "output": {"directory": str(directory / "out"), "format": "npz", "fields": []},
    }
    config = directory / "column.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return UnifiedSimManager(config_path=config)


def _explicit_chain(owners, formulation, top_speed=None, materials=None):
    """Central difference of the uniaxial-strain column, one degree of freedom per level.

    Each unit element carries the nominal stress of its owner (``(lambda + 2 mu) eps`` in
    small strain, ``(1 + eps)(lambda + 2 mu)(eps + eps^2 / 2)`` for St.-Venant–Kirchhoff) and
    lumps a quarter of its top and bottom face force and an eighth of its mass on each node.
    With ``top_speed`` the top level moves at that constant velocity from ``t = 0`` with zero
    acceleration, so its displacement is ``top_speed * t``.
    """
    stiffness = []
    density = []
    for owner in owners:
        young, nu, rho = (materials or _MATERIALS)[owner]
        lame = young * nu / ((1 + nu) * (1 - 2 * nu))
        stiffness.append(lame + young / (1 + nu))
        density.append(rho)
    stiffness, density = np.array(stiffness), np.array(density)
    mass = np.zeros(4)
    mass[:-1] += density / 8.0
    mass[1:] += density / 8.0
    u = np.zeros(4)
    v = _EXPLICIT_SPEED * np.arange(4) / 3.0
    if top_speed is not None:
        v[3] = top_speed
    a = np.zeros(4)
    history = []
    for _ in range(_EXPLICIT_STEPS):
        u = u + _EXPLICIT_DT * v + 0.5 * _EXPLICIT_DT**2 * a
        u[0] = 0.0
        eps = np.diff(u)
        if formulation == "total_lagrangian":
            nominal = (1 + eps) * stiffness * (eps + 0.5 * eps**2)
        else:
            nominal = stiffness * eps
        force = np.zeros(4)
        force[1:] += nominal / 4.0
        force[:-1] -= nominal / 4.0
        a_new = -force / mass
        a_new[0] = 0.0
        if top_speed is not None:
            a_new[3] = 0.0
        v = v + 0.5 * _EXPLICIT_DT * (a + a_new)
        v[0] = 0.0
        if top_speed is not None:
            v[3] = top_speed
        a = a_new
        history.append((u.copy(), v.copy(), nominal.copy()))
    return history


@pytest.mark.parametrize("formulation", ["small_strain", "total_lagrangian"])
@pytest.mark.parametrize("reverse", [False, True], ids=["original_order", "reversed_permuted"])
def test_explicit_distinct_constant_elastic_matches_owner_chain(tmp_path, formulation, reverse):
    """Explicit central difference with two elastic owners against the per-level chain.

    The owners differ in modulus, Poisson ratio and density, so each element's wave speed,
    stress and lumped mass come from its own card; the chain with the owners exchanged must
    not match.
    """
    sim = _explicit_column(tmp_path / "model", formulation, reverse)
    op = sim.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)
    assert not op.explicit_failure_flags
    owners = [sim.config.materials[index].id for index in sim.domain_manager.mat_id_orig]
    assert tuple(owners) == _OWNERS
    for sub in op.group_operators:
        ids = sub.integrator._group_elem.to_numpy()
        assert sub.integrator._group_constit is sim._materials[owners[ids[0]]]
    strategy = sim.strategy
    strategy.initialize()
    assert strategy.dt == pytest.approx(_EXPLICIT_DT, rel=1e-12)
    z = np.rint(sim.position.to_numpy()[:, 2]).astype(int)
    reference = _explicit_chain(_OWNERS, formulation)
    swapped = _explicit_chain((101, 7, 101), formulation)
    for step, ((u, v, _), (u_swap, _, _)) in enumerate(zip(reference, swapped, strict=True)):
        result = strategy._advance()
        assert result.converged and result.dt == pytest.approx(_EXPLICIT_DT, rel=1e-12)
        strategy._time = result.time
        displacement = sim.Displacement.to_numpy()
        np.testing.assert_array_equal(displacement[:, :2], 0.0)
        scale = np.abs(u).max()
        np.testing.assert_allclose(displacement[:, 2] / scale, u[z] / scale, rtol=0, atol=1e-10)
        velocity = sim.Velocity.to_numpy()[:, 2]
        np.testing.assert_allclose(
            velocity / np.abs(v).max(), v[z] / np.abs(v).max(), rtol=0, atol=1e-10
        )
        if step == len(reference) - 1:
            assert np.abs(u - u_swap).max() > 1e-4 * scale
    # Under uniaxial strain the axial Cauchy stress equals the nominal stress (J = F_zz).
    _, _, cauchy = reference[-1]
    stress = sim.fields.to_original_numpy("Stress")[..., 2]
    np.testing.assert_allclose(
        stress / np.abs(cauchy).max(),
        np.broadcast_to(cauchy[:, None], stress.shape) / np.abs(cauchy).max(),
        rtol=0,
        atol=1e-10,
    )


@pytest.mark.parametrize(
    ("formulation", "integration"),
    [("small_strain", "full"), ("total_lagrangian", "full"), ("small_strain", "reduced")],
)
def test_explicit_velocity_driven_constant_elastic_matches_owner_chain(
    tmp_path, formulation, integration
):
    """A velocity Dirichlet top on two elastic owners against the per-level chain.

    The top plane moves at three times the initial top speed, so the prescribed velocity, not
    the initial profile, drives the column; the chain with the owners exchanged must differ
    by more than 1e-3 of the displacement scale (it differs by about 0.33). The one-point HEX8
    runs without hourglass control here; each level moves as one, so no zero-energy mode is
    excited and the chain is matched as with full integration.
    """
    top_speed = 3.0 * _EXPLICIT_SPEED
    with _hourglass_warning(integration):
        sim = _explicit_column(
            tmp_path / "model", formulation, False, top_speed=top_speed, integration=integration
        )
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    assert tuple(sim.config.materials[i].id for i in sim.domain_manager.mat_id_orig) == _OWNERS
    strategy = sim.strategy
    strategy.initialize()
    z = np.rint(sim.position.to_numpy()[:, 2]).astype(int)
    reference = _explicit_chain(_OWNERS, formulation, top_speed)
    swapped = _explicit_chain((101, 7, 101), formulation, top_speed)
    worst_swap = 0.0
    for step, ((u, v, _), (u_swap, _, _)) in enumerate(zip(reference, swapped, strict=True)):
        result = strategy._advance()
        assert result.converged and result.dt == pytest.approx(_EXPLICIT_DT, rel=1e-12)
        strategy._time = result.time
        displacement = sim.Displacement.to_numpy()
        np.testing.assert_array_equal(displacement[:, :2], 0.0)
        scale = np.abs(u).max()
        assert u[3] == pytest.approx(top_speed * _EXPLICIT_DT * (step + 1), rel=1e-12)
        np.testing.assert_allclose(displacement[:, 2] / scale, u[z] / scale, rtol=0, atol=1e-10)
        velocity = sim.Velocity.to_numpy()[:, 2]
        np.testing.assert_allclose(
            velocity / np.abs(v).max(), v[z] / np.abs(v).max(), rtol=0, atol=1e-10
        )
        worst_swap = max(worst_swap, np.abs(u - u_swap).max() / scale)
    assert worst_swap > 1e-3
    _, _, nominal = reference[-1]
    stress = sim.fields.to_original_numpy("Stress")[..., 2]
    np.testing.assert_allclose(
        stress / np.abs(nominal).max(),
        np.broadcast_to(nominal[:, None], stress.shape) / np.abs(nominal).max(),
        rtol=0,
        atol=1e-10,
    )


def test_one_point_hex8_quasi_static_prescribed_column_uses_each_owner(tmp_path, monkeypatch):
    """One-point HEX8, quasi-static, every node prescribed: each element's stress from its card.

    The levels are held at 0, 1, 3 and 6 thousandths, so the three elements carry axial strains
    1e-3, 2e-3 and 3e-3 and the stress of element ``e`` is its owner's
    ``(lambda, lambda, lambda + 2 mu) * eps_e``. The stresses with the owners exchanged must
    differ by more than 1e-3 of the stress scale.
    """
    levels = (0.0, 0.001, 0.003, 0.006)
    held = tuple(
        {
            "field": "displacement",
            "region": f"z{level}",
            "components": ["z"],
            "value": levels[level],
        }
        for level in (1, 2)
    )
    with _hourglass_warning("reduced"):
        sim = _manager(
            tmp_path / "model",
            False,
            "global",
            False,
            integration="reduced",
            loads=False,
            dirichlet_end=levels[3],
            extra_dirichlet=held,
        )
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    _run(sim, monkeypatch)
    _assert_bar_displacement(sim, np.array(levels))
    strain = np.diff(levels)

    def stresses(owners):
        young, nu, _ = np.array([_MATERIALS[owner] for owner in owners]).T
        lame = young * nu / ((1 + nu) * (1 - 2 * nu))
        longitudinal = lame + young / (1 + nu)
        return np.column_stack((lame * strain, lame * strain, longitudinal * strain))

    expected, swapped = stresses(_OWNERS), stresses((101, 7, 101))
    stress = sim.fields.to_original_numpy("Stress")
    assert stress.shape[1] == 1  # one Gauss point per element
    scale = np.abs(expected).max()
    np.testing.assert_allclose(stress[:, 0, :3] / scale, expected / scale, rtol=0, atol=1e-10)
    np.testing.assert_allclose(stress[:, 0, 3:] / scale, 0.0, atol=1e-10)
    assert np.abs(swapped - expected).max() / scale > 1e-3


_DENSITY_ONLY = {7: _MATERIALS[7], 101: (*_MATERIALS[7][:2], _MATERIALS[101][2])}
# Not mirror-symmetric: with alternating owners the free levels would carry the same lumped
# mass after an exchange, and only the masses tell density-only cards apart.
_DENSITY_OWNERS, _DENSITY_SWAPPED = (7, 101, 101), (101, 7, 7)


@pytest.mark.parametrize("formulation", ["small_strain", "total_lagrangian"])
def test_density_only_cards_explicit_match_owner_chain(tmp_path, formulation):
    """Cards with the same E and nu and different densities, velocity-driven top.

    Only the lumped mass (and the wave speed in the stable step) tells the owners apart; the
    grouped route keeps each card's density, so the chain with the densities exchanged must
    differ by more than 1e-3 of the displacement scale.
    """
    top_speed = 3.0 * _EXPLICIT_SPEED
    sim = _explicit_column(
        tmp_path / "model",
        formulation,
        False,
        top_speed=top_speed,
        materials=_DENSITY_ONLY,
        owners=_DENSITY_OWNERS,
    )
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    np.testing.assert_array_equal(sim.rho_by_mat.to_numpy(), [5100.0, 8300.0])
    strategy = sim.strategy
    strategy.initialize()
    z = np.rint(sim.position.to_numpy()[:, 2]).astype(int)
    reference = _explicit_chain(_DENSITY_OWNERS, formulation, top_speed, _DENSITY_ONLY)
    swapped = _explicit_chain(_DENSITY_SWAPPED, formulation, top_speed, _DENSITY_ONLY)
    worst_swap = 0.0
    for (u, v, _), (u_swap, _, _) in zip(reference, swapped, strict=True):
        result = strategy._advance()
        assert result.converged and result.dt == pytest.approx(_EXPLICIT_DT, rel=1e-12)
        strategy._time = result.time
        scale = np.abs(u).max()
        displacement = sim.Displacement.to_numpy()
        np.testing.assert_allclose(displacement[:, 2] / scale, u[z] / scale, rtol=0, atol=1e-10)
        velocity = sim.Velocity.to_numpy()[:, 2]
        np.testing.assert_allclose(
            velocity / np.abs(v).max(), v[z] / np.abs(v).max(), rtol=0, atol=1e-10
        )
        worst_swap = max(worst_swap, np.abs(u - u_swap).max() / scale)
    assert worst_swap > 1e-3


def test_density_only_cards_implicit_dynamics_match_newmark_bar(tmp_path, monkeypatch):
    """Same E and nu, different densities, under implicit dynamics against the Newmark column."""
    dt, total, ramp_end = 0.05, 1.0, 0.3
    ramp = {
        "type": "ramp",
        "start": 0.0,
        "end": _END_DISPLACEMENT,
        "t_start": 0.0,
        "t_end": ramp_end,
    }
    sim = _manager(
        tmp_path / "model",
        False,
        "global",
        False,
        materials=_DENSITY_ONLY,
        owners=_DENSITY_OWNERS,
        analysis="implicit_dynamic",
        time={"total": total, "dt": dt},
        dirichlet_end=ramp,
        loads=False,
        mechanical={"load_predictor": "none", "atol": 1e-12, "rtol": 1e-12},
    )
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    strategy = sim.strategy
    advance = strategy._advance
    observed = []

    def record():
        result = advance()
        assert result.converged
        observed.append((result.time, sim.Displacement.to_numpy().copy()))
        return result

    monkeypatch.setattr(strategy, "_advance", record)
    _run(sim, monkeypatch)
    times = np.array([entry[0] for entry in observed])
    top = _END_DISPLACEMENT * np.minimum(times / ramp_end, 1.0)
    reference = _newmark_bar_reference(_DENSITY_ONLY, _DENSITY_OWNERS, times, top)
    swapped = _newmark_bar_reference(_DENSITY_ONLY, _DENSITY_SWAPPED, times, top)
    z = sim.position.to_numpy()[:, 2].astype(int)
    worst_swap = 0.0
    for (_, u), (u_ref, _), (u_swap, _) in zip(observed, reference, swapped, strict=True):
        np.testing.assert_allclose(
            u[:, 2] / _END_DISPLACEMENT, u_ref[z] / _END_DISPLACEMENT, rtol=0, atol=1e-9
        )
        worst_swap = max(worst_swap, np.abs(u_swap - u_ref).max() / _END_DISPLACEMENT)
    assert worst_swap > 1e-3


_VELOCITY_PLANE = {"field": "velocity", "region": "z2", "components": ["z"], "value": 0.01}


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        (
            {"field": "temperature", "region": "z1", "value": 400.0},
            "it is applied by the thermal solve only",
        ),
        (
            {"field": "phase_field", "region": "z1", "value": 0.5},
            "it is applied by the phase-field solve only",
        ),
        (_VELOCITY_PLANE, "a quasi-static solve has no velocity"),
    ],
    ids=["temperature_without_thermal", "phase_field", "velocity_quasi_static"],
)
def test_distinct_constant_elastic_unapplied_dirichlet_is_refused_at_schema(
    tmp_path, entry, message
):
    """A Dirichlet entry no solver of the run reads fails config validation, before any route."""
    with pytest.raises(ConfigError, match=re.escape(message)) as err:
        _manager(tmp_path / "model", False, "global", False, extra_dirichlet=(entry,))
    assert "dirichlet[3]" in str(err.value.__cause__)


@pytest.mark.parametrize("element", ["hex20", "tet4"])
def test_omitted_integration_keeps_quadratic_and_tet_grouping(tmp_path, element):
    """HEX20 and tetrahedra record 'reduced' for an omitted key, which does not select a
    one-point rule for them, so the grouped route stays selected."""
    sim = _manager(
        tmp_path / "model", False, "global", False, element=element, integration=None, loads=False
    )
    assert sim.config.mesh.integration == "reduced"
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)


@pytest.mark.parametrize("solver_type", ["lbfgs", "fr_ncg"])
@pytest.mark.parametrize("analysis", ["quasi_static", "implicit_dynamic"])
def test_distinct_constant_elastic_refuses_energy_minimisers(tmp_path, analysis, solver_type):
    with pytest.raises(ConfigError, match="not available in tifem: it minimises an energy"):
        _manager(
            tmp_path / "model",
            False,
            "global",
            False,
            analysis=analysis,
            solver_type=solver_type,
            mechanical={"load_predictor": "none"},
        )


def test_tl_constant_elastic_matches_svk_bar(tmp_path, monkeypatch):
    from scipy.optimize import brentq

    sim = _manager(tmp_path / "model", False, "global", False, formulation="total_lagrangian")
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    _run(sim, monkeypatch)
    young, nu, _ = np.array([_MATERIALS[owner] for owner in _OWNERS]).T
    longitudinal = young * (1 - nu) / ((1 + nu) * (1 - 2 * nu))

    def nominal_stress(element, stretch):
        # uniaxial strain: E33 = (l^2 - 1) / 2, S33 = M E33, P33 = l S33
        return stretch * longitudinal[element] * (stretch**2 - 1) / 2

    def stretch_for(element, stress):
        return brentq(lambda s: nominal_stress(element, s) - stress, 0.5, 1.5, xtol=1e-15)

    def end_gap(upper):
        # elements 1 and 2 carry ``upper``; element 0 carries upper + the plane load
        lower = upper + 4 * _FORCE
        stretches = (stretch_for(0, lower), stretch_for(1, upper), stretch_for(2, upper))
        return sum(stretches) - 3 - _END_DISPLACEMENT

    upper = brentq(end_gap, -1e4, 1e4, xtol=1e-13)
    stretches = (stretch_for(0, upper + 4 * _FORCE), stretch_for(1, upper), stretch_for(2, upper))
    uz = np.concatenate(([0.0], np.cumsum(np.subtract(stretches, 1.0))))
    _assert_bar_displacement(sim, uz)
    green = (np.square(stretches) - 1) / 2
    np.testing.assert_allclose(sim.Strain.to_numpy()[..., 2], np.repeat(green[:, None], 8, 1))


def test_elastic_element_dump_is_refused_at_schema(tmp_path):
    with pytest.raises(ConfigError, match="requires at least one material with a Plastic block"):
        _manager(
            tmp_path / "model",
            False,
            "global",
            False,
            formulation="total_lagrangian",
            element_dump=True,
        )


def test_common_stiffness_keeps_per_material_density(tmp_path):
    sim = _manager(
        tmp_path / "model",
        False,
        "global",
        False,
        formulation="total_lagrangian",
        same_moduli=True,
    )
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    np.testing.assert_array_equal(sim.rho_by_mat.to_numpy(), [5100.0, 8300.0])
