"""The rate-form plastic route builds one constitutive block per material.

Two HEX8 stacked in z, uniaxial strain (``u_x = u_y = 0`` everywhere, bottom held, top pulled,
the middle nodes free in z): a soft power-law layer and a strong one in series carry the same
axial stress. The soft layer flows and the strong one stays elastic. With one block,
``Sim.Constit`` (the first material), for every element both layers flowed alike, whichever
material came first. Routes without per-material blocks refuse such a mesh.
"""

import gc

import numpy as np
import pytest

ti = pytest.importorskip("taichi")

H_MM = 1.0
DT, NSTEPS = 0.01, 4
SOFT, STRONG = 300.0e6, 3000.0e6  # [Pa] sigma0
EPS_END = 0.02  # top displacement / total height


def _write_mesh(path):
    idx, nodes = {}, []
    for k in range(3):
        for j in range(2):
            for i in range(2):
                idx[(i, j, k)] = len(nodes) + 1
                nodes.append((i * H_MM, j * H_MM, k * H_MM))
    lines = ["*HEADING", "two-layer column", "*NODE"]
    lines += [f"{n}, {x!r}, {y!r}, {z!r}" for n, (x, y, z) in enumerate(nodes, 1)]
    lines.append("*ELEMENT, TYPE=C3D8")
    for e in range(2):
        conn = [(0, 0, e), (1, 0, e), (1, 1, e), (0, 1, e)]
        conn += [(0, 0, e + 1), (1, 0, e + 1), (1, 1, e + 1), (0, 1, e + 1)]
        lines.append(f"{e + 1}, " + ", ".join(str(idx[c]) for c in conn))
    lines += ["*ELSET, ELSET=0", "1", "*ELSET, ELSET=1", "2"]
    sets = {
        "all": list(range(1, len(nodes) + 1)),
        "z0": [idx[(i, j, 0)] for i in range(2) for j in range(2)],
        "z2": [idx[(i, j, 2)] for i in range(2) for j in range(2)],
    }
    for name, ids in sets.items():
        lines += [f"*NSET, NSET={name}", ", ".join(map(str, sorted(ids)))]
    path.write_text("\n".join(lines) + "\n")


def _material(mid, sigma0):
    return {
        "id": mid,
        "regions": [mid],
        "type": "PowerLawModel",
        "Elastic": {"E": 200.0e9, "nu": 0.3, "rho": 7850.0},
        "Plastic": {
            "sigma0": sigma0,
            "eps0": 1.0e-3,
            "n": 0.3,
            "edot0": 1.0,
            "m": 0.02,
            "k": 1.0,
            "T_ref": 293.0,
            "T_melt": 1793.0,
        },
        "Thermal": {"thermal_expansion": 0.0, "specific_heat": 460.0, "QT_factor": 0.9},
    }


def _raw(mesh, out, route, sigmas, first):
    u_end = EPS_END * 2.0 * H_MM * 1e-3
    ramp = {"type": "ramp", "start": 0.0, "end": u_end, "t_start": 0.0, "t_end": DT * NSTEPS}
    materials = [_material(0, sigmas[0]), _material(1, sigmas[1])]
    if first == 1:
        materials.reverse()
    return {
        "name": f"two_layer_{route}",
        "mesh": {"file": str(mesh), "element_type": "hex8", "dim": 3, "scale_factor": 1e-3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": route,
            }
        },
        "materials": materials,
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "all", "components": ["x"], "value": 0.0},
                {"field": "displacement", "region": "all", "components": ["y"], "value": 0.0},
                {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
                {"field": "displacement", "region": "z2", "components": ["z"], "value": ramp},
            ]
        },
        "solver": {
            "time": {"total": DT * NSTEPS, "dt": DT},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "block_jacobi",
                "rtol": 1e-10,
                "atol": 1e-9,
                "maxiter": 50,
            },
        },
        "output": {"directory": str(out), "frequency": 10_000, "fields": ["displacement"]},
    }


def _build(tmp, route, sigmas=(SOFT, STRONG), first=0, traction=None):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh = tmp / "column.inp"
    _write_mesh(mesh)
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=True, log_level=ti.WARN)
    raw = _raw(mesh, tmp / "out", route, sigmas, first)
    if traction is not None:
        raw["physics"]["mechanics"]["formulation"] = "small_strain"
        raw["boundary_conditions"]["dirichlet"].pop()
        raw["boundary_conditions"]["loads"] = [
            {"type": "traction", "region": "z2", "value": [0.0, 0.0, traction]}
        ]
        for material in raw["materials"]:
            if material["id"] == 1:
                material["Elastic"]["E"] = 100.0e9
    return UnifiedSimManager(config=SimConfig(**raw))


@pytest.mark.parametrize(
    ("route", "first"),
    [
        pytest.param("implicit_dynamic", 1, id="implicit_dynamic-strong_first"),
        pytest.param("quasi_static", 0, id="quasi_static-soft_first"),
    ],
)
def test_each_layer_follows_its_own_material(tmp_path, route, first):
    from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

    mgr = _build(tmp_path, route, first=first)
    assert isinstance(mgr.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    mgr.run()
    sim = mgr.strategy._get_sim()
    peeq = sim.PEEQ.to_numpy()
    stress = sim.Stress.to_numpy()  # Cauchy, Voigt (xx, yy, zz, ...)
    # Element ids follow the mesh: 0 = soft layer (z in [0, 1]), 1 = strong layer.
    assert peeq[0].min() > 1e-3, peeq
    np.testing.assert_array_equal(peeq[1], 0.0)
    # Series layers carry one axial stress (Newton-tolerance equilibrium of the middle nodes).
    szz = stress[..., 2]
    np.testing.assert_allclose(szz[0], szz[1].mean(), rtol=1e-6)
    # The soft layer sits on its flow stress, above its sigma0 at room temperature.
    assert szz[0].mean() > SOFT * (1.0 - 293.15 / 1793.0)


def test_identical_materials_keep_the_single_block_route(tmp_path):
    from tifem.fe_operators.adapters import MechanicalOperatorPartial

    mgr = _build(tmp_path, "quasi_static", sigmas=(SOFT, SOFT))
    assert isinstance(mgr.components.fe_operators["mechanical"], MechanicalOperatorPartial)


def test_explicit_rate_form_route_binds_one_block_per_material(tmp_path):
    from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

    mgr = _build(tmp_path, "explicit_dynamic")
    op = mgr.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)
    assert {material_id for material_id, _ in op.explicit_failure_flags} == {0, 1}
    constitutive = {sub.integrator._constit for sub in op.group_operators}
    assert constitutive == {mgr._materials[0], mgr._materials[1]}


@pytest.mark.parametrize("first", [0], ids=["soft_first"])
def test_two_material_bar_balances_traction_once(tmp_path, monkeypatch, first):
    from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

    nodal_load = 10.0
    manager = _build(tmp_path, "quasi_static", first=first, traction=nodal_load)
    op = manager.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)
    sim = op.sim
    sim.dt = DT

    load = op.bc_context.loads[0]
    assemble_load = load.assemble_fext
    calls = 0

    def count_assemblies(*args, **kwargs):
        nonlocal calls
        calls += 1
        assemble_load(*args, **kwargs)

    monkeypatch.setattr(load, "assemble_fext", count_assemblies)
    top = np.asarray(manager.components.mesh.get_nodes_by_region("z2"))
    expected_residual = np.zeros((sim.Nnodes, 3))
    expected_residual[top, 2] = -nodal_load
    residual = ti.Vector.field(3, dtype=ti.f64, shape=sim.Force.shape)
    for evaluation, out in enumerate((residual, sim.Force, None), start=1):
        op.assemble_residual(sim.Displacement, sim, out)
        actual = sim.Force if out is None else out
        np.testing.assert_array_equal(actual.to_numpy(), expected_residual)
        assert calls == evaluation

    manager.run()
    # With transverse motion constrained, each layer carries the same axial
    # stress and its uniaxial-strain modulus is lambda + 2 mu.
    height = H_MM * 1e-3
    stress = 4.0 * nodal_load / height**2
    nu = 0.3
    modulus = np.array([200.0e9, 100.0e9]) * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))
    top_displacement = height * np.sum(stress / modulus)
    np.testing.assert_allclose(sim.Stress.to_numpy()[..., 2], stress, rtol=1e-8)
    np.testing.assert_allclose(sim.Displacement.to_numpy()[top, 2], top_displacement, rtol=1e-8)
    np.testing.assert_array_equal(sim.PEEQ.to_numpy(), 0.0)
