"""A ``type: Law`` card on explicit small-strain HEX8 dynamics, through the real manager and
the real explicit strategy.

* routing: the card reaches ``UserLawIntegrator``, never ``EVP_Uni`` or the elastic integrator;
* one element under prescribed homogeneous cyclic strain (two reversals): stress and state at
  every point equal the ticonstit material-point driver fed the same strain increments;
* a Chaboche card with every ``C_i = 0`` equals the existing Voce J2 explicit small-strain route;
* on a distorted multi-element patch with a nonuniform displacement, the internal force equals
  an independent NumPy assembly from the point stresses;
* repeating the force evaluation without a commit gives the same bits and commits nothing;
* a failed point stops the step before the commit and the error names element, point and
  status (a step that only asks for a retry is cut back first, until the budget is spent; the
  retry is tested in test_user_law_restart.py); the start-acceleration evaluation is checked
  the same way;
* new parameter values with the same law structure reuse the compiled kernels;
* the stable step is measured with the law's own moduli, as for an elastic-plastic card, and
  new rows may not raise a modulus above them;
* a displacement prescribed as nonzero at t = 0 loads the free nodes from the start and
  enters the committed state with the first step;
* a free bar keeps its momentum to round-off and, below yield, its energy to the scheme's error;
* the committed state is written by name and the run metadata lists the law;
* a law from an installed package equals the driver as well, and the metadata records the
  package, with and without an experimental option in use.
"""

from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pytest
from _helpers.law_package import SWIFT_LAW, install_swift

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

H = 1.0e-3  # element edge [m]
RHO = 7850.0
E_YOUNG = 200.0e9
NU = 0.3
LAW = {
    "name": "Chaboche",
    "params": {
        "sigma0": 200.0e6,
        "Q": 100.0e6,
        "b": 10.0,
        "backstress": [{"C": 60.0e9, "gamma": 600.0}, {"C": 2.0e9, "gamma": 10.0}],
    },
}
# Homogeneous strain direction (tensorial shear), scaled by the amplitude of the path.
E_DIR = np.array([[1.0, 0.3, 0.0], [0.3, -0.4, 0.2], [0.0, 0.2, -0.3]]) * 4.0e-3
DT = 1.0e-9
SEGMENT = 100  # steps per leg of the cyclic path


def _write_mesh(path, nodes, elements, nsets=()):
    lines = ["*NODE"] + [
        f"{i + 1}, {float(x)!r}, {float(y)!r}, {float(z)!r}" for i, (x, y, z) in enumerate(nodes)
    ]
    lines.append("*ELEMENT, TYPE=C3D8")
    lines += [f"{e + 1}, " + ", ".join(str(n + 1) for n in conn) for e, conn in enumerate(elements)]
    lines += ["*ELSET, ELSET=0", ", ".join(str(e + 1) for e in range(len(elements)))]
    lines += ["*NSET, NSET=all_n", ", ".join(str(i + 1) for i in range(len(nodes)))]
    for name, ids in nsets:
        lines += [f"*NSET, NSET={name}", ", ".join(str(i + 1) for i in ids)]
    path.write_text("\n".join(lines) + "\n")
    return path


def _grid(nx, ny, nz, h=H, perturb=0.0, seed=0):
    """Structured HEX8 grid; with ``perturb`` every node moves by up to ``perturb * h``."""
    rng = np.random.default_rng(seed)
    index = {}
    nodes = []
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                x = np.array([i, j, k], float) * h
                if perturb:
                    x += rng.uniform(-perturb, perturb, 3) * h
                index[(i, j, k)] = len(nodes)
                nodes.append(tuple(x))
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    corners += [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    elements = [
        [index[(i + a, j + b, k + c)] for a, b, c in corners]
        for k in range(nz)
        for j in range(ny)
        for i in range(nx)
    ]
    return np.array(nodes), elements


def _raw(tmp_path, mesh, *, card=None, dirichlet=(), initial_velocity=(), total=None, output=None):
    card = deepcopy(card) if card is not None else _law_card()
    out = {"directory": str(tmp_path / "out"), "frequency": 10_000_000, "fields": []}
    out.update(output or {})
    return {
        "name": "user_law_explicit",
        "allow_experimental": True,
        "mesh": {"file": str(mesh), "element_type": "hex8", "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "explicit_dynamic",
                "geometric_stiffness": False,
            }
        },
        "materials": [{"id": 0, "regions": [0], **card}],
        "boundary_conditions": {
            "dirichlet": list(dirichlet),
            "initial_velocity": list(initial_velocity),
            "loads": [],
        },
        "solver": {
            "time": {"total": total or DT * 1000, "dt": DT, "cfl_factor": 0.8},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": out,
        "optimization": {"ti_type": "f64"},
    }


def _law_card(law=None):
    return {
        "type": "Law",
        "Physical": {"rho": RHO},
        "Elastic": {"E": E_YOUNG, "nu": NU},
        "Law": deepcopy(law or LAW),
    }


def _voce_card():
    return {
        "type": "VoceHardening",
        "Physical": {"rho": RHO, "cp": 460.0},
        "Elastic": {"E": E_YOUNG, "nu": NU},
        "Plastic": {
            "sigma0": 200.0e6,
            "Q_inf": 100.0e6,
            "b": 10.0,
            "edot0": 1.0,
            "m": 0.0,
            "alpha": 0.0,
            "T_ref": 293.0,
        },
    }


def _manager(raw):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(config=SimConfig(**raw))


def _cube_with_path(tmp_path, card=None, legs=(1.0, -1.0, 1.0)):
    """One cube, every node prescribed on ``u = a(t) E_DIR x`` with ``a`` through ``legs``."""
    nodes, elements = _grid(1, 1, 1)
    nsets = [(f"n{i}", [i]) for i in range(len(nodes))]
    mesh = _write_mesh(tmp_path / "cube.inp", nodes, elements, nsets)
    table = [[0.0, 0.0]] + [[(i + 1) * SEGMENT * DT, a] for i, a in enumerate(legs)]
    dirichlet = []
    for i, x in enumerate(nodes):
        u = E_DIR @ x
        for c, comp in enumerate("xyz"):
            dirichlet.append(
                {
                    "field": "displacement",
                    "region": f"n{i}",
                    "components": [comp],
                    "value": {"type": "tabular", "table": [[t, a * u[c]] for t, a in table]},
                }
            )
    total = DT * (SEGMENT * len(legs) + 10)
    return _raw(tmp_path, mesh, card=card, dirichlet=dirichlet, total=total)


def _run_steps(manager, n):
    strategy = manager.strategy
    strategy.initialize()
    sim = strategy._get_sim()
    strains, stresses = [], []
    for step in range(1, n + 1):
        strategy._step_count = step
        result = strategy._step()
        strategy._time = result.time
        strains.append(sim.Strain.to_numpy().copy())
        stresses.append(sim.Stress.to_numpy().copy())
    return np.array(strains), np.array(stresses)


def _integrator(manager):
    return manager.components.fe_operators["mechanical"].integrator


def test_a_law_card_reaches_its_own_integrator_only(tmp_path):
    from ticonstit.EVP_Uni import constitutive_model
    from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
        MechanicalIntegrator as ElasticIntegrator,
    )
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
        MechanicalIntegrator as PlasticIntegrator,
    )
    from tifem.FE_integrators.FE_integrator_Disp_UserLaw import UserLawIntegrator
    from tifem.Sim_managers.factories.operator_factory import (
        MechanicalRoute,
        select_mechanical_route,
    )

    manager = _manager(_cube_with_path(tmp_path))
    integrator = _integrator(manager)
    assert type(integrator) is UserLawIntegrator
    assert not isinstance(integrator, (ElasticIntegrator, PlasticIntegrator))
    law = manager.components.materials[0]
    assert not isinstance(law, constitutive_model)
    assert law.contract == "UserLaw_v1" and law.resolved.name == "Chaboche"
    assert manager.strategy.__class__.__name__ == "ExplicitDynamicStrategy"
    route = select_mechanical_route(manager.config, None)
    assert route.kind is MechanicalRoute.USER_LAW
    groups = manager.components.fe_operators["mechanical"].sim._constitutive_groups
    assert len(groups) == 1 and groups[0].constitutive is law
    assert groups[0].signature.criterion_class == "user_law"
    assert groups[0].signature.hardening_class == "Law:Chaboche"


def test_a_region_the_mesh_does_not_have_is_refused(tmp_path):
    raw = _cube_with_path(tmp_path, legs=(1.0,))
    raw["materials"][0]["regions"] = [0, 999]
    with pytest.raises(Exception, match=r"\(id=0\)\.regions: the mesh has no region 999"):
        _manager(raw)


@pytest.mark.parametrize("kind", ["dirichlet", "pressure"])
def test_a_boundary_region_the_mesh_does_not_have_is_refused(tmp_path, kind):
    raw = _cube_with_path(tmp_path, legs=(1.0,))
    if kind == "dirichlet":
        raw["boundary_conditions"]["dirichlet"][0]["region"] = "missing"
    else:
        raw["boundary_conditions"]["loads"] = [
            {"type": "pressure", "region": "missing", "value": 1.0e6}
        ]
    with pytest.raises(RuntimeError, match=r"BC region\(s\) not found in mesh: \['missing'\]"):
        _manager(raw)


@pytest.mark.parametrize("installed", [False, True], ids=["Chaboche", "installed Swift"])
def test_cyclic_homogeneous_strain_equals_the_material_point_driver(
    tmp_path, monkeypatch, installed
):
    from ticonstit.user_law.driver import run_strain_path

    legs = (1.0, -1.0, 1.0)
    card = None
    if installed:
        install_swift(tmp_path / "site", monkeypatch)
        card = _law_card(SWIFT_LAW)
    manager = _manager(_cube_with_path(tmp_path, card=card, legs=legs))
    n = SEGMENT * len(legs)
    integrator = _integrator(manager)
    assert integrator.resolved.name == ("SwiftJ2" if installed else "Chaboche")
    strains, stresses = _run_steps(manager, n)
    state = integrator.state_committed.to_numpy()

    # the computed strain is the prescribed one at every point: u = a(t) E_DIR x
    times = DT * np.arange(1, n + 1)
    table_t = SEGMENT * DT * np.arange(len(legs) + 1)
    amplitude = np.interp(times, table_t, (0.0, *legs))
    direction = E_DIR[(0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)]
    prescribed = amplitude[:, None] * direction[None, :]
    strain_error = np.abs(strains[:, 0] - prescribed[:, None, :]).max() / np.abs(direction).max()
    print(f"strain against the prescribed path {strain_error:.3e}")
    assert strain_error <= 1e-12
    # the reference is driven by the prescribed strain, not by the computed one
    reference = run_strain_path(
        integrator.resolved, np.diff(prescribed, axis=0, prepend=0.0), dt=DT
    )
    sig_ref = np.asarray(reference.stress)[1:]
    state_ref = np.asarray(reference.state)[-1]
    scale = np.abs(sig_ref).max()
    stress_error = np.abs(stresses[:, 0] - sig_ref[:, None, :]).max() / scale
    p_error = np.abs(state[..., 0] - state_ref[0]).max() / state_ref[0]
    back_error = np.abs(state[..., 1:] - state_ref[1:]).max() / scale
    print(f"stress {stress_error:.3e} p {p_error:.3e} backstress {back_error:.3e}")
    assert stress_error <= 1e-9 and p_error <= 1e-9 and back_error <= 1e-9

    # two reversals, each yielding again: p grows on every leg
    p_path = np.asarray(reference.state)[1:, 0]
    for leg in range(len(legs)):
        start, end = leg * SEGMENT, (leg + 1) * SEGMENT - 1
        assert p_path[end] > p_path[start] + 1e-4
    sign = np.sign(sig_ref[SEGMENT - 1, 0]), np.sign(sig_ref[2 * SEGMENT - 1, 0])
    assert sign[0] == -sign[1]


def test_zero_backstress_card_equals_the_voce_j2_explicit_route(tmp_path):
    law = deepcopy(LAW)
    law["params"]["backstress"] = [{"C": 0.0, "gamma": 0.0}]
    legs = (1.0, -1.0)
    n = SEGMENT * len(legs)
    results = {}
    for name, card in (("law", _law_card(law)), ("voce", _voce_card())):
        (tmp_path / name).mkdir()
        raw = _cube_with_path(tmp_path / name, card=card, legs=legs)
        if name == "voce":
            raw.pop("allow_experimental")
        manager = _manager(raw)
        _strains, stresses = _run_steps(manager, n)
        results[name] = stresses
        if name == "voce":
            assert type(_integrator(manager)).__name__ == "MechanicalIntegrator"
    scale = np.abs(results["voce"]).max()
    error = np.abs(results["law"] - results["voce"]).max() / scale
    print(f"law vs Voce J2 route: {error:.3e} of {scale:.4e} Pa")
    assert error <= 1e-8


def _patch(tmp_path):
    nodes, elements = _grid(2, 2, 2, perturb=0.15, seed=3)
    mesh = _write_mesh(tmp_path / "patch.inp", nodes, elements)
    manager = _manager(_raw(tmp_path, mesh))
    manager.strategy.initialize()
    return manager


def _nonuniform_displacement(sim, scale=5.0e-4, seed=5):
    x = sim.position.to_numpy()
    rng = np.random.default_rng(seed)
    a = rng.uniform(-1.0, 1.0, (3, 3))
    b = rng.uniform(-1.0, 1.0, (3, 3))
    return scale * (0.2 * x @ a.T + (x * x) @ b.T / H)


def _hex8_dN(xi, eta, zeta):
    signs = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
        float,
    )
    dN = np.empty((8, 3))
    for a, (sx, sy, sz) in enumerate(signs):
        dN[a, 0] = sx * (1 + sy * eta) * (1 + sz * zeta) / 8
        dN[a, 1] = sy * (1 + sx * xi) * (1 + sz * zeta) / 8
        dN[a, 2] = sz * (1 + sx * xi) * (1 + sy * eta) / 8
    return dN


def _numpy_internal_force(sim):
    """``f = sum_e sum_gp B^T sigma detJ w`` from the stored point stresses, in NumPy."""
    x = sim.position.to_numpy()
    icon = sim.ICON.to_numpy()
    stress = sim.Stress.to_numpy()
    gps = np.asarray(
        sim.element.GPs.to_numpy() if hasattr(sim.element.GPs, "to_numpy") else sim.element.GPs
    )
    force = np.zeros_like(x)
    for e, conn in enumerate(icon):
        xe = x[conn]
        for g, (xi, eta, zeta, w) in enumerate(gps):
            dN = _hex8_dN(xi, eta, zeta)
            J = xe.T @ dN
            grad = dN @ np.linalg.inv(J)
            s = stress[e, g]
            sigma = np.array([[s[0], s[3], s[4]], [s[3], s[1], s[5]], [s[4], s[5], s[2]]])
            force[conn] += grad @ sigma * np.linalg.det(J) * w
    return force


def _evaluate(strategy):
    strategy._update_stress()
    strategy._assemble_internal_forces()


def test_patch_internal_force_equals_a_numpy_assembly(tmp_path):
    manager = _patch(tmp_path)
    strategy = manager.strategy
    sim = strategy._get_sim()
    sim.Displacement.from_numpy(_nonuniform_displacement(sim))
    _evaluate(strategy)
    integrator = _integrator(manager)
    p = integrator.state_trial.to_numpy()[..., 0]
    assert (p > 0).any() and (p == 0).any(), "the patch must mix plastic and elastic points"
    stress = sim.Stress.to_numpy()
    assert np.ptp(stress[..., 0]) > 0.1 * np.abs(stress[..., 0]).max()  # nonuniform
    force = sim.Force.to_numpy()
    reference = _numpy_internal_force(sim)
    error = np.abs(force - reference).max() / np.abs(reference).max()
    print(f"patch force error {error:.3e}, plastic points {int((p > 0).sum())}/{p.size}")
    assert error <= 1e-12
    assert np.abs(force.sum(axis=0)).max() <= 1e-9 * np.abs(force).max()


def test_repeated_force_evaluation_is_identical_and_commits_nothing(tmp_path):
    manager = _patch(tmp_path)
    strategy = manager.strategy
    sim = strategy._get_sim()
    integrator = _integrator(manager)
    committed = [f.to_numpy() for f in integrator.law_committed_fields()]
    sim.Displacement.from_numpy(_nonuniform_displacement(sim))
    _evaluate(strategy)
    first = (
        sim.Force.to_numpy(),
        sim.Stress.to_numpy(),
        integrator.state_trial.to_numpy(),
    )
    for _ in range(3):
        _evaluate(strategy)
    again = (
        sim.Force.to_numpy(),
        sim.Stress.to_numpy(),
        integrator.state_trial.to_numpy(),
    )
    # The force is summed with atomic adds, whose order may change between launches on a
    # GPU: round-off of the largest nodal force. Stress and state are per point: exact.
    force_scale = np.abs(first[0]).max()
    assert np.abs(again[0] - first[0]).max() <= 64 * np.finfo(float).eps * force_scale
    for a, b in zip(first[1:], again[1:], strict=True):
        assert np.array_equal(a, b)
    assert (first[2][..., 0] > 0).any()
    for before, field in zip(committed, integrator.law_committed_fields(), strict=True):
        assert np.array_equal(before, field.to_numpy())


def test_a_failed_point_stops_the_step_before_the_commit_and_is_named(tmp_path):
    manager = _manager(_cube_with_path(tmp_path, legs=(1.0, -1.0)))
    strategy = manager.strategy
    _run_steps(manager, 120)  # plastic, past the first reversal
    integrator = _integrator(manager)
    sim = strategy._get_sim()
    committed = [f.to_numpy() for f in integrator.law_committed_fields()]
    # One node far away: its points see a trial stress the return map cannot resolve.
    u = sim.Displacement.to_numpy()
    u[6] += 1.0e4
    sim.Displacement.from_numpy(u)
    flags = strategy._reset_explicit_local_flags()
    _evaluate(strategy)
    with pytest.raises(RuntimeError) as info:
        strategy._raise_on_local_failure(1.0, flags)
    message = str(info.value)
    print(message)
    assert "law 'Chaboche' failed at element 0 (0-based, mesh file order), point" in message
    assert "status" in message and "nothing committed" in message
    for before, field in zip(committed, integrator.law_committed_fields(), strict=True):
        assert np.array_equal(before, field.to_numpy())


def test_a_failed_element_is_named_by_its_position_in_the_mesh_file(tmp_path):
    # 27 elements listed in a shuffled order: the domain build stores them in another order
    nodes, elements = _grid(3, 3, 3)
    order = np.random.default_rng(1).permutation(len(elements))
    elements = [elements[i] for i in order]
    mesh = _write_mesh(tmp_path / "shuffled.inp", nodes, elements)
    manager = _manager(_raw(tmp_path, mesh))
    strategy = manager.strategy
    strategy.initialize()
    sim = strategy._get_sim()
    assert not np.array_equal(sim.domain_manager.perm2orig, np.arange(len(elements)))

    # the far corner node belongs to one element only
    corner = int(np.argmax(nodes.sum(axis=1)))
    (expected,) = [e for e, conn in enumerate(elements) if corner in conn]
    u = np.zeros_like(nodes)
    u[corner] = 1.0e4
    sim.Displacement.from_numpy(u)
    flags = strategy._reset_explicit_local_flags()
    _evaluate(strategy)
    with pytest.raises(RuntimeError) as info:
        strategy._raise_on_local_failure(1.0, flags)
    message = str(info.value)
    print(message)
    assert f"failed at element {expected} (0-based, mesh file order), point" in message
    failed_elements = np.unique(np.argwhere(_integrator(manager).status_trial.to_numpy())[:, 0])
    assert failed_elements.tolist() == [expected]


def test_a_failed_step_through_the_strategy_raises_and_keeps_the_committed_state(tmp_path):
    # Without cut-back: shorter steps would resolve this path (the retry is tested in
    # test_user_law_restart.py).
    raw = _cube_with_path(tmp_path, legs=(1.0, 1.0e7))
    raw["solver"]["time"]["cutback"] = {"enabled": False}
    manager = _manager(raw)
    strategy = manager.strategy
    strategy.initialize()
    integrator = _integrator(manager)
    committed = None
    with pytest.raises(RuntimeError) as info:
        for step in range(1, 2 * SEGMENT + 1):
            committed = [f.to_numpy() for f in integrator.law_committed_fields()]
            strategy._step_count = step
            result = strategy._step()
            strategy._time = result.time
    message = str(info.value)
    print(message)
    assert "Explicit step at t=" in message
    assert "law 'Chaboche' failed at element 0 (0-based, mesh file order), point" in message
    assert "status 1 (retry)" in message or "status 3 (nonfinite)" in message
    for before, field in zip(committed, integrator.law_committed_fields(), strict=True):
        assert np.array_equal(before, field.to_numpy())


def test_the_start_acceleration_checks_the_law_status(tmp_path):
    nodes, elements = _grid(1, 1, 1)
    mesh = _write_mesh(tmp_path / "cube.inp", nodes, elements)
    manager = _manager(_raw(tmp_path, mesh))
    strategy = manager.strategy
    sim = manager.components.fe_operators["mechanical"].sim
    u = np.zeros((len(nodes), 3))
    u[6] = 1.0e4
    sim.Displacement.from_numpy(u)
    integrator = _integrator(manager)
    committed = [f.to_numpy() for f in integrator.law_committed_fields()]
    with pytest.raises(RuntimeError) as info:
        strategy.initialize()
    message = str(info.value)
    print(message)
    assert "start-acceleration evaluation at t = 0 failed" in message
    assert "law 'Chaboche' failed at element 0 (0-based, mesh file order), point" in message
    for before, field in zip(committed, integrator.law_committed_fields(), strict=True):
        assert np.array_equal(before, field.to_numpy())
    assert np.array_equal(integrator.state_trial.to_numpy(), committed[0])


def _compiled_count(integrator):
    kernels = (type(integrator)._point_kernel, type(integrator)._assembly_kernel)
    return sum(len(kernel._primal.compiled_kernels) for kernel in kernels)


def test_new_parameter_values_reuse_the_compiled_kernels(tmp_path):
    from ticonstit import registry
    from ticonstit.user_law.driver import MaterialPoints

    manager = _manager(_cube_with_path(tmp_path, legs=(1.0,)))
    integrator = _integrator(manager)
    strategy = manager.strategy
    sim = strategy._get_sim()
    strains, _stresses = _run_steps(manager, 40)
    before = _compiled_count(integrator)
    assert before >= 1

    params = deepcopy(LAW["params"])
    params["sigma0"] = 150.0e6
    params["backstress"][0]["C"] = 30.0e9
    spec = registry.get_law("Chaboche")
    resolved = spec.resolve({"E": 180.0e9, "nu": 0.29}, {"rho": RHO}, params, "f64")
    # the new rows act from the committed values of step 40 on
    points = MaterialPoints(resolved)
    points.set_state(
        integrator.stress_committed.to_numpy()[0, :1],
        integrator.state_committed.to_numpy()[0, :1],
    )
    eps_prev = strains[-1, 0, 0]
    integrator.set_rows(resolved)
    worst = 0.0
    for step in range(41, SEGMENT + 1):
        strategy._step_count = step
        result = strategy._step()
        strategy._time = result.time
        eps = sim.Strain.to_numpy()[0, 0]
        ref = points.step((eps - eps_prev)[None, :], DT)
        assert ref.accepted
        eps_prev = eps
        worst = max(worst, np.abs(sim.Stress.to_numpy()[0, 0] - ref.sigma[0]).max())
    assert _compiled_count(integrator) == before
    assert worst <= 1e-9 * np.abs(ref.sigma).max()
    assert integrator.state_committed.to_numpy()[0, 0, 0] > 0
    assert manager.components.materials[0].resolved is resolved

    with pytest.raises(ValueError, match="does not match the bound law"):
        integrator.set_rows(
            spec.resolve(
                {"E": E_YOUNG, "nu": NU},
                {"rho": RHO},
                {**params, "backstress": params["backstress"][:1]},
                "f64",
            )
        )


def test_rows_after_initialization_keep_density_and_wave_speed(tmp_path):
    from ticonstit import registry

    spec = registry.get_law("Chaboche")
    manager = _manager(_cube_with_path(tmp_path, legs=(1.0,)))
    integrator = _integrator(manager)
    strategy = manager.strategy

    def rows(E=E_YOUNG, rho=RHO, sigma0=200.0e6):
        params = deepcopy(LAW["params"])
        params["sigma0"] = sigma0
        return spec.resolve({"E": E, "nu": NU}, {"rho": rho}, params, "f64")

    # before initialization everything may change: the mass and the step follow the rows
    integrator.set_rows(rows(E=1.2 * E_YOUNG, rho=0.5 * RHO))
    strategy.initialize()
    mass = np.asarray(strategy._lumped_mass, float).sum() / 3.0
    assert mass == pytest.approx(0.5 * RHO * H**3, rel=1e-12)
    bound = manager.components.materials[0].wave_speed_bound
    assert bound == pytest.approx(rows(E=1.2 * E_YOUNG, rho=0.5 * RHO).wave_speed_bound)

    with pytest.raises(ValueError, match="density changes from"):
        integrator.set_rows(rows(E=1.2 * E_YOUNG, rho=RHO))
    with pytest.raises(ValueError, match="wave speed rises from"):
        integrator.set_rows(rows(E=1.3 * E_YOUNG, rho=0.5 * RHO))
    with pytest.raises(ValueError, match=r"density changes from .* wave speed rises from"):
        integrator.set_rows(rows(E=1.3 * E_YOUNG, rho=0.4 * RHO))
    # hardening values change freely; a lower wave speed is allowed
    integrator.set_rows(rows(E=1.2 * E_YOUNG, rho=0.5 * RHO, sigma0=150.0e6))
    integrator.set_rows(rows(E=E_YOUNG, rho=0.5 * RHO, sigma0=250.0e6))
    assert integrator.law_row.to_numpy()[0] == 250.0e6


def test_a_mass_recomputation_keeps_the_wave_speed_of_the_step(tmp_path):
    from ticonstit import registry

    spec = registry.get_law("Chaboche")
    manager = _manager(_cube_with_path(tmp_path, legs=(1.0,)))
    integrator = _integrator(manager)
    manager.strategy.initialize()

    def rows(E):
        return spec.resolve({"E": E, "nu": NU}, {"rho": RHO}, deepcopy(LAW["params"]), "f64")

    integrator.set_rows(rows(0.9 * E_YOUNG))
    manager.components.fe_operators["mechanical"].compute_lumped_mass()
    # back to the modulus the step was chosen with: allowed; above it: refused
    integrator.set_rows(rows(E_YOUNG))
    with pytest.raises(ValueError, match="wave speed rises from"):
        integrator.set_rows(rows(1.1 * E_YOUNG))


def test_rows_after_initialization_keep_both_moduli(tmp_path):
    from ticonstit import registry

    spec = registry.get_law("Chaboche")
    manager = _manager(_cube_with_path(tmp_path, legs=(1.0,)))
    integrator = _integrator(manager)
    manager.strategy.initialize()

    def rows(E, nu):
        return spec.resolve({"E": E, "nu": nu}, {"rho": RHO}, deepcopy(LAW["params"]), "f64")

    start = rows(E_YOUNG, NU)
    # A higher Poisson ratio at a lower wave speed: a single element is stable up to
    # sqrt((1 - nu) / (1 + nu)) = 0.62 h / c at 0.45 and 0.73 h / c at 0.3.
    stiffer_bulk = rows(0.35 * E_YOUNG, 0.45)
    assert stiffer_bulk.wave_speed_bound < start.wave_speed_bound
    assert stiffer_bulk.elastic_row[0] > start.elastic_row[0]
    with pytest.raises(ValueError, match="the modulus K rises from"):
        integrator.set_rows(stiffer_bulk)
    stiffer_shear = rows(0.95 * E_YOUNG, 0.2)
    assert stiffer_shear.wave_speed_bound < start.wave_speed_bound
    assert stiffer_shear.elastic_row[1] > start.elastic_row[1]
    with pytest.raises(ValueError, match="the modulus G rises from"):
        integrator.set_rows(stiffer_shear)
    assert integrator.resolved.elastic_row == start.elastic_row
    integrator.set_rows(rows(0.9 * E_YOUNG, NU))


def test_the_stable_step_is_measured_with_the_moduli_of_the_law(tmp_path):
    nodes, elements = _grid(1, 1, 8)
    found = {}
    for name, card in (("law", _law_card()), ("voce", _voce_card())):
        (tmp_path / name).mkdir()
        mesh = _write_mesh(tmp_path / name / "bar.inp", nodes, elements)
        raw = _raw(tmp_path / name, mesh, card=card)
        raw["solver"]["time"].update(dt=1.0e-6, total=1.0e-3)  # the stable step governs
        if name == "voce":
            raw.pop("allow_experimental")
        strategy = _manager(raw).strategy
        strategy.initialize()
        # 0 products would mean the limit of a single element, taken when the moduli are unknown.
        assert strategy._stable_courant_products > 0
        found[name] = strategy._stable_courant, strategy.dt
    r, dt = found["law"]
    print(f"stable Courant number {r:.4f}, step {dt:.4e} s")
    # A free bar one element thick: at least one element's limit, below 0.8 / 0.9.
    assert np.sqrt((1.0 - NU) / (1.0 + NU)) - 1.0 / 512.0 <= r < 0.8 / 0.9
    speed = np.sqrt(E_YOUNG * (1.0 - NU) / ((1.0 + NU) * (1.0 - 2.0 * NU)) / RHO)
    assert dt == pytest.approx(0.9 * r * H / speed, rel=1e-9)
    # The value is rounded down to 1/512, so rounding of the moduli can move it by one unit.
    assert found["voce"][0] == pytest.approx(r, abs=1.01 / 512.0)


def test_a_displacement_prescribed_at_the_start_loads_the_free_nodes(tmp_path):
    n_elements, u0 = 8, 1.0e-6 * H
    nodes, elements = _grid(1, 1, n_elements)
    plane = np.rint(nodes[:, 2] / H).astype(int)
    nsets = [
        ("bottom", np.flatnonzero(plane == 0)),
        ("top", np.flatnonzero(plane == n_elements)),
    ]
    mesh = _write_mesh(tmp_path / "bar.inp", nodes, elements, nsets)
    held = [("all_n", ["x", "y"], 0.0), ("bottom", ["z"], 0.0), ("top", ["z"], u0)]
    dirichlet = [
        {"field": "displacement", "region": region, "components": components, "value": value}
        for region, components, value in held
    ]
    manager = _manager(_raw(tmp_path, mesh, dirichlet=dirichlet))
    strategy = manager.strategy
    integrator = _integrator(manager)
    strategy.initialize()
    sim = strategy._get_sim()

    # Only the top element is strained, uniaxially; the plane below the top face is pulled.
    z = np.rint(sim.position.to_numpy()[:, 2] / H).astype(int)
    modulus = E_YOUNG * (1.0 - NU) / ((1.0 + NU) * (1.0 - 2.0 * NU))
    acceleration = np.zeros((len(nodes), 3))
    acceleration[z == n_elements - 1, 2] = modulus * (u0 / H) * H**2 / (RHO * H**3)
    np.testing.assert_allclose(
        sim.Acceleration.to_numpy(), acceleration, rtol=1e-9, atol=1e-9 * acceleration.max()
    )
    # The start evaluation changes neither the displacement nor the state of the law.
    for field in (sim.Displacement, *integrator.law_committed_fields()):
        np.testing.assert_array_equal(field.to_numpy(), 0.0)

    strategy._step_count = 1
    strategy._step()
    u = sim.Displacement.to_numpy()[:, 2]
    pulled = 0.5 * DT**2 * acceleration.max()
    assert np.all(u[z == n_elements] == u0)
    np.testing.assert_allclose(u[z == n_elements - 1], pulled, rtol=1e-9)
    # The first step commits the whole prescribed displacement as strain of the top element.
    strain = integrator.strain_committed.to_numpy()[..., 2]
    top = np.isclose(strain, (u0 - pulled) / H, rtol=1e-9, atol=0.0).all(axis=1)
    assert top.sum() == 1
    np.testing.assert_allclose(np.ptp(strain[~top], axis=1), 0.0, atol=1e-15)
    assert np.abs(strain[~top]).max() <= pulled / H * (1.0 + 1e-6)


def _bar(tmp_path, velocity):
    nodes, elements = _grid(1, 1, 8)
    mesh = _write_mesh(tmp_path / "bar.inp", nodes, elements)
    # z-velocity v(z) = velocity * (1 - z / L): nonzero momentum, a compressive wave
    L = 8 * H
    initial = [
        {"region": "all", "components": ["z"], "value": velocity, "gradient": [0, 0, -velocity / L]}
    ]
    raw = _raw(tmp_path, mesh, initial_velocity=initial)
    raw["solver"]["time"].update(dt=1.0e-6, total=1.0e-3)  # the stable step governs
    return _manager(raw)


def _energy_and_momentum(strategy, mass):
    """Momentum, and ``1/2 v- . M v+ + U`` with ``v+- = v -+ dt a / 2`` and ``U`` the stored
    elastic energy: the energy the central-difference scheme conserves exactly for a linear
    elastic body."""
    sim = strategy._get_sim()
    v = sim.Velocity.to_numpy().reshape(-1)
    a = sim.Acceleration.to_numpy().reshape(-1)
    half = 0.5 * strategy.dt * a
    kinetic = 0.5 * float(np.sum(mass * (v - half) * (v + half)))
    momentum = (mass * v).reshape(-1, 3).sum(axis=0)
    # stored elastic energy 1/2 sigma : C^-1 : sigma (equal to 1/2 sigma : eps below yield)
    stress = sim.Stress.to_numpy()
    metric = np.array([1, 1, 1, 2, 2, 2], float)
    G = E_YOUNG / (2.0 * (1.0 + NU))
    K = E_YOUNG / (3.0 * (1.0 - 2.0 * NU))
    trace = stress[..., :3].sum(axis=-1)
    dev = stress.copy()
    dev[..., :3] -= trace[..., None] / 3.0
    density = np.sum(dev * dev * metric, axis=-1) / (4.0 * G) + trace**2 / (18.0 * K)
    gps = sim.element.GPs
    weights = np.asarray(gps.to_numpy() if hasattr(gps, "to_numpy") else gps)[:, 3]
    volume = sim.Vol0.to_numpy() * weights[None, :]
    strain_energy = float(np.sum(density * volume))
    return kinetic + strain_energy, momentum


@pytest.mark.parametrize("velocity", [1.0, 60.0], ids=["elastic", "plastic"])
def test_a_free_bar_keeps_its_momentum_and_below_yield_its_energy(tmp_path, velocity):
    manager = _bar(tmp_path, velocity)
    strategy = manager.strategy
    strategy.initialize()
    mass = np.asarray(strategy._lumped_mass, float)
    e0, m0 = _energy_and_momentum(strategy, mass)
    energies = [e0]
    worst_momentum = 0.0
    for step in range(1, 401):
        strategy._step_count = step
        result = strategy._step()
        strategy._time = result.time
        e, m = _energy_and_momentum(strategy, mass)
        energies.append(e)
        worst_momentum = max(worst_momentum, float(np.abs(m - m0).max() / np.abs(m0).max()))
    energies = np.array(energies) / e0
    p = _integrator(manager).state_committed.to_numpy()[..., 0]
    drift = np.abs(energies - 1.0).max()
    rise = np.diff(energies).max()
    print(
        f"v={velocity}: momentum {worst_momentum:.3e}, energy drift {drift:.3e}, "
        f"largest rise {rise:.3e}, end {energies[-1]:.6f}, p {p.max():.3e}"
    )
    assert worst_momentum <= 1e-12
    if velocity == 1.0:
        assert p.max() == 0.0
        assert drift <= 1e-10
    else:
        assert p.max() > 0.0
        # plastic work leaves the mechanical energy and never returns to it
        assert rise <= 1e-10 and energies[-1] < 0.99


def test_the_committed_state_is_written_by_name_and_the_metadata_lists_the_law(tmp_path):
    raw = _cube_with_path(tmp_path, legs=(1.0,))
    raw["solver"]["time"]["total"] = DT * 30
    # every step written, so the last file holds the final committed state
    raw["output"].update({"frequency": 1, "fields": ["stress", "p", "X1", "X2"], "format": "npz"})
    manager = _manager(raw)
    manager.run()
    out = tmp_path / "out"
    metadata = json.loads((out / "run_metadata.json").read_text())
    assert metadata["experimental_options"] == ["materials[0].Law"]
    (law,) = metadata["laws"]
    assert law["name"] == "Chaboche" and law["version"] == "1"
    assert law["contract"] == "UserLaw_v1"
    assert law["params"]["sigma0"] == 200.0e6 and len(law["params"]["backstress"]) == 2
    last = sorted(out.glob("step_*"))[-1]
    p = np.load(last / "p.npy")
    x1 = np.load(last / "X1.npy")
    integrator = _integrator(manager)
    assert p.shape == (1, 8) and x1.shape == (1, 8, 6)
    assert np.array_equal(p, integrator.state_output("p"))
    assert np.array_equal(x1, integrator.state_committed.to_numpy()[..., 1:7])
    assert p.max() > 0


def test_the_metadata_records_the_package_of_an_installed_law(tmp_path, monkeypatch):
    from tifem.Sim_managers import unified_manager

    install_swift(tmp_path / "site", monkeypatch)
    manager = _manager(_cube_with_path(tmp_path, card=_law_card(SWIFT_LAW), legs=(1.0,)))
    path = tmp_path / "out" / "run_metadata.json"
    manager._record_experimental_options()
    metadata = json.loads(path.read_text())
    (law,) = metadata["laws"]
    assert law["name"] == "SwiftJ2" and law["params"]["K"] == 500.0e6
    origin = law["provenance"]
    assert origin["target"] == "numerixweave-target/1" and origin["revision"] == 1
    assert origin["distribution"] == "nw-example-swift"
    assert origin["distribution_version"] == "0.1.0" and origin["item_version"] == "1"
    assert origin["generator"] == "hand-written" and origin["licence"] == "MIT"
    assert {"swift.py", "spec/swift.yaml", "reference/swift.json"} < set(origin["files"])

    path.unlink()
    monkeypatch.setattr(unified_manager, "experimental_options_in_use", lambda config: ())
    manager._record_experimental_options()
    without = json.loads(path.read_text())
    assert without["experimental_options"] == [] and without["laws"] == metadata["laws"]
