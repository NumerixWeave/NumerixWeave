"""A ``type: Law`` card on implicit small-strain HEX8 quasi-statics, through the real manager,
the real quasi-static strategy and the Newton-Krylov solver.

* the assembled tangent times a vector equals central differences of the assembled internal
  force, on distorted elements in a nonproportional plastic state, for every degree of
  freedom; the tangent is not symmetric there;
* one element under cyclic uniaxial stress (symmetry planes, prescribed axial displacement)
  equals the ticonstit material-point driver under uniaxial stress, stress and state; so does
  a complete run with a law from an installed package, whose metadata records the package;
* Newton converges quadratically on a distorted mesh (residual history of every step);
* a Chaboche card with ``C = 0``, and one without backstresses, equals the existing Voce J2 quasi-static route;
* a point that fails inside a step makes the cut-back retry it from the committed state,
  and the run then equals one with the smaller step from the start; with the cut-back off
  the run stops and names element, point and status;
* several Newton iterations per step do not change the history: the committed values after
  a step equal one law update from the committed values before it;
* a nonfinite stress, state, tangent or strain fails the point, NaN and both infinities,
  with fast math on and off;
* a run takes the step count the config check accepted and its last step ends on
  ``total``; ``n_steps`` overrides ``dt``;
* every setting the route refuses is refused by name;
* an explicit run gives the numbers it gave before the implicit route existed and allocates
  no tangent storage.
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
VOCE = {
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


# -- meshes and cards ---------------------------------------------------------------------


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
    """Structured HEX8 grid and its ``(i, j, k)`` node labels; with ``perturb`` every node
    moves by up to ``perturb * h``."""
    rng = np.random.default_rng(seed)
    index, nodes, labels = {}, [], []
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                x = np.array([i, j, k], float) * h
                if perturb:
                    x += rng.uniform(-perturb, perturb, 3) * h
                index[(i, j, k)] = len(nodes)
                nodes.append(tuple(x))
                labels.append((i, j, k))
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    corners += [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    elements = [
        [index[(i + a, j + b, k + c)] for a, b, c in corners]
        for k in range(nz)
        for j in range(ny)
        for i in range(nx)
    ]
    return np.array(nodes), elements, np.array(labels)


def _law_card(law=None):
    return {
        "type": "Law",
        "Physical": {"rho": RHO},
        "Elastic": {"E": E_YOUNG, "nu": NU},
        "Law": deepcopy(law or LAW),
    }


def _fixed(region, comps, value=0.0):
    return {"field": "displacement", "region": region, "components": list(comps), "value": value}


def _table(region, comp, table):
    return {
        "field": "displacement",
        "region": region,
        "components": [comp],
        "value": {"type": "tabular", "table": [[float(t), float(v)] for t, v in table]},
    }


def _raw(
    tmp_path, mesh, dirichlet, *, n_steps, total, dt=None, card=None, mechanical=None, cutback=None
):
    card = deepcopy(card) if card is not None else _law_card()
    solver = {
        "type": "newton_krylov",
        "linear_solver": "gmres",
        "preconditioner": "diagonal",
        "rtol": 1.0e-11,
        "atol": 1.0e-9,
        "nk_krylov_maxiter": 400,
    }
    solver.update(mechanical or {})
    if n_steps is None:
        time = {"total": total, "dt": dt}
    else:
        time = {"total": total, "dt": total / n_steps if dt is None else dt, "n_steps": n_steps}
    if cutback is not None:
        time["cutback"] = cutback
    return {
        "name": "user_law_quasi_static",
        "allow_experimental": True,
        "mesh": {"file": str(mesh), "element_type": "hex8", "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            }
        },
        "materials": [{"id": 0, "regions": [0], **card}],
        "boundary_conditions": {"dirichlet": list(dirichlet), "loads": []},
        "solver": {"time": time, "mechanical": solver},
        "output": {"directory": str(tmp_path / "out"), "frequency": 10_000_000, "fields": []},
        "optimization": {"ti_type": "f64"},
    }


def _manager(raw):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(config=SimConfig(**raw))


def _integrator(manager):
    return manager.components.fe_operators["mechanical"].integrator


def _uniaxial(tmp_path, n, strain_table, n_steps, **kwargs):
    """``n^3`` cube on three symmetry planes; the face ``x = n H`` follows
    ``u_x = strain(t) n H``: homogeneous uniaxial stress along ``x``."""
    nodes, elements, labels = _grid(n, n, n)
    nsets = [
        ("x0", np.flatnonzero(labels[:, 0] == 0)),
        ("y0", np.flatnonzero(labels[:, 1] == 0)),
        ("z0", np.flatnonzero(labels[:, 2] == 0)),
        ("x1", np.flatnonzero(labels[:, 0] == n)),
    ]
    mesh = _write_mesh(tmp_path / "cube.inp", nodes, elements, nsets)
    dirichlet = [_fixed("x0", "x"), _fixed("y0", "y"), _fixed("z0", "z")]
    dirichlet.append(_table("x1", "x", [(t, e * n * H) for t, e in strain_table]))
    total = float(strain_table[-1][0])
    return _raw(tmp_path, mesh, dirichlet, n_steps=n_steps, total=total, **kwargs)


# Top face of the distorted block: tension along z first, then shear along x with the
# tension held: the backstress turns away from the flow direction.
NONPROPORTIONAL = {
    "z": [(0.0, 0.0), (1.0, 3.0e-3), (2.0, 3.0e-3)],
    "x": [(0.0, 0.0), (1.0, 0.0), (2.0, 4.0e-3)],
}


def _distorted_block(tmp_path, n_steps=10, card=None, **kwargs):
    """2 x 2 x 2 distorted elements, bottom fixed, top moved on ``NONPROPORTIONAL`` (strain
    measures times the block height): nonuniform stress, every point plastic."""
    nodes, elements, labels = _grid(2, 2, 2, perturb=0.15, seed=3)
    nsets = [
        ("bottom", np.flatnonzero(labels[:, 2] == 0)),
        ("top", np.flatnonzero(labels[:, 2] == 2)),
    ]
    mesh = _write_mesh(tmp_path / "block.inp", nodes, elements, nsets)
    height = 2 * H
    dirichlet = [_fixed("bottom", "xyz"), _fixed("top", "y")]
    for comp, table in NONPROPORTIONAL.items():
        dirichlet.append(_table("top", comp, [(t, v * height) for t, v in table]))
    return _raw(tmp_path, mesh, dirichlet, n_steps=n_steps, total=2.0, card=card, **kwargs)


def _step(strategy, step):
    strategy._step_count = step
    result = strategy._advance()
    strategy._time = result.time
    return result


def _committed(integrator):
    return [f.to_numpy().copy() for f in integrator.law_committed_fields()]


def _live(strategy, integrator):
    """The fields a step overwrites before it is accepted."""
    sim = strategy._get_sim()
    fields = (sim.Displacement, sim.Stress, sim.Strain, integrator.state_trial)
    return [f.to_numpy().copy() for f in fields]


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


def _gradients(sim):
    """``dN/dx`` (8 x 3) and ``det J * w`` at every element and point, in NumPy."""
    x = sim.position.to_numpy()
    icon = sim.ICON.to_numpy()
    gps = sim.element.GPs
    gps = np.asarray(gps.to_numpy() if hasattr(gps, "to_numpy") else gps)
    grads, weights = [], []
    for conn in icon:
        xe = x[conn]
        g_e, w_e = [], []
        for xi, eta, zeta, w in gps:
            dN = _hex8_dN(xi, eta, zeta)
            J = xe.T @ dN
            g_e.append(dN @ np.linalg.inv(J))
            w_e.append(np.linalg.det(J) * w)
        grads.append(g_e)
        weights.append(w_e)
    return icon, np.array(grads), np.array(weights)


def _numpy_strain(sim, u):
    """Small strain at every point from the nodal displacement, tensorial Voigt."""
    icon, grads, _w = _gradients(sim)
    du = np.einsum("eai,egaj->egij", u[icon], grads)  # du_i / dx_j
    eps = 0.5 * (du + np.swapaxes(du, -1, -2))
    return eps[..., (0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)]


def _numpy_internal_force(sim, absolute=False):
    """``sum_e sum_gp B^T sigma detJ w`` from the point stresses (``absolute``: of the
    absolute element contributions, the scale of the force's round-off)."""
    icon, grads, weights = _gradients(sim)
    stress = sim.Stress.to_numpy()
    force = np.zeros((sim.position.shape[0], 3))
    for e, conn in enumerate(icon):
        fe = np.zeros((8, 3))
        for g in range(grads.shape[1]):
            s = stress[e, g]
            sigma = np.array([[s[0], s[3], s[4]], [s[3], s[1], s[5]], [s[4], s[5], s[2]]])
            fe += grads[e, g] @ sigma * weights[e, g]
        np.add.at(force, conn, np.abs(fe) if absolute else fe)
    return force


def _free_mask(strategy):
    """1 at the free degrees of freedom, 0 at the prescribed ones."""
    import taichi as ti

    sim = strategy._get_sim()
    field = ti.Vector.field(3, ti.f64, shape=sim.position.shape[0])
    field.fill(1.0)
    strategy._get_constraints().project_free(field, field)
    return field.to_numpy()


def _check_equilibrium(strategy, result, mask=None):
    """The step's final residual against its Newton tolerance, as the solver reports it and
    from an independent NumPy assembly of the accepted point stresses (whose own round-off,
    64 eps of the absolute force, is allowed on top)."""
    tol = strategy._newton_reference[1]
    assert result.residual_norm <= tol, (result.residual_norm, tol)
    sim = strategy._get_sim()
    mask = _free_mask(strategy) if mask is None else mask
    residual = float(np.linalg.norm(_numpy_internal_force(sim) * mask))
    slack = (
        64
        * np.finfo(float).eps
        * float(np.linalg.norm(_numpy_internal_force(sim, absolute=True) * mask))
    )
    assert residual <= tol + slack, (residual, tol, slack)
    return residual, tol


# -- a. tangent against differences of the force ------------------------------------------


def _internal_force(integrator, sim, u):
    sim.Displacement.from_numpy(u)
    sim.Force.fill(0.0)
    integrator.Calc_Inner_Force()
    return sim.Force.to_numpy()


def test_a_tangent_times_a_vector_equals_differences_of_the_internal_force(tmp_path):
    import taichi as ti

    manager = _manager(_distorted_block(tmp_path, n_steps=10))
    strategy = manager.strategy
    strategy.initialize()
    integrator = _integrator(manager)
    sim = strategy._get_sim()
    displacements = []
    for step in range(1, 10):  # well into the shear leg
        assert _step(strategy, step).converged
        displacements.append(sim.Displacement.to_numpy().copy())
    committed = _committed(integrator)
    p_committed = committed[0][..., 0]
    # continue the path one more step: a plastic state reached on a nonproportional path
    u = 2.0 * displacements[-1] - displacements[-2]
    _internal_force(integrator, sim, u)
    assert integrator.failure_flag[None] == 0
    p_trial = integrator.state_trial.to_numpy()[..., 0]
    assert (p_trial > p_committed).all(), "every point must load plastically"
    backstress = committed[0][..., 1:7]
    assert np.abs(backstress[..., 3]).max() > 0.1 * np.abs(backstress[..., 2]).max()

    sim.Displacement.from_numpy(u)
    integrator.Calc_Element_Stiffness()
    assert integrator.failure_flag[None] == 0
    n_nodes = u.shape[0]
    x = ti.Vector.field(3, ti.f64, shape=n_nodes)
    Ax = ti.Vector.field(3, ti.f64, shape=n_nodes)

    def apply(v):
        x.from_numpy(v)
        integrator.Mat_Vec_Ku(x, Ax)
        return Ax.to_numpy()

    rng = np.random.default_rng(11)
    vectors = [rng.standard_normal(u.shape) for _ in range(3)]
    vectors.append(np.eye(n_nodes * 3)[7].reshape(u.shape))  # one single dof
    h = 1.0e-9  # [m]: a strain change of about 1e-6
    worst = 0.0
    for v in vectors:
        v = v / np.abs(v).max()
        Kv = apply(v)
        f = {s: _internal_force(integrator, sim, u + s * h * v) for s in (-2, -1, 1, 2)}
        fd = (-f[2] + 8.0 * f[1] - 8.0 * f[-1] + f[-2]) / (12.0 * h)
        worst = max(worst, np.abs(Kv - fd).max() / np.abs(fd).max())
    # the differences crossed no elastic-plastic switch
    assert (integrator.state_trial.to_numpy()[..., 0] > p_committed).all()
    print(f"K v against central differences: {worst:.3e}")
    assert worst <= 1.0e-9

    # every entry read, both triangles: the tangent is not symmetric in this state
    a, b = vectors[0], vectors[1]
    lhs, rhs = float(np.sum(b * apply(a))), float(np.sum(a * apply(b)))
    asym = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
    print(f"b.K a vs a.K b: {asym:.3e}")
    assert asym > 1.0e-6
    # the stored element matrices are what the matvec reads
    K = sim.Ktangent.to_numpy()
    assert np.abs(K - np.transpose(K, (0, 2, 1))).max() > 1.0e-6 * np.abs(K).max()
    diag = sim.GlobalDiag.to_numpy()
    icon = sim.ICON.to_numpy()
    expected = np.zeros_like(diag)
    for e, conn in enumerate(icon):
        for v_local, node in enumerate(conn):
            for c in range(3):
                expected[node, c] += K[e, 3 * v_local + c, 3 * v_local + c]
    assert np.abs(diag - expected).max() <= 1.0e-12 * np.abs(expected).max()


# -- b. one element against the material-point driver --------------------------------------

CYCLE = [(0.0, 0.0), (1.0, 4.0e-3), (2.0, -4.0e-3), (3.0, 4.0e-3)]


@pytest.mark.parametrize("preconditioner", ["diagonal", "none"])
def test_cyclic_uniaxial_stress_equals_the_material_point_driver(tmp_path, preconditioner):
    from ticonstit.user_law.driver import piecewise_linear, run_uniaxial_stress

    per_leg = 10
    n_steps = per_leg * (len(CYCLE) - 1)
    mechanical = {"preconditioner": preconditioner}
    manager = _manager(_uniaxial(tmp_path, 1, CYCLE, n_steps, mechanical=mechanical))
    strategy = manager.strategy
    strategy.initialize()
    integrator = _integrator(manager)
    mask = _free_mask(strategy)
    stresses, states = [], []
    for step in range(1, n_steps + 1):
        result = _step(strategy, step)
        assert result.converged
        _check_equilibrium(strategy, result, mask)
        stresses.append(integrator.stress_committed.to_numpy().copy())
        states.append(integrator.state_committed.to_numpy().copy())
    stresses, states = np.array(stresses), np.array(states)

    axial = piecewise_linear([e for _t, e in CYCLE], per_leg)
    reference = run_uniaxial_stress(integrator.resolved, np.diff(axial))
    sig_ref = np.asarray(reference.stress)[1:]
    state_ref = np.asarray(reference.state)[1:]
    scale = np.abs(sig_ref).max()
    stress_error = np.abs(stresses - sig_ref[:, None, None, :]).max() / scale
    p_error = np.abs(states[..., 0] - state_ref[:, None, None, 0]).max() / state_ref[-1, 0]
    back_error = np.abs(states[..., 1:] - state_ref[:, None, None, 1:]).max() / scale
    print(f"stress {stress_error:.3e} p {p_error:.3e} backstress {back_error:.3e}")
    assert stress_error <= 1.0e-9 and p_error <= 1.0e-9 and back_error <= 1.0e-9
    # yielding on every leg, the stress changes sign at each reversal
    p_path = state_ref[:, 0]
    for leg in range(len(CYCLE) - 1):
        assert p_path[(leg + 1) * per_leg - 1] > p_path[leg * per_leg] + 1.0e-4
    assert sig_ref[per_leg - 1, 0] > 0 > sig_ref[2 * per_leg - 1, 0]


def test_a_run_with_an_installed_law_equals_the_driver_and_records_it(tmp_path, monkeypatch):
    from ticonstit.user_law.driver import piecewise_linear, run_uniaxial_stress

    install_swift(tmp_path / "site", monkeypatch)
    per_leg = 10
    n_steps = per_leg * (len(CYCLE) - 1)
    manager = _manager(_uniaxial(tmp_path, 1, CYCLE, n_steps, card=_law_card(SWIFT_LAW)))
    manager.run()
    integrator = _integrator(manager)
    axial = piecewise_linear([e for _t, e in CYCLE], per_leg)
    reference = run_uniaxial_stress(integrator.resolved, np.diff(axial))
    sig_ref, state_ref = reference.stress[-1], reference.state[-1]
    scale = np.abs(reference.stress).max()
    stress = integrator.stress_committed.to_numpy()
    state = integrator.state_committed.to_numpy()
    assert state_ref[0] > 1.0e-2
    assert np.abs(stress - sig_ref).max() <= 1.0e-9 * scale
    assert np.abs(state[..., 0] - state_ref[0]).max() <= 1.0e-9 * state_ref[0]
    assert np.abs(state[..., 1:] - state_ref[1:]).max() <= 1.0e-9 * scale

    metadata = json.loads((tmp_path / "out" / "run_metadata.json").read_text())
    (law,) = metadata["laws"]
    assert law["name"] == "SwiftJ2"
    assert law["provenance"]["distribution"] == "nw-example-swift"


# -- c. quadratic convergence ----------------------------------------------------------------


def _newton_histories(manager, n_steps):
    """Per step: Newton iterations, residual norms ``||R0||, ||R1||, ...`` and the
    round-off scale of the residual (64 eps of the absolute internal force, free dofs)."""
    strategy = manager.strategy
    strategy.initialize()
    strategy._solver_diag_enabled = True
    mask = _free_mask(strategy)
    histories = []
    for step in range(1, n_steps + 1):
        result = _step(strategy, step)
        assert result.converged, step
        _check_equilibrium(strategy, result, mask)
        rows = strategy._last_newton_diagnostics.get("rows", [])
        norms = [rows[0]["nk_initial_norm"]] + [row["nk_norm"] for row in rows] if rows else []
        absolute = _numpy_internal_force(strategy._get_sim(), absolute=True) * mask
        floor = 64 * np.finfo(float).eps * float(np.linalg.norm(absolute))
        histories.append((int(result.iterations), norms, floor))
    return histories


def _orders(norms):
    """Convergence orders ``log(r_k+1 / r_k) / log(r_k / r_k-1)``."""
    r = np.asarray(norms, float)
    return np.log(r[2:] / r[1:-1]) / np.log(r[1:-1] / r[:-2])


def test_newton_converges_quadratically_on_a_distorted_mesh(tmp_path):
    # four large steps: each takes several iterations, so its last iterates above the
    # round-off floor are in the asymptotic range
    n_steps = 4
    raw = _distorted_block(
        tmp_path,
        n_steps=n_steps,
        mechanical={
            "load_predictor": "none",
            "line_search": "none",
            "nk_eta_choice": "constant",
            "nk_eta_constant": 1.0e-13,
            "rtol": 1.0e-13,
            "atol": 1.0e-10,
        },
    )
    manager = _manager(raw)
    histories = _newton_histories(manager, n_steps)
    integrator = _integrator(manager)
    assert (integrator.state_committed.to_numpy()[..., 0] > 0).all()
    last = []  # order of the last useful pair of each step
    for step, (iterations, norms, floor) in enumerate(histories, start=1):
        print(
            f"step {step}: {iterations} iterations, floor {floor:.1e}, ||R|| "
            + " ".join(f"{r:.2e}" for r in norms)
        )
        assert iterations <= 6
        # the iterates above the round-off floor; the last of them closes the last useful
        # pair. A tangent that is not the derivative gives orders near 1.
        above = [r for r in norms if r > floor]
        assert len(above) >= 3, step
        orders = _orders(above)
        print("  orders " + " ".join(f"{o:.2f}" for o in orders))
        last.append(orders[-1])
    print("last useful orders " + " ".join(f"{o:.2f}" for o in last))
    assert min(last) >= 1.8


# -- d. zero backstress against the Voce J2 route -------------------------------------------


def test_zero_backstress_card_equals_the_voce_j2_quasi_static_route(tmp_path):
    """One backstress with ``C = 0``, and an empty list (the state is then ``p`` alone)."""
    zero, empty = deepcopy(LAW), deepcopy(LAW)
    zero["params"]["backstress"] = [{"C": 0.0, "gamma": 0.0}]
    empty["params"]["backstress"] = []
    n_steps = 8
    results = {}
    for name, card in (("zero", _law_card(zero)), ("empty", _law_card(empty)), ("voce", VOCE)):
        (tmp_path / name).mkdir()
        raw = _distorted_block(tmp_path / name, n_steps=n_steps, card=card)
        if name == "voce":
            raw.pop("allow_experimental")
        manager = _manager(raw)
        strategy = manager.strategy
        strategy.initialize()
        sim = strategy._get_sim()
        u, s = [], []
        for step in range(1, n_steps + 1):
            assert _step(strategy, step).converged
            u.append(sim.Displacement.to_numpy().copy())
            s.append(sim.Stress.to_numpy().copy())
        results[name] = (np.array(u), np.array(s))
        if name == "voce":
            assert type(_integrator(manager)).__name__ != "UserLawIntegrator"
        else:
            state = _integrator(manager).state_committed.to_numpy()
            assert (state[..., 0] > 0).all()
            assert state.shape[-1] == {"zero": 7, "empty": 1}[name]
    u_scale = np.abs(results["voce"][0]).max()
    s_scale = np.abs(results["voce"][1]).max()
    for name in ("zero", "empty"):
        u_error = np.abs(results[name][0] - results["voce"][0]).max() / u_scale
        s_error = np.abs(results[name][1] - results["voce"][1]).max() / s_scale
        print(f"{name} vs Voce J2 route: displacement {u_error:.3e}, stress {s_error:.3e}")
        assert u_error <= 1.0e-8 and s_error <= 1.0e-8, name


# -- e. a failing point inside a step -------------------------------------------------------

# Axial strain steps of 4.9e-4 to t = 3, then of 1.0e-4: the first full step to yield (the
# third) ends at 1.47e-3 with a plastic increment of about 3.6e-4; with half the step no
# increment goes above about 2e-4, also at the Newton iterates.
CAP_STRAIN = [(0.0, 0.0), (3.0, 1.47e-3), (8.0, 1.97e-3)]
DP_CAP = 2.8e-4


def _capped(manager, dp_max):
    """Replace the bound law by one that reports retry when a step's plastic increment
    exceeds ``dp_max`` (before any kernel compiles)."""
    import taichi as ti

    from ticonstit.user_law import STATUS_CONVERGED, STATUS_RETRY

    @ti.data_oriented
    class CappedLaw:
        def __init__(self, inner):
            self.inner = inner
            self.resolved = inner.resolved

        @ti.func
        def _cap(self, inp, state_n, result, state):
            if result.status == STATUS_CONVERGED and result.delta_p > ti.f64(dp_max):
                result.status = STATUS_RETRY
                result.sigma = inp.sigma_n
                result.delta_p = ti.f64(0.0)
                result.d_eps_p = ti.Vector.zero(ti.f64, 6)
                result.plastic_work = ti.f64(0.0)
                state = state_n
            return result, state

        @ti.func
        def update(self, inp, state_n, elastic_row, law_row):
            result, state = self.inner.update(inp, state_n, elastic_row, law_row)
            return self._cap(inp, state_n, result, state)

        @ti.func
        def update_with_tangent(self, inp, state_n, elastic_row, law_row):
            result, state, C_alg = self.inner.update_with_tangent(
                inp, state_n, elastic_row, law_row
            )
            result, state = self._cap(inp, state_n, result, state)
            return result, state, C_alg

    integrator = _integrator(manager)
    integrator.law = CappedLaw(integrator.law)
    return integrator


def _run_to_end(manager, n_steps, on_attempt=None):
    strategy = manager.strategy
    strategy.initialize()
    if on_attempt is not None:
        original = strategy._step

        def watched():
            return on_attempt(original)

        strategy._step = watched
    for step in range(1, n_steps + 1):
        assert _step(strategy, step).converged
    integrator = _integrator(manager)
    sim = strategy._get_sim()
    return _committed(integrator), sim.Displacement.to_numpy().copy()


def test_a_failing_point_is_cut_back_from_the_committed_state(tmp_path):
    cutback = {"enabled": True, "factor": 0.5, "max_cuts": 4, "grow_after": 1000}
    (tmp_path / "cut").mkdir()
    manager = _manager(_uniaxial(tmp_path / "cut", 2, CAP_STRAIN, 8, cutback=cutback))
    integrator = _capped(manager, DP_CAP)
    attempts = []

    def on_attempt(original):
        before = _committed(integrator)
        failed = False
        try:
            result = original()
            failed = result.solver_failed
            return result
        except Exception:
            failed = True
            raise
        finally:
            after = _committed(integrator)
            attempts.append((failed, all(np.array_equal(a, b) for a, b in zip(before, after))))

    cut, u_cut = _run_to_end(manager, 8, on_attempt)
    failures = [same for failed, same in attempts if failed]
    print(f"{len(attempts)} attempts, {len(failures)} failed")
    assert len(failures) == 1, attempts
    assert failures[0], "a failed attempt changed the committed values"
    assert manager.strategy._cutback_dt == pytest.approx(0.5)
    assert cut[0][..., 0].min() > 5.0e-4  # plastic to the end

    # the same law, half the step from the start: no failure, the same answer
    (tmp_path / "half").mkdir()
    reference = _manager(
        _uniaxial(tmp_path / "half", 2, CAP_STRAIN, 16, cutback={"enabled": False})
    )
    _capped(reference, DP_CAP)
    ref, u_ref = _run_to_end(reference, 16)
    for name, a, b in zip(("state", "stress", "strain"), cut, ref, strict=True):
        error = np.abs(a - b).max() / np.abs(b).max()
        print(f"{name}: cut-back run vs half steps {error:.3e}")
        assert error <= 1.0e-10
    assert np.abs(u_cut - u_ref).max() <= 1.0e-10 * np.abs(u_ref).max()


def test_a_failing_point_without_cut_back_stops_the_run_and_is_named(tmp_path):
    manager = _manager(_uniaxial(tmp_path, 2, CAP_STRAIN, 8, cutback={"enabled": False}))
    integrator = _capped(manager, DP_CAP)
    strategy = manager.strategy
    strategy.initialize()
    committed = live = None
    with pytest.raises(RuntimeError) as info:
        for step in range(1, 9):
            committed = _committed(integrator)
            live = _live(strategy, integrator)
            _step(strategy, step)
    message = str(info.value)
    print(message)
    for before, after in zip(live, _live(strategy, integrator), strict=True):
        assert np.array_equal(before, after)
    assert "Implicit step failed at step 3" in message
    assert "law 'Chaboche' failed at element " in message
    assert "(0-based, mesh file order), point " in message
    assert "status 1 (retry)" in message
    assert "solver.time.cutback.enabled" in message
    for before, after in zip(committed, _committed(integrator), strict=True):
        assert np.array_equal(before, after)


# -- failures of one evaluation: tangent only, load predictor, stagnation, nonfinite ------

OFF, RETRY_TANGENT, RETRY_BOTH, NAN_STRESS, NAN_STATE, NAN_TANGENT = range(6)


def _switched(manager):
    """Replace the bound law by one whose ``mode`` field makes it fail on demand (before any
    kernel compiles): retry in the tangent evaluation only or in both, or status 0 with the
    value of the ``bad`` field (NaN unless set) in the stress, state or tangent. ``OFF``
    returns the law's own results. Returns the integrator, ``mode`` and ``bad``."""
    import taichi as ti

    from ticonstit.user_law import STATUS_CONVERGED, STATUS_RETRY

    mode = ti.field(ti.i32, shape=())
    bad = ti.field(ti.f64, shape=())
    bad[None] = float("nan")

    @ti.data_oriented
    class SwitchedLaw:
        def __init__(self, inner):
            self.inner = inner
            self.resolved = inner.resolved

        @ti.func
        def _apply(self, inp, state_n, result, state, retry):
            m = mode[None]
            if result.status == STATUS_CONVERGED:
                if retry:
                    result.status = STATUS_RETRY
                    result.sigma = inp.sigma_n
                    state = state_n
                elif m == NAN_STRESS:
                    result.sigma[0] = bad[None]
                elif m == NAN_STATE:
                    state[0] = bad[None]
            return result, state

        @ti.func
        def update(self, inp, state_n, elastic_row, law_row):
            result, state = self.inner.update(inp, state_n, elastic_row, law_row)
            retry = mode[None] == RETRY_BOTH
            return self._apply(inp, state_n, result, state, retry)

        @ti.func
        def update_with_tangent(self, inp, state_n, elastic_row, law_row):
            result, state, C_alg = self.inner.update_with_tangent(
                inp, state_n, elastic_row, law_row
            )
            retry = mode[None] == RETRY_BOTH
            if mode[None] == RETRY_TANGENT:
                retry = True
            result, state = self._apply(inp, state_n, result, state, retry)
            if mode[None] == NAN_TANGENT and result.status == STATUS_CONVERGED:
                C_alg[0, 0] = bad[None]
            return result, state, C_alg

    integrator = _integrator(manager)
    integrator.law = SwitchedLaw(integrator.law)
    return integrator, mode, bad


@pytest.mark.parametrize(
    ("case", "where", "status"),
    [
        (NAN_STRESS, "force", "status 3 (nonfinite)"),
        (NAN_STATE, "force", "status 3 (nonfinite)"),
        (NAN_TANGENT, "tangent", "status 3 (nonfinite)"),
        ("nan_strain", "force", "status 3 (nonfinite)"),
        (RETRY_TANGENT, "tangent", "status 1 (retry)"),
    ],
    ids=["nan-stress", "nan-state", "nan-tangent", "nan-strain", "retry-tangent"],
)
def test_each_evaluation_flags_a_failed_or_nonfinite_point(tmp_path, case, where, status):
    manager = _manager(_uniaxial(tmp_path, 1, CYCLE, 30))
    integrator, mode, _ = _switched(manager)
    strategy = manager.strategy
    strategy.initialize()
    sim = strategy._get_sim()
    for step in (1, 2, 3):
        assert _step(strategy, step).converged
    u = sim.Displacement.to_numpy()
    u = u * 1.1
    if case == "nan_strain":
        u[6, 0] = float("nan")
    else:
        mode[None] = case
    committed = _committed(integrator)

    integrator.failure_flag[None] = 0
    _internal_force(integrator, sim, u)
    force_flag = int(integrator.failure_flag[None])
    force_status = integrator.status_trial.to_numpy()
    integrator.failure_flag[None] = 0
    sim.Displacement.from_numpy(u)
    integrator.Calc_Element_Stiffness()
    tangent_flag = int(integrator.failure_flag[None])
    tangent_status = integrator.tangent_status.to_numpy()
    message = integrator.law_failure_report()
    print(message)
    code = int(status.split()[1])
    assert tangent_flag == 1 and (tangent_status == code).any()
    if where == "force":
        assert force_flag == 1 and (force_status == code).any()
        assert "law 'Chaboche' failed at element 0 (0-based, mesh file order), point" in message
    else:
        # the force evaluation succeeds; its status does not hide the tangent's failure
        assert force_flag == 0 and (force_status == 0).all()
        assert "failed in the tangent evaluation at element 0 (0-based, mesh file order)" in (
            message
        )
    assert status in message
    for before, after in zip(committed, _committed(integrator), strict=True):
        assert np.array_equal(before, after)


@pytest.mark.parametrize("fast_math", [True, False], ids=["fast-math", "no-fast-math"])
def test_nan_and_both_infinities_fail_a_point_with_fast_math_on_and_off(tmp_path, fast_math):
    """The finite test reads the exponent bits, so fast math cannot fold it away: NaN, +inf
    and -inf in the stress, the state, the tangent or the strain each fail the point."""
    import gc

    import taichi as ti

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, fast_math=fast_math)
    manager = _manager(_uniaxial(tmp_path, 1, CYCLE, 30))
    integrator, mode, bad = _switched(manager)
    strategy = manager.strategy
    strategy.initialize()
    sim = strategy._get_sim()
    assert _step(strategy, 1).converged
    start = sim.Displacement.to_numpy() * 1.1

    def evaluate(u):
        integrator.failure_flag[None] = 0
        _internal_force(integrator, sim, u)
        force = (int(integrator.failure_flag[None]), integrator.status_trial.to_numpy())
        integrator.failure_flag[None] = 0
        sim.Displacement.from_numpy(u)
        integrator.Calc_Element_Stiffness()
        tangent = (int(integrator.failure_flag[None]), integrator.tangent_status.to_numpy())
        return force, tangent

    mode[None] = OFF
    (force_flag, force_status), (tangent_flag, tangent_status) = evaluate(start)
    assert force_flag == 0 and tangent_flag == 0
    assert (force_status == 0).all() and (tangent_status == 0).all()
    for value in (float("nan"), float("inf"), -float("inf")):
        bad[None] = value
        for case in (NAN_STRESS, NAN_STATE, NAN_TANGENT, "strain"):
            u = start.copy()
            if case == "strain":
                mode[None] = OFF
                u[6, 0] = value
            else:
                mode[None] = case
            (force_flag, force_status), (tangent_flag, tangent_status) = evaluate(u)
            label = f"{value!r} in {case}"
            assert tangent_flag == 1 and (tangent_status == 3).any(), label
            if case == NAN_TANGENT:
                assert force_flag == 0 and (force_status == 0).all(), label
            else:
                assert force_flag == 1 and (force_status == 3).any(), label


@pytest.mark.parametrize(
    ("case", "named"),
    [
        (RETRY_TANGENT, "failed in the tangent evaluation at element 0"),
        (NAN_TANGENT, "failed in the tangent evaluation at element 0"),
        (NAN_STATE, "failed at element 0"),
    ],
    ids=["retry-tangent", "nan-tangent", "nan-state"],
)
def test_a_step_failing_in_one_evaluation_stops_without_cut_back(tmp_path, case, named):
    manager = _manager(_uniaxial(tmp_path, 2, CAP_STRAIN, 8, cutback={"enabled": False}))
    integrator, mode, _ = _switched(manager)
    strategy = manager.strategy
    strategy.initialize()
    for step in (1, 2):
        assert _step(strategy, step).converged
    committed = _committed(integrator)
    live = _live(strategy, integrator)
    mode[None] = case
    with pytest.raises(RuntimeError) as info:
        _step(strategy, 3)
    message = str(info.value)
    print(message)
    assert "Implicit step failed at step 3" in message
    assert named in message and "(0-based, mesh file order), point 0" in message
    for before, after in zip(
        committed + live, _committed(integrator) + _live(strategy, integrator), strict=True
    ):
        assert np.array_equal(before, after)


def _cut_back_once(tmp_path, install):
    """Run the CAP_STRAIN path with a one-time failure of step 3 (``install`` arranges it)
    under the cut-back, and the same path with half the step from the start. Returns the
    attempts (failed, committed values unchanged) and both final states."""
    cutback = {"enabled": True, "factor": 0.5, "max_cuts": 4, "grow_after": 1000}
    (tmp_path / "cut").mkdir()
    manager = _manager(_uniaxial(tmp_path / "cut", 2, CAP_STRAIN, 8, cutback=cutback))
    integrator, mode, _ = _switched(manager)
    strategy = manager.strategy
    strategy.initialize()
    install(strategy, mode)
    attempts = []
    original = strategy._step

    def watched():
        before = _committed(integrator)
        failed = True
        try:
            result = original()
            failed = result.solver_failed
            return result
        finally:
            same = all(
                np.array_equal(a, b) for a, b in zip(before, _committed(integrator), strict=True)
            )
            attempts.append((failed, same))

    strategy._step = watched
    mask = _free_mask(strategy)
    for step in range(1, 9):
        result = _step(strategy, step)
        assert result.converged
        _check_equilibrium(strategy, result, mask)
    cut = [*_committed(integrator), strategy._get_sim().Displacement.to_numpy().copy()]

    (tmp_path / "half").mkdir()
    reference = _manager(
        _uniaxial(tmp_path / "half", 2, CAP_STRAIN, 16, cutback={"enabled": False})
    )
    ref, u_ref = _run_to_end(reference, 16)
    return attempts, cut, [*ref, u_ref], strategy


def _assert_same_as_half_steps(attempts, cut, ref):
    failures = [same for failed, same in attempts if failed]
    print(f"{len(attempts)} attempts, {len(failures)} failed")
    assert len(failures) == 1, attempts
    assert failures[0], "a failed attempt changed the committed values"
    for name, a, b in zip(("state", "stress", "strain", "displacement"), cut, ref, strict=True):
        error = np.abs(a - b).max() / np.abs(b).max()
        print(f"{name}: cut-back run vs half steps {error:.3e}")
        assert error <= 1.0e-10


def test_a_failure_in_the_load_predictor_is_cut_back(tmp_path):
    calls = []

    def install(strategy, mode):
        original = strategy._predict_load_step

        def predict():
            if strategy._step_count == 3 and not calls:  # the first attempt of step 3
                calls.append(strategy._time)
                mode[None] = RETRY_BOTH
                try:
                    return original()
                finally:
                    mode[None] = OFF
            return original()

        strategy._predict_load_step = predict

    attempts, cut, ref, strategy = _cut_back_once(tmp_path, install)
    assert calls == [2.0]
    assert strategy._cutback_dt == pytest.approx(0.5)
    _assert_same_as_half_steps(attempts, cut, ref)


def _stagnate_step_3(strategy, mode):
    original = strategy._newton_solve
    done = []

    def solve(r_ref=None):
        converged, iterations, norm = original(r_ref=r_ref)
        if strategy._step_count == 3 and not done:  # the first attempt of step 3
            done.append(norm)
            strategy._last_newton_diagnostics["status"] = "stagnated"
            return False, iterations, norm
        return converged, iterations, norm

    strategy._newton_solve = solve


def test_a_stagnated_solve_is_cut_back(tmp_path):
    attempts, cut, ref, strategy = _cut_back_once(tmp_path, _stagnate_step_3)
    assert strategy._cutback_dt == pytest.approx(0.5)
    _assert_same_as_half_steps(attempts, cut, ref)


def test_a_stagnated_solve_without_cut_back_restores_the_step_start_and_stops(tmp_path):
    manager = _manager(_uniaxial(tmp_path, 2, CAP_STRAIN, 8, cutback={"enabled": False}))
    integrator = _integrator(manager)
    strategy = manager.strategy
    strategy.initialize()
    _stagnate_step_3(strategy, None)
    for step in (1, 2):
        assert _step(strategy, step).converged
    committed = _committed(integrator)
    live = _live(strategy, integrator)
    with pytest.raises(RuntimeError) as info:
        _step(strategy, 3)
    message = str(info.value)
    print(message)
    assert "Implicit step failed at step 3 (t=3, dt=1)" in message
    assert "Newton status 'stagnated'" in message
    assert "solver.time.cutback.enabled" in message
    # the solve itself converged here: the restore is what puts the step start back
    for before, after in zip(
        committed + live, _committed(integrator) + _live(strategy, integrator), strict=True
    ):
        assert np.array_equal(before, after)


# -- g. the history follows the committed values only ---------------------------------------


def test_several_newton_iterations_leave_one_update_from_the_committed_values(tmp_path):
    from ticonstit.user_law.driver import MaterialPoints

    n_steps = 6
    manager = _manager(_distorted_block(tmp_path, n_steps=n_steps))
    strategy = manager.strategy
    strategy.initialize()
    integrator = _integrator(manager)
    sim = strategy._get_sim()
    mask = _free_mask(strategy)
    shape = integrator.state_committed.shape
    n = shape[0] * shape[1]
    points = MaterialPoints([integrator.resolved] * n)
    worst, strain_worst, iterations = 0.0, 0.0, []
    eps_old = _numpy_strain(sim, sim.Displacement.to_numpy())
    for step in range(1, n_steps + 1):
        state, stress, _strain = _committed(integrator)
        result = _step(strategy, step)
        assert result.converged
        _check_equilibrium(strategy, result, mask)
        iterations.append(int(result.iterations))
        new_state, new_stress, new_strain = _committed(integrator)
        # the strain increment from the displacements, not from the integrator
        eps_new = _numpy_strain(sim, sim.Displacement.to_numpy())
        strain_worst = max(strain_worst, np.abs(new_strain - eps_new).max() / np.abs(eps_new).max())
        points.set_state(stress.reshape(n, 6), state.reshape(n, -1))
        ref = points.evaluate((eps_new - eps_old).reshape(n, 6), dt=1.0)
        eps_old = eps_new
        assert ref.accepted
        scale = np.abs(ref.sigma).max()
        worst = max(
            worst,
            np.abs(new_stress.reshape(n, 6) - ref.sigma).max() / scale,
            np.abs(new_state.reshape(n, -1)[:, 1:] - ref.state[:, 1:]).max() / scale,
            np.abs(new_state.reshape(n, -1)[:, 0] - ref.state[:, 0]).max()
            / max(ref.state[:, 0].max(), 1.0e-30),
        )
    print(
        f"Newton iterations per step {iterations}; committed strain vs NumPy strain "
        f"{strain_worst:.3e}; one update from committed: {worst:.3e}"
    )
    assert max(iterations) >= 2
    assert (integrator.state_committed.to_numpy()[..., 0] > 0).all()
    assert strain_worst <= 1.0e-12
    assert worst <= 1.0e-10


# -- the step grid of a run ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("total", "dt", "n_steps", "count", "cutback"),
    [
        (0.3, 0.1, None, 3, None),
        (0.3, 0.1, None, 3, {"enabled": False}),
        (0.7, 0.1, None, 7, None),
        (1.0, 1.0 / 93.0, None, 93, None),
        (1.0, 0.1, 5, 5, None),
        (1.0, 0.1, 5, 5, {"enabled": False}),
    ],
    ids=[
        "0.3/0.1",
        "0.3/0.1-no-cutback",
        "0.7/0.1",
        "1/93",
        "n_steps-5-dt-0.1",
        "n_steps-no-cutback",
    ],
)
def test_a_run_takes_the_accepted_step_count_and_ends_on_total(
    tmp_path, total, dt, n_steps, count, cutback
):
    """``manager.run()`` executes the count the config check accepted, with the step
    ``total / count``, and its last step ends on ``total`` exactly: the prescribed end
    displacement is reached and every point carries the end strain."""
    end_strain = 2.0e-3  # plastic: the yield strain is 1e-3
    raw = _uniaxial(tmp_path, 1, [(0.0, 0.0), (total, end_strain)], n_steps, dt=dt, cutback=cutback)
    manager = _manager(raw)
    strategy = manager.strategy
    steps = []
    advance = strategy._advance

    def counted():
        result = advance()
        steps.append((result.time, result.dt, result.converged))
        return result

    strategy._advance = counted
    manager.run()
    times = np.array([t for t, _, _ in steps])
    print(len(steps), times[-3:].tolist(), strategy._time)
    assert len(steps) == count
    assert all(converged for _, _, converged in steps)
    assert strategy.dt == total / count
    assert all(step_dt == total / count for _, step_dt, _ in steps)
    assert np.array_equal(times, total * np.arange(1, count + 1) / count)
    assert times[-1] == total and strategy._time == total
    u = strategy._get_sim().Displacement.to_numpy()
    assert u[:, 0].max() == end_strain * H
    strain = _integrator(manager).strain_committed.to_numpy()
    np.testing.assert_allclose(strain[..., 0], end_strain, rtol=1.0e-12, atol=0.0)


# -- output -----------------------------------------------------------------------------------


def test_the_committed_state_is_written_by_name(tmp_path):
    raw = _uniaxial(tmp_path, 1, CYCLE[:2], 4)
    raw["output"].update({"frequency": 1, "fields": ["stress", "p", "X1", "X2"], "format": "npz"})
    manager = _manager(raw)
    manager.run()
    out = tmp_path / "out"
    last = sorted(out.glob("step_*"))[-1]
    integrator = _integrator(manager)
    p = np.load(last / "p.npy")
    x2 = np.load(last / "X2.npy")
    assert p.shape == (1, 8) and x2.shape == (1, 8, 6)
    assert np.array_equal(p, integrator.state_output("p"))
    assert np.array_equal(x2, integrator.state_committed.to_numpy()[..., 7:13])
    assert p.max() > 0


# -- f. refusals ------------------------------------------------------------------------------


def _config_raw(tmp_path):
    mesh = tmp_path / "one.inp"
    mesh.write_text("")
    return _raw(tmp_path, mesh, [], n_steps=10, total=1.0)


def _refused(raw) -> str:
    from pydantic import ValidationError

    from tifem.Sim_managers.config.schema import SimConfig

    with pytest.raises(ValidationError) as info:
        SimConfig(**raw)
    return str(info.value)


def test_the_reference_quasi_static_card_validates(tmp_path):
    from tifem.Sim_managers.config.schema import SimConfig

    SimConfig(**_config_raw(tmp_path))


@pytest.mark.parametrize(
    ("path", "value", "named"),
    [
        (
            "solver.mechanical.linear_solver",
            "cg",
            "linear_solver must be 'gmres' with a Law card on quasi_static (got 'cg'; cg and "
            "minres assume a symmetric tangent",
        ),
        ("solver.mechanical.linear_solver", "minres", "(got 'minres'; cg and minres assume"),
        ("solver.mechanical.linear_solver", "bicgstab", "(got 'bicgstab'; it is the solver"),
        ("solver.mechanical.linear_solver", "fgmres", "(got 'fgmres'; it is the solver"),
        ("solver.mechanical.preconditioner", "block_jacobi", "preconditioner='block_jacobi' is"),
        ("solver.mechanical.preconditioner", "additive_schwarz", "use one of ['none', 'diag"),
        ("solver.mechanical.preconditioner", "hp_multigrid", "preconditioner='hp_multigrid'"),
        ("solver.mechanical.tangent_update_freq", "per_step", "rebuilt at every Newton"),
        ("solver.mechanical.tangent_update_freq", "every_N_iters:2", "rebuilt at every Newton"),
        ("solver.mechanical.type", "newton_raphson", "type must be 'newton_krylov' with a Law"),
        ("solver.time.adaptive", {"enabled": True}, "solver.time.adaptive is refused"),
        ("output.fields", ["velocity"], "output.fields ['velocity'] cannot be written"),
        ("output.fields", ["acceleration"], "output.fields ['acceleration'] cannot be"),
        ("mesh.element_type", "hex20", "mesh.element_type"),
        ("mesh.integration", "reduced", "mesh.integration"),
        ("physics.mechanics.formulation", "total_lagrangian", "physics.mechanics.formulation"),
        ("optimization.ti_type", "f32", "optimization.ti_type"),
        ("physics.mechanics.analysis_type", "implicit_dynamic", "analysis_type must be"),
        ("solver.mechanical.atol", float("inf"), "solver.mechanical.atol must be finite"),
        ("solver.mechanical.rtol", float("inf"), "solver.mechanical.rtol must be finite"),
        ("solver.mechanical.stagger_tol", float("inf"), "stagger_tol must be finite"),
        ("solver.mechanical.armijo_c1_min", float("inf"), "armijo_c1_min must be finite"),
        ("solver.time.cutback", {"dt_min": float("inf")}, "cutback.dt_min must be finite"),
        ("solver.mechanical.residual_floor_factor", 10.0, "residual_floor_factor is refused"),
        ("solver.mechanical.line_search", "strong_wolfe", "line_search='strong_wolfe' is"),
        ("solver.time.n_steps", 0, "solver.time.n_steps must be >= 1"),
        ("solver.time.total", float("inf"), "solver.time.total must be finite and > 0"),
    ],
    ids=lambda v: v if isinstance(v, str) and len(v) < 40 else None,
)
def test_every_setting_the_route_cannot_run_is_refused_by_name(tmp_path, path, value, named):
    raw = _config_raw(tmp_path)
    target = raw
    *head, last = path.split(".")
    for key in head:
        target = target.setdefault(key, {})
    target[last] = value
    if value in ("additive_schwarz", "hp_multigrid"):
        raw["solver"]["mechanical"][value] = {}  # its options block, so the refusal is ours
    text = _refused(raw)
    assert named in text, text


@pytest.mark.parametrize(
    ("total", "dt", "count"),
    [
        (1.0, 0.3, None),
        (1.0, 0.1, 10),
        (3.0, 0.75, 4),
        (1.0, 2.0, None),
        (0.3, 0.1, 3),
        (0.7, 0.1, 7),
        (1.0, 1.0 / 93.0, 93),
        (8.0, 1.0e-5, 800_000),
        (1.0, 1.0e-9, 1_000_000_000),
        # 1e-6 of a step off a whole number
        (1.0, 1.0 / (93.0 + 1.0e-6), None),
    ],
)
def test_without_a_step_count_total_must_be_a_whole_number_of_steps(tmp_path, total, dt, count):
    from tifem.Sim_managers.config.schema import SimConfig, user_law_step_count

    raw = _config_raw(tmp_path)
    raw["solver"]["time"] = {"total": total, "dt": dt}
    if count is None:
        text = _refused(raw)
        assert f"solver.time.total={total!r} is not a whole number of dt={dt!r} steps" in text
    else:
        assert user_law_step_count(SimConfig(**raw).solver.time) == count


def test_n_steps_overrides_a_dt_that_disagrees_with_it(tmp_path):
    from tifem.Sim_managers.config.schema import SimConfig, user_law_step_count

    raw = _config_raw(tmp_path)
    raw["solver"]["time"] = {"total": 1.0, "dt": 0.1, "n_steps": 5}
    assert user_law_step_count(SimConfig(**raw).solver.time) == 5


@pytest.mark.parametrize("freq", ["per_newton", "every_N_iters:1", " every_N_iters:1 "])
def test_a_tangent_cadence_the_solver_reads_as_every_iteration_is_accepted(tmp_path, freq):
    from tifem.Sim_managers.config.schema import SimConfig

    raw = _config_raw(tmp_path)
    raw["solver"]["mechanical"]["tangent_update_freq"] = freq
    SimConfig(**raw)


def test_an_automatic_step_needs_the_step_count(tmp_path):
    raw = _config_raw(tmp_path)
    raw["solver"]["time"].pop("n_steps")
    raw["solver"]["time"]["dt"] = "auto"
    text = _refused(raw)
    assert "solver.time.dt" in text and "n_steps" in text, text


def test_velocity_and_acceleration_are_not_offered_on_quasi_static(tmp_path):
    raw = _config_raw(tmp_path)
    raw["output"]["fields"] = ["velocity", "PEEQ"]
    text = _refused(raw)
    assert "['displacement', 'stress', 'strain', 'p', 'X1', 'X2']" in text, text


@pytest.fixture
def variant_laws():
    """Two test laws beside Chaboche: one without a tangent, one rate dependent."""
    from dataclasses import replace

    from ticonstit import registry

    base = registry.get_law("Chaboche")

    class Variant:
        contract = "UserLaw_v1"
        version = "1"

        def __init__(self, name, **capabilities):
            self.name = name
            self._capabilities = capabilities

        def resolve(self, *args, **kwargs):
            resolved = base.resolve(*args, **kwargs)
            capabilities = replace(resolved.capabilities, **self._capabilities)
            return replace(resolved, name=self.name, capabilities=capabilities)

        def build(self, *args, **kwargs):
            return base.build(*args, **kwargs)

    saved = registry.snapshot_registry_for_tests()
    registry.register_law(Variant("NoTangent", tangent="none"))
    registry.register_law(Variant("RateDependent", rate_dependent=True))
    try:
        yield
    finally:
        registry.restore_registry_for_tests(saved)


@pytest.mark.usefixtures("variant_laws")
@pytest.mark.parametrize(
    ("name", "named"),
    [
        ("NoTangent", "law 'NoTangent' declares no consistent tangent (tangent='none')"),
        ("RateDependent", "law 'RateDependent' is rate dependent"),
    ],
)
def test_laws_without_a_tangent_or_with_rate_dependence_are_refused(tmp_path, name, named):
    raw = _config_raw(tmp_path)
    raw["materials"][0]["Law"]["name"] = name
    text = _refused(raw)
    assert named in text, text
    # the explicit route still takes them
    raw["physics"]["mechanics"]["analysis_type"] = "explicit_dynamic"
    raw["solver"] = {
        "time": {"total": 1.0e-6, "dt": 1.0e-8},
        "mechanical": {"type": "explicit_central_diff"},
    }
    from tifem.Sim_managers.config.schema import SimConfig

    SimConfig(**raw)


# -- h. explicit runs are unchanged ---------------------------------------------------------

E_DIR = np.array([[1.0, 0.3, 0.0], [0.3, -0.4, 0.2], [0.0, 0.2, -0.3]]) * 4.0e-3
DT = 1.0e-9


def _explicit_cube(tmp_path):
    """The one-element cyclic run of test_user_law_explicit.py: every node on
    ``u = a(t) E_DIR x``, ``a`` from 0 to 1 in 100 steps and back to -1 in 100 more."""
    nodes, elements, _labels = _grid(1, 1, 1)
    nsets = [(f"n{i}", [i]) for i in range(len(nodes))]
    mesh = _write_mesh(tmp_path / "cube.inp", nodes, elements, nsets)
    table = [(0.0, 0.0), (100 * DT, 1.0), (200 * DT, -1.0)]
    dirichlet = [
        _table(f"n{i}", comp, [(t, a * (E_DIR @ x)[c]) for t, a in table])
        for i, x in enumerate(nodes)
        for c, comp in enumerate("xyz")
    ]
    raw = _raw(tmp_path, mesh, dirichlet, n_steps=1, total=1.0)
    raw["physics"]["mechanics"]["analysis_type"] = "explicit_dynamic"
    raw["solver"] = {
        "time": {"total": 210 * DT, "dt": DT, "cfl_factor": 0.8},
        "mechanical": {"type": "explicit_central_diff"},
    }
    return raw


# Point (0, 0) after 150 steps (past the reversal), computed with the sources before the
# implicit route existed: stress [Pa] and p, as float.hex.
EXPLICIT_STRESS_150 = (
    "-0x1.103609720ef27p+27",
    "0x1.2e74ee0cf4335p+26",
    "0x1.e3ee49ae53880p+25",
    "-0x1.6af2b742be9cbp+25",
    "-0x1.70a538c8a98adp-35",
    "-0x1.e3ee49ae537bap+24",
)
EXPLICIT_P_150 = "0x1.21f9fba874e15p-8"


def test_an_explicit_run_gives_the_same_numbers_and_allocates_no_tangent(tmp_path):
    manager = _manager(_explicit_cube(tmp_path))
    integrator = _integrator(manager)
    assert integrator._c_alg is None
    sim = manager.components.fe_operators["mechanical"].sim
    assert not hasattr(sim, "Ktangent") and not hasattr(sim, "GlobalDiag")
    strategy = manager.strategy
    strategy.initialize()
    for step in range(1, 151):
        strategy._step_count = step
        result = strategy._step()
        strategy._time = result.time
    stress = sim.Stress.to_numpy()[0, 0]
    p = float(integrator.state_committed.to_numpy()[0, 0, 0])
    print("stress", [float(v).hex() for v in stress], "p", float(p).hex())
    expected = np.array([float.fromhex(v) for v in EXPLICIT_STRESS_150])
    p_expected = float.fromhex(EXPLICIT_P_150)
    assert p_expected > 0
    assert np.abs(stress - expected).max() <= 1.0e-12 * np.abs(expected).max()
    assert abs(p - p_expected) <= 1.0e-12 * p_expected
