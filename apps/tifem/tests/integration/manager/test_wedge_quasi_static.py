"""A ``type: Law`` card on implicit small-strain quasi-statics of 6-node wedges, through the
real manager, the real quasi-static strategy and the Newton-Krylov solver, with the wedge table
of the example element package.

* patch test on distorted wedges: a linear displacement gives the exact strain and stress at
  every point and no force at the inner nodes; solved from its boundary values, it comes back
  at every inner node, with strain and stress exact at every point;
* the elastic tangent of every distorted element has exactly six zero modes and equals an
  independent NumPy integration of the table;
* the assembled tangent times a vector equals differences of the internal force on a
  nonproportional plastic path;
* cyclic uniaxial stress on one wedge and on a small mesh equals the material-point driver;
* a smooth elastic solution, strains at most 1e-3, is approached at rate 2 in L2 and 1 in
  energy;
* a cantilever of wedges and one of HEX8, both refined, go to the same tip displacement, within
  the shear share of Euler-Bernoulli's.
"""

from __future__ import annotations

import math
from copy import deepcopy

import numpy as np
import pytest
from _helpers import wedge_mesh as wm
from _helpers.law_package import install_elements, law_packages

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

H = 1.0e-3  # brick edge [m]
RHO = 7850.0
E_YOUNG = 200.0e9
NU = 0.3
LAME = E_YOUNG * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
MU = E_YOUNG / (2.0 * (1.0 + NU))
TABLE = "wedge6"
LAW = {
    "name": "Chaboche",
    "params": {
        "sigma0": 200.0e6,
        "Q": 100.0e6,
        "b": 10.0,
        "backstress": [{"C": 60.0e9, "gamma": 600.0}, {"C": 2.0e9, "gamma": 10.0}],
    },
}
# Yield far above any stress of the elastic tests.
ELASTIC_LAW = {"name": "Chaboche", "params": {**deepcopy(LAW["params"]), "sigma0": 1.0e15}}


def _law_card(law=None):
    return {
        "type": "Law",
        "Physical": {"rho": RHO},
        "Elastic": {"E": E_YOUNG, "nu": NU},
        "Law": deepcopy(law or LAW),
    }


def _fixed(region, comps, value=0.0):
    return {"field": "displacement", "region": region, "components": list(comps), "value": value}


def _ramp(region, comp, table):
    return {
        "field": "displacement",
        "region": region,
        "components": [comp],
        "value": {"type": "tabular", "table": [[float(t), float(v)] for t, v in table]},
    }


def _raw(
    tmp_path, mesh, dirichlet, *, n_steps, total, card=None, element="wedge6", mechanical=None
):
    solver = {
        "type": "newton_krylov",
        "linear_solver": "gmres",
        "preconditioner": "diagonal",
        "rtol": 1.0e-11,
        "atol": 1.0e-9,
        "nk_krylov_maxiter": 400,
    }
    solver.update(mechanical or {})
    mesh_cfg = {"file": str(mesh), "element_type": element, "dim": 3}
    if element == "wedge6":
        mesh_cfg["table_element"] = TABLE
    return {
        "name": "wedge_quasi_static",
        "allow_experimental": True,
        "mesh": mesh_cfg,
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            }
        },
        "materials": [{"id": 0, "regions": [0], **(card or _law_card())}],
        "boundary_conditions": {"dirichlet": list(dirichlet), "loads": []},
        "solver": {
            "time": {"total": total, "dt": total / n_steps, "n_steps": n_steps},
            "mechanical": solver,
        },
        "output": {
            "directory": str(tmp_path / "out"),
            "frequency": 10_000_000,
            "fields": [],
            "format": "npz",
        },
        "optimization": {"ti_type": "f64"},
    }


def _manager(raw):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(config=SimConfig(**raw))


def _integrator(manager):
    return manager.components.fe_operators["mechanical"].integrator


def _table():
    from ticonstit.user_law.element_table import ElementTable

    return ElementTable.from_file(
        law_packages.root_of(law_packages.ELEMENT_PROJECT) / f"elements/{TABLE}.json"
    )


def _step(strategy, step):
    strategy._step_count = step
    result = strategy._advance()
    strategy._time = result.time
    return result


def _internal_force(integrator, sim, u):
    sim.Displacement.from_numpy(u)
    sim.Force.fill(0.0)
    integrator.Calc_Inner_Force()
    return sim.Force.to_numpy()


def _boundary(labels, n):
    return np.flatnonzero(((labels == 0) | (labels == np.asarray(n))).any(axis=1))


def _stress_of(strain):
    """Isotropic stress of tensorial strains ``(xx, yy, zz, xy, xz, yz)``."""
    stress = 2.0 * MU * strain
    stress[..., :3] += LAME * strain[..., :3].sum(axis=-1, keepdims=True)
    return stress


def _voigt(A):
    """Tensorial ``(xx, yy, zz, xy, xz, yz)`` of the symmetric part of ``A``."""
    S = 0.5 * (A + A.T)
    return S[(0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)]


# -- patch test ------------------------------------------------------------------------------

GRADIENT = 1.0e-4 * np.array([[1.0, 0.4, -0.3], [-0.2, 0.7, 0.5], [0.6, -0.1, -0.8]])
OFFSET = 1.0e-7 * np.array([0.3, -0.2, 0.5])


def _patch_mesh(tmp_path, nsets=False):
    n = (3, 3, 3)
    nodes, wedges, labels = wm.wedge_grid(*n, h=H, perturb=0.25, seed=5)
    boundary = _boundary(labels, n)
    sets = {f"n{i}": [i] for i in boundary} if nsets else None
    mesh = wm.write_inp(tmp_path / "patch.inp", nodes, wedges, nsets=sets)
    return mesh, nodes, boundary


def test_a_linear_displacement_passes_the_patch_test_in_force_form(tmp_path, monkeypatch):
    install_elements(tmp_path / "site", monkeypatch)
    mesh, _nodes, boundary = _patch_mesh(tmp_path)
    manager = _manager(_raw(tmp_path, mesh, [], n_steps=1, total=1.0, card=_law_card(ELASTIC_LAW)))
    strategy = manager.strategy
    strategy.initialize()
    integrator = _integrator(manager)
    sim = strategy._get_sim()
    sim.dt = 1.0  # a quasi-static law update takes dt = 1; set by the first step otherwise
    x = sim.position.to_numpy()
    force = _internal_force(integrator, sim, x @ GRADIENT.T + OFFSET)
    assert integrator.failure_flag[None] == 0
    strain, stress = sim.Strain.to_numpy(), sim.Stress.to_numpy()
    eps = _voigt(GRADIENT)
    sig = _stress_of(eps)
    strain_error = np.abs(strain - eps).max() / np.abs(eps).max()
    stress_error = np.abs(stress - sig).max() / np.abs(sig).max()
    inner = np.setdiff1d(np.arange(len(x)), boundary)
    force_error = np.abs(force[inner]).max() / np.abs(force[boundary]).max()
    print(
        f"RESULT patch (force form): strain {strain_error:.3e} stress {stress_error:.3e} "
        f"inner force {force_error:.3e}"
    )
    assert strain_error <= 1e-12 and stress_error <= 1e-12 and force_error <= 1e-12


def test_a_linear_displacement_is_solved_back_from_its_boundary_values(tmp_path, monkeypatch):
    install_elements(tmp_path / "site", monkeypatch)
    mesh, nodes, boundary = _patch_mesh(tmp_path, nsets=True)
    u = nodes @ GRADIENT.T + OFFSET
    dirichlet = [
        _ramp(f"n{i}", comp, [(0.0, 0.0), (1.0, u[i, c])])
        for i in boundary
        for c, comp in enumerate("xyz")
    ]
    raw = _raw(tmp_path, mesh, dirichlet, n_steps=1, total=1.0, card=_law_card(ELASTIC_LAW))
    raw["solver"]["mechanical"].update(rtol=1.0e-14, atol=1.0e-12)
    manager = _manager(raw)
    strategy = manager.strategy
    strategy.initialize()
    assert _step(strategy, 1).converged
    sim = strategy._get_sim()
    eps = _voigt(GRADIENT)
    sig = _stress_of(eps)
    u_error = np.abs(sim.Displacement.to_numpy() - u).max() / np.abs(u).max()
    strain_error = np.abs(sim.Strain.to_numpy() - eps).max() / np.abs(eps).max()
    stress_error = np.abs(sim.Stress.to_numpy() - sig).max() / np.abs(sig).max()
    print(
        f"RESULT patch (solved): displacement {u_error:.3e} strain {strain_error:.3e} "
        f"stress {stress_error:.3e}"
    )
    assert u_error <= 1e-12 and strain_error <= 1e-12 and stress_error <= 1e-12


# -- the elastic tangent --------------------------------------------------------------------


def test_the_tangent_of_a_distorted_element_has_six_zero_modes(tmp_path, monkeypatch):
    from tifem.Sim_managers.strategies._table_cfl import stiffness

    install_elements(tmp_path / "site", monkeypatch)
    nodes, wedges, _ = wm.wedge_grid(2, 2, 1, h=H, perturb=0.3, seed=9)
    mesh = wm.write_inp(tmp_path / "mesh.inp", nodes, wedges)
    manager = _manager(_raw(tmp_path, mesh, [], n_steps=1, total=1.0))
    strategy = manager.strategy
    strategy.initialize()
    integrator = _integrator(manager)
    sim = strategy._get_sim()
    sim.dt = 1.0  # a quasi-static law update takes dt = 1; set by the first step otherwise
    integrator.Calc_Element_Stiffness()
    assert integrator.failure_flag[None] == 0
    K = sim.Ktangent.to_numpy()
    assert K.shape == (len(wedges), 18, 18)
    x = sim.position.to_numpy()[sim.ICON.to_numpy()]
    reference = stiffness(x, _table(), LAME, MU)
    error = np.abs(K - reference).max() / np.abs(reference).max()
    worst_zero, smallest_other = 0.0, math.inf
    for Ke in K:
        values = np.linalg.eigvalsh(0.5 * (Ke + Ke.T)) / np.abs(Ke).max()
        worst_zero = max(worst_zero, np.abs(values[:6]).max())
        smallest_other = min(smallest_other, values[6])
    print(
        f"RESULT tangent: against NumPy {error:.3e}, six zero modes up to {worst_zero:.3e}, "
        f"next eigenvalue at least {smallest_other:.3e} (of the largest entry)"
    )
    assert error <= 1e-12
    assert worst_zero <= 1e-12 and smallest_other >= 1e-3


# -- tangent against differences of the force -----------------------------------------------

NONPROPORTIONAL = {
    "z": [(0.0, 0.0), (1.0, 3.0e-3), (2.0, 3.0e-3)],
    "x": [(0.0, 0.0), (1.0, 0.0), (2.0, 6.0e-3)],
}


def test_a_tangent_times_a_vector_equals_differences_of_the_internal_force(tmp_path, monkeypatch):
    import taichi as ti

    install_elements(tmp_path / "site", monkeypatch)
    nodes, wedges, labels = wm.wedge_grid(2, 2, 2, h=H, perturb=0.15, seed=3)
    nsets = {"bottom": np.flatnonzero(labels[:, 2] == 0), "top": np.flatnonzero(labels[:, 2] == 2)}
    mesh = wm.write_inp(tmp_path / "block.inp", nodes, wedges, nsets=nsets)
    dirichlet = [_fixed("bottom", "xyz"), _fixed("top", "y")]
    for comp, table in NONPROPORTIONAL.items():
        dirichlet.append(_ramp("top", comp, [(t, v * 2 * H) for t, v in table]))
    manager = _manager(_raw(tmp_path, mesh, dirichlet, n_steps=10, total=2.0))
    strategy = manager.strategy
    strategy.initialize()
    integrator = _integrator(manager)
    sim = strategy._get_sim()
    displacements = []
    for step in range(1, 10):
        assert _step(strategy, step).converged
        displacements.append(sim.Displacement.to_numpy().copy())
    committed = [f.to_numpy().copy() for f in integrator.law_committed_fields()]
    p_committed = committed[0][..., 0]
    u = 2.0 * displacements[-1] - displacements[-2]
    _internal_force(integrator, sim, u)
    assert integrator.failure_flag[None] == 0
    assert (integrator.state_trial.to_numpy()[..., 0] > p_committed).all()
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
    vectors.append(np.eye(n_nodes * 3)[7].reshape(u.shape))
    h = 1.0e-9
    worst = 0.0
    for v in vectors:
        v = v / np.abs(v).max()
        Kv = apply(v)
        f = {s: _internal_force(integrator, sim, u + s * h * v) for s in (-2, -1, 1, 2)}
        fd = (-f[2] + 8.0 * f[1] - 8.0 * f[-1] + f[-2]) / (12.0 * h)
        worst = max(worst, np.abs(Kv - fd).max() / np.abs(fd).max())
    assert (integrator.state_trial.to_numpy()[..., 0] > p_committed).all()
    a, b = vectors[0], vectors[1]
    lhs, rhs = float(np.sum(b * apply(a))), float(np.sum(a * apply(b)))
    asym = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
    print(f"RESULT K v against central differences: {worst:.3e}; b.K a vs a.K b: {asym:.3e}")
    assert worst <= 1.0e-9
    assert asym > 1.0e-6


# -- uniaxial stress against the material-point driver --------------------------------------

CYCLE = [(0.0, 0.0), (1.0, 4.0e-3), (2.0, -4.0e-3), (3.0, 4.0e-3)]


def _one_wedge(tmp_path):
    """One right wedge on the planes x = 0, y = 0, z = 0, stretched along z; the slanted face is
    free."""
    nodes = H * np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
        ]
    )
    nsets = {"x0": [0, 2, 3, 5], "y0": [0, 1, 3, 4], "z0": [0, 1, 2], "z1": [3, 4, 5]}
    mesh = wm.write_inp(tmp_path / "wedge.inp", nodes, np.array([[0, 1, 2, 3, 4, 5]]), nsets=nsets)
    return mesh, "z", "z1", H


def _small_mesh(tmp_path):
    """2 x 2 x 2 bricks of wedges on three symmetry planes, stretched along x."""
    nodes, wedges, labels = wm.wedge_grid(2, 2, 2, h=H)
    nsets = {f"{c}0": np.flatnonzero(labels[:, i] == 0) for i, c in enumerate("xyz")}
    nsets["x1"] = np.flatnonzero(labels[:, 0] == 2)
    mesh = wm.write_inp(tmp_path / "block.inp", nodes, wedges, nsets=nsets)
    return mesh, "x", "x1", 2 * H


@pytest.mark.parametrize("mesh", ["one wedge", "2x2x2 bricks"])
def test_cyclic_uniaxial_stress_equals_the_material_point_driver(tmp_path, monkeypatch, mesh):
    from ticonstit.user_law.driver import piecewise_linear, run_uniaxial_stress

    install_elements(tmp_path / "site", monkeypatch)
    path, axis, end, length = (_one_wedge if mesh == "one wedge" else _small_mesh)(tmp_path)
    dirichlet = [_fixed("x0", "x"), _fixed("y0", "y"), _fixed("z0", "z")]
    dirichlet.append(_ramp(end, axis, [(t, e * length) for t, e in CYCLE]))
    per_leg = 10
    n_steps = per_leg * (len(CYCLE) - 1)
    manager = _manager(_raw(tmp_path, path, dirichlet, n_steps=n_steps, total=3.0))
    strategy = manager.strategy
    strategy.initialize()
    integrator = _integrator(manager)
    stresses, states = [], []
    for step in range(1, n_steps + 1):
        assert _step(strategy, step).converged
        stresses.append(integrator.stress_committed.to_numpy().copy())
        states.append(integrator.state_committed.to_numpy().copy())
    stresses, states = np.array(stresses), np.array(states)

    # the driver pulls along x; the components of the run are turned to it
    order = {"x": [0, 1, 2, 3, 4, 5], "z": [2, 0, 1, 4, 5, 3]}[axis]
    axial = piecewise_linear([e for _t, e in CYCLE], per_leg)
    reference = run_uniaxial_stress(integrator.resolved, np.diff(axial))
    sig_ref = np.asarray(reference.stress)[1:]
    state_ref = np.asarray(reference.state)[1:]
    backstress_ref = state_ref[..., 1:].reshape(len(state_ref), -1, 6)
    scale = np.abs(sig_ref).max()
    stress_error = np.abs(stresses[..., order] - sig_ref[:, None, None, :]).max() / scale
    p_error = np.abs(states[..., 0] - state_ref[:, None, None, 0]).max() / state_ref[-1, 0]
    back = states[..., 1:].reshape(*states.shape[:3], -1, 6)[..., order]
    back_error = np.abs(back - backstress_ref[:, None, None]).max() / scale
    print(
        f"RESULT quasi-static {mesh}: stress {stress_error:.3e} p {p_error:.3e} "
        f"backstress {back_error:.3e}"
    )
    assert stress_error <= 1.0e-9 and p_error <= 1.0e-9 and back_error <= 1.0e-9
    p_path = state_ref[:, 0]
    for leg in range(len(CYCLE) - 1):
        assert p_path[(leg + 1) * per_leg - 1] > p_path[leg * per_leg] + 1.0e-4


# -- linear solves on the element tangents --------------------------------------------------


def _elastic_tangent(tmp_path, mesh, element="wedge6"):
    """``(K, icon, x, manager)``: the assembled elastic tangent of the mesh, sparse."""
    import scipy.sparse as sp

    raw = _raw(
        tmp_path, mesh, [], n_steps=1, total=1.0, card=_law_card(ELASTIC_LAW), element=element
    )
    manager = _manager(raw)
    strategy = manager.strategy
    strategy.initialize()
    integrator = _integrator(manager)
    sim = strategy._get_sim()
    sim.dt = 1.0  # a quasi-static law update takes dt = 1; set by the first step otherwise
    integrator.Calc_Element_Stiffness()
    assert integrator.failure_flag[None] == 0
    Ke = sim.Ktangent.to_numpy()
    icon = sim.ICON.to_numpy()
    dofs = (3 * icon[:, :, None] + np.arange(3)).reshape(len(icon), -1)
    rows = np.repeat(dofs, dofs.shape[1], axis=1).reshape(-1)
    cols = np.tile(dofs, (1, dofs.shape[1])).reshape(-1)
    n = 3 * sim.position.shape[0]
    K = sp.coo_matrix((Ke.reshape(-1), (rows, cols)), shape=(n, n)).tocsr()
    return K, icon, sim.position.to_numpy(), manager


def _solve(K, fixed, values, load=None):
    import scipy.sparse.linalg as spla

    n = K.shape[0]
    u = np.zeros(n)
    u[fixed] = values
    free = np.setdiff1d(np.arange(n), fixed)
    rhs = -K[free][:, fixed] @ u[fixed]
    if load is not None:
        rhs = rhs + load[free]
    u[free] = spla.spsolve(K[free][:, free].tocsc(), rhs)
    return u


# u = EPS L grad(phi) with a harmonic phi: divergence-free and harmonic, so it solves the
# Navier equations without body force for every Lame constant. Its largest strain component,
# 2 K^2 EPS L at the middle of the top face, is PEAK_STRAIN: a small strain.
L_CUBE = 1.0e-3
PEAK_STRAIN = 1.0e-3
_K = math.pi / L_CUBE
_KZ = math.sqrt(2.0) * math.pi / L_CUBE
EPS = PEAK_STRAIN / (2.0 * _K * _K * L_CUBE)


def _exact(x):
    sx, cx = np.sin(_K * x[..., 0]), np.cos(_K * x[..., 0])
    sy, cy = np.sin(_K * x[..., 1]), np.cos(_K * x[..., 1])
    ez = np.exp(_KZ * (x[..., 2] - L_CUBE))
    scale = EPS * L_CUBE
    u = scale * np.stack([_K * cx * sy * ez, _K * sx * cy * ez, _KZ * sx * sy * ez], axis=-1)
    hess = np.empty((*x.shape[:-1], 3, 3))
    hess[..., 0, 0] = -_K * _K * sx * sy * ez
    hess[..., 1, 1] = -_K * _K * sx * sy * ez
    hess[..., 2, 2] = _KZ * _KZ * sx * sy * ez
    hess[..., 0, 1] = hess[..., 1, 0] = _K * _K * cx * cy * ez
    hess[..., 0, 2] = hess[..., 2, 0] = _K * _KZ * cx * sy * ez
    hess[..., 1, 2] = hess[..., 2, 1] = _K * _KZ * sx * cy * ez
    return u, scale * hess


def _smooth_map(x):
    """Moves the inner points of the cube by a smooth field that is zero on its faces."""
    bump = np.prod(np.sin(math.pi * x / L_CUBE), axis=1, keepdims=True)
    return x + 0.08 * L_CUBE * bump * np.array([1.0, -0.7, 0.5])


def _rule(order=4):
    """Points ``(xi, eta, zeta)`` and weights of a product rule on the wedge, exact far beyond
    the shape functions: collapsed Gauss on the triangle times Gauss along ``zeta``."""
    g, w = np.polynomial.legendre.leggauss(order)
    points, weights = [], []
    for a, wa in zip(g, w):
        for b, wb in zip(g, w):
            t = 0.5 * (1.0 + b)
            xi, eta = 0.5 * (1.0 + a) * (1.0 - t), t
            for c, wc in zip(g, w):
                points.append((xi, eta, c))
                weights.append(wa * wb * wc * (1.0 - t) / 4.0)
    weights = np.array(weights)
    assert abs(weights.sum() - 1.0) <= 1e-14  # the volume of the reference wedge
    return points, weights


def _errors(x, icon, u):
    """L2 norm of the displacement error and energy norm of the strain error, and the norms of
    the exact solution, over the mesh."""
    points, weights = _rule()
    xe, ue = x[icon], u.reshape(-1, 3)[icon]
    l2 = energy = l2_ref = energy_ref = 0.0
    for p, w in zip(points, weights):
        N, dN = wm.shape(*p)
        J = np.einsum("eai,ak->eik", xe, dN)
        det = np.linalg.det(J)
        assert det.min() > 0.0
        grad = np.einsum("ak,eki->eai", dN, np.linalg.inv(J))
        xq = np.einsum("a,eai->ei", N, xe)
        exact_u, exact_grad = _exact(xq)
        uh = np.einsum("a,eai->ei", N, ue)
        gh = np.einsum("eai,eaj->eij", ue, grad)
        de = 0.5 * (gh + np.transpose(gh, (0, 2, 1))) - exact_grad
        weight = w * det
        l2 += np.sum(weight * np.sum((uh - exact_u) ** 2, axis=1))
        l2_ref += np.sum(weight * np.sum(exact_u**2, axis=1))
        tr = np.trace(de, axis1=1, axis2=2)
        energy += np.sum(weight * (2 * MU * np.sum(de * de, axis=(1, 2)) + LAME * tr * tr))
        tr = np.trace(exact_grad, axis1=1, axis2=2)
        energy_ref += np.sum(
            weight * (2 * MU * np.sum(exact_grad * exact_grad, axis=(1, 2)) + LAME * tr * tr)
        )
    return math.sqrt(l2 / l2_ref), math.sqrt(energy / energy_ref)


def test_a_smooth_elastic_solution_converges_at_rate_two_in_l2_and_one_in_energy(
    tmp_path, monkeypatch
):
    install_elements(tmp_path / "site", monkeypatch)
    sizes, l2, energy = [], [], []
    for n in (2, 4, 8, 16):
        folder = tmp_path / f"n{n}"
        folder.mkdir()
        nodes, wedges, labels = wm.wedge_grid(n, n, n, size=(L_CUBE,) * 3, transform=_smooth_map)
        mesh = wm.write_inp(folder / "cube.inp", nodes, wedges)
        K, icon, x, manager = _elastic_tangent(folder, mesh)
        boundary = _boundary(labels, (n, n, n))
        fixed = (3 * boundary[:, None] + np.arange(3)).reshape(-1)
        exact_u, exact_strain = _exact(x)
        assert np.abs(exact_strain).max() <= PEAK_STRAIN * (1.0 + 1e-12)
        u = _solve(K, fixed, exact_u.reshape(-1)[fixed])
        # the solution is in equilibrium in the force the time stepping uses
        sim = manager.strategy._get_sim()
        force = _internal_force(_integrator(manager), sim, u.reshape(-1, 3))
        inner = np.setdiff1d(np.arange(len(x)), boundary)
        assert np.abs(force[inner]).max() <= 1e-9 * np.abs(force[boundary]).max()
        a, b = _errors(x, icon, u)
        sizes.append(L_CUBE / n)
        l2.append(a)
        energy.append(b)
    l2_rates = np.diff(np.log(l2)) / np.diff(np.log(sizes))
    energy_rates = np.diff(np.log(energy)) / np.diff(np.log(sizes))
    print(
        "RESULT manufactured solution, n = 2, 4, 8, 16: relative L2 "
        + ", ".join(f"{e:.3e}" for e in l2)
        + " rates "
        + ", ".join(f"{r:.3f}" for r in l2_rates)
        + "; relative energy "
        + ", ".join(f"{e:.3e}" for e in energy)
        + " rates "
        + ", ".join(f"{r:.3f}" for r in energy_rates)
    )
    assert abs(l2_rates[-1] - 2.0) <= 0.1
    assert abs(energy_rates[-1] - 1.0) <= 0.1
    assert l2_rates.min() >= 1.7 and energy_rates.min() >= 0.85


# -- cantilever: wedges against HEX8 ---------------------------------------------------------

BEAM = (10.0 * H, H, H)  # length along x, width along y, height along z
TIP_LOAD = 1.0  # [N] along -z


def _write_hex(path, nodes, hexes):
    lines = ["*NODE"] + [
        f"{i + 1}, {x!r}, {y!r}, {z!r}" for i, (x, y, z) in enumerate(np.asarray(nodes).tolist())
    ]
    lines.append("*ELEMENT, TYPE=C3D8")
    lines += [
        f"{e + 1}, " + ", ".join(str(int(a) + 1) for a in conn) for e, conn in enumerate(hexes)
    ]
    lines += ["*ELSET, ELSET=0", *[", ".join(str(e + 1) for e in range(len(hexes)))]]
    path.write_text("\n".join(lines) + "\n")
    return path


def _tip_deflection(folder, n, element):
    folder.mkdir()
    grid = (10 * n, n, n)
    maker = wm.wedge_grid if element == "wedge6" else wm.hex_grid
    nodes, cells, labels = maker(*grid, size=BEAM)
    if element == "wedge6":
        mesh = wm.write_inp(folder / "beam.inp", nodes, cells)
    else:
        mesh = _write_hex(folder / "beam.inp", nodes, cells)
    K, *_ = _elastic_tangent(folder, mesh, element=element)
    clamped = np.flatnonzero(labels[:, 0] == 0)
    fixed = (3 * clamped[:, None] + np.arange(3)).reshape(-1)
    # the load on the end face, by the area each node carries on its grid
    tip = np.flatnonzero(labels[:, 0] == grid[0])
    share = np.ones(len(tip))
    for axis in (1, 2):
        share *= np.where((labels[tip, axis] == 0) | (labels[tip, axis] == n), 0.5, 1.0)
    load = np.zeros(K.shape[0])
    load[3 * tip + 2] = -TIP_LOAD * share / share.sum()
    u = _solve(K, fixed, 0.0, load)
    return float(np.dot(u[3 * tip + 2], share) / share.sum())


def test_a_wedge_and_a_hex8_cantilever_go_to_the_same_tip_displacement(tmp_path, monkeypatch):
    install_elements(tmp_path / "site", monkeypatch)
    levels = (1, 2, 4, 8)
    found = {element: [] for element in ("wedge6", "hex8")}
    for element in found:
        for n in levels:
            found[element].append(_tip_deflection(tmp_path / f"{element}{n}", n, element))
    wedge, hexa = np.array(found["wedge6"]), np.array(found["hex8"])
    gap = np.abs(wedge - hexa) / np.abs(hexa)
    # Richardson with the observed order of the last three levels of each
    limits = {}
    for name, values in (("wedge6", wedge), ("hex8", hexa)):
        a, b, c = values[-3:]
        order = math.log((b - a) / (c - b)) / math.log(2.0)
        limits[name] = (c + (c - b) / (2.0**order - 1.0), order)
    beam = TIP_LOAD * BEAM[0] ** 3 / (3.0 * E_YOUNG * BEAM[1] * BEAM[2] ** 3 / 12.0)
    # Euler-Bernoulli leaves out shear: Timoshenko's shear deflection, with the shear factor
    # kappa = 10 (1 + nu) / (12 + 11 nu) of a rectangle, adds E / (4 kappa G) (h / L)^2 of it,
    # 0.77 % here. The clamped root (which also holds the contraction and warping of its
    # section) and the spread of the tip load change the deflection by terms of the same
    # order (h / L)^2, the root stiffening it. The 3-D beam must lie within that share of
    # Euler-Bernoulli: a wrong stiffness scale shared by both elements fails here.
    kappa = 10.0 * (1.0 + NU) / (12.0 + 11.0 * NU)
    shear = E_YOUNG / (4.0 * kappa * MU) * (BEAM[2] / BEAM[0]) ** 2
    print(
        "RESULT cantilever tip deflection [m], n = 1, 2, 4, 8 through the height: wedge "
        + ", ".join(f"{v:.6e}" for v in wedge)
        + "; hex8 "
        + ", ".join(f"{v:.6e}" for v in hexa)
        + "; relative gap "
        + ", ".join(f"{g:.3e}" for g in gap)
        + f"; extrapolated wedge {limits['wedge6'][0]:.6e} (order {limits['wedge6'][1]:.2f}), "
        f"hex8 {limits['hex8'][0]:.6e} (order {limits['hex8'][1]:.2f}); Euler-Bernoulli "
        f"{-beam:.6e}; extrapolated / Euler-Bernoulli - 1: wedge "
        f"{abs(limits['wedge6'][0]) / beam - 1.0:.3e}, hex8 {abs(limits['hex8'][0]) / beam - 1.0:.3e}"
        f" (allowed {shear:.3e})"
    )
    for name in ("wedge6", "hex8"):
        assert abs(abs(limits[name][0]) / beam - 1.0) <= shear, name
    # Each converges from the stiff side, each change at most half the one before it.
    for values in (wedge, hexa):
        steps = np.diff(np.abs(values))
        assert np.all(steps > 0.0) and np.all(steps[1:] <= 0.5 * steps[:-1])
    # Both go to one limit: the extrapolated values agree, and on the finest meshes the two
    # elements differ by a small part of the error either still has. The gap itself changes
    # sign on the way (the wedges are stiffer on the coarsest mesh, HEX8 on the finer ones).
    extrapolated_gap = abs(limits["wedge6"][0] - limits["hex8"][0]) / abs(limits["hex8"][0])
    remaining = min(abs(v[-1] - limits[k][0]) for k, v in (("wedge6", wedge), ("hex8", hexa)))
    print(
        f"RESULT cantilever extrapolated gap {extrapolated_gap:.3e}; finest gap "
        f"{abs(wedge[-1] - hexa[-1]):.3e} m against a remaining error of at least "
        f"{remaining:.3e} m"
    )
    assert extrapolated_gap <= 1e-3
    assert abs(wedge[-1] - hexa[-1]) <= 0.1 * remaining
