"""Stabilised one-point HEX8 in explicit and implicit dynamics on a 4 x 1 x 1 cantilever.

Explicit: the time step respects the stabilised element frequency bound, and after a tip
impulse the discrete central-difference energy (kinetic + base + stabilisation strain energy
- dt^2/8 a^T M a) stays equal to the impulse's work. Implicit (Newmark average acceleration):
a free vibration started in the first mode of (K_0 + K_h, lumped M) follows
cos(n omega_h dt) with tan(omega_h dt / 2) = omega dt / 2.
"""

import numpy as np
import scipy.linalg
from _helpers.hourglass_hex8 import (
    build_elastic_manager,
    elastic_config,
    host_stiffness,
)
from _helpers.tiny_hex8_mesh import hex8_box

from tifem.Ref_elements.HEX8 import hex8_natural_gradients

_RHO = 1.0
_CLAMP = [{"field": "displacement", "region": "x0", "components": ["x", "y", "z"], "value": 0.0}]


def _cantilever():
    return hex8_box((4, 1, 1), (4.0, 1.0, 1.0), {"x0": "x-", "x1": "x+"})


def _free_dofs(mesh):
    free = np.ones(3 * mesh.Nnodes, dtype=bool)
    free[(3 * mesh.point_sets["x0"][:, None] + np.arange(3)).ravel()] = False
    return free


def _host_lumped_mass(mesh):
    """One-point HRZ lumping: rho |det J(0)| to each node of each element (per dof)."""
    conn = mesh.El_dict["hexahedron"]["connectivity"]
    dN0 = hex8_natural_gradients(np.zeros(3))[0]
    m = np.zeros(mesh.Nnodes)
    for nodes in conn:
        m[nodes] += _RHO * abs(np.linalg.det(mesh.XYZnp[nodes].T @ dN0))
    return np.repeat(m, 3)


def _first_mode(mesh, kind="stabilised"):
    free = _free_dofs(mesh)
    K = host_stiffness(mesh, kind).toarray()[np.ix_(free, free)]
    M = _host_lumped_mass(mesh)[free]
    w2, V = scipy.linalg.eigh(K, np.diag(M))
    return np.sqrt(w2), V, free


def _run(strategy, n_steps, after_step):
    for k in range(n_steps):
        strategy._step_count = k + 1
        result = strategy._step()
        strategy._time = result.time
        assert result.converged
        after_step(k + 1)


def test_explicit_impulse_conserves_the_discrete_energy(tmp_path, monkeypatch):
    """Explicit central difference: dt within the stabilised bound; impulse work = KE + base + Pi_h - dt^2/8 a.M.a."""
    mesh = _cantilever()
    raw = elastic_config(tmp_path, "deviatoric_fluctuation", _CLAMP)
    raw["physics"]["mechanics"].update(analysis_type="explicit_dynamic", geometric_stiffness=False)
    raw["boundary_conditions"]["initial_velocity"] = [
        {"region": "x1", "components": ["z"], "value": 1.0e-2}
    ]
    raw["solver"] = {
        "time": {"total": 1.0e3, "dt": "auto", "cfl_factor": 0.9},
        "mechanical": {"type": "explicit_central_diff"},
    }
    manager = build_elastic_manager(monkeypatch, mesh, raw)
    strategy = manager.strategy
    strategy.initialize()
    integ = strategy._mech_op.integrator
    mass = np.asarray(strategy._lumped_mass).reshape(-1)
    np.testing.assert_allclose(mass, _host_lumped_mass(mesh), rtol=1e-13)

    dt = strategy._dt
    omega_e = np.sqrt(integ.hourglass_omega_max_sq)
    assert dt <= 0.9 * 2.0 / omega_e * (1 + 1e-12)
    free = _free_dofs(mesh)
    K = host_stiffness(mesh, "stabilised").toarray()[np.ix_(free, free)]
    omega_global = np.sqrt(scipy.linalg.eigh(K, np.diag(mass[free]), eigvals_only=True)[-1])
    assert dt * omega_global <= 2.0 * 0.9

    def discrete_energy():
        v = manager.Velocity.to_numpy().reshape(-1)[free]
        a = manager.Acceleration.to_numpy().reshape(-1)[free]
        e = integ.hourglass_energies().sum(axis=0)
        m = mass[free]
        return 0.5 * m @ v**2 + e[0] + e[1] - dt**2 / 8.0 * m @ a**2, e

    h0, _ = discrete_energy()
    work = 0.5 * mass[free] @ manager.Velocity.to_numpy().reshape(-1)[free] ** 2
    assert abs(h0 - work) <= 1e-14 * work  # u0 = 0, a0 = 0: all impulse work is kinetic
    history = []
    _run(strategy, 400, lambda _k: history.append(discrete_energy()))
    drift = max(abs(h - h0) for h, _e in history) / h0
    assert drift < 1e-11, drift
    peak_stab = max(e[1] for _h, e in history)
    peak_base = max(e[0] for _h, e in history)
    assert peak_stab > 1e-3 * h0 and peak_base > 1e-3 * h0  # both energies are exercised


def test_implicit_free_vibration_follows_the_newmark_mode(tmp_path, monkeypatch):
    """Average-acceleration Newmark on the first stabilised mode: u_n = A cos(n omega_h dt) phi."""
    mesh = _cantilever()
    omegas, modes, free = _first_mode(mesh)
    omega = omegas[0]
    omega_full = _first_mode(mesh, "full")[0][0]
    assert omega < omega_full  # the stabilised element is softer than full integration
    period = 2.0 * np.pi / omega
    dt = period / 16.0
    n_steps = 20

    raw = elastic_config(tmp_path, "deviatoric_fluctuation", _CLAMP)
    raw["physics"]["mechanics"]["analysis_type"] = "implicit_dynamic"
    raw["solver"]["time"] = {"total": n_steps * dt, "dt": dt, "n_steps": n_steps}
    manager = build_elastic_manager(monkeypatch, mesh, raw)
    strategy = manager.strategy
    strategy.initialize()

    phi = np.zeros(3 * mesh.Nnodes)
    phi[free] = modes[:, 0] / np.abs(modes[:, 0]).max()
    amplitude = 1.0e-3
    u0 = amplitude * phi
    for name, value in (
        ("Displacement", u0),
        ("Displacement0", u0),
        ("Velocity", 0.0 * u0),
        ("Velocity0", 0.0 * u0),
        ("Acceleration", -(omega**2) * u0),
        ("Acceleration0", -(omega**2) * u0),
    ):
        if hasattr(manager, name):
            getattr(manager, name).from_numpy(value.reshape(-1, 3))

    omega_h = 2.0 / dt * np.arctan(omega * dt / 2.0)
    errors = []

    def check(k):
        u = manager.Displacement.to_numpy().reshape(-1)
        expected = amplitude * np.cos(k * omega_h * dt) * phi
        errors.append(np.abs(u - expected).max() / amplitude)

    _run(strategy, n_steps, check)
    assert max(errors) < 1e-7, errors
