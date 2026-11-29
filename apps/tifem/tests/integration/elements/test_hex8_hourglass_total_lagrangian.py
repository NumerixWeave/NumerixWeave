"""Objective stabilised one-point HEX8 on the SVK total-Lagrangian route (warped 2x2x2 block).

Energy, force and tangent are invariant / covariant under finite rigid rotations of
undeformed and predeformed states; affine finite deformations pass the patch test; the force
is the derivative of the energy and the tangent of the force; work along a path equals the
stored energy; an inverted mean deformation is rejected; the small-strain limit is K_0 + K_h.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.linalg
from _helpers.hourglass_hex8 import (
    assemble,
    build_elastic_manager,
    elastic_config,
    element_stiffness,
)
from _helpers.tiny_hex8_mesh import hex8_box

from tifem.Elements.hex8_hourglass import hex8_hourglass_stiffness

_N = 2
_STEPS = (1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6)
_TIP_UZ = 0.5


def _hat(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


_ROTATION = scipy.linalg.expm(_hat(np.array([0.7, -1.1, 0.4])))
_SHIFT = np.array([1.0, -2.0, 0.5])


@pytest.fixture(scope="module")
def block(tmp_path_factory):
    mesh = hex8_box((_N, _N, _N), (2.0, 2.0, 2.0), {"x0": "x-", "x1": "x+"})
    rng = np.random.default_rng(929)
    mesh.XYZnp = mesh.XYZnp + 0.15 * rng.uniform(-1.0, 1.0, mesh.XYZnp.shape)
    dirichlet = [
        {"field": "displacement", "region": "x0", "components": ["x", "y", "z"], "value": 0.0},
        {"field": "displacement", "region": "x1", "components": ["z"], "value": _TIP_UZ},
    ]
    raw = elastic_config(tmp_path_factory.mktemp("hg_tl"), "deviatoric_fluctuation", dirichlet)
    raw["physics"]["mechanics"]["formulation"] = "total_lagrangian"
    with pytest.MonkeyPatch.context() as mp:
        manager = build_elastic_manager(mp, mesh, raw)
    integ = manager.strategy.components.fe_operators["mechanical"].integrator
    X = manager.position.to_numpy()
    conn = manager.ICON.to_numpy().astype(np.int64)
    u_pre = 0.2 * rng.standard_normal(X.shape)  # non-affine predeformation
    return SimpleNamespace(
        m=manager, integ=integ, mesh=mesh, X=X, conn=conn, n=X.shape[0], u_pre=u_pre
    )


def _force(b, u):
    b.m.Displacement.from_numpy(np.asarray(u).reshape(-1, 3))
    b.m.Force.fill(0.0)
    b.integ.Calc_Inner_Force()
    return b.m.Force.to_numpy().reshape(-1)


def _energies(b, u):
    b.m.Displacement.from_numpy(np.asarray(u).reshape(-1, 3))
    return b.integ.hourglass_energies()


def _tangent(b, u):
    b.m.Displacement.from_numpy(np.asarray(u).reshape(-1, 3))
    b.integ.Calc_Element_Stiffness()
    return assemble(b.m.Ktangent.to_numpy(), b.conn, b.n).toarray()


def _moved(b, u):
    """Displacement of the rigidly moved configuration Q (X + u) + c."""
    return (b.X + u) @ _ROTATION.T + _SHIFT - b.X


def _host_stabilisation_energy(b, u):
    """Independent host Pi_h per element: scipy polar rotation of Fbar, factors from the host."""
    X = b.X[b.conn]
    U = np.asarray(u).reshape(-1, 3)[b.conn]
    h = hex8_hourglass_stiffness(X, 1000.0 / (2.0 * 1.3))
    out = np.empty(len(b.conn))
    for e in range(len(b.conn)):
        F = np.eye(3) + U[e].T @ h.mean_gradients[e]
        R, _ = scipy.linalg.polar(F)
        q = (h.basis[e].T @ U[e] @ R).reshape(12)
        out[e] = 0.5 * q @ h.stabilisation[e] @ q
    return out


def test_small_strain_limit_equals_the_stabilised_linear_element(block):
    """At u = 0 the TL tangent equals the host small-strain K_0 + K_h element by element."""
    _tangent(block, np.zeros(3 * block.n))
    host = element_stiffness(block.X[block.conn], "stabilised")
    kt = block.m.Ktangent.to_numpy()
    assert np.abs(kt - host).max() <= 1e-12 * np.abs(host).max()


def test_stabilisation_energy_matches_the_host_polar_oracle(block):
    """The kernel Pi_h equals an independent scipy-polar evaluation at a predeformed state."""
    kernel = _energies(block, block.u_pre)[:, 1]
    host = _host_stabilisation_energy(block, block.u_pre)
    assert np.abs(kernel - host).max() <= 1e-12 * np.abs(host).max()


@pytest.mark.parametrize("state", ["undeformed", "predeformed"])
def test_energy_force_and_tangent_are_objective(block, state):
    """Under x -> Q x + c: energies unchanged, nodal forces rotate with Q, tangent K -> Q K Q^T."""
    u = np.zeros_like(block.X) if state == "undeformed" else block.u_pre
    e0, f0, k0 = _energies(block, u), _force(block, u), _tangent(block, u)
    u1 = _moved(block, u)
    e1, f1, k1 = _energies(block, u1), _force(block, u1), _tangent(block, u1)
    scale_e = max(np.abs(e0).max(), 1e-30)
    length = np.abs(block.X).max()
    if state == "undeformed":
        assert np.abs(e1).max() <= 1e-12 * np.abs(k0).max() * length**2
        assert np.abs(f1).max() <= 1e-12 * np.abs(k0).max() * length
    else:
        assert np.abs(e1 - e0).max() <= 1e-11 * scale_e
        f_rot = f0.reshape(-1, 3) @ _ROTATION.T
        assert np.abs(f1.reshape(-1, 3) - f_rot).max() <= 1e-11 * np.abs(f0).max()
    big_q = np.kron(np.eye(block.n), _ROTATION)
    assert np.abs(k1 - big_q @ k0 @ big_q.T).max() <= 1e-11 * np.abs(k0).max()


def test_affine_finite_deformation_passes_the_patch_test(block):
    """x = F X + c (finite stretch, shear and rotation): no interior force, no stabilisation energy, uniform E and S."""
    Fh = _ROTATION @ np.array([[1.3, 0.2, -0.1], [0.05, 0.85, 0.3], [-0.2, 0.1, 1.1]])
    u = block.X @ Fh.T + _SHIFT - block.X
    f = _force(block, u).reshape(-1, 3)
    interior = [13]  # centre node of the 3x3x3 grid
    assert np.abs(f[interior]).max() <= 1e-12 * np.abs(f).max()
    energies = _energies(block, u)
    assert np.abs(energies[:, 1]).max() <= 1e-12 * energies[:, 0].max()
    C = Fh.T @ Fh
    E = 0.5 * (C - np.eye(3))
    E_voigt = np.array([E[0, 0], E[1, 1], E[2, 2], E[0, 1], E[0, 2], E[1, 2]])
    strain = block.m.Strain.to_numpy()[:, 0]
    np.testing.assert_allclose(strain, np.broadcast_to(E_voigt, strain.shape), atol=1e-13)
    stress = block.m.Stress.to_numpy()[:, 0]
    np.testing.assert_allclose(stress, np.broadcast_to(stress[0], stress.shape), rtol=1e-11)


def test_tangent_is_symmetric_and_the_derivative_of_the_force(block):
    """Central differences of the force converge to the tangent at second order down to round-off."""
    rng = np.random.default_rng(3)
    u = block.u_pre.reshape(-1)
    v = rng.standard_normal(u.size)
    v /= np.linalg.norm(v)
    K = _tangent(block, u)
    assert np.abs(K - K.T).max() <= 1e-13 * np.abs(K).max()
    Kv = K @ v
    errors = [
        np.linalg.norm((_force(block, u + h * v) - _force(block, u - h * v)) / (2 * h) - Kv)
        / np.linalg.norm(Kv)
        for h in _STEPS
    ]
    assert errors[0] / errors[1] > 50.0, errors  # second order
    assert min(errors) < 1e-9, errors


def test_force_is_the_derivative_of_the_energy(block):
    """Central differences of base + stabilisation energy converge to f . v at second order."""
    rng = np.random.default_rng(4)
    u = block.u_pre.reshape(-1)
    v = rng.standard_normal(u.size)
    v /= np.linalg.norm(v)
    slope = _force(block, u) @ v
    errors = [
        abs(
            (_energies(block, u + h * v).sum() - _energies(block, u - h * v).sum()) / (2 * h)
            - slope
        )
        / abs(slope)
        for h in _STEPS
    ]
    assert errors[0] / errors[1] > 50.0, errors
    assert min(errors) < 1e-9, errors


def test_incremental_work_equals_the_stored_energy(block):
    """Trapezoidal work along u(t) = t u_end converges at second order to the stored energy."""
    u_end = block.u_pre.reshape(-1)
    target = _energies(block, u_end).sum() - _energies(block, 0.0 * u_end).sum()
    errors = []
    for n_steps in (8, 32):
        t = np.linspace(0.0, 1.0, n_steps + 1)
        forces = [_force(block, ti * u_end) for ti in t]
        work = sum(0.5 * (forces[i] + forces[i + 1]) @ (u_end / n_steps) for i in range(n_steps))
        errors.append(abs(work - target) / abs(target))
    assert errors[1] < errors[0] / 10.0, errors
    assert errors[1] < 1e-3, errors


def test_inverted_mean_deformation_is_rejected(block):
    """det(Fbar) <= 0 poisons the element force with NaN and is counted, so a solve cannot accept it."""
    u = -2.0 * block.X  # x = -X: det(Fbar) = -1 in every element
    block.m.element.reset_detF_warnings()
    f = _force(block, u)
    assert not np.isfinite(f).all()
    assert block.m.element.check_detF_warnings() > 0
    assert np.isnan(_energies(block, u)[:, 1]).all()


def test_quasi_static_finite_rotation_solve_converges(block):
    """A large prescribed end deflection (0.5 on a 2 x 2 x 2 block) converges through solve_static."""
    result = block.m.solve_static(t=1.0)
    assert result.converged, result
    u = block.m.Displacement.to_numpy()
    tip, clamp = block.mesh.point_sets["x1"], block.mesh.point_sets["x0"]
    np.testing.assert_allclose(u[tip, 2], _TIP_UZ, rtol=0, atol=1e-12)
    f = _force(block, u.reshape(-1)).reshape(-1, 3)
    free = np.ones_like(f, dtype=bool)
    free[clamp, :] = False
    free[tip, 2] = False
    assert np.abs(f[free]).max() <= 1e-8 * np.abs(f).max()
