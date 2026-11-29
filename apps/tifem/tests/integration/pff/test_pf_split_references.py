"""Experimental tension/compression splits on the quasi-static degraded-elastic phase-field route.

``mechanical_degradation: modal_amor`` (with ``pf_type: modal_amor``) and ``spectral`` (Miehe)
replace ``sigma = g(phi) C : eps`` in ``FE_integrator_Disp_PF_Elastic`` by ticonstit's
``eval_spectral_pf``. References, written from the textbook energies (not from ticonstit):

* Amor (2009): ``psi+ = K/2 <tr eps>+^2 + mu e:e``, ``psi- = K/2 <tr eps>-^2``. On an isotropic
  stiffness the modal-Amor split is exactly Amor (one traceful stiffness mode ``I/sqrt 3`` with
  eigenvalue ``3K``, five traceless modes with ``2 mu``). ``dev_degradation_beta`` degrades the
  traceless part with ``g_dev = kappa + (1 - kappa) omega^beta`` instead of ``g``.
* Miehe (2010): ``psi+ = lam/2 <tr eps>+^2 + mu sum <eps_a>+^2`` over the principal strains.

Each split is checked at the Gauss points of a deformed HEX8 at a fixed phase field: the stress,
the element tangent (as ``delta u_a . K . delta u_b / V = E_a : C : E_b`` for homogeneous
directions, against central differences of the NumPy stress), and the phase-field drive. Paths:
tension-dominated, compression-dominated and shear-dominated strains, and a heterogeneous
2 x 2 x 2 state with random displacements and phase field. Under hydrostatic tension both splits
give ``psi+ = K/2 (tr eps)^2`` and ``sigma = g K tr(eps) I``, the homogeneous AT2 bar: the staggered
run is checked against the same NumPy curve as the isotropic ``at2_miehe`` reference.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from _helpers import pf_family_rig as rig
from _helpers.tiny_hex8_mesh import hex8_box

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

E = 210.0
NU = 0.3
K = E / (3.0 * (1.0 - 2.0 * NU))
MU = E / (2.0 * (1.0 + NU))
LAM = K - 2.0 * MU / 3.0
KAPPA = 1.0e-6
PARAMS = {"model": "at2_miehe", "Gc": 2.7e-3, "ell": 1.0e-2, "kappa": KAPPA, "eta_d": 0.0}
I3 = np.eye(3)

PATHS = {
    "tension": np.array([[2.0, 0.3, 0.1], [0.3, 1.0, -0.2], [0.1, -0.2, 0.5]]) * 1e-3,
    "compression": np.array([[-2.0, 0.3, 0.1], [0.3, -1.0, -0.2], [0.1, -0.2, 0.4]]) * 1e-3,
    "shear": np.array([[0.1, 1.5, 0.0], [1.5, -0.05, 0.7], [0.0, 0.7, 0.02]]) * 1e-3,
}


def _g(d: float) -> float:
    return KAPPA + (1.0 - KAPPA) * (1.0 - d) ** 2


def _g_dev(d: float, beta: float) -> float:
    return KAPPA + (1.0 - KAPPA) * ((1.0 - d) ** 2) ** beta


def amor_stress(eps: np.ndarray, d: float, beta: float = 1.0) -> np.ndarray:
    tr = np.trace(eps)
    dev = eps - tr / 3.0 * I3
    vol = K * tr * I3
    return (_g(d) if tr > 0.0 else 1.0) * vol + _g_dev(d, beta) * 2.0 * MU * dev


def amor_drive(eps: np.ndarray, d: float, beta: float = 1.0) -> float:
    """``psi_traceful_open + (omega_dev'/omega') psi_traceless`` (``= psi+`` at beta = 1)."""
    tr = np.trace(eps)
    dev = eps - tr / 3.0 * I3
    omega = (1.0 - d) ** 2
    ratio = beta * omega ** (beta - 1.0)
    return 0.5 * K * max(tr, 0.0) ** 2 + ratio * MU * float(np.sum(dev * dev))


def miehe_stress(eps: np.ndarray, d: float, beta: float = 1.0) -> np.ndarray:
    del beta
    w, v = np.linalg.eigh(eps)
    tr = np.trace(eps)
    plus = (v * np.maximum(w, 0.0)) @ v.T
    minus = (v * np.minimum(w, 0.0)) @ v.T
    s_plus = LAM * max(tr, 0.0) * I3 + 2.0 * MU * plus
    s_minus = LAM * min(tr, 0.0) * I3 + 2.0 * MU * minus
    return _g(d) * s_plus + s_minus


def miehe_drive(eps: np.ndarray, d: float, beta: float = 1.0) -> float:
    del d, beta
    w = np.linalg.eigvalsh(eps)
    return 0.5 * LAM * max(np.trace(eps), 0.0) ** 2 + MU * float(np.sum(np.maximum(w, 0.0) ** 2))


SPLITS = {
    "modal_amor": (amor_stress, amor_drive),
    "spectral": (miehe_stress, miehe_drive),
}


def _basis() -> list[np.ndarray]:
    """Tensorial-Voigt unit directions (xx, yy, zz, xy, xz, yz) as symmetric tensors."""
    out = []
    for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
        e = np.zeros((3, 3))
        e[i, j] = e[j, i] = 1.0
        out.append(e)
    return out


def _fd_tangent(stress, eps, d, beta, h=1.0e-9) -> np.ndarray:
    basis = _basis()
    C = np.zeros((6, 6))
    for b, Eb in enumerate(basis):
        ds = (stress(eps + h * Eb, d, beta) - stress(eps - h * Eb, d, beta)) / (2.0 * h)
        for a, Ea in enumerate(basis):
            C[a, b] = float(np.sum(Ea * ds))
    return C


def _card(split: str, beta: float | None) -> dict:
    params = dict(PARAMS)
    if beta is not None:
        params["dev_degradation_beta"] = beta
    raw = rig.card(0, 0, split, params, E=E, nu=NU)
    raw["PF_model"]["mechanical_degradation"] = split
    return raw


def _raw(tmp_path, split: str, beta: float | None, dirichlet, n_steps=1) -> dict:
    raw = rig.config(tmp_path, [_card(split, beta)], dirichlet, pf_type=split, n_steps=n_steps)
    raw["allow_experimental"] = True
    return raw


def _evaluate(manager, u: np.ndarray, phi: np.ndarray):
    """Stress, strain, element tangents and drive of the integrator at prescribed ``u``, ``phi``."""
    import taichi as ti

    integrator = manager.strategy._pf_op.integrator
    manager.Displacement.from_numpy(u)
    manager.Phi.from_numpy(phi)
    manager.Force.fill(0.0)
    integrator.Calc_Inner_Force()
    integrator.Calc_Element_Stiffness()
    drive = ti.field(ti.f64, shape=manager.Stress.shape)
    integrator.drive_at_gp(drive)
    return (
        manager.Stress.to_numpy(),
        manager.Strain.to_numpy(),
        manager.Ktangent.to_numpy(),
        drive.to_numpy(),
    )


def _voigt(t: np.ndarray) -> np.ndarray:
    return np.array([t[0, 0], t[1, 1], t[2, 2], t[0, 1], t[0, 2], t[1, 2]])


def _tensor(voigt: np.ndarray) -> np.ndarray:
    xx, yy, zz, xy, xz, yz = voigt
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


@pytest.mark.parametrize("split", sorted(SPLITS))
def test_split_stress_tangent_and_drive_on_one_element(tmp_path, monkeypatch, split):
    stress_ref, drive_ref = SPLITS[split]
    beta = 1.6 if split == "modal_amor" else None
    b = 1.0 if beta is None else beta
    mesh = hex8_box((1, 1, 1), (1.0, 1.0, 1.0), {"x-": "x-"})
    raw = _raw(tmp_path, split, beta, [])
    manager = rig.build(raw, mesh, monkeypatch)
    manager.strategy.initialize()
    assert manager.Constit.mechanical_degradation == split

    x = mesh.XYZnp
    d0 = 0.37
    basis = _basis()
    for name, eps in PATHS.items():
        stress, _strain, Kt, drive = _evaluate(manager, x @ eps.T, np.full(mesh.Nnodes, d0))
        ref = stress_ref(eps, d0, b)
        scale = np.abs(ref).max()
        for gp in stress[0]:
            np.testing.assert_allclose(_tensor(gp), ref, rtol=0.0, atol=1e-12 * scale, err_msg=name)
        # E_a : C : E_b from the element tangent (V = 1) against the FD of the NumPy stress.
        # Ktangent rows follow the element's local vertex order (ICON), not the node numbering.
        x_local = x[mesh.El_dict["hexahedron"]["connectivity"][0]]
        du = [(x_local @ Ea.T).reshape(-1) for Ea in basis]
        C_fe = np.array([[du[a] @ Kt[0] @ du[c] for c in range(6)] for a in range(6)])
        C_ref = _fd_tangent(stress_ref, eps, d0, b)
        print(
            f"\n{split} {name}: stress {np.abs(stress[0] - _voigt(ref)).max() / scale:.1e}, "
            f"tangent {np.abs(C_fe - C_ref).max() / np.abs(C_ref).max():.1e}, "
            f"drive {abs(drive[0, 0] / drive_ref(eps, d0, b) - 1.0):.1e} (relative)"
        )
        np.testing.assert_allclose(
            C_fe, C_ref, rtol=0.0, atol=1e-6 * np.abs(C_ref).max(), err_msg=name
        )
        np.testing.assert_allclose(
            drive[0], drive_ref(eps, d0, b), rtol=1e-12, atol=0.0, err_msg=name
        )


def _hex8_shape(xi: np.ndarray) -> np.ndarray:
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
        ],
        dtype=float,
    )
    return np.prod(1.0 + corners * xi[None, :], axis=1) / 8.0


@pytest.mark.parametrize("split", sorted(SPLITS))
def test_split_stress_on_a_heterogeneous_state(tmp_path, monkeypatch, split):
    stress_ref, drive_ref = SPLITS[split]
    mesh = hex8_box((2, 2, 2), (1.0, 1.0, 1.0), {"x-": "x-"})
    raw = _raw(tmp_path, split, None, [rig.hydrostatic_dirichlet(0.0)[0]])
    manager = rig.build(raw, mesh, monkeypatch)
    manager.strategy.initialize()
    rng = np.random.default_rng(7)
    u = 2.0e-3 * rng.standard_normal(mesh.XYZnp.shape)
    phi = rng.uniform(0.0, 0.8, mesh.Nnodes)
    stress, strain, _Kt, drive = _evaluate(manager, u, phi)
    gps = np.asarray(manager.element.GPs.to_numpy())[:, :3]
    conn = mesh.El_dict["hexahedron"]["connectivity"]
    states = {"tension": 0, "compression": 0}
    for e in range(mesh.NELM):
        for g, xi in enumerate(gps):
            d = float(_hex8_shape(xi) @ phi[conn[e]])
            eps = _tensor(strain[e, g])
            states["tension" if np.trace(eps) > 0 else "compression"] += 1
            ref = stress_ref(eps, d)
            np.testing.assert_allclose(
                _tensor(stress[e, g]), ref, rtol=0.0, atol=1e-12 * np.abs(ref).max()
            )
            np.testing.assert_allclose(drive[e, g], drive_ref(eps, d), rtol=1e-12, atol=1e-30)
    assert min(states.values()) > 0  # both branches are exercised


@pytest.mark.parametrize("split", sorted(SPLITS))
def test_split_hydrostatic_tension_is_the_at2_bar(tmp_path, monkeypatch, split):
    """Under hydrostatic tension both splits are the homogeneous AT2 bar with modulus K."""
    gc_, ell = PARAMS["Gc"], PARAMS["ell"]
    theta_c = math.sqrt(gc_ / (3.0 * K * ell))
    n_steps, peak = 30, 10
    strain_end = (theta_c / 3.0) * n_steps / peak
    raw = _raw(tmp_path, split, None, rig.hydrostatic_dirichlet(strain_end), n_steps=n_steps)
    manager = rig.build(raw, rig.hydrostatic_cube(), monkeypatch)
    stress = np.asarray(rig.run_steps(manager, n_steps, rig.mean_stress))
    p = stress[:, :3].mean(axis=1)
    theta = 3.0 * strain_end * np.arange(1, n_steps + 1) / n_steps

    H = d = 0.0
    ref = []
    for th in theta:
        H = max(H, 0.5 * K * th * th)
        Hp = (1.0 - KAPPA) * H
        d = max(d, 2.0 * Hp / (gc_ / ell + 2.0 * Hp))
        ref.append(_g(d) * K * th)
    np.testing.assert_allclose(p, ref, rtol=1e-6, atol=0.0)
    assert int(np.argmax(p)) == peak - 1
