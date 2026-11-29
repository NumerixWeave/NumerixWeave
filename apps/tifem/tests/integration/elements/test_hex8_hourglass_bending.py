"""Stabilised one-point HEX8 in cantilever bending.

Tip deflection under an end shear load converges to the refined full-integration answer,
the stabilised element does not lock volumetrically at nu = 0.4999, and a manager-level
quasi-static solve reproduces a direct solve of the assembled stabilised operator.
"""

import numpy as np
import pytest
import scipy.sparse.linalg as spla
from _helpers.hourglass_hex8 import build_elastic_manager, elastic_config, host_stiffness
from _helpers.tiny_hex8_mesh import hex8_box

_LENGTH, _DEPTH = 10.0, 1.0


def _cantilever(k: int):
    """10k x k x k block on [0, 10] x [0, 1] x [0, 1], clamped at x = 0."""
    return hex8_box((10 * k, k, k), (_LENGTH, _DEPTH, _DEPTH), {"clamp": "x-", "tip": "x+"})


def _tip_deflection(k: int, kind: str, nu: float) -> float:
    """Mean tip z-deflection under a unit downward end load (consistent nodal weights)."""
    mesh = _cantilever(k)
    K = host_stiffness(mesh, kind, nu=nu)
    tip = mesh.point_sets["tip"]
    yz = np.rint(mesh.XYZnp[tip, 1:] / _DEPTH * k).astype(int)
    w = np.prod(np.where((yz == 0) | (yz == k), 0.5, 1.0), axis=1)
    w /= w.sum()
    f = np.zeros(3 * mesh.Nnodes)
    f[3 * tip + 2] = -w
    fixed = (3 * mesh.point_sets["clamp"][:, None] + np.arange(3)).ravel()
    free = np.setdiff1d(np.arange(3 * mesh.Nnodes), fixed)
    u = np.zeros(3 * mesh.Nnodes)
    u[free] = spla.spsolve(K[free][:, free].tocsc(), f[free])
    return float(w @ u[3 * tip + 2])


def test_tip_deflection_converges_to_the_refined_full_integration_answer():
    """Stabilised error falls under refinement and the stabilised/full gap shrinks toward zero."""
    reference = _tip_deflection(8, "full", 0.3)
    stab = np.array([_tip_deflection(k, "stabilised", 0.3) for k in (1, 2, 4)])
    full = np.array([_tip_deflection(k, "full", 0.3) for k in (1, 2, 4)])
    stab_error = np.abs(stab - reference) / abs(reference)
    gap = np.abs(stab - full) / np.abs(full)
    assert np.all(np.diff(stab_error) < 0.0), stab_error
    assert np.all(np.diff(gap) < 0.0), gap
    assert stab_error[-1] < 0.01 and gap[-1] < 0.05, (stab_error, gap)


def test_stabilised_element_does_not_lock_near_incompressibility():
    """At nu = 0.4999 the stabilised beam keeps its deflection while full integration locks."""
    ratio_stab = _tip_deflection(2, "stabilised", 0.4999) / _tip_deflection(2, "stabilised", 0.3)
    ratio_full = _tip_deflection(2, "full", 0.4999) / _tip_deflection(2, "full", 0.3)
    assert ratio_stab > 0.9, ratio_stab
    assert ratio_full < 0.5, ratio_full


def test_manager_solve_matches_a_direct_solve_of_the_stabilised_operator(tmp_path, monkeypatch):
    """UnifiedSimManager.solve_static on a prescribed tip deflection equals the host direct solve."""
    mesh = hex8_box((8, 2, 2), (8.0, 1.0, 1.0), {"clamp": "x-", "tip": "x+"})
    tip_uz = -1.0e-2
    dirichlet = [
        {"field": "displacement", "region": "clamp", "components": ["x", "y", "z"], "value": 0.0},
        {"field": "displacement", "region": "tip", "components": ["z"], "value": tip_uz},
    ]
    raw = elastic_config(tmp_path, "deviatoric_fluctuation", dirichlet)
    manager = build_elastic_manager(monkeypatch, mesh, raw)
    result = manager.solve_static(t=1.0)
    assert result.converged
    u_manager = manager.Displacement.to_numpy().reshape(-1)

    K = host_stiffness(mesh, "stabilised")
    clamp, tip = mesh.point_sets["clamp"], mesh.point_sets["tip"]
    fixed = np.concatenate([(3 * clamp[:, None] + np.arange(3)).ravel(), 3 * tip + 2])
    u = np.zeros(3 * mesh.Nnodes)
    u[3 * tip + 2] = tip_uz
    free = np.setdiff1d(np.arange(3 * mesh.Nnodes), fixed)
    u[free] = spla.spsolve(K[free][:, free].tocsc(), -(K[free][:, fixed] @ u[fixed]))
    assert np.abs(u_manager - u).max() <= 1e-8 * abs(tip_uz)

    integ = manager.strategy.components.fe_operators["mechanical"].integrator
    energies = integ.hourglass_energies()
    assert np.all(energies >= -1e-15 * energies.max())
    assert energies.sum() == pytest.approx(0.5 * u @ (K @ u), rel=1e-8)
