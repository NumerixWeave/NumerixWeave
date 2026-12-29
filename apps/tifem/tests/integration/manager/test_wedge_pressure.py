"""Pressure loads on 6-node wedge meshes through the real manager and strategies.

* quasi-statics: a block of distorted wedges with flat sides, on three symmetry planes, under
  pressure on both of its z faces (face sets of triangles, the top one written the other way
  round in the file) and on its x face (a node set of quadrilaterals). The stress is uniform
  to 1e-10 and equals the homogeneous solution of a load that follows the deformation, as
  HEX8's pressure does: ``sigma n0 = -p cof(F) n0`` on each loaded face;
* explicit dynamics: a free body of distorted wedges under a ramped pressure on a mixed face
  set. The momentum after every step equals the impulse of the pressure, the trapezoidal sum
  of ``-p`` times the current area vector of the loaded faces, computed here from the
  displacements alone.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
from _helpers import wedge_mesh as wm
from _helpers.law_package import install_elements

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

H = 1.0e-3
RHO = 7850.0
E_YOUNG = 200.0e9
NU = 0.3
LAME = E_YOUNG * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
MU = E_YOUNG / (2.0 * (1.0 + NU))
TABLE = "wedge6"
# Yield far above any stress of these tests.
ELASTIC_LAW = {
    "name": "Chaboche",
    "params": {
        "sigma0": 1.0e15,
        "Q": 100.0e6,
        "b": 10.0,
        "backstress": [{"C": 60.0e9, "gamma": 600.0}],
    },
}
N = (2, 2, 2)


def _card():
    return {
        "type": "Law",
        "Physical": {"rho": RHO},
        "Elastic": {"E": E_YOUNG, "nu": NU},
        "Law": deepcopy(ELASTIC_LAW),
    }


def _manager(raw):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(config=SimConfig(**raw))


def _number(i, j, k):
    return i + (N[0] + 1) * (j + (N[1] + 1) * k)


def _faces(side):
    """Faces of one side of the block of ``wedge_grid``, counter-clockwise seen from outside."""
    nx, ny, nz = N
    faces = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                p = [
                    _number(i, j, k),
                    _number(i + 1, j, k),
                    _number(i + 1, j + 1, k),
                    _number(i, j + 1, k),
                ]
                q = [
                    _number(i, j, k + 1),
                    _number(i + 1, j, k + 1),
                    _number(i + 1, j + 1, k + 1),
                    _number(i, j + 1, k + 1),
                ]
                if side == "z+" and k == nz - 1:
                    faces += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
                if side == "z-" and k == 0:
                    faces += [[p[0], p[2], p[1]], [p[0], p[3], p[2]]]
                if side == "x+" and i == nx - 1:
                    faces.append([p[1], p[2], q[2], q[1]])
                if side == "y-" and j == 0:
                    faces.append([p[0], p[1], q[1], q[0]])
    return faces


def _flat_sided_block(seed):
    """Distorted wedges whose sides stay on the planes of the block: the inner nodes move in
    every direction, the nodes of a side only in its plane."""
    nodes, wedges, labels = wm.wedge_grid(*N, h=H, perturb=0.25, seed=seed)
    for axis in range(3):
        for end in (0, N[axis]):
            nodes[labels[:, axis] == end, axis] = end * H
    assert wm.volume(nodes, wedges).min() > 0.0
    return nodes, wedges, labels


# -- quasi-statics --------------------------------------------------------------------------

P_QS = 2.0e8


def _homogeneous_stress(p):
    """``(sigma_xx, sigma_zz)`` of the homogeneous state: ``sigma_xx = -p (1+e_y)(1+e_z)`` and
    ``sigma_zz = -p (1+e_x)(1+e_y)`` with ``e = C^-1 sigma``, by fixed-point iteration."""
    sxx = szz = -p
    for _ in range(100):
        ex = (sxx - NU * szz) / E_YOUNG
        ey = -NU * (sxx + szz) / E_YOUNG
        ez = (szz - NU * sxx) / E_YOUNG
        sxx, szz = -p * (1 + ey) * (1 + ez), -p * (1 + ex) * (1 + ey)
    return sxx, szz


def test_a_block_under_pressure_on_opposite_faces_has_uniform_stress(tmp_path, monkeypatch):
    install_elements(tmp_path / "site", monkeypatch)
    nodes, wedges, labels = _flat_sided_block(seed=12)
    top = [f[::-1] for f in _faces("z+")]  # written inward: the reader must not trust it
    nsets = {
        "x0": np.flatnonzero(labels[:, 0] == 0),
        "y0": np.flatnonzero(labels[:, 1] == 0),
        "corner": [0],
        "x1": np.flatnonzero(labels[:, 0] == N[0]),
    }
    mesh = wm.write_inp(
        tmp_path / "block.inp",
        nodes,
        wedges,
        nsets=nsets,
        surfaces={"top": top, "bottom": _faces("z-")},
    )
    ramp = {"type": "tabular", "table": [[0.0, 0.0], [1.0, P_QS]]}
    raw = {
        "name": "wedge_pressure_qs",
        "allow_experimental": True,
        "mesh": {"file": str(mesh), "element_type": "wedge6", "table_element": TABLE, "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            }
        },
        "materials": [{"id": 0, "regions": [0], **_card()}],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "x0", "components": ["x"], "value": 0.0},
                {"field": "displacement", "region": "y0", "components": ["y"], "value": 0.0},
                {"field": "displacement", "region": "corner", "components": ["z"], "value": 0.0},
            ],
            "loads": [
                {"type": "pressure", "region": region, "value": ramp}
                for region in ("top", "bottom", "x1")
            ],
        },
        "solver": {
            "time": {"total": 1.0, "dt": 0.5, "n_steps": 2},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "gmres",
                "preconditioner": "diagonal",
                "rtol": 1.0e-14,
                "atol": 1.0e-9,
                "nk_krylov_maxiter": 400,
            },
        },
        "output": {
            "directory": str(tmp_path / "out"),
            "frequency": 1,
            "fields": ["stress"],
            "format": "npz",
        },
        "optimization": {"ti_type": "f64"},
    }
    manager = _manager(raw)
    strategy = manager.strategy
    strategy.initialize()
    for step in (1, 2):
        strategy._step_count = step
        result = strategy._advance()
        strategy._time = result.time
        assert result.converged
    stress = strategy._get_sim().Stress.to_numpy().reshape(-1, 6)
    sxx, szz = _homogeneous_stress(P_QS)
    expected = np.array([sxx, 0.0, szz, 0.0, 0.0, 0.0])
    spread = np.abs(stress - stress.mean(axis=0)).max() / P_QS
    error = np.abs(stress - expected).max() / P_QS
    reference_area = np.abs(np.array([-P_QS, 0, -P_QS, 0, 0, 0]) - expected).max() / P_QS
    print(
        f"RESULT quasi-static block: stress spread {spread:.3e}, against the follower solution "
        f"{error:.3e} (a load on the reference area would be off by {reference_area:.3e})"
    )
    assert spread <= 1e-10 and error <= 1e-10
    assert reference_area > 1e-4  # the check tells a follower load from a fixed one


# -- explicit dynamics ----------------------------------------------------------------------

P_EX = 5.0e7
T_RAMP = 2.0e-7


def _area_vectors(x, faces):
    """Area vector of every face: ``(x1 - x0) x (x2 - x0) / 2`` for a triangle, half the cross
    product of the diagonals for a bilinear quadrilateral, which is its exact area vector."""
    total = np.zeros(3)
    for f in faces:
        p = x[np.asarray(f)]
        if len(f) == 3:
            total += 0.5 * np.cross(p[1] - p[0], p[2] - p[0])
        else:
            total += 0.5 * np.cross(p[2] - p[0], p[3] - p[1])
    return total


def test_the_momentum_of_a_free_body_equals_the_impulse_of_the_pressure(tmp_path, monkeypatch):
    install_elements(tmp_path / "site", monkeypatch)
    nodes, wedges, _ = wm.wedge_grid(*N, h=H, perturb=0.2, seed=21)
    skin = _faces("z+") + _faces("x+") + _faces("y-")
    mesh = wm.write_inp(tmp_path / "body.inp", nodes, wedges, surfaces={"skin": skin})
    ramp = {"type": "tabular", "table": [[0.0, 0.0], [T_RAMP, P_EX], [1.0, P_EX]]}
    raw = {
        "name": "wedge_pressure_explicit",
        "allow_experimental": True,
        "mesh": {"file": str(mesh), "element_type": "wedge6", "table_element": TABLE, "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "explicit_dynamic",
                "geometric_stiffness": False,
            }
        },
        "materials": [{"id": 0, "regions": [0], **_card()}],
        "boundary_conditions": {
            "dirichlet": [],
            "loads": [{"type": "pressure", "region": "skin", "value": ramp}],
        },
        "solver": {
            "time": {"total": 1.0e-3, "dt": 1.0e-6, "cfl_factor": 0.8},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {
            "directory": str(tmp_path / "out"),
            "frequency": 10_000_000,
            "fields": [],
            "format": "npz",
        },
        "optimization": {"ti_type": "f64"},
    }
    manager = _manager(raw)
    strategy = manager.strategy
    strategy.initialize()
    sim = strategy._get_sim()
    mass = np.asarray(strategy._lumped_mass, float).reshape(-1, 3)
    x = sim.position.to_numpy()

    def pressure(t):
        return P_EX * min(t / T_RAMP, 1.0)

    def external(u, t):
        return -pressure(t) * _area_vectors(x + u, skin)

    impulse = np.zeros(3)
    force_before = external(sim.Displacement.to_numpy(), 0.0)
    time, worst = 0.0, 0.0
    for step in range(1, 201):
        strategy._step_count = step
        result = strategy._step()
        strategy._time = result.time
        force_after = external(sim.Displacement.to_numpy(), result.time)
        impulse += 0.5 * (result.time - time) * (force_before + force_after)
        force_before, time = force_after, result.time
        momentum = (mass * sim.Velocity.to_numpy()).sum(axis=0)
        worst = max(worst, np.abs(momentum - impulse).max() / np.abs(impulse).max())
    moved = np.abs(sim.Displacement.to_numpy()).max() / H
    print(
        f"RESULT explicit free body, 200 steps to t = {time:.3e} s: momentum against impulse "
        f"{worst:.3e}; largest displacement {moved:.3e} of the brick edge"
    )
    assert time > T_RAMP
    assert worst <= 1e-12
