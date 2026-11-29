"""Forward-Euler damage on a compressed total-Lagrangian mesh: the reference limit stays stable.

``PF_R`` and the lumped damage mass are assembled on the reference configuration, so the
damage operator ``M^-1 K`` of a mesh compressed to ``h / h0 = 0.25`` is the reference one and
the reference diffusion limit (no ``(h / h0)^2`` factor) keeps the sweep stable. The checks:

* ``lambda_max(M^-1 K)``, assembled column by column from ``PF_R`` on unit vectors, is equal on
  the reference and the compressed mesh;
* the deformed-mesh CFL check leaves the base step at the reference diffusion limit, and the
  strategy's step satisfies ``dt lambda_max <= 2 cfl``;
* 300 sweeps at that step from a uniform phase plus the highest mode stay bounded (the mode
  never grows) and equal the sweeps on the undeformed mesh;
* one sweep equals ``max(phi - dt K phi / m, phi)`` with the assembled ``K``, and without the
  irreversibility bound (which halts any growth at a fixed point) the highest mode of that
  linear step decays at the strategy's dt and grows above ``2 / lambda_max``.

The spall model is AT2 with no drive (compression gives no tensile volumetric energy), so
``R = K phi`` is linear.
"""

from __future__ import annotations

import numpy as np
import pytest
import yaml
from _helpers.tiny_hex8_mesh import hex8_box

from tifem.Sim_managers.strategies._pf_helper import SPALL
from tifem.Sim_managers.unified_manager import UnifiedSimManager

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

_N = (3, 3, 4)  # HEX8 elements, unit cubes
_STRETCH = 0.25  # compressed height / reference height along z
_ETA, _GC, _ELL = 2.0e-4, 0.5, 2.0  # [s], [J/m^2], [m]
_CFL = 0.5


def _write_box(directory):
    mesh = hex8_box(_N, tuple(float(n) for n in _N), {})
    lines = ["*NODE"]
    lines.extend(f"{i}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(mesh.XYZnp, 1))
    lines.append("*ELEMENT, TYPE=C3D8")
    for i, conn in enumerate(mesh.get_connectivity_per_type()[0], 1):
        lines.append(", ".join(map(str, (i, *(conn + 1)))))
    lines.extend(("*ELSET, ELSET=0", ", ".join(str(i + 1) for i in range(mesh.NELM))))
    path = directory / "box.inp"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _manager(directory):
    directory.mkdir()
    pf = {
        "model": "canonical",
        "Gc": _GC,
        "ell": _ELL,
        "kappa": 1.0e-8,
        "xi": 0.0,
        "m": 2.0,
        "a1": 2.0,
        "a2": -0.5,
        "a3": 0.0,
        "eta_d": 0.0,
        "c_alpha": 2.0,
    }
    raw = {
        "name": "forward_euler_deformed_mesh",
        "mesh": {"file": str(_write_box(directory)), "element_type": "hex8"},
        "physics": {
            "mechanics": {"analysis_type": "explicit_dynamic", "formulation": "total_lagrangian"},
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "pf_type": "spall",
                "solver_approach": "explicit",
                "pf_viscosity": _ETA,
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "JohnsonCook",
                "Physical": {"rho": 7850.0, "cp": 450.0, "taylor_quinney": 0.9},
                "Elastic": {"E": 210.0e9, "nu": 0.3},
                "Plastic": {
                    "A": 792.0e6,
                    "B": 510.0e6,
                    "n": 0.26,
                    "C": 0.014,
                    "m": 1.03,
                    "edot0": 1.0,
                    "T_ref": 293.0,
                    "T_melt": 1793.0,
                },
                "PF_model": {"pf_type": "spall", "params": pf},
            }
        ],
        "boundary_conditions": {
            "dirichlet": [{"field": "displacement", "region": "all", "value": 0.0}]
        },
        "solver": {
            "time": {"total": 1.0, "dt": "auto", "cfl_factor": _CFL},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "optimization": {"ti_type": "f64"},
        "output": {"directory": str(directory / "out"), "format": "npz", "fields": []},
    }
    path = directory / "model.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    sim = UnifiedSimManager(config_path=path)
    sim.strategy.initialize()
    return sim


def _set_displacement(sim, stretch):
    """Uniaxial compression along z (lateral faces held): node z -> stretch * z."""
    X = sim.position.to_numpy()
    u = np.zeros_like(X)
    u[:, 2] = (stretch - 1.0) * X[:, 2]
    sim.Displacement.from_numpy(u)


def _set_phase(sim, phi):
    sim.Phi.from_numpy(phi)
    if sim.Phi0 is not sim.Phi:
        sim.Phi0.from_numpy(phi)


def _residual(sim, phi):
    _set_phase(sim, phi)
    sim.strategy._pf_op.assemble_residual(x=None, state=None, out_r=None)
    return sim.Force_phi.to_numpy().copy()


def _damage_operator(sim):
    """``(K, m)``: ``K`` from ``PF_R`` on unit vectors (``R = K phi``), ``m`` the lumped mass."""
    n = sim.Phi.shape[0]
    assert np.all(_residual(sim, np.zeros(n)) == 0.0)  # no drive: R is linear in phi
    K = np.stack([_residual(sim, np.eye(n)[j]) for j in range(n)], axis=1)
    return K, sim.Mass_phi.to_numpy().copy()


def _highest_mode(K, m):
    """Largest eigenvalue of ``M^-1 K`` and its eigenvector (max-abs 1), via ``M^-1/2 K M^-1/2``."""
    scale = 1.0 / np.sqrt(m)
    lam, vec = np.linalg.eigh(0.5 * (K + K.T) * np.outer(scale, scale))
    v = vec[:, -1] * scale
    return lam[-1], v / np.abs(v).max()


def _sweeps(sim, phi0, dt, n):
    _set_phase(sim, phi0)
    sim.strategy._dt = dt
    for _ in range(n):
        sim.strategy._forward_euler_damage(SPALL)
    return sim.Phi.to_numpy().copy()


def test_reference_diffusion_limit_is_stable_on_a_compressed_mesh(tmp_path, monkeypatch):
    sim = _manager(tmp_path / "model")
    strategy = sim.strategy

    _set_displacement(sim, 1.0)
    K_ref, m_ref = _damage_operator(sim)
    lam_ref, mode = _highest_mode(K_ref, m_ref)
    _set_displacement(sim, _STRETCH)
    K_cmp, m_cmp = _damage_operator(sim)
    lam_cmp, _ = _highest_mode(K_cmp, m_cmp)
    np.testing.assert_allclose(K_cmp, K_ref, rtol=1e-10, atol=1e-10 * np.abs(K_ref).max())
    np.testing.assert_allclose(m_cmp, m_ref, rtol=1e-10)
    assert lam_cmp == pytest.approx(lam_ref, rel=1e-10)

    # The deformed-mesh check sees h / h0 = 0.25 and keeps the reference diffusion limit.
    dt_damage0 = strategy._cfl_dt_damage0
    assert strategy._dt_base == pytest.approx(dt_damage0, rel=1e-12)
    strategy._step_count = 10
    strategy._refresh_deformed_cfl()
    assert strategy._cfl_last.ratio == pytest.approx(_STRETCH, rel=1e-10)
    assert strategy._cfl_last.dt_mech > dt_damage0
    assert strategy._dt_base == pytest.approx(dt_damage0, rel=1e-12)
    _residual(sim, 0.5 * np.ones(sim.Phi.shape[0]))  # fresh reaction tangent (AT2 floor 2 s)
    (driver,) = strategy._reaction_drivers
    driver.read_k2()
    dt = strategy._reaction_limited_dt()
    assert dt <= dt_damage0
    assert dt * lam_cmp <= 2.0 * _CFL * (1.0 + 1e-12)

    phi0 = 0.5 + 0.1 * mode
    monkeypatch.setattr(strategy, "_damage_substeps", lambda tag: 1)
    phi = _sweeps(sim, phi0, dt, 300)
    assert np.all(np.isfinite(phi))
    assert phi.max() <= phi0.max() + 1e-12  # the highest mode never grows
    assert phi.max() - phi.min() <= phi0.max() - phi0.min() + 1e-12
    _set_displacement(sim, 1.0)
    np.testing.assert_allclose(_sweeps(sim, phi0, dt, 300), phi, rtol=0.0, atol=1e-12)

    # The sweep is the forward-Euler step of M phi' = -K phi under the irreversibility bound.
    _set_displacement(sim, _STRETCH)
    expected = np.clip(np.maximum(phi0 - dt * (K_cmp @ phi0) / m_cmp, phi0), 0.0, 1.0)
    np.testing.assert_allclose(_sweeps(sim, phi0, dt, 1), expected, rtol=0.0, atol=1e-12)

    # Without the bound (which caps any growth of phi at a fixed point), the highest mode of
    # the linear step decays at the strategy's dt and grows above 2 / lambda_max: the
    # independent check that this dt is inside the stability limit, not just below a bound.
    def amplitude(step_dt, n):
        x = mode.copy()
        for _ in range(n):
            x = x - step_dt * (K_cmp @ x) / m_cmp
        return np.abs(x).max()

    assert amplitude(dt, 300) < 1.0
    assert amplitude(2.5 / lam_cmp, 40) > 10.0
