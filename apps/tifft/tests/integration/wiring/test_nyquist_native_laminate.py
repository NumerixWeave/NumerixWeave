"""Even-grid series laminate with single-voxel compliant layers: the ``nyquist``
convention lock.

The exact discrete solution is the harmonic (Reuss) stack
``<sigma_yy> = eps_yy N / s0`` with ``s0 = sum_j 1/M_j``. Pinning the per-axis
Nyquist wavenumber (``component`` / ``plane``) removes the ``(0, N/2, 0)`` mode
from the Green projection's range; the solve is then the constrained minimiser
``<sigma_yy> = eps_yy N / (s0 (1 - (s1/s0)^2))``, ``s1 = sum_j (-1)^j / M_j``,
with a period-2 checkerboard stress. ``native`` keeps the mode and recovers the
harmonic stack. Both closed forms are locked here.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import MaterialConfig, MechanicalSolverConfig
from tifft.Sim_managers.factories.grid_factory import GridMetadata
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.Sim_managers.factories.solver_factory import SolverFactory
from tifft.Sim_managers.layer_resolution import layer_errors
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
from tisolvers.utils.layout import Layout

N = 8
E_STIFF, E_SOFT, NU = 100.0, 1.0, 0.3
SOFT_LAYERS = (1, 5)  # same parity -> non-zero Nyquist content of the compliance
EPS_YY = 1.0e-3


def _constrained_modulus(E, nu):
    return E * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))


def _moduli():
    m = np.full(N, _constrained_modulus(E_STIFF, NU))
    for j in SOFT_LAYERS:
        m[j] = _constrained_modulus(E_SOFT, NU)
    return m


def _exact_and_pinned_moduli():
    inv = 1.0 / _moduli()
    s0 = float(inv.sum())
    s1 = float((inv * (-1.0) ** np.arange(N)).sum())
    exact = N / s0
    pinned = N / (s0 * (1.0 - (s1 / s0) ** 2))
    return exact, pinned, s1 / s0


def _materials():
    return [
        MaterialConfig.model_validate(
            {
                "id": 0,
                "type": "Elastic",
                "phase": "stiff",
                "Elastic": {"E": E_STIFF, "nu": NU, "rho": 1.0},
            }
        ),
        MaterialConfig.model_validate(
            {
                "id": 1,
                "type": "Elastic",
                "phase": "soft",
                "Elastic": {"E": E_SOFT, "nu": NU, "rho": 1.0},
            }
        ),
    ]


def _phases():
    phases = np.zeros((N, N, N), dtype=np.int32)
    for j in SOFT_LAYERS:
        phases[:, j, :] = 1
    return phases


def _bridge(nyquist, tmp_path):
    dims = (N, N, N)
    h = 1.0 / N
    grid = GridMetadata(dims=dims, spacing=(h, h, h), periodic=True)
    materials_cfg, phases = _materials(), _phases()
    materials = MaterialFactory.create(materials_cfg, ti_type=ti.f64)
    gops = GOps(dims, 2, h, freq="Rotated", ndim=3, default_fp=ti.f64, nyquist=nyquist)
    mech_cfg = MechanicalSolverConfig(
        type="implicit_stag", linear_solver="cg", preconditioner="none", rtol=1e-12, maxiter=2000
    )
    layout = Layout(ndim=3, dims=dims, kind="matrix", mat_dim=3)
    bundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64)
    return SimDataBridge(
        grid=grid,
        materials=materials,
        material_configs=materials_cfg,
        microstructure_phases=phases,
        gops=gops,
        mech_solver_bundle=bundle,
        fft_backend=None,
        ti_type=ti.f64,
        mech_solver_cfg=mech_cfg,
        damage_enabled=False,
        sim_name=f"nyquist_{nyquist}",
        output_folder=str(tmp_path),
        loading_fn=lambda _step: np.zeros((3, 3), dtype=np.float64),
    )


def _solve(nyquist, tmp_path):
    bridge = _bridge(nyquist, tmp_path)
    eps = np.zeros((3, 3), dtype=np.float64)
    eps[1, 1] = EPS_YY
    diag = bridge.mech_step(0, eps, 1.0)
    assert diag["converged"], diag
    stress = np.asarray(bridge.sim_data.stress.to_numpy(), dtype=np.float64)
    strain = np.asarray(bridge.sim_data.strain.to_numpy(), dtype=np.float64)
    np.testing.assert_allclose(strain.mean(axis=(0, 1, 2)), eps, atol=1e-15)
    profile = stress[:, :, :, 1, 1].mean(axis=(0, 2))
    return float(stress[:, :, :, 1, 1].mean()) / EPS_YY, profile


def test_fixture_has_nyquist_content():
    exact, pinned, s1_over_s0 = _exact_and_pinned_moduli()
    assert abs(s1_over_s0) > 0.9
    assert pinned / exact > 5.0


@pytest.mark.parametrize("nyquist", ["component", "plane"])
def test_pinned_conventions_solve_the_nyquist_constrained_problem(nyquist, tmp_path):
    """Pinned conventions: closed-form constrained minimiser + period-2 checkerboard."""
    exact, pinned, s1_over_s0 = _exact_and_pinned_moduli()
    e_fft, profile = _solve(nyquist, tmp_path)
    assert e_fft == pytest.approx(pinned, rel=1e-8)
    assert e_fft != pytest.approx(exact, rel=0.5)
    alt = (-1.0) ** np.arange(N)
    assert float((profile * alt).mean() / profile.mean()) == pytest.approx(-s1_over_s0, rel=1e-8)


def test_the_estimate_of_the_warning_is_the_error_of_the_solver(tmp_path):
    exact, pinned, _ = _exact_and_pinned_moduli()
    across_x, across_y, across_z = layer_errors(_phases(), _materials())
    assert across_y == pytest.approx(pinned / exact - 1.0, rel=1e-10)
    assert _solve("component", tmp_path)[0] / exact - 1.0 == pytest.approx(across_y, rel=1e-7)
    # Every plane normal to x or z is the same.
    assert max(across_x, across_z) < 1e-12


def test_native_recovers_harmonic_laminate(tmp_path):
    """``native`` keeps the (0, N/2, 0) mode: exact Reuss stack, constant traction."""
    exact, _pinned, _ = _exact_and_pinned_moduli()
    e_fft, profile = _solve("native", tmp_path)
    assert e_fft == pytest.approx(exact, rel=1e-8)
    np.testing.assert_allclose(profile, profile.mean(), rtol=1e-8)
