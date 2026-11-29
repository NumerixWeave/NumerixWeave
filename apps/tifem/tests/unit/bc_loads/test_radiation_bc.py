"""RadiationBC assembles the Stefan-Boltzmann face flux and its linearised tangent.

Sign convention: ``f_ext`` is heat INTO the body (the thermal residual is ``K T - Q - f_ext``),
so a face hotter than ambient gets ``-q_rad A`` and ``d f_ext / dT = -h_rad A``.
"""

import numpy as np
import pytest
import taichi as ti

from tifem.bc_loads import RadiationBC
from tifem.bc_loads.radiation import STEFAN_BOLTZMANN

SIGMA = 5.670374419e-8  # CODATA 2018 [W/(m^2 K^4)]
QUAD_FACE = np.array([[0, 1, 2, 3, -1, -1, -1, -1]], dtype=np.int32)


def _unit_face_bc(emissivity, T_ambient):
    rad_bc = RadiationBC(n_faces=1)
    rad_bc.emissivity[0] = emissivity
    rad_bc.T_ambient[0] = T_ambient
    rad_bc.view_factor[0] = 1.0
    rad_bc.face_area[0] = 1.0
    rad_bc.bc_face_nodes.from_numpy(QUAD_FACE)
    return rad_bc


class _TemperatureState:
    def __init__(self, T):
        self.Temperature = ti.field(ti.f64, shape=4)
        self.Temperature.fill(T)


def test_stefan_boltzmann_constant():
    assert abs(STEFAN_BOLTZMANN - SIGMA) < 1e-15


def test_face_area_of_unit_square(taichi_initialized):
    rad_bc = RadiationBC(n_faces=1)
    position = ti.Vector.field(3, ti.f64, shape=4)
    position[0] = [0.0, 0.0, 0.0]
    position[1] = [1.0, 0.0, 0.0]
    position[2] = [1.0, 1.0, 0.0]
    position[3] = [0.0, 1.0, 0.0]
    rad_bc.bc_face_nodes.from_numpy(QUAD_FACE)

    rad_bc.compute_face_areas(position)

    assert abs(rad_bc.face_area[0] - 1.0) < 1e-6


def test_set_bc_faces_stores_per_face_data(taichi_initialized):
    rad_bc = RadiationBC()
    rad_bc.set_bc_faces(
        face_nodes=np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32),
        emissivity=np.array([0.8, 0.9]),
        T_ambient=np.array([300.0, 350.0]),
        view_factor=np.array([1.0, 0.8]),
    )

    assert rad_bc.n_faces == 2
    assert abs(rad_bc.emissivity[0] - 0.8) < 1e-10
    assert abs(rad_bc.emissivity[1] - 0.9) < 1e-10
    assert abs(rad_bc.T_ambient[0] - 300.0) < 1e-10
    assert abs(rad_bc.T_ambient[1] - 350.0) < 1e-10


def test_blackbody_flux_is_split_evenly_over_face_nodes(taichi_initialized):
    rad_bc = _unit_face_bc(emissivity=1.0, T_ambient=300.0)
    T = ti.field(ti.f64, shape=4)
    T.fill(500.0)
    fext = ti.field(ti.f64, shape=4)
    fext.fill(0.0)

    rad_bc._assemble_radiation_flux(T, fext)

    q_per_node = SIGMA * (500.0**4 - 300.0**4) / 4.0
    np.testing.assert_allclose(fext.to_numpy(), -q_per_node, rtol=1e-6)


def test_flux_at_equilibrium_temperature_balances_heat_input(taichi_initialized):
    Q, eps, T_inf = 1000.0, 0.8, 300.0
    T_eq = (T_inf**4 + Q / (eps * SIGMA)) ** 0.25
    rad_bc = _unit_face_bc(emissivity=eps, T_ambient=T_inf)
    T = ti.field(ti.f64, shape=4)
    T.fill(T_eq)
    fext = ti.field(ti.f64, shape=4)

    rad_bc._assemble_radiation_flux(T, fext)

    # The face loses Q: a heat input of -Q.
    assert abs(np.sum(fext.to_numpy()) + Q) / Q < 1e-6


def test_linearized_tangent_uses_4_eps_sigma_T3(taichi_initialized):
    rad_bc = _unit_face_bc(emissivity=0.8, T_ambient=300.0)
    assert rad_bc.contributes_tangent() is True
    T = ti.field(ti.f64, shape=4)
    T.fill(400.0)
    v = ti.field(ti.f64, shape=4)
    v.fill(1.0)
    out_y = ti.field(ti.f64, shape=4)
    out_y.fill(0.0)

    rad_bc._apply_linearized_tangent(T, v, out_y)

    h_rad = 4.0 * 0.8 * SIGMA * 400.0**3
    np.testing.assert_allclose(out_y.to_numpy(), -h_rad / 4.0, rtol=1e-6)


def test_assemble_fext_warns_and_honours_add_flag(taichi_initialized):
    rad_bc = _unit_face_bc(emissivity=1.0, T_ambient=300.0)
    state = _TemperatureState(400.0)
    q_per_node = SIGMA * (400.0**4 - 300.0**4) / 4.0
    fext = ti.field(ti.f64, shape=4)

    fext.fill(100.0)
    with pytest.warns(UserWarning, match=r"RadiationBC.*approximation"):
        rad_bc.assemble_fext(state, fext, add=False)
    np.testing.assert_allclose(fext.to_numpy(), -q_per_node, rtol=1e-6)

    fext.fill(10.0)
    rad_bc.assemble_fext(state, fext, add=True)
    np.testing.assert_allclose(fext.to_numpy(), 10.0 - q_per_node, rtol=1e-6)
