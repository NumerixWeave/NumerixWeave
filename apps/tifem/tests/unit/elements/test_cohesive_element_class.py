"""CohesiveElements bilinear traction-separation law (2-D, f32): penalty response, damage, energy, assembly.

Reference: Park & Paulino (2011), cohesive zone models review.
"""

import gc

import numpy as np
import pytest
import taichi as ti

from tifem.Elements.CohesiveElements import CohesiveElements, CohesiveElementsOptimized

SIGMA_MAX = 50e6  # Pa
G_IC = 200.0  # J/m^2
G_IIC = 600.0  # J/m^2
K_PENALTY = 1e9  # Pa/m
DELTA_N_F = 2.0 * G_IC / SIGMA_MAX  # final normal separation


@pytest.fixture
def f32_cpu():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    yield
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


def _cohesive(n_elements=1, n_gauss_points=2, mode_ii=G_IC, cls=CohesiveElements, **kwargs):
    coh = cls(n_elements=n_elements, n_gauss_points=n_gauss_points, **kwargs)
    coh.set_material(
        sigma_max_n=SIGMA_MAX,
        sigma_max_t=SIGMA_MAX,
        G_IC=G_IC,
        G_IIC=mode_ii,
        K_penalty=K_PENALTY,
    )
    return coh


class _UnitElement:
    """One unit-length 2-D cohesive element: bottom nodes 0,1 fixed, top nodes 2,3 opened."""

    def __init__(self, cohesive):
        self.coh = cohesive
        self.x = ti.Vector.field(2, dtype=ti.f32, shape=4)
        self.u = ti.Vector.field(2, dtype=ti.f32, shape=4)
        self.f = ti.Vector.field(2, dtype=ti.f32, shape=4)
        for i, xy in enumerate([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 0.0]]):
            self.x[i] = xy
        cohesive.set_connectivity(np.array([[0, 1, 2, 3]], dtype=np.int32))

    def open(self, delta):
        """Apply normal opening delta; return the total top-node normal force."""
        self.u[2] = [0.0, delta]
        self.u[3] = [0.0, delta]
        self.f.fill(0.0)
        self.coh.compute_internal_forces(self.x, self.u, self.f)
        return self.f[2][1] + self.f[3][1], self.f[0][1] + self.f[1][1]


def test_small_opening_follows_penalty_stiffness_without_damage(f32_cpu):
    el = _UnitElement(_cohesive(mode_ii=G_IIC))
    K_n = max(K_PENALTY, SIGMA_MAX / (0.25 * DELTA_N_F))  # stiffness the bilinear law enforces
    delta = 0.1 * SIGMA_MAX / K_n

    top, bottom = el.open(delta)

    assert np.isclose(top, K_n * delta, rtol=0.01)
    assert np.isclose(top + bottom, 0.0, atol=1e-6)
    assert np.all(el.coh.get_damage_field() < 1e-6)


def test_damage_grows_monotonically_to_complete_failure_with_vanishing_traction(f32_cpu):
    el = _UnitElement(_cohesive(n_gauss_points=1))
    damages = []
    for delta in np.linspace(0.0, 2.0 * DELTA_N_F, 100):
        top, _bottom = el.open(delta)
        damages.append(el.coh.get_damage_field()[0, 0])
    damages = np.array(damages)

    assert damages[0] < 1e-6
    assert np.all(np.diff(damages) >= -1e-10)
    assert damages[-1] > 0.99
    assert abs(top) < 1e3


def test_dissipated_work_equals_fracture_energy(f32_cpu):
    el = _UnitElement(_cohesive())
    work, prev_delta, prev_force = 0.0, 0.0, 0.0
    for delta in np.linspace(0.0, 1.2 * DELTA_N_F, 200):
        force, _bottom = el.open(delta)
        work += 0.5 * (force + prev_force) * (delta - prev_delta)
        prev_delta, prev_force = delta, force

    assert np.isclose(work, G_IC * 1.0, rtol=0.10)


def test_compression_causes_no_damage(f32_cpu):
    el = _UnitElement(_cohesive(mode_ii=G_IIC))
    el.open(-0.01)
    assert np.all(el.coh.get_damage_field() < 1e-10)


def test_reset_state_clears_damage_and_max_separation(f32_cpu):
    el = _UnitElement(_cohesive(mode_ii=G_IIC))
    el.open(0.1)
    assert np.any(el.coh.get_damage_field() > 0.0)

    el.coh.reset_state()

    assert np.all(el.coh.get_damage_field() == 0.0)
    assert np.all(el.coh.get_max_separation_field() == 0.0)


def test_symmetric_neighbours_get_symmetric_forces(f32_cpu):
    coh = _cohesive(n_elements=2, mode_ii=G_IIC)
    x = ti.Vector.field(2, dtype=ti.f32, shape=6)
    u = ti.Vector.field(2, dtype=ti.f32, shape=6)
    f = ti.Vector.field(2, dtype=ti.f32, shape=6)
    for i, xy in enumerate([[0, 0], [1, 0], [1, 0], [0, 0], [2, 0], [2, 0]]):
        x[i] = xy
    for i in (2, 3, 5):
        u[i] = [0.0, 0.01]
    coh.set_connectivity(np.array([[0, 1, 2, 3], [1, 4, 5, 2]], dtype=np.int32))

    f.fill(0.0)
    coh.compute_internal_forces(x, u, f)

    np.testing.assert_allclose(f[0].to_numpy(), f[4].to_numpy(), rtol=1e-6)
    np.testing.assert_allclose(f[3].to_numpy(), f[5].to_numpy(), rtol=1e-6)


def _strip_of_elements(n, height):
    x = ti.Vector.field(2, dtype=ti.f32, shape=4 * n)
    u = ti.Vector.field(2, dtype=ti.f32, shape=4 * n)
    for i in range(n):
        x[4 * i + 0] = [float(i), 0.0]
        x[4 * i + 1] = [float(i + 1), 0.0]
        x[4 * i + 2] = [float(i + 1), height]
        x[4 * i + 3] = [float(i), height]
        u[4 * i + 2] = [0.0, 0.01]
        u[4 * i + 3] = [0.0, 0.01]
    connectivity = np.arange(4 * n, dtype=np.int32).reshape(n, 4)
    return x, u, connectivity


def _forces(coh, x, u, connectivity):
    coh.set_connectivity(connectivity)
    f = ti.Vector.field(2, dtype=ti.f32, shape=x.shape[0])
    f.fill(0.0)
    coh.compute_internal_forces(x, u, f)
    return f.to_numpy()


def test_colored_assembly_matches_standard_assembly(f32_cpu):
    x, u, connectivity = _strip_of_elements(4, height=1.0)
    standard = _forces(_cohesive(n_elements=4, mode_ii=G_IIC), x, u, connectivity)

    optimized = _cohesive(n_elements=4, mode_ii=G_IIC, cls=CohesiveElementsOptimized, n_colors=2)
    optimized.set_color_offsets(np.array([0, 2, 4], dtype=np.int32))
    colored = _forces(optimized, x, u, connectivity)

    np.testing.assert_allclose(standard, colored, rtol=1e-6, atol=1e-10)


@pytest.mark.gpu
def test_gpu_matches_cpu():
    gc.collect()
    ti.reset()
    try:
        gc.collect()
        ti.init(arch=ti.gpu, default_fp=ti.f32)
    except Exception:
        pytest.skip("GPU not available")
    finally:
        gc.collect()
        ti.reset()

    results = []
    try:
        for arch in (ti.cpu, ti.gpu):
            gc.collect()
            ti.reset()
            ti.init(arch=arch, default_fp=ti.f32)
            x, u, connectivity = _strip_of_elements(10, height=0.0)
            results.append(_forces(_cohesive(n_elements=10, mode_ii=G_IIC), x, u, connectivity))
    finally:
        gc.collect()
        ti.reset()
        ti.init(default_fp=ti.f64, arch=ti.cpu)

    np.testing.assert_allclose(results[0], results[1], rtol=1e-5, atol=1e-10)
