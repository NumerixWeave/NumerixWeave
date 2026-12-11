"""Up-front allocation of the device local-CZM record gives the lazily allocated result.

``allocate_device_inputs(..., fill_defaults=False)`` and
``LocalCZMDeviceSolver(..., scratch_voxels=n)`` let a caller allocate every field before its first kernel launch. The solve must then be
bitwise identical to the default path, which fills the defaults on allocation and allocates
the scratch on the first solve, and must reuse the scratch it was given.
"""

import gc

import numpy as np
import pytest
import taichi as ti

from ticonstit.CohesiveChen2021 import resolve_chen2021_params
from ticonstit.CompositeLocalCZM_ti import (
    STATUS_CONVERGED,
    LocalCZMDeviceSolver,
    allocate_device_inputs,
    allocate_device_state,
    fill_device_input_defaults,
    pull_device_result,
    upload_device_inputs,
    upload_strain,
)
from ticonstit.utils.elastic_tensor import isotropic_C4_from_Ev

PARAMS = {"t0n": 53.0, "t0t": 105.0, "GIc": 0.5, "GIIc": 0.9, "eta": 0.99}
C_YARN = isotropic_C4_from_Ev(200000.0, 0.2)
C_MATRIX = isotropic_C4_from_Ev(41000.0, 0.3)
NORMALS = np.array([[0.0, 1.0, 0.0], [1.0, 0.5, 0.25] / np.linalg.norm([1.0, 0.5, 0.25])])
F_YARN = np.array([0.45, 0.62])
A_GAMMA = np.array([40.0, 25.0])


@pytest.fixture
def _ti_f64(taichi_initialized, bit_identity_init_kwargs):
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **bit_identity_init_kwargs)
    yield
    gc.collect()
    ti.reset()


def _solve_path(*, up_front: bool):
    params = resolve_chen2021_params(PARAMS)
    inputs = allocate_device_inputs(2, fill_defaults=not up_front)
    out = allocate_device_state(2, diagnostics=False)
    eps_field = ti.field(ti.f64, shape=(2, 3, 3))
    solver = LocalCZMDeviceSolver(C_YARN, C_MATRIX, params, scratch_voxels=2 if up_front else None)
    if up_front:
        blocks = solver._blocks
        assert solver._blocks_capacity == 2
        fill_device_input_defaults(inputs)
    results = []
    z_acc = np.zeros(2)
    for lam in (0.02, 0.06, 0.1, 0.05):
        eps = lam * np.stack([np.outer(n, n) for n in NORMALS])
        upload_device_inputs(inputs, NORMALS, A_GAMMA, F_YARN, 1.0 - F_YARN, z_acc)
        upload_strain(eps_field, eps)
        solver.solve(2, eps_field, inputs, out, use_q_cache=False)
        dev = pull_device_result(out, 2)
        assert np.all(dev.status == STATUS_CONVERGED), dev.status
        z_acc = np.asarray(dev.z, dtype=np.float64).copy()
        results.append((dev.stress_bar.copy(), dev.z.copy(), dev.C_alg_p2.copy()))
    if up_front:
        assert solver._blocks is blocks  # the solve reused the up-front scratch
    return results


def test_up_front_allocation_is_bitwise_identical_to_lazy(_ti_f64, bit_identity_init_kwargs):
    lazy = _solve_path(up_front=False)
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **bit_identity_init_kwargs)
    up_front = _solve_path(up_front=True)
    assert lazy[-2][1].max() > 0.5  # the path softens
    for a, b in zip(lazy, up_front, strict=True):
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)


def test_inputs_without_defaults_are_filled_on_request(_ti_f64):
    inputs = allocate_device_inputs(3, fill_defaults=False)
    fill_device_input_defaults(inputs)
    np.testing.assert_array_equal(inputs.g_yarn.to_numpy(), np.ones(3))
    np.testing.assert_array_equal(inputs.g_matrix.to_numpy(), np.ones(3))
    np.testing.assert_array_equal(inputs.dg_yarn.to_numpy(), np.zeros(3))
    np.testing.assert_array_equal(inputs.dg_matrix.to_numpy(), np.zeros(3))


def test_allocate_scratch_keeps_a_larger_scratch(_ti_f64):
    solver = LocalCZMDeviceSolver(C_YARN, C_MATRIX, resolve_chen2021_params(PARAMS))
    solver.allocate_scratch(5)
    blocks = solver._blocks
    solver.allocate_scratch(3)
    assert solver._blocks is blocks and solver._blocks_capacity == 5
