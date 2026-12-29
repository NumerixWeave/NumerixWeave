"""One ``LocalCZMDeviceSolver`` over several parameter slots.

A record whose voxels name their slot (``allocate_device_inputs(..., slots=True)``) must give
each voxel the result of a one-slot solver with that slot's stiffnesses and Chen card. The
operations per voxel are the same; only where the stiffness and the card come from changes
(a slot loaded at run time in place of slot 0), which can move the last bits under fast math,
so the comparison is at 1e-13 relative and the statuses and iteration counts must be equal.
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
    pull_device_result,
    upload_device_inputs,
    upload_slots,
    upload_strain,
)
from ticonstit.utils.elastic_tensor import isotropic_C4_from_Ev

CARDS = (
    {"t0n": 53.0, "t0t": 105.0, "GIc": 0.5, "GIIc": 0.9, "eta": 0.99},
    {"t0n": 31.0, "t0t": 64.0, "GIc": 0.2, "GIIc": 0.6, "eta": 0.8},
)
C_Y = (isotropic_C4_from_Ev(200000.0, 0.2), isotropic_C4_from_Ev(70000.0, 0.33))
C_M = (isotropic_C4_from_Ev(41000.0, 0.3), isotropic_C4_from_Ev(41000.0, 0.3))
N = 6
SLOTS = np.array([0, 1, 1, 0, 1, 0], dtype=np.int32)
NORMALS = np.array(
    [[0, 1, 0], [1, 0, 0], [0, 0, 1], [1, 0.5, 0.25], [0.3, -1, 0.2], [0, 0, -1]], dtype=float
)
NORMALS /= np.linalg.norm(NORMALS, axis=1, keepdims=True)
F_YARN = np.array([0.45, 0.62, 0.5, 0.55, 0.4, 0.7])
A_GAMMA = np.array([40.0, 25.0, 30.0, 35.0, 20.0, 45.0])


@pytest.fixture
def _ti_f64(taichi_initialized):
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    yield
    gc.collect()
    ti.reset()


def _run(solver, idx, *, slots):
    n = idx.size
    inputs = allocate_device_inputs(n, slots=slots)
    if slots:
        upload_slots(inputs, SLOTS[idx])
    out = allocate_device_state(n, diagnostics=False)
    eps_field = ti.field(ti.f64, shape=(n, 3, 3))
    z_acc = np.zeros(n)
    results = []
    for lam in (0.02, 0.06, 0.1, 0.05):
        eps = lam * np.stack([np.outer(v, v) + 0.2 * np.eye(3) for v in NORMALS[idx]])
        upload_device_inputs(
            inputs, NORMALS[idx], A_GAMMA[idx], F_YARN[idx], 1 - F_YARN[idx], z_acc
        )
        upload_strain(eps_field, eps)
        solver.solve(n, eps_field, inputs, out, use_q_cache=False)
        dev = pull_device_result(out, n)
        z_acc = np.asarray(dev.z, dtype=np.float64).copy()
        results.append(dev)
    return results


def test_slots_match_one_slot_solvers(_ti_f64):
    params = [resolve_chen2021_params(c) for c in CARDS]
    shared = LocalCZMDeviceSolver(np.stack(C_Y), np.stack(C_M), params)
    assert shared.n_slots == 2
    together = _run(shared, np.arange(N), slots=True)
    softened = 0.0
    for slot in (0, 1):
        idx = np.flatnonzero(slot == SLOTS)
        alone = _run(LocalCZMDeviceSolver(C_Y[slot], C_M[slot], params[slot]), idx, slots=False)
        for a, b in zip(together, alone, strict=True):
            np.testing.assert_array_equal(a.status[idx], b.status)
            np.testing.assert_array_equal(a.iterations[idx], b.iterations)
            assert np.all(b.status == STATUS_CONVERGED)
            for name in ("stress_bar", "C_alg_p2", "z", "q_l", "s", "t"):
                x, y = getattr(a, name)[idx], getattr(b, name)
                scale = max(float(np.max(np.abs(y))), 1e-300)
                assert np.max(np.abs(x - y)) <= 1e-13 * scale, name
            softened = max(softened, float(b.z.max()))
    assert softened > 0.1  # the cards differ where the interfaces damage


def test_slot_validation(_ti_f64):
    params = [resolve_chen2021_params(c) for c in CARDS]
    with pytest.raises(ValueError, match="2 stiffness slots need 2"):
        LocalCZMDeviceSolver(np.stack(C_Y), np.stack(C_M), params[:1])
    with pytest.raises(TypeError, match="one Chen2021HostParams"):
        LocalCZMDeviceSolver(C_Y[0], C_M[0], params)
    with pytest.raises(ValueError, match="scalar constituent laws only"):
        LocalCZMDeviceSolver(np.stack(C_Y), np.stack(C_M), params, split_yarn="modal_amor")
    with pytest.raises(ValueError, match="no slot field"):
        upload_slots(allocate_device_inputs(2), [0, 1])
