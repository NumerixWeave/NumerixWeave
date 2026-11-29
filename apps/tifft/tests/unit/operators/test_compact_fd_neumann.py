"""``build_compact_fd_neumann``: the restricted compact FD Neumann Laplacian on an
active voxel set -- kernel, symmetry, periodic wraps, isolated-voxel policy and
second-order accuracy on a strip.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi objects below.

import gc
import math
import os

import numpy as np
import pytest
import taichi as ti

from tifft.Operators.compact_fd_neumann import (
    build_compact_fd_neumann,
    connected_components,
    edge_masks,
)

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

DIMS = (6, 5, 4)
H = (0.5, 0.25, 1.0)
PER = (True, True, True)


@pytest.fixture(autouse=True)
def _ti():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    yield


def _rng(seed=0):
    return np.random.default_rng(seed)


def _two_blobs():
    """Two disconnected active blobs (a 2x2x2 cube and a separate 3-voxel line)."""
    act = np.zeros(DIMS, dtype=bool)
    act[0:2, 0:2, 0:2] = True
    act[4, 3, 0:3] = True
    return act


def _field(n):
    return ti.field(ti.f64, shape=(n,))


def _apply(op, x_np):
    x, y = _field(op.ndof), _field(op.ndof)
    x.from_numpy(np.asarray(x_np, dtype=np.float64))
    op.apply(y, x)
    return y.to_numpy()


def test_dof_map_covers_exactly_the_active_set_and_inactive_is_minus_one():
    act = _two_blobs()
    op = build_compact_fd_neumann(act, spacing=H, periodic=PER, q=1.0)
    v2d = op.voxel_to_dof.to_numpy()
    assert op.ndof == int(act.sum()) == op.coverage.n_active
    assert np.all(v2d[~act] == -1)
    assert sorted(v2d[act].tolist()) == list(range(op.ndof))
    flat = op.dof_to_flat.to_numpy()
    assert np.array_equal(np.sort(flat), np.flatnonzero(act.reshape(-1)))


def test_constant_per_connected_component_is_in_the_kernel():
    act = _two_blobs()
    labels = connected_components(act, PER)
    assert labels.max() == 1 and np.all(labels[~act] == -1)
    op = build_compact_fd_neumann(
        act, spacing=H, periodic=PER, q=_rng(1).uniform(0.5, 2.0, act.sum())
    )
    flat = op.dof_to_flat.to_numpy()
    x = np.where(labels.reshape(-1)[flat] == 0, 3.0, -7.0)  # different constant per component
    y = _apply(op, x)
    assert np.abs(y).max() < 1e-14
    # a non-constant field is NOT in the kernel
    assert np.abs(_apply(op, _rng(2).normal(size=op.ndof))).max() > 1e-3


def test_flux_free_symmetric_psd_and_matches_dense_assembly():
    rng = _rng(3)
    act = rng.random(DIMS) < 0.6
    act[0, 0, 0] = True
    # remove isolated voxels so the default policy accepts the set
    op = build_compact_fd_neumann(act, spacing=H, periodic=PER, q=1.0, isolated_voxels="local_only")
    K = op.dense()
    x = rng.normal(size=op.ndof)
    y = _apply(op, x)
    np.testing.assert_allclose(y, K @ x, rtol=1e-13, atol=1e-13)
    assert abs(y.sum()) < 1e-12 * np.abs(y).max()  # flux-free
    np.testing.assert_allclose(K, K.T, rtol=0, atol=1e-14)
    ev = np.linalg.eigvalsh(K)
    assert ev.min() > -1e-12 * ev.max()
    # apply_add accumulates onto an existing vector
    y0 = _field(op.ndof)
    y0.from_numpy(np.full(op.ndof, 2.5))
    xf = _field(op.ndof)
    xf.from_numpy(x)
    op.apply_add(y0, xf)
    np.testing.assert_allclose(y0.to_numpy(), 2.5 + y, rtol=1e-13, atol=1e-13)
    # Gershgorin bound dominates the spectral radius
    assert op.row_sum_bound() >= ev.max() * (1 - 1e-12)


def test_variable_q_uses_the_arithmetic_support_mean():
    rng = _rng(4)
    act = np.zeros(DIMS, dtype=bool)
    act[1:4, 1:4, 1:3] = True
    q = rng.uniform(0.1, 3.0, int(act.sum()))
    op = build_compact_fd_neumann(act, spacing=H, periodic=PER, q=q)
    K = op.dense()
    v2d = op.voxel_to_dof.to_numpy()
    # pick one interior edge along x and check its weight is (q_I + q_J)/2 / hx^2
    dI, dJ = int(v2d[1, 2, 1]), int(v2d[2, 2, 1])
    assert K[dI, dJ] == pytest.approx(-0.5 * (q[dI] + q[dJ]) / H[0] ** 2, rel=1e-14)
    # diagonal = sum of incident edge weights
    assert K[dI, dI] == pytest.approx(-K[dI].sum() + K[dI, dI], rel=1e-12)
    assert abs(K[dI].sum()) < 1e-12


def test_periodic_wraps_couple_only_active_to_active():
    act = np.zeros(DIMS, dtype=bool)
    act[0, :, :] = True  # slab at x = 0
    act[DIMS[0] - 1, :, :] = True  # slab at x = n-1: touches x = 0 across the face
    op_per = build_compact_fd_neumann(act, spacing=H, periodic=PER, q=1.0)
    K = op_per.dense()
    v2d = op_per.voxel_to_dof.to_numpy()
    a, b = int(v2d[0, 2, 2]), int(v2d[DIMS[0] - 1, 2, 2])
    assert K[a, b] == pytest.approx(-1.0 / H[0] ** 2)  # coupled exactly as adjacent
    # the two slabs are ONE component through the wrap
    assert connected_components(act, PER).max() == 0
    # same geometry, x not periodic: no wrap edge, two components
    op_np = build_compact_fd_neumann(act, spacing=H, periodic=(False, True, True), q=1.0)
    assert op_np.dense()[a, b] == 0.0
    assert connected_components(act, (False, True, True)).max() == 1
    # a slab away from the face never couples through the wrap
    act2 = np.zeros(DIMS, dtype=bool)
    act2[1, :, :] = True
    act2[DIMS[0] - 2, :, :] = True
    op2 = build_compact_fd_neumann(act2, spacing=H, periodic=PER, q=1.0)
    v2 = op2.voxel_to_dof.to_numpy()
    assert op2.dense()[int(v2[1, 2, 2]), int(v2[DIMS[0] - 2, 2, 2])] == 0.0
    # edge counting: the wrap edge exists only on the periodic axis
    assert edge_masks(act, PER)[0].sum() == DIMS[1] * DIMS[2]
    assert edge_masks(act, (False, True, True))[0].sum() == 0


def test_isolated_voxels_fail_closed_unless_opted_in_and_are_reported():
    act = _two_blobs()
    act[3, 0, 3] = True  # an isolated voxel (no active neighbour, also across wraps)
    with pytest.raises(ValueError, match="isolated"):
        build_compact_fd_neumann(act, spacing=H, periodic=PER, q=1.0)
    op = build_compact_fd_neumann(act, spacing=H, periodic=PER, q=1.0, isolated_voxels="local_only")
    rep = op.coverage
    assert rep.n_isolated == 1 and rep.policy == "local_only"
    assert rep.isolated_flat_indices == (int(np.ravel_multi_index((3, 0, 3), DIMS)),)
    assert rep.n_active == int(act.sum())
    # 2x2x2 cube: 12 edges; line of 3: 2 edges; isolated: 0
    assert rep.n_active_stencils == 12 + 2
    # the isolated dof row is identically zero: the local law runs unregularized there
    K = op.dense()
    d_iso = int(op.voxel_to_dof.to_numpy()[3, 0, 3])
    assert not K[d_iso].any() and not K[:, d_iso].any()
    with pytest.raises(ValueError):
        build_compact_fd_neumann(act, spacing=H, periodic=PER, q=1.0, isolated_voxels="ignore")
    with pytest.raises(ValueError):
        build_compact_fd_neumann(np.zeros(DIMS, dtype=bool), spacing=H, periodic=PER, q=1.0)


def test_full_lattice_is_the_periodic_seven_point_laplacian_second_order():
    """All voxels active: plane wave e^{ikx} is an eigenvector with eigenvalue
    q (2 - 2 cos(k h))/h^2 -> q k^2 at second order."""
    n = 32
    dims = (n, 4, 4)
    h = 1.0 / n
    act = np.ones(dims, dtype=bool)
    q = 0.7
    op = build_compact_fd_neumann(act, spacing=(h, 1.0, 1.0), periodic=PER, q=q)
    flat = op.dof_to_flat.to_numpy()
    i = flat // (dims[1] * dims[2])
    k = 2 * math.pi * 3  # third mode on the unit period
    x = np.cos(k * (i + 0.5) * h)
    y = _apply(op, x)
    lam = q * (2 - 2 * math.cos(k * h)) / h**2
    np.testing.assert_allclose(y, lam * x, rtol=1e-11, atol=1e-11 * lam)
    rel = abs(lam - q * k * k) / (q * k * k)
    assert rel < (k * h) ** 2 / 12 * 1.01 and rel > 0.0


@pytest.mark.parametrize("L", [9, 18, 36])
def test_strip_natural_neumann_walls_exact_eigenfunction_and_convergence(L):
    """Slab of L voxels along x inside an inactive matrix: the half-shifted cosine
    cos(pi (i + 1/2)/L) is the EXACT discrete Neumann eigenfunction (no ghost
    values, no one-sided stencils), with eigenvalue q (2 - 2cos(pi/L))/h^2 ->
    q (pi/L h)^2 at second order. L = 9 is the campaign ell_F/h ~ 3 class
    (k h = pi/9 ~ 1/3): error below 2 %."""
    nx = L + 6
    dims = (nx, 3, 3)
    h = 1.0
    act = np.zeros(dims, dtype=bool)
    act[3 : 3 + L, :, :] = True
    q = 1.3
    op = build_compact_fd_neumann(act, spacing=(h, h, h), periodic=PER, q=q)
    flat = op.dof_to_flat.to_numpy()
    i = flat // (dims[1] * dims[2]) - 3
    x = np.cos(math.pi * (i + 0.5) / L)
    y = _apply(op, x)
    lam = q * (2 - 2 * math.cos(math.pi / L)) / h**2
    np.testing.assert_allclose(y, lam * x, rtol=1e-11, atol=1e-11 * lam)
    exact = q * (math.pi / (L * h)) ** 2
    rel = abs(lam - exact) / exact
    assert rel == pytest.approx((math.pi / L) ** 2 / 12, rel=0.05)  # second order
    if L == 9:
        assert rel < 0.02
    # the walls are flux-free: nothing leaks to the inactive matrix (no dof there)
    assert (
        op.voxel_to_dof.to_numpy()[2, 1, 1] == -1 and op.voxel_to_dof.to_numpy()[3 + L, 1, 1] == -1
    )
