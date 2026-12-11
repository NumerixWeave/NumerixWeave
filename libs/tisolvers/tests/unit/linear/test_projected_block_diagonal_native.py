"""Block inverse of ``ProjectedBlockDiagonalPreconditioner``: native NW_Engine Cholesky path
against the reference, and the default path.

The path is chosen when ``_invert_blocks`` is compiled, and its kernels are compiled per
preconditioner, so each path gets its own preconditioner and both are kept alive.
"""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from tisolvers import _nw_engine
from tisolvers.linear import projected_block_diagonal
from tisolvers.linear.projected_block_diagonal import (
    CHOLESKY_FACTOR,
    CHOLESKY_SOLVE,
    ProjectedBlockDiagonalPreconditioner,
)

_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}
_OPERATIONS = (CHOLESKY_FACTOR, CHOLESKY_SOLVE)
DIMS = (4, 2, 2)


@pytest.fixture(params=[ti.f64, ti.f32], ids=["f64", "f32"])
def dtype(request):
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=request.param, **_TI_CACHE)
    yield request.param
    gc.collect()
    ti.reset()


def _require_native(dtype):
    if _nw_engine.engine() is None:
        pytest.skip("this Taichi has no ti.nw (not NW_Engine)")
    arch = _nw_engine.current_arch_name()
    for operation in _OPERATIONS:
        if not _nw_engine.supports(operation, dtype=str(dtype), arch=arch):
            pytest.skip(f"this Taichi has no native {operation} for {dtype} on {arch}")


@ti.kernel
def _identity_projector(out: ti.template(), v: ti.template()):
    for I in ti.grouped(out):
        out[I] = v[I]


def _assemble(values, dtype, path):
    """A preconditioner assembled on ``path``, and the ``ValueError`` it raised, if any."""
    blocks = ti.Matrix.field(6, 6, dtype, shape=DIMS)
    blocks.from_numpy(np.ascontiguousarray(values))
    shape_field = ti.Matrix.field(3, 3, dtype, shape=DIMS)
    precond = ProjectedBlockDiagonalPreconditioner(
        blocks, shape_field, _identity_projector, lambda: None
    )
    previous = _nw_engine.set_path_override(path)
    error = None
    try:
        precond.assemble()
    except ValueError as exc:
        error = exc
    finally:
        _nw_engine.set_path_override(previous)
    return precond, error


def _spd_blocks(seed):
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(*DIMS, 6, 6))
    return np.einsum("...ik,...jk->...ij", raw, raw) + 6.0 * np.eye(6)


def _np_dtype(dtype):
    return np.float64 if dtype == ti.f64 else np.float32


def test_native_inverse_matches_reference_on_spd_blocks(dtype):
    """Tolerance 64 n eps(dtype) cond(B) relative to max |B^-1|, per voxel."""
    _require_native(dtype)
    blocks = _spd_blocks(20261206).astype(_np_dtype(dtype))
    ref, ref_error = _assemble(blocks, dtype, _nw_engine.REFERENCE)
    nat, nat_error = _assemble(blocks, dtype, _nw_engine.NATIVE)
    assert ref_error is None and nat_error is None
    assert nat.fallback_voxels == ref.fallback_voxels == 0
    eps = np.finfo(_np_dtype(dtype)).eps
    ref_inv, nat_inv = ref.inverse.to_numpy(), nat.inverse.to_numpy()
    for index in np.ndindex(DIMS):
        block = blocks[index].astype(np.float64)
        tol = 64 * 6 * eps * np.linalg.cond(block) * np.abs(ref_inv[index]).max()
        assert np.abs(nat_inv[index] - ref_inv[index]).max() <= tol, index
        np.testing.assert_allclose(
            nat_inv[index].astype(np.float64) @ block, np.eye(6), rtol=0, atol=tol * 64
        )


def test_native_path_fails_and_falls_back_on_the_same_blocks(dtype):
    """Indefinite, rank-deficient, below-threshold and all-zero blocks fall back on both
    paths and get the same floored diagonal; a NaN block is counted and fails closed."""
    _require_native(dtype)
    blocks = _spd_blocks(7)
    blocks[0, 0, 0] = np.diag([-5.0, 3.0, 3.0, 2.0, 2.0, 2.0])
    v = np.arange(1.0, 7.0)
    blocks[1, 0, 1] = np.outer(v, v)
    below = np.eye(6)
    below[5, 5] = 1e-13  # <= 1e-12 * max |B|
    blocks[2, 1, 0] = below
    blocks[3, 1, 1] = 0.0
    blocks = blocks.astype(_np_dtype(dtype))
    ref, ref_error = _assemble(blocks, dtype, _nw_engine.REFERENCE)
    nat, nat_error = _assemble(blocks, dtype, _nw_engine.NATIVE)
    assert ref_error is None and nat_error is None
    assert nat.fallback_voxels == ref.fallback_voxels == 4
    eps = np.finfo(_np_dtype(dtype)).eps
    ref_inv, nat_inv = ref.inverse.to_numpy(), nat.inverse.to_numpy()
    for index in ((0, 0, 0), (1, 0, 1), (2, 1, 0), (3, 1, 1)):
        np.testing.assert_allclose(nat_inv[index], ref_inv[index], rtol=eps, atol=0)
    blocks[1, 1, 1, 2, 2] = np.nan
    ref, ref_error = _assemble(blocks, dtype, _nw_engine.REFERENCE)
    nat, nat_error = _assemble(blocks, dtype, _nw_engine.NATIVE)
    assert ref_error is not None and nat_error is not None
    assert "non-finite" in str(nat_error)
    assert nat.fallback_voxels == ref.fallback_voxels == 5


def test_default_path_is_the_reference(dtype):
    """With no override the qualified set is empty, so the reference is compiled."""
    arch = _nw_engine.current_arch_name()
    previous = _nw_engine.set_path_override(None)
    try:
        for operation in _OPERATIONS:
            selected = _nw_engine.select_path(
                operation, projected_block_diagonal.QUALIFIED, dtype=str(dtype), arch=arch
            )
            assert selected == _nw_engine.REFERENCE

        def reference_selected():
            return projected_block_diagonal.selected_path(dtype) == _nw_engine.REFERENCE

        @ti.kernel
        def probe() -> ti.i32:
            return 1 if ti.static(reference_selected()) else 0

        assert probe() == 1
    finally:
        _nw_engine.set_path_override(previous)
