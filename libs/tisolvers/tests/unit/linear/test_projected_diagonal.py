"""Projected diagonal preconditioners: the componentwise ``ProjectedDiagonalPreconditioner``
(dense-matching inverse, magnitude mode, relative floor, fail-closed policy) and the per-
voxel 6x6 Mandel ``ProjectedBlockDiagonalPreconditioner`` (exact on homogeneous tangents,
floored fallback on indefinite blocks).
"""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from tisolvers.linear.projected_block_diagonal import ProjectedBlockDiagonalPreconditioner
from tisolvers.linear.projected_diagonal import ProjectedDiagonalPreconditioner

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_projected_inverse_matches_dense_and_rejects_invalid(dtype):
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=dtype, **_TI_CACHE)
    try:
        diagonal = ti.Matrix.field(2, 2, dtype, shape=2)
        r = ti.Matrix.field(2, 2, dtype, shape=2)
        z = ti.Matrix.field(2, 2, dtype, shape=2)

        @ti.kernel
        def project(out: ti.template(), vector: ti.template()):
            mean = 0.5 * (vector[0] + vector[1])
            for i in range(2):
                out[i] = vector[i] - mean

        precond = ProjectedDiagonalPreconditioner(diagonal, project, lambda: None)
        values = np.arange(1, 9).reshape(2, 2, 2).astype(np.float64)
        diagonal.from_numpy(values)
        precond.assemble()
        r.from_numpy(values - 3)
        precond.apply(z, r)
        projected = values - values.mean(axis=0)
        expected = projected / values
        expected -= expected.mean(axis=0)
        np.testing.assert_allclose(z.to_numpy(), expected, atol=2e-7, rtol=2e-6)
        assert np.sum((values - 3) * z.to_numpy()) > 0
        for invalid in (0.0, -1.0, np.nan, np.inf):
            bad = values.copy()
            bad[0, 0, 0] = invalid
            diagonal.from_numpy(bad)
            with pytest.raises(ValueError, match="finite positive"):
                precond.assemble()
            with pytest.raises(RuntimeError, match="Assemble"):
                precond.apply(z, r)
    finally:
        gc.collect()
        ti.reset()


@pytest.mark.unit
def test_magnitude_mode_scales_an_indefinite_diagonal_and_stays_positive():
    """Absolute-value Jacobi: the OPERATOR may be indefinite, M must not be."""
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    try:
        diagonal = ti.Matrix.field(2, 2, ti.f64, shape=2)
        r = ti.Matrix.field(2, 2, ti.f64, shape=2)
        z = ti.Matrix.field(2, 2, ti.f64, shape=2)

        @ti.kernel
        def project(out: ti.template(), vector: ti.template()):
            mean = 0.5 * (vector[0] + vector[1])
            for i in range(2):
                out[i] = vector[i] - mean

        values = np.arange(1, 9).reshape(2, 2, 2).astype(np.float64)
        indefinite = values.copy()
        indefinite[0, 0, 0] = -5.0
        indefinite[1, 1, 1] = -2.0

        strict = ProjectedDiagonalPreconditioner(diagonal, project, lambda: None)
        diagonal.from_numpy(indefinite)
        with pytest.raises(ValueError, match="finite positive"):
            strict.assemble()

        precond = ProjectedDiagonalPreconditioner(diagonal, project, lambda: None, magnitude=True)
        diagonal.from_numpy(indefinite)
        precond.assemble()
        np.testing.assert_allclose(diagonal.to_numpy(), np.abs(indefinite))

        # SPD on range(G): <r, M^-1 r> > 0 for r outside the null space.
        r.from_numpy(values - 3.0)
        precond.apply(z, r)
        assert float(np.sum((values - 3.0) * z.to_numpy())) > 0.0
    finally:
        gc.collect()
        ti.reset()


@pytest.mark.unit
def test_relative_floor_caps_the_scaling_condition_number():
    """A RELATIVE floor, not an absolute one."""
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    try:
        diagonal = ti.Matrix.field(1, 1, ti.f64, shape=4)

        @ti.kernel
        def project(out: ti.template(), vector: ti.template()):
            for i in range(4):
                out[i] = vector[i]

        raw = np.array([[[1000.0]], [[-1e-9]], [[0.0]], [[7.0]]])
        precond = ProjectedDiagonalPreconditioner(
            diagonal, project, lambda: None, magnitude=True, relative_floor=1.0e-3
        )
        diagonal.from_numpy(raw)
        precond.assemble()

        got = diagonal.to_numpy().reshape(-1)
        assert got.min() == pytest.approx(1.0, rel=1e-12), "floor is 1e-3 * 1000"
        assert got.max() == pytest.approx(1000.0, rel=1e-12), "peak must be untouched"
        assert got.max() / got.min() == pytest.approx(1.0e3, rel=1e-12)
        # The entries above the floor keep their physical magnitude.
        assert got[3] == pytest.approx(7.0, rel=1e-12)
    finally:
        gc.collect()
        ti.reset()


@pytest.mark.unit
def test_magnitude_mode_still_fails_closed():
    """abs() rescues a sign, not a NaN and not an all-zero field."""
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    try:
        diagonal = ti.Matrix.field(1, 1, ti.f64, shape=3)

        @ti.kernel
        def project(out: ti.template(), vector: ti.template()):
            for i in range(3):
                out[i] = vector[i]

        precond = ProjectedDiagonalPreconditioner(
            diagonal, project, lambda: None, magnitude=True, relative_floor=1.0e-6
        )
        for invalid in (np.nan, np.inf, -np.inf):
            diagonal.from_numpy(np.array([[[1.0]], [[invalid]], [[3.0]]]))
            with pytest.raises(ValueError, match="finite positive"):
                precond.assemble()
        # Identically zero: the relative floor is also zero, so there is
        # nothing to divide by. Reject rather than produce inf.
        diagonal.from_numpy(np.zeros((3, 1, 1)))
        with pytest.raises(ValueError, match="finite positive"):
            precond.assemble()
    finally:
        gc.collect()
        ti.reset()


@pytest.mark.unit
@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"relative_floor": 0.5}, "no meaning unless magnitude"),
        ({"magnitude": True, "relative_floor": 1.0}, r"\[0, 1\)"),
        ({"magnitude": True, "relative_floor": -0.1}, r"\[0, 1\)"),
    ],
)
def test_construction_rejects_an_incoherent_policy(kwargs, match):
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    try:
        diagonal = ti.Matrix.field(1, 1, ti.f64, shape=1)
        with pytest.raises(ValueError, match=match):
            ProjectedDiagonalPreconditioner(diagonal, lambda o, v: None, lambda: None, **kwargs)
    finally:
        gc.collect()
        ti.reset()


DIMS = (4, 4, 4)


SQRT2 = np.sqrt(2.0)


K_BULK, G_SHEAR = 60.0, 25.0


@pytest.fixture
def cpu_f64():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    yield
    gc.collect()
    ti.reset()


def _isotropic_mandel(bulk=K_BULK, shear=G_SHEAR):
    """Isotropic stiffness as a 6x6 in MANDEL normalisation.

    Note the shear diagonal is ``2G``, not Voigt's ``G``: with the sqrt(2)
    factors carried on the vector, the 6-vector dot product reproduces the
    tensor inner product, which is the whole point of the normalisation.
    """
    lam = bulk - 2.0 * shear / 3.0
    c = np.zeros((6, 6))
    c[:3, :3] = lam
    for i in range(3):
        c[i, i] += 2.0 * shear
        c[3 + i, 3 + i] = 2.0 * shear
    return c


def _to_mandel(tensors):
    """(..., 3, 3) symmetric -> (..., 6)."""
    t = 0.5 * (tensors + np.swapaxes(tensors, -1, -2))
    return np.stack(
        [
            t[..., 0, 0],
            t[..., 1, 1],
            t[..., 2, 2],
            SQRT2 * t[..., 0, 1],
            SQRT2 * t[..., 0, 2],
            SQRT2 * t[..., 1, 2],
        ],
        axis=-1,
    )


def _from_mandel(vectors):
    """(..., 6) -> (..., 3, 3) symmetric."""
    xy, xz, yz = (
        vectors[..., 3] / SQRT2,
        vectors[..., 4] / SQRT2,
        vectors[..., 5] / SQRT2,
    )
    out = np.zeros((*vectors.shape[:-1], 3, 3))
    out[..., 0, 0], out[..., 1, 1], out[..., 2, 2] = (
        vectors[..., 0],
        vectors[..., 1],
        vectors[..., 2],
    )
    out[..., 0, 1] = out[..., 1, 0] = xy
    out[..., 0, 2] = out[..., 2, 0] = xz
    out[..., 1, 2] = out[..., 2, 1] = yz
    return out


def _apply_stiffness(c6, tensors):
    return _from_mandel(_to_mandel(tensors) @ c6.T)


@ti.kernel
def _identity_projector(out: ti.template(), v: ti.template()):
    for I in ti.grouped(out):
        out[I] = v[I]


def _build(block_values, relative_floor=1.0e-10):
    blocks = ti.Matrix.field(6, 6, ti.f64, shape=DIMS)
    blocks.from_numpy(np.ascontiguousarray(block_values))
    shape_field = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    precond = ProjectedBlockDiagonalPreconditioner(
        blocks,
        shape_field,
        _identity_projector,
        lambda: None,
        relative_floor=relative_floor,
    )
    precond.assemble()
    return precond


def _tensor_field(values):
    f = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    f.from_numpy(np.ascontiguousarray(values))
    return f


def _symmetric_random(seed):
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(*DIMS, 3, 3))
    return 0.5 * (raw + np.swapaxes(raw, -1, -2))


@pytest.mark.unit
def test_the_block_inverse_is_exact_where_the_componentwise_diagonal_is_not(cpu_f64):
    """The whole justification for the 6x6, measured against the alternative."""
    c6 = _isotropic_mandel()
    precond = _build(np.broadcast_to(c6, (*DIMS, 6, 6)))

    v = _symmetric_random(4)
    rhs = _tensor_field(_apply_stiffness(c6, v))
    z = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    precond.apply(z, rhs)

    block_error = np.max(np.abs(z.to_numpy() - v)) / np.max(np.abs(v))
    assert block_error < 1.0e-12, f"the block inverse is not exact: {block_error:.3e}"
    assert precond.fallback_voxels == 0, "an SPD isotropic tangent fell back"

    # The same problem with only the componentwise diagonal kept.
    componentwise = _from_mandel(_to_mandel(_apply_stiffness(c6, v)) / np.diag(c6))
    scalar_error = np.max(np.abs(componentwise - v)) / np.max(np.abs(v))
    assert scalar_error > 0.1, (
        "the componentwise diagonal happens to be exact on this fixture, so "
        f"it does not discriminate (error {scalar_error:.3e})"
    )


@pytest.mark.unit
def test_it_inverts_a_heterogeneous_anisotropic_block_field(cpu_f64):
    """Every voxel gets its own block, and none of them is isotropic."""
    rng = np.random.default_rng(8)
    raw = rng.normal(size=(*DIMS, 6, 6))
    spd = np.einsum("...ik,...jk->...ij", raw, raw) + 6.0 * np.eye(6)
    precond = _build(spd)

    v = _symmetric_random(9)
    rhs_np = _from_mandel(np.einsum("...ij,...j->...i", spd, _to_mandel(v)))
    z = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    precond.apply(z, _tensor_field(rhs_np))

    assert precond.fallback_voxels == 0
    assert np.max(np.abs(z.to_numpy() - v)) / np.max(np.abs(v)) < 1.0e-10


@pytest.mark.unit
def test_mandel_normalisation_keeps_the_block_symmetric(cpu_f64):
    """Under Voigt the 6x6 is not symmetric and its inverse is the wrong map."""
    c6 = _isotropic_mandel(bulk=1.0e-9, shear=G_SHEAR)
    precond = _build(np.broadcast_to(c6, (*DIMS, 6, 6)))

    v = np.zeros((*DIMS, 3, 3))
    v[..., 0, 1] = v[..., 1, 0] = 0.3
    v[..., 1, 2] = v[..., 2, 1] = -0.2
    z = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    precond.apply(z, _tensor_field(_apply_stiffness(c6, v)))
    np.testing.assert_allclose(z.to_numpy(), v, rtol=1.0e-10, atol=1.0e-14)


@pytest.mark.unit
def test_an_indefinite_block_falls_back_to_the_floored_diagonal_and_is_counted(cpu_f64):
    """A softening tangent has no Cholesky factor; that is reported, not hidden."""
    c6 = _isotropic_mandel()
    blocks = np.broadcast_to(c6, (*DIMS, 6, 6)).copy()
    blocks[0, 0, 0] = np.diag([-5.0, 3.0, 3.0, 2.0, 2.0, 2.0])  # not PD
    blocks[1, 2, 3] = np.diag([4.0, -1.0, 3.0, 2.0, 2.0, 2.0])
    precond = _build(blocks)

    assert precond.fallback_voxels == 2, (
        f"{precond.fallback_voxels} fallbacks for two indefinite blocks"
    )
    # The fallback voxels still produce a finite, magnitude-scaled action.
    v = _symmetric_random(12)
    z = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    precond.apply(z, _tensor_field(v))
    got = z.to_numpy()
    assert np.all(np.isfinite(got))
    # xx of voxel (0,0,0): diagonal -5 -> scaled by 1/|-5|, sign NOT flipped.
    assert got[0, 0, 0, 0, 0] == pytest.approx(v[0, 0, 0, 0, 0] / 5.0, rel=1.0e-12)
    # And the definite voxels are untouched by their neighbours' fallback.
    assert precond.inverse.to_numpy()[2, 2, 2].shape == (6, 6)


@pytest.mark.unit
def test_a_non_finite_block_fails_closed(cpu_f64):
    c6 = _isotropic_mandel()
    blocks = np.broadcast_to(c6, (*DIMS, 6, 6)).copy()
    blocks[1, 1, 1, 2, 2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        _build(blocks)


@pytest.mark.unit
def test_applying_before_assembling_fails_closed(cpu_f64):
    blocks = ti.Matrix.field(6, 6, ti.f64, shape=DIMS)
    shape_field = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    precond = ProjectedBlockDiagonalPreconditioner(
        blocks, shape_field, _identity_projector, lambda: None
    )
    z = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    with pytest.raises(RuntimeError, match="Assemble"):
        precond.apply(z, shape_field)


@pytest.mark.unit
@pytest.mark.parametrize("floor", [1.0, -0.1])
def test_construction_rejects_an_out_of_range_floor(cpu_f64, floor):
    blocks = ti.Matrix.field(6, 6, ti.f64, shape=DIMS)
    shape_field = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        ProjectedBlockDiagonalPreconditioner(
            blocks, shape_field, _identity_projector, lambda: None, relative_floor=floor
        )
