"""Which rank holds which point and mode of a grid cut into x slabs, computed in one process."""

from __future__ import annotations

import numpy as np
import pytest

import tidist
from tidist.layout import LayoutLimitError
from tifft.Math.distributed_fft import (
    DistributedFFT,
    DistributedFFTError,
    NumpySlabTransforms,
    SlabSpectrum,
)

CASES = [((7, 5, 6), 3), ((4, 4, 4), 4), ((3, 5, 7), 5), ((5, 3, 8), 4), ((2, 7, 1), 2)]


@pytest.mark.parametrize(("dims", "size"), CASES)
def test_every_mode_is_located_where_its_value_or_conjugate_is_stored(dims, size):
    ranks = [SlabSpectrum(dims, size, r) for r in range(size)]
    # The coefficients of a real field: what the located entry must reproduce for every mode.
    full = np.fft.fftn(np.random.default_rng(1).standard_normal(dims))
    for mode in np.ndindex(*dims):
        rank, local, conjugate = ranks[0].locate_mode(*mode)
        shape = ranks[rank].spectral_shape(1)[1:4]
        assert all(0 <= a < n for a, n in zip(local, shape, strict=True))
        stored = full[ranks[rank].global_mode(*local)]
        got = stored.conjugate() if conjugate else stored
        assert abs(got - full[mode]) <= 1e-12 * np.abs(full).max()
        assert conjugate == (mode[2] > dims[2] // 2)
    assert ranks[0].locate_mode(0, 0, 0) == (SlabSpectrum.dc_rank, (0, 0, 0), False)
    assert ranks[SlabSpectrum.origin_rank].x_range[0] == 0


@pytest.mark.parametrize(("dims", "size"), CASES)
def test_plane_weights_turn_the_half_spectrum_into_the_full_energy(dims, size):
    field = np.random.default_rng(2).standard_normal(dims)
    half = np.abs(np.fft.rfftn(field)) ** 2
    geometry = SlabSpectrum(dims, size, 0)
    weighted = sum(geometry.plane_weight(k) * half[..., k].sum() for k in range(geometry.nh))
    assert weighted * geometry.inverse_scale == pytest.approx((field**2).sum(), rel=1e-12)


@pytest.mark.parametrize(("dims", "size"), CASES)
def test_storage_shapes_of_all_ranks_add_up_to_the_grid(dims, size):
    ranks = [SlabSpectrum(dims, size, r) for r in range(size)]
    nh = dims[2] // 2 + 1
    assert sum(np.prod(g.real_shape(3)) for g in ranks) == 3 * np.prod(dims)
    assert sum(g.spectral_shape(3)[1] for g in ranks) == dims[1]
    assert {(g.spectral_shape(3)[0], *g.spectral_shape(3)[2:]) for g in ranks} == {
        (3, nh, dims[0], 2)
    }


def test_limits_are_those_of_the_most_loaded_rank_on_every_rank():
    # Rank 0 holds two of three x planes and passes the bound; rank 1 alone would not.
    dims, size = (3, 1 << 15, 1 << 15), 2
    assert np.prod([float(n) for n in SlabSpectrum(dims, size, 1).real_shape(1)]) < 2**31 - 1
    for rank in range(size):
        with pytest.raises(LayoutLimitError, match="real of shape"):
            SlabSpectrum(dims, size, rank).check_limits(1)
    for rank in range(4):
        geometry = SlabSpectrum((384, 384, 384), 4, rank)
        geometry.check_limits(3)
        with pytest.raises(LayoutLimitError):
            geometry.check_limits(160)


def test_one_rank_transforms_like_rfftn_and_raises_instead_of_ending_the_job():
    dims = (4, 3, 5)
    field = np.random.default_rng(3).standard_normal((2, *dims))
    fft = DistributedFFT(tidist.serial_context(), dims, channels=2, check=True)
    with pytest.raises(DistributedFFTError, match="inside action"):
        fft.forward()
    fft.real[:] = field
    with fft.action():
        fft.forward()
        assert np.isnan(fft.real).all()  # consumed
        got = fft.spectrum[..., 0] + 1j * fft.spectrum[..., 1]
        want = np.fft.rfftn(field, axes=(1, 2, 3)).transpose(0, 2, 3, 1)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
        fft.inverse()
    np.testing.assert_allclose(fft.real * fft.inverse_scale, field, rtol=1e-12, atol=1e-12)
    with pytest.raises(ZeroDivisionError), fft.action():
        raise ZeroDivisionError
    with (
        pytest.raises(DistributedFFTError, match="already running"),
        fft.action(),
        fft.action(),
    ):
        pass
    fft.close()
    with pytest.raises(DistributedFFTError, match="closed"):
        fft.real  # noqa: B018


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"dims": (4, 0, 5)}, "positive extents"),
        ({"channels": 0}, "channels"),
        ({"dtype": np.int32}, "float32 or float64"),
        ({"dims": (2048, 2048, 2048)}, "int32 limit"),
    ],
)
def test_bad_arguments_are_refused_before_any_storage_exists(change, message):
    built = []

    def transforms(*args):
        built.append(args)
        return NumpySlabTransforms(*args)

    arguments = {"dims": (4, 3, 5), "channels": 1, "transforms": transforms, **change}
    with pytest.raises(DistributedFFTError, match=message):
        DistributedFFT(tidist.serial_context(), **arguments)
    assert not built
