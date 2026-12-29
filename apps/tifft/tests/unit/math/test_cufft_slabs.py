"""The cuFFT slab transforms against the NumPy ones and against the serial cuFFT plans.

One process plays every rank: the slabs run one after the other, and host arrays carry the data
from the x slabs to the y slabs. The cases marked ``gpu`` need one GPU and an engine that reports
field addresses; the others run the same code on a stand-in for the library (``fake_cufft``).
"""

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from fake_cufft import FakeCufft

import tidist
from tifft.Math import cufft_fields
from tifft.Math.cufft_fields import MechanicalFieldProjector
from tifft.Math.cufft_slabs import CufftSlabTransforms
from tifft.Math.distributed_fft import (
    DistributedFFT,
    DistributedFFTError,
    NumpySlabTransforms,
    SlabSpectrum,
)

CHANNELS = 3
TOLERANCE = {np.float64: 1e-10, np.float32: 1e-5}
GRIDS = [
    (3, (7, 5, 6)),  # uneven on both axes, even z
    (3, (8, 9, 7)),  # odd z
    (4, (4, 4, 4)),  # one plane per rank
    (5, (3, 5, 6)),  # ranks without x planes
    (4, (5, 3, 8)),  # a rank without y modes
    (2, (2, 7, 1)),  # one z plane
    (2, (1, 6, 4)),  # one x plane
]


@pytest.fixture
def fake(monkeypatch):
    return FakeCufft().install(monkeypatch.setattr)


@pytest.fixture
def cuda(require_cufft):
    ti.reset()
    ti.init(arch=ti.cuda, default_fp=ti.f64, enable_fallback=False, fast_math=False)
    if cufft_fields._engine_device_buffer() is None:
        pytest.skip("this Taichi build does not report field addresses")


@pytest.fixture(params=["stand-in", pytest.param("cufft", marks=pytest.mark.gpu)])
def library(request):
    request.getfixturevalue("fake" if request.param == "stand-in" else "cuda")


def _read(storage, shape):
    if storage is None:
        return np.zeros(shape)
    return storage.copy() if isinstance(storage, np.ndarray) else storage.to_numpy()


def _write(storage, values):
    if isinstance(storage, np.ndarray):
        storage[...] = values
    elif storage is not None:
        storage.from_numpy(values)


def _pairs(values):
    return np.stack([values.real, values.imag], axis=-1)


def _hermitian_symbol(dims, seed):
    """A complex symbol that keeps the spectrum of a real field one: a convolution kernel's."""
    return np.fft.rfftn(np.random.default_rng(seed).standard_normal(dims))


class _Slabs:
    """The local transforms of every rank, with the exchange done on host arrays."""

    def __init__(self, transforms, ranks, dims, dtype):
        self.dtype = dtype
        self.geometries = [SlabSpectrum(dims, ranks, r) for r in range(ranks)]
        self.ranks = [transforms(g, CHANNELS, np.dtype(dtype)) for g in self.geometries]

    def shape(self, storage, geometry):
        name = "spectral" if storage == "spectrum" else storage
        return getattr(geometry, f"{name}_shape")(CHANNELS)

    def load(self, storage, whole, used, sentinel):
        """Give every rank its slab of the global array; other channels hold ``sentinel``."""
        for g, rank in zip(self.geometries, self.ranks, strict=True):
            begin, end = g.y_range if storage == "spectrum" else g.x_range
            values = np.full(self.shape(storage, g), sentinel, dtype=self.dtype)
            values[:used] = whole[:used, begin:end]
            _write(getattr(rank, storage), values)

    def run(self, method, storage, used, sentinel):
        """Run one local transform on every rank and return ``storage`` of all of them."""
        for g, rank in zip(self.geometries, self.ranks, strict=True):
            if method.endswith("yz"):  # out of place: the target must not matter
                shape = self.shape(storage, g)
                _write(getattr(rank, storage), np.full(shape, sentinel, dtype=self.dtype))
        for rank in self.ranks:
            getattr(rank, method)(used)
        parts = [
            _read(getattr(rank, storage), self.shape(storage, g))
            for g, rank in zip(self.geometries, self.ranks, strict=True)
        ]
        whole = np.concatenate(parts, axis=1)
        assert (whole[used:] == sentinel).all(), f"{method} touched an unused channel"
        return whole[:used]

    def action(self, field, symbol, used, sentinel):
        """A convolution; returns what every stage left."""
        stages = {}
        self.load("real", field, used, sentinel)
        mixed = stages["forward_yz"] = self.run("forward_yz", "mixed", used, sentinel)
        self.load("spectrum", mixed.transpose(0, 2, 3, 1, 4), used, -sentinel)
        lines = stages["forward_x"] = self.run("forward_x", "spectrum", used, -sentinel)
        product = (lines[..., 0] + 1j * lines[..., 1]) * symbol.transpose(1, 2, 0)
        self.load("spectrum", _pairs(product), used, 2 * sentinel)
        lines = stages["inverse_x"] = self.run("inverse_x", "spectrum", used, 2 * sentinel)
        self.load("mixed", lines.transpose(0, 3, 1, 2, 4), used, 3 * sentinel)
        stages["inverse_yz"] = self.run("inverse_yz", "real", used, 3 * sentinel)
        return stages

    def close(self):
        for rank in self.ranks:
            rank.close()


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(("ranks", "dims"), GRIDS)
def test_every_slab_matches_the_numpy_transforms(library, ranks, dims, dtype):
    reference = _Slabs(NumpySlabTransforms, ranks, dims, np.float64)
    slabs = _Slabs(CufftSlabTransforms, ranks, dims, dtype)
    try:
        symbol = _hermitian_symbol(dims, 1)
        # One and all channels are planned at construction, two at the first use. The input of
        # the inverse is destroyed, so every pass loads it again.
        for trial, used in enumerate((CHANNELS, 1, 2, CHANNELS, 2)):
            sentinel = 1024.0 * (trial + 1)
            rng = np.random.default_rng(10 + trial)
            field = rng.standard_normal((CHANNELS, *dims)).astype(dtype)
            want = reference.action(field, symbol, used, sentinel)
            got = slabs.action(field, symbol, used, sentinel)
            for stage, values in want.items():
                error = np.abs(got[stage] - values).max() / np.abs(values).max()
                assert error < TOLERANCE[dtype], (stage, trial, error)
    finally:
        slabs.close()


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("dims", [(7, 5, 6), (8, 9, 7)])
def test_one_rank_matches_the_serial_cufft_plans(cuda, dims, dtype):
    sd = SimpleNamespace(dims=dims)
    field = np.random.default_rng(3).standard_normal((CHANNELS, *dims)).astype(dtype)
    symbol = _hermitian_symbol(dims, 4)
    serial = MechanicalFieldProjector(
        sd, vector_green=True, dtype=ti.f64 if dtype is np.float64 else ti.f32
    )
    # check=True fills every consumed storage with NaN, the overwritten inverse input included.
    fft = DistributedFFT(
        tidist.serial_context(),
        dims,
        channels=CHANNELS,
        dtype=dtype,
        transforms=CufftSlabTransforms,
        check=True,
    )
    try:
        assert fft.backend == "cufft"
        for _ in range(2):
            serial.real.from_numpy(field)
            serial._transform(serial.forward, serial.handles[0], serial.real_ptr, serial.spec_ptr)
            want = serial.spec.to_numpy()
            product = (want[..., 0] + 1j * want[..., 1]) * symbol
            serial.spec.from_numpy(_pairs(product).astype(dtype))
            serial._transform(serial.inverse, serial.handles[1], serial.spec_ptr, serial.real_ptr)
            want_real = serial.real.to_numpy() / serial.n_real

            fft.real.from_numpy(field)
            with fft.action():
                fft.forward()
                got = fft.spectrum.to_numpy().transpose(0, 3, 1, 2, 4)
                assert np.isnan(fft.real.to_numpy()).all()
                fft.spectrum.from_numpy(_pairs(product.transpose(0, 2, 3, 1)).astype(dtype))
                fft.inverse()
            got_real = fft.real.to_numpy() * fft.inverse_scale
            assert np.isnan(fft.spectrum.to_numpy()).all()
            for a, b in ((got, want), (got_real, want_real)):
                assert np.abs(a - b).max() < TOLERANCE[dtype] * np.abs(b).max()
    finally:
        fft.close()
        serial.close()


@ti.kernel
def _rewrite(field: ti.template(), step: ti.i32):
    for i, x, y, z in field:
        value = ti.u32(x + 13 * y + 127 * z + 1021 * i + 1 + step)
        for _ in range(2048):
            value ^= value << 13
            value ^= value >> 17
            value ^= value << 5
        field[i, x, y, z] = ti.cast(value, ti.f64)


@pytest.mark.gpu
def test_actions_without_host_waits_equal_fenced_ones(cuda, monkeypatch):
    if cufft_fields._engine_stream()[0] != "unfenced":
        pytest.skip("the engine does not report the default stream")

    def build():
        return DistributedFFT(
            tidist.serial_context(),
            (9, 8, 7),
            channels=CHANNELS,
            transforms=CufftSlabTransforms,
        )

    def act(fft, step):
        _rewrite(fft.real, step)
        with fft.action():
            fft.forward()
            fft.inverse()

    shared = build()
    monkeypatch.setenv("NW_TIFFT_CUFFT_FENCE", "1")
    fenced = build()
    try:
        act(fenced, 199)
        for step in range(200):
            act(shared, step)
        assert shared._local.waits == 0 < fenced._local.waits
        # The arithmetic is the same, so any difference comes from the order of the work.
        np.testing.assert_array_equal(shared.real.to_numpy(), fenced.real.to_numpy())
    finally:
        shared.close()
        fenced.close()


def test_plans_are_reused_and_share_one_work_area(fake):
    # Rank 0 of (7, 5, 6) on 3 ranks holds 3 x planes and 2 x 4 lines in x.
    backend = CufftSlabTransforms(SlabSpectrum((7, 5, 6), 3, 0), CHANNELS, np.float64)
    assert sorted(p.batch for p in fake.plans.values()) == [3, 3, 8, 9, 9, 24]
    assert backend.work_bytes == max(p.size for p in fake.plans.values())
    for _ in range(3):
        for used in (1, 2, CHANNELS):
            backend.forward_yz(used)
            backend.forward_x(used)
            backend.inverse_x(used)
            backend.inverse_yz(used)
    assert len(fake.plans) == 9
    assert len({p.work for p in fake.plans.values()}) == 1
    # Every count ran its own plans, and the two directions in x share one.
    assert len({handle for handle, _ in fake.executed}) == 9
    assert {sign for _, sign in fake.executed} == {None, -1, 1}
    backend.close()
    backend.close()
    assert fake.events == ["destroy"] * 9 + ["release"]
    assert (fake.plans, fake.retained) == ({}, 0)
    assert backend.real is backend.mixed is backend.spectrum is None


def test_a_larger_work_area_reaches_the_earlier_plans(fake, monkeypatch):
    backend = CufftSlabTransforms(SlabSpectrum((7, 5, 6), 3, 0), CHANNELS, np.float64)
    before = backend.work_bytes
    make = fake._cufftMakePlanMany

    def hungry(*args):
        make(*args)
        args[-1]._obj.value = 10 * before
        fake.plans[args[0].value].size = 10 * before

    # The class bound its calls at construction, so replace the bound one.
    monkeypatch.setattr(backend, "_make_plan", hungry)
    backend.forward_x(2)
    assert backend.work_bytes == 10 * before
    assert len({p.work for p in fake.plans.values()}) == 1
    backend.forward_x(CHANNELS)
    backend.close()


@pytest.mark.parametrize("number", [1, 2, 6])
def test_a_failed_plan_leaves_nothing_behind(monkeypatch, number):
    fake = FakeCufft(fail_plan=number).install(monkeypatch.setattr)
    with pytest.raises(RuntimeError, match="cufftMakePlanMany failed"):
        CufftSlabTransforms(SlabSpectrum((7, 5, 6), 3, 0), CHANNELS, np.float64)
    assert (fake.plans, fake.retained) == ({}, 0)
    assert fake.events == ["destroy"] * number + ["release"]


def test_a_failed_late_plan_disables_the_transform(monkeypatch):
    fake = FakeCufft(fail_plan=7).install(monkeypatch.setattr)
    backend = CufftSlabTransforms(SlabSpectrum((7, 5, 6), 3, 0), CHANNELS, np.float64)
    with pytest.raises(RuntimeError, match="cufftMakePlanMany failed"):
        backend.forward_yz(2)
    with pytest.raises(RuntimeError, match="failed to plan"):
        backend.forward_yz(1)
    backend.close()
    assert (fake.plans, fake.retained) == ({}, 0)


def test_without_cuda_the_transform_is_refused_by_name(monkeypatch):
    # TI_ARCH overrides the arch given to ti.init, and a CUDA lane sets it.
    monkeypatch.delenv("TI_ARCH", raising=False)
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    with pytest.raises(DistributedFFTError, match=r"rank 0: RuntimeError: .*arch=ti\.cuda"):
        DistributedFFT(
            tidist.serial_context(), (4, 4, 4), channels=1, transforms=CufftSlabTransforms
        )


def test_an_engine_without_field_addresses_is_refused_by_name(monkeypatch):
    from tifft.Math import cufft_slabs

    monkeypatch.setattr(ti.lang.impl, "current_cfg", lambda: SimpleNamespace(arch=ti.cuda))
    monkeypatch.setattr(cufft_slabs, "_engine_device_buffer", lambda: None)
    with pytest.raises(RuntimeError, match=r"runtime\.device_buffer"):
        cufft_slabs._require_cuda_buffers()
