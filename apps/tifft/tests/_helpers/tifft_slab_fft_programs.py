"""Rank programs of the slab transform tests; run by ``tidist.testing.run_ranks``.

Every rank builds the same global field and the serial NumPy transform of it, and compares its
own part.
"""

import numpy as np

from tifft.Math.distributed_fft import DistributedFFT, DistributedFFTError, NumpySlabTransforms

CHANNELS = 3


def _pairs(values):
    return np.stack([values.real, values.imag], axis=-1)


def _complex(pairs):
    return pairs[..., 0] + 1j * pairs[..., 1]


def _error(got, want, scale):
    """Largest absolute difference relative to the largest reference value of all ranks.

    Infinite where a value is not finite: ``max`` over several errors can drop a NaN.
    """
    error = float(np.abs(got - want).max(initial=0.0) / scale)
    return error if np.isfinite(error) else float("inf")


def _own_modes(fft, full):
    """This rank's entries of a global half spectrum, placed mode by mode."""
    geometry = fft.geometry
    out = np.zeros(geometry.spectral_shape(full.shape[0])[:-1], dtype=np.complex128)
    for mode in np.ndindex(*full.shape[1:]):
        rank, local, conjugate = geometry.locate_mode(*mode)
        assert not conjugate
        if rank == geometry.rank:
            assert geometry.global_mode(*local) == mode
            out[(slice(None), *local)] = full[(slice(None), *mode)]
    return out


def random_fields(ctx, dims, dtype, limits):
    """Forward coefficients, a multiplication by an arbitrary complex symbol, and the inverse.

    Three trials with new data, all, one and all channels. Returns the largest errors.
    """
    fft = DistributedFFT(ctx, dims, channels=CHANNELS, dtype=dtype, check=True, **limits)
    x = slice(*fft.geometry.x_range)
    errors = {"forward": 0.0, "inverse": 0.0, "round_trip": 0.0}
    untouched = True
    for trial, used in enumerate((CHANNELS, 1, CHANNELS)):
        rng = np.random.default_rng(trial)
        field = rng.standard_normal((CHANNELS, *dims)).astype(dtype)
        half = np.fft.rfftn(field.astype(np.float64), axes=(1, 2, 3))
        # Not Hermitian on the kz = 0 and Nyquist planes, so the result also depends on the order
        # of the inverse transforms and on which imaginary parts the last one drops.
        symbol = rng.standard_normal(half.shape[1:]) + 1j * rng.standard_normal(half.shape[1:])
        want = np.fft.irfftn(half * symbol, s=dims, axes=(1, 2, 3))
        fft.real[:] = field[:, x]
        fft.spectrum[used:] = 7.0
        with fft.action():
            fft.forward(used)
            own = _own_modes(fft, half)
            scale = np.abs(half).max()
            errors["forward"] = max(
                errors["forward"], _error(_complex(fft.spectrum[:used]), own[:used], scale)
            )
            untouched &= bool((fft.spectrum[used:] == 7.0).all())
            product = own * _own_modes(fft, symbol[None])
            fft.spectrum[:used] = _pairs(product[:used])
            fft.inverse(used)
        got = fft.real[:used] * fft.inverse_scale
        errors["inverse"] = max(errors["inverse"], _error(got, want[:used, x], np.abs(want).max()))
        fft.real[:] = field[:, x]
        with fft.action():
            fft.forward(used)
            fft.inverse(used)
        got = fft.real[:used] * fft.inverse_scale
        errors["round_trip"] = max(
            errors["round_trip"], _error(got, field[:used, x], np.abs(field).max())
        )
    calls = fft.counters()
    fft.close()
    return errors, untouched, (calls["forward"], calls["inverse"])


def single_modes(ctx, dims):
    """Plane waves, an impulse and the mean, with coefficients known in closed form.

    Returns per case the largest error over the whole local spectrum, and the ranks that hold
    the excited mode.
    """
    fft = DistributedFFT(ctx, dims, channels=1)
    count = int(np.prod(dims))
    grid = np.meshgrid(*[np.arange(n) for n in dims], indexing="ij")
    begin, end = fft.geometry.x_range
    results = {}
    waves = {"dc": (0, 0, 0), "oblique": (1, dims[1] - 1, 1)}
    for axis, extent in enumerate(dims):
        if extent % 2 == 0:
            waves[f"nyquist_{'xyz'[axis]}"] = tuple(extent // 2 * (a == axis) for a in range(3))
    if dims[2] % 2:
        waves["last_z"] = (0, 0, dims[2] // 2)
    for name, mode in waves.items():
        phase = 2 * np.pi * sum(m * g / n for m, g, n in zip(mode, grid, dims, strict=True))
        # A phase shift gives the pair of coefficients an imaginary part of known sign.
        shift = 0.0 if all(2 * m % n == 0 for m, n in zip(mode, dims, strict=True)) else 0.3
        fft.real[0] = np.cos(phase + shift)[begin:end]
        partner = tuple(-m % n for m, n in zip(mode, dims, strict=True))
        want = np.zeros((1, dims[0], dims[1], dims[2] // 2 + 1), dtype=complex)
        for wave, sign in ((mode, 1), (partner, -1)):
            if wave[2] < want.shape[3]:
                want[(0, *wave)] += count / 2 * np.exp(1j * sign * shift)
        with fft.action():
            fft.forward()
            error = _error(_complex(fft.spectrum), _own_modes(fft, want), count)
        results[name] = (error, fft.geometry.locate_mode(*mode)[0])
    for name, point in (
        ("impulse_origin", (0, 0, 0)),
        ("impulse_last", tuple(n - 1 for n in dims)),
    ):
        impulse = np.zeros(dims)
        impulse[point] = 1.0
        fft.real[0] = impulse[begin:end]
        modes = np.meshgrid(
            np.arange(dims[0]), np.arange(dims[1]), np.arange(dims[2] // 2 + 1), indexing="ij"
        )
        phase = 2 * np.pi * sum(m * p / n for m, p, n in zip(modes, point, dims, strict=True))
        with fft.action():
            fft.forward()
            error = _error(_complex(fft.spectrum), _own_modes(fft, np.exp(-1j * phase)[None]), 1.0)
        results[name] = (error, 0)
    return results


def conjugate_planes(ctx, dims):
    """The spectrum of a real field, gathered: the pairing on the planes that hold both members."""
    fft = DistributedFFT(ctx, dims, channels=1)
    begin, end = fft.geometry.x_range
    field = np.random.default_rng(5).standard_normal(dims)
    fft.real[0] = field[begin:end]
    with fft.action():
        fft.forward()
        mine = _complex(fft.spectrum[0]).copy()
    parts = ctx.transport.allgather_object(mine)
    spectrum = np.concatenate(parts, axis=0)  # (y, z, x), y in rank order
    scale = np.abs(spectrum).max()
    pair_error, self_imag, other_imag = 0.0, 0.0, []
    planes = [k for k in range(dims[2] // 2 + 1) if fft.geometry.plane_weight(k) == 1]
    for k in planes:
        for y, x in np.ndindex(dims[1], dims[0]):
            value, partner = spectrum[y, k, x], spectrum[-y % dims[1], k, -x % dims[0]]
            pair_error = max(pair_error, abs(value - partner.conjugate()) / scale)
            if (2 * y % dims[1], 2 * x % dims[0]) == (0, 0):
                self_imag = max(self_imag, abs(value.imag) / scale)
            else:
                other_imag.append(abs(value.imag) / scale)
    return planes, pair_error, self_imag, min(other_imag, default=None)


def broken(ctx, dims):
    """Two mistakes and the errors they cause: the storage index taken for the y mode, and the
    scale applied twice. Largest value over the ranks."""
    fft = DistributedFFT(ctx, dims, channels=1)
    begin, end = fft.geometry.x_range
    field = np.random.default_rng(6).standard_normal(dims)
    half = np.fft.rfftn(field)
    wave = np.arange(dims[1])
    fft.real[0] = field[begin:end]
    ny = fft.spectrum.shape[1]
    want = np.fft.irfftn(half * wave[None, :, None], s=dims, axes=(0, 1, 2))
    with fft.action():
        fft.forward()
        fft.spectrum[:] *= wave[:ny].reshape(1, ny, 1, 1, 1)  # the offset is missing
        fft.inverse()
    offset = _error(fft.real[0] * fft.inverse_scale, want[begin:end], np.abs(want).max())
    fft.real[0] = field[begin:end]
    with fft.action():
        fft.forward()
        fft.inverse()
    twice = _error(fft.real[0] * fft.inverse_scale**2, field[begin:end], np.abs(field).max())
    return [max(v) for v in zip(*ctx.transport.allgather_object((offset, twice)), strict=True)]


def refused(ctx, where):
    """Rank 1 alone cannot build its local transforms, or builds other ones than its peers."""
    closed = []

    class Recorded(NumpySlabTransforms):
        def close(self):
            closed.append(True)

    class Other(Recorded):
        name = "other"

    def transforms(geometry, channels, dtype):
        if ctx.rank == 1:
            if where == "factory":
                raise MemoryError("no room for the plans")
            return Other(geometry, channels, dtype)
        return Recorded(geometry, channels, dtype)

    try:
        DistributedFFT(ctx, (7, 5, 6), channels=1, transforms=transforms)
        message = "no error"
    except DistributedFFTError as exc:
        message = str(exc)
    errors, *_ = random_fields(ctx, (7, 5, 6), np.float64, {})  # still in step
    return message, len(closed), max(errors.values())


class StepFailure(RuntimeError):
    """The common failure of a step."""


def promised_action(ctx, where, marker_dir):
    """An action promised to a step status; rank 1 fails at ``where`` in its second step.

    ``before``: after the promise and before the first exchange. ``multiplier``: between the
    forward and the inverse transform, which the peers go on to.
    """
    from pathlib import Path

    markers = Path(marker_dir)
    dims = (7, 5, 6)
    fft = DistributedFFT(ctx, dims, channels=1)
    begin, end = fft.geometry.x_range
    field = np.random.default_rng(8).standard_normal(dims)
    status = ctx.status.step_status(failures={"failure": StepFailure}, promises=True)
    record = "projection"
    actions = []

    def project(on_enter=None, failing=None):
        actions.append(failing)
        with fft.action(on_enter):
            if failing == "before":
                raise RuntimeError("local failure before the transform")
            fft.forward()
            if failing == "multiplier":
                (markers / "injected").touch()
                raise RuntimeError("local failure in the multiplier")
            fft.inverse()

    message, errors = "no error", []
    for step in range(3):
        failing = where if ctx.rank == 1 and step == 1 else None
        fft.real[0] = field[begin:end]
        try:
            with status.boundary():
                status.promise(record, project, key=b"slab-projection!")
                project(lambda: status.enter(record), failing)
            status.check()
        except StepFailure as exc:
            message = f"step {step}: {exc}"
            continue
        errors.append(_error(fft.real[0] * fft.inverse_scale, field[begin:end], 1.0))
        (markers / f"rank{ctx.rank}-step{step}").touch()
    return message, errors, len(actions)


def _slab_action(fft, field, half, symbol):
    """A convolution on Taichi storage; the errors of the coefficients and of the result."""
    dtype = field.dtype
    want = np.fft.irfftn(half * symbol, s=field.shape[1:], axes=(1, 2, 3))
    own = _own_modes(fft, half)
    x = slice(*fft.geometry.x_range)
    if fft.real is not None:
        fft.real.from_numpy(np.ascontiguousarray(field[:, x]))
    forward = inverse = 0.0
    with fft.action():
        fft.forward()
        if fft.spectrum is not None:
            forward = _error(_complex(fft.spectrum.to_numpy()), own, np.abs(half).max())
            product = _pairs(own * _own_modes(fft, symbol[None])).astype(dtype)
            fft.spectrum.from_numpy(product)
        fft.inverse()
    if fft.real is not None:
        got = fft.real.to_numpy() * fft.inverse_scale
        inverse = _error(got, want[:, x], np.abs(want).max())
    return forward, inverse


def cufft_slabs(ctx, dims, dtype, staging):
    """The cuFFT slab transforms on Taichi fields between ranks, on a stand-in for cuFFT."""
    from fake_cufft import FakeCufft

    from tifft.Math.cufft_slabs import CufftSlabTransforms

    fake = FakeCufft().install()
    fft = DistributedFFT(
        ctx,
        dims,
        channels=CHANNELS,
        dtype=dtype,
        transforms=CufftSlabTransforms,
        check=True,
        max_staging_elements=staging,
    )
    errors = []
    for trial in range(2):
        rng = np.random.default_rng(20 + trial)
        field = rng.standard_normal((CHANNELS, *dims)).astype(dtype)
        half = np.fft.rfftn(field.astype(np.float64), axes=(1, 2, 3))
        # The transform of a real kernel, so that the product stays the spectrum of a real field.
        errors += _slab_action(fft, field, half, np.fft.rfftn(rng.standard_normal(dims)))
    empty = (fft.real is None, fft.spectrum is None)
    messages = fft.counters()["redistribution"]["messages_sent"]
    fft.close()
    return max(errors), empty, messages, (len(fake.plans), fake.retained)


def cufft_missing_on_one_rank(ctx):
    """Rank 1 alone has no cuFFT library. Every rank must get the error, and none a transform."""
    from fake_cufft import FakeCufft

    from tifft.Math import cufft_fields
    from tifft.Math.cufft_slabs import CufftSlabTransforms

    fake = FakeCufft().install()

    def missing():
        raise RuntimeError("Unable to load cuFFT")

    if ctx.rank == 1:
        cufft_fields._open_cufft = missing
    try:
        DistributedFFT(ctx, (7, 5, 6), channels=1, transforms=CufftSlabTransforms)
        message = "no error"
    except DistributedFFTError as exc:
        message = str(exc)
    errors, *_ = random_fields(ctx, (7, 5, 6), np.float64, {})  # still in step
    return message, (len(fake.plans), fake.retained), max(errors.values())
