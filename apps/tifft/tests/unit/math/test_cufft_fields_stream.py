"""Stream selection and ordering for field-owned cuFFT workspaces.

From public/ with the workspace installed, run on a capable CUDA engine with
    env -u NW_TIFFT_CUFFT_FENCE python -m pytest -q -m gpu apps/tifft/tests/unit/math/test_cufft_fields_stream.py
or force the measurement path on an older CUDA engine with
    NW_TIFFT_CUFFT_FENCE=0 python -m pytest -q -m gpu apps/tifft/tests/unit/math/test_cufft_fields_stream.py
"""

import json
import logging
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import taichi as ti

from tifft.Math import cufft_fields
from tifft.Math.cufft_fields import MechanicalFieldProjector, _engine_stream
from tifft.Operators.GOps import GOps
from tifft.Sim_managers import unified_manager


@dataclass(frozen=True)
class _BufferInfo:
    ptr: int = 32
    contiguous: bool = True
    strides: tuple = (8,)
    nbytes: int = 48
    context: int = 7


@pytest.mark.parametrize("mode", ["supported", "unsupported", "missing"])
def test_field_pointer_engine_entry(monkeypatch, mode):
    nw = SimpleNamespace(supports=Mock(return_value=mode != "unsupported"))
    if mode != "missing":
        nw.device_buffer = Mock(spec=[], return_value=_BufferInfo())
    monkeypatch.setattr(ti, "nw", nw, raising=False)
    projector = object.__new__(MechanicalFieldProjector)
    projector._device_buffer = cufft_fields._engine_device_buffer()
    projector.real_width = 8
    projector.ctx = SimpleNamespace(value=7)
    projector._sampled_pointer = Mock(spec=[], return_value=64)
    field = object()
    if mode != "supported":
        assert projector._pointer(field, 6) == 64
        projector._sampled_pointer.assert_called_once_with(field, 6)
        return
    nw.supports.assert_called_once_with("runtime.device_buffer", arch=ti.cuda)
    assert projector._pointer(field, 6) == 32
    nw.device_buffer.assert_called_once_with(field)
    for change, reason in [
        ({"contiguous": False}, "not contiguous: byte strides"),
        ({"nbytes": 40}, "not contiguous: expected"),
        ({"context": 8}, "context"),
        ({"ptr": 24}, "aligned"),
    ]:
        nw.device_buffer.return_value = replace(_BufferInfo(), **change)
        with pytest.raises(RuntimeError, match=reason):
            projector._pointer(field, 6)
    nw.device_buffer.side_effect = TypeError("shared dense block")
    with pytest.raises(RuntimeError, match="not contiguous: shared dense block"):
        projector._pointer(field, 6)
    projector._sampled_pointer.assert_not_called()


def test_vector_workspace_exports_both_fields_without_a_sampling_tree(monkeypatch):
    real, spec = object(), object()
    fields = Mock(side_effect=[real, spec])
    builder = Mock()
    export = Mock(spec=[], side_effect=[_BufferInfo(nbytes=192), _BufferInfo(ptr=256, nbytes=384)])
    monkeypatch.setattr(
        ti,
        "nw",
        SimpleNamespace(supports=lambda *a, **kw: True, device_buffer=export),
        raising=False,
    )
    monkeypatch.setattr(ti, "field", fields)
    monkeypatch.setattr(ti, "FieldsBuilder", builder)
    monkeypatch.setattr(cufft_fields.c, "CDLL", lambda name: object())
    monkeypatch.setattr(cufft_fields, "_open_cufft", object)
    monkeypatch.setattr(MechanicalFieldProjector, "_plan", lambda *args: None)

    def bind(lib, name, *args):
        if name in {"cuCtxGetCurrent", "cuDevicePrimaryCtxRetain"}:
            return lambda out, *args: setattr(out._obj, "value", 7)
        return lambda *args: None

    monkeypatch.setattr(cufft_fields, "_bind", bind)
    projector = MechanicalFieldProjector(SimpleNamespace(dims=(2, 2, 2)), vector_green=True)
    assert [call.args for call in export.call_args_list] == [(real,), (spec,)]
    assert (projector.real_ptr, projector.spec_ptr) == (32, 256)
    assert fields.call_count == builder.call_count == 2
    assert not hasattr(projector, "addresses")


@pytest.fixture
def manifest_manager(tmp_path, monkeypatch):
    ns = SimpleNamespace
    manager = object.__new__(unified_manager.UnifiedSimManager)
    manager.config = ns(
        name="stream",
        materials=[],
        allow_pfczm_nonconvex_onset=False,
        physics=ns(damage=ns(model="none", a1_latch="live")),
    )
    monkeypatch.setattr(unified_manager, "experimental_options_in_use", lambda config: ())
    manager._fft_selection = "explicit"
    manager._fft_reason = "configured FFT backend"
    manager._resolved_fft = ns(mechanical_backend="cufft_fields", phase_backend="legacy")
    manager.damage_frozen = False
    manager.grid = ns(dims=(4, 4, 4))
    manager.fft_backend = ns(backend_name="pytorch")
    manager.output_manager = ns(directory=tmp_path)
    manager._bridge = ns(sim_data=manager.grid, mechanical_fixed_point=None)
    manager.jfft_subsolver = ns(green=ns())
    return manager


def _manifest(manager):
    manager._write_manifest([], cufft_fields=manager._cufft_fields_fence())
    return json.loads((manager.output_manager.directory / "manifest.json").read_text())


@pytest.mark.parametrize(
    ("version", "supported", "override", "handle", "mode", "reason", "slot"),
    [
        (None, False, None, 0, "fenced", "no capability", "_field_projector"),
        (7, True, None, 77, "fenced", "no capability", "_phase_projector"),
        (8, False, None, 77, "fenced", "no capability", "_standard_phase_projector"),
        (8, True, "1", 77, "fenced", "forced=1", "_field_fft_projector"),
        (8, True, None, 0, "unfenced", "capability", "_field_projector"),
        (9, True, None, 77, "fenced", "stream not default", "_phase_projector"),
        (8, True, "0", 77, "unfenced", "forced=0", "_standard_phase_projector"),
        (8, True, "0", 0, "unfenced", "forced=0", "_field_projector"),
        (6, False, "0", 0, "unfenced", "forced=0", "_field_fft_projector"),
    ],
)
def test_projector_fence_manifest(
    monkeypatch, caplog, manifest_manager, version, supported, override, handle, mode, reason, slot
):
    monkeypatch.delenv("NW_TIFFT_CUFFT_FENCE", raising=False)
    if override is not None:
        monkeypatch.setenv("NW_TIFFT_CUFFT_FENCE", override)
    nw = SimpleNamespace(
        CAPABILITIES_VERSION=version,
        supports=Mock(return_value=supported),
        cuda_stream=Mock(return_value=handle),
    )
    if version is None:
        monkeypatch.delattr(ti, "nw", raising=False)
    else:
        monkeypatch.setattr(ti, "nw", nw, raising=False)

    def bind(lib, name, *types):
        def call(*args):
            if name in ("cuCtxGetCurrent", "cuDevicePrimaryCtxRetain"):
                args[0]._obj.value = 1
            elif name == "cufftSetStream":
                assert args[1] is cufft_fields._LEGACY_STREAM

        return call

    monkeypatch.setattr(cufft_fields.c, "CDLL", lambda name: None)
    monkeypatch.setattr(cufft_fields, "_bind", bind)
    monkeypatch.setattr(MechanicalFieldProjector, "_sample_addresses", lambda self: None)
    monkeypatch.setattr(
        MechanicalFieldProjector,
        "_pointer",
        lambda self, field, count: 8192 if field is self.spec else 0,
    )
    monkeypatch.setattr(cufft_fields, "_logged_fences", set())
    caplog.set_level(logging.INFO, logger=cufft_fields.__name__)
    manager = manifest_manager
    assert "cufft_fields" not in _manifest(manager)
    for _ in range(2):
        warn = override == "0" and (not supported or handle != 0)
        with pytest.warns(RuntimeWarning, match="measurement") if warn else nullcontext():
            projector = MechanicalFieldProjector(manager.grid)
        try:
            owner = manager.jfft_subsolver.green if slot == "_field_fft_projector" else manager.grid
            setattr(owner, slot, projector)
            assert (projector.fence_mode, projector.fence_reason) == (mode, reason)
            assert projector.fenced == (mode == "fenced")
            assert _manifest(manager)["cufft_fields"] == {
                "fence_mode": projector.fence_mode,
                "fence_reason": projector.fence_reason,
            }
        finally:
            projector.close()
    assert caplog.messages.count(f"cuFFT fields fence_mode={mode} fence_reason={reason}") == 1
    if version and version >= 8 and override != "1":
        nw.supports.assert_called_with("runtime.cuda_stream", arch=ti.cuda)
    else:
        nw.supports.assert_not_called()
    if not supported or version < 8 or override == "1":
        nw.cuda_stream.assert_not_called()


def test_invalid_override(monkeypatch):
    monkeypatch.setenv("NW_TIFFT_CUFFT_FENCE", "")
    with pytest.raises(ValueError, match="NW_TIFFT_CUFFT_FENCE"):
        _engine_stream()


_ROUTES = ("strain", "scalar", "gradient", "form", "diagonal", "vector")


def _apply_route(route, p, source, out, coefficient, real, imag):
    if route == "strain":
        p.apply_green_field(out, source)
    elif route == "scalar":
        return p.phase_laplacian(source)
    elif route == "gradient":
        return p.phase_gradient(source)
    elif route == "form":
        return p.phase_gradient_form(source, coefficient)
    elif route == "diagonal":
        return p.phase_gradient_diagonal(source, coefficient)
    else:
        p.apply_vector_green(out, source, real, imag)
    return out


@pytest.mark.parametrize("route", _ROUTES)
def test_transform_order(monkeypatch, route):
    events = []
    p = object.__new__(MechanicalFieldProjector)
    p.sd = SimpleNamespace(dims=(5, 6, 4))
    field = SimpleNamespace(shape=p.sd.dims, dtype=ti.f64, n=3, m=3)
    p.dtype = ti.f64
    p.ready = p.scalar_phase = p.phase_flux = p.vector_green = True
    p.handles = list(range(4))
    p.spec_ptr, p.real_ptr, p.stream = 10, 20, 30
    p.n_real = 120
    p.stress = p._phase_gradient_vector = p._phase_grad_square = field
    p.calls = p.waits = 0
    p.wait = lambda stream: None
    monkeypatch.setattr(ti, "sync", Mock())
    for name in (
        "_check_context",
        "_pack",
        "_green",
        "_unpack",
        "_pack_scalar",
        "_phase_lap",
        "_unpack_scalar",
        "_phase_gradient_spectrum",
        "_unpack_phase_gradient",
        "_phase_weight_flux",
        "_phase_divergence_spectrum",
        "_square_phase_gradient",
        "_save_phase_coefficient_spectrum",
        "_correlate_phase_spectra",
        "_pack_vector",
        "_apply_inverse_green",
        "_unpack_vector",
        "forward",
        "inverse",
    ):
        setattr(p, name, lambda *args, name=name: events.append((name, args)))

    p.fenced = True
    _apply_route(route, p, field, field, field, field, field)
    expected = events.copy()
    assert {"forward", "inverse"} <= {name for name, _ in expected}
    events.clear()
    p.fenced = False
    p.waits = 0
    _apply_route(route, p, field, field, field, field, field)
    assert p.waits == 0
    assert events == expected


@pytest.fixture
def cuda_grid(require_cufft):
    ti.reset()
    ti.init(
        arch=ti.cuda,
        default_fp=ti.f64,
        enable_fallback=False,
        fast_math=False,
        kernel_profiler=False,
        debug=False,
    )
    if _engine_stream()[0] != "unfenced":
        pytest.skip("Requires a default engine CUDA stream or NW_TIFFT_CUFFT_FENCE=0")
    dims = (9, 8, 7)
    gops = GOps(dims, 1, 1.0, freq="Standard", ndim=3, default_fp=ti.f64)
    xr, xi = (ti.Vector.field(4, ti.f64, shape=dims) for _ in range(2))
    gops.fill_Xi_complex(xr, xi)
    return SimpleNamespace(dims=dims, GOps=gops, Xis=xr, Xis_imag=xi, xi_flag=False)


def _projector_pair(stack, sd, monkeypatch, **options):
    shared = MechanicalFieldProjector(sd, **options)
    stack.callback(shared.close)
    assert shared.fenced is False
    monkeypatch.setenv("NW_TIFFT_CUFFT_FENCE", "1")
    fenced = MechanicalFieldProjector(sd, **options)
    stack.callback(fenced.close)
    assert fenced.fenced is True
    return shared, fenced


@pytest.mark.gpu
@pytest.mark.parametrize("route", _ROUTES)
def test_shared_stream_matches_fenced(cuda_grid, monkeypatch, route):
    dims = cuda_grid.dims
    rng = np.random.default_rng(510)
    coefficient = ti.field(ti.f64, shape=dims)
    coefficient.from_numpy(rng.uniform(0.5, 2.0, dims))
    real = imag = out = None
    if route == "strain":
        source, out = (ti.Matrix.field(3, 3, ti.f64, shape=dims) for _ in range(2))
        shape = (*dims, 3, 3)
    elif route == "vector":
        source, out = (ti.Vector.field(3, ti.f64, shape=dims) for _ in range(2))
        packed = (*dims[:2], dims[2] // 2 + 1)
        real, imag = (ti.Matrix.field(3, 3, ti.f64, shape=packed) for _ in range(2))
        real.from_numpy(np.broadcast_to(np.diag([0.5, 2.0, 3.0]), (*packed, 3, 3)).copy())
        imag.fill(0)
        shape = (*dims, 3)
    else:
        source = ti.field(ti.f64, shape=dims)
        shape = dims
    source.from_numpy(rng.normal(size=shape))
    with ExitStack() as stack:
        shared, fenced = _projector_pair(
            stack,
            cuda_grid,
            monkeypatch,
            scalar_phase=route not in ("strain", "vector"),
            phase_flux=route in ("gradient", "form", "diagonal"),
            vector_green=route == "vector",
        )
        args = (source, out, coefficient, real, imag)
        expected = _apply_route(route, fenced, *args).to_numpy()
        assert np.isfinite(expected).all() and np.any(expected)
        if out is not None:
            out.fill(float("nan"))
        for _ in range(50):
            result = _apply_route(route, shared, *args)
        assert shared.waits == 0
        # Only host waits differ, so a bitwise discrepancy signals lost ordering.
        np.testing.assert_array_equal(result.to_numpy().view(np.uint64), expected.view(np.uint64))


@ti.kernel
def _rewrite_strain(field: ti.template(), step: ti.i32):
    for x, y, z in field:
        value = ti.u32(x + 13 * y + 127 * z + 1 + step)
        for _ in range(2048):
            value ^= value << 13
            value ^= value >> 17
            value ^= value << 5
        field[x, y, z] = ti.Matrix.identity(ti.f64, 3) * (ti.cast(value, ti.f64) * (2.0**-32))


@pytest.mark.gpu
def test_repeated_strain_rewrites(cuda_grid, monkeypatch):
    source, out = (ti.Matrix.field(3, 3, ti.f64, shape=cuda_grid.dims) for _ in range(2))
    with ExitStack() as stack:
        shared, fenced = _projector_pair(stack, cuda_grid, monkeypatch)
        _rewrite_strain(source, 199)
        fenced.apply_green_field(out, source)
        expected = out.to_numpy()
        assert np.isfinite(expected).all() and np.any(expected)
        out.fill(float("nan"))
        for step in range(200):
            _rewrite_strain(source, step)
            shared.apply_green_field(out, source)
        assert shared.waits == 0
        np.testing.assert_array_equal(out.to_numpy().view(np.uint64), expected.view(np.uint64))
