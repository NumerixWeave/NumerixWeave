"""Four-leg tensor transform adapter: reference against einsum, native parity, autodiff path."""

import os

import numpy as np
import pytest
import taichi as ti

from ticonstit import _nw_engine
from ticonstit.utils import native_tensor

PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


@pytest.fixture(autouse=True)
def _taichi():
    arch = ti.cuda if os.environ.get("TI_BACKEND") == "cuda" else ti.cpu
    ti.init(arch=arch, default_fp=ti.f64, offline_cache=False)
    yield
    ti.reset()


def _minor_symmetric(rng, n):
    C = rng.standard_normal((n, 3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    C[:, i, j, k, l] = C[:, min(i, j), max(i, j), min(k, l), max(k, l)]
    return C


def _ref(C, A):
    return np.einsum("nia,njb,nkc,nld,nabcd->nijkl", A, A, A, A, C)


def _mandel(C):
    M = np.empty((C.shape[0], 6, 6))
    for a, (p, q) in enumerate(PAIRS):
        for b, (r, s) in enumerate(PAIRS):
            w = (1.0 if p == q else np.sqrt(2.0)) * (1.0 if r == s else np.sqrt(2.0))
            M[:, a, b] = w * C[:, p, q, r, s]
    return M


def _run(representation, C, A, path, dtype=ti.f64):
    n, size = C.shape[0], C.shape[1]
    Cf = ti.Matrix.field(size, size, dtype, shape=n)
    Af = ti.Matrix.field(3, 3, dtype, shape=n)
    out = ti.Matrix.field(size, size, dtype, shape=n)
    Cf.from_numpy(C)
    Af.from_numpy(A)
    func = (
        native_tensor.tensor4_transform_full
        if representation == "full"
        else native_tensor.tensor4_transform_mandel
    )

    @ti.kernel
    def run():
        for i in Cf:
            out[i] = func(Cf[i], Af[i])

    previous = _nw_engine.set_path_override(path)
    try:
        run()
    finally:
        _nw_engine.set_path_override(previous)
    return out.to_numpy()


def _paths():
    paths = [_nw_engine.REFERENCE]
    if _nw_engine.supports(native_tensor.OPERATION, arch=_nw_engine.current_arch_name()):
        paths.append(_nw_engine.NATIVE)
    return paths


def test_reference_full_and_mandel_match_einsum():
    rng = np.random.default_rng(3)
    n = 12
    C = _minor_symmetric(rng, n)
    F = np.eye(3) + 0.3 * rng.standard_normal((n, 3, 3))
    A = np.linalg.inv(F)
    expected = _ref(C, A)
    scale = np.abs(_ref(np.abs(C), np.abs(A))).max()
    for path in _paths():
        full = _run("full", C.reshape(n, 9, 9), A, path)
        np.testing.assert_allclose(full, expected.reshape(n, 9, 9), rtol=0, atol=1e-13 * scale)
        mandel = _run("mandel", _mandel(C), A, path)
        np.testing.assert_allclose(mandel, _mandel(expected), rtol=0, atol=4e-13 * scale)


# Both sums of 81 products of unit-scale factors round within a few hundred eps of the
# largest entry; 1e-13 is about 450 eps in f64, and the f32 bound is the same multiple.
_PARITY_ATOL = {"f64": 1e-13, "f32": 450 * float(np.finfo(np.float32).eps)}


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64], ids=["f32", "f64"])
def test_native_and_reference_agree_to_rounding(dtype):
    if _nw_engine.NATIVE not in _paths():
        pytest.skip("this Taichi has no native tensor4_transform")
    rng = np.random.default_rng(4)
    n = 16
    C = _minor_symmetric(rng, n)
    Q, _ = np.linalg.qr(rng.standard_normal((n, 3, 3)))
    np_dtype = np.float32 if dtype == ti.f32 else np.float64
    Q = Q.astype(np_dtype)
    for representation, data in (("full", C.reshape(n, 9, 9)), ("mandel", _mandel(C))):
        data = data.astype(np_dtype)
        native = _run(representation, data, Q, _nw_engine.NATIVE, dtype)
        reference = _run(representation, data, Q, _nw_engine.REFERENCE, dtype)
        atol = _PARITY_ATOL[str(dtype)] * np.abs(data).max()
        np.testing.assert_allclose(native, reference, rtol=0, atol=atol)


@pytest.mark.parametrize("arch", ["cuda", "arm64", "x64"], ids=lambda a: f"on_{a}")
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("representation", ["mandel", "full"])
def test_default_transform_path(monkeypatch, arch, dtype, representation):
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
    monkeypatch.setattr(_nw_engine, "supports", lambda operation, **query: True)
    previous = _nw_engine.set_path_override(None)
    try:
        assert native_tensor.selected_path(dtype, representation) == "native"
        _nw_engine.set_path_override(_nw_engine.REFERENCE)
        assert native_tensor.selected_path(dtype, representation) == "reference"
    finally:
        _nw_engine.set_path_override(previous)
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: "metal")
    assert native_tensor.selected_path(dtype, representation) == "reference"


@pytest.mark.parametrize("arch", ["cuda", "arm64", "x64"], ids=lambda a: f"on_{a}")
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_opt_in_selects_native_wherever_the_engine_provides_it(monkeypatch, arch, dtype):
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
    monkeypatch.setattr(_nw_engine, "supports", lambda operation, **query: True)
    previous = _nw_engine.set_path_override(None)
    try:
        assert native_tensor.selected_path(dtype, "mandel", True) == "native"
    finally:
        _nw_engine.set_path_override(previous)


def test_opt_in_falls_back_without_the_engine_operation(monkeypatch):
    monkeypatch.setattr(_nw_engine, "supports", lambda operation, **query: False)
    previous = _nw_engine.set_path_override(None)
    try:
        assert native_tensor.selected_path(ti.f64, "mandel", True) == "reference"
    finally:
        _nw_engine.set_path_override(previous)


def test_global_reference_override_takes_precedence_over_opt_in(monkeypatch):
    monkeypatch.setattr(_nw_engine, "supports", lambda operation, **query: True)
    previous = _nw_engine.set_path_override(_nw_engine.REFERENCE)
    try:
        assert native_tensor.selected_path(ti.f64, "mandel", True) == "reference"
    finally:
        _nw_engine.set_path_override(previous)


def test_forced_native_keeps_cached_kernel_path(monkeypatch):
    if _nw_engine.NATIVE not in _paths():
        pytest.skip("this Taichi has no native tensor4_transform")
    monkeypatch.setattr(native_tensor, "QUALIFIED", frozenset())

    @ti.kernel
    def probe(specialization: ti.template()) -> ti.i32:
        return ti.static(native_tensor.selected_path(ti.f64, "mandel") == "native")

    assert probe(0) == 0
    with native_tensor.forced_native(ti.f64):
        assert probe(0) == 0
        assert probe(1) == 1
    assert probe(1) == 1
    assert probe(2) == 0


def test_upstream_taichi_selects_the_reference():
    if _nw_engine.engine() is not None:
        pytest.skip("running on NW_Engine")

    @ti.kernel
    def probe() -> ti.i32:
        return 1 if ti.static(native_tensor.selected_path(ti.f64, "mandel") == "reference") else 0

    assert probe() == 1


def test_differentiated_kernels_select_the_reference():
    """The path is chosen per compilation; the reverse-mode compile must take the reference.

    The kernel bakes 1 (reference) or 2 (native) into its body when it is compiled, so the
    gradient seen by ``y`` names the path of the gradient kernel.
    """
    x = ti.field(ti.f64, shape=(), needs_grad=True)
    y = ti.field(ti.f64, shape=(), needs_grad=True)

    def factor():
        return 1.0 if native_tensor.selected_path(ti.f64, "mandel") == _nw_engine.REFERENCE else 2.0

    @ti.kernel
    def run():
        x[None] += ti.static(factor()) * y[None]

    native = _paths()[-1] == _nw_engine.NATIVE
    previous = _nw_engine.set_path_override(_nw_engine.NATIVE if native else None)
    try:
        y[None] = 1.0
        run()
        x.grad[None] = 1.0
        run.grad()
    finally:
        _nw_engine.set_path_override(previous)
    assert x[None] == (2.0 if native else 1.0)
    assert y.grad[None] == 1.0
