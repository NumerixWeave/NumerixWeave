"""Native paths of ``R4_contract_R2``, ``acoustic_mandel_ti`` and ``mandel_to_pattern2_ti``.

Parity runs in f64 on the CPU, native against the Taichi reference. The paths sum in a
different order, so they agree to rounding: each entry is a sum of ``m`` products, each
path is within ``m * eps`` of the exact value relative to the sum of the absolute terms,
and the bound used is twice that (plus a few ulps for the rounded sqrt(2) factors of the
Mandel scaling). Nothing is compared bitwise except the default path against the
reference, which is the same code.
"""

import os

import numpy as np
import pytest
import taichi as ti

from ticonstit import CompositeBoxelMandel as cbm
from ticonstit import _nw_engine
from ticonstit.utils import math_utils

_EPS = float(np.finfo(np.float64).eps)
_S = np.asarray(cbm.MANDEL_SCALE)


@pytest.fixture(autouse=True)
def _taichi():
    ti.init(
        arch=ti.cuda if os.environ.get("TI_BACKEND") == "cuda" else ti.cpu,
        default_fp=ti.f64,
        offline_cache=False,
    )
    yield
    ti.reset()


def _require_native(operations):
    nw = _nw_engine.engine()
    if nw is None:
        pytest.skip("this Taichi has no ti.nw")
    if nw.CAPABILITIES_VERSION < 10:
        pytest.skip("this ti.nw has no inline tensor helpers")
    arch = _nw_engine.current_arch_name()
    for operation in operations:
        if not _nw_engine.supports(operation, dtype="f64", arch=arch):
            pytest.skip(f"this ti.nw has no {operation} for f64 on {arch}")


def _with_path(path, kernel):
    # A new kernel per call: the path is fixed when a kernel is compiled.
    previous = _nw_engine.set_path_override(path)
    try:
        kernel()
    finally:
        _nw_engine.set_path_override(previous)


def _contract(path, C, A):
    n = C.shape[0]
    Cf = ti.Vector.field(81, ti.f64, shape=n)
    Af = ti.Matrix.field(3, 3, ti.f64, shape=n)
    out = ti.Matrix.field(3, 3, ti.f64, shape=n)
    Cf.from_numpy(C.reshape(n, 81))
    Af.from_numpy(A)

    @ti.kernel
    def run():
        for i in Cf:
            out[i] = math_utils.R4_contract_R2(Cf[i], Af[i])

    _with_path(path, run)
    return out.to_numpy()


def _acoustic(path, C6, normals):
    n = C6.shape[0]
    Cf = ti.Matrix.field(6, 6, ti.f64, shape=n)
    nf = ti.Vector.field(3, ti.f64, shape=n)
    out = ti.Matrix.field(3, 3, ti.f64, shape=n)
    Cf.from_numpy(C6)
    nf.from_numpy(normals)

    @ti.kernel
    def run():
        for i in Cf:
            out[i] = cbm.acoustic_mandel_ti(Cf[i], nf[i])

    _with_path(path, run)
    return out.to_numpy()


def _pattern2(path, C6):
    n = C6.shape[0]
    Cf = ti.Matrix.field(6, 6, ti.f64, shape=n)
    out = ti.Matrix.field(6, 6, ti.f64, shape=n)
    Cf.from_numpy(C6)

    @ti.kernel
    def run():
        for i in Cf:
            out[i] = cbm.mandel_to_pattern2_ti(Cf[i])

    _with_path(path, run)
    return out.to_numpy()


def _general_tensor(rng, n):
    """Flat-81 tensors with neither minor nor major symmetry, stiffness-sized."""
    C = 1e10 * rng.standard_normal((n, 3, 3, 3, 3))
    for c in C:
        assert not np.allclose(c, c.transpose(1, 0, 2, 3))  # first minor
        assert not np.allclose(c, c.transpose(0, 1, 3, 2))  # second minor
        assert not np.allclose(c, c.transpose(2, 3, 0, 1))  # major
    return C


def _unit_normals(rng, n):
    v = rng.standard_normal((n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _nonsymmetric_mandel(rng, n):
    C6 = 1e10 * rng.standard_normal((n, 6, 6))
    for c in C6:
        assert not np.allclose(c, c.T)
    return C6


def test_contract_native_matches_reference():
    _require_native(math_utils.CONTRACT_OPERATIONS)
    rng = np.random.default_rng(20261207)
    n = 16
    C = _general_tensor(rng, n)
    A = 1e-3 * rng.standard_normal((n, 3, 3))
    native = _contract(_nw_engine.NATIVE, C, A)
    reference = _contract(_nw_engine.REFERENCE, C, A)
    # 9 products per entry.
    bound = 2 * 9 * _EPS * np.einsum("nijkl,nkl->nij", np.abs(C), np.abs(A))
    assert np.all(np.abs(reference - np.einsum("nijkl,nkl->nij", C, A)) <= bound)
    assert np.all(np.abs(native - reference) <= bound)


def test_acoustic_native_matches_reference():
    _require_native((cbm.ACOUSTIC_OPERATION,))
    rng = np.random.default_rng(20261208)
    n = 16
    C6 = _nonsymmetric_mandel(rng, n)
    normals = _unit_normals(rng, n)
    native = _acoustic(_nw_engine.NATIVE, C6, normals)
    reference = _acoustic(_nw_engine.REFERENCE, C6, normals)
    expected = np.array([cbm.acoustic_mandel(c, v) for c, v in zip(C6, normals)])
    # 36 products of three factors per entry, plus the rounded sqrt(2) of N.
    absN = np.array([np.abs(cbm.mandel_basis(v)) for v in normals])
    magnitude = np.einsum("nai,nab,nbk->nik", absN, np.abs(C6), absN)
    bound = 2 * (36 + 4) * _EPS * magnitude
    assert np.all(np.abs(reference - expected) <= bound)
    assert np.all(np.abs(native - reference) <= bound)


def test_mandel_to_pattern2_native_matches_reference():
    _require_native((cbm.MANDEL_TO_VOIGT_OPERATION,))
    rng = np.random.default_rng(20261209)
    n = 16
    C6 = _nonsymmetric_mandel(rng, n)
    native = _pattern2(_nw_engine.NATIVE, C6)
    reference = _pattern2(_nw_engine.REFERENCE, C6)
    expected = C6 / _S[None, :, None] * _S[None, None, :]
    # Pattern-2 doubles the shear columns of the tensor-component matrix (engine "voigt").
    tensor_voigt = C6 / _S[None, :, None] / _S[None, None, :]
    np.testing.assert_allclose(expected, tensor_voigt * _S[None, None, :] ** 2, rtol=1e-15)
    # One product by a rounded scale ratio per entry, in either path.
    bound = 4 * 2 * _EPS * np.abs(expected)
    assert np.all(np.abs(reference - expected) <= bound)
    assert np.all(np.abs(native - reference) <= bound)


@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda", "metal"], ids=lambda a: f"on_{a}")
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64], ids=["f32", "f64"])
def test_default_selection_per_dtype_and_arch(monkeypatch, arch, dtype):
    """On an engine that provides every helper the default is native in f64 on x64, arm64
    and CUDA and the reference elsewhere; the reference override and upstream Taichi always
    give the reference."""
    operations = (cbm.ACOUSTIC_OPERATION, cbm.MANDEL_TO_VOIGT_OPERATION)
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(cbm.MIN_CAPABILITIES_VERSION))
    previous = _nw_engine.set_path_override(None)
    try:
        native = dtype == ti.f64 and arch in ("x64", "arm64", "cuda")
        expected = _nw_engine.NATIVE if native else _nw_engine.REFERENCE
        assert math_utils.contract_selected_path(dtype) == expected
        for operation in operations:
            assert cbm.selected_path(operation, dtype) == expected
        _nw_engine.set_path_override(_nw_engine.REFERENCE)
        assert math_utils.contract_selected_path(dtype) == _nw_engine.REFERENCE
        for operation in operations:
            assert cbm.selected_path(operation, dtype) == _nw_engine.REFERENCE
        _nw_engine.set_path_override(None)
        monkeypatch.setattr(_nw_engine, "engine", lambda: None)
        assert math_utils.contract_selected_path(dtype) == _nw_engine.REFERENCE
    finally:
        _nw_engine.set_path_override(previous)


def test_default_path_is_the_selected_path_bitwise():
    """Without an override the compiled code is the path the selection picks here."""
    rng = np.random.default_rng(20261210)
    n = 8
    C = _general_tensor(rng, n)
    A = rng.standard_normal((n, 3, 3))
    C6 = _nonsymmetric_mandel(rng, n)
    normals = _unit_normals(rng, n)
    contract = _nw_engine.REFERENCE
    acoustic = pattern2 = _nw_engine.REFERENCE
    if math_utils.contract_selected_path(ti.f64) == _nw_engine.NATIVE:
        contract = _nw_engine.NATIVE
    if cbm.selected_path(cbm.ACOUSTIC_OPERATION, ti.f64) == _nw_engine.NATIVE:
        acoustic = _nw_engine.NATIVE
    if cbm.selected_path(cbm.MANDEL_TO_VOIGT_OPERATION, ti.f64) == _nw_engine.NATIVE:
        pattern2 = _nw_engine.NATIVE
    np.testing.assert_array_equal(_contract(None, C, A), _contract(contract, C, A))
    np.testing.assert_array_equal(_acoustic(None, C6, normals), _acoustic(acoustic, C6, normals))
    np.testing.assert_array_equal(_pattern2(None, C6), _pattern2(pattern2, C6))


class _FakeEngine:
    """An engine that claims every operation, with a chosen capabilities version."""

    def __init__(self, version):
        self.CAPABILITIES_VERSION = version

    def supports(self, operation, **query):
        return True


@pytest.mark.parametrize("version", [9, 10])
def test_native_needs_capabilities_version_10(monkeypatch, version):
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(version))
    arch = _nw_engine.current_arch_name()
    monkeypatch.setattr(
        math_utils,
        "CONTRACT_QUALIFIED",
        frozenset((op, "f64", arch) for op in math_utils.CONTRACT_OPERATIONS),
    )
    operations = (cbm.ACOUSTIC_OPERATION, cbm.MANDEL_TO_VOIGT_OPERATION)
    monkeypatch.setattr(cbm, "QUALIFIED", frozenset((op, "f64", arch) for op in operations))
    previous = _nw_engine.set_path_override(None)
    try:
        expected = _nw_engine.NATIVE if version >= 10 else _nw_engine.REFERENCE
        assert math_utils.contract_selected_path(ti.f64) == expected
        for operation in operations:
            assert cbm.selected_path(operation, ti.f64) == expected
        _nw_engine.set_path_override(_nw_engine.NATIVE)
        if version >= 10:
            assert math_utils.contract_selected_path(ti.f64) == _nw_engine.NATIVE
            for operation in operations:
                assert cbm.selected_path(operation, ti.f64) == _nw_engine.NATIVE
        else:
            with pytest.raises(RuntimeError, match="capabilities version"):
                math_utils.contract_selected_path(ti.f64)
            for operation in operations:
                with pytest.raises(RuntimeError, match="capabilities version"):
                    cbm.selected_path(operation, ti.f64)
    finally:
        _nw_engine.set_path_override(previous)
