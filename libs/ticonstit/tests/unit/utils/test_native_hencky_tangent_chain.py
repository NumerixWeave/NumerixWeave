"""Opt-in PK1 tangent chain of the Hencky brick on ``ti.nw.tensors`` against the reference.

The switch ``use_native_tangent_chain`` replaces only the 4th-order algebra after the
converged 6x6 operator. Here it is turned on through its qualified set, with no path
override, so the spectral switch keeps the reference on both sides and the two kernels
differ in the chain alone. Stress and history then come from the same code and agree to
rounding; the tangent differs by summation order. Every comparison is by a tolerance in units
of the dtype epsilon, scaled by the point's peak value; nothing is compared bitwise.

The brick and the Taichi runtime are built once for the module, and the brick's kernel is
compiled once per side over one field holding every input case. ``TI_BACKEND=cuda`` runs
the module on CUDA.
"""

import gc
import os
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from ticonstit import _nw_engine
from ticonstit.bricks import hencky_anisotropic as ha
from ticonstit.bricks.hencky_anisotropic import HenckyAssociativePlasticityBlock
from ticonstit.criteria import J2Criterion
from ticonstit.Stress_models.PlasticityModels import VoceHardeningModel
from ticonstit.utils import tensor_spectral as ts

_DTYPE = ti.f64
_EPS = float(np.finfo(np.float64).eps)
# Peak-relative bound, f64. The chain is six contractions in sequence: two 9x9 compositions
# (9-term sums) and four leg-3/leg-0 mode products (3-term sums), plus one subtraction:
# 9 + 9 + 3 + 3 + 3 + 3 + 1 = 31 accumulated roundings, so a forward error of about 31 eps
# of the intermediate magnitudes. Those magnitudes exceed the output peak by at most the
# product |C4ep| |dlog| |2 I4s be| |F^-1|^2 over |dP/dF|, below 128 on these inputs; 31 x 128
# rounds up to 4096 eps (9.1e-13). Stress and history run the same code, but in a kernel that
# the compiler fuses differently (FMA contraction on the CPU), and the converged local solve
# can carry that rounding into P at the same order, so they share the bound. A wrong
# component (index, sign, factor 2) is O(1) relative and fails by twelve orders of magnitude.
_TANGENT_RTOL = 4096.0 * _EPS
_STATE_RTOL = _TANGENT_RTOL


@pytest.fixture(scope="module", autouse=True)
def _taichi():
    cuda = os.environ.get("TI_BACKEND") == "cuda"
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cuda if cuda else ti.cpu, default_fp=ti.f64, log_level=ti.WARN)
    if cuda and ti.lang.impl.current_cfg().arch != ti.cuda:
        pytest.fail("CUDA was requested but Taichi selected another backend")
    yield
    gc.collect()
    ti.reset()


def _require_native():
    nw = _nw_engine.engine()
    if nw is None:
        pytest.skip("this Taichi has no ti.nw")
    if nw.CAPABILITIES_VERSION < ha.HENCKY_TANGENT_CHAIN_MIN_CAPABILITIES_VERSION:
        pytest.skip("this ti.nw predates the tensor helpers of the tangent chain")
    arch = _nw_engine.current_arch_name()
    for operation in ha.HENCKY_TANGENT_CHAIN_OPERATIONS:
        if not _nw_engine.supports(operation, dtype="f64", arch=arch):
            pytest.skip(f"this ti.nw has no {operation} for f64 on {arch}")


def _chain_qualified():
    arch = _nw_engine.current_arch_name()
    return frozenset((op, "f64", arch) for op in ha.HENCKY_TANGENT_CHAIN_OPERATIONS)


# --------------------------------------------------------------------------
# Inputs


def _rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


_DELTA = np.array([[0.012, 0.004, 0.0], [0.0, -0.006, 0.002], [0.001, 0.0, -0.004]])


def _cases():
    """``(name, F, expected plastic flag or None)``; ``None`` where either state may occur."""
    cases = [
        ("elastic", np.eye(3) + 0.02 * _DELTA, 0),
        ("elastic_rotated", _rotation((1, 2, 3), 0.4) @ (np.eye(3) + 0.03 * _DELTA), 0),
        ("plastic", np.eye(3) + _DELTA, 1),
        ("plastic_large", np.eye(3) + 4.0 * _DELTA, 1),
        ("identity", np.eye(3), 0),
        ("near_identity", np.eye(3) + 1.0e-10 * _DELTA, 0),
        ("near_identity_isotropic", (1.0 + 1.0e-9) * np.eye(3), 0),
        (
            "nonsymmetric_plastic",
            np.array([[1.01, 0.03, 0.0], [-0.012, 0.995, 0.02], [0.005, -0.004, 0.99]]),
            1,
        ),
        ("nonsymmetric_rotated", _rotation((0, 1, 1), 1.1) @ (np.eye(3) + 1.5 * _DELTA), 1),
    ]
    # Mixed field: a smooth ramp from elastic to plastic with every third point elastic.
    n = 12
    amplitude = 0.02 + 0.98 * (1.0 - np.cos((np.arange(n) + 0.5) * (2.0 * np.pi / n))) / 2.0
    amplitude[::3] = 0.0
    for k, a in enumerate(amplitude):
        cases.append((f"mixed_{k}", np.eye(3) + a * _DELTA, None))
    return cases


_CASES = _cases()


def _block():
    hardening = VoceHardeningModel(
        {
            "sigma0": 300.0,
            "Q_inf": 150.0,
            "b": 12.0,
            "edot0": 1.0,
            "m": 0.0,
            "alpha": 0.0,
            "T_ref": 293.0,
        }
    )
    return HenckyAssociativePlasticityBlock(
        model_config={"K": 160.0e3, "mu": 80.0e3, "rel_tol": 1.0e-14, "abs_tol": 1.0e-14},
        criterion=J2Criterion(),
        hardening=hardening,
        context=SimpleNamespace(ti_type=_DTYPE),
    )


def _evaluate(block):
    """One kernel over every case: ``P``, ``dP/dF``, ``be``, ``ep`` and the two flags."""
    n = len(_CASES)
    F = ti.Matrix.field(3, 3, ti.f64, shape=n)
    F.from_numpy(np.array([case[1] for case in _CASES]))
    P = ti.Matrix.field(3, 3, ti.f64, shape=n)
    be = ti.Matrix.field(3, 3, ti.f64, shape=n)
    dPdF = ti.Vector.field(81, ti.f64, shape=n)
    ep = ti.field(ti.f64, shape=n)
    flags = ti.Vector.field(2, ti.i32, shape=n)

    @ti.kernel
    def run():
        for p in range(n):
            identity = ti.Matrix.identity(ti.f64, 3)
            state = block._default_state(F[p], identity, identity, 0.0)
            P0, A0, be0, ep0, _tau, _dg, _it, conv, plastic = block.eval_pk1_state_diagnostics(
                state, 0.0
            )
            P[p] = P0
            dPdF[p] = A0
            be[p] = be0
            ep[p] = ep0
            flags[p] = ti.Vector([conv, plastic])

    run()
    f = flags.to_numpy()
    return {
        "P": P.to_numpy(),
        "be": be.to_numpy(),
        "dPdF": dPdF.to_numpy(),
        "ep": ep.to_numpy(),
        "converged": f[:, 0],
        "plastic": f[:, 1],
    }


@pytest.fixture(scope="module")
def hencky_block(_taichi):
    return _block()


@pytest.fixture(scope="module")
def chain_reference(hencky_block):
    # Both switches off, so the comparison with ``chain_native`` isolates the chain.
    previous = _nw_engine.set_path_override(None)
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(ha, "HENCKY_TANGENT_CHAIN_QUALIFIED", frozenset())
            mp.setattr(ts, "SPECTRAL_QUALIFIED", frozenset())
            assert not ha.use_native_tangent_chain()
            assert not ts.use_native_spectral()
            return _evaluate(hencky_block)
    finally:
        _nw_engine.set_path_override(previous)


@pytest.fixture(scope="module")
def chain_native(hencky_block):
    _require_native()
    previous = _nw_engine.set_path_override(None)
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(ha, "HENCKY_TANGENT_CHAIN_QUALIFIED", _chain_qualified())
            mp.setattr(ts, "SPECTRAL_QUALIFIED", frozenset())
            assert ha.use_native_tangent_chain()
            assert not ts.use_native_spectral()
            # The kernel is compiled at its first launch, inside the patched selection.
            return _evaluate(hencky_block)
    finally:
        _nw_engine.set_path_override(previous)


# --------------------------------------------------------------------------
# Parity


@pytest.mark.slow
def test_reference_cases_cover_elastic_and_plastic(chain_reference):
    ref = chain_reference
    assert (ref["converged"] == 1).all()
    for k, (name, _F, plastic) in enumerate(_CASES):
        if plastic is not None:
            assert ref["plastic"][k] == plastic, name
    mixed = [k for k, case in enumerate(_CASES) if case[0].startswith("mixed_")]
    assert set(ref["plastic"][mixed]) == {0, 1}


@pytest.mark.slow
def test_native_chain_matches_reference(chain_reference, chain_native):
    ref, nat = chain_reference, chain_native
    np.testing.assert_array_equal(nat["converged"], ref["converged"])
    np.testing.assert_array_equal(nat["plastic"], ref["plastic"])
    for k, (name, _F, _plastic) in enumerate(_CASES):
        for key in ("P", "be"):
            scale = max(np.abs(ref[key][k]).max(), 1.0e-30)
            err = np.abs(nat[key][k] - ref[key][k]).max()
            assert err <= _STATE_RTOL * scale, (name, key, err / scale)
        assert abs(nat["ep"][k] - ref["ep"][k]) <= _STATE_RTOL * max(ref["ep"][k], 1.0), name
        # All 81 components, against the point's peak component.
        scale = max(np.abs(ref["dPdF"][k]).max(), 1.0e-30)
        err = np.abs(nat["dPdF"][k] - ref["dPdF"][k])
        assert err.shape == (81,)
        assert err.max() <= _TANGENT_RTOL * scale, (name, int(err.argmax()), err.max() / scale)


# --------------------------------------------------------------------------
# Selection (no compilation)


@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda", "metal"], ids=lambda a: f"on_{a}")
def test_default_selection_per_arch(monkeypatch, arch):
    """On an engine that provides every operation the chain is native by default in f64 on
    x64, arm64 and CUDA and the reference elsewhere; the reference override and upstream
    Taichi always give the reference."""
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
    monkeypatch.setattr(
        _nw_engine,
        "engine",
        lambda: _FakeEngine(ha.HENCKY_TANGENT_CHAIN_MIN_CAPABILITIES_VERSION),
    )
    previous = _nw_engine.set_path_override(None)
    try:
        native = arch in ("x64", "arm64", "cuda")
        expected = _nw_engine.NATIVE if native else _nw_engine.REFERENCE
        assert ha.tangent_chain_selected_path(ti.f64) == expected
        assert ha.tangent_chain_selected_path(ti.f32) == _nw_engine.REFERENCE
        _nw_engine.set_path_override(_nw_engine.REFERENCE)
        assert ha.tangent_chain_selected_path(ti.f64) == _nw_engine.REFERENCE
        _nw_engine.set_path_override(None)
        monkeypatch.setattr(_nw_engine, "engine", lambda: None)
        assert ha.tangent_chain_selected_path(ti.f64) == _nw_engine.REFERENCE
    finally:
        _nw_engine.set_path_override(previous)


class _FakeEngine:
    """An engine that claims every operation, with a chosen capabilities version."""

    def __init__(self, version):
        self.CAPABILITIES_VERSION = version

    def supports(self, operation, **query):
        return True


@pytest.mark.parametrize("version", [18, 19])
def test_native_chain_needs_capabilities_version_19(monkeypatch, version):
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(version))
    monkeypatch.setattr(ha, "HENCKY_TANGENT_CHAIN_QUALIFIED", _chain_qualified())
    previous = _nw_engine.set_path_override(None)
    try:
        expected = _nw_engine.NATIVE if version >= 19 else _nw_engine.REFERENCE
        assert ha.tangent_chain_selected_path(ti.f64) == expected
        _nw_engine.set_path_override(_nw_engine.NATIVE)
        if version >= 19:
            assert ha.tangent_chain_selected_path(ti.f64) == _nw_engine.NATIVE
        else:
            with pytest.raises(RuntimeError, match="capabilities version >= 19"):
                ha.tangent_chain_selected_path(ti.f64)
    finally:
        _nw_engine.set_path_override(previous)


def test_chain_and_spectral_switches_are_independent(monkeypatch):
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(19))
    arch = _nw_engine.current_arch_name()
    previous = _nw_engine.set_path_override(None)
    try:
        monkeypatch.setattr(ha, "HENCKY_TANGENT_CHAIN_QUALIFIED", _chain_qualified())
        monkeypatch.setattr(ts, "SPECTRAL_QUALIFIED", frozenset())
        assert ha.use_native_tangent_chain()
        assert not ts.use_native_spectral()
        monkeypatch.setattr(ha, "HENCKY_TANGENT_CHAIN_QUALIFIED", frozenset())
        monkeypatch.setattr(
            ts,
            "SPECTRAL_QUALIFIED",
            frozenset((op, "f64", arch) for op in ts.SPECTRAL_OPERATIONS),
        )
        assert ts.use_native_spectral()
        assert not ha.use_native_tangent_chain()
    finally:
        _nw_engine.set_path_override(previous)
