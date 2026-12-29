"""NW_Engine spectral adapters of ``tensor_spectral`` and their use in the Hencky brick.

Parity runs in f64 on the CPU, each adapter against its Taichi reference and both against
values built from a known eigen-decomposition ``A = Q diag(lam) Q^T``. Bounds, with ``eps``
the f64 machine epsilon, ``S`` the largest root (the largest entry up to a factor 3) and
``kappa = lam_max / lam_min``:

* eigenvalues of either solver carry an absolute error up to ``32 eps S`` and the vectors
  are orthonormal to ``32 eps``, so ``ln`` is within ``(32 kappa + 192 max|ln lam|) eps``,
  ``exp`` within ``(32 S + 192) eps exp(lam_max)``;
* the log derivative is within ``(64 (kappa + S / gap) + 1200) eps / lam_min``, ``gap`` the
  smallest gap of a pair that takes the secant (relative gap above 1e-6): the secant divides
  the eigenvalue error by the gap; pairs inside the band take ``1 / mid`` in both paths;
* native against reference: twice the bound of one path.

Near isotropy (scaled deviator below the reference's 1e-12 guard, and ``F = 1.01 I``) the
reference returns the mean of the diagonal on purpose; the engine resolves the deviator, so
there the engine path is checked against the series of ``ln`` and its derivative instead of
against the reference. Nothing is compared bitwise except the default path against the
reference, which is the same code.

``TI_BACKEND=cuda`` runs the module on CUDA. The Taichi runtime and the Hencky brick are
built once for the module, and the brick's kernels once per path; the offline cache stays
as configured (its key is taken from the compiled IR, so the two paths never share an
entry).
"""

import gc
import os
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from ticonstit import _nw_engine
from ticonstit.bricks.hencky_anisotropic import HenckyAssociativePlasticityBlock
from ticonstit.criteria import J2Criterion
from ticonstit.Stress_models.PlasticityModels import VoceHardeningModel
from ticonstit.utils import tensor_spectral as ts

_EPS = float(np.finfo(np.float64).eps)
_NEAR_RTOL = 1e-6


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
    if nw.CAPABILITIES_VERSION < ts.SPECTRAL_MIN_CAPABILITIES_VERSION:
        pytest.skip("this ti.nw has no decomposition-based spectral helpers")
    arch = _nw_engine.current_arch_name()
    for operation in ts.SPECTRAL_OPERATIONS:
        if not _nw_engine.supports(operation, dtype="f64", arch=arch):
            pytest.skip(f"this ti.nw has no {operation} for f64 on {arch}")


def _with_path(path, kernel):
    # A new kernel per call: the path is fixed when a kernel is compiled.
    previous = _nw_engine.set_path_override(path)
    try:
        kernel()
    finally:
        _nw_engine.set_path_override(previous)


# --------------------------------------------------------------------------
# Kernels


def _run_mat3(func, A):
    n = A.shape[0]
    Af = ti.Matrix.field(3, 3, ti.f64, shape=n)
    out = ti.Matrix.field(3, 3, ti.f64, shape=n)
    Af.from_numpy(A)

    @ti.kernel
    def run():
        for i in Af:
            out[i] = func(Af[i])

    run()
    return out.to_numpy()


def _run_r4(func, A):
    n = A.shape[0]
    Af = ti.Matrix.field(3, 3, ti.f64, shape=n)
    out = ti.Vector.field(81, ti.f64, shape=n)
    Af.from_numpy(A)

    @ti.kernel
    def run():
        for i in Af:
            out[i] = func(Af[i])

    run()
    return out.to_numpy().reshape(n, 3, 3, 3, 3)


def _run_combined(A):
    n = A.shape[0]
    Af = ti.Matrix.field(3, 3, ti.f64, shape=n)
    log_out = ti.Matrix.field(3, 3, ti.f64, shape=n)
    dlog_out = ti.Vector.field(81, ti.f64, shape=n)
    Af.from_numpy(A)

    @ti.kernel
    def run():
        for i in Af:
            log_a, dlog_a = ts.spd_log_dlog_nw(Af[i])
            log_out[i] = log_a
            dlog_out[i] = dlog_a

    run()
    return log_out.to_numpy(), dlog_out.to_numpy().reshape(n, 3, 3, 3, 3)


# --------------------------------------------------------------------------
# Inputs and exact values


def _rotation(rng):
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    return q * np.sign(np.diag(r))


def _from_spectrum(Q, lam):
    A = Q @ np.diag(lam) @ Q.T
    return 0.5 * (A + A.T)


# Principal values of be: well separated, exactly repeated, nearly repeated inside the
# midpoint band (relative gap 1e-9) and outside it (1e-4), and a wide spectrum.
_LOG_SPECTRA = (
    (0.5, 1.3, 2.7),
    (0.8, 1.7, 1.7),
    (0.6, 0.6, 2.2),
    (0.9, 1.5, 1.5 * (1.0 + 1e-9)),
    (0.9, 1.5, 1.5 * (1.0 + 1e-4)),
    (1e-2, 1.0, 40.0),
)

# Principal values of a Hencky strain for exp: of either sign, repeated and nearly repeated.
_EXP_SPECTRA = (
    (-0.4, 0.15, 0.7),
    (-0.2, 0.3, 0.3),
    (0.1, 0.25, 0.25 + 1e-9),
    (-1.5, 0.0, 2.0),
)


def _cases(spectra, seed):
    rng = np.random.default_rng(seed)
    Qs = [_rotation(rng) for _ in spectra]
    lams = [np.asarray(lam, dtype=float) for lam in spectra]
    A = np.array([_from_spectrum(Q, lam) for Q, lam in zip(Qs, lams)])
    return Qs, lams, A


def _secant_log(a, b):
    # (ln a - ln b) / (a - b) without cancellation: a - b is exact for close a, b.
    if a == b:
        return 1.0 / a
    return np.log1p((a - b) / b) / (a - b)


def _exact_log(Q, lam):
    return Q @ np.diag(np.log(lam)) @ Q.T


def _exact_exp(Q, lam):
    return Q @ np.diag(np.exp(lam)) @ Q.T


def _exact_dlog(Q, lam):
    g = np.array([[_secant_log(lam[a], lam[b]) for b in range(3)] for a in range(3)])
    return np.einsum("ab,ia,jb,ka,lb->ijkl", g, Q, Q, Q, Q)


def _log_bound(lam):
    kappa = lam.max() / lam.min()
    return (32.0 * kappa + 192.0 * np.abs(np.log(lam)).max() + 8.0) * _EPS


def _exp_bound(lam):
    return (32.0 * np.abs(lam).max() + 192.0 + 8.0) * _EPS * np.exp(lam.max())


def _dlog_bound(lam):
    S = lam.max()
    gaps = [
        abs(lam[a] - lam[b])
        for a in range(3)
        for b in range(a + 1, 3)
        if abs(lam[a] - lam[b]) > _NEAR_RTOL * max(lam[a], lam[b])
    ]
    cond = S / lam.min() + (S / min(gaps) if gaps else 0.0)
    return (64.0 * cond + 1200.0) * _EPS / lam.min()


# --------------------------------------------------------------------------
# Adapter parity


def test_spd_log_native_matches_reference():
    _require_native()
    Qs, lams, A = _cases(_LOG_SPECTRA, 20261208)
    native = _run_mat3(ts.spd_log_nw, A)
    reference = _run_mat3(ts.spd_log, A)
    for n, (Q, lam) in enumerate(zip(Qs, lams)):
        bound = _log_bound(lam)
        exact = _exact_log(Q, lam)
        assert np.abs(reference[n] - exact).max() <= bound, lam
        assert np.abs(native[n] - exact).max() <= bound, lam
        assert np.abs(native[n] - reference[n]).max() <= 2.0 * bound, lam


def test_spd_exp_native_matches_reference():
    _require_native()
    Qs, lams, A = _cases(_EXP_SPECTRA, 20261209)
    native = _run_mat3(ts.spd_exp_nw, A)
    reference = _run_mat3(ts.spd_exp, A)
    for n, (Q, lam) in enumerate(zip(Qs, lams)):
        bound = _exp_bound(lam)
        exact = _exact_exp(Q, lam)
        assert np.abs(reference[n] - exact).max() <= bound, lam
        assert np.abs(native[n] - exact).max() <= bound, lam
        assert np.abs(native[n] - reference[n]).max() <= 2.0 * bound, lam


def test_dlog_spd_native_matches_reference():
    _require_native()
    Qs, lams, A = _cases(_LOG_SPECTRA, 20261210)
    native = _run_r4(ts.dlog_spd_nw, A)
    reference = _run_r4(ts.dlog_spd, A)
    for n, (Q, lam) in enumerate(zip(Qs, lams)):
        bound = _dlog_bound(lam)
        exact = _exact_dlog(Q, lam)
        assert np.abs(reference[n] - exact).max() <= bound, lam
        assert np.abs(native[n] - exact).max() <= bound, lam
        assert np.abs(native[n] - reference[n]).max() <= 2.0 * bound, lam
        # Full operator in both layouts: major-symmetric, not minor-symmetric.
        np.testing.assert_allclose(
            native[n], native[n].transpose(2, 3, 0, 1), rtol=0.0, atol=4.0 * _EPS / lam.min()
        )


def test_combined_log_and_derivative_match_the_single_adapters_and_reference():
    _require_native()
    _Qs, lams, A = _cases(_LOG_SPECTRA, 20261211)
    log_c, dlog_c = _run_combined(A)
    log_s = _run_mat3(ts.spd_log_nw, A)
    dlog_s = _run_r4(ts.dlog_spd_nw, A)
    log_r = _run_mat3(ts.spd_log, A)
    dlog_r = _run_r4(ts.dlog_spd, A)
    for n, lam in enumerate(lams):
        # Same decomposition code and arithmetic; a different compilation may round apart.
        assert np.abs(log_c[n] - log_s[n]).max() <= 4.0 * _EPS * max(1.0, np.abs(log_s[n]).max())
        assert np.abs(dlog_c[n] - dlog_s[n]).max() <= 4.0 * _EPS * np.abs(dlog_s[n]).max()
        assert np.abs(log_c[n] - log_r[n]).max() <= 2.0 * _log_bound(lam)
        assert np.abs(dlog_c[n] - dlog_r[n]).max() <= 2.0 * _dlog_bound(lam)


# --------------------------------------------------------------------------
# Near isotropy: engine path against the exact value


def _near_isotropic(seed):
    """``F = 1.01 I`` (``be = F F^T``, exactly isotropic) and ``be`` with a deviator of
    relative size 1e-13, inside the reference's 1e-12 isotropy guard."""
    c = 1.01 * 1.01
    F = 1.01 * np.eye(3)
    exact_iso = F @ F.T
    rng = np.random.default_rng(seed)
    D = rng.standard_normal((3, 3))
    D = 0.5 * (D + D.T)
    D /= np.abs(D).max()
    perturbed = c * np.eye(3) + (1e-13 * c) * D
    A = np.array([exact_iso, 0.5 * (perturbed + perturbed.T)])
    # X = (A - c I) / c is formed from the stored A: the diagonal differences are exact.
    X = (A - c * np.eye(3)) / c
    return c, A, X


def _series_log(c, X):
    X2 = X @ X
    return np.log(c) * np.eye(3) + X - 0.5 * X2 + (X2 @ X) / 3.0


def _series_dlog(c, X):
    # d ln(c (I + X)) [H] = (H - (X H + H X) / 2 + (X^2 H + X H X + H X^2) / 3) / c for
    # H = e_k e_l^T; the next term is of order |X|^3 ~ 1e-39.
    d = np.eye(3)
    X2 = X @ X
    D = (
        np.einsum("ik,jl->ijkl", d, d)
        - 0.5 * (np.einsum("ik,jl->ijkl", X, d) + np.einsum("ik,lj->ijkl", d, X))
        + (
            np.einsum("ik,jl->ijkl", X2, d)
            + np.einsum("ik,lj->ijkl", X, X)
            + np.einsum("ik,lj->ijkl", d, X2)
        )
        / 3.0
    )
    return D / c


def test_native_log_is_exact_near_isotropy():
    """The reference may differ here (its guard drops a deviator up to 1e-12 of the scale);
    the engine resolves it, so its result is checked against the series of ``ln``."""
    _require_native()
    c, A, X = _near_isotropic(20261212)
    native = _run_mat3(ts.spd_log_nw, A)
    log_c, dlog_c = _run_combined(A)
    dlog_n = _run_r4(ts.dlog_spd_nw, A)
    # Eigenvalue error 32 eps c, orthonormality 32 eps; inside the cluster a vector error
    # eps c / gap meets a spread of ln of order gap / c, which is again of order eps.
    log_bound = 128.0 * _EPS
    dlog_bound = 1024.0 * _EPS / c
    for n in range(A.shape[0]):
        exact_log = _series_log(c, X[n])
        exact_dlog = _series_dlog(c, X[n])
        assert np.abs(native[n] - exact_log).max() <= log_bound
        assert np.abs(log_c[n] - exact_log).max() <= log_bound
        assert np.abs(dlog_n[n] - exact_dlog).max() <= dlog_bound
        assert np.abs(dlog_c[n] - exact_dlog).max() <= dlog_bound


def test_native_exp_is_exact_near_isotropy():
    _require_native()
    c, _A, X = _near_isotropic(20261213)
    h = np.log(c)
    E = np.array([h * np.eye(3) + h * Xn for Xn in X])
    E = 0.5 * (E + E.transpose(0, 2, 1))
    native = _run_mat3(ts.spd_exp_nw, E)
    for n in range(E.shape[0]):
        Y = E[n] - h * np.eye(3)
        exact = np.exp(h) * (np.eye(3) + Y + 0.5 * (Y @ Y))
        assert np.abs(native[n] - exact).max() <= _exp_bound(np.array([h, h, h]))


def test_native_nonfinite_input_gives_nan():
    """The engine reports non-finite input by status; the adapters keep the reference's
    behaviour of a non-finite result, which callers screen for."""
    _require_native()
    A = np.array([np.eye(3), np.eye(3)])
    A[1, 0, 0] = np.inf
    assert np.isnan(_run_mat3(ts.spd_log_nw, A)[1]).all()
    assert np.isnan(_run_mat3(ts.spd_exp_nw, A)[1]).all()
    assert np.isnan(_run_r4(ts.dlog_spd_nw, A)[1]).all()
    assert np.isfinite(_run_mat3(ts.spd_log_nw, A)[0]).all()


# --------------------------------------------------------------------------
# Path selection


@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda", "metal"], ids=lambda a: f"on_{a}")
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64], ids=["f32", "f64"])
def test_default_selection_per_dtype_and_arch(monkeypatch, arch, dtype):
    """On an engine that provides every operation the default is native in f64 on x64, arm64
    and CUDA and the reference elsewhere; the reference override and upstream Taichi always
    give the reference."""
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
    monkeypatch.setattr(
        _nw_engine, "engine", lambda: _FakeEngine(ts.SPECTRAL_MIN_CAPABILITIES_VERSION)
    )
    previous = _nw_engine.set_path_override(None)
    try:
        native = dtype == ti.f64 and arch in ("x64", "arm64", "cuda")
        expected = _nw_engine.NATIVE if native else _nw_engine.REFERENCE
        assert ts.spectral_selected_path(dtype) == expected
        _nw_engine.set_path_override(_nw_engine.REFERENCE)
        assert ts.spectral_selected_path(dtype) == _nw_engine.REFERENCE
        _nw_engine.set_path_override(None)
        monkeypatch.setattr(_nw_engine, "engine", lambda: None)
        assert ts.spectral_selected_path(dtype) == _nw_engine.REFERENCE
    finally:
        _nw_engine.set_path_override(previous)


_K, _MU = 160.0e3, 80.0e3
_F_PLASTIC = np.array([[1.012, 0.004, 0.0], [0.0, 0.994, 0.002], [0.001, 0.0, 0.996]])


def _hencky_block():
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
        model_config={"K": _K, "mu": _MU, "rel_tol": 1.0e-14, "abs_tol": 1.0e-14},
        criterion=J2Criterion(),
        hardening=hardening,
        context=SimpleNamespace(ti_type=ti.f64),
    )


def _hencky(path, block):
    """Tangent entry and tangent-free entry at one plastic F (index 0 and 1 of P and be)."""
    F = ti.Matrix.field(3, 3, ti.f64, shape=())
    F[None] = _F_PLASTIC.tolist()
    P = ti.Matrix.field(3, 3, ti.f64, shape=2)
    be = ti.Matrix.field(3, 3, ti.f64, shape=2)
    dPdF = ti.Vector.field(81, ti.f64, shape=())
    scalars = ti.field(ti.f64, shape=3)

    @ti.kernel
    def run():
        # One offloaded task: a top-level call of the block entry would split its inner loops
        # into separate tasks.
        for _ in range(1):
            identity = ti.Matrix.identity(ti.f64, 3)
            state = block._default_state(F[None], identity, identity, 0.0)
            P0, A0, be0, ep0, _tau, _dg, _it, conv, plastic = block.eval_pk1_state_diagnostics(
                state, 0.0
            )
            P1, be1, _ep1 = block.eval_pk1_stress_state(state, 0.0)
            P[0] = P0
            P[1] = P1
            be[0] = be0
            be[1] = be1
            dPdF[None] = A0
            scalars[0] = ep0
            scalars[1] = conv
            scalars[2] = plastic

    _with_path(path, run)
    s = scalars.to_numpy()
    return {
        "P": P.to_numpy(),
        "be": be.to_numpy(),
        "dPdF": dPdF.to_numpy(),
        "ep": s[0],
        "converged": int(s[1]),
        "plastic": int(s[2]),
    }


# The brick's kernels dominate the file's run time, so the brick is built once for the
# module and each path's kernel compiled once; the tests below share the results.
@pytest.fixture(scope="module")
def hencky_block(_taichi):
    return _hencky_block()


@pytest.fixture(scope="module")
def hencky_reference(hencky_block):
    """Results of the default path and of the forced reference path."""
    return _hencky(None, hencky_block), _hencky(_nw_engine.REFERENCE, hencky_block)


@pytest.fixture(scope="module")
def hencky_native(hencky_block):
    _require_native()
    return _hencky(_nw_engine.NATIVE, hencky_block)


@pytest.mark.slow
def test_hencky_default_path_is_the_selected_path_bitwise(hencky_block, hencky_reference):
    """Without an override the brick compiles the path the selection picks: the native
    adapters on an engine that provides them in f64 here, the reference otherwise. The
    comparison is exact: it is one path against itself on one machine."""
    default, reference = hencky_reference
    assert reference["converged"] == 1
    assert reference["plastic"] == 1
    expected = reference
    if ts.spectral_selected_path(ti.f64) == _nw_engine.NATIVE:
        expected = _hencky(_nw_engine.NATIVE, hencky_block)
    for key in ("P", "be", "dPdF"):
        np.testing.assert_array_equal(default[key], expected[key])
    assert default["ep"] == expected["ep"]


@pytest.mark.slow
def test_hencky_native_path_matches_reference(hencky_block, hencky_reference, hencky_native):
    """Both paths solve the same local system from trial logs that differ by rounding; each
    stops at the block's tolerance ``tol``, so the states differ by at most a few ``tol``
    times the stress scale (J2 local Jacobian of order one); the margin 100 covers its
    conditioning, the ``1e4 eps`` term the spectral rounding through ``exp`` and ``d ln``."""
    block = hencky_block
    native = hencky_native
    _default, reference = hencky_reference
    assert native["converged"] == 1
    assert native["plastic"] == 1
    tol = max(block.rel_tol + block.abs_tol, block._tol_floor)
    rel = 100.0 * tol + 1.0e4 * _EPS
    for key in ("P", "be", "dPdF"):
        scale = np.abs(reference[key]).max()
        assert np.abs(native[key] - reference[key]).max() <= rel * scale, key
    assert abs(native["ep"] - reference["ep"]) <= rel * max(reference["ep"], tol)


class _FakeEngine:
    """An engine that claims every operation, with a chosen capabilities version."""

    def __init__(self, version):
        self.CAPABILITIES_VERSION = version

    def supports(self, operation, **query):
        return True


@pytest.mark.parametrize("version", [17, 18])
def test_native_needs_capabilities_version_18(monkeypatch, version):
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(version))
    arch = _nw_engine.current_arch_name()
    monkeypatch.setattr(
        ts,
        "SPECTRAL_QUALIFIED",
        frozenset((op, "f64", arch) for op in ts.SPECTRAL_OPERATIONS),
    )
    previous = _nw_engine.set_path_override(None)
    try:
        expected = _nw_engine.NATIVE if version >= 18 else _nw_engine.REFERENCE
        assert ts.spectral_selected_path(ti.f64) == expected
        _nw_engine.set_path_override(_nw_engine.NATIVE)
        if version >= 18:
            assert ts.spectral_selected_path(ti.f64) == _nw_engine.NATIVE
        else:
            with pytest.raises(RuntimeError, match="capabilities version"):
                ts.spectral_selected_path(ti.f64)
    finally:
        _nw_engine.set_path_override(previous)
