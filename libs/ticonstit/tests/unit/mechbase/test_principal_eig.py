"""Principal values and directions of ``MechBase`` on ``ti.nw.spectral.sym_eig3`` and on
``ti.sym_eig``.

``calculate_principal_strains`` and ``calculate_principal_stresses``, and their values-only
forms ``calculate_principal_strain_values`` and ``calculate_principal_stress_values`` (checked
against the full forms within ``8 eps S``), run in f32 and f64 on the CPU
(``TI_BACKEND=cuda`` for CUDA) on four paths: upstream ``ti.sym_eig`` (compiled under an
engine of capabilities 17); the engine with ``"closed_form_tight"`` and with ``"hybrid"``,
compiled with ``PRINCIPAL_EIG_ENGINE_IN_F64`` set so that f64 takes the engine too (both need
an engine of capabilities 18 or more and skip otherwise); and the default, with the flag
unset: the engine in f32, upstream in f64. Bounds, with ``eps`` the machine epsilon of the
dtype, ``eps64`` that of f64 and ``S`` the largest absolute entry of the stored matrix:

* engine against the exact spectrum: eigenvalues within ``32 eps S``, residual
  ``|A v - lam v|`` and reconstruction within ``64 eps S``, orthonormality within ``32 eps``
  (the bounds ``ti.nw.spectral`` states for both methods on every input), plus ``16 eps64 S``
  for the f64 arithmetic of the check itself;
* engine against ``ti.sym_eig`` on well-conditioned spectra: eigenvalues within
  ``(512 + 32) eps S`` (upstream takes its roots from the ``acos`` form, about 180 eps apart
  from other solvers at unit scale in f64; 512 leaves margin), projectors of each root within
  twice that divided by the root's gap. Upstream order and signs are unspecified, so its pairs
  are sorted and only projectors are compared.

The exact spectrum comes from the matrix as stored in the dtype. Near isotropy it is
``c + eig(A - c I)`` with ``c`` exact in both dtypes: the diagonal differences are exact
(Sterbenz) and the small deviator's eigenvalues are resolved to f64 rounding of its own size.
``ti.sym_eig`` is not compared there: it may be inaccurate or non-finite on such input. Nothing
is compared bitwise.

The runtime is built once for the module and each (path, site, dtype) kernel compiled once;
the offline cache stays as configured.
"""

import contextlib
import gc
import importlib
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit import _nw_engine
from ticonstit.MechBase import MechBase

# The package may bind the name ``MechBase`` to the class; take the module itself.
mechbase = importlib.import_module("ticonstit.MechBase")

_EPS64 = float(np.finfo(np.float64).eps)
_EPS = {"f32": float(np.finfo(np.float32).eps), "f64": _EPS64}
_NP = {"f32": np.float32, "f64": np.float64}
_TI = {"f32": ti.f32, "f64": ti.f64}

_EIG_BOUND = 32.0
_RESIDUAL_BOUND = 64.0
_ORTHO_BOUND = 32.0
_CHECK_BOUND = 16.0
_UPSTREAM_BOUND = 512.0

_OLD = "ti.sym_eig"
_DEFAULT = "default"
_ENGINE_METHODS = ("closed_form_tight", "hybrid")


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


class _FakeEngine:
    """An engine with a chosen capabilities version."""

    def __init__(self, version):
        self.CAPABILITIES_VERSION = version

    def supports(self, operation, **query):
        return True


def _require_engine():
    if not mechbase.principal_eig_engine_ready():
        pytest.skip("this Taichi has no ti.nw.spectral.sym_eig3 (capabilities version < 18)")


@contextlib.contextmanager
def _compiling(path):
    """Compile under ``path``: ``_OLD`` fakes an engine of capabilities 17, ``_DEFAULT`` keeps
    the module settings (flag unset), an engine method sets ``PRINCIPAL_EIG_METHOD = path``
    and ``PRINCIPAL_EIG_ENGINE_IN_F64 = True`` on the running engine."""
    saved_engine = _nw_engine.engine
    saved_method = mechbase.PRINCIPAL_EIG_METHOD
    saved_flag = mechbase.PRINCIPAL_EIG_ENGINE_IN_F64
    try:
        if path == _OLD:
            _nw_engine.engine = lambda: _FakeEngine(17)
        elif path == _DEFAULT:
            mechbase.PRINCIPAL_EIG_ENGINE_IN_F64 = False
        else:
            mechbase.PRINCIPAL_EIG_METHOD = path
            mechbase.PRINCIPAL_EIG_ENGINE_IN_F64 = True
        yield
    finally:
        _nw_engine.engine = saved_engine
        mechbase.PRINCIPAL_EIG_METHOD = saved_method
        mechbase.PRINCIPAL_EIG_ENGINE_IN_F64 = saved_flag


# --------------------------------------------------------------------------
# Inputs


def _voigt(A):
    return np.array([A[0, 0], A[1, 1], A[2, 2], A[0, 1], A[0, 2], A[1, 2]])


def _matrix(v):
    return np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])


def _rotation(rng):
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    return q * np.sign(np.diag(r))


def _from_spectrum(Q, lam):
    A = Q @ np.diag(lam) @ Q.T
    return 0.5 * (A + A.T)


# Well separated (smallest gap at least a quarter of the largest root) and of either sign.
_WELL = {
    "strains": ((-3e-3, 1e-3, 5e-3), (2e-3, 4e-3, 9e-3), (-6e-3, -2.5e-3, 1.5e-3)),
    "stresses": ((-250.0, 40.0, 310.0), (-80.0, -20.0, 150.0), (60.0, 180.0, 420.0)),
}
# Two equal roots, below and above the third.
_REPEATED = {
    "strains": ((2e-3, 2e-3, 7e-3), (-4e-3, 1e-3, 1e-3)),
    "stresses": ((-120.0, -120.0, 300.0), (-50.0, 200.0, 200.0)),
}
# Isotropic part, exact in f32 and f64.
_SHIFT = {"strains": 2.0**-10, "stresses": 160.0}
# Relative size of the deviator: inside the 1e-12 guard of the plain closed form and around
# the 8 eps guard of the tight one, in each dtype.
_NEAR_REL = {"f64": (1e-13, 1e-15), "f32": (1e-5, 1e-6, 1e-7)}
_NEAR_SHAPE = (-1.0, 0.3, 0.7)


def _cases(which, key):
    """``(kind, voigt)`` rows: ``well``, ``repeated``, ``near``, ``iso`` (``c I`` and zero), in
    f64."""
    rng = np.random.default_rng(20261208 if which == "strains" else 20261209)
    rows = [("well", _voigt(_from_spectrum(_rotation(rng), lam))) for lam in _WELL[which]]
    rows += [("repeated", _voigt(_from_spectrum(_rotation(rng), lam))) for lam in _REPEATED[which]]
    c = _SHIFT[which]
    for rel in _NEAR_REL[key]:
        D = _from_spectrum(_rotation(rng), np.asarray(_NEAR_SHAPE) * (rel * c))
        rows.append(("near", _voigt(c * np.eye(3) + D)))
    rows.append(("iso", _voigt(c * np.eye(3))))
    rows.append(("iso", np.zeros(6)))
    return rows


def _stored(voigt, key):
    """The matrix as the kernel sees it, in f64 (exact for f32 values)."""
    return _matrix(voigt.astype(_NP[key]).astype(np.float64))


def _exact_evals(kind, A, which):
    if kind in ("well", "repeated"):
        return np.linalg.eigvalsh(A)
    c = _SHIFT[which]
    return c + np.linalg.eigvalsh(A - c * np.eye(3))


# --------------------------------------------------------------------------
# Kernels


def _run(path, which, key, voigt):
    """``(PS, AN)`` of the MechBase method ``which`` for each row of ``voigt``, as f64."""
    dtype = _TI[key]
    mech = MechBase(ti_type=dtype)
    n = voigt.shape[0]
    s = ti.Vector.field(6, dtype, shape=n)
    vals = ti.Vector.field(3, ti.f64, shape=n)
    vecs = ti.Matrix.field(3, 3, dtype, shape=n)
    s.from_numpy(voigt.astype(_NP[key]))
    strains = which == "strains"

    @ti.kernel
    def run():
        for i in s:
            if ti.static(strains):
                PS, AN = mech.calculate_principal_strains(s[i])
                vals[i] = PS
                vecs[i] = AN
            else:
                PS, AN = mech.calculate_principal_stresses(s[i])
                vals[i] = PS
                vecs[i] = AN

    with _compiling(path):
        run()
    return vals.to_numpy(), vecs.to_numpy().astype(np.float64)


def _run_values(path, which, key, voigt):
    """``PS`` of the values-only MechBase method for ``which`` for each row of ``voigt``."""
    dtype = _TI[key]
    mech = MechBase(ti_type=dtype)
    n = voigt.shape[0]
    s = ti.Vector.field(6, dtype, shape=n)
    vals = ti.Vector.field(3, ti.f64, shape=n)
    s.from_numpy(voigt.astype(_NP[key]))
    strains = which == "strains"

    @ti.kernel
    def run():
        for i in s:
            if ti.static(strains):
                vals[i] = mech.calculate_principal_strain_values(s[i])
            else:
                vals[i] = mech.calculate_principal_stress_values(s[i])

    with _compiling(path):
        run()
    return vals.to_numpy()


def _run_direct_sym_eig(key, A):
    """``ti.sym_eig`` called directly on each matrix of ``A``, as f64."""
    dtype = _TI[key]
    n = A.shape[0]
    Af = ti.Matrix.field(3, 3, dtype, shape=n)
    vals = ti.Vector.field(3, dtype, shape=n)
    vecs = ti.Matrix.field(3, 3, dtype, shape=n)
    Af.from_numpy(A.astype(_NP[key]))

    @ti.kernel
    def run():
        for i in Af:
            e, v = ti.sym_eig(Af[i], dt=dtype)
            vals[i] = e
            vecs[i] = v

    run()
    return vals.to_numpy().astype(np.float64), vecs.to_numpy().astype(np.float64)


@pytest.fixture(scope="module")
def principal():
    """``get(path, which, key)`` -> ``(rows, PS, AN)``, one kernel per argument triple."""
    cache = {}

    def get(path, which, key):
        if path not in (_OLD, _DEFAULT):
            _require_engine()
        k = (path, which, key)
        if k not in cache:
            rows = _cases(which, key)
            voigt = np.array([v for _kind, v in rows])
            cache[k] = (rows, *_run(path, which, key, voigt))
        return cache[k]

    return get


@pytest.fixture(scope="module")
def principal_values():
    """``get(path, which, key)`` -> ``(rows, PS)`` of the values-only methods, one kernel per
    argument triple, on the rows of ``principal``."""
    cache = {}

    def get(path, which, key):
        if path not in (_OLD, _DEFAULT):
            _require_engine()
        k = (path, which, key)
        if k not in cache:
            rows = _cases(which, key)
            voigt = np.array([v for _kind, v in rows])
            cache[k] = (rows, _run_values(path, which, key, voigt))
        return cache[k]

    return get


# --------------------------------------------------------------------------
# Checks


def _sorted_pairs(vals, vecs):
    order = np.argsort(vals)
    return vals[order], vecs[:, order]


def _projectors(vecs):
    return [np.outer(vecs[:, k], vecs[:, k]) for k in range(3)]


def _gaps(lam):
    return [min(abs(lam[k] - lam[m]) for m in range(3) if m != k) for k in range(3)]


def _check_against_exact(kind, A, which, key, vals, vecs):
    eps = _EPS[key]
    S = np.abs(A).max()
    check = _CHECK_BOUND * _EPS64 * S
    exact = _exact_evals(kind, A, which)
    assert np.all(np.diff(vals) >= 0.0), vals
    assert np.abs(vals - exact).max() <= _EIG_BOUND * eps * S + check, (kind, vals, exact)
    residual = np.linalg.norm(A @ vecs - vecs * vals, axis=0).max()
    assert residual <= _RESIDUAL_BOUND * eps * S + check, (kind, residual)
    ortho = np.abs(vecs.T @ vecs - np.eye(3)).max()
    assert ortho <= _ORTHO_BOUND * eps + _CHECK_BOUND * _EPS64, (kind, ortho)
    recon = np.abs(vecs @ np.diag(vals) @ vecs.T - A).max()
    assert recon <= _RESIDUAL_BOUND * eps * S + check, (kind, recon)


_SITES = pytest.mark.parametrize("which", ["strains", "stresses"])
_DTYPES = pytest.mark.parametrize("key", ["f32", "f64"])
_METHODS = pytest.mark.parametrize("method", _ENGINE_METHODS)


@_SITES
@_DTYPES
@_METHODS
def test_engine_matches_previous_behaviour_on_well_conditioned_input(principal, which, key, method):
    rows, vals_e, vecs_e = principal(method, which, key)
    _rows, vals_o, vecs_o = principal(_OLD, which, key)
    eps = _EPS[key]
    for n, (kind, voigt) in enumerate(rows):
        if kind != "well":
            continue
        A = _stored(voigt, key)
        S = np.abs(A).max()
        exact = _exact_evals(kind, A, which)
        lam_o, V_o = _sorted_pairs(vals_o[n], vecs_o[n])
        bound = (_UPSTREAM_BOUND + _EIG_BOUND) * eps * S
        assert np.abs(vals_e[n] - lam_o).max() <= bound, (vals_e[n], lam_o)
        for k, (P_e, P_o, gap) in enumerate(
            zip(_projectors(vecs_e[n]), _projectors(V_o), _gaps(exact))
        ):
            assert np.abs(P_e - P_o).max() <= 2.0 * bound / gap, (k, gap)


@_SITES
@_DTYPES
@_METHODS
def test_engine_is_exact_on_well_conditioned_near_and_exactly_isotropic_input(
    principal, which, key, method
):
    """Near and at isotropy only the exact spectrum is the reference: the previous path is not
    asserted there."""
    rows, vals, vecs = principal(method, which, key)
    for n, (kind, voigt) in enumerate(rows):
        _check_against_exact(kind, _stored(voigt, key), which, key, vals[n], vecs[n])


@_DTYPES
@_METHODS
def test_engine_exactly_isotropic_and_zero_give_the_mean(principal, key, method):
    rows, vals, vecs = principal(method, "strains", key)
    eps = _EPS[key]
    iso = [n for n, (kind, _v) in enumerate(rows) if kind == "iso"]
    for n, c in zip(iso, (_SHIFT["strains"], 0.0)):
        assert np.abs(vals[n] - c).max() <= _EIG_BOUND * eps * c
        assert np.abs(vecs[n].T @ vecs[n] - np.eye(3)).max() <= _ORTHO_BOUND * eps


@_SITES
@_DTYPES
@_METHODS
def test_engine_nonfinite_input_gives_nan(which, key, method):
    """A failed status sets both outputs to NaN, so the caller still sees the failure."""
    _require_engine()
    voigt = np.array(
        [
            [1.0, 2.0, 3.0, 0.1, 0.2, 0.3],
            [np.inf, 2.0, 3.0, 0.1, 0.2, 0.3],
            [1.0, 2.0, 3.0, np.nan, 0.2, 0.3],
        ]
    )
    vals, vecs = _run(method, which, key, voigt)
    values_only = _run_values(method, which, key, voigt)
    assert np.isfinite(vals[0]).all() and np.isfinite(vecs[0]).all()
    assert np.isfinite(values_only[0]).all()
    for n in (1, 2):
        assert np.isnan(vals[n]).all(), vals[n]
        assert np.isnan(vecs[n]).all(), vecs[n]
        assert np.isnan(values_only[n]).all(), values_only[n]


@_SITES
@_DTYPES
@pytest.mark.parametrize("path", [_OLD, _DEFAULT, *_ENGINE_METHODS])
def test_values_only_match_the_full_decomposition(principal, principal_values, which, key, path):
    """Values-only and full forms run the same eigenvalue arithmetic on the same path (the
    engine's ``sym_eigvals3`` is ``sym_eig3`` without the vectors; upstream both call
    ``ti.sym_eig``), compiled into different kernels: within ``8 eps S``, not bitwise. On the
    upstream path a non-finite result near isotropy must be non-finite in both forms."""
    rows, vals_full, _vecs = principal(path, which, key)
    _rows, vals = principal_values(path, which, key)
    eps = _EPS[key]
    for n, (kind, voigt) in enumerate(rows):
        S = np.abs(_stored(voigt, key)).max()
        np.testing.assert_allclose(
            np.sort(vals[n]),
            np.sort(vals_full[n]),
            rtol=0.0,
            atol=8.0 * eps * S,
            equal_nan=True,
            err_msg=kind,
        )


@_SITES
@_DTYPES
@_METHODS
def test_engine_values_only_are_exact(principal_values, which, key, method):
    rows, vals = principal_values(method, which, key)
    eps = _EPS[key]
    for n, (kind, voigt) in enumerate(rows):
        A = _stored(voigt, key)
        S = np.abs(A).max()
        exact = _exact_evals(kind, A, which)
        assert np.all(np.diff(vals[n]) >= 0.0), (kind, vals[n])
        bound = _EIG_BOUND * eps * S + _CHECK_BOUND * _EPS64 * S
        assert np.abs(vals[n] - exact).max() <= bound, (kind, vals[n], exact)


# --------------------------------------------------------------------------
# Path selection


@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("key", ["f32", "f64"])
@pytest.mark.parametrize("version", [None, 17, 18])
def test_engine_selection_by_capabilities_dtype_and_flag(monkeypatch, version, key, flag):
    """The engine needs capabilities 18; then f32 always takes it, f64 only with the flag."""
    engine = None if version is None else _FakeEngine(version)
    monkeypatch.setattr(_nw_engine, "engine", lambda: engine)
    monkeypatch.setattr(mechbase, "PRINCIPAL_EIG_ENGINE_IN_F64", flag)
    expected = version == 18 and (key == "f32" or flag)
    assert mechbase.principal_eig_uses_engine(_TI[key]) is expected


@_SITES
@_DTYPES
def test_default_takes_the_engine_in_f32_and_upstream_in_f64(
    principal, principal_values, which, key
):
    """With the flag unset, the default compiles what the selected path compiles: the same
    code in another kernel, so within ``8 eps S`` (projectors of well-separated roots within
    ``16 eps S / gap``), not bitwise. Rows where upstream is non-finite match as NaN."""
    expected = _OLD
    if key == "f32":
        _require_engine()
        expected = "closed_form_tight"
    rows, vals, vecs = principal(_DEFAULT, which, key)
    _rows, vals_x, vecs_x = principal(expected, which, key)
    _rows, values_only = principal_values(_DEFAULT, which, key)
    _rows, values_only_x = principal_values(expected, which, key)
    eps = _EPS[key]
    for n, (kind, voigt) in enumerate(rows):
        A = _stored(voigt, key)
        S = np.abs(A).max()
        lam, V = _sorted_pairs(vals[n], vecs[n])
        lam_x, V_x = _sorted_pairs(vals_x[n], vecs_x[n])
        for got, want in ((lam, lam_x), (np.sort(values_only[n]), np.sort(values_only_x[n]))):
            np.testing.assert_allclose(
                got, want, rtol=0.0, atol=8.0 * eps * S, equal_nan=True, err_msg=kind
            )
        if kind == "well":
            gaps = _gaps(_exact_evals(kind, A, which))
            for P, P_x, gap in zip(_projectors(V), _projectors(V_x), gaps):
                assert np.abs(P - P_x).max() <= 16.0 * eps * S / gap, (kind, gap)


def test_old_engine_compiles_ti_sym_eig(principal):
    """Under an engine of capabilities 17 the methods give what ``ti.sym_eig`` gives: the same
    code in another compilation, so within a few roundings, not bitwise."""
    key = "f64"
    rows, vals, vecs = principal(_OLD, "stresses", key)
    well = [n for n, (kind, _v) in enumerate(rows) if kind == "well"]
    A = np.array([_stored(rows[n][1], key) for n in well])
    vals_d, vecs_d = _run_direct_sym_eig(key, A)
    eps = _EPS[key]
    for i, n in enumerate(well):
        S = np.abs(A[i]).max()
        lam, V = _sorted_pairs(vals[n], vecs[n])
        lam_d, V_d = _sorted_pairs(vals_d[i], vecs_d[i])
        assert np.abs(lam - lam_d).max() <= 4.0 * eps * S
        for P, P_d, gap in zip(_projectors(V), _projectors(V_d), _gaps(lam_d)):
            assert np.abs(P - P_d).max() <= 8.0 * eps * S / gap
