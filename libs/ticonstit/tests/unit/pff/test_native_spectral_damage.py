"""NW_Engine spectral damage adapters against the ``ElasticSpectralDamage`` and
``StrainEnergyDecomposition`` reference.

Strains ``A = Q diag(lam) Q^T`` with a known spectrum, in f64 on the CPU. ``eps`` is the f64
machine epsilon, ``S = max|lam|`` and ``gap`` the smallest gap between two distinct roots.
Bounds, against the exact values built from ``(Q, lam)``:

* eigenvalues of either solver carry an absolute error up to ``32 eps S`` and the vectors of
  a pair an error up to ``32 eps S / gap``; ``A+`` is the Frobenius projection onto the
  positive semidefinite cone, so it moves by no more than the backward error: ``128 eps S``;
* a tangent coefficient is 0, 1 or the secant ``b / (b - a)`` of a pair of opposite signs,
  whose error is at most ``64 eps S / gap``; with the vector errors the tangent entries are
  within ``(256 S / gap + 512) eps``;
* the energies are within ``1024 eps (|lam| + mu) S**2`` (eigenvalue error times the slope
  ``(3 |lam| + 2 mu) S``, three roots, and the reconstruction error of the reference's
  ``|eps+|**2``);
* native against reference: twice the bound of one path.

The coefficient rule of the two paths is the same (relative threshold 1e-8 with ``<=`` and
no floor, 1 at a positive midpoint and 0 at a negative or exactly zero one, the secant
elsewhere), so they agree wherever their roots agree up to rounding. They can differ only at
a root that is zero up to rounding: each solver returns it as ``+-d`` with a sign of its own,
which decides the coefficient of that root and of a cluster of such roots. There only the
contract is asserted: those coefficients lie in [0, 1], and those across a resolved gap are
the exact divided differences. The stress, the positive part and the energies are continuous
there and are compared as everywhere else. Nothing is compared bitwise except the default
path against the reference, which is the same code.

``TI_BACKEND=cuda`` runs the module on CUDA. Each path's kernels are compiled once for the
module; the offline cache stays as configured.
"""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit import _nw_engine
from ticonstit.utils import tensor_spectral as ts

_EPS = float(np.finfo(np.float64).eps)

K = 120.0e9
MU = 45.0e9
LAM = K - 2.0 * MU / 3.0
KAPPA = 1.0e-6
PHI = 0.37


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
    for operation in ts.SPECTRAL_DAMAGE_OPERATIONS:
        if not _nw_engine.supports(operation, dtype="f64", arch=arch):
            pytest.skip(f"this ti.nw has no {operation} for f64 on {arch}")


def _with_path(path, kernel):
    # A new kernel per call: the path is fixed when a kernel is compiled.
    previous = _nw_engine.set_path_override(path)
    try:
        kernel()
    finally:
        _nw_engine.set_path_override(previous)


@ti.data_oriented
class _AT2Degradation:
    def __init__(self, kappa: float) -> None:
        self.kappa = float(kappa)

    @ti.func
    def degradation(self, phi):
        return self.kappa + (1.0 - self.kappa) * (1.0 - phi) ** 2


# --------------------------------------------------------------------------
# Inputs and exact values


def _rotation(rng):
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    return q * np.sign(np.diag(r))


# Spectra where both coefficient rules agree: separated of both signs, repeated pairs.
_AGREE_SPECTRA = (
    (-7.0e-4, 2.0e-4, 1.1e-3),
    (2.0e-4, 5.0e-4, 9.0e-4),
    (-9.0e-4, -5.0e-4, -2.0e-4),
    (5.0e-4, 5.0e-4, -2.0e-4),
    (-3.0e-4, -3.0e-4, 6.0e-4),
    (4.0e-4, 4.0e-4, 8.0e-4),
    (-8.0e-4, -4.0e-4, -4.0e-4),
)

# Spectra with a zero root, single or repeated: the kink of max(x, 0).
_KINK_SPECTRA = (
    (-6.0e-4, 0.0, 8.0e-4),
    (0.0, 3.0e-4, 9.0e-4),
    (0.0, 0.0, 7.0e-4),
    (-5.0e-4, 0.0, 0.0),
)


def _cases(seed):
    """``(name, Q, lam, kink)`` and the stacked strains.

    Rotated spectra, one unrotated zero-root state, +-cI and the zero tensor. +-cI and the
    zero tensor have an exactly isotropic matrix, so both solvers return the exact roots and
    the rules agree (the zero tensor's pairs are exactly zero and take 0 in both).
    """
    rng = np.random.default_rng(seed)
    cases = []
    for lam in _AGREE_SPECTRA:
        cases.append(("agree", _rotation(rng), np.asarray(lam), False))
    for lam in _KINK_SPECTRA:
        cases.append(("kink", _rotation(rng), np.asarray(lam), True))
    eye = np.eye(3)
    cases.append(("kink-diagonal", eye, np.array([-6.0e-4, 0.0, 8.0e-4]), True))
    cases.append(("+cI", eye, np.full(3, 4.0e-4), False))
    cases.append(("-cI", eye, np.full(3, -4.0e-4), False))
    cases.append(("zero", eye, np.zeros(3), False))
    A = []
    for _name, Q, lam, _kink in cases:
        M = Q @ np.diag(lam) @ Q.T
        A.append(0.5 * (M + M.T))
    return cases, np.array(A)


def _secant_plus(a, b):
    if a == b:
        return 1.0 if a > 0.0 else 0.0
    return (max(a, 0.0) - max(b, 0.0)) / (a - b)


def _exact_coefficients(lam):
    return np.array([[_secant_plus(lam[a], lam[b]) for b in range(3)] for a in range(3)])


def _exact_plus(Q, lam):
    return Q @ np.diag(np.maximum(lam, 0.0)) @ Q.T


def _exact_tangent(Q, lam):
    return np.einsum("ab,ia,jb,ka,lb->ijkl", _exact_coefficients(lam), Q, Q, Q, Q)


def _exact_energies(lam):
    tr = lam.sum()
    pos = np.maximum(lam, 0.0)
    neg = np.minimum(lam, 0.0)
    return np.array(
        [
            0.5 * LAM * max(tr, 0.0) ** 2 + MU * pos.dot(pos),
            0.5 * LAM * min(tr, 0.0) ** 2 + MU * neg.dot(neg),
        ]
    )


def _coefficients_of(T, Q):
    """``g_ab = (v_a (x) v_b) : T : (v_a (x) v_b)`` with the exact vectors: independent of
    their signs, and inside a cluster a convex combination of the computed coefficients."""
    return np.einsum("ijkl,ia,jb,ka,lb->ab", T, Q, Q, Q, Q)


def _scale(lam):
    return float(np.abs(lam).max())


def _plus_bound(lam):
    return 128.0 * _EPS * _scale(lam)


def _tangent_bound(lam):
    gaps = [abs(lam[a] - lam[b]) for a in range(3) for b in range(a + 1, 3) if lam[a] != lam[b]]
    ratio = _scale(lam) / min(gaps) if gaps else 0.0
    return (256.0 * ratio + 512.0) * _EPS


def _energy_bound(lam):
    return 1024.0 * _EPS * (abs(LAM) + MU) * _scale(lam) ** 2


def _voigt(A):
    return np.stack(
        [A[:, 0, 0], A[:, 1, 1], A[:, 2, 2], A[:, 0, 1], A[:, 0, 2], A[:, 1, 2]], axis=1
    )


# --------------------------------------------------------------------------
# Kernels


def _split_native(A):
    n = A.shape[0]
    Af = ti.Matrix.field(3, 3, ti.f64, shape=n)
    plus = ti.Matrix.field(3, 3, ti.f64, shape=n)
    tangent = ti.Vector.field(81, ti.f64, shape=n)
    psi = ti.Vector.field(2, ti.f64, shape=n)
    Af.from_numpy(A)

    @ti.kernel
    def run():
        for i in Af:
            p, d, psi_plus, psi_minus = ts.positive_part_split_nw(Af[i], LAM, MU)
            plus[i] = p
            tangent[i] = d
            psi[i] = ti.Vector([psi_plus, psi_minus], dt=ti.f64)

    run()
    return plus.to_numpy(), tangent.to_numpy().reshape(n, 3, 3, 3, 3), psi.to_numpy()


def _split_reference(model, A):
    n = A.shape[0]
    Af = ti.Matrix.field(3, 3, ti.f64, shape=n)
    plus = ti.Matrix.field(3, 3, ti.f64, shape=n)
    tangent = ti.Vector.field(81, ti.f64, shape=n)
    Af.from_numpy(A)

    @ti.kernel
    def run():
        for i in Af:
            _eps_sym, eps_plus, _eps_minus, d = model._split_kinematics(Af[i])
            plus[i] = eps_plus
            tangent[i] = d

    run()
    return plus.to_numpy(), tangent.to_numpy().reshape(n, 3, 3, 3, 3)


def _brick(path, model, A):
    n = A.shape[0]
    Af = ti.Matrix.field(3, 3, ti.f64, shape=n)
    sigma = ti.Matrix.field(3, 3, ti.f64, shape=n)
    tangent = ti.Vector.field(81, ti.f64, shape=n)
    psi = ti.Vector.field(2, ti.f64, shape=n)
    Af.from_numpy(A)

    @ti.kernel
    def run():
        for i in Af:
            s, C, psi_plus, psi_minus = model.eval_small_strain(Af[i], PHI)
            sigma[i] = s
            tangent[i] = C
            psi[i] = ti.Vector([psi_plus, psi_minus], dt=ti.f64)

    _with_path(path, run)
    return {
        "sigma": sigma.to_numpy(),
        "C": tangent.to_numpy().reshape(n, 3, 3, 3, 3),
        "psi": psi.to_numpy(),
    }


def _se_energies(path, decomposition, A):
    n = A.shape[0]
    strain = ti.Vector.field(6, ti.f64, shape=n)
    psi = ti.Vector.field(2, ti.f64, shape=n)
    strain.from_numpy(_voigt(A))

    @ti.kernel
    def run():
        for i in strain:
            psi_plus, psi_minus = decomposition.spectral_decomposition_energy(MU, K, strain[i])
            psi[i] = ti.Vector([psi_plus, psi_minus], dt=ti.f64)

    _with_path(path, run)
    return psi.to_numpy()


def _principal_native(A):
    n = A.shape[0]
    Af = ti.Matrix.field(3, 3, ti.f64, shape=n)
    out = ti.Vector.field(3, ti.f64, shape=n)
    Af.from_numpy(A)

    @ti.kernel
    def run():
        for i in Af:
            out[i] = ts.principal_values_nw(Af[i])

    run()
    return out.to_numpy()


# --------------------------------------------------------------------------
# Module fixtures: each path's kernels compiled once


@pytest.fixture(scope="module")
def cases():
    return _cases(20261214)


@pytest.fixture(scope="module")
def models(_taichi):
    from ticonstit.PFF.ElasticSpectralDamage import ElasticSpectralDamage
    from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition

    degradation = _AT2Degradation(KAPPA)
    return (
        ElasticSpectralDamage(K, MU, degradation.degradation, ti_type=ti.f64),
        StrainEnergyDecomposition(ti_type=ti.f64),
    )


@pytest.fixture(scope="module")
def reference_results(models, cases):
    model, decomposition = models
    _cases_list, A = cases
    plus, tangent = _split_reference(model, A)
    return {
        "plus": plus,
        "tangent": tangent,
        "brick_default": _brick(None, model, A),
        "brick": _brick(_nw_engine.REFERENCE, model, A),
        "se_default": _se_energies(None, decomposition, A),
        "se": _se_energies(_nw_engine.REFERENCE, decomposition, A),
    }


@pytest.fixture(scope="module")
def native_results(models, cases):
    _require_native()
    model, decomposition = models
    _cases_list, A = cases
    plus, tangent, psi = _split_native(A)
    return {
        "plus": plus,
        "tangent": tangent,
        "psi": psi,
        "brick": _brick(_nw_engine.NATIVE, model, A),
        "se": _se_energies(_nw_engine.NATIVE, decomposition, A),
        "principal": _principal_native(A),
    }


# --------------------------------------------------------------------------
# Adapter against the reference and the exact values


def test_split_matches_reference_where_the_rules_agree(cases, reference_results, native_results):
    """Separated spectra of both signs, repeated pairs, +-cI and the zero tensor: positive
    part, full tangent and energies. At the zero tensor every bound is zero or rounding-free:
    both solvers return exact zero roots and the rule gives 0 at an exactly zero pair."""
    case_list, _A = cases
    ref = reference_results
    nat = native_results
    for n, (name, Q, lam, kink) in enumerate(case_list):
        if kink:
            continue
        label = (name, tuple(lam))
        plus_bound = _plus_bound(lam)
        tangent_bound = _tangent_bound(lam)
        energy_bound = _energy_bound(lam)
        exact_plus = _exact_plus(Q, lam)
        exact_tangent = _exact_tangent(Q, lam)
        exact_psi = _exact_energies(lam)
        assert np.abs(ref["plus"][n] - exact_plus).max() <= plus_bound, label
        assert np.abs(nat["plus"][n] - exact_plus).max() <= plus_bound, label
        assert np.abs(nat["plus"][n] - ref["plus"][n]).max() <= 2.0 * plus_bound, label
        assert np.abs(ref["tangent"][n] - exact_tangent).max() <= tangent_bound, label
        assert np.abs(nat["tangent"][n] - exact_tangent).max() <= tangent_bound, label
        assert np.abs(nat["tangent"][n] - ref["tangent"][n]).max() <= 2.0 * tangent_bound, label
        ref_psi = ref["brick"]["psi"][n]
        assert np.abs(ref_psi - exact_psi).max() <= energy_bound, label
        assert np.abs(nat["psi"][n] - exact_psi).max() <= energy_bound, label
        assert np.abs(nat["psi"][n] - ref_psi).max() <= 2.0 * energy_bound, label
        # Full operator: major-symmetric in both paths.
        np.testing.assert_allclose(
            nat["tangent"][n], nat["tangent"][n].transpose(2, 3, 0, 1), rtol=0.0, atol=4.0 * _EPS
        )


def test_split_at_zero_roots_meets_the_contract(cases, reference_results, native_results):
    """States with a root that is zero up to rounding. The positive part and the energies
    are continuous there and are compared as elsewhere. Tangent coefficients, read with the
    exact vectors: across a resolved gap they are the exact divided differences in both
    paths; between zero roots (a zero root with itself included) each path's coefficient
    lies in [0, 1] and the two paths need not agree."""
    case_list, _A = cases
    ref = reference_results
    nat = native_results
    for n, (name, Q, lam, kink) in enumerate(case_list):
        if not kink:
            continue
        label = (name, tuple(lam))
        plus_bound = _plus_bound(lam)
        tangent_bound = _tangent_bound(lam)
        energy_bound = _energy_bound(lam)
        exact_plus = _exact_plus(Q, lam)
        exact_psi = _exact_energies(lam)
        assert np.abs(ref["plus"][n] - exact_plus).max() <= plus_bound, label
        assert np.abs(nat["plus"][n] - exact_plus).max() <= plus_bound, label
        assert np.abs(nat["plus"][n] - ref["plus"][n]).max() <= 2.0 * plus_bound, label
        ref_psi = ref["brick"]["psi"][n]
        assert np.abs(ref_psi - exact_psi).max() <= energy_bound, label
        assert np.abs(nat["psi"][n] - exact_psi).max() <= energy_bound, label
        assert np.abs(nat["psi"][n] - ref_psi).max() <= 2.0 * energy_bound, label

        exact_g = _exact_coefficients(lam)
        g_ref = _coefficients_of(ref["tangent"][n], Q)
        g_nat = _coefficients_of(nat["tangent"][n], Q)
        zero = lam == 0.0
        for a in range(3):
            for b in range(3):
                pair = (*label, a, b)
                if zero[a] and zero[b]:
                    for g in (g_ref[a, b], g_nat[a, b]):
                        assert -tangent_bound <= g <= 1.0 + tangent_bound, pair
                else:
                    assert abs(g_ref[a, b] - exact_g[a, b]) <= tangent_bound, pair
                    assert abs(g_nat[a, b] - exact_g[a, b]) <= tangent_bound, pair
                    assert abs(g_nat[a, b] - g_ref[a, b]) <= 2.0 * tangent_bound, pair


def test_principal_values_native_match_exact(cases, native_results):
    """Eigenvalue error ``32 eps S`` plus the rounding of ``Q diag(lam) Q^T`` (a few eps S)."""
    case_list, _A = cases
    for n, (name, _Q, lam, _kink) in enumerate(case_list):
        bound = 64.0 * _EPS * _scale(lam)
        assert np.abs(native_results["principal"][n] - np.sort(lam)).max() <= bound, name


def test_native_nonfinite_input_gives_nan():
    """The engine reports non-finite input by status; the adapters return NaN, which a
    caller screening its outputs for finiteness sees, as with the reference."""
    _require_native()
    A = np.array([1.0e-3 * np.eye(3), np.eye(3)])
    A[1, 0, 0] = np.inf
    plus, tangent, psi = _split_native(A)
    principal = _principal_native(A)
    assert np.isnan(plus[1]).all()
    assert np.isnan(tangent[1]).all()
    assert np.isnan(psi[1]).all()
    assert np.isnan(principal[1]).all()
    assert np.isfinite(plus[0]).all() and np.isfinite(psi[0]).all()


# --------------------------------------------------------------------------
# Wiring in ElasticSpectralDamage and StrainEnergyDecomposition


def test_default_paths_are_the_selected_path_bitwise(models, cases, reference_results):
    """Without an override both classes compile the path the selection picks: the native
    adapters on an engine that provides them in f64 here, the reference otherwise. The
    comparison is exact: it is one path against itself on one machine."""
    ref = reference_results
    brick, se = ref["brick"], ref["se"]
    if ts.spectral_damage_selected_path(ti.f64) == _nw_engine.NATIVE:
        model, decomposition = models
        _cases_list, A = cases
        brick = _brick(_nw_engine.NATIVE, model, A)
        se = _se_energies(_nw_engine.NATIVE, decomposition, A)
    for key in ("sigma", "C", "psi"):
        np.testing.assert_array_equal(ref["brick_default"][key], brick[key])
    np.testing.assert_array_equal(ref["se_default"], se)


def test_brick_native_matches_reference(cases, reference_results, native_results):
    """``eval_small_strain`` on both paths at ``phi = PHI``. The tangent enters as
    ``2 mu (g - 1) D eps+`` plus terms common to both paths, the positive part as
    ``2 mu (g - 1) eps+``; the assembly adds a few roundings of ``(3 |lam| + 2 mu) S``.
    At zero-root states only the stress and the energies are compared: the tangent's
    coefficients there are checked against the contract above."""
    case_list, _A = cases
    ref = reference_results["brick"]
    nat = native_results["brick"]
    stiffness = 3.0 * abs(LAM) + 2.0 * MU
    for n, (name, _Q, lam, kink) in enumerate(case_list):
        label = (name, tuple(lam))
        S = _scale(lam)
        sigma_bound = 2.0 * MU * 2.0 * _plus_bound(lam) + 16.0 * _EPS * stiffness * S
        assert np.abs(nat["sigma"][n] - ref["sigma"][n]).max() <= sigma_bound, label
        assert np.abs(nat["psi"][n] - ref["psi"][n]).max() <= 2.0 * _energy_bound(lam), label
        if not kink:
            C_bound = 2.0 * MU * 2.0 * _tangent_bound(lam) + 16.0 * _EPS * stiffness
            assert np.abs(nat["C"][n] - ref["C"][n]).max() <= C_bound, label


def test_se_energies_native_match_reference(cases, reference_results, native_results):
    """``spectral_decomposition_energy`` on both paths: principal strains only, so every
    state, zero roots included, is compared."""
    case_list, _A = cases
    for n, (name, _Q, lam, _kink) in enumerate(case_list):
        bound = 2.0 * _energy_bound(lam)
        exact = _exact_energies(lam)
        assert np.abs(reference_results["se"][n] - exact).max() <= _energy_bound(lam), name
        assert np.abs(native_results["se"][n] - exact).max() <= _energy_bound(lam), name
        assert np.abs(native_results["se"][n] - reference_results["se"][n]).max() <= bound, name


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
        assert ts.spectral_damage_selected_path(dtype) == expected
        _nw_engine.set_path_override(_nw_engine.REFERENCE)
        assert ts.spectral_damage_selected_path(dtype) == _nw_engine.REFERENCE
        _nw_engine.set_path_override(None)
        monkeypatch.setattr(_nw_engine, "engine", lambda: None)
        assert ts.spectral_damage_selected_path(dtype) == _nw_engine.REFERENCE
    finally:
        _nw_engine.set_path_override(previous)


class _FakeEngine:
    """An engine that claims every operation, with a chosen capabilities version."""

    def __init__(self, version):
        self.CAPABILITIES_VERSION = version

    def supports(self, operation, **query):
        return True


@pytest.mark.parametrize("version", [17, 18])
def test_native_damage_needs_capabilities_version_18(monkeypatch, version):
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(version))
    arch = _nw_engine.current_arch_name()
    monkeypatch.setattr(
        ts,
        "SPECTRAL_DAMAGE_QUALIFIED",
        frozenset((op, "f64", arch) for op in ts.SPECTRAL_DAMAGE_OPERATIONS),
    )
    previous = _nw_engine.set_path_override(None)
    try:
        expected = _nw_engine.NATIVE if version >= 18 else _nw_engine.REFERENCE
        assert ts.spectral_damage_selected_path(ti.f64) == expected
        _nw_engine.set_path_override(_nw_engine.NATIVE)
        if version >= 18:
            assert ts.spectral_damage_selected_path(ti.f64) == _nw_engine.NATIVE
        else:
            with pytest.raises(RuntimeError, match="capabilities version"):
                ts.spectral_damage_selected_path(ti.f64)
    finally:
        _nw_engine.set_path_override(previous)
