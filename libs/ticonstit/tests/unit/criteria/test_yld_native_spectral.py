"""NW_Engine port of the Yld eigenvalue solver and gap rule against the reference.

``transformed_spectral_state`` takes its eigenvalues and gap from the reference
(``_stable_symmetric_eigvalsh_3x3``, ``minimum_normalized_eigenvalue_gap``) or, when forced,
from ``ti.nw.spectral.sym_eigvals3_scaled_jacobi`` and ``eig3_min_normalized_gap``. Both run
the same algorithm; they can round apart where a compiler contracts the two code shapes
differently. Every comparison below is by a tolerance; only the branch decisions are compared
exactly, because a decision that differs between the paths is the finding these tests exist
to show. Bounds, with ``eps`` the machine epsilon of the dtype and ``S`` the largest absolute
eigenvalue at the point:

* eigenvalues: each path is within ``32 eps S`` of the exact ones (the Jacobi bound), so the
  paths agree within ``64 eps S``; symmetric eigenvalues are perfectly conditioned (Weyl);
* gap ``min |l_i - l_j| / S``: within ``256 eps`` (two differences and the scale, each
  perturbed by ``64 eps S``, plus the clamp of gaps at or below ``64 eps`` to zero);
* yield value: ``q = c ||d||_a`` with ``c <= 1`` and ``d`` the 9 (Yld2004) or 12 (Yld2011)
  combinations of two eigenvalues, so ``|dq| <= 24 * 64 eps S``, rounded up to ``2048 eps S``;
* analytic gradient at a point whose smallest normalized gap is ``g``: the eigenvalue
  Jacobian divides by two eigenvalue gaps (relative change ``384 eps / g``), the slopes
  ``ratio**(a - 1)`` and the factor ``root / power_sum`` change by ``O(a eps)``; with at most
  12 terms of size ``2 ||L||_1`` (``L`` a transformation, ``||.||_1`` its largest absolute
  column sum) this gives ``48 ||L||_1 (512 / g + 8192 a) eps`` for ``a >= 2``;
* finite differences, step ``h``: a source gradient within ``dq / h``, an analytic Hessian
  column within ``(dn_minus + dn_plus) / (2 h)``, a source Hessian entry within
  ``4 dq / h**2`` with ``dq`` taken at ``5 max S`` (a corner of the stencil is two steps away
  from the centre; Weyl bounds each step by the eigenvalue scale at its axis point plus the
  centre's). The step depends on ``q``, which adds ``4 |H| rel_step dq_centre / h``.

The ``h**-2`` amplification makes the source-Hessian bound weak (percent level at unit
stress): those entries are second differences of ``q``, whose parity is checked tightly.

``TI_BACKEND=cuda`` runs the module on CUDA. The Taichi runtime is built once for the module
and each kernel once per path; the offline cache stays as configured (its key is taken from
the compiled IR, so the two paths never share an entry).
"""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit import _nw_engine
from ticonstit.criteria import Yld2004Criterion, Yld2004Params, Yld2011Criterion, Yld2011Params
from ticonstit.criteria import yld_common as yc

_EPS = {"f32": float(np.finfo(np.float32).eps), "f64": float(np.finfo(np.float64).eps)}
_TYPES = {"f32": (ti.f32, np.float32), "f64": (ti.f64, np.float64)}
_SCALES = (1.0e-6, 1.0, 1.0e6)
_EXPONENT = 8.0

# Published Yld2004-18p coefficient groups (AA6111-T4) and a third group for Yld2011.
_GROUP_A = (
    -0.069888,
    0.936408,
    0.079143,
    1.003060,
    0.524741,
    1.363180,
    1.023770,
    1.069060,
    0.954322,
)
_GROUP_B = (
    0.981171,
    0.476741,
    0.575316,
    0.866827,
    1.145010,
    -0.079294,
    1.051660,
    1.147100,
    1.404620,
)
_GROUP_C = (0.7, 1.1, 0.9, 0.8, 1.2, 1.0, 0.95, 1.05, 1.0)
# All ones: L maps a deviator to itself (row xx is -(s_yy + s_zz) = s_xx), so the transformed
# spectrum is the deviator's and repeated principal stresses stay repeated.
_ISOTROPIC = (1.0,) * 9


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


def _require_native(dtype_key):
    nw = _nw_engine.engine()
    if nw is None:
        pytest.skip("this Taichi has no ti.nw")
    if nw.CAPABILITIES_VERSION < yc.YLD_SPECTRAL_MIN_CAPABILITIES_VERSION:
        pytest.skip("this ti.nw has no port of the Yld eigenvalue solver")
    arch = _nw_engine.current_arch_name()
    for operation in yc.YLD_SPECTRAL_OPERATIONS:
        if not _nw_engine.supports(operation, dtype=dtype_key, arch=arch):
            pytest.skip(f"this ti.nw has no {operation} for {dtype_key} on {arch}")


def _with_path(path, call):
    # Each kernel is new, so it is compiled inside the override: the path is fixed then.
    previous = _nw_engine.set_path_override(path)
    try:
        call()
    finally:
        _nw_engine.set_path_override(previous)


# --------------------------------------------------------------------------
# States


def _rotation(rng):
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    return q * np.sign(np.diag(r))


def _voigt(T):
    return np.array([T[0, 0], T[1, 1], T[2, 2], T[0, 1], T[0, 2], T[1, 2]])


def _principal(rng, values):
    Q = _rotation(rng)
    T = Q @ np.diag(values) @ Q.T
    return _voigt(0.5 * (T + T.T))


def _gap_values(gap):
    """Traceless principal values ``(1, 1 + d, -(2 + d))`` whose normalized gap ``d / (2 + d)``
    is ``gap``."""
    d = 2.0 * gap / (1.0 - gap)
    return (1.0, 1.0 + d, -(2.0 + d))


def _unit_states(dtype_key, seed):
    """``(name, unit-scale stress, expected decision)``; the decision ``gap > tolerance`` is
    given only for states built at a known gap, and holds for the isotropic transformation.

    Around the tolerance ``sqrt(eps)`` the states sit ``1024 eps`` away, four times the gap
    bound of either path, so each path is on the intended side by its own accuracy. Around
    the 64-eps zero band they sit at half and twice the band, closer than the per-path
    accuracy: there only the agreement of the two paths is asserted.
    """
    eps = _EPS[dtype_key]
    tolerance = float(np.sqrt(eps))
    rng = np.random.default_rng(seed)
    small_deviator = 1.0e-6 * np.array([0.3, -0.1, -0.2, 0.05, 0.02, -0.04])
    states = [
        ("uniaxial", np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]), None),
        ("biaxial", np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0]), None),
        ("pure shear xy", np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]), None),
        ("pure shear normal", np.array([1.0, -1.0, 0.0, 0.0, 0.0, 0.0]), None),
        ("hydrostatic", np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]), None),
        (
            "hydrostatic + small deviator",
            np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]) + small_deviator,
            None,
        ),
        ("two equal, aligned", np.array([1.0, 1.0, -0.5, 0.0, 0.0, 0.0]), False),
        ("two equal, rotated", _principal(rng, (1.0, 1.0, -0.5)), False),
    ]
    for side, sign in (("below", -1.0), ("above", 1.0)):
        for copy in range(2):
            gap = tolerance + sign * 1024.0 * eps
            states.append(
                (f"gap {side} tolerance #{copy}", _principal(rng, _gap_values(gap)), sign > 0)
            )
    for factor in (0.5, 2.0):
        states.append(
            (f"gap {factor} x zero band", _principal(rng, _gap_values(factor * 64.0 * eps)), False)
        )
    for copy in range(6):
        states.append((f"random #{copy}", rng.standard_normal(6), None))
    return states


def _scaled_states(dtype_key, seed, rows):
    """Every unit state at every scale for every coefficient row: names, stresses, rows,
    expected decisions (None unless the row is ``isotropic``) and row names."""
    names, stresses, row_values, expected, row_names = [], [], [], [], []
    for row_name, row in rows:
        for scale in _SCALES:
            for name, stress, decision in _unit_states(dtype_key, seed):
                names.append(f"{name} @ {scale:g} [{row_name}]")
                stresses.append(scale * stress)
                row_values.append(row)
                expected.append(decision if row_name == "isotropic" else None)
                row_names.append(row_name)
    return names, np.array(stresses), np.array(row_values, dtype=float), expected, row_names


# --------------------------------------------------------------------------
# transformed_spectral_state on both paths


def _spectra_kernel(ti_type):
    @ti.kernel
    def run(
        stress: ti.types.ndarray(dtype=ti_type, ndim=2),
        coefficients: ti.types.ndarray(dtype=ti_type, ndim=2),
        eigenvalues: ti.types.ndarray(dtype=ti_type, ndim=2),
        scalars: ti.types.ndarray(dtype=ti_type, ndim=2),
    ):
        for k in range(stress.shape[0]):
            sigma = ti.Vector.zero(ti_type, 6)
            for i in ti.static(range(6)):
                sigma[i] = stress[k, i]
            row = ti.Vector.zero(ti_type, 9)
            for i in ti.static(range(9)):
                row[i] = coefficients[k, i]
            transformation = yc.stress_transformation_from_coefficients(row, 0, ti_type)
            _transformed, values, gap, active = yc.transformed_spectral_state(
                sigma, transformation, ti_type
            )
            for i in ti.static(range(3)):
                eigenvalues[k, i] = values[i]
            scalars[k, 0] = gap
            scalars[k, 1] = ti.cast(active, ti_type)

    return run


def _spectra(path, dtype_key, stress, coefficients):
    ti_type, npdt = _TYPES[dtype_key]
    stress = np.ascontiguousarray(stress, dtype=npdt)
    coefficients = np.ascontiguousarray(coefficients, dtype=npdt)
    eigenvalues = np.zeros((stress.shape[0], 3), dtype=npdt)
    scalars = np.zeros((stress.shape[0], 2), dtype=npdt)
    kernel = _spectra_kernel(ti_type)
    _with_path(path, lambda: kernel(stress, coefficients, eigenvalues, scalars))
    return eigenvalues.astype(float), scalars.astype(float)


_SPECTRA_ROWS = (("isotropic", _ISOTROPIC), ("fitted A", _GROUP_A), ("fitted B", _GROUP_B))


@pytest.fixture(scope="module", params=["f64", "f32"])
def spectra(request):
    dtype_key = request.param
    names, stress, rows, expected, _row_names = _scaled_states(dtype_key, 20261208, _SPECTRA_ROWS)
    reference = _spectra(_nw_engine.REFERENCE, dtype_key, stress, rows)
    default = _spectra(None, dtype_key, stress, rows)
    native = None
    if _native_available(dtype_key):
        native = _spectra(_nw_engine.NATIVE, dtype_key, stress, rows)
    return {
        "dtype": dtype_key,
        "names": names,
        "expected": expected,
        "reference": reference,
        "default": default,
        "native": native,
    }


def _native_available(dtype_key):
    nw = _nw_engine.engine()
    if nw is None or nw.CAPABILITIES_VERSION < yc.YLD_SPECTRAL_MIN_CAPABILITIES_VERSION:
        return False
    arch = _nw_engine.current_arch_name()
    return all(
        _nw_engine.supports(op, dtype=dtype_key, arch=arch) for op in yc.YLD_SPECTRAL_OPERATIONS
    )


def test_default_path_is_the_selected_path(spectra):
    """Without an override the default compiles the path the selection picks here: one path
    against itself on one machine, so the comparison is exact."""
    expected = spectra["reference"]
    if yc.yld_spectral_selected_path(_TYPES[spectra["dtype"]][0]) == _nw_engine.NATIVE:
        expected = spectra["native"]
    for default, chosen in zip(spectra["default"], expected, strict=True):
        np.testing.assert_array_equal(default, chosen)


def test_native_eigenvalues_and_gap_match_reference(spectra):
    _require_native(spectra["dtype"])
    eps = _EPS[spectra["dtype"]]
    ref_values, ref_scalars = spectra["reference"]
    nat_values, nat_scalars = spectra["native"]
    for k, name in enumerate(spectra["names"]):
        scale = np.abs(ref_values[k]).max()
        assert np.abs(nat_values[k] - ref_values[k]).max() <= 64.0 * eps * scale, name
        assert abs(nat_scalars[k, 0] - ref_scalars[k, 0]) <= 256.0 * eps, name


def test_native_takes_the_same_decisions(spectra):
    """Activity, ``gap > tolerance`` (the criteria's switch at the default tolerance) and
    ``gap == 0`` (the switch at tolerance 0): a state on which the paths decide differently
    is listed in the failure message."""
    _require_native(spectra["dtype"])
    tolerance = float(np.sqrt(_EPS[spectra["dtype"]]))
    _ref_values, ref = spectra["reference"]
    _nat_values, nat = spectra["native"]
    flipped = []
    for k, name in enumerate(spectra["names"]):
        ref_decisions = (ref[k, 1] > 0.0, ref[k, 0] > tolerance, ref[k, 0] == 0.0)
        nat_decisions = (nat[k, 1] > 0.0, nat[k, 0] > tolerance, nat[k, 0] == 0.0)
        if ref_decisions != nat_decisions:
            flipped.append((name, ref[k, 0], nat[k, 0], ref_decisions, nat_decisions))
    assert not flipped, flipped


def test_states_at_a_known_gap_fall_on_the_intended_side(spectra):
    """Checks the construction of the threshold states: each path decides as built."""
    tolerance = float(np.sqrt(_EPS[spectra["dtype"]]))
    paths = [spectra["reference"]]
    if spectra["native"] is not None:
        paths.append(spectra["native"])
    for _values, scalars in paths:
        for k, (name, expected) in enumerate(
            zip(spectra["names"], spectra["expected"], strict=True)
        ):
            if expected is not None and np.abs(scalars[k, 1]) > 0.0:
                assert (scalars[k, 0] > tolerance) == expected, (name, scalars[k, 0])


def test_native_nonfinite_input_gives_nan():
    """The engine reports a non-finite entry by status; the adapter returns NaN eigenvalues,
    so the criteria's finiteness checks take their fallback."""
    _require_native("f64")
    stress = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [np.inf, 0.0, 0.0, 0.0, 0.0, 0.0]])
    rows = np.array([_GROUP_A, _GROUP_A])
    values, _scalars = _spectra(_nw_engine.NATIVE, "f64", stress, rows)
    assert np.isfinite(values[0]).all()
    assert np.isnan(values[1]).all()


# --------------------------------------------------------------------------
# Path selection


@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda", "metal"], ids=lambda a: f"on_{a}")
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64], ids=["f32", "f64"])
def test_default_selection_per_dtype_and_arch(monkeypatch, arch, dtype):
    """On an engine that provides both operations the default is native in f32 and f64 on
    x64, arm64 and CUDA and the reference elsewhere; the reference override and upstream
    Taichi always give the reference."""
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
    monkeypatch.setattr(
        _nw_engine, "engine", lambda: _FakeEngine(yc.YLD_SPECTRAL_MIN_CAPABILITIES_VERSION)
    )
    previous = _nw_engine.set_path_override(None)
    try:
        native = arch in ("x64", "arm64", "cuda")
        expected = _nw_engine.NATIVE if native else _nw_engine.REFERENCE
        assert yc.yld_spectral_selected_path(dtype) == expected
        _nw_engine.set_path_override(_nw_engine.REFERENCE)
        assert yc.yld_spectral_selected_path(dtype) == _nw_engine.REFERENCE
        _nw_engine.set_path_override(None)
        monkeypatch.setattr(_nw_engine, "engine", lambda: None)
        assert yc.yld_spectral_selected_path(dtype) == _nw_engine.REFERENCE
    finally:
        _nw_engine.set_path_override(previous)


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
        yc,
        "YLD_SPECTRAL_QUALIFIED",
        frozenset((op, "f64", arch) for op in yc.YLD_SPECTRAL_OPERATIONS),
    )
    previous = _nw_engine.set_path_override(None)
    try:
        expected = _nw_engine.NATIVE if version >= 18 else _nw_engine.REFERENCE
        assert yc.yld_spectral_selected_path(ti.f64) == expected
        _nw_engine.set_path_override(_nw_engine.NATIVE)
        if version >= 18:
            assert yc.yld_spectral_selected_path(ti.f64) == _nw_engine.NATIVE
        else:
            with pytest.raises(RuntimeError, match="capabilities version"):
                yc.yld_spectral_selected_path(ti.f64)
    finally:
        _nw_engine.set_path_override(previous)


# --------------------------------------------------------------------------
# Criteria: value, gradient, Hessian and every gap decision of one Hessian evaluation


def _criterion_kernel(n_groups, n_params):
    def _impl(criterion, stress, rows, results, evaluations, centre):
        for k in range(stress.shape[0]):
            sigma = ti.Vector.zero(ti.f64, 6)
            for i in ti.static(range(6)):
                sigma[i] = stress[k, i]
            params = ti.Vector.zero(ti.f64, n_params)
            for i in ti.static(range(n_params)):
                params[i] = rows[k, i]
            peeq = ti.cast(0.0, ti.f64)
            results[k, 0] = criterion.value(sigma, peeq, params)
            q, normal, hessian, _q_p, _n_p = criterion.value_grad_hess(sigma, peeq, params)
            results[k, 1] = q
            for i in ti.static(range(6)):
                results[k, 2 + i] = normal[i]
            for row, column in ti.static(ti.ndrange(6, 6)):
                results[k, 8 + 6 * row + column] = hessian[row, column]
            _q_gradient, _n_gradient, fallback = criterion._hybrid_tensor_gradient(sigma, params)
            centre[k] = ti.cast(fallback, ti.f64)
            # The 13 points of the Hessian loop (centre, then minus and plus of each column),
            # formed as the criterion forms them, with the decision taken at each.
            q_centre = ti.cast(0.0, ti.f64)
            for evaluation in range(13):
                endpoint = ti.max(evaluation - 1, 0)
                column = endpoint // 2
                sign_index = endpoint % 2
                step = criterion._stress_step(sigma, q_centre, column)
                point = sigma
                if evaluation > 0:
                    perturbation = ti.Vector.zero(ti.f64, 6)
                    perturbation[column] = step
                    point = sigma + ti.cast(sign_index + sign_index - 1, ti.f64) * perturbation
                point_q, _point_normal, point_simple = criterion._simple_analytical_tensor_gradient(
                    point, params
                )
                if evaluation == 0:
                    q_centre = point_q
                min_gap = ti.cast(1.0, ti.f64)
                spectral_scale = ti.cast(0.0, ti.f64)
                for group in ti.static(range(n_groups)):
                    _transformed, values, gap, _active = yc.transformed_spectral_state(
                        point, criterion._transformation(params, group), ti.f64
                    )
                    min_gap = ti.min(min_gap, gap)
                    for i in ti.static(range(3)):
                        spectral_scale = ti.max(spectral_scale, ti.abs(values[i]))
                evaluations[k, evaluation, 0] = ti.cast(point_simple, ti.f64)
                evaluations[k, evaluation, 1] = min_gap
                evaluations[k, evaluation, 2] = step
                evaluations[k, evaluation, 3] = spectral_scale

    _impl.__annotations__ = {
        "criterion": ti.template(),
        "stress": ti.types.ndarray(dtype=ti.f64, ndim=2),
        "rows": ti.types.ndarray(dtype=ti.f64, ndim=2),
        "results": ti.types.ndarray(dtype=ti.f64, ndim=2),
        "evaluations": ti.types.ndarray(dtype=ti.f64, ndim=3),
        "centre": ti.types.ndarray(dtype=ti.f64, ndim=1),
    }
    return ti.kernel(_impl)


def _criterion_results(path, criterion, n_groups, stress, rows):
    n = stress.shape[0]
    results = np.zeros((n, 8 + 36))
    evaluations = np.zeros((n, 13, 4))
    centre = np.zeros(n)
    kernel = _criterion_kernel(n_groups, rows.shape[1])
    stress = np.ascontiguousarray(stress, dtype=np.float64)
    rows = np.ascontiguousarray(rows, dtype=np.float64)
    _with_path(path, lambda: kernel(criterion, stress, rows, results, evaluations, centre))
    return {
        "value": results[:, 0],
        "q": results[:, 1],
        "normal": results[:, 2:8],
        "hessian": results[:, 8:].reshape(n, 6, 6),
        "simple": evaluations[:, :, 0] > 0.0,
        "gap": evaluations[:, :, 1],
        "step": evaluations[:, :, 2],
        "scale": evaluations[:, :, 3],
        "fallback": centre > 0.0,
    }


def _l1_norm(groups):
    return max(np.abs(yc.make_stress_transformation(group)).sum(axis=0).max() for group in groups)


_CRITERIA = {
    "yld2004": (
        lambda: Yld2004Criterion(Yld2004Params(_EXPONENT, _GROUP_A + _GROUP_B)),
        (("fitted", (_GROUP_A, _GROUP_B)), ("isotropic", (_ISOTROPIC, _ISOTROPIC))),
    ),
    "yld2011": (
        lambda: Yld2011Criterion(Yld2011Params(_EXPONENT, _GROUP_A + _GROUP_B + _GROUP_C)),
        (
            ("fitted", (_GROUP_A, _GROUP_B, _GROUP_C)),
            ("isotropic", (_ISOTROPIC, _ISOTROPIC, _ISOTROPIC)),
        ),
    ),
}


@pytest.fixture(scope="module", params=sorted(_CRITERIA))
def criterion_paths(request):
    """Both paths of one criterion on the whole state set, each kernel compiled once."""
    _require_native("f64")
    make, groups_by_row = _CRITERIA[request.param]
    criterion = make()
    n_groups = len(groups_by_row[0][1])
    rows = [
        (name, (_EXPONENT, *(c for group in groups for c in group)))
        for name, groups in groups_by_row
    ]
    names, stress, row_values, expected, row_names = _scaled_states("f64", 20261209, rows)
    l1 = {name: _l1_norm(groups) for name, groups in groups_by_row}
    return {
        "criterion": criterion,
        "names": names,
        "expected": expected,
        "l1": np.array([l1[row_name] for row_name in row_names]),
        "reference": _criterion_results(
            _nw_engine.REFERENCE, criterion, n_groups, stress, row_values
        ),
        "native": _criterion_results(_nw_engine.NATIVE, criterion, n_groups, stress, row_values),
    }


def _dq(scale):
    return 2048.0 * _EPS["f64"] * scale


def _dn(gap, l1):
    return 48.0 * l1 * (512.0 / gap + 8192.0 * _EXPONENT) * _EPS["f64"]


@pytest.mark.slow
def test_criterion_takes_the_same_decisions(criterion_paths):
    """The centre's choice between the analytic and the source gradient, and the analytic or
    source choice at each of the 13 points of the Hessian loop, are the same on both paths.
    A state where they differ is listed in the failure message."""
    ref = criterion_paths["reference"]
    nat = criterion_paths["native"]
    flipped = [
        (name, ref["gap"][k], nat["gap"][k])
        for k, name in enumerate(criterion_paths["names"])
        if ref["fallback"][k] != nat["fallback"][k]
        or not np.array_equal(ref["simple"][k], nat["simple"][k])
    ]
    assert not flipped, flipped
    # The state set reaches both branches.
    assert ref["fallback"].any()
    assert not ref["fallback"].all()


@pytest.mark.slow
def test_criterion_threshold_states_take_the_intended_branch(criterion_paths):
    tolerance = criterion_paths["criterion"].eigenvalue_gap_tolerance
    for path in ("reference", "native"):
        result = criterion_paths[path]
        for k, (name, expected) in enumerate(
            zip(criterion_paths["names"], criterion_paths["expected"], strict=True)
        ):
            if expected is None or result["scale"][k, 0] == 0.0:
                continue
            assert (result["gap"][k, 0] > tolerance) == expected, (path, name)
            assert result["fallback"][k] == (not expected), (path, name)


@pytest.mark.slow
def test_criterion_value_gradient_and_hessian_match(criterion_paths):
    criterion = criterion_paths["criterion"]
    ref = criterion_paths["reference"]
    nat = criterion_paths["native"]
    rel_step = criterion.stress_relative_step
    for k, name in enumerate(criterion_paths["names"]):
        l1 = criterion_paths["l1"][k]
        scale_centre = ref["scale"][k, 0]
        scale_max = ref["scale"][k].max()
        steps = ref["step"][k, 1::2]
        h_min = steps.min()
        h_scale = np.abs(ref["hessian"][k]).max()
        dq_centre = _dq(scale_centre)
        dq_box = _dq(5.0 * scale_max)
        step_term = 4.0 * h_scale * rel_step * dq_centre / h_min

        assert abs(nat["value"][k] - ref["value"][k]) <= dq_centre, name
        assert abs(nat["q"][k] - ref["q"][k]) <= dq_centre, name

        if ref["fallback"][k]:
            normal_bound = _dq(scale_max) / h_min + step_term
        else:
            normal_bound = _dn(ref["gap"][k, 0], l1)
        assert np.abs(nat["normal"][k] - ref["normal"][k]).max() <= normal_bound, name

        for column in range(6):
            minus, plus = 1 + 2 * column, 2 + 2 * column
            analytic = not ref["fallback"][k] and ref["simple"][k, minus] and ref["simple"][k, plus]
            if analytic:
                bound = (_dn(ref["gap"][k, minus], l1) + _dn(ref["gap"][k, plus], l1)) / (
                    2.0 * steps[column]
                )
            else:
                bound = 4.0 * dq_box / h_min**2
            difference = np.abs(nat["hessian"][k][:, column] - ref["hessian"][k][:, column]).max()
            assert difference <= bound + step_term, (name, column)
