"""Factor reuse of the device local CZM solver (``FACTOR_REUSE``) against the reference path.

One four-point record is solved by a reference solver and by a factor-reuse solver:

- points 0 and 1: the axis-aligned and oblique scalar-law points of the host/device parity
  test, loaded from a cold start into softening, with nonzero degradation slopes;
- point 2: zero strain, a fully damaged interface and ``a_gamma = 0``, whose ``g_q`` has two
  exactly zero columns, so every post-Newton solve meets a zero pivot;
- point 3: the same with ``a_gamma = 1e-9`` and accepted damage ``1 - 1e-9``, a
  near-singular ``g_q`` that passes the zero-pivot test.

Integer outputs (status, iteration counts, closed-set masks, the Schur ``ok`` flags and
failure count) must be equal. Float outputs are compared by tolerance, never bitwise: both
paths eliminate in the same order, but the compiler may contract multiply-adds differently
in the two kernels. f64 only, as the solver is.
"""

import gc

import numpy as np
import pytest
import taichi as ti

from ticonstit import CompositeLocalCZM_ti as czm
from ticonstit.CohesiveChen2021 import resolve_chen2021_params
from ticonstit.CompositeLocalCZM_ti import (
    STATUS_CONVERGED,
    STATUS_SINGULAR_TANGENT,
    LocalCZMDeviceSolver,
    _gauss_solve6_reference,
    _lu_factor6,
    _lu_solve6,
    allocate_device_inputs,
    allocate_device_state,
    allocate_schur_sensitivity,
    upload_degradation_slopes,
    upload_device_inputs,
    upload_strain,
)
from ticonstit.utils.elastic_tensor import isotropic_C4_from_Ev

_EPS = float(np.finfo(np.float64).eps)

PARAMS_RAW = {"t0n": 53.0, "t0t": 105.0, "GIc": 0.5, "GIIc": 0.9, "eta": 0.99}
C_YARN = isotropic_C4_from_Ev(200000.0, 0.2)
C_MATRIX = isotropic_C4_from_Ev(41000.0, 0.3)
_N_OBLIQUE = np.array([1.0, 0.5, 0.25]) / np.linalg.norm([1.0, 0.5, 0.25])
NORMALS = np.array([[0.0, 1.0, 0.0], _N_OBLIQUE, [0.0, 1.0, 0.0], _N_OBLIQUE])
F_YARN = np.array([0.45, 0.62, 0.45, 0.62])
A_GAMMA = np.array([40.0, 25.0, 0.0, 1.0e-9])
Z_ACCEPTED = np.array([0.0, 0.0, 1.0, 1.0 - 1.0e-9])
DG_YARN, DG_MATRIX = -0.7, -0.3
# Elastic, onset of softening, and deep softening (the last needs line-search steps).
AMPLITUDES = (0.005, 0.045, 0.12)
N = 4
REGULAR = slice(0, 2)
SINGULAR = 2
NEAR_SINGULAR = 3

# Relative to the peak magnitude of the field over the regular points. Measured maximum on
# CPU f64: 2.1e-13 (``dpsi_plus_yarn_deps`` in deep softening, where the peak is small).
_RTOL = 1.0e-10
# Looser, because the solution is amplified by the conditioning of the near-singular g_q.
# Measured maximum on CPU f64: 1.3e-16.
_RTOL_NEAR_SINGULAR = 1.0e-6
# The converged solution and its tangent, relative to the field's peak over the regular points.
_RTOL_CONVERGED = 1.0e-12
_CONVERGED_FIELDS = ("q_l", "stress_bar", "t", "C_alg_p2")
# Why the traction residual is not compared between the paths: Newton stops once the residual
# norm is at or below the solver's tolerance, and the field reports that norm divided by the
# residual scale. Below the tolerance it is the round-off of the converged iterate (about 1e-16
# here), so two paths whose solutions agree to 1e-15 report residuals that differ by 100 % of
# themselves. Each path's residual is checked against the tolerance instead.
_RESIDUAL = "traction_residual"
# What is left of ``eps_bar - (f_y eps_y + f_m eps_m + jump)``: zero but for the rounding of about
# a dozen operations on strains, so it is checked on the scale of the strain, not between the paths.
_KINEMATICS = "kinematics_residual"
_KINEMATICS_EPS = 8.0


@pytest.fixture(scope="module", autouse=True)
def _taichi_cpu_runtime():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False)
    yield
    gc.collect()
    ti.reset()


def _strain_directions():
    """Pure normal opening, opening plus shear, and zero strain for the two singular points."""
    n0 = NORMALS[0]
    n1 = NORMALS[1]
    t1 = np.cross(n1, [0.0, 0.0, 1.0])
    t1 /= np.linalg.norm(t1)
    d1 = np.outer(n1, n1) + 0.4 * (np.outer(n1, t1) + np.outer(t1, n1))
    return np.stack([np.outer(n0, n0), d1, np.zeros((3, 3)), np.zeros((3, 3))])


def _solver(factor_reuse, **kwargs):
    saved = czm.FACTOR_REUSE
    czm.FACTOR_REUSE = factor_reuse
    try:
        return LocalCZMDeviceSolver(C_YARN, C_MATRIX, resolve_chen2021_params(PARAMS_RAW), **kwargs)
    finally:
        czm.FACTOR_REUSE = saved


def _snapshot(*records):
    fields = {}
    for record in records:
        for name, field in vars(record).items():
            if hasattr(field, "to_numpy"):
                fields[name] = field.to_numpy()
    return fields


@pytest.fixture(scope="module")
def records():
    """``(inputs, out, sens, eps, directions)`` shared by every solve of the module."""
    inputs = allocate_device_inputs(N)
    out = allocate_device_state(N, diagnostics=False)
    sens = allocate_schur_sensitivity(N)
    eps = ti.field(ti.f64, shape=(N, 3, 3))
    upload_device_inputs(
        inputs, NORMALS, np.maximum(A_GAMMA, 1.0), F_YARN, 1.0 - F_YARN, Z_ACCEPTED
    )
    # ``upload_device_inputs`` refuses a non-positive interface density.
    inputs.a_gamma.from_numpy(A_GAMMA)
    upload_degradation_slopes(inputs, np.full(N, DG_YARN), np.full(N, DG_MATRIX), N)
    return inputs, out, sens, eps, _strain_directions()


@pytest.fixture(scope="module")
def solvers():
    """``{factor_reuse: solver}``, shared so each solver compiles its kernels once."""
    built = {factor_reuse: _solver(factor_reuse) for factor_reuse in (False, True)}
    for factor_reuse, solver in built.items():
        assert solver.factor_reuse is factor_reuse
    return built


@pytest.fixture(scope="module")
def runs(records, solvers):
    """``{(factor_reuse, amplitude): (after_schur, after_tangent)}`` snapshots of every field.

    ``after_schur``: Newton and drive derivative without the tangent, then the Schur
    sensitivity. ``after_tangent``: a second solve with drive derivative and tangent.
    """
    inputs, out, sens, eps, directions = records
    results = {}
    for factor_reuse, solver in solvers.items():
        for amplitude in AMPLITUDES:
            upload_strain(eps, amplitude * directions)
            solver.solve(
                N, eps, inputs, out, use_q_cache=False, return_tangent=False, drive_derivative=True
            )
            solver.schur_sensitivity(N, eps, inputs, out, sens, strict=False)
            after_schur = _snapshot(out, sens)
            # Not written without the tangent: it still holds the previous solve's tangent.
            del after_schur["C_alg_p2"]
            solver.solve(N, eps, inputs, out, use_q_cache=False, drive_derivative=True)
            results[factor_reuse, amplitude] = (after_schur, _snapshot(out))
    return results


def _assert_residuals_converged(snapshot, solver):
    """The reported residual of every converged point is within the solver's tolerance."""
    converged = snapshot["status"] == STATUS_CONVERGED
    bound = solver.residual_tol / solver.res_scale
    residual = snapshot[_RESIDUAL][converged]
    assert np.isfinite(residual).all()
    assert np.all(residual <= bound), (residual, bound)


def _assert_kinematics_closed(snapshot, amplitude):
    """The strains of the constituents and the jump add up to the applied strain."""
    strain = amplitude * float(np.max(np.abs(_strain_directions())))
    residual = snapshot[_KINEMATICS]
    bound = _KINEMATICS_EPS * _EPS * strain
    assert np.all(residual <= bound), (residual, bound)


def _assert_fields_agree(reference, reuse, amplitude):
    assert reference.keys() == reuse.keys()
    for snapshot in (reference, reuse):
        _assert_kinematics_closed(snapshot, amplitude)
    for name in _CONVERGED_FIELDS:
        if name not in reference:
            continue
        ref, new = reference[name][REGULAR], reuse[name][REGULAR]
        peak = float(np.max(np.abs(ref)))
        np.testing.assert_allclose(new, ref, rtol=0.0, atol=_RTOL_CONVERGED * peak, err_msg=name)
    for name, ref in reference.items():
        new = reuse[name]
        if name in (_RESIDUAL, _KINEMATICS):
            # Fail-closed values at a zero pivot are still equal on both paths.
            np.testing.assert_array_equal(new[SINGULAR], ref[SINGULAR], err_msg=name)
            continue
        if np.issubdtype(ref.dtype, np.integer):
            np.testing.assert_array_equal(new, ref, err_msg=name)
            continue
        if ref.ndim == 0:
            assert new == pytest.approx(ref, rel=_RTOL), name
            continue
        assert np.isfinite(ref[REGULAR]).all(), name
        peak = float(np.max(np.abs(ref[REGULAR])))
        np.testing.assert_allclose(
            new[REGULAR], ref[REGULAR], rtol=0.0, atol=_RTOL * peak, err_msg=name
        )
        # A zero pivot leaves the outputs at their fail-closed values on both paths.
        np.testing.assert_array_equal(new[SINGULAR], ref[SINGULAR], err_msg=name)
        near_ref, near_new = ref[NEAR_SINGULAR], new[NEAR_SINGULAR]
        np.testing.assert_array_equal(np.isfinite(near_new), np.isfinite(near_ref), err_msg=name)
        finite = np.isfinite(near_ref)
        if finite.any():
            near_peak = float(np.max(np.abs(near_ref[finite])))
            np.testing.assert_allclose(
                near_new[finite],
                near_ref[finite],
                rtol=0.0,
                atol=_RTOL_NEAR_SINGULAR * near_peak,
                err_msg=name,
            )


@pytest.mark.slow
@pytest.mark.parametrize("amplitude", AMPLITUDES)
def test_factor_reuse_matches_reference(runs, solvers, amplitude):
    ref_schur, ref_tangent = runs[False, amplitude]
    new_schur, new_tangent = runs[True, amplitude]
    for factor_reuse, snapshots in (
        (False, (ref_schur, ref_tangent)),
        (True, (new_schur, new_tangent)),
    ):
        for snapshot in snapshots:
            _assert_residuals_converged(snapshot, solvers[factor_reuse])
    _assert_fields_agree(ref_schur, new_schur, amplitude)
    _assert_fields_agree(ref_tangent, new_tangent, amplitude)


@pytest.mark.slow
@pytest.mark.parametrize("factor_reuse", [False, True])
def test_regular_points_converge_and_export_every_derivative(runs, factor_reuse):
    """The comparison is not between two failed solves, and the slopes are live."""
    for amplitude in AMPLITUDES:
        after_schur, after_tangent = runs[factor_reuse, amplitude]
        for snapshot in (after_schur, after_tangent):
            np.testing.assert_array_equal(snapshot["status"][REGULAR], STATUS_CONVERGED)
            for name in ("dtrace_yarn", "dtrace_matrix", "dpsi_plus_yarn", "dpsi_plus_matrix"):
                assert np.all(snapshot[name][REGULAR] != 0.0), name
        np.testing.assert_array_equal(after_schur["ok"][REGULAR], 1)
        assert np.all(np.abs(after_schur["dsig_bar_dd"][REGULAR]).max(axis=(1, 2)) > 0.0)
        assert np.all(np.abs(after_tangent["C_alg_p2"][REGULAR]).max(axis=(1, 2)) > 0.0)
    # The last amplitude is in softening and took more than one Newton step.
    deep = runs[factor_reuse, AMPLITUDES[-1]][1]
    assert np.all(deep["z"][REGULAR] > 0.5)
    assert np.all(deep["iterations"][REGULAR] > 1)


@pytest.mark.slow
@pytest.mark.parametrize("factor_reuse", [False, True])
def test_zero_pivot_is_reported_the_same_way(runs, factor_reuse):
    """Newton converges at zero strain, then each post-Newton solve meets the zero pivot."""
    for amplitude in AMPLITUDES:
        after_schur, after_tangent = runs[factor_reuse, amplitude]
        # Without the tangent the status stays converged; the Schur export fails closed and
        # the drive derivative keeps its zero fallback.
        assert after_schur["status"][SINGULAR] == STATUS_CONVERGED
        assert after_schur["ok"][SINGULAR] == 0
        assert after_schur["failures"] >= 1
        for name in ("dtrace_yarn", "dtrace_matrix", "dpsi_plus_yarn", "dpsi_plus_matrix"):
            assert after_schur[name][SINGULAR] == 0.0, name
        assert after_tangent["status"][SINGULAR] == STATUS_SINGULAR_TANGENT
        # The near-singular point passes the zero-pivot test on both paths.
        assert after_tangent["status"][NEAR_SINGULAR] == STATUS_CONVERGED


_DRIVE_FIELDS = ("dtrace_yarn", "dtrace_matrix", "dpsi_plus_yarn", "dpsi_plus_matrix")
_FACTOR_FIELDS = ("factor_lu", "factor_piv", "factor_singular")
# The first solve leaves a factor at the deepest load; the later solves are at the onset load.
_STALE_AMPLITUDE = AMPLITUDES[-1]
_TARGET_AMPLITUDE = AMPLITUDES[1]


def _factor_fields(solver):
    blocks = solver._blocks
    if not blocks.factor_reuse:
        return None
    return {name: getattr(blocks, name).to_numpy() for name in _FACTOR_FIELDS}


@pytest.fixture(scope="module")
def unrequested_runs(records, solvers):
    """Per ``factor_reuse``: a solve that requests neither tangent nor drive derivative.

    Each solver solves with the tangent at ``_STALE_AMPLITUDE`` (``stale_tangent``), which
    with factor reuse stores a factor of that state; then at ``_TARGET_AMPLITUDE`` without
    tangent or drive derivative (``no_request``, with the factor fields read before and after
    it); then at ``_TARGET_AMPLITUDE`` with the tangent (``tangent``). A tangent built from the
    factor of the first solve would be the wrong one.
    """
    inputs, out, _sens, eps, directions = records
    results = {}
    for factor_reuse, solver in solvers.items():
        upload_strain(eps, _STALE_AMPLITUDE * directions)
        solver.solve(N, eps, inputs, out, use_q_cache=False)
        stale_tangent = out.C_alg_p2.to_numpy()
        factor_before = _factor_fields(solver)

        upload_strain(eps, _TARGET_AMPLITUDE * directions)
        solver.solve(N, eps, inputs, out, use_q_cache=False, return_tangent=False)
        factor_after = _factor_fields(solver)
        no_request = _snapshot(out)
        # Not written by this solve: they hold earlier solves' values.
        for name in ("C_alg_p2", *_DRIVE_FIELDS):
            del no_request[name]

        solver.solve(N, eps, inputs, out, use_q_cache=False)
        tangent = _snapshot(out)
        for name in _DRIVE_FIELDS:
            del tangent[name]
        results[factor_reuse] = {
            "stale_tangent": stale_tangent,
            "factor_before": factor_before,
            "factor_after": factor_after,
            "no_request": no_request,
            "tangent": tangent,
        }
    return results


@pytest.mark.slow
def test_solve_without_tangent_or_drive_derivative_matches_reference_and_stores_no_factor(
    unrequested_runs,
):
    reference, reuse = unrequested_runs[False], unrequested_runs[True]
    _assert_fields_agree(reference["no_request"], reuse["no_request"], _TARGET_AMPLITUDE)
    np.testing.assert_array_equal(reuse["no_request"]["status"][REGULAR], STATUS_CONVERGED)
    assert reference["factor_before"] is None
    before, after = reuse["factor_before"], reuse["factor_after"]
    assert np.all(np.abs(before["factor_lu"][REGULAR]).max(axis=(1, 2)) > 0.0)
    for name in _FACTOR_FIELDS:
        # Whether the field was written, not a numerical comparison: it must be untouched.
        np.testing.assert_array_equal(after[name], before[name], err_msg=name)


@pytest.mark.slow
def test_tangent_after_a_solve_without_tangent_is_not_built_from_a_stale_factor(
    unrequested_runs,
):
    reference, reuse = unrequested_runs[False], unrequested_runs[True]
    _assert_fields_agree(reference["tangent"], reuse["tangent"], _TARGET_AMPLITUDE)
    # The case discriminates: the tangent of the stale state is far from the target one.
    target = reference["tangent"]["C_alg_p2"][REGULAR]
    stale = reference["stale_tangent"][REGULAR]
    peak = float(np.max(np.abs(target)))
    assert float(np.max(np.abs(stale - target))) > 1.0e3 * _RTOL * peak


def test_factor_reuse_is_off_by_default_and_ignored_under_a_split_law():
    assert czm.FACTOR_REUSE is False
    default = _solver(False, scratch_voxels=2)
    assert default.factor_reuse is False
    assert default._blocks.factor_reuse is False
    assert default._blocks.factor_lu is None

    reuse = _solver(True, scratch_voxels=2)
    assert reuse.factor_reuse is True
    assert reuse._blocks.factor_reuse is True
    assert reuse._blocks.factor_lu.shape == (2, 6, 6)
    assert reuse._blocks.factor_piv.shape == (2, 5)
    assert reuse._blocks.factor_singular.shape == (2,)
    # The flag is read at construction only.
    assert czm.FACTOR_REUSE is False

    split = _solver(True, split_yarn="modal_amor", scratch_voxels=2)
    assert split.factor_reuse is False
    assert split._blocks.factor_reuse is False


def _factor_and_solve(matrices, rhs):
    n, columns = matrices.shape[0], rhs.shape[2]
    a = ti.Matrix.field(6, 6, ti.f64, shape=n)
    b = ti.Matrix.field(6, columns, ti.f64, shape=n)
    x_ref = ti.Matrix.field(6, columns, ti.f64, shape=n)
    x_lu = ti.Matrix.field(6, columns, ti.f64, shape=n)
    sing_ref = ti.field(ti.i32, shape=n)
    sing_lu = ti.field(ti.i32, shape=n)
    a.from_numpy(matrices)
    b.from_numpy(rhs)

    @ti.kernel
    def run():
        for i in a:
            x_ref[i], sing_ref[i] = _gauss_solve6_reference(a[i], b[i])
            lu, piv, sing_lu[i] = _lu_factor6(a[i])
            x_lu[i] = _lu_solve6(lu, piv, b[i])

    run()
    return x_ref.to_numpy(), sing_ref.to_numpy(), x_lu.to_numpy(), sing_lu.to_numpy()


@pytest.mark.parametrize("columns", [1, 6])
def test_split_factor_and_solve_match_the_reference_elimination(columns):
    """Same solution within ``64 * n * eps * kappa`` and the same zero-pivot flag."""
    rng = np.random.default_rng(20261208 + columns)
    good = []
    for _ in range(12):
        left, _ = np.linalg.qr(rng.normal(size=(6, 6)))
        right, _ = np.linalg.qr(rng.normal(size=(6, 6)))
        good.append(left @ np.diag(rng.uniform(0.5, 2.0, size=6)) @ right.T)
    # Zero pivots that are exact in any operation order.
    zero_column = rng.normal(size=(6, 6))
    zero_column[:, 3] = 0.0
    zero_row = rng.normal(size=(6, 6))
    zero_row[2] = 0.0
    duplicate = np.eye(6)
    duplicate[5] = duplicate[4]
    last_pivot = np.eye(6)
    last_pivot[5, 5] = 0.0
    singular = [zero_column, zero_row, duplicate, last_pivot]
    matrices = np.concatenate([np.array(good), np.array(singular)])
    rhs = rng.normal(size=(matrices.shape[0], 6, columns))

    x_ref, sing_ref, x_lu, sing_lu = _factor_and_solve(matrices, rhs)

    np.testing.assert_array_equal(sing_lu, sing_ref)
    assert not sing_ref[: len(good)].any()
    assert sing_ref[len(good) :].all()
    for k in range(len(good)):
        bound = 64 * 6 * _EPS * np.linalg.cond(matrices[k])
        assert np.max(np.abs(x_lu[k] - x_ref[k])) <= bound * np.max(np.abs(x_ref[k]))
        residual = matrices[k] @ x_lu[k].reshape(6, columns) - rhs[k]
        assert np.max(np.abs(residual)) <= bound * np.max(np.abs(rhs[k]))


def test_split_factor_propagates_a_nonfinite_matrix_without_a_singular_flag():
    matrix = np.eye(6)
    matrix[4, 4] = np.nan
    x_ref, sing_ref, x_lu, sing_lu = _factor_and_solve(matrix[None], np.ones((1, 6, 1)))
    np.testing.assert_array_equal(sing_lu, sing_ref)
    assert sing_ref[0] == 0
    assert not np.isfinite(x_ref).all()
    assert not np.isfinite(x_lu).all()
