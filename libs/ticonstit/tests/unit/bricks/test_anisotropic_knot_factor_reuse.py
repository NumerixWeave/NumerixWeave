"""Factor reuse in the knot-split tangent (``KNOT_TANGENT_FACTOR_REUSE``) against the default form.

Two layers. The ``lu7_factor``/``lu7_solve``/``lu7_solve_multi6`` helpers are compared with
``solve7``/``solve7_multi6`` on the same matrices: equal success flags, solutions and smallest
scaled pivots to rounding. The Nixon return is then compiled once per form and driven over
the twelve-increment path of the backend-portability certification (same f64 card, time step
and bounded compile lane), each increment starting from the default form's state.

The two forms run the same elimination, but the reuse form applies it to the right-hand
sides after the factor is complete, so results are compared by tolerance, never bitwise:
``|reuse - default| <= rtol * |default| + rtol * max|default|`` with ``rtol = 1e-10`` in f64,
the gate of the portability certification. Counts and the converged flag must be equal.
"""

import gc
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from _helpers.oracles import nixon_reference as nixon_ref

from ticonstit.bricks import anisotropic_plasticity as plasticity
from ticonstit.bricks import dense7
from ticonstit.bricks.behaviour_factory import build_evp_behaviour
from ticonstit.criteria import NixonCriterion, NixonParams
from ticonstit.Stress_models import NixonRateHardening

_RTOL_F64 = 1.0e-10
_DTYPES = {"f64": (ti.f64, np.float64), "f32": (ti.f32, np.float32)}

# The Nixon card, time step and path of the backend-portability certification.
_NIXON_E, _NIXON_NU = 70_000.0, 0.31
_NIXON_PARAMS = NixonParams(
    tuple(nixon_ref.MATERIAL["peeq_knots"]),
    tuple(nixon_ref.MATERIAL["coefficient_values"][0]),
    tuple(nixon_ref.MATERIAL["coefficient_values"][1]),
    tuple(nixon_ref.MATERIAL["coefficient_values"][2]),
    tuple(nixon_ref.MATERIAL["coefficient_values"][3]),
    *(float(v) for v in nixon_ref.MATERIAL["a1_a5_a6"]),
)
_NIXON_CARD = dict(
    zip(("sigma0", "eps0", "n", "m", "edot0"), map(float, nixon_ref.MATERIAL["hardening"]))
)
_NIXON_DT = 0.01
_D1 = np.array([1.0, -0.35, -0.35, 0.12, -0.06, 0.09])
_D2 = np.array([0.10, 0.05, -0.15, 0.35, -0.25, 0.30])
# Load, non-proportional shear, elastic unload, reverse load; the reverse load crosses a knot.
_NIXON_PATH = 0.004 * np.asarray([_D1] * 4 + [_D2] * 2 + [-0.3 * _D2] + [-1.5 * _D1] * 5)
_FIRST_PLASTIC_STEP = 0
_ELASTIC_STEP = 7
_FLOAT_OUTPUTS = ("stress", "tangent", "scalars")
_SCALARS = ("peeq", "edot", "eqv_stress", "j2_vm", "dlam", "plastic_work_increment")
_COUNTS = ("iterations", "segments", "converged")


@pytest.fixture(scope="module", autouse=True)
def _taichi_cpu_runtime():
    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        advanced_optimization=False,
        cfg_optimization=False,
        unrolling_limit=0,
        log_level=ti.WARN,
    )
    yield
    gc.collect()
    ti.reset()


# --------------------------------------------------------------------------- #
# lu7 helpers against solve7 / solve7_multi6
# --------------------------------------------------------------------------- #
def _solve_both(ti_dtype, matrices, rhs_single, rhs_multi):
    n = matrices.shape[0]
    a = ti.Matrix.field(7, 7, ti_dtype, shape=n)
    b1 = ti.Vector.field(7, ti_dtype, shape=n)
    b6 = ti.Matrix.field(7, 6, ti_dtype, shape=n)
    x1 = ti.Vector.field(7, ti_dtype, shape=(2, n))
    x6 = ti.Matrix.field(7, 6, ti_dtype, shape=(2, n))
    # Rows: solve7, solve7_multi6, lu7_factor.
    ok = ti.field(ti.i32, shape=(3, n))
    pivot = ti.field(ti_dtype, shape=(3, n))
    a.from_numpy(matrices)
    b1.from_numpy(rhs_single)
    b6.from_numpy(rhs_multi)

    @ti.kernel
    def run():
        for i in a:
            x1[0, i], ok[0, i], pivot[0, i] = dense7.solve7(a[i], b1[i])
            x6[0, i], ok[1, i], pivot[1, i] = dense7.solve7_multi6(a[i], b6[i])
            lu, pivots, row_scale, col_scale, success, min_pivot = dense7.lu7_factor(a[i])
            ok[2, i] = success
            pivot[2, i] = min_pivot
            if success == 1:
                x1[1, i] = dense7.lu7_solve(lu, pivots, row_scale, col_scale, b1[i])
                x6[1, i] = dense7.lu7_solve_multi6(lu, pivots, row_scale, col_scale, b6[i])

    run()
    return x1.to_numpy(), x6.to_numpy(), ok.to_numpy(), pivot.to_numpy()


def _local_system_like_matrices(rng, count, np_dtype):
    """Well-conditioned 7x7 systems with a stress block ~1e11 beside a unit multiplier row."""

    matrices = rng.normal(size=(count, 7, 7)) + 4.0 * np.eye(7)
    row = np.ones(7)
    row[:6] = 1.0e11
    col = np.ones(7)
    col[6] = 1.0e-9
    scaled = matrices * row[None, :, None] * col[None, None, :]
    # Force row exchanges in half of the lanes.
    scaled[::2] = scaled[::2, ::-1, :]
    return np.ascontiguousarray(scaled.astype(np_dtype))


@pytest.mark.parametrize("dtype_name", ["f64", "f32"])
def test_lu7_factor_and_solves_agree_with_solve7(dtype_name):
    ti_dtype, np_dtype = _DTYPES[dtype_name]
    rng = np.random.default_rng(20261208)
    matrices = _local_system_like_matrices(rng, 16, np_dtype)
    rhs_single = rng.normal(size=(16, 7)).astype(np_dtype)
    rhs_multi = rng.normal(size=(16, 7, 6)).astype(np_dtype)

    x1, x6, ok, pivot = _solve_both(ti_dtype, matrices, rhs_single, rhs_multi)

    assert np.all(ok == 1)
    # Same elimination in another operation order: a few hundred ulps cover the reordering.
    rtol = 512.0 * np.finfo(np_dtype).eps
    for solved in (x1, x6):
        assert np.all(np.isfinite(solved))
        scale = np.max(np.abs(solved[0]))
        np.testing.assert_allclose(solved[1], solved[0], rtol=rtol, atol=rtol * scale)
    np.testing.assert_allclose(pivot[2], pivot[0], rtol=rtol)
    np.testing.assert_allclose(pivot[2], pivot[1], rtol=rtol)


@pytest.mark.parametrize("dtype_name", ["f64", "f32"])
def test_lu7_factor_rejects_the_matrices_solve7_rejects(dtype_name):
    ti_dtype, np_dtype = _DTYPES[dtype_name]
    rng = np.random.default_rng(7)
    matrices = _local_system_like_matrices(rng, 4, np_dtype)
    matrices[0, 3, :] = matrices[0, 1, :]  # two equal rows
    matrices[1, 5, :] = 0.0  # zero row
    matrices[2, :, 6] = 0.0  # zero seventh column
    rhs_single = rng.normal(size=(4, 7)).astype(np_dtype)
    rhs_multi = rng.normal(size=(4, 7, 6)).astype(np_dtype)

    _x1, _x6, ok, pivot = _solve_both(ti_dtype, matrices, rhs_single, rhs_multi)

    expected = np.array([0, 0, 0, 1], dtype=np.int32)
    for row in range(3):
        np.testing.assert_array_equal(ok[row], expected)
    tolerance = 16.0 * np.finfo(np_dtype).eps
    assert np.all(pivot[2, :3] <= tolerance)
    assert pivot[2, 3] > tolerance


def test_final_segment_sensitivity_from_a_failed_factor_keeps_its_inputs():
    """The status and the untouched sensitivities of a failed default solve."""

    rng = np.random.default_rng(11)
    blocks = _local_system_like_matrices(rng, 2, np.float64)
    blocks[1, 2, :] = 0.0
    systems = ti.Matrix.field(7, 7, ti.f64, shape=2)
    systems.from_numpy(blocks)
    start = rng.normal(size=(6, 6))
    start_field = ti.Matrix.field(6, 6, ti.f64, shape=())
    start_field.from_numpy(start)
    stress_out = ti.Matrix.field(6, 6, ti.f64, shape=(2, 2))
    seventh_out = ti.Vector.field(6, ti.f64, shape=(2, 2))
    ok = ti.field(ti.i32, shape=(2, 2))

    @ti.kernel
    def run():
        for k in systems:
            J = systems[k]
            A = ti.Matrix.zero(ti.f64, 6, 6)
            b = ti.Vector.zero(ti.f64, 6)
            c = ti.Vector.zero(ti.f64, 6)
            for i, j in ti.static(ti.ndrange(6, 6)):
                A[i, j] = J[i, j]
            for i in ti.static(range(6)):
                b[i] = J[i, 6]
                c[i] = J[6, i]
            d = J[6, 6]
            C = ti.Matrix.identity(ti.f64, 6) * 1.0e11
            c_delta_eps = ti.Vector([3.0e8, -1.0e8, 2.0e8, 5.0e7, -4.0e7, 1.0e7])
            previous_fraction = ti.Vector([0.2, -0.1, 0.05, 0.3, -0.25, 0.15]) * 1.0e-11
            rate_coupling = 2.5e9
            fraction = 0.375
            stress_out[0, k], seventh_out[0, k], ok[0, k] = plasticity._knot_segment_sensitivity(
                C,
                A,
                b,
                c,
                d,
                rate_coupling,
                c_delta_eps,
                fraction,
                start_field[None],
                previous_fraction,
            )
            lu, pivots, row_scale, col_scale, factor_ok, _pivot = dense7.lu7_factor(J)
            (
                stress_out[1, k],
                seventh_out[1, k],
                ok[1, k],
            ) = plasticity._knot_final_segment_sensitivity_from_factor(
                C,
                lu,
                pivots,
                row_scale,
                col_scale,
                factor_ok,
                rate_coupling,
                c_delta_eps,
                fraction,
                start_field[None],
                previous_fraction,
            )

    run()
    stress, seventh, status = stress_out.to_numpy(), seventh_out.to_numpy(), ok.to_numpy()
    np.testing.assert_array_equal(status, [[1, 0], [1, 0]])
    for values in (stress, seventh):
        scale = np.max(np.abs(values[0, 0]))
        np.testing.assert_allclose(
            values[1, 0], values[0, 0], rtol=_RTOL_F64, atol=_RTOL_F64 * scale
        )
        # A failed solve leaves the incoming sensitivities in place in both forms.
        np.testing.assert_array_equal(values[1, 1], values[0, 1])
    np.testing.assert_array_equal(stress[1, 1], start)


# --------------------------------------------------------------------------- #
# Knot-aware Nixon return with tangent: one compiled kernel per form
# --------------------------------------------------------------------------- #
def _nixon_elastic_matrix():
    lam = _NIXON_E * _NIXON_NU / ((1.0 + _NIXON_NU) * (1.0 - 2.0 * _NIXON_NU))
    two_mu = _NIXON_E / (1.0 + _NIXON_NU)
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[range(3), range(3)] += two_mu
    C[3:, 3:] = np.eye(3) * two_mu
    return C


def _nixon_block():
    model = SimpleNamespace(
        elastic=SimpleNamespace(raw_voigt_matrix=_nixon_elastic_matrix),
        plastic=NixonRateHardening(_NIXON_CARD, ti.f64),
    )
    return build_evp_behaviour(
        {
            "Behaviour": {"model": "AssociativeAnisotropicPlasticity", "options": {}},
            "Criterion": {"model": "nixon_j2j3"},
        },
        stress_model=model,
        criterion=NixonCriterion(_NIXON_PARAMS, ti.f64),
        context=SimpleNamespace(ti_type=ti.f64),
    )


@ti.data_oriented
class _MaterialPoint:
    """One-point ``update_with_tangent`` driver; the kernel compiles at the first ``step``."""

    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.sigma_n = ti.Vector.field(6, ti.f64, shape=())
        self.delta_eps = ti.Vector.field(6, ti.f64, shape=())
        self.peeq_n = ti.field(ti.f64, shape=())
        self.stress = ti.Vector.field(6, ti.f64, shape=())
        self.tangent = ti.Matrix.field(6, 6, ti.f64, shape=())
        self.scalars = ti.Vector.field(6, ti.f64, shape=())
        self.counts = ti.Vector.field(3, ti.i32, shape=())

    @ti.kernel
    def _step(self, dt: ti.f64, temperature: ti.f64):
        (
            stress,
            peeq,
            edot,
            eqv,
            j2,
            dlam,
            work,
            iterations,
            segments,
            converged,
            tangent,
        ) = self.behaviour.update_with_tangent(
            self.sigma_n[None], self.delta_eps[None], self.peeq_n[None], dt, temperature, 1.0, 0.0
        )
        flag = 0
        if converged:
            flag = 1
        self.stress[None] = stress
        self.tangent[None] = tangent
        self.scalars[None] = ti.Vector([peeq, edot, eqv, j2, dlam, work])
        self.counts[None] = ti.Vector([iterations, segments, flag])

    def step(self, sigma_n, delta_eps, peeq_n):
        self.sigma_n.from_numpy(np.asarray(sigma_n, dtype=np.float64))
        self.delta_eps.from_numpy(np.asarray(delta_eps, dtype=np.float64))
        self.peeq_n[None] = float(peeq_n)
        self._step(_NIXON_DT, 293.15)
        return {
            "stress": self.stress.to_numpy(),
            "tangent": self.tangent.to_numpy(),
            "scalars": self.scalars.to_numpy(),
            "counts": self.counts.to_numpy(),
        }


def _refuse_trace(*_args):
    raise AssertionError("the default form must not compile the factor-reuse helpers")


@pytest.fixture(scope="module")
def nixon_trajectories():
    """Per-increment outputs of both forms, each increment started from the default state.

    The default kernel is compiled with the reuse helper replaced by a function that raises,
    so its compilation proves that the default form does not reach the helper. The answers
    of the switch during each compilation are recorded.
    """

    switch = plasticity.knot_tangent_reuses_factor
    answers = {"default": [], "reuse": []}

    def recording_switch(form):
        def record():
            answers[form].append(switch())
            return answers[form][-1]

        return record

    with pytest.MonkeyPatch.context() as patch:
        assert plasticity.KNOT_TANGENT_FACTOR_REUSE is False
        patch.setattr(plasticity, "lu7_factor", _refuse_trace)
        patch.setattr(plasticity, "knot_tangent_reuses_factor", recording_switch("default"))
        default_point = _MaterialPoint(_nixon_block())
        default_first = default_point.step(np.zeros(6), _NIXON_PATH[0], 0.0)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plasticity, "KNOT_TANGENT_FACTOR_REUSE", True)
        patch.setattr(plasticity, "knot_tangent_reuses_factor", recording_switch("reuse"))
        reuse_point = _MaterialPoint(_nixon_block())
        reuse_first = reuse_point.step(np.zeros(6), _NIXON_PATH[0], 0.0)

    default, reuse = [default_first], [reuse_first]
    for delta_eps in _NIXON_PATH[1:]:
        sigma_n, peeq_n = default[-1]["stress"], default[-1]["scalars"][0]
        default.append(default_point.step(sigma_n, delta_eps, peeq_n))
        reuse.append(reuse_point.step(sigma_n, delta_eps, peeq_n))
    return SimpleNamespace(default=default, reuse=reuse, switch_answers=answers)


def _assert_same_outputs(reuse, default):
    np.testing.assert_array_equal(reuse["counts"], default["counts"], err_msg=str(_COUNTS))
    for name in _FLOAT_OUTPUTS:
        assert np.all(np.isfinite(reuse[name])), name
        peak = float(np.max(np.abs(default[name])))
        np.testing.assert_allclose(
            reuse[name], default[name], rtol=_RTOL_F64, atol=_RTOL_F64 * peak, err_msg=name
        )


def test_factor_reuse_is_off_by_default():
    assert plasticity.KNOT_TANGENT_FACTOR_REUSE is False
    assert plasticity.knot_tangent_reuses_factor() is False


@pytest.mark.slow
def test_switch_selects_the_form_when_the_kernel_is_compiled(nixon_trajectories):
    # The default kernel compiled although the reuse helper would have raised (see the
    # fixture); each kernel asked the switch while it was compiled.
    assert nixon_trajectories.switch_answers == {"default": [False], "reuse": [True]}
    assert plasticity.KNOT_TANGENT_FACTOR_REUSE is False


@pytest.mark.slow
def test_reuse_matches_default_on_the_first_plastic_increment(nixon_trajectories):
    default = nixon_trajectories.default[_FIRST_PLASTIC_STEP]
    reuse = nixon_trajectories.reuse[_FIRST_PLASTIC_STEP]
    iterations, segments, converged = default["counts"]
    assert converged == 1 and segments == 1 and iterations > 0
    assert default["scalars"][_SCALARS.index("dlam")] > 0.0
    assert np.max(np.abs(default["tangent"] - _nixon_elastic_matrix())) > 1.0
    _assert_same_outputs(reuse, default)


@pytest.mark.slow
def test_reuse_matches_default_on_a_knot_landing_increment(nixon_trajectories):
    landings = [
        step
        for step, out in enumerate(nixon_trajectories.default)
        if out["counts"][_COUNTS.index("segments")] > 1
    ]
    assert landings, "the path must commit at least one knot landing"
    for step in landings:
        default = nixon_trajectories.default[step]
        assert default["counts"][_COUNTS.index("converged")] == 1
        _assert_same_outputs(nixon_trajectories.reuse[step], default)


@pytest.mark.slow
def test_reuse_matches_default_on_every_increment_of_the_path(nixon_trajectories):
    elastic = nixon_trajectories.default[_ELASTIC_STEP]
    assert elastic["scalars"][_SCALARS.index("dlam")] == 0.0
    np.testing.assert_array_equal(elastic["tangent"], _nixon_elastic_matrix())
    for default, reuse in zip(nixon_trajectories.default, nixon_trajectories.reuse, strict=True):
        assert default["counts"][_COUNTS.index("converged")] == 1
        _assert_same_outputs(reuse, default)
