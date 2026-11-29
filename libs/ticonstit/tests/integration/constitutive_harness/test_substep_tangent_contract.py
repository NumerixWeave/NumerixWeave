"""Anisotropic block substep tangent, retry status, and Nixon knot segment selection and continuation."""

import gc
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from _helpers.criterion_rows import criterion_row

from ticonstit.bricks import (
    anisotropic_substepped_with_tangent,  # noqa: F401 (public-entry contract)
    substep_retry_status,
)
from ticonstit.bricks.anisotropic_plasticity import (
    AssociativeAnisotropicPlasticityBlock,
)
from ticonstit.bricks.substepping import SubstepPolicy
from ticonstit.criteria import J2Criterion
from ticonstit.criteria.nixon_j2j3 import NixonCriterion, NixonParams
from ticonstit.Stress_models import NixonRateHardening

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


# --------------------------------------------------------------------------- #
# Substepping carriers                                                        #
# --------------------------------------------------------------------------- #
def _isotropic_raw_matrix(K=160.0, mu=80.0):
    lam = K - 2.0 * mu / 3.0
    C = np.zeros((6, 6), dtype=float)
    C[:3, :3] = lam
    C[range(3), range(3)] += 2.0 * mu
    C[3:, 3:] = np.eye(3) * 2.0 * mu
    return C


class _Elastic:
    def raw_voigt_matrix(self):
        return _isotropic_raw_matrix()


class _LinearHardening:
    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        return 90.0 + 18.0 * peeq, 1.0, 1.0, 18.0, 0.0, 0.0

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        return 90.0 + 18.0 * peeq, 18.0

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return 18.0

    @ti.func
    def get_dH(self, edot):
        return 0.0

    @ti.func
    def get_dQ(self, temperature):
        return 0.0


class _QuadraticHardening(_LinearHardening):
    def __init__(self, curvature=200.0):
        self.curvature = float(curvature)

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        R = 90.0 + 18.0 * peeq + self.curvature * peeq**2
        return R, 1.25, 0.8, 18.0 + 2.0 * self.curvature * peeq, 0.0, 0.0

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        return (
            90.0 + 18.0 * peeq + self.curvature * peeq**2,
            18.0 + 2.0 * self.curvature * peeq,
        )


class _StressModel:
    def __init__(self, hardening=None):
        self.elastic = _Elastic()
        self.plastic = hardening or _LinearHardening()


_SUBSTEP_FIELDS = {}
_SUBSTEP_KERNELS = {}


def _substep_fields(dtype):
    key = str(dtype)
    if key not in _SUBSTEP_FIELDS:
        _SUBSTEP_FIELDS[key] = {
            "sigma": ti.Vector.field(6, dtype, shape=()),
            "deps": ti.Vector.field(6, dtype, shape=()),
            "stress": ti.Vector.field(6, dtype, shape=()),
            "tangent": ti.Matrix.field(6, 6, dtype, shape=()),
            "out": ti.field(dtype, shape=4),
        }
    return _SUBSTEP_FIELDS[key]


def _substep_kernel(block):
    key = id(block)
    if key not in _SUBSTEP_KERNELS:
        fields = _substep_fields(block.float_ti)

        @ti.kernel
        def drive(peeq_n: block.float_ti, dt: block.float_ti):
            (
                stress,
                peeq,
                _edot,
                _eqv_stress,
                _j2_vm,
                _dlam,
                _work,
                _iterations,
                substeps,
                converged,
                tangent,
            ) = block.update_with_tangent(
                fields["sigma"][None],
                fields["deps"][None],
                peeq_n,
                dt,
                300.0,
                1.0,
                0.0,
            )
            fields["stress"][None] = stress
            fields["tangent"][None] = tangent
            fields["out"][0] = peeq
            fields["out"][1] = substeps
            fields["out"][2] = 1.0 if converged else 0.0

        _SUBSTEP_KERNELS[key] = drive
    return _SUBSTEP_KERNELS[key]


def _run_substep(block, sigma_n, deps, *, peeq=0.03, dt=1.0):
    fields = _substep_fields(block.float_ti)
    fields["sigma"][None] = np.asarray(sigma_n, dtype=float)
    fields["deps"][None] = np.asarray(deps, dtype=float)
    _substep_kernel(block)(peeq, dt)
    return (
        fields["stress"][None].to_numpy(),
        fields["out"].to_numpy(),
        fields["tangent"][None].to_numpy(),
    )


_CUT_FACTOR = 2
_BLOCK_CACHE = {}


def _substep_block():
    """Build the substepping block lazily (after the session ``ti.init``)."""

    if "substep" not in _BLOCK_CACHE:
        _BLOCK_CACHE["substep"] = AssociativeAnisotropicPlasticityBlock(
            _StressModel(_QuadraticHardening()),
            J2Criterion(),
            substep_policy=SubstepPolicy(max_substeps=32, cut_factor=_CUT_FACTOR),
            max_iter=1,
            rel_tol=1.0e-6,
            abs_tol=1.0e-10,
        )
    return _BLOCK_CACHE["substep"]


# Engineered so the whole increment fails at 1, 2, 4, 8 substeps and only
# converges at 16 (crosses the 8 -> 16 retry boundary).
_ESCALATING_SIGMA = np.array([8.0, -3.0, 1.0, 2.0, -1.0, 4.0])
_ESCALATING_DEPS = np.array([0.42, -0.16, -0.08, 0.13, -0.09, 0.11])
# A near-elastic increment that converges on the first (n_used == 1) attempt.
_QUIET_DEPS = np.array([2.0e-4, -1.0e-4, 5.0e-5, 1.0e-4, -0.5e-4, 0.5e-4])


# --------------------------------------------------------------------------- #
# Nixon carriers                                                              #
# --------------------------------------------------------------------------- #
_ROOT = Path(__file__).resolve().parents[5]
with np.load(_ROOT / "tests/oracles/data/nixon_goldens.npz") as _g:
    _NX_KNOTS = tuple(float(v) for v in _g["peeq_knots"])
    _NX_ROWS = tuple(tuple(float(v) for v in row) for row in _g["coefficient_values"])
    _NX_FIXED = tuple(float(v) for v in _g["a1_a5_a6"])

_NX_PARAMS = NixonParams(_NX_KNOTS, *_NX_ROWS, *_NX_FIXED)
_NX_64 = NixonCriterion(_NX_PARAMS, ti.f64)
# Interior knot straddled by the Nixon tests (knots == [0, .02, .05, .1, .2, .4]).
_KNOT = _NX_KNOTS[3]
_LEFT_SEGMENT = 2
_RIGHT_SEGMENT = 3

_SEAM_FIELDS = {}
_SEAM_KERNEL = {}


def _seam_fields():
    if "sigma" not in _SEAM_FIELDS:
        _SEAM_FIELDS["sigma"] = ti.Vector.field(6, ti.f64, shape=())
        _SEAM_FIELDS["q"] = ti.field(ti.f64, shape=3)
        _SEAM_FIELDS["q_p"] = ti.field(ti.f64, shape=3)
        # rows: 0 default (== left), 1 explicit left freeze, 2 right freeze.
        _SEAM_FIELDS["normal"] = ti.Matrix.field(3, 6, ti.f64, shape=())
    return _SEAM_FIELDS


def _seam_kernel():
    _seam_fields()
    if "k" not in _SEAM_KERNEL:

        @ti.kernel
        def drive(peeq: ti.f64, left_active: ti.f64, right_active: ti.f64):
            sigma = _SEAM_FIELDS["sigma"][None]
            # The public segment-selection seam on the cheap gradient path (no
            # Hessian): 0 ordinary/default entry, 1 explicit left freeze, 2 right.
            q0, n0, qp0 = _NX_64.value_grad(sigma, peeq, criterion_row(_NX_64))
            q1, n1, qp1 = _NX_64.value_grad_frozen_segment(sigma, peeq, left_active, 0.0)
            q2, n2, qp2 = _NX_64.value_grad_frozen_segment(sigma, peeq, right_active, 0.0)
            _SEAM_FIELDS["q"][0] = q0
            _SEAM_FIELDS["q"][1] = q1
            _SEAM_FIELDS["q"][2] = q2
            _SEAM_FIELDS["q_p"][0] = qp0
            _SEAM_FIELDS["q_p"][1] = qp1
            _SEAM_FIELDS["q_p"][2] = qp2
            for j in ti.static(range(6)):
                _SEAM_FIELDS["normal"][None][0, j] = n0[j]
                _SEAM_FIELDS["normal"][None][1, j] = n1[j]
                _SEAM_FIELDS["normal"][None][2, j] = n2[j]

        _SEAM_KERNEL["k"] = drive
    return _SEAM_KERNEL["k"]


# The block's semismooth Newton relies on the criterion's one-sided (frozen-segment)
# peeq derivative ``q_p`` at a C0 knot; the knot-straddling test drives a return-map
# Newton on that public seam (value_grad only, which keeps the kernel cheap to compile).
_NX_CRITERIA = {}
_NX_QP_FIELDS = {}
_NX_QP_KERNELS = {}


def _nx_criterion(ti_type):
    key = str(ti_type)
    if key not in _NX_CRITERIA:
        _NX_CRITERIA[key] = NixonCriterion(_NX_PARAMS, ti_type)
    return _NX_CRITERIA[key]


def _nx_qp_kernel(ti_type):
    key = str(ti_type)
    if key not in _NX_QP_KERNELS:
        crit = _nx_criterion(ti_type)
        _NX_QP_FIELDS[key] = {
            "sigma": ti.Vector.field(6, ti_type, shape=()),
            "out": ti.field(ti_type, shape=2),
        }
        fields = _NX_QP_FIELDS[key]

        @ti.kernel
        def drive(peeq: ti_type):
            # value_grad exposes the semismooth one-sided q_p (no Hessian), so the
            # kernel stays cheap to compile while remaining the true Nixon path.
            q, _n, q_p = crit.value_grad(fields["sigma"][None], peeq, criterion_row(crit))
            fields["out"][0] = q
            fields["out"][1] = q_p

        _NX_QP_KERNELS[key] = drive
    return _NX_QP_KERNELS[key]


def _nx_q_qp(ti_type, sigma, peeq):
    """Return ``(q, q_p)`` from the real Nixon criterion at ``peeq`` (device)."""

    kernel = _nx_qp_kernel(ti_type)
    fields = _NX_QP_FIELDS[str(ti_type)]
    fields["sigma"][None] = np.asarray(sigma, dtype=float)
    kernel(float(peeq))
    out = fields["out"].to_numpy()
    return float(out[0]), float(out[1])


# The return-map residual g(peeq) = q(sigma, peeq) - (A + B*peeq) is built so its
# root sits ABOVE knot 0.1 while the Newton start sits BELOW it: the iterates must
# straddle the C0 coefficient knot to converge. sigma is fixed (radial-return
# style), isolating the semismooth peeq dependence.
_NX_SIGMA = np.array([300.0, 0.0, 0.0, 40.0, 0.0, 0.0])
_NX_PEEQ_START = 0.08
_NX_PEEQ_ROOT = 0.13


class TestSubstepTangentContract:
    """Frozen-partition substep tangent and the Nixon segment-selection seam."""

    def test_fd_tangent_across_eight_to_sixteen_retry_boundary(self):
        """FD of the composed update matches the frozen-partition tangent across the 8 -> 16 retry."""

        stress, out, tangent = _run_substep(_substep_block(), _ESCALATING_SIGMA, _ESCALATING_DEPS)
        # The state crossed the 8 -> 16 retry boundary: n_used == 16.
        assert out[2] == 1.0 and out[1] == 16.0
        assert substep_retry_status(out[1], _CUT_FACTOR) == 4

        # Central FD of the composed total update, with a step small enough that
        # every perturbed evaluation stays inside the same (16-substep) partition
        # cell — the exact regime in which the frozen-partition tangent applies.
        step = 2.0e-6
        finite_difference = np.empty((6, 6))
        for column in range(6):
            perturbation = np.zeros(6)
            perturbation[column] = step
            plus_stress, plus_out, _ = _run_substep(
                _substep_block(), _ESCALATING_SIGMA, _ESCALATING_DEPS + perturbation
            )
            minus_stress, minus_out, _ = _run_substep(
                _substep_block(), _ESCALATING_SIGMA, _ESCALATING_DEPS - perturbation
            )
            # Both stay on the same side of the retry boundary (frozen partition).
            assert plus_out[1] == 16.0 and minus_out[1] == 16.0
            finite_difference[:, column] = (plus_stress - minus_stress) / (2.0 * step)

        error = np.linalg.norm(tangent - finite_difference, ord=np.inf)
        assert np.all(np.isfinite(stress)) and np.all(np.isfinite(tangent))
        assert error < 5.0e-4

    def test_retry_boundary_status_crossing_observable(self):
        """``substep_retry_status`` reports boundary crossings (not proximity) from ``n_used``."""

        # Escalating state: crosses retry boundaries, non-zero status.
        _stress, escalate_out, _t = _run_substep(
            _substep_block(), _ESCALATING_SIGMA, _ESCALATING_DEPS
        )
        assert escalate_out[2] == 1.0 and escalate_out[1] == 16.0
        escalate_status = substep_retry_status(escalate_out[1], _CUT_FACTOR)
        assert escalate_status > 0
        assert escalate_status == 4  # 1 -> 2 -> 4 -> 8 -> 16

        # Quiet near-elastic state: converges immediately, zero status.
        _qstress, quiet_out, _qt = _run_substep(_substep_block(), _ESCALATING_SIGMA, _QUIET_DEPS)
        assert quiet_out[2] == 1.0 and quiet_out[1] == 1.0
        assert substep_retry_status(quiet_out[1], _CUT_FACTOR) == 0

        # The status is a pure classifier of the already-threaded n_used carrier.
        assert substep_retry_status(1, _CUT_FACTOR) == 0
        assert substep_retry_status(8, _CUT_FACTOR) == 3
        assert substep_retry_status(16, _CUT_FACTOR) == 4

    def test_nixon_public_segment_selection_seam_at_knot(self):
        """At a C0 knot the frozen segment selects the one-sided q_p; q and its normal stay continuous."""

        # Host-side selection accessor: exact knot freezes the LEFT segment;
        # any value just above it selects the RIGHT segment.
        assert _NX_64.segment_index(_KNOT) == _LEFT_SEGMENT
        assert _NX_64.segment_index(_KNOT + 1.0e-6) == _RIGHT_SEGMENT
        assert _NX_64.segment_index(0.0) == 0
        assert _NX_64.segment_index(_NX_KNOTS[-1] + 1.0) == len(_NX_KNOTS) - 1

        # Device seam: the frozen active_peeq controls which one-sided (right vs
        # left) derivative at the C0 knot is returned.
        _seam_fields()["sigma"][None] = np.array([300.0, 0.0, 0.0, 40.0, 0.0, 0.0])
        _seam_kernel()(_KNOT, _KNOT, _KNOT + 1.0e-6)
        q = _seam_fields()["q"].to_numpy()
        q_p = _seam_fields()["q_p"].to_numpy()
        normal = _seam_fields()["normal"][None].to_numpy()

        assert np.all(np.isfinite(q)) and np.all(np.isfinite(normal))
        # Default entry selects the same (left) segment as an explicit
        # active_peeq == peeq freeze at the knot; they agree to round-off (a 1-ULP
        # fast-math scheduling difference between two inlined calls is allowed).
        assert q[0] == pytest.approx(q[1], rel=1.0e-12)
        assert q_p[0] == pytest.approx(q_p[1], rel=1.0e-12)
        np.testing.assert_allclose(normal[0], normal[1], rtol=1.0e-12, atol=1.0e-12)
        # Equivalent stress and its stress-gradient are C0 (continuous) across the
        # knot: they depend only on the (continuous) coefficient values.
        assert q[1] == pytest.approx(q[2], rel=1.0e-9)
        np.testing.assert_allclose(normal[1], normal[2], rtol=1.0e-9, atol=1.0e-9)
        # The peeq-slope q_p is the one-sided (segment) derivative and MUST differ
        # left vs right.
        assert abs(q_p[1] - q_p[2]) > 1.0e-6 * max(abs(q_p[1]), abs(q_p[2]), 1.0)

    @pytest.mark.parametrize(
        ("ti_type", "rel_tol"),
        [(ti.f64, 1.0e-10), (ti.f32, 1.0e-5)],
        ids=["f64", "f32"],
    )
    def test_through_brick_newton_convergence_on_knot_straddling_peeq(self, ti_type, rel_tol):
        """Semismooth Newton on q_p crosses the knot and lands on the bisection root (f32, f64)."""

        # Return-map residual g(p) = q(sigma, p) - (A + B p), a decreasing line
        # (B >> |q_p|) whose root is engineered ABOVE the knot with the start BELOW.
        q_root, qp_root = _nx_q_qp(ti_type, _NX_SIGMA, _NX_PEEQ_ROOT)
        slope = abs(qp_root) + 1000.0  # strictly steeper than |q_p| -> g decreasing
        offset = q_root - slope * _NX_PEEQ_ROOT
        scale = max(1.0, abs(q_root))
        residual_tol = rel_tol * scale

        def residual_and_slope(p):
            q, q_p = _nx_q_qp(ti_type, _NX_SIGMA, p)
            return q - (offset + slope * p), q_p - slope

        assert _NX_PEEQ_START < _KNOT < _NX_PEEQ_ROOT
        g_start, _ = residual_and_slope(_NX_PEEQ_START)
        assert g_start > 0.0  # decreasing residual, root strictly to the right

        # Semismooth Newton using the one-sided (frozen-segment) q_p.
        p = _NX_PEEQ_START
        straddled = False
        iters = 0
        for _iters in range(1, 41):
            g_val, g_slope = residual_and_slope(p)
            if abs(g_val) <= residual_tol:
                break
            p_next = max(p - g_val / g_slope, 0.0)
            if (p - _KNOT) * (p_next - _KNOT) <= 0.0:
                straddled = True  # consecutive iterates land on opposite sides
            p = p_next

        g_final, _ = residual_and_slope(p)
        assert abs(g_final) <= residual_tol  # converged
        assert straddled  # the Newton iterates crossed the C0 knot
        assert p > _KNOT  # converged on the far (right) side of the knot
        assert iters < 40  # bounded, reasonable iteration count

        # Independent, derivative-free reference: bisection on the same residual.
        lo, hi = _NX_PEEQ_START, _NX_KNOTS[-1]
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            g_mid, _ = residual_and_slope(mid)
            if g_mid > 0.0:
                lo = mid
            else:
                hi = mid
        p_bisect = 0.5 * (lo + hi)
        assert p_bisect > _KNOT  # the true root really is past the knot
        assert p == pytest.approx(p_bisect, rel=max(rel_tol, 1.0e-6))


# --------------------------------------------------------------------------- #
# Real Nixon criterion + rate carrier through the block                       #
# --------------------------------------------------------------------------- #
_KNOT_PARAMS = NixonParams(
    (0.0, 0.02, 0.05, 0.10, 0.20, 0.40),
    (0.92, 0.97, 1.03, 1.08, 1.12, 1.15),
    (1.18, 1.14, 1.09, 1.04, 1.0, 0.96),
    (0.84, 0.89, 0.95, 1.01, 1.06, 1.10),
    (0.12, 0.10, 0.075, 0.045, 0.020, 0.0),
    1.0,
    1.17,
    0.91,
)
_KNOT_CARD = {"sigma0": 790.0, "eps0": 0.012, "n": 0.19, "m": 0.025, "edot0": 0.001}
_KNOT_DIRECTION = np.array([1.0, -0.35, -0.35, 0.12, -0.06, 0.09])


@pytest.fixture
def _uncached_cpu_runtime():
    """Run on a fresh uncached runtime; drop this module's cached fields/kernels afterwards."""
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, advanced_optimization=False)
    yield
    gc.collect()
    ti.reset()
    for cache in (
        _SUBSTEP_FIELDS,
        _SUBSTEP_KERNELS,
        _BLOCK_CACHE,
        _SEAM_FIELDS,
        _SEAM_KERNEL,
        _NX_CRITERIA,
        _NX_QP_FIELDS,
        _NX_QP_KERNELS,
    ):
        cache.clear()


@ti.kernel
def _knot_step(
    block: ti.template(),
    sigma_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
    deps_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
    p_in: ti.f64,
    dt_in: ti.f64,
    out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    sigma = ti.Vector.zero(block.float_ti, 6)
    deps = ti.Vector.zero(block.float_ti, 6)
    for i in ti.static(range(6)):
        sigma[i] = ti.cast(sigma_in[i], block.float_ti)
        deps[i] = ti.cast(deps_in[i], block.float_ti)
    stress, p, rate, q, _vm, dl, work, it, segments, ok, tangent, skips, probes = (
        block.update_with_tangent_and_knot_diagnostics(
            sigma,
            deps,
            ti.cast(p_in, block.float_ti),
            ti.cast(dt_in, block.float_ti),
            ti.cast(300.0, block.float_ti),
            ti.cast(1.0, block.float_ti),
            ti.cast(0.0, block.float_ti),
        )
    )
    for i in ti.static(range(6)):
        out[i] = stress[i]
    out[6], out[7], out[8], out[9], out[10] = p, dl, rate, work, it
    out[11], out[12], out[13], out[14], out[15] = segments, ok, skips, probes, q
    for i, j in ti.static(ti.ndrange(6, 6)):
        out[16 + 6 * i + j] = tangent[i, j]


def _knot_block(dtype):
    C = np.zeros((6, 6))
    C[:3, :3] = 70000.0 * 0.31 / (1.31 * 0.38)
    C[range(3), range(3)] += 70000.0 / 1.31
    C[3:, 3:] = np.eye(3) * 70000.0 / 1.31
    model = SimpleNamespace(
        elastic=SimpleNamespace(raw_voigt_matrix=lambda: C),
        plastic=NixonRateHardening(_KNOT_CARD, dtype),
    )
    return AssociativeAnisotropicPlasticityBlock(
        model, NixonCriterion(_KNOT_PARAMS, dtype), ti_type=dtype
    )


def _knot_run(block, sigma, deps, p, dt):
    result = np.zeros(52)
    _knot_step(block, np.asarray(sigma, dtype=float), np.asarray(deps, dtype=float), p, dt, result)
    assert result[12] == 1.0, result[:16]
    assert result[13] == 0.0, result[:16]
    assert np.isfinite(result).all()
    return result


@pytest.mark.usefixtures("_uncached_cpu_runtime")
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_real_nixon_interior_continuation_and_knot_tangent(dtype):
    """The Nixon block continues across interior knots and its knot tangent matches FD."""
    block = _knot_block(dtype)
    for start in (0.01, 0.019, 0.0199, 0.02, 0.035, 0.049, 0.0499, 0.0499999):
        out = _knot_run(block, np.zeros(6), 0.08 * _KNOT_DIRECTION, start, 1.0)
        assert out[6] > 0.05
        assert out[11] >= 2.0
    sigma, p = np.zeros(6), 0.01
    for _step in range(30):
        out = _knot_run(block, sigma, 0.01 * _KNOT_DIRECTION, p, 0.01)
        assert out[6] >= p
        sigma, p = out[:6], out[6]
        if p > 0.11:
            break
    assert p > 0.11
    base = _knot_run(block, np.zeros(6), 0.08 * _KNOT_DIRECTION, 0.049, 0.001)
    # Central differences balance f32 rounding/return-map noise against O(h^2)
    # truncation with a strain-scaled cube-root-epsilon step at three resolutions.
    h = 0.08 * float(np.cbrt(np.finfo(np.float32).eps)) if dtype == ti.f32 else 1e-8
    steps = (0.5 * h, h, 2.0 * h) if dtype == ti.f32 else (h,)
    direction = np.array([1.0, -0.4, -0.6, 0.2, -0.1, 0.15])
    for delta in steps:
        plus = _knot_run(
            block, np.zeros(6), 0.08 * _KNOT_DIRECTION + delta * direction, 0.049, 0.001
        )
        minus = _knot_run(
            block, np.zeros(6), 0.08 * _KNOT_DIRECTION - delta * direction, 0.049, 0.001
        )
        assert plus[11] == base[11] == minus[11]
        fd = (plus[:6] - minus[:6]) / (2.0 * delta)
        prediction = base[16:].reshape(6, 6) @ direction
        error = np.max(np.abs(fd - prediction)) / np.max(np.abs(fd))
        assert error < (5e-3 if dtype == ti.f32 else 1e-5)
