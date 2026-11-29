"""Bounded substepping of the anisotropic return: rescue, composed tangent and revert."""

import numpy as np
import pytest
import taichi as ti

from ticonstit.bricks import (
    anisotropic_substepped,
    anisotropic_substepped_with_tangent,
)
from ticonstit.bricks.anisotropic_plasticity import (
    AssociativeAnisotropicPlasticityBlock,
)
from ticonstit.bricks.substepping import SubstepPolicy
from ticonstit.criteria import J2Criterion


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
        # The product stays one so the established rescue window is unchanged,
        # while either omitted factor corrupts the composed history derivative.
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


class _ProbeCriterion:
    @ti.func
    def value(self, stress, peeq, params):
        return stress[0]

    @ti.func
    def value_grad_hess(self, stress, peeq, params):
        zero = stress[0] - stress[0]
        normal = stress - stress
        hessian = normal.outer_product(normal)
        return stress[0], normal, hessian, zero, normal


@ti.data_oriented
class _DtProbeBlock:
    """Minimal substepped-entry probe whose successful state depends on split dt."""

    float_ti = ti.f64

    def __init__(self):
        self.criterion = _ProbeCriterion()
        self.hardening = _LinearHardening()
        self.C = ti.Matrix(np.eye(6).tolist(), ti.f64)

    @ti.func
    def elastic_operator(self):
        return self.C

    @ti.func
    def j2_diagnostic(self, stress):
        return stress[0]

    @ti.func
    def _update_result(
        self,
        stress_n,
        delta_eps,
        peeq_n,
        dt,
        temperature,
        yield_scale,
        params,
        max_iter_override=-1,
        tol_override=-1.0,
    ):
        # Probe convergence is magnitude-based; the forwarded per-call
        # convergence overrides are accepted (seam contract) but not exercised.
        magnitude = ti.abs(delta_eps[0])
        for i in ti.static(range(1, 6)):
            magnitude = ti.max(magnitude, ti.abs(delta_eps[i]))
        converged = magnitude <= 0.75
        stress = stress_n
        peeq = peeq_n
        dlam = ti.cast(0.0, self.float_ti)
        iterations = ti.cast(1, ti.i32)
        if converged:
            stress += dt * delta_eps
            peeq += dt
            dlam = dt
        zero_vector = stress_n - stress_n
        zero_matrix = zero_vector.outer_product(zero_vector)
        return (
            stress,
            peeq,
            ti.cast(1.0, self.float_ti) if converged else dlam,
            stress[0],
            stress[0],
            dlam,
            dlam,
            iterations,
            ti.cast(1, ti.i32),
            converged,
            True,
            zero_matrix,
            zero_vector,
            zero_vector,
            dlam,
        )

    # The brick recomputes factors through this seam, so the double
    # must supply them here too (same deliberately singular A, b, c, d).
    @ti.func
    def _converged_factors(
        self,
        stress_n,
        delta_eps,
        stress,
        dlam,
        peeq_n,
        dt,
        temperature,
        yield_scale,
        criterion_params,
        active_peeq=-1.0,
    ):
        zero_vector = stress_n - stress_n
        zero_matrix = zero_vector.outer_product(zero_vector)
        return zero_matrix, zero_vector, zero_vector, dlam


_FIELDS = {}
_KERNELS = {}
_PLAIN_KERNELS = {}


def _fields(dtype):
    key = str(dtype)
    if key not in _FIELDS:
        _FIELDS[key] = {
            "sigma": ti.Vector.field(6, dtype, shape=()),
            "deps": ti.Vector.field(6, dtype, shape=()),
            "stress": ti.Vector.field(6, dtype, shape=()),
            "tangent": ti.Matrix.field(6, 6, dtype, shape=()),
            "out": ti.field(dtype, shape=9),
        }
    return _FIELDS[key]


def _kernel(block):
    key = id(block)
    if key not in _KERNELS:
        fields = _fields(block.float_ti)

        @ti.kernel
        def drive(peeq_n: block.float_ti, dt: block.float_ti):
            (
                stress,
                peeq,
                edot,
                eqv_stress,
                _j2_vm,
                dlam,
                work,
                iterations,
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
            fields["out"][1] = edot
            fields["out"][2] = eqv_stress
            fields["out"][3] = dlam
            fields["out"][4] = work
            fields["out"][5] = iterations
            fields["out"][6] = substeps
            fields["out"][7] = 1.0 if converged else 0.0
            fields["out"][8] = stress[3] + 3.0 * stress[4] + 7.0 * stress[5]

        _KERNELS[key] = drive
    return _KERNELS[key]


def _run(block, sigma_n, deps, *, peeq=0.03, dt=1.0):
    fields = _fields(block.float_ti)
    fields["sigma"][None] = np.asarray(sigma_n, dtype=float)
    fields["deps"][None] = np.asarray(deps, dtype=float)
    _kernel(block)(peeq, dt)
    return (
        fields["stress"][None].to_numpy(),
        fields["out"].to_numpy(),
        fields["tangent"][None].to_numpy(),
    )


def _plain_kernel(block):
    key = id(block)
    if key not in _PLAIN_KERNELS:
        fields = _fields(block.float_ti)

        @ti.kernel
        def drive(peeq_n: block.float_ti, dt: block.float_ti):
            (
                stress,
                peeq,
                edot,
                eqv_stress,
                _j2_vm,
                dlam,
                work,
                iterations,
                substeps,
                converged,
            ) = block.update(
                fields["sigma"][None],
                fields["deps"][None],
                peeq_n,
                dt,
                300.0,
                1.0,
                0.0,
            )
            fields["stress"][None] = stress
            fields["out"][0] = peeq
            fields["out"][1] = edot
            fields["out"][2] = eqv_stress
            fields["out"][3] = dlam
            fields["out"][4] = work
            fields["out"][5] = iterations
            fields["out"][6] = substeps
            fields["out"][7] = 1.0 if converged else 0.0

        _PLAIN_KERNELS[key] = drive
    return _PLAIN_KERNELS[key]


def _run_plain(block, sigma_n, deps, *, peeq=0.03, dt=1.0):
    fields = _fields(block.float_ti)
    fields["sigma"][None] = np.asarray(sigma_n, dtype=float)
    fields["deps"][None] = np.asarray(deps, dtype=float)
    _plain_kernel(block)(peeq, dt)
    return fields["stress"][None].to_numpy(), fields["out"].to_numpy()


@pytest.mark.parametrize(
    "policy",
    [
        SubstepPolicy(max_substeps=True, cut_factor=2),
        SubstepPolicy(max_substeps=2.5, cut_factor=2),
        SubstepPolicy(max_substeps=2, cut_factor=float("nan")),
        SubstepPolicy(max_substeps=2, cut_factor=float("inf")),
        SubstepPolicy(max_substeps=(1 << 20) + 1, cut_factor=2),
    ],
)
def test_anisotropic_policy_rejects_noninteger_and_nonfinite_controls(policy):
    """Bool, fractional, NaN, infinite and overflowing retry controls are rejected on the host."""

    with pytest.raises(ValueError):
        AssociativeAnisotropicPlasticityBlock(_StressModel(), J2Criterion(), substep_policy=policy)


def test_failed_whole_increment_is_rescued_by_sequential_substeps():
    """A whole increment that fails is rescued by 16 substeps equal to a manual sequence."""

    kwargs = {"max_iter": 1, "rel_tol": 1.0e-6, "abs_tol": 1.0e-10}
    stress_model = _StressModel(_QuadraticHardening())
    substepped = AssociativeAnisotropicPlasticityBlock(
        stress_model,
        J2Criterion(),
        substep_policy=SubstepPolicy(max_substeps=32, cut_factor=2),
        **kwargs,
    )
    direct = AssociativeAnisotropicPlasticityBlock(stress_model, J2Criterion(), **kwargs)
    sigma_n = np.array([8.0, -3.0, 1.0, 2.0, -1.0, 4.0])
    deps = np.array([0.42, -0.16, -0.08, 0.13, -0.09, 0.11])

    whole_stress, whole_out = _run_plain(direct, sigma_n, deps)
    stress, out = _run_plain(substepped, sigma_n, deps)
    manual_stress = sigma_n.copy()
    manual_peeq = 0.03
    manual_out = None
    manual_dlam = 0.0
    manual_work = 0.0
    manual_iterations = 0.0
    for _ in range(16):
        manual_stress, manual_out = _run_plain(
            direct, manual_stress, deps / 16.0, peeq=manual_peeq, dt=1.0 / 16.0
        )
        assert manual_out[7] == 1.0
        manual_peeq = manual_out[0]
        manual_dlam += manual_out[3]
        manual_work += manual_out[4]
        manual_iterations += manual_out[5]

    assert whole_out[7] == 0.0
    assert out[7] == 1.0 and out[6] == 16.0
    np.testing.assert_allclose(stress, manual_stress, rtol=2.0e-12, atol=2.0e-12)
    assert out[0] == pytest.approx(manual_peeq, rel=2.0e-12)
    assert out[3] == pytest.approx(manual_dlam, rel=2.0e-12)
    assert out[1] == pytest.approx(manual_dlam, rel=2.0e-12)
    assert out[4] == pytest.approx(manual_work, rel=2.0e-12)
    assert out[5] == manual_iterations
    np.testing.assert_array_equal(whole_stress, sigma_n)


def test_substepped_tangent_differentiates_the_composed_total_update():
    """The substepped tangent is the FD derivative of the composed update, not the last substep's."""

    kwargs = {"max_iter": 1, "rel_tol": 1.0e-6, "abs_tol": 1.0e-10}
    stress_model = _StressModel(_QuadraticHardening())
    block = AssociativeAnisotropicPlasticityBlock(
        stress_model,
        J2Criterion(),
        substep_policy=SubstepPolicy(max_substeps=32, cut_factor=2),
        **kwargs,
    )
    direct = AssociativeAnisotropicPlasticityBlock(stress_model, J2Criterion(), **kwargs)
    sigma_n = np.array([8.0, -3.0, 1.0, 2.0, -1.0, 4.0])
    deps = np.array([0.42, -0.16, -0.08, 0.13, -0.09, 0.11])
    stress, out, tangent = _run(block, sigma_n, deps)
    assert out[7] == 1.0 and out[6] == 16.0

    step = 2.0e-6
    finite_difference = np.empty((6, 6))
    for column in range(6):
        perturbation = np.zeros(6)
        perturbation[column] = step
        plus_stress, plus_out, _ = _run(block, sigma_n, deps + perturbation)
        minus_stress, minus_out, _ = _run(block, sigma_n, deps - perturbation)
        assert plus_out[7] == 1.0 and plus_out[6] == 16.0
        assert minus_out[7] == 1.0 and minus_out[6] == 16.0
        finite_difference[:, column] = (plus_stress - minus_stress) / (2.0 * step)

    before_last_stress = sigma_n.copy()
    before_last_peeq = 0.03
    for _ in range(15):
        before_last_stress, before_last_out = _run_plain(
            direct,
            before_last_stress,
            deps / 16.0,
            peeq=before_last_peeq,
            dt=1.0 / 16.0,
        )
        assert before_last_out[7] == 1.0
        before_last_peeq = before_last_out[0]
    _last_stress, last_out, last_local_tangent = _run(
        direct,
        before_last_stress,
        deps / 16.0,
        peeq=before_last_peeq,
        dt=1.0 / 16.0,
    )
    assert last_out[7] == 1.0

    error = np.linalg.norm(tangent - finite_difference, ord=np.inf)
    last_local_margin = np.linalg.norm(last_local_tangent - finite_difference, ord=np.inf)
    assert np.all(np.isfinite(stress)) and np.all(np.isfinite(tangent))
    assert error < 5.0e-4
    assert last_local_margin > 1.0


def test_substep_exhaustion_reverts_complete_state_and_reports_finest_attempt():
    """Exhaustion reverts stress and peeq exactly and reports the finest attempted count."""

    block = AssociativeAnisotropicPlasticityBlock(
        _StressModel(_QuadraticHardening()),
        J2Criterion(),
        max_iter=1,
        rel_tol=1.0e-6,
        abs_tol=1.0e-10,
        substep_policy=SubstepPolicy(max_substeps=8, cut_factor=2),
    )
    sigma_n = np.array([8.0, -3.0, 1.0, 2.0, -1.0, 4.0])
    deps = np.array([0.42, -0.16, -0.08, 0.13, -0.09, 0.11])
    stress, out = _run_plain(block, sigma_n, deps)

    np.testing.assert_array_equal(stress, sigma_n)
    assert out[0] == 0.03
    np.testing.assert_array_equal(out[[1, 3, 4, 5, 7]], np.zeros(5))
    assert out[6] == 8.0


def test_composed_tangent_failure_retries_then_reverts_the_whole_attempt():
    """A singular composed-tangent solve at every subdivision reverts the whole attempt."""

    block = _DtProbeBlock()
    stress_in = ti.Vector.field(6, ti.f64, shape=())
    deps = ti.Vector.field(6, ti.f64, shape=())
    plain_stress = ti.Vector.field(6, ti.f64, shape=())
    tangent_stress = ti.Vector.field(6, ti.f64, shape=())
    tangent = ti.Matrix.field(6, 6, ti.f64, shape=())
    scalars = ti.field(ti.f64, shape=8)

    @ti.kernel
    def drive():
        plain = anisotropic_substepped(
            block,
            (stress_in[None], 0.2, 300.0, 1.0),
            deps[None],
            1.0,
            0.0,
            4,
            2,
        )
        with_tangent = anisotropic_substepped_with_tangent(
            block,
            (stress_in[None], 0.2, 300.0, 1.0),
            deps[None],
            1.0,
            0.0,
            4,
            2,
        )
        plain_stress[None] = plain[0]
        tangent_stress[None] = with_tangent[0]
        tangent[None] = with_tangent[10]
        scalars[0] = 1.0 if plain[9] else 0.0
        scalars[1] = plain[8]
        scalars[2] = with_tangent[1]
        scalars[3] = with_tangent[5]
        scalars[4] = with_tangent[6]
        scalars[5] = with_tangent[7]
        scalars[6] = with_tangent[8]
        scalars[7] = 1.0 if with_tangent[9] else 0.0

    sigma_n = np.array([1.0, -0.5, 0.25, 0.1, -0.2, 0.3])
    stress_in[None] = sigma_n
    deps[None] = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    drive()

    assert scalars[0] == 1.0 and scalars[1] == 1.0
    assert not np.array_equal(plain_stress[None].to_numpy(), sigma_n)
    np.testing.assert_array_equal(tangent_stress[None].to_numpy(), sigma_n)
    np.testing.assert_array_equal(tangent[None].to_numpy(), np.zeros((6, 6)))
    np.testing.assert_array_equal(scalars.to_numpy()[2:], np.array([0.2, 0.0, 0.0, 0.0, 4.0, 0.0]))


def test_substepped_entry_splits_dt_and_self_defends_raw_retry_controls():
    """Substeps split dt with the strain, and malformed raw controls are clamped.

    see lesson L103
    """

    block = _DtProbeBlock()
    stress_in = ti.Vector.field(6, ti.f64, shape=())
    deps = ti.Vector.field(6, ti.f64, shape=())
    stress_out = ti.Vector.field(6, ti.f64, shape=())
    scalars = ti.field(ti.f64, shape=4)

    @ti.kernel
    def drive(max_substeps: ti.i32, cut_factor: ti.i32):
        result = anisotropic_substepped(
            block,
            (stress_in[None], 0.0, 300.0, 1.0),
            deps[None],
            1.0,
            0.0,
            max_substeps,
            cut_factor,
        )
        stress_out[None] = result[0]
        scalars[0] = result[1]
        scalars[1] = result[8]
        scalars[2] = 1.0 if result[9] else 0.0
        scalars[3] = result[5]

    stress_in[None] = np.zeros(6)
    deps[None] = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    drive(2, 0)
    success_stress = stress_out[None].to_numpy()
    success_scalars = scalars.to_numpy()
    np.testing.assert_array_equal(success_stress, np.array([0.5, 0, 0, 0, 0, 0]))
    np.testing.assert_array_equal(success_scalars, np.array([1.0, 2.0, 1.0, 1.0]))

    drive(0, 2)
    np.testing.assert_array_equal(stress_out[None].to_numpy(), np.zeros(6))
    np.testing.assert_array_equal(scalars.to_numpy(), np.array([0.0, 1.0, 0.0, 0.0]))
