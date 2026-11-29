"""SI-scale anisotropic return-mapping and tangent integration checks."""

import itertools

import numpy as np
import pytest
import taichi as ti

from ticonstit.bricks.anisotropic_plasticity import (
    AssociativeAnisotropicPlasticityBlock,
)
from ticonstit.criteria import Hill48Criterion, J2Criterion

# SI reference material: E = 210 GPa, nu = 0.3, yield 250 MPa, hardening 1 GPa. The
# probe strain's trial equivalent stress (~400 MPa) is firmly plastic.
_E_SI = 210.0e9
_NU = 0.3
_SIGMA0_SI = 250.0e6
_H_SI = 1.0e9
_HILL_COEFFS = (0.7, 0.45, 0.6, 1.4, 1.2, 1.6)

# f64 uses the tight production defaults; f32 uses a dtype-appropriate floor
# well above single-precision epsilon so the SI residual can be met in single
# precision.
_F32_BLOCK_KWARGS = {"rel_tol": 1.0e-4, "abs_tol": 1.0e-6}


def _isotropic_raw_matrix(E, nu):
    """Isotropic elastic stiffness in raw tensorial Voigt order (Pa scale)."""

    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    C = np.zeros((6, 6), dtype=float)
    C[:3, :3] = lam
    C[range(3), range(3)] += 2.0 * mu
    C[3:, 3:] = np.eye(3) * 2.0 * mu
    return C


class _Elastic:
    def __init__(self, E, nu):
        self.C = _isotropic_raw_matrix(E, nu)

    def raw_voigt_matrix(self):
        return self.C.copy()


class _LinearHardening:
    def __init__(self, sigma0, modulus):
        self.sigma0 = float(sigma0)
        self.modulus = float(modulus)

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        R = yield_scale * (self.sigma0 + self.modulus * peeq)
        return R, 1.0, 1.0, yield_scale * self.modulus, 0.0, 0.0

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        return (
            yield_scale * (self.sigma0 + self.modulus * peeq),
            yield_scale * self.modulus,
        )

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return yield_scale * self.modulus

    @ti.func
    def get_dH(self, edot):
        return 0.0

    @ti.func
    def get_dQ(self, temperature):
        return 0.0


class _VoceHardening:
    """Saturating (Voce) isotropic hardening: R = sigma0 + Q(1 - exp(-b*peeq)).

    Nonlinear in ``peeq`` so a proportional-path global Newton exhibits a
    genuine multi-step quadratic tail (the yield normal stays radial, keeping
    raw Newton stable, while the scalar hardening supplies the curvature).
    """

    def __init__(self, sigma0, Q, b):
        self.sigma0 = float(sigma0)
        self.Q = float(Q)
        self.b = float(b)

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        R = yield_scale * (self.sigma0 + self.Q * (1.0 - ti.exp(-self.b * peeq)))
        dR = yield_scale * self.Q * self.b * ti.exp(-self.b * peeq)
        return R, 1.0, 1.0, dR, 0.0, 0.0

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        R = yield_scale * (self.sigma0 + self.Q * (1.0 - ti.exp(-self.b * peeq)))
        dR = yield_scale * self.Q * self.b * ti.exp(-self.b * peeq)
        return R, dR

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return yield_scale * self.Q * self.b * ti.exp(-self.b * peeq)

    @ti.func
    def get_dH(self, edot):
        return 0.0

    @ti.func
    def get_dQ(self, temperature):
        return 0.0


class _StressModel:
    def __init__(self, E, nu, sigma0, modulus):
        self.elastic = _Elastic(E, nu)
        self.plastic = _LinearHardening(sigma0, modulus)


class _VoceStressModel:
    def __init__(self, E, nu, sigma0, Q, b):
        self.elastic = _Elastic(E, nu)
        self.plastic = _VoceHardening(sigma0, Q, b)


def _make_block(criterion, dtype, scale=1.0, **kwargs):
    """Build an SI (optionally unit-rescaled) anisotropic plasticity block.

    ``scale`` multiplies every stress-dimensioned quantity (elastic moduli,
    yield, hardening); strains stay dimensionless. ``scale=1`` is Pa,
    ``1e-6`` MPa, ``1/sigma0`` a normalized system with unit initial yield.
    """

    stress_model = _StressModel(_E_SI * scale, _NU, _SIGMA0_SI * scale, _H_SI * scale)
    return AssociativeAnisotropicPlasticityBlock(stress_model, criterion, ti_type=dtype, **kwargs)


_FIELDS = {}
_KERNELS = {}


def _fields(dtype):
    key = str(dtype)
    if key not in _FIELDS:
        _FIELDS[key] = {
            "sigma": ti.Vector.field(6, dtype, shape=()),
            "deps": ti.Vector.field(6, dtype, shape=()),
            "stress": ti.Vector.field(6, dtype, shape=()),
            "tangent": ti.Matrix.field(6, 6, dtype, shape=()),
            "out": ti.field(dtype, shape=4),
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
                _edot,
                _q,
                _j2_vm,
                dlam,
                _work,
                iterations,
                _substeps,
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
            fields["out"][1] = dlam
            fields["out"][2] = 1.0 if converged else 0.0
            fields["out"][3] = iterations

        _KERNELS[key] = drive
    return _KERNELS[key]


def _run(block, sigma_n, deps, *, peeq=0.0, dt=1.0):
    fields = _fields(block.float_ti)
    fields["sigma"][None] = np.asarray(sigma_n)
    fields["deps"][None] = np.asarray(deps)
    _kernel(block)(peeq, dt)
    return (
        fields["stress"][None].to_numpy(),
        fields["out"].to_numpy(),
        fields["tangent"][None].to_numpy(),
    )


def _plastic_probe_strain():
    """A deviatoric-dominant strain increment that yields the SI material."""

    return np.array([2.0e-3, -1.0e-3, -1.0e-3, 5.0e-4, 0.0, 0.0])


def _von_mises(stress):
    mean = (stress[0] + stress[1] + stress[2]) / 3.0
    dev = np.array(
        [
            stress[0] - mean,
            stress[1] - mean,
            stress[2] - mean,
            stress[3],
            stress[4],
            stress[5],
        ]
    )
    norm2 = dev[0] ** 2 + dev[1] ** 2 + dev[2] ** 2
    norm2 += 2.0 * (dev[3] ** 2 + dev[4] ** 2 + dev[5] ** 2)
    return np.sqrt(1.5 * norm2)


class TestSiScaleReturnMapping:
    """dense7 row+column equilibration keeps the return map unit-scale invariant."""

    @pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
    def test_si_j2_return_solves_in_pa(self, dtype):
        """SI J2 (Pa) update and tangent converge in f32 and f64 onto the yield surface."""
        block_kwargs = {} if dtype is ti.f64 else _F32_BLOCK_KWARGS
        block = _make_block(J2Criterion(), dtype, **block_kwargs)
        sigma_n = np.zeros(6)
        deps = _plastic_probe_strain()

        # Confirm the elastic trial is genuinely plastic at SI scale.
        trial = block.C.to_numpy() @ deps
        assert _von_mises(trial) > _SIGMA0_SI

        stress, out, tangent = _run(block, sigma_n, deps)

        # update_with_tangent exercises both solve7 (the Newton corrector) and
        # solve7_multi6 (the algorithmic tangent); the equilibrated solve converges in Pa.
        assert out[2] == 1.0
        assert out[1] > 0.0  # dlam > 0 => plastic corrector actually ran
        assert np.all(np.isfinite(stress))
        assert np.all(np.isfinite(tangent))
        # The returned algorithmic tangent must not collapse to zero.
        assert np.linalg.norm(tangent, ord=np.inf) > 1.0e6
        # Converged stress lies on the yield surface: q == sigma0 + H*peeq.
        expected_flow = _SIGMA0_SI + _H_SI * out[0]
        assert _von_mises(stress) == pytest.approx(expected_flow, rel=3.0e-3)

    def test_convergence_path_identical_across_unit_scales(self):
        """Pa, MPa and normalized inputs follow the same iteration path and de-scaled result."""
        deps = _plastic_probe_strain()
        scales = {
            "Pa": 1.0,
            "MPa": 1.0e-6,
            "normalized": 1.0 / _SIGMA0_SI,
        }

        reference = None
        for name, scale in scales.items():
            block = _make_block(J2Criterion(), ti.f64, scale=scale)
            sigma_n = np.zeros(6)
            stress, out, tangent = _run(block, sigma_n, deps)

            converged = out[2]
            iterations = out[3]
            dlam = out[1]
            # De-scale to physical (Pa) units for cross-scale comparison.
            stress_pa = stress / scale
            tangent_pa = tangent / scale

            assert converged == 1.0
            if reference is None:
                reference = (iterations, dlam, stress_pa, tangent_pa)
            else:
                ref_iter, ref_dlam, ref_stress, ref_tangent = reference
                # Same convergence PATH: identical iteration count.
                assert iterations == ref_iter, f"{name}: iteration count drifted"
                # dlam is strain-like and must be exactly unit-invariant.
                assert dlam == pytest.approx(ref_dlam, rel=1.0e-9)
                np.testing.assert_allclose(stress_pa, ref_stress, rtol=1.0e-8)
                np.testing.assert_allclose(tangent_pa, ref_tangent, rtol=1.0e-8)

    @pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
    @pytest.mark.parametrize("criterion_name", ["j2", "hill48"])
    def test_si_j2_and_hill48_update_tangent_correctness(self, dtype, criterion_name):
        """SI J2/Hill48 tangent matches a history-fixed central FD in f32 and f64."""
        criterion = J2Criterion() if criterion_name == "j2" else Hill48Criterion(_HILL_COEFFS)
        block_kwargs = {} if dtype is ti.f64 else _F32_BLOCK_KWARGS
        block = _make_block(criterion, dtype, **block_kwargs)
        sigma_n = np.array([8.0e6, -3.0e6, 1.0e6, 2.0e6, -1.0e6, 4.0e6])
        deps = _plastic_probe_strain()

        stress, out, tangent = _run(block, sigma_n, deps)
        assert out[2] == 1.0 and out[1] > 0.0
        assert np.all(np.isfinite(stress)) and np.all(np.isfinite(tangent))

        # History-fixed central finite-difference consistent tangent.
        step = 2.0e-6 if dtype is ti.f64 else 5.0e-6
        finite_difference = np.empty((6, 6))
        for column in range(6):
            perturbation = np.zeros(6)
            perturbation[column] = step
            plus, plus_out, _ = _run(block, sigma_n, deps + perturbation)
            minus, minus_out, _ = _run(block, sigma_n, deps - perturbation)
            assert plus_out[2] == 1.0 and minus_out[2] == 1.0
            finite_difference[:, column] = (plus - minus) / (2.0 * step)

        error = np.linalg.norm(tangent - finite_difference, ord=np.inf)
        reference_norm = np.linalg.norm(finite_difference, ord=np.inf)
        relative = error / reference_norm
        tolerance = 5.0e-4 if dtype is ti.f64 else 5.0e-2
        assert relative < tolerance, f"tangent relative error {relative:.3e}"
        # The tangent must be a genuine elastoplastic operator, not the elastic
        # stiffness nor a zero matrix.
        assert np.linalg.norm(tangent - block.C.to_numpy(), ord=np.inf) > 1.0e6
        assert np.linalg.norm(tangent, ord=np.inf) > 1.0e6

    def test_single_element_global_newton_quadratic_convergence(self):
        """A material-point global Newton on the returned tangent converges quadratically."""
        # Pure-ticonstit single material-point equilibrium: find the strain
        # increment that reproduces a target stress, driving Newton with the
        # block's returned algorithmic tangent as the Jacobian d(sigma)/d(eps).
        # This is a standalone harness (NO tifem import — INV-DG-2). Saturating
        # (Voce) hardening supplies scalar curvature so the proportional-path
        # Newton shows a genuine multi-iteration quadratic tail.
        stress_model = _VoceStressModel(_E_SI, _NU, _SIGMA0_SI, 4.0e8, 40.0)
        block = AssociativeAnisotropicPlasticityBlock(stress_model, J2Criterion(), ti_type=ti.f64)
        sigma_n = np.zeros(6)

        deps_star = _plastic_probe_strain()
        target_stress, target_out, _ = _run(block, sigma_n, deps_star)
        assert target_out[2] == 1.0 and target_out[1] > 0.0

        # Start plastic, on the proportional loading line: the yield normal is
        # radial (keeping raw Newton stable) while the nonlinear hardening
        # curvature produces the multi-step quadratic reduction.
        deps = 0.8 * deps_star
        stress_scale = np.linalg.norm(target_stress, ord=np.inf)

        residual_norms = []
        for _iteration in range(8):
            stress, out, tangent = _run(block, sigma_n, deps)
            assert out[2] == 1.0, "material update failed mid global-Newton"
            residual = stress - target_stress
            residual_norms.append(np.linalg.norm(residual, ord=np.inf) / stress_scale)
            if residual_norms[-1] < 1.0e-12:
                break
            # Global Newton step with the RETURNED consistent tangent.
            deps = deps - np.linalg.solve(tangent, residual)

        # Must have actually converged tightly, and fast — a correct consistent
        # tangent drives Newton to machine precision in only a handful of steps.
        assert residual_norms[-1] < 1.0e-9, f"did not converge: {residual_norms}"
        assert len(residual_norms) <= 6, f"too slow (linear?): {residual_norms}"
        # Quadratic order: for every step taken from inside the convergence
        # basin (above the round-off floor), the next residual is bounded by a
        # constant times the previous residual squared. Linear convergence
        # (a wrong/elastic tangent) would violate this decisively.
        checked = [
            (previous, current)
            for previous, current in itertools.pairwise(residual_norms)
            if 3.0e-6 <= previous < 1.0e-1
        ]
        assert len(checked) >= 1, f"no basin step to assess order: {residual_norms}"
        for previous, current in checked:
            assert current <= 25.0 * previous**2 + 1.0e-10, (
                f"non-quadratic reduction in {residual_norms}"
            )
