"""Crystal plasticity: FCC slip geometry, resolved shear, slip solve, hardening and cyclic response.

The (111)[01-1] system under [001] loading resolves tau = sigma0/sqrt(6); "(111)[011]"
is not a valid slip system ([011].[111] = 2).
"""

import numpy as np
import pytest
from constitutive_harness import (
    MaterialPointDriver,
    check_tangent,
    uniaxial_cyclic,
)

from ticonstit.bricks.crystal_plasticity import (
    FCC_SLIP_SYSTEMS,
    CrystalParams,
    CrystalPlasticityBrick,
    SlipSystem,
    _isotropic_stiffness_voigt,
    _schmid_voigt,
    _unit,
    resolved_shear,
)

_INV_SQRT6 = 1.0 / np.sqrt(6.0)  # 0.40824829… — the primary FCC Schmid factor


def _uniaxial_voigt(axis: int, sigma0: float) -> np.ndarray:
    """Uniaxial Voigt stress σ = σ₀ (ê_axis ⊗ ê_axis), axis ∈ {0,1,2} = x,y,z."""
    v = np.zeros(6, dtype=np.float64)
    v[axis] = sigma0  # slots 0,1,2 are the normal components xx, yy, zz
    return v


def _voigt_to_full_reference(v) -> np.ndarray:
    """Independent Voigt→matrix oracle (canonical order, tensorial shear)."""
    v = np.asarray(v, dtype=np.float64)
    return np.array(
        [
            [v[0], v[3], v[4]],
            [v[3], v[1], v[5]],
            [v[4], v[5], v[2]],
        ],
        dtype=np.float64,
    )


class TestSchmidFactor:
    """resolved shear reproduces the 0.408 FCC Schmid factor."""

    def test_primary_system_001_loading_is_inv_sqrt6(self):
        """(111)[01̄1] under uniaxial [001] loading resolves τ = +σ₀/√6."""
        sigma0 = 137.0
        primary = FCC_SLIP_SYSTEMS[0]  # (111)[01̄1]
        # Sanity: this really is the (111)[01̄1] system.
        np.testing.assert_allclose(primary.n, np.array([1, 1, 1]) / np.sqrt(3), atol=1e-10)
        np.testing.assert_allclose(primary.m, np.array([0, -1, 1]) / np.sqrt(2), atol=1e-10)

        tau = resolved_shear(_uniaxial_voigt(2, sigma0), primary)  # axis 2 = z = [001]
        assert tau == pytest.approx(_INV_SQRT6 * sigma0, rel=1e-10)
        # |Schmid factor| ≈ 0.408.
        assert abs(tau) / sigma0 == pytest.approx(0.4082482905, abs=1e-3)


class TestFccFamily:
    """the FCC {111}⟨110⟩ family is well-formed."""

    def test_all_vectors_are_unit(self):
        for i, s in enumerate(FCC_SLIP_SYSTEMS):
            assert np.linalg.norm(s.m) == pytest.approx(1.0, rel=1e-10), f"m[{i}] not unit"
            assert np.linalg.norm(s.n) == pytest.approx(1.0, rel=1e-10), f"n[{i}] not unit"

    def test_direction_orthogonal_to_normal(self):
        for i, s in enumerate(FCC_SLIP_SYSTEMS):
            assert float(np.dot(s.m, s.n)) == pytest.approx(0.0, abs=1e-10), f"m·n != 0 at {i}"

    def test_family_spans_four_planes_and_three_directions_each(self):
        """4 distinct {111} planes, each carrying 3 distinct ⟨110⟩ directions."""

        # Group by plane normal (rounded to kill fp noise); ± normals are the same
        # physical plane, so canonicalize sign by the first nonzero component.
        def canon(v):
            v = np.round(np.asarray(v), 6)
            for c in v:
                if c != 0:
                    if c < 0:
                        v = -v
                    break
            return tuple(v)

        planes: dict = {}
        for s in FCC_SLIP_SYSTEMS:
            planes.setdefault(canon(s.n), set()).add(canon(s.m))
        assert len(planes) == 4, "expected 4 distinct {111} planes"
        for pnorm, dirs in planes.items():
            assert len(dirs) == 3, f"plane {pnorm} should carry 3 ⟨110⟩ directions"
        # 12 globally-distinct (plane, direction) systems.
        systems = {(canon(s.n), canon(s.m)) for s in FCC_SLIP_SYSTEMS}
        assert len(systems) == 12


class TestResolvedShear:
    """Behavior of the τ_s = σ:(m⊗n) contraction, incl. degenerate/shear cases."""

    def test_pure_shear_double_contraction(self):
        """σ_xy alone resolves onto (m_x n_y + m_y n_x)·σ_xy — tensorial shear."""
        tau0 = 42.0
        sig = np.array([0.0, 0.0, 0.0, tau0, 0.0, 0.0])  # only σ_xy
        # m and n both along (x̂+ŷ)/√2 exercise BOTH off-diagonal Voigt slots.
        d = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
        sys = SlipSystem(m=d.copy(), n=d.copy(), g0=1.0)
        # (m⊗n)_xy = (m⊗n)_yx = 1/2 → τ = σ_xy·(1/2) + σ_yx·(1/2) = σ_xy.
        assert resolved_shear(sig, sys) == pytest.approx(tau0, rel=1e-10)

    def test_matches_independent_full_tensor_oracle(self):
        """resolved_shear == m·σ·n built from an independent Voigt oracle."""
        sig = np.array([10.0, 20.0, 30.0, 5.0, 7.0, 9.0])
        full = _voigt_to_full_reference(sig)
        for s in FCC_SLIP_SYSTEMS:
            expected = float(s.m @ full @ s.n)
            assert resolved_shear(sig, s) == pytest.approx(expected, rel=1e-10)


class TestSlipSystem:
    """The SlipSystem data structure itself."""

    def test_schmid_is_outer_product_shape_3x3(self):
        s = FCC_SLIP_SYSTEMS[0]
        schmid = s.schmid
        assert schmid.shape == (3, 3)
        np.testing.assert_allclose(schmid, np.outer(s.m, s.n), atol=1e-10)

    def test_unit_raises_on_zero_vector(self):
        """Fail-loud on a (near-)zero slip vector — never a silent NaN.

        The brick builds/rotates slip systems from user input, so ``_unit`` must not
        divide by a vanishing norm (silent-NaN hazard). Without the guard this
        would return NaN instead of raising.
        """
        for zero in (np.zeros(3), [0.0, 0.0, 0.0], np.array([1e-13, 0.0, 0.0])):
            with pytest.raises(ValueError, match="zero slip vector"):
                _unit(zero)


# Steel-like isotropic elasticity (MPa).
_E = 200.0e3
_NU = 0.3
_MU = _E / (2.0 * (1.0 + _NU))


def _single_shear_system(g0: float = 100.0) -> list[SlipSystem]:
    """One system m=x̂, n=ŷ → symmetric Schmid resolves τ = σ_xy; P:ℂ:P = μ."""
    return [SlipSystem(m=np.array([1.0, 0.0, 0.0]), n=np.array([0.0, 1.0, 0.0]), g0=g0)]


def _shear_increment(tau_target: float) -> np.ndarray:
    """Tensorial Δε_xy giving τ_tr = 2μ·Δε_xy = tau_target (single-shear system)."""
    deps = np.zeros(6, dtype=np.float64)
    deps[3] = tau_target / (2.0 * _MU)
    return deps


def _single_shear_brick(n_exp: float = 10.0, g0: float = 100.0):
    params = CrystalParams(E=_E, nu=_NU, gdot0=1.0e-3, n=n_exp, H_mat=np.array([[1.0]]))
    return CrystalPlasticityBrick(_single_shear_system(g0), params)


def _scalar_norton_root(tau_tr, A, g0, h_self, dt, gdot0, n):
    """Independent bisection root of the *scalar* single-slip residual.

        F(Δγ) = Δγ − Δt·γ̇₀·(|τ_tr − A·Δγ| / (g0 + h·|Δγ|))ⁿ·sign(τ_tr − A·Δγ)

    A completely separate oracle (bisection, not the brick's Newton) for the
    1-D Norton/Perzyna power-law return the single-slip case must reduce to.
    """

    def F(dg):
        g = g0 + h_self * abs(dg)
        tau = tau_tr - A * dg
        return dg - dt * gdot0 * (abs(tau) / g) ** n * np.sign(tau)

    lo, hi = 0.0, max(1.0, tau_tr / A)  # F(0) < 0, F(hi) > 0 for tau_tr > 0
    while F(hi) < 0.0:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if F(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


class TestCrystalBrickConvergence:
    """single-slip Δγ converges in ≤10 Newton steps for moderate overstress."""

    @pytest.mark.parametrize("n_exp", [10.0, 20.0])
    def test_single_slip_converges_within_ten_iters(self, n_exp):
        brick = _single_shear_brick(n_exp)
        state = brick.initial_state()
        _sigma, ns = brick.integrate(state, _shear_increment(120.0), dt=1.0)
        assert ns["newton_converged"] is True
        assert ns["newton_res_norm"] < 1.0e-10
        assert ns["newton_iters"] <= 10

    def test_stiff_high_overstress_converges_within_budget(self):
        """Large n *and* high overstress (ratio 1.6) is genuinely stiff — it needs
        more than the moderate-overstress ≤10, but the elastic-coupling term
        ``+D_s·A_ss`` (which keeps J positive-definite) plus Armijo backtracking
        still land it inside the 30-iter budget. A wrong-sign coupling term would
        diverge and never set converged=True here."""
        brick = _single_shear_brick(n_exp=20.0)
        state = brick.initial_state()
        _sigma, ns = brick.integrate(state, _shear_increment(160.0), dt=1.0)
        assert ns["newton_converged"] is True
        assert ns["newton_res_norm"] < 1.0e-10
        assert ns["newton_iters"] <= brick.newton_max_iter


class TestSingleSlipDegeneration:
    """The 12-DOF solve must reduce to the known scalar Norton return for one system."""

    def test_matches_independent_scalar_bisection(self):
        """1-system brick Δγ == an independent bisection root of the scalar residual."""
        brick = _single_shear_brick(n_exp=10.0)
        state = brick.initial_state()
        deps = _shear_increment(130.0)
        _sigma, dgamma, _g, _C, _info = brick._solve(state, deps, 1.0)

        tau_tr = brick.Pw @ (brick.C @ deps)  # τ_tr for the single system
        A = float(brick.A[0, 0])  # = μ
        root = _scalar_norton_root(
            float(tau_tr[0]), A, g0=100.0, h_self=1.0, dt=1.0, gdot0=1.0e-3, n=10.0
        )
        assert dgamma[0] == pytest.approx(root, rel=1e-8, abs=1e-14)

    def test_fcc12_with_eleven_deactivated_equals_single_system(self):
        """FCC-12 with 11 systems deactivated (g0=1e12) → active Δγ matches a
        standalone 1-system brick with the same active geometry."""
        active = FCC_SLIP_SYSTEMS[0]
        # Standalone single-system brick built from the active FCC system.
        single = CrystalPlasticityBrick(
            [SlipSystem(m=active.m.copy(), n=active.n.copy(), g0=100.0)],
            CrystalParams(E=_E, nu=_NU, gdot0=1e-3, n=10.0, H_mat=np.array([[1.0]])),
        )
        # FCC-12 with only system 0 active.
        systems = [
            SlipSystem(m=s.m.copy(), n=s.n.copy(), g0=(100.0 if i == 0 else 1e12))
            for i, s in enumerate(FCC_SLIP_SYSTEMS)
        ]
        full = CrystalPlasticityBrick(systems, CrystalParams(E=_E, nu=_NU, gdot0=1e-3, n=10.0))

        deps = np.zeros(6)
        deps[2] = 1.5e-3  # uniaxial ε_zz — resolves onto the primary system
        dg_single = single._solve(single.initial_state(), deps, 1.0)[1][0]
        dg_full = full._solve(full.initial_state(), deps, 1.0)[1][0]
        assert dg_full == pytest.approx(dg_single, rel=1e-7, abs=1e-14)


class TestCrystalConsistentTangent:
    """consistent_tangent passes the harness FD check at rtol=1e-5."""

    def test_single_slip_tangent_matches_fd(self):
        brick = _single_shear_brick(10.0)
        state = brick.initial_state()
        res = check_tangent(brick, state, _shear_increment(120.0), rtol=1e-5)
        assert res["passed"], f"max_rel_err={res['max_rel_err']:.3e} at {res['component']}"

    def test_fcc_active_tangent_matches_fd(self):
        """Full FCC-12 under [001] uniaxial load: 8 systems share |Schmid|=1/√6 and
        activate together, so this exercises the fully *coupled* J⁻¹ condensation
        (not a decoupled single row). Realistic CRSS g0=100 MPa keeps the return
        moderately over-yielded and well-conditioned so central FD agrees at
        rtol=1e-5."""
        systems = [SlipSystem(m=s.m.copy(), n=s.n.copy(), g0=100.0) for s in FCC_SLIP_SYSTEMS]
        brick = CrystalPlasticityBrick(systems, CrystalParams(E=_E, nu=_NU, gdot0=1e-3, n=10.0))
        state = brick.initial_state()
        deps = np.zeros(6)
        deps[2] = 8.0e-4  # uniaxial ε_zz → ~8 active systems, moderate slip
        _s, dg, _g, _C, _info = brick._solve(state, deps, 1.0)
        assert np.sum(np.abs(dg) > 1e-9) >= 6  # genuinely multi-active
        res = check_tangent(brick, state, deps, rtol=1e-5)
        assert res["passed"], f"max_rel_err={res['max_rel_err']:.3e} at {res['component']}"

    def test_elastic_step_tangent_is_elastic_C(self):
        """A negligible-flow step: Δγ≈0, σ=ℂ:Δε, and the tangent collapses to ℂ."""
        brick = _single_shear_brick(n_exp=10.0)
        state = brick.initial_state()
        tiny = np.zeros(6)
        tiny[3] = 1.0e-8 / (2.0 * _MU)  # τ_tr ~ 1e-8 MPa ≪ g0 → no flow
        sigma, ns = brick.integrate(state, tiny, dt=1.0)
        np.testing.assert_allclose(sigma, brick.C @ tiny, rtol=1e-12, atol=1e-14)
        assert ns["gamma_acc"][0] == pytest.approx(0.0, abs=1e-30)
        Cep = brick.consistent_tangent(state, tiny, dt=1.0)
        np.testing.assert_allclose(Cep, brick.C, rtol=1e-9, atol=1e-6)


class TestCrystalDegenerateInputs:
    """Failure-route coverage: zero strain, all-inactive, sign symmetry."""

    def test_zero_strain_is_elastic_early_out(self):
        brick = _single_shear_brick()
        state = brick.initial_state()
        sigma, ns = brick.integrate(state, np.zeros(6), dt=1.0)
        assert ns["newton_iters"] == 0
        assert ns["newton_converged"] is True
        np.testing.assert_allclose(sigma, np.zeros(6), atol=1e-14)
        np.testing.assert_allclose(ns["g"], state["g"], atol=1e-14)

    def test_all_systems_deactivated_is_elastic(self):
        """Every system deactivated (huge g0) → Δγ≈0, σ=ℂ:Δε, tangent≈ℂ."""
        systems = [SlipSystem(m=s.m.copy(), n=s.n.copy(), g0=1e12) for s in FCC_SLIP_SYSTEMS]
        brick = CrystalPlasticityBrick(systems, CrystalParams(E=_E, nu=_NU, gdot0=1e-3, n=10.0))
        state = brick.initial_state()
        deps = np.zeros(6)
        deps[2] = 1.0e-3
        sigma, ns = brick.integrate(state, deps, dt=1.0)
        np.testing.assert_allclose(sigma, brick.C @ deps, rtol=1e-10, atol=1e-8)
        assert np.max(np.abs(ns["gamma_acc"])) < 1e-9

    def test_sign_symmetry_no_backstress(self):
        """x_s ≡ 0: reversing the load negates Δγ and gives the identical g rise
        (no Bauschinger asymmetry — the disabled-backstress contract)."""
        brick = _single_shear_brick(n_exp=10.0)
        state = brick.initial_state()
        _s_p, dg_p, g_p, _c, _i = brick._solve(state, _shear_increment(130.0), 1.0)
        _s_m, dg_m, g_m, _c2, _i2 = brick._solve(state, _shear_increment(-130.0), 1.0)
        assert dg_p[0] == pytest.approx(-dg_m[0], rel=1e-10)
        assert g_p[0] == pytest.approx(g_m[0], rel=1e-12)


class TestCrystalRotation:
    """Orientation rotation R @ m / R @ n at construction."""

    def test_identity_rotation_is_noop(self):
        params = CrystalParams(E=_E, nu=_NU, gdot0=1e-3, n=10.0)
        a = CrystalPlasticityBrick(FCC_SLIP_SYSTEMS, params)
        b = CrystalPlasticityBrick(FCC_SLIP_SYSTEMS, params, R=np.eye(3))
        np.testing.assert_allclose(a.P, b.P, atol=1e-14)
        np.testing.assert_allclose(a.A, b.A, atol=1e-9)

    def test_rotation_rotates_slip_geometry(self):
        """A 90° rotation about z maps m=x̂→ŷ, n=ŷ→−x̂ on the single-shear system."""
        Rz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        brick = CrystalPlasticityBrick(
            _single_shear_system(),
            CrystalParams(E=_E, nu=_NU, gdot0=1e-3, n=10.0, H_mat=np.array([[1.0]])),
            R=Rz,
        )
        s = brick.slip_systems[0]
        np.testing.assert_allclose(s.m, np.array([0.0, 1.0, 0.0]), atol=1e-14)
        np.testing.assert_allclose(s.n, np.array([-1.0, 0.0, 0.0]), atol=1e-14)
        # Schmid stays symmetric ½(m⊗n+n⊗m); τ still resolves pure σ_xy.
        np.testing.assert_allclose(brick.P[0], _schmid_voigt(s.m, s.n), atol=1e-14)


class TestCrystalParamsValidation:
    """Construction-time guards (fail-loud on bad shapes / material constants)."""

    def test_default_H_requires_twelve_systems(self):
        with pytest.raises(ValueError, match="does not match nsys"):
            CrystalPlasticityBrick(
                _single_shear_system(),  # nsys=1, no H_mat → default is 12×12
                CrystalParams(E=_E, nu=_NU, gdot0=1e-3, n=10.0),
            )

    def test_wrong_H_shape_raises(self):
        with pytest.raises(ValueError, match="H_mat must be"):
            CrystalPlasticityBrick(
                _single_shear_system(),
                CrystalParams(E=_E, nu=_NU, gdot0=1e-3, n=10.0, H_mat=np.eye(3)),
            )

    def test_bad_rotation_shape_raises(self):
        with pytest.raises(ValueError, match="rotation matrix"):
            CrystalPlasticityBrick(
                FCC_SLIP_SYSTEMS,
                CrystalParams(E=_E, nu=_NU, gdot0=1e-3, n=10.0),
                R=np.eye(4),
            )

    def test_bad_poisson_ratio_raises(self):
        with pytest.raises(ValueError, match="Poisson"):
            _isotropic_stiffness_voigt(_E, 0.5)

    @pytest.mark.parametrize("bad_n", [0.5, float("nan")])
    def test_rate_exponent_below_one_raises(self, bad_n):
        """n < 1 (or NaN) is rejected at construction: it makes the Jacobian's
        D_s = Δt·γ̇₀·n·|τ|^(n-1)/gⁿ diverge (0^negative = inf) at zero resolved
        shear. Physically n ≥ 1 (usually n ≫ 1)."""
        with pytest.raises(ValueError, match="n must be >= 1"):
            CrystalParams(E=_E, nu=_NU, gdot0=1e-3, n=bad_n)


class TestCrystalFailLoud:
    """Robustness: non-converged returns raise, and the τ=0 route is warning-free."""

    def test_nonconverged_solve_raises_naming_residual_and_iterations(self):
        """A starved Newton fails loud instead of returning sigma_tr - B*dgamma."""
        brick = _single_shear_brick(n_exp=20.0)
        brick.newton_max_iter = 2  # this step needs ~13 iterations
        with pytest.raises(RuntimeError, match="did not converge") as exc:
            brick.integrate(brick.initial_state(), _shear_increment(200.0), dt=1.0)
        msg = str(exc.value)
        assert "residual norm" in msg
        assert "after 2 iteration" in msg

    def test_consistent_tangent_also_fails_loud(self):
        """Fail-loud lives in _solve, so consistent_tangent (used by check_tangent's
        analytical path) inherits it — a non-converged tangent is never returned."""
        brick = _single_shear_brick(n_exp=20.0)
        brick.newton_max_iter = 1
        with pytest.raises(RuntimeError, match="did not converge"):
            brick.consistent_tangent(brick.initial_state(), _shear_increment(200.0), 1.0)

    def test_zero_resolved_shear_latent_system_no_warning_or_inf(self):
        """The τ_s = 0 latent route (a co-planar system that carries no resolved
        shear, A_{s,active}=0) must not raise an fp warning/inf in D_s.

        To isolate the D_s ``|τ|<floor`` short-circuit (not merely the n≥1 guard),
        n is forced to 0.5 *after* construction (a bypassed-guard scenario): with a
        naïve ``|τ|^{n-1}`` this would be 0^(−0.5)=inf and trip the errstate; the
        base-masking short-circuit keeps it finite and warning-free."""
        s_active = SlipSystem(m=np.array([1.0, 0, 0]), n=np.array([0, 1.0, 0]), g0=100.0)
        # System 1: m=ẑ, n=ŷ → resolves σ_yz; under a pure σ_xy load τ_1 ≡ 0 and
        # A_{1,0} = P_1:ℂ:P_0 = 0, so τ_1 stays exactly 0 through the solve.
        s_latent = SlipSystem(m=np.array([0, 0, 1.0]), n=np.array([0, 1.0, 0]), g0=100.0)
        H = np.array([[1.0, 1.0], [1.0, 1.0]])
        brick = CrystalPlasticityBrick(
            [s_active, s_latent],
            CrystalParams(E=_E, nu=_NU, gdot0=1e-3, n=10.0, H_mat=H),
        )
        brick.params.n = 0.5  # bypass the n≥1 guard → exercise the D_s short-circuit
        state = brick.initial_state()
        # Any divide/invalid/overflow fp event in the D_s computation raises here.
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            sigma, dgamma, g_new, C_alg, _info = brick._solve(state, _shear_increment(140.0), 1.0)
        assert np.all(np.isfinite(sigma))
        assert np.all(np.isfinite(C_alg))
        assert np.all(np.isfinite(g_new))
        # The latent system carried no shear → no slip (n=0.5 doesn't change that).
        assert abs(dgamma[1]) < 1e-9


# Cyclic and orientation response through the material-point driver.


def _single_active_fcc_brick(
    active: int = 0, g_active: float = 100.0, g_off: float = 1.0e12, n_exp: float = 10.0
) -> CrystalPlasticityBrick:
    """FCC-12 brick with a single active system (11 deactivated by a huge CRSS).

    Single-slip fixture: setting 11 of 12
    ``g0`` to ``1e12`` MPa freezes those systems (``|τ|/g ≪ 1`` → no flow), so a
    load that resolves onto ``active`` drives exactly one slip system.
    """
    systems = [
        SlipSystem(m=s.m.copy(), n=s.n.copy(), g0=(g_active if i == active else g_off))
        for i, s in enumerate(FCC_SLIP_SYSTEMS)
    ]
    return CrystalPlasticityBrick(systems, CrystalParams(E=_E, nu=_NU, gdot0=1.0e-3, n=n_exp))


def _fcc_brick(
    g0: float = 100.0, R: np.ndarray | None = None, n_exp: float = 10.0
) -> CrystalPlasticityBrick:
    """Fully-active FCC-12 brick (default 12×12 all-ones interaction matrix)."""
    systems = [SlipSystem(m=s.m.copy(), n=s.n.copy(), g0=g0) for s in FCC_SLIP_SYSTEMS]
    return CrystalPlasticityBrick(systems, CrystalParams(E=_E, nu=_NU, gdot0=1.0e-3, n=n_exp), R=R)


def _rotation_load_axis_111() -> np.ndarray:
    r"""Rotation placing the crystallographic ⟨111⟩ axis along the lab-x load axis.

    The brick rotates each system ``m ← R m``, ``n ← R n``, so the crystal
    experiences the stress ``Rᵀ σ_lab R`` — i.e. a lab-x uniaxial load is felt
    by the crystal along ``d = Rᵀ x̂`` = the first *row* of ``R``. Choosing the
    first row = ``[1,1,1]/√3`` makes the crystal loaded along ⟨111⟩ (max Schmid
    factor ``0.272``); ``R = I`` (config A) loads along the ⟨100⟩ cube axis (max
    Schmid factor ``1/√6 ≈ 0.408``, the [001]/[100]-equivalent by cubic
    symmetry). Rows 2–3 are an arbitrary right-handed orthonormal completion
    (the ⟨111⟩ max Schmid factor is independent of the in-plane rotation).
    """
    return np.array(
        [
            [1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)],
            [1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0), 0.0],
            [1.0 / np.sqrt(6.0), 1.0 / np.sqrt(6.0), -2.0 / np.sqrt(6.0)],
        ],
        dtype=np.float64,
    )


def _max_schmid_factor(R: np.ndarray | None) -> float:
    """Max |Schmid factor| over the FCC family for a unit lab-x uniaxial stress."""
    sigma = np.zeros(6, dtype=np.float64)
    sigma[0] = 1.0  # σ_xx = 1 (deviator direction of uniaxial-x loading)
    systems = [
        SlipSystem(
            m=(R @ s.m if R is not None else s.m),
            n=(R @ s.n if R is not None else s.n),
            g0=1.0,
        )
        for s in FCC_SLIP_SYSTEMS
    ]
    return max(abs(resolved_shear(sigma, s)) for s in systems)


def _isochoric_uniaxial_path(eps_total: float, nsteps: int) -> np.ndarray:
    """Traceless uniaxial-strain increment path in ε_11 (ε_22 = ε_33 = −ε_11/2).

    ``tr(Δε) = 0`` so the elastic response carries **no** hydrostatic stress;
    ``σ_11`` is then purely deviatoric and reflects the orientation-dependent
    Schmid/flow response directly. A *confined* uniaxial strain (ε_22=ε_33=0)
    would add a large, orientation-independent hydrostatic stress (~K·ε_11) that
    dilutes the ~60% deviatoric orientation contrast down to a couple of percent
    in the raw σ_11 — burying the orientation signal.
    """
    path = np.zeros((nsteps, 6), dtype=np.float64)
    inc = eps_total / nsteps
    path[:, 0] = inc
    path[:, 1] = -0.5 * inc
    path[:, 2] = -0.5 * inc
    return path


def _polygon_area(x: np.ndarray, y: np.ndarray) -> float:
    """Shoelace area of the closed polygon (x_i, y_i) — the enclosed hysteresis area."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def _dev_11(sigma_history: np.ndarray) -> np.ndarray:
    """Deviatoric σ_11 component history: s_11 = σ_11 − tr(σ)/3."""
    tr = sigma_history[:, 0] + sigma_history[:, 1] + sigma_history[:, 2]
    return sigma_history[:, 0] - tr / 3.0


class TestCrystalPlasticityCyclicAndOrientation:
    """Crystal-plasticity cyclic and orientation response."""

    def test_single_slip_response(self):
        """Single active slip system: Δγ converges and its CRSS g_s rises above g_s0.

        Fixture: FCC-12 with 11 systems deactivated (g0 = 1e12). A monotonic
        uniaxial ε_zz path resolves onto the one active system; g_active must rise
        strictly and monotonically while the frozen systems carry no slip.
        """
        brick = _single_active_fcc_brick(active=0, g_active=100.0)
        nsteps = 10
        path = np.zeros((nsteps, 6), dtype=np.float64)
        path[:, 2] = 2.0e-3  # monotonic uniaxial ε_zz → drives the primary system
        out = MaterialPointDriver(brick, dt=1.0).run(path)  # raises if any step fails

        g_active = out.iv_history["g"][:, 0]
        gamma_acc = out.iv_history["gamma_acc"]
        # g_s > g_s0 after 10 steps, reached monotonically while slipping.
        assert g_active[0] > 100.0
        assert g_active[-1] > 100.0 + 1.0e-4
        assert np.all(np.diff(g_active) > 0.0)
        # Exactly one system flows; the 11 deactivated systems stay dormant.
        assert gamma_acc[-1, 0] > 0.0
        assert np.max(gamma_acc[-1, 1:]) < 1.0e-9
        # Δγ converges (fail-loud brick would already have raised) — assert the flag.
        _sig, ns = brick.integrate(brick.initial_state(), path[0], dt=1.0)
        assert ns["newton_converged"] is True
        assert ns["newton_res_norm"] < 1.0e-10

    def test_latent_hardening_transfer(self):
        """Primary-system slip latently hardens an unloaded secondary system.

        Two systems sharing an all-ones interaction matrix: system 0 is loaded in
        shear, system 1 carries no resolved shear (τ_1 ≡ 0, A_{1,0} = 0). Its CRSS
        must still rise above its initial g0 — purely via the off-diagonal H — even
        though it accumulates no slip of its own.
        """
        s_active = SlipSystem(m=np.array([1.0, 0, 0]), n=np.array([0, 1.0, 0]), g0=100.0)
        s_latent = SlipSystem(m=np.array([0, 0, 1.0]), n=np.array([0, 1.0, 0]), g0=100.0)
        brick = CrystalPlasticityBrick(
            [s_active, s_latent],
            CrystalParams(E=_E, nu=_NU, gdot0=1.0e-3, n=10.0, H_mat=np.ones((2, 2))),
        )
        nsteps = 10
        per_step = (150.0 / (2.0 * _MU)) / nsteps * 6.0  # shear ramp well into flow
        path = np.zeros((nsteps, 6), dtype=np.float64)
        path[:, 3] = per_step
        out = MaterialPointDriver(brick, dt=1.0).run(path)

        g_secondary = out.iv_history["g"][:, 1]
        gamma_acc = out.iv_history["gamma_acc"]
        g_secondary_before = 100.0
        # g_secondary_after > g_secondary_before (latent hardening transferred).
        assert g_secondary[-1] > g_secondary_before
        assert np.all(np.diff(g_secondary) >= -1.0e-14)  # non-decreasing
        # The rise is *latent* (transferred), not self: the secondary never slips.
        assert gamma_acc[-1, 1] < 1.0e-9
        assert gamma_acc[-1, 0] > 0.0
        # Latent identity: g_2 = g0 + Σ_r h_{2r}|Δγ_r| = 100 + Σ accumulated slip.
        # Exact f64 identity: g = g0 + H@|dgamma| and gamma_acc are the same running sum.
        assert g_secondary[-1] == pytest.approx(
            g_secondary_before + gamma_acc[-1, 0] + gamma_acc[-1, 1], rel=1e-10
        )

    def test_orientation_dependence_001_vs_111(self):
        """Same strain path, ⟨100⟩ vs ⟨111⟩ orientation → σ_11 differs by > 10%.

        The two orientations have genuinely different max Schmid factors (1/√6 ≈
        0.408 for the cube axis vs 0.272 for ⟨111⟩), so the softer ⟨100⟩ crystal
        flows earlier and carries a lower axial stress than the ⟨111⟩ crystal at
        the same strain. Measured on a traceless (isochoric) uniaxial-strain path
        so σ_11 is purely deviatoric (see :func:`_isochoric_uniaxial_path`).
        """
        R_111 = _rotation_load_axis_111()
        schmid_100 = _max_schmid_factor(None)
        schmid_111 = _max_schmid_factor(R_111)
        # Document the *why*: the two orientations' max Schmid factors differ.
        assert schmid_100 == pytest.approx(1.0 / np.sqrt(6.0), abs=1e-3)  # 0.4082
        assert schmid_111 == pytest.approx(0.2722, abs=1e-3)
        assert schmid_100 > schmid_111

        path = _isochoric_uniaxial_path(eps_total=0.02, nsteps=40)
        out_100 = MaterialPointDriver(_fcc_brick(R=None), dt=1.0).run(path)
        out_111 = MaterialPointDriver(_fcc_brick(R=R_111), dt=1.0).run(path)
        s11_100 = float(out_100.sigma_history[-1, 0])
        s11_111 = float(out_111.sigma_history[-1, 0])

        rel_diff = abs(s11_111 - s11_100) / abs(s11_100)
        assert rel_diff > 0.10  # ≈ 0.61 in practice
        # Lower Schmid factor → stiffer flow → higher axial stress for ⟨111⟩.
        assert abs(s11_111) > abs(s11_100)

    def test_cyclic_hysteresis_and_closure(self):
        """Cyclic σ_11–ε_11 loop: nonzero enclosed area (dissipation) + closes < 5%.

        Runs ``uniaxial_cyclic(0.02, n_cycles=2, steps_per_half=30)`` through the
        FCC-12 brick. The rate-dependent viscoplastic slip makes the loading and
        unloading branches differ, enclosing a nonzero dissipative area even
        without a backstress (isotropic hardening only — see the closure note).
        Loop closure is the cycle-over-cycle stress gap at matched strain,
        normalised by the plastically-active (deviatoric) stress swing.
        """
        sph = 30
        path = uniaxial_cyclic(amplitude=0.02, n_cycles=2, steps_per_half=sph)
        out = MaterialPointDriver(_fcc_brick(R=None), dt=1.0).run(path)

        eps11 = np.cumsum(path[:, 0])
        sig11 = out.sigma_history[:, 0]
        dev11 = _dev_11(out.sigma_history)

        # Last full cycle: first bottom (end of half 1) → second bottom (end of half 3).
        i0, i1 = 2 * sph - 1, 4 * sph  # inclusive .. exclusive
        eps_c, sig_c, dev_c = eps11[i0:i1], sig11[i0:i1], dev11[i0:i1]

        # nonzero enclosed area = plastic/viscous dissipation (elastic → 0 area).
        area = _polygon_area(eps_c, sig_c)
        assert area > 1.0

        # loop closure error < 5%. The gap cancels the (elastic, matched-strain)
        # hydrostatic stress; it is normalised by the deviatoric stress swing — the
        # confined uniaxial-strain path's hydrostatic range is reversible and would
        # otherwise render this metric non-discriminating.
        gap = abs(sig11[4 * sph - 1] - sig11[2 * sph - 1])
        dev_range = float(dev_c.max() - dev_c.min())
        closure_error = gap / dev_range
        assert closure_error < 0.05
