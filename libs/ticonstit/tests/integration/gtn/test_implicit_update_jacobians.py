"""``implicit_update_jacobians`` is the derivative of the implicit GTN stress update.

Both Jacobians of the returned stress (with respect to the carried stress and to the strain
increment) are compared with central differences of ``Stress_Update`` at fixed start-of-step
state, over tension and compression, plastic, elastic and frozen (coalesced) points,
porosities from dilute to the coalescence band, a rate-dependent matrix, stress nucleation
with the threshold set by the start-of-step stress, by the carried maximum, or cutting the
increment, a phase-field degradation with each deviatoric spall closure, and a parameter
palette. With the local return converged to 1e-13 the best step of the sweep reaches the
round-off plateau of a central difference.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_uni_material_point import (
    IV,
    LinearHardening,
    RateLinearHardening,
    StressModelStub,
)

_E, _NU = 200.0e9, 0.3
_MU = _E / (2.0 * (1.0 + _NU))
_BULK = _E / (3.0 * (1.0 - 2.0 * _NU))
_SIG_Y0, _HARD = 400.0e6, 1.0e9  # [Pa]
_Q1, _Q2, _FC, _FF = 1.5, 1.0, 0.15, 0.25
_F_N, _S_N, _EPS_N = 0.04, 0.1, 0.3
# Stress-nucleation Gaussian in sigma_bar + p [Pa]; wide enough to act at every plastic state.
_SIG_N, _S_N_STRESS, _F_N_STRESS = 8.0e8, 3.0e8, 0.04
_T, _DT = 300.0, 2.0e-3  # [K], [s]
_STRESS_SCALE = 1.0e8  # [Pa] size of a unit stress perturbation
_STRAIN_SCALE = 1.0e-3  # [-] size of a unit strain-increment perturbation
_STEPS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
_SMOOTH_WIDTH = 4.0e8  # [Pa] mean-stress width of the smooth closure
_CHI_FAR = 1.0e30  # [Pa] a carried maximum no step reaches

# name: (triaxiality of the carried stress, its von Mises norm / sigma_bar, porosity,
#        matrix strain, strain-increment size, volumetric part of the increment)
# f = 0.14 crosses the f* kink at fc during the step or stays just below it, 0.17 and 0.22
# are in the accelerated band (f* = 0.253 and 0.512 of the 0.6 freeze), 0.24 is frozen.
_STATES = {
    "tension_dilute": (1.0, 0.7, 0.005, 0.0, 4e-3, 1.0e-3),
    "tension_nucleating": (1.0, 0.6, 0.02, 0.28, 4e-3, 1.0e-3),
    "tension_high_triax": (2.5, 0.3, 0.05, 0.1, 3e-3, 2.0e-3),
    "shear_dominated": (0.1, 0.8, 0.05, 0.05, 4e-3, 0.0),
    "compression": (-1.0, 0.6, 0.05, 0.1, 4e-3, -1.0e-3),
    "below_fc": (1.0, 0.5, 0.14, 0.2, 3e-3, 5.0e-4),
    "above_fc": (1.0, 0.4, 0.17, 0.2, 3e-3, 1.0e-3),
    "near_failure": (1.0, 0.1, 0.22, 0.3, 2e-3, 5.0e-4),
    "elastic_tension": (1.0, 0.2, 0.05, 0.1, 2e-6, 1.0e-6),
    "elastic_compression": (-1.0, 0.2, 0.05, 0.1, 2e-6, -1.0e-6),
    "frozen": (1.0, 0.05, 0.24, 0.3, 2e-3, 5.0e-4),
}
_NAMES = list(_STATES)
_N = len(_NAMES)
_PLASTIC = np.array(["elastic" not in name and name != "frozen" for name in _NAMES])
_FROZEN = np.array([name == "frozen" for name in _NAMES])

# name: (rate-dependent matrix, stress nucleation, (ASB, spall) models, closure, palette)
_CASES = {
    "rate_independent": (False, False, (False, False), "none", False),
    "rate_dependent": (True, False, (False, False), "none", False),
    "stress_nucleation": (False, True, (False, False), "none", False),
    "stress_nucleation_rate": (True, True, (False, False), "none", False),
    "palette": (True, True, (False, False), "none", True),
    "pf_asb": (False, False, (True, False), "none", False),
    "pf_spall_amor_tension": (False, False, (False, True), "mean_stress_unilateral", False),
    "pf_both_smooth_closure": (True, True, (True, True), "smooth_gtn_test_closure", False),
}


@ti.func
def _smooth_closure(ws, wt, h):
    """``ws (wt + (1 - wt) (1 - tanh(h / width)) / 2)``: the spall factor fades in with tension."""
    return ws * (wt + (1.0 - wt) * 0.5 * (1.0 - ti.tanh(h / _SMOOTH_WIDTH)))


@ti.func
def _smooth_closure_slope(ws, wt, h):
    t = ti.tanh(h / _SMOOTH_WIDTH)
    return -ws * (1.0 - wt) * 0.5 * (1.0 - t * t) / _SMOOTH_WIDTH


@ti.func
def _unregistered_closure(ws, wt, h):
    return ws * (wt + (1.0 - wt) * 0.5 * (1.0 - ti.tanh(h / _SMOOTH_WIDTH)))


@ti.data_oriented
class _Degradation:
    """Phase-field stand-in: a drive mode and ``degradation(d) = (1 - d)^2``."""

    def __init__(self, drive_mode):
        self.drive_mode = drive_mode

    @ti.func
    def degradation(self, d):
        return (1.0 - d) * (1.0 - d)


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    from ticonstit.bricks.damage_coupling import (
        DEVIATORIC_SPALL_CLOSURE_SLOPES,
        DEVIATORIC_SPALL_CLOSURES,
        register_deviatoric_spall_closure,
    )

    ti.init(default_fp=ti.f64, arch=ti.cpu)
    register_deviatoric_spall_closure(
        "smooth_gtn_test_closure", _smooth_closure, _smooth_closure_slope
    )
    yield
    DEVIATORIC_SPALL_CLOSURES.pop("smooth_gtn_test_closure", None)
    DEVIATORIC_SPALL_CLOSURE_SLOPES.pop(_smooth_closure, None)
    gc.collect()
    ti.reset()


def _model(
    rate=False,
    stress_nucleation=False,
    pf=(False, False),
    closure="none",
    palette=False,
    *,
    flag="Implicit",
    tol_res=1e-13,
    **hooks,
):
    from ticonstit.GTN_Uni import GTNParamPalette, constitutive_model
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    elastic = ElasticIsotropic({"E": _E, "nu": _NU, "rho": 7800.0}, ti_type=ti.f64)
    law = RateLinearHardening(_SIG_Y0, _HARD, m=0.1) if rate else LinearHardening(_SIG_Y0, _HARD)
    pf_models = [_Degradation("dev")] * pf[0] + [_Degradation("vol+")] * pf[1]
    stress_kwargs = (
        {"sig_N": _SIG_N, "f_N_stress": _F_N_STRESS, "s_N_stress": _S_N_STRESS}
        if stress_nucleation
        else {}
    )
    group = {"q1": _Q1, "q2": _Q2, "fc": _FC, "ff": _FF}
    group.update(f_N=_F_N, s_N=_S_N, eps_N=_EPS_N, **stress_kwargs)
    # A second group that differs in every parameter the return reads; no state uses it.
    other = dict(group, q1=1.25, q2=0.9, fc=0.1, f_N=0.02)
    model = constitutive_model(
        StressModelStub(elastic, law, pf_models or None),
        GTN_Update_Flag=flag,
        do_rate=int(rate),
        ti_type=ti.f64,
        q1=_Q1,
        q2=_Q2,
        fc=_FC,
        ff=_FF,
        f_N=_F_N,
        s_N=_S_N,
        eps_N=_EPS_N,
        param_palette=GTNParamPalette([other, group], group_ids=[1, 0]) if palette else None,
        deviatoric_spall_closure=closure,
        **stress_kwargs,
        **hooks,
    )
    # Read by the input builder at kernel compile time.
    model._tol_res_default = tol_res
    model._tol_inc_default = 1e-16
    return model


@ti.data_oriented
class _Harness:
    """Batch evaluation of the implicit update and its Jacobians for ``n`` states."""

    def __init__(self, model, n, palette=False):
        self.n = n
        self.model = model
        self.palette = palette
        self.rate = ti.Vector.field(6, ti.f64, shape=n)
        self.stress_n = ti.Vector.field(6, ti.f64, shape=n)
        self.scalars = ti.field(ti.f64, shape=(n, 5))  # f, peeq, chi_n, d_s, d_t
        self.stress = ti.Vector.field(6, ti.f64, shape=n)
        self.result = ti.field(ti.f64, shape=(n, 5))  # dEp, dEq, f, p, converged
        self.jac_stress = ti.Matrix.field(6, 6, ti.f64, shape=n)
        self.jac_strain = ti.Matrix.field(6, 6, ti.f64, shape=n)

    def load(self, stress_n, increment, scalars):
        self.stress_n.from_numpy(np.ascontiguousarray(stress_n))
        self.rate.from_numpy(np.ascontiguousarray(increment / _DT))
        self.scalars.from_numpy(np.ascontiguousarray(scalars))

    @ti.func
    def _input(self, i):
        inp = self.model._make_input_pf(
            self.rate[i],
            self.stress_n[i],
            self.scalars[i, 1],
            self.scalars[i, 0],
            _T,
            _DT,
            self.scalars[i, 3],
            self.scalars[i, 4],
        )
        inp.chi_n = self.scalars[i, 2]
        inp.max_iter = 100
        inp.line_iter_max = 30
        return inp

    @ti.func
    def _store(self, i, out: ti.template()):
        self.stress[i] = out.stress
        self.result[i, 0] = out.dEp
        self.result[i, 1] = out.dEq
        self.result[i, 2] = out.f
        self.result[i, 3] = out.p
        self.result[i, 4] = ti.cast(out.converged, ti.f64)

    @ti.kernel
    def _jacobians(self):
        for i in range(self.n):
            inp = self._input(i)
            if ti.static(self.palette):
                # Element 0 reads palette group 1, the tested parameters.
                out, d_stress, d_strain = self.model.implicit_update_jacobians_elem(inp, 0)
                self._store(i, out)
                self.jac_stress[i] = d_stress
                self.jac_strain[i] = d_strain
            else:
                out, d_stress, d_strain = self.model.implicit_update_jacobians(inp)
                self._store(i, out)
                self.jac_stress[i] = d_stress
                self.jac_strain[i] = d_strain

    @ti.kernel
    def _update(self):
        for i in range(self.n):
            inp = self._input(i)
            if ti.static(self.palette):
                self._store(i, self.model.Stress_Update_elem(inp, 0))
            else:
                self._store(i, self.model.Stress_Update(inp))

    def jacobians(self, *state):
        self.load(*state)
        self._jacobians()
        return (
            self.stress.to_numpy(),
            self.result.to_numpy(),
            self.jac_stress.to_numpy(),
            self.jac_strain.to_numpy(),
        )

    def update(self, *state):
        self.load(*state)
        self._update()
        return self.stress.to_numpy(), self.result.to_numpy()


def _states(chi="unset", damage=(0.0, 0.0)):
    """Carried stress, strain increment and scalars ``(f, peeq, chi_n, d_s, d_t)`` of the states.

    ``chi`` places the carried running maximum of ``sigma_bar + p``: ``"unset"`` (the
    start-of-step stress sets the threshold), ``"carried"`` (2e7 Pa above the start-of-step
    value: the carried maximum is the threshold and the step passes it) or ``"far"`` (never
    reached, the increment is cut).
    """
    from ticonstit.GTN_Uni import CHI_UNSET

    rng = np.random.default_rng(23)
    stress = np.zeros((_N, 6))
    increment = np.zeros((_N, 6))
    scalars = np.zeros((_N, 5))
    for i, name in enumerate(_NAMES):
        triax, level, f, peeq, size, volumetric = _STATES[name]
        sigbar = _SIG_Y0 + _HARD * peeq
        deviator = rng.standard_normal(6)
        deviator[:3] -= deviator[:3].mean()
        norm = np.sqrt(1.5 * (deviator @ deviator + deviator[3:] @ deviator[3:]))
        deviator *= level * sigbar / norm
        stress[i] = deviator + triax * level * sigbar * IV
        # Load along the carried deviator, with a random part so the flow direction turns.
        direction = deviator / np.linalg.norm(deviator) + 0.4 * rng.standard_normal(6)
        direction[:3] -= direction[:3].mean()
        increment[i] = size * direction / np.linalg.norm(direction) + volumetric * IV
        chi_n = CHI_UNSET
        if chi == "carried":
            chi_n = sigbar + triax * level * sigbar + 2.0e7
        elif chi == "far":
            chi_n = _CHI_FAR
        scalars[i] = (f, peeq, chi_n, *damage)
    return stress, increment, scalars


def _fd_jacobians(harness, stress_n, increment, scalars, h):
    """Central-difference Jacobians in the carried stress and the strain increment."""
    fd_stress = np.zeros((_N, 6, 6))
    fd_strain = np.zeros((_N, 6, 6))
    for k in range(6):
        step = np.zeros(6)
        step[k] = 1.0
        plus = harness.update(stress_n + h * _STRESS_SCALE * step, increment, scalars)[0]
        minus = harness.update(stress_n - h * _STRESS_SCALE * step, increment, scalars)[0]
        fd_stress[:, :, k] = (plus - minus) / (2.0 * h * _STRESS_SCALE)
        plus = harness.update(stress_n, increment + h * _STRAIN_SCALE * step, scalars)[0]
        minus = harness.update(stress_n, increment - h * _STRAIN_SCALE * step, scalars)[0]
        fd_strain[:, :, k] = (plus - minus) / (2.0 * h * _STRAIN_SCALE)
    return fd_stress, fd_strain


def _errors(harness, stress_n, increment, scalars):
    """Relative Frobenius errors of both Jacobians per step size, shape (steps, 2, states)."""
    _s, _r, jac_stress, jac_strain = harness.jacobians(stress_n, increment, scalars)
    errors = []
    for h in _STEPS:
        fd_stress, fd_strain = _fd_jacobians(harness, stress_n, increment, scalars, h)
        errors.append(
            [
                np.linalg.norm(fd_stress - jac_stress, axis=(1, 2))
                / np.linalg.norm(jac_stress, axis=(1, 2)),
                np.linalg.norm(fd_strain - jac_strain, axis=(1, 2))
                / np.linalg.norm(jac_strain, axis=(1, 2)),
            ]
        )
    return np.array(errors)


def _check_branches(stress_n, increment, scalars, stress, result):
    """Every state took the branch its name says, and the update converged."""
    assert (result[:, 4] == 1.0).all(), result[:, 4]
    assert (result[_PLASTIC, 1] > 1e-5).all(), result[:, 1]
    assert (result[~_PLASTIC, :2] == 0.0).all()
    np.testing.assert_array_equal(result[~_PLASTIC, 2], scalars[~_PLASTIC, 0])
    mean = result[:, 3]
    tension = np.array([_STATES[name][0] > 0.0 for name in _NAMES])
    assert (np.sign(mean) == np.where(tension, 1.0, -1.0)).all()
    # Voids grow in tension and close in compression.
    assert (result[_PLASTIC & tension, 0] > 0.0).all()
    assert (result[_PLASTIC & ~tension, 0] < 0.0).all()


@pytest.mark.parametrize("case", list(_CASES))
@pytest.mark.parametrize("chi", ["unset", "carried", "far"])
def test_jacobians_match_central_differences(case, chi):
    rate, stress_nucleation, pf, closure, palette = _CASES[case]
    if chi != "unset" and not stress_nucleation:
        pytest.skip("the carried maximum is read with stress nucleation only")
    damage = (0.3 * pf[0], 0.2 * pf[1])
    state = _states(chi, damage)
    harness = _Harness(_model(rate, stress_nucleation, pf, closure, palette), _N, palette)

    stress, result, _js, _je = harness.jacobians(*state)
    reference, reference_result = harness.update(*state)
    # Same update in two kernels: equal up to the last bit of each operation.
    np.testing.assert_allclose(stress, reference, rtol=1e-13, atol=1e-6)
    np.testing.assert_allclose(result, reference_result, rtol=1e-13, atol=1e-18)
    _check_branches(*state, stress, result)
    # f = 0.14 stays below the f* kink in one direction of loading and crosses it in none:
    # the kink is not inside any finite-difference stencil.
    assert abs(result[_NAMES.index("below_fc"), 2] - _FC) > 1e-4

    errors = _errors(harness, *state)
    best = errors.min(axis=0)
    print(f"{case}/{chi}: stress {best[0].max():.1e}, strain {best[1].max():.1e}")
    for h, row in zip(_STEPS, errors, strict=True):
        print(f"  h={h:.0e}: stress {row[0].max():.1e}, strain {row[1].max():.1e}")
    # Round-off plateau of a central difference in f64.
    assert best[0].max() < 1e-9, dict(zip(_NAMES, best[0], strict=True))
    assert best[1].max() < 1e-9, dict(zip(_NAMES, best[1], strict=True))
    # Second order in the step until the plateau: a decade in h is two in the error.
    for kind in range(2):
        coarse, fine = errors[0, kind, _PLASTIC], errors[1, kind, _PLASTIC]
        resolved = coarse > 1e-6
        assert (coarse[resolved] / fine[resolved] > 50.0).all(), (coarse, fine)


def test_elastic_and_frozen_points_are_the_identity_in_the_trial_stress():
    state = _states()
    harness = _Harness(_model(), _N)
    _stress, _result, jac_stress, jac_strain = harness.jacobians(*state)
    stiffness = 2.0 * _MU * np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    stiffness[:3, :3] += _BULK - 2.0 * _MU / 3.0
    for i in np.flatnonzero(~_PLASTIC):
        np.testing.assert_allclose(jac_stress[i], np.eye(6), atol=1e-15)
        np.testing.assert_allclose(jac_strain[i], stiffness, rtol=1e-14, atol=1e-3)
    assert _FROZEN.any()


@pytest.mark.parametrize("rate", [False, True], ids=["rate_independent", "rate_dependent"])
def test_jacobians_of_points_on_the_limit_surface(rate):
    """With ``coalesced_response="limit_surface"`` the Jacobians and the tangent differentiate
    the return at the held limit porosity, for a point that starts there and one that crosses."""
    model = _model(rate, coalesced_response="limit_surface")
    harness = _Harness(model, _N)
    stress_n, increment, scalars = _states()
    starts, crosses = _NAMES.index("frozen"), _NAMES.index("near_failure")
    limit = _FC + (0.9 / _Q1 - _FC) * (_FF - _FC) / (1.0 / _Q1 - _FC)
    scalars[crosses, 0] = limit - 3.0e-4
    _stress, result, _js, jac_strain = harness.jacobians(stress_n, increment, scalars)
    pair = [starts, crosses]
    np.testing.assert_array_equal(result[pair, 4], 1.0)
    assert (result[pair, 1] > 1e-5).all()  # both flow
    np.testing.assert_allclose(result[pair, 2], [scalars[starts, 0], limit], rtol=1e-12)

    best = _errors(harness, stress_n, increment, scalars).min(axis=0)[:, pair]
    print(f"limit surface: stress {best[0]}, strain {best[1]}")
    assert best.max() < 1e-8

    cep = ti.Matrix.field(6, 6, ti.f64, shape=_N)

    @ti.kernel
    def tangent():
        for i in range(_N):
            cep[i] = model.get_Cep_implicit(
                harness.rate[i],
                harness.stress_n[i],
                harness.scalars[i, 1],
                harness.scalars[i, 0],
                _T,
                _DT,
                symmetrize=False,
            )

    # The finite differences left the last perturbed state in the fields.
    harness.load(stress_n, increment, scalars)
    tangent()
    # The tangent of a point that starts on the surface has 1e-6 of the elastic stiffness more.
    stiffness = 2.0 * _MU * np.eye(6) + (_BULK - 2.0 * _MU / 3.0) * np.outer(IV, IV)
    expected = jac_strain[pair] + np.array([1.0e-6, 0.0])[:, None, None] * stiffness
    np.testing.assert_allclose(expected, cep.to_numpy()[pair], rtol=1e-8, atol=10.0)


def test_start_of_step_mean_stress_is_a_visible_part_of_the_stress_jacobian():
    """With the threshold set by the carried stress, ``d stress / d stress_n`` is not ``d stress / d Trial``.

    The strain Jacobian is ``(d stress / d Trial) C``, so ``jac_strain C^-1`` is the trial
    part of the stress Jacobian; the remainder is ``(d stress / d p_n) (x) I / 3``. It is
    there when the start-of-step stress sets the nucleation threshold and absent when the
    carried maximum does.
    """
    harness = _Harness(_model(False, True), _N)
    compliance = np.linalg.inv(2.0 * _MU * np.eye(6) + (_BULK - 2.0 * _MU / 3.0) * np.outer(IV, IV))
    remainder = {}
    for chi in ("unset", "carried"):
        _stress, _result, jac_stress, jac_strain = harness.jacobians(*_states(chi))
        extra = jac_stress - jac_strain @ compliance
        remainder[chi] = np.linalg.norm(extra, axis=(1, 2)) / np.linalg.norm(
            jac_stress, axis=(1, 2)
        )
        # Rank one, acting on the mean of the carried stress only.
        deviatoric = np.eye(6) - np.outer(IV, IV) / 3.0
        assert np.abs(extra @ deviatoric).max() < 1e-12
    print(f"p_n term / stress Jacobian: {remainder['unset'][_PLASTIC]}")
    # Where the step raises sigma_bar + p above its start-of-step value the term is large;
    # elsewhere the increment is cut and the threshold does not act.
    nucleating = remainder["unset"] > 1e-3
    assert nucleating.sum() >= 4, remainder["unset"]
    assert remainder["unset"][~nucleating].max() < 1e-12, remainder["unset"]
    assert remainder["carried"].max() < 1e-12, remainder["carried"]
    assert remainder["unset"][~_PLASTIC].max() < 1e-12


def test_rate_term_is_a_visible_part_of_the_jacobians():
    """The rate-dependent matrix changes the Jacobians well above the finite-difference error."""
    state = _states()
    rate = _Harness(_model(True), _N).jacobians(*state)
    plain = _Harness(_model(False), _N).jacobians(*state)
    for with_rate, without in zip(rate[2:], plain[2:], strict=True):
        change = np.linalg.norm(with_rate - without, axis=(1, 2)) / np.linalg.norm(
            without, axis=(1, 2)
        )
        assert (change[_PLASTIC] > 1e-3).all(), change


def test_strain_jacobian_is_the_unsymmetrized_algorithmic_tangent():
    """Without a phase-field model ``get_Cep_implicit(symmetrize=False)`` is the same matrix."""
    state = _states("carried")
    model = _model(True, True)
    harness = _Harness(model, _N)
    _stress, _result, _jac_stress, jac_strain = harness.jacobians(*state)
    cep = ti.Matrix.field(6, 6, ti.f64, shape=_N)

    @ti.kernel
    def tangent():
        for i in range(_N):
            cep[i] = model.get_Cep_implicit(
                harness.rate[i],
                harness.stress_n[i],
                harness.scalars[i, 1],
                harness.scalars[i, 0],
                _T,
                _DT,
                symmetrize=False,
                chi_n=harness.scalars[i, 2],
            )

    tangent()
    np.testing.assert_allclose(jac_strain, cep.to_numpy(), rtol=1e-9, atol=1.0)


def test_refusals_name_what_is_not_covered():
    from ticonstit.GTN import GursonGrowth, GursonTvergaardNeedleman, NucleationBundle

    assert (
        _model(
            True, True, (True, True), "mean_stress_unilateral"
        ).implicit_update_jacobians_refusal()
        == ""
    )
    assert "implicit" in _model(flag="Rate_Tangent").implicit_update_jacobians_refusal()

    unknown = _model(pf=(False, True), closure=_unregistered_closure)
    assert "mean-stress slope" in unknown.implicit_update_jacobians_refusal()

    class _OtherGrowth(GursonGrowth):
        pass

    class _OtherPotential(GursonTvergaardNeedleman):
        pass

    class _OtherNucleation(NucleationBundle):
        pass

    assert (
        "void-growth"
        in _model(void_growth=_OtherGrowth(ti_type=ti.f64)).implicit_update_jacobians_refusal()
    )
    reference = _model()
    potential = _OtherPotential(reference.fstar, _Q1, _Q2, ti_type=ti.f64)
    assert "potential" in _model(porous_potential=potential).implicit_update_jacobians_refusal()
    nucleation = _OtherNucleation.strain_only(_F_N, _S_N, _EPS_N, ti_type=ti.f64)
    assert "nucleation" in _model(nucleation=nucleation).implicit_update_jacobians_refusal()
