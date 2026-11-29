"""``cpp_update_jacobians_eff`` is the derivative of the damage-degraded closest-point update.

Both Jacobians of the PHYSICAL stress (with respect to the carried effective stress and to
the strain increment) are compared with central differences of
``Closest_Point_Projection_eff`` at fixed damage, for every way the damage reaches the stress:
shear band only, spall only, both (decoupled and combined), with the deviatoric spall closure
off, ``mean_stress_unilateral`` (active in tension, inactive in compression) and a smooth registered
closure whose slope in the mean stress is not zero. With the local return converged to 1e-13
the best step of the sweep reaches the round-off plateau of a central difference.
"""

import gc

import numpy as np
import pytest
import taichi as ti

_THERMAL = {
    "thermal_expansion": 12e-6,
    "specific_heat": 460.0,
    "QT_factor": 0.9,
    "conductivity": 45.0,
}
_ELASTIC = {"E": 200.0e9, "nu": 0.3, "rho": 7850.0}
_PLASTIC = {
    "sigma0": 350.0e6,
    "eps0": 1.0e-3,
    "n": 0.30,
    "edot0": 1.0,
    "m": 0.02,
    "k": 1.0,
    "T_ref": 293.0,
    "T_melt": 1793.0,
}
_T = 350.0  # [K]
_DT = 2.0e-3  # [s]
_BULK = _ELASTIC["E"] / (3.0 * (1.0 - 2.0 * _ELASTIC["nu"]))
_STRESS_SCALE = 1.0e8  # [Pa] size of a unit stress perturbation
_STRAIN_SCALE = 1.0e-3  # [-] size of a unit strain-increment perturbation
_STEPS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
_SMOOTH_WIDTH = 2.0e8  # [Pa] mean-stress width of the smooth closure

# Four mechanical states, each at the three damage values:
#   tension / compression (mean of the trial stress about +-3e8 Pa, far from the switch),
#   plastic (1e-2 increment from a 1e8 Pa deviator) / elastic (3e-6 increment at PEEQ 0.05).
_DAMAGE = (0.0, 0.3, 0.8)
_MEAN = np.array([3.0e8, -3.0e8, 3.0e8, -3.0e8])
_INCREMENT_SIZE = np.array([1e-2, 1e-2, 3e-6, 3e-6])
_PEEQ = np.array([0.0, 0.0, 0.05, 0.05])
_PLASTIC_STATES = (0, 1)
_N = len(_MEAN) * len(_DAMAGE)

# (ASB model, spall model, combined coupling, closure)
_CASES = {
    "asb": (True, False, False, "none"),
    "spall": (False, True, False, "none"),
    "spall_amor_tension": (False, True, False, "mean_stress_unilateral"),
    "spall_smooth_closure": (False, True, False, "smooth_test_closure"),
    "both": (True, True, False, "none"),
    "both_amor_tension": (True, True, False, "mean_stress_unilateral"),
    "both_smooth_closure": (True, True, False, "smooth_test_closure"),
    "combined": (True, True, True, "mean_stress_unilateral"),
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
    register_deviatoric_spall_closure("smooth_test_closure", _smooth_closure, _smooth_closure_slope)
    yield
    DEVIATORIC_SPALL_CLOSURES.pop("smooth_test_closure", None)
    DEVIATORIC_SPALL_CLOSURE_SLOPES.pop(_smooth_closure, None)
    gc.collect()
    ti.reset()


def _model(asb, spall, combined, closure, *, flag="Closest_Point_Projection", tol_res=1e-13):
    from ticonstit.EVP_Uni import constitutive_model
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import PowerLawModel
    from ticonstit.Stress_models.SM_factory import StressModel
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    material = {
        "id": 0,
        "type": "PowerLawModel",
        "Elastic": _ELASTIC,
        "Thermal": _THERMAL,
        "Plastic": _PLASTIC,
    }
    pf_models = [_Degradation("dev")] * asb + [_Degradation("vol+")] * spall
    sm = StressModel(
        material,
        ElasticIsotropic,
        ThermalIsotropic,
        PowerLawModel,
        PF_model=pf_models or None,
        ti_type=ti.f64,
    )
    model = constitutive_model(
        sm, Stress_Update_Flag=flag, ti_type=ti.f64, deviatoric_spall_closure=closure
    )
    model._pf_coupling_combined = combined
    # Read by the input builder at kernel compile time.
    model._tol_res_default = tol_res
    return model


@ti.data_oriented
class _Harness:
    """Batch evaluation of the degraded update and its Jacobians for ``n`` states."""

    def __init__(self, model, n):
        self.n = n
        self.model = model
        self.rate = ti.Vector.field(6, ti.f64, shape=n)
        self.stress_n = ti.Vector.field(6, ti.f64, shape=n)
        self.peeq_n = ti.field(ti.f64, shape=n)
        self.damage = ti.field(ti.f64, shape=n)
        self.stress = ti.Vector.field(6, ti.f64, shape=n)
        self.stress_eff = ti.Vector.field(6, ti.f64, shape=n)
        self.peeq = ti.field(ti.f64, shape=n)
        self.jac_stress = ti.Matrix.field(6, 6, ti.f64, shape=n)
        self.jac_strain = ti.Matrix.field(6, 6, ti.f64, shape=n)
        self.converged = ti.field(ti.i32, shape=n)

    def load(self, stress_n, increment, peeq_n, damage):
        self.stress_n.from_numpy(np.ascontiguousarray(stress_n))
        self.rate.from_numpy(np.ascontiguousarray(increment / _DT))
        self.peeq_n.from_numpy(np.ascontiguousarray(peeq_n))
        self.damage.from_numpy(np.ascontiguousarray(damage))

    @ti.kernel
    def _jacobians(self):
        for i in range(self.n):
            stress, stress_eff, d_stress, d_strain, converged = self.model.cpp_update_jacobians_eff(
                self.rate[i],
                self.stress_n[i],
                self.peeq_n[i],
                _T,
                _DT,
                self.damage[i],
                self.damage[i],
            )
            self.stress[i] = stress
            self.stress_eff[i] = stress_eff
            self.jac_stress[i] = d_stress
            self.jac_strain[i] = d_strain
            self.converged[i] = converged

    @ti.kernel
    def _update(self):
        for i in range(self.n):
            stress, stress_eff, peeq, _edot, _temp, _vm, _dep = (
                self.model.Closest_Point_Projection_eff(
                    self.rate[i],
                    self.stress_n[i],
                    self.peeq_n[i],
                    _T,
                    _DT,
                    d_s=self.damage[i],
                    d_t=self.damage[i],
                )
            )
            self.stress[i] = stress
            self.stress_eff[i] = stress_eff
            self.peeq[i] = peeq

    def jacobians(self, *state):
        self.load(*state)
        self._jacobians()
        return (
            self.stress.to_numpy(),
            self.stress_eff.to_numpy(),
            self.jac_stress.to_numpy(),
            self.jac_strain.to_numpy(),
            self.converged.to_numpy(),
        )

    def update(self, *state):
        self.load(*state)
        self._update()
        return self.stress.to_numpy(), self.stress_eff.to_numpy(), self.peeq.to_numpy()


def _states():
    """Carried effective stress, strain increment, PEEQ and damage of the ``_N`` points."""
    rng = np.random.default_rng(11)
    reps = len(_DAMAGE)
    deviator = _STRESS_SCALE * rng.standard_normal((_N, 6))
    deviator[:, :3] -= deviator[:, :3].mean(axis=1, keepdims=True)
    stress = deviator.copy()
    stress[:, :3] += np.repeat(_MEAN, reps)[:, None]
    increment = np.repeat(_INCREMENT_SIZE, reps)[:, None] * rng.standard_normal((_N, 6))
    # Volume-preserving increments keep the trial mean stress at the carried one.
    increment[:, :3] -= increment[:, :3].mean(axis=1, keepdims=True)
    peeq = np.repeat(_PEEQ, reps)
    damage = np.tile(_DAMAGE, len(_MEAN))
    return stress, increment, peeq, damage, rng.standard_normal((2, _N, 6))


def _best_errors(harness, stress_n, increment, peeq_n, damage, directions):
    """Smallest relative error over the step sweep of both Jacobian actions, per state."""
    _s, _se, jac_stress, jac_strain, converged = harness.jacobians(
        stress_n, increment, peeq_n, damage
    )
    assert converged.all()
    d_stress = _STRESS_SCALE * directions[0]
    d_strain = _STRAIN_SCALE * directions[1]
    action_stress = np.einsum("nij,nj->ni", jac_stress, d_stress)
    action_strain = np.einsum("nij,nj->ni", jac_strain, d_strain)
    err_stress, err_strain = [], []
    for h in _STEPS:
        plus = harness.update(stress_n + h * d_stress, increment, peeq_n, damage)[0]
        minus = harness.update(stress_n - h * d_stress, increment, peeq_n, damage)[0]
        err_stress.append(
            np.linalg.norm((plus - minus) / (2 * h) - action_stress, axis=1)
            / np.linalg.norm(action_stress, axis=1)
        )
        plus = harness.update(stress_n, increment + h * d_strain, peeq_n, damage)[0]
        minus = harness.update(stress_n, increment - h * d_strain, peeq_n, damage)[0]
        err_strain.append(
            np.linalg.norm((plus - minus) / (2 * h) - action_strain, axis=1)
            / np.linalg.norm(action_strain, axis=1)
        )
    return np.min(err_stress, axis=0), np.min(err_strain, axis=0)


@pytest.mark.parametrize("case", list(_CASES))
def test_degraded_jacobians_match_central_differences(case):
    asb, spall, combined, closure = _CASES[case]
    stress_n, increment, peeq_n, damage, directions = _states()
    harness = _Harness(_model(asb, spall, combined, closure), _N)

    stress, stress_eff, _js, _je, _conv = harness.jacobians(stress_n, increment, peeq_n, damage)
    reference, reference_eff, peeq = harness.update(stress_n, increment, peeq_n, damage)
    np.testing.assert_allclose(stress, reference, rtol=1e-14, atol=1e-6)
    np.testing.assert_allclose(stress_eff, reference_eff, rtol=1e-14, atol=1e-6)
    reps = len(_DAMAGE)
    plastic = np.repeat(np.isin(np.arange(len(_MEAN)), _PLASTIC_STATES), reps)
    assert (peeq[plastic] > peeq_n[plastic]).all()
    np.testing.assert_array_equal(peeq[~plastic], peeq_n[~plastic])
    # The mean stress keeps its sign; a damaged point in tension is degraded whatever the
    # coupling.
    mean_eff = reference_eff[:, :3].mean(axis=1)
    assert (np.sign(mean_eff) == np.sign(np.repeat(_MEAN, reps))).all()
    damaged = damage > 0.0
    degraded = np.abs(reference - reference_eff).max(axis=1) > 1e6
    assert degraded[damaged & (mean_eff > 0.0)].all()
    np.testing.assert_allclose(reference[~damaged], reference_eff[~damaged], rtol=1e-13)

    err_stress, err_strain = _best_errors(harness, stress_n, increment, peeq_n, damage, directions)
    print(f"{case}: stress {err_stress.max():.1e}, strain {err_strain.max():.1e}")
    # Round-off plateau of a central difference in f64.
    assert err_stress.max() < 1e-9, err_stress
    assert err_strain.max() < 1e-9, err_strain


def test_smooth_closure_slope_is_a_visible_part_of_the_jacobian():
    """Dropping ``ws'`` from the smooth-closure Jacobian leaves an error far above round-off."""
    stress_n, increment, peeq_n, damage, _directions = _states()
    harness = _Harness(_model(False, True, False, "smooth_test_closure"), _N)
    _s, stress_eff, jac_stress, jac_strain, _conv = harness.jacobians(
        stress_n, increment, peeq_n, damage
    )
    deviator = stress_eff.copy()
    deviator[:, :3] -= stress_eff[:, :3].mean(axis=1, keepdims=True)
    trial_mean = stress_n[:, :3].mean(axis=1)
    wt = (1.0 - damage) ** 2
    tanh = np.tanh(trial_mean / _SMOOTH_WIDTH)
    slope = -(1.0 - wt) * 0.5 * (1.0 - tanh**2) / _SMOOTH_WIDTH
    unit = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    closure_term = slope[:, None, None] * deviator[:, :, None] * unit[None, None, :]

    # Without the closure term, (ws'/3) s (x) 1 in the stress Jacobian and K ws' s (x) 1 in the
    # strain Jacobian, a pure mean-stress direction maps to a pure mean stress.
    damaged = damage > 0.0
    for jac, factor in ((jac_stress, 1.0 / 3.0), (jac_strain, _BULK)):
        without = jac - factor * closure_term
        # The remaining matrix maps a pure mean-stress direction to a pure mean stress.
        image = np.einsum("nij,j->ni", without, unit)
        off_mean = image.copy()
        off_mean[:, :3] -= image[:, :3].mean(axis=1, keepdims=True)
        full_image = np.einsum("nij,j->ni", jac, unit)
        assert np.abs(off_mean).max() < 1e-9 * np.abs(full_image).max()
        assert np.abs(factor * closure_term[damaged]).max() > 1e-3 * np.abs(jac[damaged]).max()


def test_no_damage_model_reduces_to_the_undamaged_jacobians():
    stress_n, increment, peeq_n, damage, _directions = _states()
    model = _model(False, False, False, "none")
    harness = _Harness(model, _N)
    stress, stress_eff, jac_stress, jac_strain, _conv = harness.jacobians(
        stress_n, increment, peeq_n, damage
    )

    reference = ti.Vector.field(6, ti.f64, shape=_N)
    ref_stress = ti.Matrix.field(6, 6, ti.f64, shape=_N)
    ref_strain = ti.Matrix.field(6, 6, ti.f64, shape=_N)

    @ti.kernel
    def undamaged():
        for i in range(_N):
            s, js, je, _c = model.cpp_update_jacobians(
                harness.rate[i], harness.stress_n[i], harness.peeq_n[i], _T, _DT
            )
            reference[i] = s
            ref_stress[i] = js
            ref_strain[i] = je

    undamaged()
    np.testing.assert_allclose(stress, reference.to_numpy(), rtol=1e-13)
    np.testing.assert_allclose(stress_eff, reference.to_numpy(), rtol=1e-13)
    np.testing.assert_allclose(jac_stress, ref_stress.to_numpy(), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(jac_strain, ref_strain.to_numpy(), rtol=1e-12, atol=1e-2)


def test_refusals_name_what_is_not_covered():
    covered = _model(True, True, False, "mean_stress_unilateral")
    assert covered.cpp_update_jacobians_eff_refusal() == ""
    # The undamaged Jacobians keep refusing a model with a phase-field degradation.
    assert "phase-field" in covered.cpp_update_jacobians_refusal()

    cut_plane = _model(True, False, False, "none", flag="Cut_Plane_Visco")
    assert "closest-point" in cut_plane.cpp_update_jacobians_eff_refusal()

    unknown = _model(False, True, False, _unregistered_closure)
    assert "mean-stress slope" in unknown.cpp_update_jacobians_eff_refusal()
    # With a shear-band model in combined coupling the closure is not applied at all.
    unused = _model(True, True, True, _unregistered_closure)
    assert unused.cpp_update_jacobians_eff_refusal() == ""


def test_equation_of_state_is_refused():
    model = _model(False, True, False, "none")
    model.has_eos = True
    assert "equation of state" in model.cpp_update_jacobians_eff_refusal()
