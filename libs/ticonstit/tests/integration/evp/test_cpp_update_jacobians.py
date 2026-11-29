"""``cpp_update_jacobians`` is the derivative of the closest-point stress update.

Both Jacobians (with respect to the carried stress and to the strain increment) are compared
with central differences of ``Closest_Point_Projection`` over a step sweep, at fixed
equivalent plastic strain, temperature and time step. With the local return converged to
1e-13 the sweep shows second-order truncation down to a round-off plateau near 1e-10; at
the production tolerance (1e-6) the plateau is the local residual the return stopped at.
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
    "PowerLawModel": {
        "sigma0": 350.0e6,
        "eps0": 1.0e-3,
        "n": 0.30,
        "edot0": 1.0,
        "m": 0.02,
        "k": 1.0,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    },
    "JohnsonCook": {
        "A": 350e6,
        "B": 275e6,
        "n": 0.36,
        "C": 0.022,
        "edot0": 1.0,
        "m": 1.0,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    },
    "VoceHardeningModel": {
        "sigma0": 350e6,
        "Q_inf": 200e6,
        "b": 16.9,
        "edot0": 1.0,
        "m": 0.012,
        "alpha": 0.001,
        "T_ref": 293.0,
    },
}
_LAWS = tuple(_PLASTIC)
_T = 350.0  # [K], above T_ref so thermal softening is active
_DT = 2.0e-3  # [s]
_MU = _ELASTIC["E"] / (2.0 * (1.0 + _ELASTIC["nu"]))
_LAM = _ELASTIC["E"] * _ELASTIC["nu"] / ((1.0 + _ELASTIC["nu"]) * (1.0 - 2.0 * _ELASTIC["nu"]))
_STRESS_SCALE = 1.0e8  # [Pa] size of a unit stress perturbation
_STRAIN_SCALE = 1.0e-3  # [-] size of a unit strain-increment perturbation
_STEPS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)

# Six states: carried stress [Pa], accepted PEEQ and strain increment [-].
#   0  plastic, plastic rate below the reference rate (rate factor clamped at 1)
#   1  plastic, rate just above the reference rate
#   2  elastic unloading from a hardened state
#   3  plastic, large increment, rate well above the reference rate
#   4  elastic, small increment from a hardened state
#   5  hydrostatic stress, zero increment (von Mises floor active)
_PEEQ = np.array([0.0, 0.0, 0.01, 0.02, 0.05, 0.0])
_INCREMENT_SIZE = np.array([1e-5, 2e-3, 5e-4, 1e-2, 3e-6, 0.0])
_PLASTIC_STATES = (0, 1, 3)
_ELASTIC_STATES = (2, 4, 5)


def _states():
    rng = np.random.default_rng(3)
    stress = _STRESS_SCALE * rng.standard_normal((6, 6))
    increment = _INCREMENT_SIZE[:, None] * rng.standard_normal((6, 6))
    stress[5] = [2.0e8, 2.0e8, 2.0e8, 0.0, 0.0, 0.0]
    directions = rng.standard_normal((2, 6, 6))
    return stress, increment, directions


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    yield
    gc.collect()
    ti.reset()


def _model(law, tol_res=None, flag="Closest_Point_Projection"):
    from ticonstit.EVP_Uni import constitutive_model
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import (
        JohnsonCook,
        PowerLawModel,
        VoceHardeningModel,
    )
    from ticonstit.Stress_models.SM_factory import StressModel
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    carrier = {
        "PowerLawModel": PowerLawModel,
        "JohnsonCook": JohnsonCook,
        "VoceHardeningModel": VoceHardeningModel,
    }[law]
    material = {
        "id": law,
        "type": law,
        "Elastic": _ELASTIC,
        "Thermal": _THERMAL,
        "Plastic": _PLASTIC[law],
    }
    sm = StressModel(material, ElasticIsotropic, ThermalIsotropic, carrier, ti_type=ti.f64)
    model = constitutive_model(sm, Stress_Update_Flag=flag, ti_type=ti.f64)
    if tol_res is not None:
        # Read by the input builder at kernel compile time.
        model._tol_res_default = tol_res
    return model


@ti.data_oriented
class _Harness:
    """Batch evaluation of the update and its Jacobians for ``n`` states."""

    def __init__(self, model, n):
        self.n = n
        self.model = model
        self.rate = ti.Vector.field(6, ti.f64, shape=n)
        self.stress_n = ti.Vector.field(6, ti.f64, shape=n)
        self.peeq_n = ti.field(ti.f64, shape=n)
        self.stress = ti.Vector.field(6, ti.f64, shape=n)
        self.peeq = ti.field(ti.f64, shape=n)
        self.jac_stress = ti.Matrix.field(6, 6, ti.f64, shape=n)
        self.jac_strain = ti.Matrix.field(6, 6, ti.f64, shape=n)
        self.converged = ti.field(ti.i32, shape=n)

    def load(self, stress_n, increment, peeq_n):
        self.stress_n.from_numpy(np.ascontiguousarray(stress_n))
        self.rate.from_numpy(np.ascontiguousarray(increment / _DT))
        self.peeq_n.from_numpy(np.ascontiguousarray(peeq_n))

    @ti.kernel
    def _jacobians(self):
        for i in range(self.n):
            stress, d_stress, d_strain, converged = self.model.cpp_update_jacobians(
                self.rate[i], self.stress_n[i], self.peeq_n[i], _T, _DT
            )
            self.stress[i] = stress
            self.jac_stress[i] = d_stress
            self.jac_strain[i] = d_strain
            self.converged[i] = converged

    @ti.kernel
    def _update(self):
        for i in range(self.n):
            stress, peeq, _edot, _temp, _vm, _dep = self.model.Closest_Point_Projection(
                self.rate[i], self.stress_n[i], self.peeq_n[i], _T, _DT
            )
            self.stress[i] = stress
            self.peeq[i] = peeq

    def jacobians(self, stress_n, increment, peeq_n):
        self.load(stress_n, increment, peeq_n)
        self._jacobians()
        return (
            self.stress.to_numpy(),
            self.jac_stress.to_numpy(),
            self.jac_strain.to_numpy(),
            self.converged.to_numpy(),
        )

    def update(self, stress_n, increment, peeq_n):
        self.load(stress_n, increment, peeq_n)
        self._update()
        return self.stress.to_numpy(), self.peeq.to_numpy()


def _relative_errors(harness, stress_n, increment, peeq_n, directions):
    """Per-state relative error of both Jacobian actions against central differences, per step.

    Returns ``(err_stress, err_strain)`` of shape (len(_STEPS), n).
    """
    _stress, jac_stress, jac_strain, converged = harness.jacobians(stress_n, increment, peeq_n)
    assert converged.all()
    d_stress = _STRESS_SCALE * directions[0]
    d_strain = _STRAIN_SCALE * directions[1]
    action_stress = np.einsum("nij,nj->ni", jac_stress, d_stress)
    action_strain = np.einsum("nij,nj->ni", jac_strain, d_strain)
    err_stress, err_strain = [], []
    for h in _STEPS:
        plus, _ = harness.update(stress_n + h * d_stress, increment, peeq_n)
        minus, _ = harness.update(stress_n - h * d_stress, increment, peeq_n)
        err_stress.append(
            np.linalg.norm((plus - minus) / (2 * h) - action_stress, axis=1)
            / np.linalg.norm(action_stress, axis=1)
        )
        plus, _ = harness.update(stress_n, increment + h * d_strain, peeq_n)
        minus, _ = harness.update(stress_n, increment - h * d_strain, peeq_n)
        err_strain.append(
            np.linalg.norm((plus - minus) / (2 * h) - action_strain, axis=1)
            / np.linalg.norm(action_strain, axis=1)
        )
    return np.array(err_stress), np.array(err_strain)


@pytest.mark.parametrize("law", _LAWS)
def test_jacobians_match_central_differences_with_tight_local_solve(law):
    stress_n, increment, directions = _states()
    harness = _Harness(_model(law, tol_res=1e-13), 6)

    stress, _js, _je, _conv = harness.jacobians(stress_n, increment, _PEEQ)
    reference, peeq = harness.update(stress_n, increment, _PEEQ)
    np.testing.assert_allclose(stress, reference, rtol=1e-14, atol=1e-6)
    assert (peeq[list(_PLASTIC_STATES)] > _PEEQ[list(_PLASTIC_STATES)]).all()
    np.testing.assert_array_equal(peeq[list(_ELASTIC_STATES)], _PEEQ[list(_ELASTIC_STATES)])
    # States 1 and 3 flow above the reference rate (active rate slope), state 0 below it.
    rate = (peeq - _PEEQ) / _DT
    assert rate[0] < 1.0 < rate[1] < rate[3]

    err_stress, err_strain = _relative_errors(harness, stress_n, increment, _PEEQ, directions)
    # Round-off plateau of a central difference in f64 (measured 3e-11 to 1.5e-10).
    assert err_stress.min(axis=0).max() < 1e-9
    assert err_strain.min(axis=0).max() < 1e-9
    # Second-order truncation on the plastic states while truncation dominates.
    for state in (0, 1):
        for err in (err_stress, err_strain):
            assert 50.0 < err[0, state] / err[1, state] < 200.0


@pytest.mark.parametrize("law", _LAWS)
def test_production_local_tolerance_bounds_the_derivative_error(law):
    """At the default local tolerance (1e-6) the error floor is the local residual reached."""
    stress_n, increment, directions = _states()
    harness = _Harness(_model(law), 6)
    err_stress, err_strain = _relative_errors(harness, stress_n, increment, _PEEQ, directions)
    plateau = np.maximum(err_stress.min(axis=0), err_strain.min(axis=0))
    assert plateau[list(_ELASTIC_STATES)].max() < 1e-9
    # Measured up to 1.2e-6 on the plastic states; bounded by a few times tol_res.
    assert plateau[list(_PLASTIC_STATES)].max() < 1e-5


def test_elastic_branch_returns_identity_and_elastic_stiffness():
    stress_n, increment, _directions = _states()
    harness = _Harness(_model("PowerLawModel"), 6)
    _stress, jac_stress, jac_strain, _conv = harness.jacobians(stress_n, increment, _PEEQ)
    stiffness = np.zeros((6, 6))
    stiffness[:3, :3] = _LAM
    stiffness[np.arange(6), np.arange(6)] += 2.0 * _MU
    for state in _ELASTIC_STATES:
        np.testing.assert_allclose(jac_stress[state], np.eye(6), rtol=0, atol=1e-15)
        np.testing.assert_allclose(jac_strain[state], stiffness, rtol=1e-14)


def test_yield_transition_has_one_sided_derivatives():
    """Just below first yield the Jacobian is the identity; just above, the plastic one."""
    harness = _Harness(_model("PowerLawModel", tol_res=1e-13), 2)
    axis = np.array([1.0, -0.5, -0.5, 0.0, 0.0, 0.0])
    zero = np.zeros((2, 6))
    peeq_n = np.zeros(2)

    def plastic(amplitude):
        _s, peeq = harness.update(zero, amplitude * np.tile(axis, (2, 1)), peeq_n)
        return peeq[0] > 0.0

    low, high = 0.0, 1.0e-2  # trial von Mises stress is 3 mu amplitude
    for _ in range(60):
        mid = 0.5 * (low + high)
        low, high = (low, mid) if plastic(mid) else (mid, high)
    onset = high
    increment = np.outer([onset * (1.0 - 1e-4), onset * (1.0 + 1e-3)], axis)
    _stress, jac_stress, _je, converged = harness.jacobians(zero, increment, peeq_n)
    assert converged.all()
    np.testing.assert_allclose(jac_stress[0], np.eye(6), rtol=0, atol=1e-15)
    assert np.abs(jac_stress[1] - np.eye(6)).max() > 0.1

    # A perturbation small enough to stay on each side agrees with that side's Jacobian.
    direction = _STRESS_SCALE * np.random.default_rng(5).standard_normal(6)
    h = 1e-5  # 1e3 Pa, against a 3.5e5 Pa distance to the transition
    plus, _ = harness.update(zero + h * direction, increment, peeq_n)
    minus, _ = harness.update(zero - h * direction, increment, peeq_n)
    difference = (plus - minus) / (2 * h)
    for side in (0, 1):
        action = jac_stress[side] @ direction
        assert np.linalg.norm(difference[side] - action) < 1e-8 * np.linalg.norm(action)


def test_cut_plane_update_is_refused():
    assert _model("PowerLawModel").cpp_update_jacobians_refusal() == ""
    reason = _model("PowerLawModel", flag="Cut_Plane_Visco").cpp_update_jacobians_refusal()
    assert "closest-point" in reason
