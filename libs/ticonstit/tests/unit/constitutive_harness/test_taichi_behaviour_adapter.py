"""Direct constitutive-harness certification for a Taichi behaviour brick."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import taichi as ti
from constitutive_harness.harness import MaterialPointDriver, check_tangent
from constitutive_harness.taichi_behaviour_adapter import TaichiBehaviourAdapter

from ticonstit.bricks.anisotropic_plasticity import (
    AssociativeAnisotropicPlasticityBlock,
)
from ticonstit.criteria import CRITERION_DEVICE_CONTRACT, validate_parameter_mapping

_C_RAW = np.array(
    [
        [220.0, 65.0, 55.0, 0.0, 0.0, 0.0],
        [65.0, 195.0, 45.0, 0.0, 0.0, 0.0],
        [55.0, 45.0, 175.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 82.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 106.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 134.0],
    ],
    dtype=np.float64,
)


class _ElasticCarrier:
    def raw_voigt_matrix(self):
        return _C_RAW.copy()


class _HardeningCarrier:
    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        return 1.0e9, 1.0, 1.0, 0.0, 0.0, 0.0

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        return 1.0e9, 0.0

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return 0.0

    @ti.func
    def get_dH(self, edot):
        return 0.0

    @ti.func
    def get_dQ(self, temperature):
        return 0.0


class _StressModel:
    elastic = _ElasticCarrier()
    plastic = _HardeningCarrier()


class _HillCriterion:
    name = "hill48"
    pressure_insensitive = True
    homogeneous_degree = 1
    associative = True
    evolving = False
    asymmetric = False
    sigma_ref = 1.0
    device_contract = CRITERION_DEVICE_CONTRACT

    def validate_params(self, params: dict) -> None:
        validate_parameter_mapping(params)

    def make_param_type(self, ti_type):
        return ti_type

    @ti.func
    def value(self, sigma, peeq, params):
        return ti.sqrt(
            (sigma[0] - sigma[1]) ** 2
            + 1.7 * (sigma[1] - sigma[2]) ** 2
            + 0.45 * (sigma[2] - sigma[0]) ** 2
            + params * (2.2 * sigma[3] ** 2 + 3.4 * sigma[4] ** 2 + 4.6 * sigma[5] ** 2)
        )

    @ti.func
    def value_grad(self, sigma, peeq, params):
        zero = sigma[0] - sigma[0]
        return self.value(sigma, peeq, params), sigma - sigma, zero

    @ti.func
    def value_grad_hess(self, sigma, peeq, params):
        zero = sigma[0] - sigma[0]
        return (
            self.value(sigma, peeq, params),
            sigma - sigma,
            sigma.outer_product(sigma) * zero,
            zero,
            sigma - sigma,
        )


def _make_adapter():
    behaviour = AssociativeAnisotropicPlasticityBlock(
        stress_model=_StressModel(),
        criterion=_HillCriterion(),
        context=None,
        ti_type=ti.f64,
    )
    return TaichiBehaviourAdapter(
        behaviour,
        criterion_params=1.35,
        temperature=300.0,
        yield_scale=0.7,
    )


@ti.data_oriented
class _FailingBehaviour:
    """Contract-valid mutation whose device update explicitly fails."""

    internal_variables = AssociativeAnisotropicPlasticityBlock.internal_variables
    result_fields = AssociativeAnisotropicPlasticityBlock.result_fields

    def __init__(self):
        self.criterion = _HillCriterion()
        self.float_ti = ti.f64

    @ti.func
    def update(
        self,
        sigma_n,
        delta_eps,
        peeq_n,
        dt,
        temperature,
        yield_scale,
        criterion_params,
    ):
        zero = ti.cast(0.0, ti.f64)
        return sigma_n + delta_eps, peeq_n, zero, zero, zero, zero, zero, 4, 2, False

    @ti.func
    def update_with_tangent(
        self,
        sigma_n,
        delta_eps,
        peeq_n,
        dt,
        temperature,
        yield_scale,
        criterion_params,
    ):
        zero = ti.cast(0.0, ti.f64)
        tangent = ti.Matrix.identity(ti.f64, 6)
        return (
            sigma_n + delta_eps,
            peeq_n,
            zero,
            zero,
            zero,
            zero,
            zero,
            4,
            2,
            False,
            tangent,
        )


def _state(sigma=None):
    return {
        "sigma": np.zeros(6) if sigma is None else np.asarray(sigma, dtype=float),
        "peeq": 0.37,
        "edot": 0.0,
        "temperature": 300.0,
        "plastic_work": 2.5,
    }


def test_direct_driver_reuses_one_behaviour_and_one_field_set_without_mutation():
    adapter = _make_adapter()
    behaviour_id = id(adapter.behaviour)
    field_ids = adapter.field_ids
    initial = _state([12.0, -7.0, 4.0, 1.5, -2.5, 3.5])
    untouched = copy.deepcopy(initial)
    path = np.array(
        [
            [0.03, -0.012, 0.007, 0.011, -0.017, 0.023],
            [-0.01, 0.004, 0.002, -0.006, 0.009, -0.013],
        ]
    )

    result = MaterialPointDriver(adapter, dt=0.25).run(path, state0=initial, tangent=True)

    expected = untouched["sigma"] + _C_RAW @ np.sum(path, axis=0)
    np.testing.assert_allclose(result.sigma_history[-1], expected, atol=1.0e-14)
    np.testing.assert_array_equal(result.tangent_history, np.repeat(_C_RAW[None], 2, 0))
    np.testing.assert_array_equal(initial["sigma"], untouched["sigma"])
    assert initial.keys() == untouched.keys()
    for name in ("peeq", "edot", "temperature", "plastic_work"):
        assert initial[name] == untouched[name]
    assert id(adapter.behaviour) == behaviour_id
    assert adapter.field_ids == field_ids
    assert result.iv_history["peeq"].tolist() == [0.37, 0.37]
    assert result.iv_history["plastic_work"].tolist() == [2.5, 2.5]


def test_mixed_raw_tensorial_shears_keep_xy_xz_yz_order_and_numpy_returns():
    adapter = _make_adapter()
    state = _state()
    deps = np.array([0.0, 0.0, 0.0, 0.01, -0.02, 0.03])

    sigma, new_state, tangent = adapter.integrate(state, deps, 0.5, T=325.0, tangent=True)

    np.testing.assert_allclose(sigma[3:], [0.82, -2.12, 4.02], rtol=0.0, atol=2.0e-16)
    np.testing.assert_array_equal(tangent, _C_RAW)
    assert isinstance(sigma, np.ndarray)
    assert isinstance(tangent, np.ndarray)
    assert isinstance(new_state["sigma"], np.ndarray)
    assert new_state["temperature"] == 325.0
    assert new_state is not state
    assert new_state["sigma"] is not state["sigma"]


def test_existing_check_tangent_certifies_adapter_and_detects_wrong_tangent():
    adapter = _make_adapter()
    deps = np.array([0.001, -0.0004, 0.0002, 0.003, -0.002, 0.004])
    direct = check_tangent(adapter, _state(), deps, h=1.0e-7)
    assert direct["passed"] is True
    assert direct["max_rel_err"] < 1.0e-8

    class _WrongTangent:
        def integrate(self, state, delta_eps, dt, **kwargs):
            result = adapter.integrate(state, delta_eps, dt, **kwargs)
            if kwargs.get("tangent"):
                return result[0], result[1], 2.0 * result[2]
            return result

    wrong = check_tangent(_WrongTangent(), _state(), deps, h=1.0e-7)
    assert wrong["passed"] is False
    assert wrong["max_rel_err"] > 0.9


def test_input_validation_fails_before_kernel():
    adapter = _make_adapter()
    with pytest.raises(ValueError, match="Voigt-6"):
        adapter.integrate(_state(), np.zeros(5), 1.0)
    with pytest.raises(ValueError, match="finite positive"):
        adapter.integrate(_state(), np.zeros(6), 0.0)
    bad_state = _state()
    bad_state.pop("peeq")
    with pytest.raises(ValueError, match=r"missing required keys.*peeq"):
        adapter.integrate(bad_state, np.zeros(6), 1.0)


def test_adapter_rejects_an_incompatible_device_result_contract():
    class _WrongContract:
        internal_variables = ("sigma",)
        result_fields = ("stress",)

    with pytest.raises(TypeError, match="result_fields"):
        TaichiBehaviourAdapter(_WrongContract(), criterion_params=1.0)


@pytest.mark.parametrize("tangent", [False, True])
def test_failed_device_update_discards_state_stress_and_tangent(tangent):
    adapter = TaichiBehaviourAdapter(_FailingBehaviour(), criterion_params=1.0)
    state = _state([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    untouched = copy.deepcopy(state)

    with pytest.raises(RuntimeError, match=r"converged=False.*discarded"):
        adapter.integrate(state, np.ones(6), 0.25, tangent=tangent)

    np.testing.assert_array_equal(state["sigma"], untouched["sigma"])
    for name in ("peeq", "edot", "temperature", "plastic_work"):
        assert state[name] == untouched[name]
